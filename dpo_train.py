"""
Production Multi-GPU (DDP) Direct Preference Optimization (DPO) for Mini Kimi K3.

Key properties (aligned with AGENTS.md & TRAINING_PLAN.md):
- Audited-only provenance: verifies preference train.jsonl AND validation.jsonl
  size, SHA256, schema, vocab_size, and tokenizer_fingerprint against manifest.
- Zero destructive truncation: preference pairs exceeding --max_pair_length
  (capped by --sequence_length) or with empty prompt/response are skipped cleanly.
- Single batched [2, L_bucket] forward per pair ([chosen, rejected]) using fixed
  length buckets and length-matched world_size tuples for straggler-free DDP
  with exact global pair-weighted loss accumulation.
- DDP-safe chunked token log-probabilities (never materializes [B*L, 163840]
  FP32 logits), optional length normalization (--dpo_length_norm), and optional
  chosen-response NLL anchor (--sft_loss_weight, RPO/DPO-NLL) to prevent
  chosen log-probability collapse on small active-parameter models.
- Frozen FP16 reference model per rank (~2.30 GiB on V100), linear warmup +
  cosine decay for HybridOptimizer, FP16 GradScaler + SpikeGuard, --no_balancer,
  held-out validation (dpo_loss / reward_acc / reward_margin / kl_chosen_k3),
  atomic step_XXXXXX/ + best/ + --resume + top-level model.pt & alignment_meta.json.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import datetime
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint

from alignment import _chunk_token_logprob, dpo_loss, dpo_metrics, k3_kl, masked_mean, response_logprob
from alignment_models import (
    ALIGNMENT_META,
    MODEL_FILE,
    config_for_checkpoint,
    load_causal_model,
    resolve_checkpoint,
)
from alignment_readiness import AlignmentReadinessError, _digest, _read_manifest, check_alignment_jsonl
from alignment_train import atomic_save, check_output_dir, write_alignment_meta
from config import DEFAULT_CONFIG
from engine.balancer import NoAuxBalancer
from engine.muon import build_optimizer
from engine.spike_guard import SpikeGuard
from rl_trainer import prepare_frozen
from sft_train import bucket_length, cosine_warmup_lr

GIB = float(1 << 30)
TRAIN_STATE_FILE = "train_state.pt"


# ---------------------------------------------------------------------------
# Provenance & Preference Pair Indexing
# ---------------------------------------------------------------------------

def verify_preference_source(
    manifest_path: str | Path,
    source_name: str,
    vocab_size: int,
) -> dict:
    """Verify audited preference train & validation JSONL files against manifest."""
    manifest_path = Path(manifest_path).resolve()
    manifest = _read_manifest(manifest_path, vocab_size)
    sources = manifest.get("sources", {})
    if source_name not in sources:
        raise AlignmentReadinessError(f"Preference source {source_name!r} not found in {manifest_path}")
    info = sources[source_name]
    if info.get("status") != "complete" or info.get("kind") != "preference":
        raise AlignmentReadinessError(f"Source {source_name!r} is not a complete preference source")
    files_by_split = {item.get("split"): item for item in info.get("files", [])}
    if "train" not in files_by_split:
        raise AlignmentReadinessError(f"Source {source_name!r} has no audited train split")

    train_path = Path(files_by_split["train"]["path"]).resolve()
    evidence = check_alignment_jsonl(manifest_path, train_path, "dpo", vocab_size)

    val_info = None
    if "validation" in files_by_split:
        val_item = files_by_split["validation"]
        val_path = Path(val_item["path"]).resolve()
        if not val_path.is_file() or val_path.stat().st_size != int(val_item.get("bytes", -1)):
            raise AlignmentReadinessError(f"Validation file size changed: {val_path}")
        val_hash = _digest(val_path)
        if val_hash != val_item.get("sha256"):
            raise AlignmentReadinessError(f"Validation file hash changed: {val_path}")
        val_info = {"path": str(val_path), "sha256": val_hash, "bytes": int(val_item["bytes"])}

    return {
        "source": source_name,
        "train_path": str(train_path),
        "train_sha256": evidence["jsonl_sha256"],
        "validation": val_info,
        "tokenizer_fingerprint": evidence["tokenizer_fingerprint"],
        "manifest": str(manifest_path),
        "manifest_sha256": evidence["manifest_sha256"],
    }


def _scan_preference_index(path: Path, max_pair_len: int) -> dict:
    """Scan preference JSONL; keep complete pairs with valid prompt/response <= max_pair_len."""
    entries: List[List[int]] = []  # [byte_offset, max_seq_len, prompt_len, chosen_resp_tok, rej_resp_tok]
    total_rows = 0
    skipped_too_long = 0
    skipped_invalid = 0
    kept_tokens = 0

    with path.open("rb") as handle:
        while True:
            offset = handle.tell()
            raw = handle.readline()
            if not raw:
                break
            if not raw.strip():
                continue
            total_rows += 1
            row = json.loads(raw.decode("utf-8"))
            chosen = row.get("chosen_ids")
            rejected = row.get("rejected_ids")
            prompt_len = int(row.get("prompt_len", 0))
            if not isinstance(chosen, list) or not isinstance(rejected, list):
                skipped_invalid += 1
                continue
            lc, lr = len(chosen), len(rejected)
            if prompt_len < 1 or lc <= prompt_len or lr <= prompt_len:
                skipped_invalid += 1
                continue
            if chosen == rejected:
                skipped_invalid += 1
                continue
            m = max(lc, lr)
            if m > max_pair_len:
                skipped_too_long += 1
                continue
            entries.append([offset, m, prompt_len, lc - prompt_len, lr - prompt_len])
            kept_tokens += lc + lr

    return {
        "entries": entries,
        "stats": {
            "total_rows": total_rows,
            "kept_rows": len(entries),
            "skipped_too_long": skipped_too_long,
            "skipped_invalid": skipped_invalid,
            "kept_tokens": kept_tokens,
        },
    }


def load_or_build_preference_index(
    path: Path,
    file_sha256: str,
    max_pair_len: int,
    cache_dir: Optional[Path] = None,
    is_rank0: bool = True,
    distributed: bool = False,
) -> dict:
    cache_file = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"dpo_index_{file_sha256[:16]}_L{max_pair_len}.json"

    if cache_file is not None:
        if is_rank0 and not cache_file.is_file():
            data = _scan_preference_index(path, max_pair_len)
            data["file_sha256"] = file_sha256
            data["max_pair_len"] = max_pair_len
            tmp = cache_file.with_suffix(".json.incomplete")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, cache_file)
        if distributed:
            dist.barrier()
        loaded = json.loads(cache_file.read_text(encoding="utf-8"))
        if loaded.get("file_sha256") != file_sha256 or loaded.get("max_pair_len") != max_pair_len:
            raise RuntimeError(f"DPO index cache mismatch in {cache_file}")
        return loaded

    return _scan_preference_index(path, max_pair_len)


def build_dpo_ddp_schedule(
    entries: Sequence[Sequence[int]],
    epochs: float,
    world_size: int,
    seed: int,
    max_pair_len: int,
) -> List[List[Tuple[int, int, int, int, int]]]:
    """Build length-matched world_size tuples of preference pairs across epochs."""
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    full_epochs = int(math.floor(epochs))
    frac_epoch = epochs - full_epochs
    epoch_specs = [(ep, 1.0) for ep in range(full_epochs)]
    if frac_epoch > 1e-9:
        epoch_specs.append((full_epochs, frac_epoch))

    all_tuples: List[List[Tuple[int, int, int, int, int]]] = []
    for ep_idx, frac in epoch_specs:
        pool = [tuple(e) for e in entries]
        rng = random.Random(seed + 104729 * (ep_idx + 1))
        rng.shuffle(pool)
        if frac < 1.0:
            take = max(world_size, int(round(len(pool) * frac)))
            pool = pool[:take]
        # Sort by bucketed length so all ranks in a micro-step do matched work
        pool.sort(key=lambda e: (bucket_length(e[1], max_pair_len), e[1]))
        usable = (len(pool) // world_size) * world_size
        ep_tuples = [pool[i:i + world_size] for i in range(0, usable, world_size)]
        rng_tup = random.Random(seed + 65537 * (ep_idx + 1))
        rng_tup.shuffle(ep_tuples)
        all_tuples.extend(ep_tuples)
    return all_tuples


def collate_preference_pair(
    entry: Tuple[int, int, int, int, int],
    fh,
    pad_token_id: int,
    device: torch.device,
    max_pair_len: int,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Read one preference pair and pack into ``ids=[2, L_bucket]``, ``resp_mask=[2, L_bucket-1]``."""
    offset = entry[0]
    fh.seek(offset)
    row = json.loads(fh.readline().decode("utf-8"))
    chosen = row["chosen_ids"]
    rejected = row["rejected_ids"]
    prompt_len = int(row["prompt_len"])

    max_len = bucket_length(max(len(chosen), len(rejected)), max_pair_len)
    ids = torch.full((2, max_len), int(pad_token_id), dtype=torch.long)
    mask = torch.zeros((2, max_len - 1), dtype=torch.float32)

    ids[0, :len(chosen)] = torch.tensor(chosen, dtype=torch.long)
    mask[0, prompt_len - 1:len(chosen) - 1] = 1.0

    ids[1, :len(rejected)] = torch.tensor(rejected, dtype=torch.long)
    mask[1, prompt_len - 1:len(rejected) - 1] = 1.0

    raw_tokens = len(chosen) + len(rejected)
    return ids.to(device, non_blocking=True), mask.to(device, non_blocking=True), raw_tokens


# ---------------------------------------------------------------------------
# DDP-Safe Chunked Token Log-Probabilities
# ---------------------------------------------------------------------------

def ddp_token_logprobs(
    model: torch.nn.Module,
    raw_model: torch.nn.Module,
    input_ids: torch.Tensor,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Compute ``out[:, t] = log p(x[:, t+1] | x[:, :t+1])`` as FP32 ``[B, L-1]`` through DDP."""
    hidden = model(input_ids, return_hidden=True, compute_logits=False)["hidden"]
    batch, length, width = hidden.shape
    if length < 2:
        return hidden.new_zeros((batch, 0), dtype=torch.float32)
    flat_h = hidden[:, :-1].reshape(-1, width)
    flat_y = input_ids[:, 1:].reshape(-1)
    head = raw_model.lm_head
    pieces = []
    for start in range(0, flat_h.size(0), chunk_size):
        h = flat_h[start:start + chunk_size]
        y = flat_y[start:start + chunk_size]
        if torch.is_grad_enabled() and h.requires_grad:
            pieces.append(checkpoint(_chunk_token_logprob, head, h, y, use_reentrant=False))
        else:
            pieces.append(_chunk_token_logprob(head, h, y))
    return torch.cat(pieces).view(batch, length - 1)


def compute_pair_dpo_loss(
    policy_model: torch.nn.Module,
    raw_policy: torch.nn.Module,
    ref_model: torch.nn.Module,
    pair_ids: torch.Tensor,
    resp_mask: torch.Tensor,
    beta: float,
    length_norm: bool,
    sft_loss_weight: float,
    use_amp: bool,
    chunk_size: int = 512,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run one batched ``[2, L]`` DPO forward and return ``(loss, detached_metrics)``."""
    device = pair_ids.device
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        pol_tok = ddp_token_logprobs(policy_model, raw_policy, pair_ids, chunk_size=chunk_size).float()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        ref_tok = ddp_token_logprobs(ref_model, ref_model, pair_ids, chunk_size=chunk_size).float()

    pol_seq = response_logprob(pol_tok, resp_mask, length_norm=length_norm)
    ref_seq = response_logprob(ref_tok, resp_mask, length_norm=length_norm)
    pol_c, pol_r = pol_seq[0:1], pol_seq[1:2]
    ref_c, ref_r = ref_seq[0:1], ref_seq[1:2]

    loss_dpo = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=beta)
    chosen_nll = -masked_mean(pol_tok[0], resp_mask[0])
    total_loss = loss_dpo + float(sft_loss_weight) * chosen_nll if sft_loss_weight > 0.0 else loss_dpo

    metrics = dpo_metrics(pol_c, pol_r, ref_c, ref_r, beta=beta)
    metrics["dpo_loss"] = float(loss_dpo.detach())
    metrics["chosen_nll"] = float(chosen_nll.detach())
    metrics["kl_chosen_k3"] = float(masked_mean(k3_kl(pol_tok[0].detach(), ref_tok[0]), resp_mask[0]))
    return total_loss, metrics


# ---------------------------------------------------------------------------
# Held-Out Preference Validation
# ---------------------------------------------------------------------------

def load_preference_validation(
    val_path: Path,
    max_pair_len: int,
    max_pairs: int,
    seed: int,
) -> List[Tuple[List[int], List[int], int]]:
    rows = []
    with val_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            c, r, p = row.get("chosen_ids"), row.get("rejected_ids"), int(row.get("prompt_len", 0))
            if not c or not r or p < 1 or len(c) <= p or len(r) <= p or c == r:
                continue
            if max(len(c), len(r)) > max_pair_len:
                continue
            rows.append((c, r, p))
    if len(rows) > max_pairs:
        rng = random.Random(seed + 31337)
        rng.shuffle(rows)
        rows = rows[:max_pairs]
    return rows


@torch.no_grad()
def evaluate_dpo_validation(
    raw_policy: torch.nn.Module,
    ref_model: torch.nn.Module,
    val_rows: Sequence[Tuple[List[int], List[int], int]],
    pad_token_id: int,
    max_pair_len: int,
    beta: float,
    length_norm: bool,
    sft_loss_weight: float,
    device: torch.device,
    use_amp: bool,
    rank: int,
    world_size: int,
    distributed: bool,
) -> Optional[dict]:
    if not val_rows:
        return None
    was_training = raw_policy.training
    raw_policy.eval()

    # [count, dpo_loss, chosen_nll, reward_chosen, reward_rejected, reward_margin, reward_acc, kl_chosen_k3]
    stats = torch.zeros(8, device=device, dtype=torch.float64)
    for i in range(rank, len(val_rows), world_size):
        chosen, rejected, prompt_len = val_rows[i]
        m_len = bucket_length(max(len(chosen), len(rejected)), max_pair_len)
        ids = torch.full((2, m_len), int(pad_token_id), dtype=torch.long, device=device)
        mask = torch.zeros((2, m_len - 1), dtype=torch.float32, device=device)
        ids[0, :len(chosen)] = torch.tensor(chosen, dtype=torch.long, device=device)
        mask[0, prompt_len - 1:len(chosen) - 1] = 1.0
        ids[1, :len(rejected)] = torch.tensor(rejected, dtype=torch.long, device=device)
        mask[1, prompt_len - 1:len(rejected) - 1] = 1.0

        _, metrics = compute_pair_dpo_loss(
            raw_policy, raw_policy, ref_model, ids, mask,
            beta=beta, length_norm=length_norm, sft_loss_weight=sft_loss_weight, use_amp=use_amp,
        )
        stats[0] += 1.0
        stats[1] += metrics["dpo_loss"]
        stats[2] += metrics["chosen_nll"]
        stats[3] += metrics["reward_chosen"]
        stats[4] += metrics["reward_rejected"]
        stats[5] += metrics["reward_margin"]
        stats[6] += metrics["reward_acc"]
        stats[7] += metrics["kl_chosen_k3"]

    if distributed:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    raw_policy.train(was_training)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    n = max(1.0, float(stats[0]))
    return {
        "pairs": int(stats[0]),
        "val_dpo_loss": round(float(stats[1]) / n, 6),
        "val_chosen_nll": round(float(stats[2]) / n, 6),
        "val_reward_chosen": round(float(stats[3]) / n, 6),
        "val_reward_rejected": round(float(stats[4]) / n, 6),
        "val_reward_margin": round(float(stats[5]) / n, 6),
        "val_reward_acc": round(float(stats[6]) / n, 6),
        "val_kl_chosen_k3": round(float(stats[7]) / n, 6),
    }


# ---------------------------------------------------------------------------
# Atomic Checkpointing & Resume
# ---------------------------------------------------------------------------

def _step_number(path: Path) -> int:
    try:
        return int(path.name.split("_", 1)[1])
    except (IndexError, ValueError):
        return -1


def find_latest_dpo_step(out_dir: Path) -> Optional[Path]:
    steps = [
        d for d in out_dir.glob("step_*")
        if d.is_dir() and _step_number(d) >= 0 and (d / "COMPLETE").is_file()
    ]
    if not steps:
        return None
    steps.sort(key=_step_number)
    return steps[-1]


def save_dpo_checkpoint(
    out_dir: Path,
    step_name: str,
    raw_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    train_state: dict,
    meta_payload: dict,
    is_best: bool = False,
    keep_last: int = 3,
) -> Path:
    target = out_dir / step_name
    tmp = out_dir / f".tmp_{step_name}_{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        atomic_save(raw_model.state_dict(), tmp / MODEL_FILE)
        atomic_save({
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            **train_state,
        }, tmp / TRAIN_STATE_FILE)
        write_alignment_meta(tmp, "dpo", meta_payload)
        complete_path = tmp / "COMPLETE"
        complete_path.write_text(f"update={train_state['update']}\n", encoding="utf-8")
        with complete_path.open("rb") as h:
            os.fsync(h.fileno())
        if target.exists():
            shutil.rmtree(target)
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            shutil.rmtree(tmp)
        raise

    if is_best:
        best_dir = out_dir / "best"
        best_tmp = out_dir / f".tmp_best_{os.getpid()}"
        if best_tmp.exists():
            shutil.rmtree(best_tmp)
        best_tmp.mkdir(parents=True, exist_ok=True)
        for fn in (MODEL_FILE, ALIGNMENT_META, "COMPLETE"):
            os.link(target / fn, best_tmp / fn)
        if best_dir.exists():
            shutil.rmtree(best_dir)
        os.replace(best_tmp, best_dir)

    if keep_last > 0:
        steps = sorted(
            (d for d in out_dir.glob("step_*") if d.is_dir() and _step_number(d) >= 0 and (d / "COMPLETE").is_file()),
            key=_step_number,
        )
        for old in steps[:-keep_last]:
            shutil.rmtree(old)
    return target


# ---------------------------------------------------------------------------
# CLI & Main Loop
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mini Kimi K3 Multi-GPU (DDP) DPO Trainer")
    p.add_argument("--checkpoint", required=True, help="SFT causal LM checkpoint (e.g. alignment-sft-v2/best)")
    p.add_argument("--alignment-manifest",
                   default="/data/mini-k3/data/sft-v2/MANIFEST.json")
    p.add_argument("--source", default="ultrafeedback", help="Audited preference source in manifest")
    p.add_argument("--output_dir", default="/data/mini-k3/checkpoints/alignment-dpo")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--sequence_length", type=int, default=None)
    p.add_argument("--max_pair_length", type=int, default=3072,
                   help="Skip preference pairs whose max(len(chosen), len(rejected)) exceeds this limit")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max_updates", type=int, default=None)
    p.add_argument("--grad_accum_steps", type=int, default=16, help="Pairs per rank per optimizer update")
    p.add_argument("--peak_lr", type=float, default=5e-6)
    p.add_argument("--min_lr_frac", type=float, default=0.10)
    p.add_argument("--warmup_frac", type=float, default=0.10)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--dpo_beta", type=float, default=0.1)
    p.add_argument("--dpo_length_norm", action="store_true")
    p.add_argument("--sft_loss_weight", type=float, default=0.0,
                   help="Optional chosen-response NLL anchor weight (e.g. 0.05 prevents log-prob collapse)")
    p.add_argument("--chunk_size", type=int, default=512, help="Vocab-head chunk size for token_logprobs")
    p.add_argument("--pad_token_id", type=int, default=163839)
    p.add_argument("--eval_interval", type=int, default=100)
    p.add_argument("--save_interval", type=int, default=200)
    p.add_argument("--keep_last", type=int, default=3)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--val_max_pairs", type=int, default=300)
    p.add_argument("--index_cache_dir", default="/data/mini-k3/tmp")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--frozen_dtype", choices=("fp16", "fp32"), default="fp16")
    p.add_argument("--no_balancer", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.resume and args.overwrite:
        raise ValueError("Cannot combine --resume and --overwrite")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1

    torch.manual_seed(args.seed)
    random.seed(args.seed + rank)
    np.random.seed((args.seed + rank) % (2**32 - 1))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("Distributed DPO requires CUDA")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=60))
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    frozen_fp16 = bool(args.frozen_dtype == "fp16" and device.type == "cuda")

    try:
        info = resolve_checkpoint(args.checkpoint)
        cfg = config_for_checkpoint(info)
        seq_len = int(args.sequence_length or info.sequence_length or DEFAULT_CONFIG.sequence_length)
        if info.sequence_length is not None and seq_len > info.sequence_length:
            raise ValueError(
                f"--sequence_length {seq_len} exceeds base checkpoint trained length {info.sequence_length}"
            )
        cfg.sequence_length = seq_len
        max_pair_len = min(int(args.max_pair_length), seq_len)

        verified = verify_preference_source(args.alignment_manifest, args.source, cfg.vocab_size)

        out_dir = Path(args.output_dir).resolve()
        if not args.resume:
            if rank == 0:
                check_output_dir(out_dir, "dpo", args.overwrite, (info.directory,))
                out_dir.mkdir(parents=True, exist_ok=True)
        else:
            if not out_dir.is_dir():
                raise FileNotFoundError(f"--resume requested but {out_dir} does not exist")
            if (out_dir / "meta.pt").exists():
                raise ValueError(f"{out_dir} looks like a pretraining checkpoint directory")
        if distributed:
            dist.barrier()

        cache_dir = Path(args.index_cache_dir) if args.index_cache_dir else None
        idx_data = load_or_build_preference_index(
            Path(verified["train_path"]),
            verified["train_sha256"],
            max_pair_len=max_pair_len,
            cache_dir=cache_dir,
            is_rank0=(rank == 0),
            distributed=distributed,
        )
        entries = idx_data["entries"]
        if not entries:
            raise ValueError("No valid preference pairs remained after filtering")

        tuples = build_dpo_ddp_schedule(
            entries, epochs=args.epochs, world_size=world_size, seed=args.seed, max_pair_len=max_pair_len
        )
        ga = max(1, int(args.grad_accum_steps))
        schedule_updates = len(tuples) // ga
        if schedule_updates < 1:
            raise ValueError(f"Not enough synchronized pairs ({len(tuples)}) for grad_accum_steps={ga}")
        total_updates = schedule_updates if args.max_updates is None else min(schedule_updates, int(args.max_updates))

        val_rows = (
            load_preference_validation(
                Path(verified["validation"]["path"]),
                max_pair_len=max_pair_len,
                max_pairs=args.val_max_pairs,
                seed=args.seed,
            )
            if verified.get("validation")
            else []
        )

        run_signature = {
            "mode": "dpo",
            "base_checkpoint": str(info.model_file),
            "sequence_length": seq_len,
            "max_pair_length": max_pair_len,
            "source": verified["source"],
            "train_sha256": verified["train_sha256"],
            "epochs": args.epochs,
            "world_size": world_size,
            "grad_accum_steps": ga,
            "peak_lr": args.peak_lr,
            "min_lr_frac": args.min_lr_frac,
            "warmup_frac": args.warmup_frac,
            "dpo_beta": args.dpo_beta,
            "dpo_length_norm": args.dpo_length_norm,
            "sft_loss_weight": args.sft_loss_weight,
            "seed": args.seed,
            "schedule_updates": schedule_updates,
        }

        raw_policy, _, _ = load_causal_model(args.checkpoint, device=device, config=cfg)
        raw_policy.train()
        ref_model, _, _ = load_causal_model(args.checkpoint, device=None, config=cfg)
        ref_model = prepare_frozen(ref_model, device, frozen_fp16)

        policy = (
            DDP(
                raw_policy,
                device_ids=[local_rank],
                broadcast_buffers=False,
                find_unused_parameters=True,
                gradient_as_bucket_view=True,
            )
            if distributed
            else raw_policy
        )

        trainable = [p for p in raw_policy.parameters() if p.requires_grad]
        optimizer = build_optimizer(
            trainable,
            lr=args.peak_lr,
            weight_decay=args.weight_decay,
            muon_update_scale=cfg.muon_update_scale,
        )
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_amp)
        balancer = None if args.no_balancer else NoAuxBalancer(raw_policy)
        spike_guard = SpikeGuard(max_consecutive_skips=12)

        start_update = 0
        best_val_dpo = float("inf")
        best_update = -1
        total_pairs_seen = 0
        total_tokens_seen = 0

        if args.resume:
            latest = find_latest_dpo_step(out_dir)
            if latest is None:
                raise FileNotFoundError(f"--resume requested but no COMPLETE step_* found in {out_dir}")
            saved_state = torch.load(latest / TRAIN_STATE_FILE, map_location="cpu", weights_only=False)
            if saved_state.get("run_signature") != run_signature:
                raise ValueError("Run signature mismatch when resuming DPO")
            raw_policy.load_state_dict(
                torch.load(latest / MODEL_FILE, map_location=device, weights_only=False), strict=True
            )
            optimizer.load_state_dict(saved_state["optimizer"])
            scaler.load_state_dict(saved_state["scaler"])
            start_update = int(saved_state["update"]) + 1
            best_val_dpo = float(saved_state.get("best_val_dpo", float("inf")))
            best_update = int(saved_state.get("best_update", -1))
            total_pairs_seen = int(saved_state.get("pairs_seen", 0))
            total_tokens_seen = int(saved_state.get("tokens_seen", 0))
            if rank == 0:
                print(f"[*] Resumed DPO from {latest} -> next update {start_update}/{total_updates} "
                      f"(best_val_dpo={best_val_dpo:.4f} @ {best_update})")

        if rank == 0:
            st = idx_data["stats"]
            print("=" * 80)
            print(f" Mini Kimi K3 Multi-GPU DPO | World={world_size} | SeqLimit={seq_len} | MaxPair={max_pair_len}")
            print(f" Base:   {info.model_file}")
            print(f" Output: {out_dir}")
            print(f" Data:   {verified['source']} ({st['kept_rows']:,} / {st['total_rows']:,} pairs kept, "
                  f"skipped>{max_pair_len}: {st['skipped_too_long']:,}, invalid: {st['skipped_invalid']:,})")
            print(f" Schedule: updates {start_update}..{total_updates} (full={schedule_updates}) | "
                  f"GA={ga} ({ga * world_size} pairs/update) | beta={args.dpo_beta} | "
                  f"len_norm={args.dpo_length_norm} | sft_w={args.sft_loss_weight}")
            print(f" LR: peak={args.peak_lr:.2e} -> min={args.peak_lr * args.min_lr_frac:.2e} | "
                  f"warmup={max(1, int(round(schedule_updates * args.warmup_frac)))} steps | "
                  f"val_pairs={len(val_rows)} | no_balancer={args.no_balancer}")
            print("=" * 80, flush=True)

        base_meta = {
            "base_checkpoint": str(info.model_file),
            "sequence_length": seq_len,
            "max_pair_length": max_pair_len,
            "dataset": verified,
            "index_stats": idx_data["stats"],
            "run_signature": run_signature,
            "args": {k: v for k, v in vars(args).items()},
        }

        if start_update == 0 and val_rows:
            v0 = evaluate_dpo_validation(
                raw_policy, ref_model, val_rows, args.pad_token_id, max_pair_len,
                args.dpo_beta, args.dpo_length_norm, args.sft_loss_weight,
                device, use_amp, rank, world_size, distributed,
            )
            if rank == 0 and v0 is not None:
                print(
                    f"[*] Validation @ init (before update 0): dpo_loss={v0['val_dpo_loss']:.4f} | "
                    f"acc={v0['val_reward_acc']*100:.1f}% | margin={v0['val_reward_margin']:+.4f} | "
                    f"chosen_nll={v0['val_chosen_nll']:.4f} | kl={v0['val_kl_chosen_k3']:.4f}",
                    flush=True,
                )

        fh = Path(verified["train_path"]).open("rb")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        interval_t0 = time.time()
        interval_tokens = 0

        try:
            for update in range(start_update, total_updates):
                lr = cosine_warmup_lr(
                    update, schedule_updates, args.peak_lr, args.warmup_frac, args.min_lr_frac
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                step_tuples = tuples[update * ga:(update + 1) * ga]
                rank_entries = [tup[rank] for tup in step_tuples]

                optimizer.zero_grad(set_to_none=True)
                # [loss, dpo_loss, chosen_nll, r_c, r_r, margin, acc, kl, raw_tok]
                sums = torch.zeros(9, device=device, dtype=torch.float64)

                for micro_i, entry in enumerate(rank_entries):
                    pair_ids, resp_mask, raw_tok = collate_preference_pair(
                        entry, fh, args.pad_token_id, device, max_pair_len
                    )
                    is_last = (micro_i == len(rank_entries) - 1)
                    sync_ctx = nullcontext() if (not distributed or is_last) else policy.no_sync()
                    with sync_ctx:
                        loss, metrics = compute_pair_dpo_loss(
                            policy, raw_policy, ref_model, pair_ids, resp_mask,
                            beta=args.dpo_beta,
                            length_norm=args.dpo_length_norm,
                            sft_loss_weight=args.sft_loss_weight,
                            use_amp=use_amp,
                            chunk_size=args.chunk_size,
                        )
                        scaler.scale(loss / len(rank_entries)).backward()
                    sums[0] += float(loss.detach())
                    sums[1] += metrics["dpo_loss"]
                    sums[2] += metrics["chosen_nll"]
                    sums[3] += metrics["reward_chosen"]
                    sums[4] += metrics["reward_rejected"]
                    sums[5] += metrics["reward_margin"]
                    sums[6] += metrics["reward_acc"]
                    sums[7] += metrics["kl_chosen_k3"]
                    sums[8] += float(raw_tok)
                    del loss, pair_ids, resp_mask

                if distributed:
                    dist.all_reduce(sums, op=dist.ReduceOp.SUM)
                global_pairs = float(len(rank_entries) * world_size)
                m_loss = float(sums[0]) / global_pairs
                m_dpo = float(sums[1]) / global_pairs
                m_nll = float(sums[2]) / global_pairs
                m_rc = float(sums[3]) / global_pairs
                m_rr = float(sums[4]) / global_pairs
                m_margin = float(sums[5]) / global_pairs
                m_acc = float(sums[6]) / global_pairs
                m_kl = float(sums[7]) / global_pairs
                global_raw_tok = int(sums[8])

                scaler.unscale_(optimizer)
                grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable, max_norm=args.max_grad_norm)
                nonfinite_t = (~torch.isfinite(grad_norm_t)).to(torch.int32).reshape(1)
                if distributed:
                    dist.all_reduce(nonfinite_t, op=dist.ReduceOp.MAX)
                nonfinite = bool(nonfinite_t.item())
                grad_norm = float(grad_norm_t)

                skip_update = False
                skip_reason = ""
                if nonfinite:
                    skip_update, skip_reason = spike_guard.record_skip(
                        f"non-finite gradient (norm={grad_norm}, scale={scaler.get_scale():.0f})", update
                    )
                if skip_update:
                    if rank == 0:
                        print(f"[!] Update {update} SKIPPED: {skip_reason}", flush=True)
                    abort = spike_guard.abort_reason()
                    if abort:
                        raise RuntimeError(f"Aborting DPO: {abort}; last reason: {skip_reason}")
                    optimizer.zero_grad(set_to_none=True)
                else:
                    scaler.step(optimizer)
                    spike_guard.record_ok(update)
                scaler.update()

                if balancer is not None:
                    balancer.step()
                total_pairs_seen += int(global_pairs)
                total_tokens_seen += global_raw_tok
                interval_tokens += global_raw_tok

                is_final = (update == total_updates - 1)
                is_eval = bool(val_rows) and (
                    (args.eval_interval > 0 and (update + 1) % args.eval_interval == 0)
                    or (args.save_interval > 0 and (update + 1) % args.save_interval == 0)
                    or is_final
                )
                is_save = (args.save_interval > 0 and (update + 1) % args.save_interval == 0) or is_final
                is_log = (update < 2) or ((update + 1) % args.log_interval == 0) or is_final or is_eval

                if is_log:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    mem = torch.zeros(2, device=device, dtype=torch.float64)
                    if device.type == "cuda":
                        mem[0] = torch.cuda.max_memory_allocated(device)
                        mem[1] = torch.cuda.max_memory_reserved(device)
                        if distributed:
                            dist.all_reduce(mem, op=dist.ReduceOp.MAX)
                        torch.cuda.reset_peak_memory_stats(device)
                    elapsed = max(1e-6, time.time() - interval_t0)
                    tok_s = interval_tokens / elapsed
                    interval_t0 = time.time()
                    interval_tokens = 0
                    if rank == 0:
                        print(
                            f"[DPO {update+1:04d}/{total_updates}] loss {m_loss:.4f} | dpo {m_dpo:.4f} | "
                            f"nll {m_nll:.4f} | acc {m_acc*100:5.1f}% | margin {m_margin:+.4f} "
                            f"(c={m_rc:+.3f}/r={m_rr:+.3f}) | kl {m_kl:.4f} | lr {lr:.2e} | "
                            f"gnorm {grad_norm:.3f} | tok/s {tok_s:,.0f} | "
                            f"mem {mem[0]/GIB:.2f}/{mem[1]/GIB:.2f} GiB | skips {spike_guard.total_skips}",
                            flush=True,
                        )

                val_report = None
                is_best = False
                if is_eval:
                    val_report = evaluate_dpo_validation(
                        raw_policy, ref_model, val_rows, args.pad_token_id, max_pair_len,
                        args.dpo_beta, args.dpo_length_norm, args.sft_loss_weight,
                        device, use_amp, rank, world_size, distributed,
                    )
                    if val_report is not None:
                        if val_report["val_dpo_loss"] < best_val_dpo:
                            best_val_dpo = val_report["val_dpo_loss"]
                            best_update = update
                            is_best = True
                        if rank == 0:
                            star = " [NEW BEST]" if is_best else ""
                            print(
                                f"[*] Validation @ update {update+1}: dpo_loss={val_report['val_dpo_loss']:.4f} | "
                                f"acc={val_report['val_reward_acc']*100:.1f}% | "
                                f"margin={val_report['val_reward_margin']:+.4f} | "
                                f"chosen_nll={val_report['val_chosen_nll']:.4f} | "
                                f"kl={val_report['val_kl_chosen_k3']:.4f}{star}",
                                flush=True,
                            )

                if is_save or is_best:
                    if distributed:
                        dist.barrier()
                    if rank == 0:
                        meta_step = dict(base_meta)
                        meta_step.update({
                            "update": update,
                            "updates_completed": update + 1,
                            "pairs_seen": total_pairs_seen,
                            "tokens_seen": total_tokens_seen,
                            "best_val_dpo": best_val_dpo if math.isfinite(best_val_dpo) else None,
                            "best_update": best_update if best_update >= 0 else None,
                            "validation": val_report,
                        })
                        train_state = {
                            "update": update,
                            "best_val_dpo": best_val_dpo,
                            "best_update": best_update,
                            "pairs_seen": total_pairs_seen,
                            "tokens_seen": total_tokens_seen,
                            "run_signature": run_signature,
                        }
                        saved_dir = save_dpo_checkpoint(
                            out_dir=out_dir,
                            step_name=f"step_{update+1:06d}",
                            raw_model=raw_policy,
                            optimizer=optimizer,
                            scaler=scaler,
                            train_state=train_state,
                            meta_payload=meta_step,
                            is_best=is_best,
                            keep_last=args.keep_last,
                        )
                        print(f"[*] Saved DPO checkpoint: {saved_dir}" + (" (+ best/)" if is_best else ""), flush=True)
                    if distributed:
                        dist.barrier()
        finally:
            fh.close()

        if distributed:
            dist.barrier()
        if rank == 0:
            atomic_save(raw_policy.state_dict(), out_dir / MODEL_FILE)
            final_meta = dict(base_meta)
            final_meta.update({
                "updates_completed": total_updates,
                "pairs_seen": total_pairs_seen,
                "tokens_seen": total_tokens_seen,
                "best_val_dpo": best_val_dpo if math.isfinite(best_val_dpo) else None,
                "best_update": best_update if best_update >= 0 else None,
                "total_skips": spike_guard.total_skips,
            })
            write_alignment_meta(out_dir, "dpo", final_meta)
            print("=" * 80)
            print(f" DPO Complete! Updates={total_updates} | Pairs={total_pairs_seen:,} | "
                  f"Tokens={total_tokens_seen:,} | Skips={spike_guard.total_skips}")
            print(f" Final artifact: {out_dir / MODEL_FILE}")
            if (out_dir / "best" / MODEL_FILE).is_file():
                print(f" Best artifact:  {out_dir / 'best' / MODEL_FILE} (val_dpo_loss={best_val_dpo:.4f} @ update {best_update+1})")
            print("=" * 80, flush=True)
        if distributed:
            dist.barrier()
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
