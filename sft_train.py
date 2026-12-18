"""
Production Multi-GPU (DDP) Supervised Fine-Tuning (SFT) for Mini Kimi K3.

Key properties (aligned with AGENTS.md & TRAINING_PLAN.md):
- Audited-only provenance: verifies every source's train.jsonl AND validation.jsonl
  size, SHA256, schema, vocab_size, and tokenizer_fingerprint against alignment.json.
- No destructive truncation: rows exceeding --sequence_length (or with 0 supervised
  labels) are skipped and counted instead of slicing off prompts or EOS endings.
- Balanced multi-source mixing (e.g. openhermes:all openassistant:all openr1:10000).
- Length-bucketed right-padded micro-batches (zero cross-conversation KDA/CSA2
  contamination), grouped into length-matched world_size tuples for straggler-free
  3-GPU DDP, with exact global supervised-token-weighted loss accumulation.
- Linear warmup + cosine LR decay for HybridOptimizer (Muon + AdamW), FP16 autocast
  + GradScaler, SpikeGuard / non-finite gradient skipping, and NoAuxBalancer.
- Periodic multi-source held-out validation, atomic step_XXXXXX/ checkpoints with
  COMPLETE markers, macro-val-LM best/ tracking, clean --resume, and top-level
  model.pt + alignment_meta.json compatible with alignment_models / chat / eval / RL.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import datetime
import hashlib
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

GIB = float(1 << 30)
TRAIN_STATE_FILE = "train_state.pt"
LENGTH_BUCKETS = (256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384)


def bucket_length(length: int, seq_len: int) -> int:
    """Round sequence length up to a fixed bucket width (<= seq_len) to prevent CUDA allocator fragmentation."""
    if seq_len < LENGTH_BUCKETS[0]:
        return length
    for b in LENGTH_BUCKETS:
        if length <= b:
            return min(b, seq_len)
    return min(length, seq_len)


# ---------------------------------------------------------------------------
# Schedule & Source Specs
# ---------------------------------------------------------------------------

def cosine_warmup_lr(
    step: int,
    total_steps: int,
    peak_lr: float,
    warmup_frac: float = 0.08,
    min_lr_frac: float = 0.10,
) -> float:
    """Linear warmup followed by cosine decay down to peak_lr * min_lr_frac."""
    if total_steps <= 1:
        return peak_lr
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    if warmup_steps >= total_steps:
        return peak_lr * (step + 1) / total_steps
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps - 1)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_lr_frac + (1.0 - min_lr_frac) * cosine)


def parse_source_specs(specs: Sequence[str]) -> List[Tuple[str, Optional[int]]]:
    """Parse ``['openhermes:all', 'openr1:10000']`` -> ``[('openhermes', None), ('openr1', 10000)]``."""
    parsed: List[Tuple[str, Optional[int]]] = []
    seen = set()
    for raw in specs:
        if ":" in raw:
            name, cap_str = raw.split(":", 1)
        else:
            name, cap_str = raw, "all"
        name = name.strip()
        cap_str = cap_str.strip().lower()
        if not name:
            raise ValueError(f"Empty source name in spec {raw!r}")
        if name in seen:
            raise ValueError(f"Duplicate source {name!r} in --sources")
        seen.add(name)
        if cap_str in ("all", "", "none", "-1"):
            cap = None
        else:
            cap = int(cap_str)
            if cap < 1:
                raise ValueError(f"Source cap must be >= 1 or 'all', got {raw!r}")
        parsed.append((name, cap))
    if not parsed:
        raise ValueError("At least one source must be provided via --sources")
    return parsed


def verify_sft_sources(
    manifest_path: str | Path,
    source_specs: Sequence[Tuple[str, Optional[int]]],
    vocab_size: int,
) -> List[dict]:
    """Verify every requested SFT source's train & validation files against alignment.json."""
    manifest_path = Path(manifest_path).resolve()
    manifest = _read_manifest(manifest_path, vocab_size)
    sources = manifest.get("sources", {})
    verified = []
    for name, cap in source_specs:
        if name not in sources:
            raise AlignmentReadinessError(f"SFT source {name!r} not found in {manifest_path}")
        info = sources[name]
        if info.get("status") != "complete" or info.get("kind") != "sft":
            raise AlignmentReadinessError(f"Source {name!r} is not a complete SFT source")
        files_by_split = {item.get("split"): item for item in info.get("files", [])}
        if "train" not in files_by_split:
            raise AlignmentReadinessError(f"Source {name!r} has no audited train split")
        train_item = files_by_split["train"]
        train_path = Path(train_item["path"]).resolve()
        evidence = check_alignment_jsonl(manifest_path, train_path, "sft", vocab_size)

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

        verified.append({
            "source": name,
            "max_docs": cap,
            "train_path": str(train_path),
            "train_sha256": evidence["jsonl_sha256"],
            "validation": val_info,
            "tokenizer_fingerprint": evidence["tokenizer_fingerprint"],
            "manifest_sha256": evidence["manifest_sha256"],
        })
    return verified


# ---------------------------------------------------------------------------
# Byte-Offset Indexing & Length-Bucketed DDP Batch Scheduling
# ---------------------------------------------------------------------------

def _scan_jsonl_index(path: Path, seq_len: int) -> dict:
    """Scan an audited SFT JSONL file; keep only complete rows within seq_len with >=1 supervised token."""
    entries: List[List[int]] = []  # [byte_offset, seq_length, sup_tokens]
    total_rows = 0
    skipped_too_long = 0
    skipped_short_or_empty = 0
    kept_tokens = 0
    kept_sup_tokens = 0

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
            ids = row["input_ids"]
            labels = row["labels"]
            L = len(ids)
            if L != len(labels) or L < 2:
                skipped_short_or_empty += 1
                continue
            if L > seq_len:
                skipped_too_long += 1
                continue
            sup = sum(1 for x in labels[1:] if x != -100)
            if sup < 1:
                skipped_short_or_empty += 1
                continue
            entries.append([offset, L, sup])
            kept_tokens += L
            kept_sup_tokens += sup

    return {
        "entries": entries,
        "stats": {
            "total_rows": total_rows,
            "kept_rows": len(entries),
            "skipped_too_long": skipped_too_long,
            "skipped_short_or_empty": skipped_short_or_empty,
            "kept_tokens": kept_tokens,
            "kept_sup_tokens": kept_sup_tokens,
        },
    }


def load_or_build_source_index(
    path: Path,
    file_sha256: str,
    seq_len: int,
    cache_dir: Optional[Path] = None,
    is_rank0: bool = True,
    distributed: bool = False,
) -> dict:
    """Build (on rank 0) or load cached byte-offset index keyed by (file_sha256, seq_len)."""
    cache_file = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"sft_index_{file_sha256[:16]}_L{seq_len}.json"

    if cache_file is not None:
        if is_rank0 and not cache_file.is_file():
            data = _scan_jsonl_index(path, seq_len)
            data["file_sha256"] = file_sha256
            data["sequence_length"] = seq_len
            tmp = cache_file.with_suffix(".json.incomplete")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, cache_file)
        if distributed:
            dist.barrier()
        loaded = json.loads(cache_file.read_text(encoding="utf-8"))
        if loaded.get("file_sha256") != file_sha256 or loaded.get("sequence_length") != seq_len:
            raise RuntimeError(f"Index cache mismatch in {cache_file}")
        return loaded

    return _scan_jsonl_index(path, seq_len)


def select_training_records(
    verified_sources: Sequence[dict],
    source_indices: Sequence[dict],
    seed: int,
) -> Tuple[List[Tuple[int, int, int, int]], List[dict]]:
    """Select deterministic records: list of (source_idx, offset, length, sup_tokens)."""
    selected: List[Tuple[int, int, int, int]] = []
    summary = []
    for src_idx, (src, idx_data) in enumerate(zip(verified_sources, source_indices)):
        entries = list(idx_data["entries"])
        cap = src["max_docs"]
        if cap is not None and len(entries) > cap:
            rng = random.Random(seed + 7919 * (src_idx + 1))
            rng.shuffle(entries)
            entries = entries[:cap]
        sel_tokens = sum(e[1] for e in entries)
        sel_sup = sum(e[2] for e in entries)
        for offset, length, sup in entries:
            selected.append((src_idx, offset, length, sup))
        summary.append({
            "source": src["source"],
            **idx_data["stats"],
            "selected_rows": len(entries),
            "selected_tokens": sel_tokens,
            "selected_sup_tokens": sel_sup,
        })
    return selected, summary


def build_ddp_microbatch_schedule(
    records: Sequence[Tuple[int, int, int, int]],
    epochs: float,
    world_size: int,
    max_tokens_per_microbatch: int,
    max_batch_size: int,
    seed: int,
    seq_len: int = 8192,
    megabatch_size: int = 4096,
) -> List[List[List[Tuple[int, int, int, int]]]]:
    """
    Build deterministic list of synchronized DDP micro-steps.

    Returns ``tuples`` where each element is a list of ``world_size`` micro-batches
    (one per rank) of closely matched padded token count, shuffled globally across
    sources and lengths so every optimizer step sees a balanced mixture.
    """
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    full_epochs = int(math.floor(epochs))
    frac_epoch = epochs - full_epochs
    epoch_specs = [(ep, 1.0) for ep in range(full_epochs)]
    if frac_epoch > 1e-9:
        epoch_specs.append((full_epochs, frac_epoch))

    all_tuples: List[List[List[Tuple[int, int, int, int]]]] = []
    for ep_idx, frac in epoch_specs:
        pool = list(records)
        rng = random.Random(seed + 104729 * (ep_idx + 1))
        rng.shuffle(pool)
        if frac < 1.0:
            take = max(world_size, int(round(len(pool) * frac)))
            pool = pool[:take]

        # Sort inside mega-batches by sequence length and greedily pack micro-batches
        microbatches: List[Tuple[int, List[Tuple[int, int, int, int]]]] = []
        for start in range(0, len(pool), megabatch_size):
            chunk = sorted(pool[start:start + megabatch_size], key=lambda x: x[2])
            cur: List[Tuple[int, int, int, int]] = []
            cur_max = 0
            for rec in chunk:
                rec_len = rec[2]
                if not cur:
                    cur = [rec]
                    cur_max = rec_len
                else:
                    new_max = max(cur_max, rec_len)
                    padded_w = bucket_length(new_max, seq_len)
                    if len(cur) < max_batch_size and padded_w * (len(cur) + 1) <= max_tokens_per_microbatch:
                        cur.append(rec)
                        cur_max = new_max
                    else:
                        microbatches.append((bucket_length(cur_max, seq_len) * len(cur), cur))
                        cur = [rec]
                        cur_max = rec_len
            if cur:
                microbatches.append((bucket_length(cur_max, seq_len) * len(cur), cur))

        # Sort micro-batches by padded token cost so each world_size-tuple is length-balanced
        microbatches.sort(key=lambda pair: (pair[0], max(r[2] for r in pair[1])))
        usable = (len(microbatches) // world_size) * world_size
        ep_tuples = [
            [microbatches[i + r][1] for r in range(world_size)]
            for i in range(0, usable, world_size)
        ]
        # Shuffle tuples globally so each optimizer step mixes short/long and all sources
        rng_tup = random.Random(seed + 65537 * (ep_idx + 1))
        rng_tup.shuffle(ep_tuples)
        all_tuples.extend(ep_tuples)

    return all_tuples


def collate_sft_microbatch(
    records: Sequence[Tuple[int, int, int, int]],
    file_handles: Sequence,
    pad_token_id: int,
    device: torch.device,
    seq_len: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Read rows by byte offset and right-pad to a fixed length bucket."""
    seqs_ids = []
    seqs_labels = []
    raw_tokens = 0
    sup_tokens = 0
    for src_idx, offset, _expected_len, _expected_sup in records:
        fh = file_handles[src_idx]
        fh.seek(offset)
        row = json.loads(fh.readline().decode("utf-8"))
        ids = row["input_ids"]
        labs = row["labels"]
        seqs_ids.append(ids)
        seqs_labels.append(labs)
        raw_tokens += len(ids)
        sup_tokens += sum(1 for x in labs[1:] if x != -100)

    max_len = bucket_length(max(len(x) for x in seqs_ids), seq_len)
    bsz = len(seqs_ids)
    x = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long)
    y = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, (ids, labs) in enumerate(zip(seqs_ids, seqs_labels)):
        n = len(ids)
        x[i, :n] = torch.tensor(ids, dtype=torch.long)
        y[i, :n] = torch.tensor(labs, dtype=torch.long)
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True), raw_tokens, sup_tokens


# ---------------------------------------------------------------------------
# Held-out Multi-Source Validation
# ---------------------------------------------------------------------------

def load_validation_slices(
    verified_sources: Sequence[dict],
    seq_len: int,
    val_max_per_source: int,
    seed: int,
) -> Dict[str, List[Tuple[List[int], List[int], int]]]:
    """Load deterministic held-out validation rows per source (complete rows <= seq_len)."""
    slices: Dict[str, List[Tuple[List[int], List[int], int]]] = {}
    for src_idx, src in enumerate(verified_sources):
        val = src.get("validation")
        if not val:
            continue
        rows = []
        with Path(val["path"]).open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                ids = row["input_ids"]
                labs = row["labels"]
                if len(ids) != len(labs) or len(ids) < 2 or len(ids) > seq_len:
                    continue
                sup = sum(1 for v in labs[1:] if v != -100)
                if sup < 1:
                    continue
                rows.append((ids, labs, sup))
        if len(rows) > val_max_per_source:
            rng = random.Random(seed + 31337 * (src_idx + 1))
            rng.shuffle(rows)
            rows = rows[:val_max_per_source]
        if rows:
            slices[src["source"]] = rows
    return slices


@torch.no_grad()
def evaluate_validation(
    raw_model: torch.nn.Module,
    val_slices: Dict[str, List[Tuple[List[int], List[int], int]]],
    device: torch.device,
    use_amp: bool,
    rank: int,
    world_size: int,
    distributed: bool,
) -> Tuple[Dict[str, dict], Optional[float], Optional[float]]:
    """Evaluate exact token-weighted val_lm and val_mtp per source + macro average across sources."""
    if not val_slices:
        return {}, None, None
    was_training = raw_model.training
    raw_model.eval()
    per_source = {}
    lm_vals = []
    mtp_vals = []

    for src_name, rows in val_slices.items():
        # [lm_ce_sum, lm_sup_tok, mtp_ce_sum, mtp_sup_tok]
        stats = torch.zeros(4, device=device, dtype=torch.float64)
        for i in range(rank, len(rows), world_size):
            ids, labs, sup = rows[i]
            x = torch.tensor([ids], dtype=torch.long, device=device)
            y = torch.tensor([labs], dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = raw_model(x, labels=y, compute_logits=False)
            stats[0] += float(out["lm_loss"].detach().float()) * sup
            stats[1] += float(sup)
            if out.get("mtp_loss") is not None and len(labs) >= 3:
                mtp_sup = sum(1 for v in labs[2:] if v != -100)
                if mtp_sup > 0:
                    stats[2] += float(out["mtp_loss"].detach().float()) * mtp_sup
                    stats[3] += float(mtp_sup)
        if distributed:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        lm_ce, lm_tok, mtp_ce, mtp_tok = stats.tolist()
        lm = lm_ce / max(1.0, lm_tok)
        mtp = (mtp_ce / mtp_tok) if mtp_tok > 0 else None
        per_source[src_name] = {
            "rows": len(rows),
            "sup_tokens": int(lm_tok),
            "val_lm": round(lm, 6),
            "val_mtp": round(mtp, 6) if mtp is not None else None,
        }
        lm_vals.append(lm)
        if mtp is not None:
            mtp_vals.append(mtp)

    raw_model.train(was_training)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    macro_lm = sum(lm_vals) / len(lm_vals) if lm_vals else None
    macro_mtp = sum(mtp_vals) / len(mtp_vals) if mtp_vals else None
    return per_source, macro_lm, macro_mtp


# ---------------------------------------------------------------------------
# Atomic Checkpointing & Resume
# ---------------------------------------------------------------------------

def _step_number(path: Path) -> int:
    try:
        return int(path.name.split("_", 1)[1])
    except (IndexError, ValueError):
        return -1


def find_latest_sft_step(out_dir: Path) -> Optional[Path]:
    steps = [
        d for d in out_dir.glob("step_*")
        if d.is_dir() and _step_number(d) >= 0 and (d / "COMPLETE").is_file()
    ]
    if not steps:
        return None
    steps.sort(key=_step_number)
    return steps[-1]


def save_sft_checkpoint(
    out_dir: Path,
    step_name: str,
    raw_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    train_state: dict,
    meta_payload: dict,
    is_best: bool = False,
    keep_last: int = 3,
    save_train_state: bool = True,
) -> Path:
    """Atomically write step_XXXXXX/ (and hardlink best/ if is_best), keeping last N steps."""
    target = out_dir / step_name
    tmp = out_dir / f".tmp_{step_name}_{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        atomic_save(raw_model.state_dict(), tmp / MODEL_FILE)
        if save_train_state:
            atomic_save({
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                **train_state,
            }, tmp / TRAIN_STATE_FILE)
        write_alignment_meta(tmp, "sft", meta_payload)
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
    p = argparse.ArgumentParser(description="Mini Kimi K3 Multi-GPU (DDP) SFT Trainer")
    p.add_argument("--checkpoint", required=True, help="Base causal LM checkpoint (e.g. long-context-8192-3gpu/best)")
    p.add_argument("--alignment-manifest",
                   default="/data/mini-k3/data/prepared-v2-supplement-v2/manifests/alignment.json")
    p.add_argument("--sources", nargs="+", required=True,
                   help="Audited SFT sources as name[:max_docs], e.g. openhermes:all openassistant:all openr1:10000")
    p.add_argument("--output_dir", default="/data/mini-k3/checkpoints/alignment-sft")
    p.add_argument("--overwrite", action="store_true", help="Allow overwriting non-pretraining artifacts in --output_dir")
    p.add_argument("--resume", action="store_true", help="Resume from latest complete step_* in --output_dir")
    p.add_argument("--sequence_length", type=int, default=None, help="Max tokens per complete conversation (default from base checkpoint)")
    p.add_argument("--allow_length_extension", action="store_true",
                   help="Allow --sequence_length > base checkpoint trained length for explicit long-context extension")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max_updates", type=int, default=None, help="Optional cap on optimizer updates (for smoke/short-run gates)")
    p.add_argument("--max_tokens_per_microbatch", type=int, default=4096,
                   help="Max padded tokens for multi-sequence micro-batches (single long rows up to sequence_length run at B=1)")
    p.add_argument("--max_batch_size", type=int, default=8)
    p.add_argument("--grad_accum_steps", type=int, default=10, help="Micro-batches per rank per optimizer update")
    p.add_argument("--peak_lr", type=float, default=1.5e-5)
    p.add_argument("--min_lr_frac", type=float, default=0.10)
    p.add_argument("--warmup_frac", type=float, default=0.08)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--pad_token_id", type=int, default=163839)
    p.add_argument("--eval_interval", type=int, default=100, help="Validate every N optimizer updates")
    p.add_argument("--save_interval", type=int, default=200, help="Save step_XXXXXX every N optimizer updates")
    p.add_argument("--keep_last", type=int, default=3, help="Keep last N intermediate step_* checkpoints")
    p.add_argument("--log_interval", type=int, default=10, help="Log every N optimizer updates")
    p.add_argument("--val_max_per_source", type=int, default=200, help="Max validation docs per source")
    p.add_argument("--index_cache_dir", default="/data/mini-k3/tmp",
                   help="Directory for byte-offset index cache (use '' to disable)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--no_balancer", action="store_true")
    p.add_argument("--freeze_routed_experts", action="store_true",
                   help="Freeze position-independent routed MoE experts (~920M) for memory-safe 16K length extension")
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
            raise RuntimeError("Distributed SFT requires CUDA")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=60))
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    try:
        info = resolve_checkpoint(args.checkpoint)
        cfg = config_for_checkpoint(info)
        seq_len = int(args.sequence_length or info.sequence_length or DEFAULT_CONFIG.sequence_length)
        if info.sequence_length is not None and seq_len > info.sequence_length and not args.allow_length_extension:
            raise ValueError(
                f"--sequence_length {seq_len} exceeds base checkpoint trained length {info.sequence_length} "
                f"(pass --allow_length_extension for deliberate long-context extension)"
            )
        cfg.sequence_length = seq_len

        source_specs = parse_source_specs(args.sources)
        verified_sources = verify_sft_sources(args.alignment_manifest, source_specs, cfg.vocab_size)

        out_dir = Path(args.output_dir).resolve()
        if not args.resume:
            if rank == 0:
                check_output_dir(out_dir, "sft", args.overwrite, (info.directory,))
                out_dir.mkdir(parents=True, exist_ok=True)
        else:
            if not out_dir.is_dir():
                raise FileNotFoundError(f"--resume requested but {out_dir} does not exist")
            if (out_dir / "meta.pt").exists():
                raise ValueError(f"{out_dir} looks like a pretraining checkpoint directory")
        if distributed:
            dist.barrier()

        cache_dir = Path(args.index_cache_dir) if args.index_cache_dir else None
        source_indices = [
            load_or_build_source_index(
                Path(src["train_path"]),
                src["train_sha256"],
                seq_len,
                cache_dir=cache_dir,
                is_rank0=(rank == 0),
                distributed=distributed,
            )
            for src in verified_sources
        ]
        selected_records, source_summary = select_training_records(verified_sources, source_indices, args.seed)
        if not selected_records:
            raise ValueError("No valid SFT records remained after filtering")

        tuples = build_ddp_microbatch_schedule(
            selected_records,
            epochs=args.epochs,
            world_size=world_size,
            max_tokens_per_microbatch=args.max_tokens_per_microbatch,
            max_batch_size=args.max_batch_size,
            seed=args.seed,
            seq_len=seq_len,
        )
        ga = max(1, int(args.grad_accum_steps))
        schedule_updates = len(tuples) // ga
        if schedule_updates < 1:
            raise ValueError(
                f"Not enough synchronized micro-steps ({len(tuples)}) for grad_accum_steps={ga}"
            )
        total_updates = schedule_updates if args.max_updates is None else min(schedule_updates, int(args.max_updates))

        val_slices = load_validation_slices(verified_sources, seq_len, args.val_max_per_source, args.seed)

        run_signature = {
            "mode": "sft",
            "base_checkpoint": str(info.model_file),
            "sequence_length": seq_len,
            "sources": [(s["source"], s["max_docs"], s["train_sha256"]) for s in verified_sources],
            "epochs": args.epochs,
            "world_size": world_size,
            "max_tokens_per_microbatch": args.max_tokens_per_microbatch,
            "max_batch_size": args.max_batch_size,
            "grad_accum_steps": ga,
            "peak_lr": args.peak_lr,
            "min_lr_frac": args.min_lr_frac,
            "warmup_frac": args.warmup_frac,
            "seed": args.seed,
            "schedule_updates": schedule_updates,
        }

        raw_model, _, _ = load_causal_model(args.checkpoint, device=device, config=cfg)
        if args.freeze_routed_experts:
            for name, param in raw_model.named_parameters():
                if ".experts." in name and "shared_experts" not in name:
                    param.requires_grad = False
        raw_model.train()
        # Match train/train.py: vision tower is unused on text-only batches, and short sequences
        # may bypass CSA2 sparse indexing; gradient_as_bucket_view avoids duplicating FP32 grads.
        model = (
            DDP(
                raw_model,
                device_ids=[local_rank],
                broadcast_buffers=False,
                find_unused_parameters=True,
                gradient_as_bucket_view=True,
            )
            if distributed
            else raw_model
        )

        trainable = [p for p in raw_model.parameters() if p.requires_grad]
        optimizer = build_optimizer(
            trainable,
            lr=args.peak_lr,
            weight_decay=args.weight_decay,
            muon_update_scale=cfg.muon_update_scale,
        )
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_amp)
        balancer = None if args.no_balancer else NoAuxBalancer(raw_model)
        spike_guard = SpikeGuard(max_consecutive_skips=12)

        start_update = 0
        best_val_lm = float("inf")
        best_update = -1
        total_tokens_seen = 0
        total_sup_tokens_seen = 0

        if args.resume:
            latest = find_latest_sft_step(out_dir)
            if latest is None:
                raise FileNotFoundError(f"--resume requested but no COMPLETE step_* found in {out_dir}")
            state_path = latest / TRAIN_STATE_FILE
            if not state_path.is_file():
                raise FileNotFoundError(f"Resume state missing: {state_path}")
            saved_state = torch.load(state_path, map_location="cpu", weights_only=False)
            if saved_state.get("run_signature") != run_signature:
                raise ValueError(
                    f"Run signature mismatch when resuming from {latest}:\n"
                    f"  saved:   {saved_state.get('run_signature')}\n"
                    f"  current: {run_signature}"
                )
            raw_model.load_state_dict(torch.load(latest / MODEL_FILE, map_location=device, weights_only=False), strict=True)
            optimizer.load_state_dict(saved_state["optimizer"])
            scaler.load_state_dict(saved_state["scaler"])
            start_update = int(saved_state["update"]) + 1
            best_val_lm = float(saved_state.get("best_val_lm", float("inf")))
            best_update = int(saved_state.get("best_update", -1))
            total_tokens_seen = int(saved_state.get("tokens_seen", 0))
            total_sup_tokens_seen = int(saved_state.get("sup_tokens_seen", 0))
            if rank == 0:
                print(f"[*] Resumed SFT from {latest} -> next update {start_update}/{total_updates} "
                      f"(best_val_lm={best_val_lm:.4f} @ {best_update})")

        if rank == 0:
            tot_sel_tok = sum(s["selected_tokens"] for s in source_summary)
            tot_sel_sup = sum(s["selected_sup_tokens"] for s in source_summary)
            print("=" * 80)
            print(f" Mini Kimi K3 Multi-GPU SFT | World={world_size} | SeqLimit={seq_len} | AMP={use_amp}")
            print(f" Base:   {info.model_file}")
            print(f" Output: {out_dir}")
            print(f" Schedule: updates {start_update}..{total_updates} (full={schedule_updates}) | "
                  f"GA={ga} | max_mb_tok={args.max_tokens_per_microbatch} | max_B={args.max_batch_size}")
            print(f" LR: peak={args.peak_lr:.2e} -> min={args.peak_lr * args.min_lr_frac:.2e} | "
                  f"warmup={max(1, int(round(schedule_updates * args.warmup_frac)))} steps ({args.warmup_frac*100:.1f}%)")
            print(f" Data ({len(selected_records):,} rows, {tot_sel_tok:,} tok, {tot_sel_sup:,} sup_tok):")
            for s in source_summary:
                pct = 100.0 * s["selected_tokens"] / max(1, tot_sel_tok)
                print(f"   - {s['source']:14s}: selected={s['selected_rows']:7,d} / kept={s['kept_rows']:7,d} "
                      f"(skipped >{seq_len}: {s['skipped_too_long']:5,d}) | tok={s['selected_tokens']:11,d} ({pct:4.1f}%)")
            if val_slices:
                vdesc = ", ".join(f"{k}={len(v)}" for k, v in val_slices.items())
                print(f" Validation slices: {vdesc}")
            print("=" * 80, flush=True)

        base_meta = {
            "base_checkpoint": str(info.model_file),
            "sequence_length": seq_len,
            "sources": verified_sources,
            "source_summary": source_summary,
            "run_signature": run_signature,
            "args": {k: v for k, v in vars(args).items()},
        }

        # Step-0 baseline validation before first update (when starting fresh)
        if start_update == 0 and val_slices:
            per_src, macro_lm, macro_mtp = evaluate_validation(
                raw_model, val_slices, device, use_amp, rank, world_size, distributed
            )
            if rank == 0 and macro_lm is not None:
                detail = " | ".join(
                    f"{k}:{v['val_lm']:.4f}" for k, v in per_src.items()
                )
                print(f"[*] Validation @ init (before update 0): macro_lm={macro_lm:.4f} | "
                      f"macro_mtp={macro_mtp:.4f} | {detail}", flush=True)

        file_handles = [Path(src["train_path"]).open("rb") for src in verified_sources]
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
                rank_mbs = [tup[rank] for tup in step_tuples]

                local_raw_sum = sum(rec[2] for mb in rank_mbs for rec in mb)
                local_sup_sum = sum(rec[3] for mb in rank_mbs for rec in mb)

                tok_stats = torch.tensor([local_raw_sum, local_sup_sum], device=device, dtype=torch.float64)
                if distributed:
                    dist.all_reduce(tok_stats, op=dist.ReduceOp.SUM)
                global_raw_tok, global_sup_tok = tok_stats.tolist()
                global_sup_tok = max(1.0, global_sup_tok)

                optimizer.zero_grad(set_to_none=True)
                # [weighted_loss, weighted_lm, weighted_mtp, mtp_sup_weight, weighted_aux, aux_weight]
                sums = torch.zeros(6, device=device, dtype=torch.float64)

                for micro_i, mb in enumerate(rank_mbs):
                    x, y, _raw_t, local_sup = collate_sft_microbatch(
                        mb, file_handles, args.pad_token_id, device, seq_len=seq_len
                    )
                    is_last = (micro_i == len(rank_mbs) - 1)
                    sync_ctx = nullcontext() if (not distributed or is_last) else model.no_sync()
                    # DDP averages gradients by 1/world_size, so multiplying by (local_sup * world_size / global_sup_tok)
                    # yields exact global supervised-token-weighted mean across all ranks & micro-batches.
                    weight = (float(local_sup) * world_size) / global_sup_tok
                    with sync_ctx:
                        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                            out = model(x, labels=y, compute_logits=False)
                        loss = out["loss"]
                        scaler.scale(loss * weight).backward()
                    w_metric = float(local_sup) / global_sup_tok
                    sums[0] += float(loss.detach().float()) * w_metric
                    sums[1] += float(out["lm_loss"].detach().float()) * w_metric
                    if out.get("mtp_loss") is not None:
                        sums[2] += float(out["mtp_loss"].detach().float()) * w_metric
                        sums[3] += w_metric
                    if out.get("aux_loss") is not None:
                        sums[4] += float(out["aux_loss"].detach().float()) * w_metric
                        sums[5] += w_metric
                    del out, loss, x, y

                if distributed:
                    dist.all_reduce(sums, op=dist.ReduceOp.SUM)
                step_loss, step_lm, mtp_num, mtp_den, aux_num, aux_den = sums.tolist()
                step_mtp = mtp_num / mtp_den if mtp_den > 0 else None
                step_aux = aux_num / aux_den if aux_den > 0 else None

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
                        raise RuntimeError(f"Aborting SFT: {abort}; last reason: {skip_reason}")
                    optimizer.zero_grad(set_to_none=True)
                else:
                    scaler.step(optimizer)
                    spike_guard.record_ok(update)
                scaler.update()

                telemetry = balancer.step() if balancer is not None else {"dead_frac": 0.0, "imbalance": 1.0}
                total_tokens_seen += int(global_raw_tok)
                total_sup_tokens_seen += int(global_sup_tok)
                interval_tokens += int(global_raw_tok)

                is_final = (update == total_updates - 1)
                is_eval = bool(val_slices) and (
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
                        mtp_s = f"{step_mtp:.4f}" if step_mtp is not None else "n/a"
                        aux_s = f" | aux {step_aux:.4f}" if step_aux is not None else ""
                        print(
                            f"[SFT {update+1:04d}/{total_updates}] loss {step_loss:.4f} | lm {step_lm:.4f} | "
                            f"mtp {mtp_s}{aux_s} | lr {lr:.2e} | gnorm {grad_norm:.3f} | "
                            f"tok/s {tok_s:,.0f} | sup {int(global_sup_tok):,} | "
                            f"mem {mem[0]/GIB:.2f}/{mem[1]/GIB:.2f} GiB | "
                            f"dead {telemetry['dead_frac']*100:.1f}% | imb {telemetry['imbalance']:.2f} | "
                            f"scale {scaler.get_scale():.0f} | skips {spike_guard.total_skips}",
                            flush=True,
                        )

                val_report = None
                is_best = False
                if is_eval:
                    per_src, macro_lm, macro_mtp = evaluate_validation(
                        raw_model, val_slices, device, use_amp, rank, world_size, distributed
                    )
                    if macro_lm is not None:
                        val_report = {
                            "macro_val_lm": round(macro_lm, 6),
                            "macro_val_mtp": round(macro_mtp, 6) if macro_mtp is not None else None,
                            "per_source": per_src,
                        }
                        if macro_lm < best_val_lm:
                            best_val_lm = macro_lm
                            best_update = update
                            is_best = True
                        if rank == 0:
                            detail = " | ".join(f"{k}:{v['val_lm']:.4f}" for k, v in per_src.items())
                            star = " [NEW BEST]" if is_best else ""
                            print(
                                f"[*] Validation @ update {update+1}: macro_lm={macro_lm:.4f} | "
                                f"macro_mtp={macro_mtp:.4f} | {detail}{star}",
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
                            "tokens_seen": total_tokens_seen,
                            "sup_tokens_seen": total_sup_tokens_seen,
                            "best_val_lm": best_val_lm if math.isfinite(best_val_lm) else None,
                            "best_update": best_update if best_update >= 0 else None,
                            "validation": val_report,
                        })
                        train_state = {
                            "update": update,
                            "best_val_lm": best_val_lm,
                            "best_update": best_update,
                            "tokens_seen": total_tokens_seen,
                            "sup_tokens_seen": total_sup_tokens_seen,
                            "run_signature": run_signature,
                        }
                        saved_dir = save_sft_checkpoint(
                            out_dir=out_dir,
                            step_name=f"step_{update+1:06d}",
                            raw_model=raw_model,
                            optimizer=optimizer,
                            scaler=scaler,
                            train_state=train_state,
                            meta_payload=meta_step,
                            is_best=is_best,
                            keep_last=args.keep_last,
                            save_train_state=True,
                        )
                        print(f"[*] Saved SFT checkpoint: {saved_dir}" + (" (+ best/)" if is_best else ""), flush=True)
                    if distributed:
                        dist.barrier()
        finally:
            for fh in file_handles:
                fh.close()

        # Final top-level artifacts (model.pt + alignment_meta.json) for direct alignment_models/chat/RL loading
        if distributed:
            dist.barrier()
        if rank == 0:
            atomic_save(raw_model.state_dict(), out_dir / MODEL_FILE)
            final_meta = dict(base_meta)
            final_meta.update({
                "updates_completed": total_updates,
                "tokens_seen": total_tokens_seen,
                "sup_tokens_seen": total_sup_tokens_seen,
                "best_val_lm": best_val_lm if math.isfinite(best_val_lm) else None,
                "best_update": best_update if best_update >= 0 else None,
                "total_skips": spike_guard.total_skips,
            })
            write_alignment_meta(out_dir, "sft", final_meta)
            print("=" * 80)
            print(f" SFT Complete! Updates={total_updates} | Tokens={total_tokens_seen:,} "
                  f"(sup={total_sup_tokens_seen:,}) | Skips={spike_guard.total_skips}")
            print(f" Final artifact: {out_dir / MODEL_FILE}")
            if (out_dir / "best" / MODEL_FILE).is_file():
                print(f" Best artifact:  {out_dir / 'best' / MODEL_FILE} (macro_val_lm={best_val_lm:.4f} @ update {best_update+1})")
            print("=" * 80, flush=True)
        if distributed:
            dist.barrier()
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
