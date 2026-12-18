"""
Production Multi-GPU (DDP) Verifiable Multi-Skill GRPO Trainer for Mini Kimi K3.

Key properties (aligned with AGENTS.md & TRAINING_PLAN.md):
- Audited-only provenance: verifies every upstream SFT source against schema-v2
  audited MANIFEST.json (SHA256, byte size, vocab_size, tokenizer_fingerprint)
  and builds a deterministic, zero-overlap train/validation prompt curriculum.
- Online on-policy multi-GPU rollouts: every rank runs zero-padding batched
  ``model.generate`` (``[G, L_p]``) with KV cache (``rep=1.0``), scores all
  ``G`` completions with deterministic ``train/verifiable_rewards.py`` (clean
  EOS, anti-repetition, anti-verbatim-copy, language consistency, verifiable
  list/step/sentence/brevity/Python-AST constraints, anti-collapse relevance).
- Noise-safe group advantage normalization (``std.clamp_min(adv_std_floor)``) +
  token-level clipped surrogate + per-token ``k3_kl`` against frozen FP16
  reference model + optional gold SFT-NLL anchor (prevents knowledge/PPL drift).
- DDP-safe chunked token log-probabilities (``ddp_token_logprobs``), micro-batch
  splitting (``[<=2, L]``) to keep peak VRAM < 25 GiB on 32 GiB V100s,
  ``--no_balancer``, SpikeGuard, linear warmup + cosine LR, deterministic greedy
  distributed validation, and atomic ``step_XXXXXX/`` + ``best/`` + ``--resume``.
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

from alignment import k3_kl, masked_mean, token_clipped_surrogate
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
from data.prepare_dpo_v2 import split_sft_row_to_prompt_and_gold
from data.tokenizer import K3Tokenizer
from dpo_train import ddp_token_logprobs
from engine.balancer import NoAuxBalancer
from engine.muon import build_optimizer
from engine.spike_guard import SpikeGuard
from rl_trainer import action_mask_for, pad_batch, prepare_frozen, truncate_at_eos
from sft_train import bucket_length, cosine_warmup_lr
from verifiable_rewards import extract_prompt_constraints, score_response

GIB = float(1 << 30)
TRAIN_STATE_FILE = "train_state.pt"

DEFAULT_SOURCES = ("smoltalk_zh", "sharegpt_zh", "ultrachat_200k", "openhermes")
DEFAULT_SOURCE_WEIGHTS = {
    "smoltalk_zh": 0.40,
    "sharegpt_zh": 0.20,
    "ultrachat_200k": 0.25,
    "openhermes": 0.15,
}
PREFERRED_ZH_SUBSOURCES = {
    "format-constrain", "everyday", "information-seeking", "summary",
    "rewrite", "translate", "advice-seeking", "coding",
}


# ---------------------------------------------------------------------------
# Audited Prompt Pool & Stratified Curriculum
# ---------------------------------------------------------------------------

def verify_grpo_sources(
    manifest_path: str | Path,
    source_names: Sequence[str],
    vocab_size: int,
) -> dict:
    """Fail-closed verification of every audited SFT source used for GRPO prompts."""
    manifest_path = Path(manifest_path).resolve()
    manifest = _read_manifest(manifest_path, vocab_size)
    sources = manifest.get("sources", {})
    verified_sources = {}
    manifest_sha = _digest(manifest_path)

    for src in source_names:
        if src not in sources:
            raise AlignmentReadinessError(f"GRPO source {src!r} not found in {manifest_path}")
        info = sources[src]
        if info.get("status") != "complete" or info.get("kind") != "sft":
            raise AlignmentReadinessError(f"GRPO source {src!r} is not a complete audited SFT source")
        files_by_split = {item.get("split"): item for item in info.get("files", [])}
        if "train" not in files_by_split:
            raise AlignmentReadinessError(f"GRPO source {src!r} lacks audited train split")
        train_path = Path(files_by_split["train"]["path"]).resolve()
        ev = check_alignment_jsonl(manifest_path, train_path, "grpo", vocab_size)
        val_entry = None
        if "validation" in files_by_split:
            vitem = files_by_split["validation"]
            vpath = Path(vitem["path"]).resolve()
            if not vpath.is_file() or vpath.stat().st_size != int(vitem.get("bytes", -1)):
                raise AlignmentReadinessError(f"GRPO validation file size changed: {vpath}")
            vhash = _digest(vpath)
            if vhash != vitem.get("sha256"):
                raise AlignmentReadinessError(f"GRPO validation file hash changed: {vpath}")
            val_entry = {"path": str(vpath), "sha256": vhash, "bytes": int(vitem["bytes"])}
        verified_sources[src] = {
            "train_path": str(train_path),
            "train_sha256": ev["jsonl_sha256"],
            "validation": val_entry,
        }

    return {
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "tokenizer_fingerprint": manifest["metadata"]["tokenizer_fingerprint"],
        "sources": verified_sources,
    }


def _is_high_signal_prompt(item: dict) -> bool:
    c = extract_prompt_constraints(item["user_prompt"], prev_assistant=item["prev_assistant"])
    return bool(
        c["req_list_count"] is not None
        or c["req_step_count"] is not None
        or c["req_sentence_count"] is not None
        or c["is_concise"]
        or c["is_python"]
        or c["is_edit_followup"]
        or bool(item["prev_assistant"])
    )


def _reservoir_put(buf: List[dict], item: dict, cap: int, seen: int, rng: random.Random) -> None:
    if cap <= 0:
        return
    if len(buf) < cap:
        buf.append(item)
    else:
        j = rng.randrange(seen)
        if j < cap:
            buf[j] = item


def build_or_load_prompt_pool(
    verified: dict,
    tokenizer,
    train_target: int,
    val_target: int,
    max_prompt_tokens: int,
    max_gold_tokens: int,
    seed: int,
    cache_dir: Optional[Path] = None,
    is_rank0: bool = True,
    distributed: bool = False,
) -> Tuple[List[dict], List[dict]]:
    """Build or load a deterministic, stratified, zero-overlap GRPO train/val prompt pool."""
    sig = json.dumps({
        "manifest_sha256": verified["manifest_sha256"],
        "sources": sorted(verified["sources"].keys()),
        "train_target": train_target,
        "val_target": val_target,
        "max_prompt_tokens": max_prompt_tokens,
        "max_gold_tokens": max_gold_tokens,
        "seed": seed,
    }, sort_keys=True)
    sig_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]
    cache_path = (cache_dir / f"grpo_pool_{sig_hash}.json") if cache_dir is not None else None

    if cache_path is not None and cache_path.is_file():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data["train"], data["validation"]

    if is_rank0:
        src_names = list(verified["sources"].keys())
        weights = {s: DEFAULT_SOURCE_WEIGHTS.get(s, 1.0 / len(src_names)) for s in src_names}
        w_sum = sum(weights.values())
        weights = {s: w / w_sum for s, w in weights.items()}

        def _sample_split(split: str, total_target: int, exclude_groups: set) -> List[dict]:
            out: List[dict] = []
            for idx, src in enumerate(src_names):
                quota = max(1, int(round(total_target * weights[src])))
                hi_cap = max(1, int(round(quota * 0.55)))
                gen_cap = max(0, quota - hi_cap)
                sinfo = verified["sources"][src]
                fpath = Path(sinfo["train_path"]) if split == "train" else (
                    Path(sinfo["validation"]["path"]) if sinfo.get("validation") else None
                )
                if fpath is None or not fpath.is_file():
                    continue
                rng = random.Random(seed + 131071 * (idx + 1) + (0 if split == "train" else 77777))
                hi_buf: List[dict] = []
                gen_buf: List[dict] = []
                hi_seen = gen_seen = 0
                with fpath.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        if src == "smoltalk_zh" and row.get("subsource") and row["subsource"] not in PREFERRED_ZH_SUBSOURCES:
                            continue
                        item = split_sft_row_to_prompt_and_gold(
                            row, tokenizer, max_prompt_tokens=max_prompt_tokens, max_gold_tokens=max_gold_tokens
                        )
                        if item is None or item["split_group"] in exclude_groups:
                            continue
                        if _is_high_signal_prompt(item):
                            hi_seen += 1
                            _reservoir_put(hi_buf, item, quota, hi_seen, rng)
                        else:
                            gen_seen += 1
                            _reservoir_put(gen_buf, item, quota, gen_seen, rng)
                # Target 55% high-signal + 45% general, topping up from surplus if either bucket is short
                take_hi = min(len(hi_buf), hi_cap)
                take_gen = min(len(gen_buf), quota - take_hi)
                picked = hi_buf[:take_hi] + gen_buf[:take_gen]
                if len(picked) < quota:
                    rem = quota - len(picked)
                    picked.extend(hi_buf[take_hi:take_hi + rem])
                out.extend(picked)
            rng_mix = random.Random(seed + (19 if split == "train" else 37))
            rng_mix.shuffle(out)
            return out[:total_target]

        val_items = _sample_split("validation", val_target, set())
        val_groups = {r["split_group"] for r in val_items}
        train_items = _sample_split("train", train_target, val_groups)
        overlap = len({r["split_group"] for r in train_items} & val_groups)
        if overlap != 0:
            raise AssertionError(f"GRPO train/val overlap={overlap}")
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(".json.incomplete")
            tmp.write_text(json.dumps({"train": train_items, "validation": val_items}, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, cache_path)
    if distributed:
        dist.barrier()
    if cache_path is not None:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data["train"], data["validation"]
    return train_items, val_items


# ---------------------------------------------------------------------------
# Noise-Safe Group Advantages & On-Policy Rollout Helpers
# ---------------------------------------------------------------------------

def safe_group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    std_floor: float = 0.10,
    clip_adv: float = 3.0,
) -> torch.Tensor:
    """Group-normalized advantages with a std floor so tiny noise differences don't explode."""
    grouped = rewards.view(-1, group_size)
    mean = grouped.mean(dim=-1, keepdim=True)
    centered = grouped - mean
    std = grouped.std(dim=-1, keepdim=True, unbiased=False)
    # Zero out completely tied groups (std ~ 0); otherwise divide by max(std, std_floor)
    denom = torch.where(std < 1e-6, torch.ones_like(std), std.clamp_min(std_floor))
    adv = torch.where(std < 1e-6, torch.zeros_like(centered), centered / denom)
    return adv.clamp(-clip_adv, clip_adv).view(-1)


@torch.no_grad()
def rollout_prompt_group(
    raw_policy: torch.nn.Module,
    ref_model: torch.nn.Module,
    item: dict,
    tokenizer,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    pad_token_id: int,
    max_seq_len: int,
    chunk_size: int,
    use_amp: bool,
    device: torch.device,
    adv_std_floor: float = 0.10,
) -> dict:
    """Sample ``group_size`` completions for one prompt, score them, and record old/ref logprobs."""
    raw_policy.eval()
    p_ids = list(item["prompt_ids"])
    allowed_new = max(1, min(max_new_tokens, max_seq_len - len(p_ids)))
    batch = torch.tensor([p_ids], dtype=torch.long, device=device).repeat(group_size, 1)

    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        out = raw_policy.generate(
            batch,
            max_new_tokens=allowed_new,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=tokenizer.eos_token_id,
        )

    sequences: List[List[int]] = []
    prompt_lens: List[int] = []
    finished: List[bool] = []
    rewards: List[float] = []
    breakdowns: List[Dict[str, float]] = []

    for row in out.tolist():
        seq, hit_eos = truncate_at_eos(row, len(p_ids), tokenizer.eos_token_id)
        resp_ids = seq[len(p_ids):]
        if hit_eos:
            resp_ids = resp_ids[:-1]
        resp_text = tokenizer.decode(resp_ids).strip()
        sc, bd = score_response(
            resp_text,
            item["user_prompt"],
            hit_eos=hit_eos,
            prev_assistant=item["prev_assistant"],
            reference_len_chars=len(item["gold_text"]),
            reference_text=item["gold_text"],
        )
        sequences.append(seq)
        prompt_lens.append(len(p_ids))
        finished.append(hit_eos)
        rewards.append(sc)
        breakdowns.append(bd)

    lengths = [len(s) for s in sequences]
    ids, _ = pad_batch(sequences, pad_token_id, device)
    mask = action_mask_for(prompt_lens, lengths, ids.size(1), device)

    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        old_logp = ddp_token_logprobs(raw_policy, raw_policy, ids, chunk_size=chunk_size).float() * mask
        ref_logp = ddp_token_logprobs(ref_model, ref_model, ids, chunk_size=chunk_size).float() * mask

    reward_t = torch.tensor(rewards, dtype=torch.float32, device=device)
    adv_t = safe_group_advantages(reward_t, group_size=group_size, std_floor=adv_std_floor)

    return {
        "ids": ids,
        "mask": mask,
        "old_logp": old_logp,
        "ref_logp": ref_logp,
        "rewards": reward_t,
        "advantages": adv_t,
        "finished": finished,
        "lengths": lengths,
        "prompt_len": len(p_ids),
        "breakdowns": breakdowns,
        "gold_full": list(p_ids) + list(item["gold_ids"]),
    }


# ---------------------------------------------------------------------------
# Distributed Deterministic Greedy Held-Out Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_grpo_validation(
    raw_policy: torch.nn.Module,
    ref_model: torch.nn.Module,
    val_items: Sequence[dict],
    tokenizer,
    max_new_tokens: int,
    max_seq_len: int,
    pad_token_id: int,
    chunk_size: int,
    device: torch.device,
    use_amp: bool,
    rank: int,
    world_size: int,
    distributed: bool,
) -> Optional[dict]:
    """Evaluate greedy ``rep=1.0`` completions across the disjoint held-out verifiable suite."""
    if not val_items:
        return None
    was_training = raw_policy.training
    raw_policy.eval()

    # [count, reward_sum, eos_sum, norep_ok_sum, lang_ok_sum, con_sum, con_n, resp_len_sum, kl_sum]
    stats = torch.zeros(9, device=device, dtype=torch.float64)
    for i in range(rank, len(val_items), world_size):
        item = val_items[i]
        p_ids = list(item["prompt_ids"])
        allowed_new = max(1, min(max_new_tokens, max_seq_len - len(p_ids)))
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = raw_policy.generate(
                inp,
                max_new_tokens=allowed_new,
                temperature=0.0,
                top_p=1.0,
                eos_token_id=tokenizer.eos_token_id,
            )
        seq, hit_eos = truncate_at_eos(out[0].tolist(), len(p_ids), tokenizer.eos_token_id)
        resp_ids = seq[len(p_ids):]
        resp_text = tokenizer.decode(resp_ids[:-1] if hit_eos else resp_ids).strip()
        sc, bd = score_response(
            resp_text,
            item["user_prompt"],
            hit_eos=hit_eos,
            prev_assistant=item["prev_assistant"],
            reference_len_chars=len(item["gold_text"]),
            reference_text=item["gold_text"],
        )

        seq_t = torch.tensor([seq], dtype=torch.long, device=device)
        m_t = action_mask_for([len(p_ids)], [len(seq)], len(seq), device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            p_lp = ddp_token_logprobs(raw_policy, raw_policy, seq_t, chunk_size=chunk_size).float()
            r_lp = ddp_token_logprobs(ref_model, ref_model, seq_t, chunk_size=chunk_size).float()
        kl_val = float(masked_mean(k3_kl(p_lp, r_lp), m_t))

        stats[0] += 1.0
        stats[1] += sc
        stats[2] += 1.0 if hit_eos else 0.0
        stats[3] += 1.0 if bd["r_norep"] > 0 else 0.0
        stats[4] += 1.0 if bd["r_lang"] > 0 else 0.0
        if bd["has_constraint"] > 0:
            stats[5] += bd["constraint_hit"]
            stats[6] += 1.0
        stats[7] += float(len(seq) - len(p_ids))
        stats[8] += kl_val

    if distributed:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    raw_policy.train(was_training)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    n = max(1.0, float(stats[0]))
    cn = float(stats[6])
    return {
        "prompts": int(stats[0]),
        "val_reward": round(float(stats[1]) / n, 5),
        "val_eos_rate": round(float(stats[2]) / n, 5),
        "val_norep_rate": round(float(stats[3]) / n, 5),
        "val_lang_rate": round(float(stats[4]) / n, 5),
        "val_constraint_acc": round(float(stats[5]) / cn, 5) if cn > 0 else 0.0,
        "val_constrained_prompts": int(cn),
        "val_avg_resp_tokens": round(float(stats[7]) / n, 2),
        "val_kl_k3": round(float(stats[8]) / n, 5),
    }


# ---------------------------------------------------------------------------
# Atomic Checkpointing & Resume
# ---------------------------------------------------------------------------

def _step_number(path: Path) -> int:
    try:
        return int(path.name.split("_", 1)[1])
    except (IndexError, ValueError):
        return -1


def find_latest_grpo_step(out_dir: Path) -> Optional[Path]:
    steps = [
        d for d in out_dir.glob("step_*")
        if d.is_dir() and _step_number(d) >= 0 and (d / "COMPLETE").is_file()
    ]
    if not steps:
        return None
    steps.sort(key=_step_number)
    return steps[-1]


def save_grpo_checkpoint(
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
        write_alignment_meta(tmp, "grpo", meta_payload)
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
    p = argparse.ArgumentParser(description="Mini Kimi K3 Multi-GPU (DDP) Verifiable Multi-Skill GRPO")
    p.add_argument("--checkpoint", required=True, help="Starting aligned checkpoint (e.g. alignment-dpo-v2/best)")
    p.add_argument("--alignment-manifest", default="/data/mini-k3/data/sft-v2/MANIFEST.json")
    p.add_argument("--sources", nargs="+", default=list(DEFAULT_SOURCES))
    p.add_argument("--tokenizer", default="/data/mini-k3/data/tokenizer")
    p.add_argument("--output_dir", default="/data/mini-k3/checkpoints/alignment-grpo")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--sequence_length", type=int, default=None)
    p.add_argument("--max_prompt_tokens", type=int, default=768)
    p.add_argument("--max_gold_tokens", type=int, default=384)
    p.add_argument("--max_new_tokens", type=int, default=224)
    p.add_argument("--train_pool_size", type=int, default=2400)
    p.add_argument("--val_prompts", type=int, default=90)
    p.add_argument("--schedule_updates", type=int, default=None,
                   help="Total cosine LR horizon (defaults to --max_updates)")
    p.add_argument("--max_updates", type=int, default=160)
    p.add_argument("--prompts_per_rank", type=int, default=2, help="Online prompts per GPU per update")
    p.add_argument("--group_size", type=int, default=4, help="Rollouts per prompt")
    p.add_argument("--train_micro_batch", type=int, default=2, help="Sequences per backward micro-step")
    p.add_argument("--grpo_epochs", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--kl_beta", type=float, default=0.05)
    p.add_argument("--sft_anchor_weight", type=float, default=0.05,
                   help="Light gold-response NLL anchor to preserve fluency & benchmarks")
    p.add_argument("--adv_std_floor", type=float, default=0.10)
    p.add_argument("--peak_lr", type=float, default=1.5e-6)
    p.add_argument("--min_lr_frac", type=float, default=0.15)
    p.add_argument("--warmup_frac", type=float, default=0.10)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--chunk_size", type=int, default=512)
    p.add_argument("--pad_token_id", type=int, default=163839)
    p.add_argument("--eval_interval", type=int, default=20)
    p.add_argument("--save_interval", type=int, default=40)
    p.add_argument("--keep_last", type=int, default=3)
    p.add_argument("--log_interval", type=int, default=1)
    p.add_argument("--pool_cache_dir", default="/data/mini-k3/tmp")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--frozen_dtype", choices=("fp16", "fp32"), default="fp16")
    p.add_argument("--no_balancer", action="store_true")
    p.add_argument("--freeze_vision", action="store_true",
                   help="Freeze MoonViT-V2 vision.* weights (bit-exact preservation during pure-text RL)")
    p.add_argument("--eval_only", action="store_true",
                   help="Only evaluate checkpoint on held-out verifiable suite and exit")
    p.add_argument("--eval_out", default=None, help="Optional JSON output path for --eval_only")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.resume and args.overwrite:
        raise ValueError("Cannot combine --resume and --overwrite")
    if args.group_size < 2:
        raise ValueError("group_size must be >= 2")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1

    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    np.random.seed((args.seed + rank) % (2**32 - 1))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)

    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("Distributed GRPO requires CUDA")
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

        tok = K3Tokenizer(args.tokenizer)
        if tok.vocab_size != cfg.vocab_size:
            raise ValueError(f"Tokenizer vocab_size {tok.vocab_size} != model vocab_size {cfg.vocab_size}")
        verified = verify_grpo_sources(args.alignment_manifest, args.sources, cfg.vocab_size)

        out_dir = Path(args.output_dir).resolve()
        if not args.eval_only:
            if not args.resume:
                if rank == 0:
                    check_output_dir(out_dir, "grpo", args.overwrite, (info.directory,))
                    out_dir.mkdir(parents=True, exist_ok=True)
            else:
                if not out_dir.is_dir():
                    raise FileNotFoundError(f"--resume requested but {out_dir} does not exist")
                if (out_dir / "meta.pt").exists():
                    raise ValueError(f"{out_dir} looks like a pretraining checkpoint directory")
        if distributed:
            dist.barrier()

        cache_dir = Path(args.pool_cache_dir) if args.pool_cache_dir else None
        train_pool, val_items = build_or_load_prompt_pool(
            verified=verified,
            tokenizer=tok,
            train_target=args.train_pool_size,
            val_target=args.val_prompts,
            max_prompt_tokens=args.max_prompt_tokens,
            max_gold_tokens=args.max_gold_tokens,
            seed=args.seed,
            cache_dir=cache_dir,
            is_rank0=(rank == 0),
            distributed=distributed,
        )
        if len(train_pool) < args.prompts_per_rank * world_size:
            raise ValueError(f"Train prompt pool too small ({len(train_pool)}) for {args.prompts_per_rank * world_size} prompts/step")

        schedule_updates = int(args.schedule_updates or args.max_updates)
        run_signature = {
            "mode": "grpo",
            "base_checkpoint": str(info.model_file),
            "sequence_length": seq_len,
            "manifest_sha256": verified["manifest_sha256"],
            "sources": list(args.sources),
            "train_pool_size": len(train_pool),
            "val_prompts": len(val_items),
            "schedule_updates": schedule_updates,
            "world_size": world_size,
            "prompts_per_rank": args.prompts_per_rank,
            "group_size": args.group_size,
            "grpo_epochs": args.grpo_epochs,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "clip_eps": args.clip_eps,
            "kl_beta": args.kl_beta,
            "sft_anchor_weight": args.sft_anchor_weight,
            "peak_lr": args.peak_lr,
            "seed": args.seed,
        }

        if args.freeze_vision:
            run_signature["freeze_vision"] = True

        raw_policy, _, _ = load_causal_model(args.checkpoint, device=device, config=cfg)
        if args.freeze_vision:
            for name, param in raw_policy.named_parameters():
                if name.startswith("vision."):
                    param.requires_grad = False
        raw_policy.train()
        ref_model, _, _ = load_causal_model(args.checkpoint, device=None, config=cfg)
        ref_model = prepare_frozen(ref_model, device, frozen_fp16)

        if args.eval_only:
            ev = evaluate_grpo_validation(
                raw_policy, ref_model, val_items, tok, args.max_new_tokens, seq_len,
                args.pad_token_id, args.chunk_size, device, use_amp, rank, world_size, distributed,
            )
            if rank == 0 and ev is not None:
                payload = {"checkpoint": str(info.model_file), "sequence_length": seq_len, "eval": ev}
                print("[EVAL_ONLY]", json.dumps(payload, ensure_ascii=False), flush=True)
                if args.eval_out:
                    ep = Path(args.eval_out)
                    ep.parent.mkdir(parents=True, exist_ok=True)
                    ep.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            return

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
        best_val_reward = float("-inf")
        best_update = -1
        total_rollouts = 0

        if args.resume:
            latest = find_latest_grpo_step(out_dir)
            if latest is None:
                raise FileNotFoundError(f"--resume requested but no COMPLETE step_* found in {out_dir}")
            saved_state = torch.load(latest / TRAIN_STATE_FILE, map_location="cpu", weights_only=False)
            if saved_state.get("run_signature") != run_signature:
                raise ValueError("Run signature mismatch when resuming GRPO")
            raw_policy.load_state_dict(
                torch.load(latest / MODEL_FILE, map_location=device, weights_only=False), strict=True
            )
            optimizer.load_state_dict(saved_state["optimizer"])
            scaler.load_state_dict(saved_state["scaler"])
            start_update = int(saved_state["update"]) + 1
            best_val_reward = float(saved_state.get("best_val_reward", float("-inf")))
            best_update = int(saved_state.get("best_update", -1))
            total_rollouts = int(saved_state.get("rollouts_seen", 0))
            if rank == 0:
                print(
                    f"[*] Resumed GRPO from {latest} -> next update {start_update}/{args.max_updates} "
                    f"(best_val_reward={best_val_reward:+.4f} @ {best_update})",
                    flush=True,
                )

        if rank == 0:
            print("=" * 80)
            print(f" Mini Kimi K3 Multi-GPU Verifiable GRPO | World={world_size} | SeqLimit={seq_len}")
            print(f" Base:   {info.model_file}")
            print(f" Output: {out_dir}")
            print(f" Pool:   train={len(train_pool):,} prompts | val={len(val_items)} held-out prompts")
            print(
                f" Rollout: {args.prompts_per_rank * world_size} prompts/step x G={args.group_size} = "
                f"{args.prompts_per_rank * world_size * args.group_size} rollouts/update | "
                f"max_new={args.max_new_tokens} | T={args.temperature} | top_p={args.top_p}"
            )
            print(
                f" Policy: updates {start_update}..{args.max_updates} | kl_beta={args.kl_beta} | "
                f"sft_anchor={args.sft_anchor_weight} | clip={args.clip_eps} | "
                f"lr={args.peak_lr:.2e} | no_balancer={args.no_balancer} | freeze_vision={args.freeze_vision}"
            )
            print("=" * 80, flush=True)

        base_meta = {
            "base_checkpoint": str(info.model_file),
            "sequence_length": seq_len,
            "dataset": verified,
            "run_signature": run_signature,
            "args": {k: v for k, v in vars(args).items()},
        }

        if start_update == 0 and val_items:
            v0 = evaluate_grpo_validation(
                raw_policy, ref_model, val_items, tok, args.max_new_tokens, seq_len,
                args.pad_token_id, args.chunk_size, device, use_amp, rank, world_size, distributed,
            )
            if v0 is not None:
                base_meta["init_validation"] = v0
            if rank == 0 and v0 is not None:
                print(
                    f"[*] Validation @ init (greedy rep=1.0): reward={v0['val_reward']:+.4f} | "
                    f"eos={v0['val_eos_rate']*100:.1f}% | norep={v0['val_norep_rate']*100:.1f}% | "
                    f"lang={v0['val_lang_rate']*100:.1f}% | con={v0['val_constraint_acc']*100:.1f}% "
                    f"({v0['val_constrained_prompts']}) | avg_len={v0['val_avg_resp_tokens']:.1f} | "
                    f"kl={v0['val_kl_k3']:.4f}",
                    flush=True,
                )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_step_prev = time.time()

        for update in range(start_update, args.max_updates):
            lr = cosine_warmup_lr(update, schedule_updates, args.peak_lr, args.warmup_frac, args.min_lr_frac)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # Deterministic per-update disjoint prompt selection across ranks
            step_stride = args.prompts_per_rank * world_size
            base_idx = update * step_stride
            local_prompts = [
                train_pool[(base_idx + rank * args.prompts_per_rank + k) % len(train_pool)]
                for k in range(args.prompts_per_rank)
            ]

            # Phase 1: Online on-policy rollout generation (no_grad)
            rollouts = []
            for p_i, item in enumerate(local_prompts):
                torch.manual_seed(args.seed + update * 10007 + rank * 101 + p_i)
                r = rollout_prompt_group(
                    raw_policy=raw_policy,
                    ref_model=ref_model,
                    item=item,
                    tokenizer=tok,
                    group_size=args.group_size,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    pad_token_id=args.pad_token_id,
                    max_seq_len=seq_len,
                    chunk_size=args.chunk_size,
                    use_amp=use_amp,
                    device=device,
                    adv_std_floor=args.adv_std_floor,
                )
                rollouts.append(r)

            # Build flat list of micro-batches across all local prompt groups
            mb_size = max(1, min(args.train_micro_batch, args.group_size))
            micro_jobs = []
            for r in rollouts:
                for s in range(0, args.group_size, mb_size):
                    e = min(args.group_size, s + mb_size)
                    micro_jobs.append(("grpo", r, s, e))
            if args.sft_anchor_weight > 0.0:
                micro_jobs.append(("sft", rollouts[0], 0, 1))

            total_grpo_seqs = float(len(rollouts) * args.group_size)
            # [loss, policy_loss, kl, clip_frac, sft_nll, reward_sum, eos_sum, norep_ok, resp_len_sum, seq_count, active_groups, total_groups]
            m_sums = torch.zeros(12, device=device, dtype=torch.float64)
            for r in rollouts:
                m_sums[5] += float(r["rewards"].sum())
                m_sums[6] += float(sum(1 for f in r["finished"] if f))
                m_sums[7] += float(sum(1 for b in r["breakdowns"] if b["r_norep"] > 0))
                m_sums[8] += float(sum(l - r["prompt_len"] for l in r["lengths"]))
                m_sums[9] += float(args.group_size)
                m_sums[10] += 1.0 if float(r["advantages"].abs().max()) > 1e-6 else 0.0
                m_sums[11] += 1.0

            # Phase 2: DDP-synchronized GRPO gradient accumulation & step
            raw_policy.train()
            grad_norm = 0.0
            for _ep in range(args.grpo_epochs):
                optimizer.zero_grad(set_to_none=True)
                for j_idx, (kind, r, s, e) in enumerate(micro_jobs):
                    is_last = (j_idx == len(micro_jobs) - 1)
                    sync_ctx = nullcontext() if (not distributed or is_last) else policy.no_sync()
                    with sync_ctx:
                        if kind == "grpo":
                            sub_lens = r["lengths"][s:e]
                            w_len = bucket_length(max(sub_lens), seq_len)
                            ids = torch.full((e - s, w_len), int(args.pad_token_id), dtype=torch.long, device=device)
                            src_w = min(w_len, r["ids"].size(1))
                            ids[:, :src_w] = r["ids"][s:e, :src_w]
                            mask = torch.zeros((e - s, w_len - 1), dtype=torch.float32, device=device)
                            old_lp = torch.zeros((e - s, w_len - 1), dtype=torch.float32, device=device)
                            ref_lp = torch.zeros((e - s, w_len - 1), dtype=torch.float32, device=device)
                            mw = min(w_len - 1, r["mask"].size(1))
                            mask[:, :mw] = r["mask"][s:e, :mw]
                            old_lp[:, :mw] = r["old_logp"][s:e, :mw]
                            ref_lp[:, :mw] = r["ref_logp"][s:e, :mw]
                            adv = r["advantages"][s:e].unsqueeze(-1)

                            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                                new_lp = ddp_token_logprobs(policy, raw_policy, ids, chunk_size=args.chunk_size).float()
                            surr, _, clip_hit = token_clipped_surrogate(new_lp, old_lp, adv, args.clip_eps)
                            kl_tok = k3_kl(new_lp, ref_lp)
                            per_seq = masked_mean(surr + args.kl_beta * kl_tok, mask, dim=-1)
                            loss = per_seq.sum() / total_grpo_seqs
                            scaler.scale(loss).backward()

                            share = (e - s) / total_grpo_seqs
                            if _ep == args.grpo_epochs - 1:
                                m_sums[0] += float(loss.detach())
                                m_sums[1] += float(masked_mean(surr, mask, dim=-1).mean().detach()) * share
                                m_sums[2] += float(masked_mean(kl_tok, mask, dim=-1).mean().detach()) * share
                                m_sums[3] += float(masked_mean(clip_hit, mask, dim=-1).mean().detach()) * share
                            del ids, mask, old_lp, ref_lp, new_lp, loss
                        else:
                            gold_full = r["gold_full"][:seq_len]
                            w_len = bucket_length(len(gold_full), seq_len)
                            ids = torch.full((1, w_len), int(args.pad_token_id), dtype=torch.long, device=device)
                            ids[0, :len(gold_full)] = torch.tensor(gold_full, dtype=torch.long, device=device)
                            g_mask = torch.zeros((1, w_len - 1), dtype=torch.float32, device=device)
                            g_mask[0, r["prompt_len"] - 1:len(gold_full) - 1] = 1.0
                            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                                g_lp = ddp_token_logprobs(policy, raw_policy, ids, chunk_size=args.chunk_size).float()
                            nll = -masked_mean(g_lp, g_mask)
                            loss_sft = float(args.sft_anchor_weight) * nll
                            scaler.scale(loss_sft).backward()
                            if _ep == args.grpo_epochs - 1:
                                m_sums[0] += float(loss_sft.detach())
                                m_sums[4] += float(nll.detach())
                            del ids, g_mask, g_lp, nll, loss_sft

                scaler.unscale_(optimizer)
                grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable, max_norm=args.max_grad_norm)
                nonfinite_t = (~torch.isfinite(grad_norm_t)).to(torch.int32).reshape(1)
                if distributed:
                    dist.all_reduce(nonfinite_t, op=dist.ReduceOp.MAX)
                nonfinite = bool(nonfinite_t.item())
                grad_norm = float(grad_norm_t)

                if nonfinite:
                    skip_update, skip_reason = spike_guard.record_skip(
                        f"non-finite gradient (norm={grad_norm}, scale={scaler.get_scale():.0f})", update
                    )
                    if skip_update:
                        if rank == 0:
                            print(f"[!] GRPO update {update} SKIPPED: {skip_reason}", flush=True)
                        abort = spike_guard.abort_reason()
                        if abort:
                            raise RuntimeError(f"Aborting GRPO: {abort}; last reason: {skip_reason}")
                        optimizer.zero_grad(set_to_none=True)
                else:
                    scaler.step(optimizer)
                    spike_guard.record_ok(update)
                scaler.update()
                if use_amp and scaler.get_scale() < 1.0:
                    scaler.update(1.0)
                if balancer is not None:
                    balancer.step()

            if distributed:
                dist.all_reduce(m_sums, op=dist.ReduceOp.SUM)
            total_rollouts += int(m_sums[9])

            is_final = (update == args.max_updates - 1)
            is_eval = bool(val_items) and (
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
                dt = max(1e-3, time.time() - t_step_prev)
                t_step_prev = time.time()
                ws = float(world_size)
                n_seq = max(1.0, float(m_sums[9]))
                n_grp = max(1.0, float(m_sums[11]))
                if rank == 0:
                    print(
                        f"[GRPO {update+1:04d}/{args.max_updates}] loss {float(m_sums[0])/ws:+.4f} | "
                        f"pg {float(m_sums[1])/ws:+.4f} | kl {float(m_sums[2])/ws:.4f} | "
                        f"clip {float(m_sums[3])/ws*100:4.1f}% | sft {float(m_sums[4])/ws:.3f} | "
                        f"rew {float(m_sums[5])/n_seq:+.4f} | "
                        f"eos {float(m_sums[6])/n_seq*100:5.1f}% | norep {float(m_sums[7])/n_seq*100:5.1f}% | "
                        f"act {float(m_sums[10])/n_grp*100:4.0f}% | len {float(m_sums[8])/n_seq:5.1f} | "
                        f"lr {lr:.2e} | gnorm {grad_norm:.3f} | "
                        f"dt {dt:.1f}s | mem {mem[0]/GIB:.2f}/{mem[1]/GIB:.2f} GiB | skips {spike_guard.total_skips}",
                        flush=True,
                    )

            val_report = None
            is_best = False
            if is_eval:
                val_report = evaluate_grpo_validation(
                    raw_policy, ref_model, val_items, tok, args.max_new_tokens, seq_len,
                    args.pad_token_id, args.chunk_size, device, use_amp, rank, world_size, distributed,
                )
                if val_report is not None:
                    if val_report["val_reward"] > best_val_reward:
                        best_val_reward = val_report["val_reward"]
                        best_update = update
                        is_best = True
                    if rank == 0:
                        star = " [NEW BEST]" if is_best else ""
                        print(
                            f"[*] Validation @ update {update+1} (greedy rep=1.0): "
                            f"reward={val_report['val_reward']:+.4f} | "
                            f"eos={val_report['val_eos_rate']*100:.1f}% | "
                            f"norep={val_report['val_norep_rate']*100:.1f}% | "
                            f"lang={val_report['val_lang_rate']*100:.1f}% | "
                            f"con={val_report['val_constraint_acc']*100:.1f}% | "
                            f"avg_len={val_report['val_avg_resp_tokens']:.1f} | "
                            f"kl={val_report['val_kl_k3']:.4f}{star}",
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
                        "rollouts_seen": total_rollouts,
                        "best_val_reward": best_val_reward if math.isfinite(best_val_reward) else None,
                        "best_update": best_update if best_update >= 0 else None,
                        "validation": val_report,
                    })
                    train_state = {
                        "update": update,
                        "best_val_reward": best_val_reward,
                        "best_update": best_update,
                        "rollouts_seen": total_rollouts,
                        "run_signature": run_signature,
                    }
                    saved_dir = save_grpo_checkpoint(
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
                    print(f"[*] Saved GRPO checkpoint: {saved_dir}" + (" (+ best/)" if is_best else ""), flush=True)
                if distributed:
                    dist.barrier()

        if distributed:
            dist.barrier()
        if rank == 0:
            atomic_save(raw_policy.state_dict(), out_dir / MODEL_FILE)
            final_meta = dict(base_meta)
            final_meta.update({
                "updates_completed": args.max_updates,
                "rollouts_seen": total_rollouts,
                "best_val_reward": best_val_reward if math.isfinite(best_val_reward) else None,
                "best_update": best_update if best_update >= 0 else None,
                "total_skips": spike_guard.total_skips,
            })
            write_alignment_meta(out_dir, "grpo", final_meta)
            print("=" * 80)
            print(
                f" GRPO Complete! Updates={args.max_updates} | Rollouts={total_rollouts:,} | "
                f"Skips={spike_guard.total_skips}"
            )
            print(f" Final artifact: {out_dir / MODEL_FILE}")
            if (out_dir / "best" / MODEL_FILE).is_file():
                print(
                    f" Best artifact:  {out_dir / 'best' / MODEL_FILE} "
                    f"(val_reward={best_val_reward:+.4f} @ update {best_update+1})"
                )
            print("=" * 80, flush=True)
        if distributed:
            dist.barrier()
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
