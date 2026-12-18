"""
Production Multi-GPU (DDP) Multimodal VLM Trainer for Mini Kimi K3 (MoonViT-V2).

Wakes up the built-in 4-layer scaled ``MoonViT-V2`` vision tower inside
``MiniK3ForCausalLM`` WITHOUT modifying any ``model_code_sha256``-bound files:
- Stage 1 (``--freeze_llm``): freezes the entire 1.15B text LLM and trains ONLY
  ``model.vision`` (17.0M params) on audited EN+ZH image-caption/VQA/OCR/CLEVR
  pairs (224x224 -> 64 visual tokens prepended by ``MiniK3ForCausalLM.forward``).
- Stage 2 (``--no-freeze_llm``): jointly fine-tunes ``model.vision`` (``--vision_lr``)
  and LLM (``--llm_lr``, ``--no_balancer``) with lockstep multimodal + audited
  EN+ZH text-only replay batches (``--text_replay_manifest``) to preserve text
  GRPO EOS/multi-turn quality and knowledge benchmarks.
- Also exports ``load_image_tensor`` and ``generate_vl`` for cached multimodal
  inference (verified against uncached forward in ``train/test_vl_train.py``).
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

from alignment_models import (
    ALIGNMENT_META,
    MODEL_FILE,
    config_for_checkpoint,
    load_causal_model,
    resolve_checkpoint,
)
from alignment_readiness import AlignmentReadinessError, _digest, _read_manifest
from alignment_train import atomic_save, check_output_dir, write_alignment_meta
from chat import sample_next
from chat_template import pack_chat
from config import DEFAULT_CONFIG
from engine.muon import build_optimizer
from engine.spike_guard import SpikeGuard
from sft_train import bucket_length, cosine_warmup_lr

GIB = float(1 << 30)
TRAIN_STATE_FILE = "train_state.pt"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Image Tensor Loader & Cached Multimodal Generation
# ---------------------------------------------------------------------------

def load_image_tensor(image_path: str | Path, image_size: int = 224) -> torch.Tensor:
    """Load an RGB image into a normalized FP32 tensor ``[3, H, W]``."""
    from PIL import Image

    with Image.open(image_path) as im:
        im = im.convert("RGB")
        if im.size != (image_size, image_size):
            im = im.resize((image_size, image_size), Image.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


@torch.no_grad()
def generate_vl(
    model: torch.nn.Module,
    tokenizer,
    pixel_values: torch.Tensor,
    messages: Sequence[Dict[str, str]],
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    max_prompt_length: int = 1024,
    use_amp: Optional[bool] = None,
) -> Tuple[str, List[int], bool]:
    """Generate a cached multimodal response using ``MiniK3ForCausalLM``."""
    model.eval()
    device = next(model.parameters()).device
    prompt_ids, _ = pack_chat(list(messages), tokenizer, max_length=max_prompt_length, add_generation_prompt=True)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    px = pixel_values.to(device=device)
    if px.ndim == 3:
        px = px.unsqueeze(0)

    amp_enabled = (device.type == "cuda") if use_amp is None else bool(use_amp and device.type == "cuda")
    cache = model.new_kv_cache()
    generated: List[int] = []
    hit_eos = False
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
        out = model(ids, pixel_values=px, use_cache=True, past_key_values=cache, logits_to_keep=1)
        for _ in range(max_new_tokens):
            nxt = sample_next(
                out["logits"][:, -1],
                temperature=temperature,
                top_p=top_p,
                generated_ids=generated,
                repetition_penalty=repetition_penalty,
            )
            tid = int(nxt.item())
            if tid == tokenizer.eos_token_id:
                hit_eos = True
                break
            generated.append(tid)
            out = model(nxt, use_cache=True, past_key_values=cache, logits_to_keep=1)
    text = tokenizer.decode(generated).strip()
    return text, generated, hit_eos


# ---------------------------------------------------------------------------
# Audited Multimodal Manifest Verification & Batch Collation
# ---------------------------------------------------------------------------

def verify_vl_manifest(manifest_path: str | Path, vocab_size: int, source_filter: Optional[Sequence[str]] = None) -> dict:
    manifest_path = Path(manifest_path).resolve()
    manifest = _read_manifest(manifest_path, vocab_size)
    meta = manifest["metadata"]
    sources = manifest.get("sources", {})
    names = list(source_filter) if source_filter else list(sources.keys())
    if not names:
        raise AlignmentReadinessError(f"No multimodal sources found in {manifest_path}")

    verified_sources = {}
    for name in names:
        if name not in sources:
            raise AlignmentReadinessError(f"VL source {name!r} not in {manifest_path}")
        info = sources[name]
        if info.get("status") != "complete" or info.get("kind") != "multimodal_sft":
            raise AlignmentReadinessError(f"VL source {name!r} is not complete multimodal_sft")
        if info.get("tokenizer_fingerprint") != meta["tokenizer_fingerprint"]:
            raise AlignmentReadinessError(f"VL source {name!r} tokenizer fingerprint mismatch")
        files = {f["split"]: f for f in info.get("files", [])}
        entry = {}
        for sp in ("train", "validation"):
            if sp not in files:
                continue
            finfo = files[sp]
            p = Path(finfo["path"]).resolve()
            if not p.is_file() or p.stat().st_size != int(finfo.get("bytes", -1)):
                raise AlignmentReadinessError(f"VL {name}/{sp} file size changed: {p}")
            h = _digest(p)
            if h != finfo.get("sha256"):
                raise AlignmentReadinessError(f"VL {name}/{sp} SHA256 mismatch: {p}")
            entry[sp] = {"path": str(p), "sha256": h, "bytes": int(finfo["bytes"])}
        if "train" not in entry:
            raise AlignmentReadinessError(f"VL source {name!r} missing train split")
        verified_sources[name] = entry

    return {
        "manifest": str(manifest_path),
        "manifest_sha256": _digest(manifest_path),
        "tokenizer_fingerprint": meta["tokenizer_fingerprint"],
        "image_size": int(meta.get("image_size", 224)),
        "sources": verified_sources,
    }


def load_vl_rows(
    verified: dict,
    split: str,
    max_text_len: int,
    max_per_source: Optional[int] = None,
    seed: int = 42,
    source_repeat: Optional[Dict[str, int]] = None,
) -> List[dict]:
    rows: List[dict] = []
    rep_map = source_repeat or {}
    for idx, (src_name, sinfo) in enumerate(verified["sources"].items()):
        if split not in sinfo:
            continue
        p = Path(sinfo[split]["path"])
        src_rows = []
        with p.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                r = json.loads(line)
                if len(r["input_ids"]) <= max_text_len and any(x != -100 for x in r["labels"]):
                    src_rows.append({
                        "source": src_name,
                        "image_path": r["image_path"],
                        "input_ids": r["input_ids"],
                        "labels": r["labels"],
                    })
        if max_per_source is not None and len(src_rows) > max_per_source:
            rng = random.Random(seed + 1009 * (idx + 1))
            rng.shuffle(src_rows)
            src_rows = src_rows[:max_per_source]
        mult = max(1, int(rep_map.get(src_name, 1))) if split == "train" else 1
        for _ in range(mult):
            rows.extend(src_rows)
    return rows


def parse_source_repeat(items: Optional[Sequence[str]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for raw in items or ():
        if "=" not in raw:
            raise ValueError(f"Invalid --source_repeat entry {raw!r}; expected NAME=MULT")
        k, v = raw.split("=", 1)
        m = int(v)
        if m < 1:
            raise ValueError(f"--source_repeat multiplier must be >= 1, got {raw!r}")
        out[k.strip()] = m
    return out


def load_text_replay_rows(sft_manifest_path: str | Path, vocab_size: int, max_len: int, target_count: int, seed: int) -> List[dict]:
    """Load audited text-only EN+ZH replay dialogues from ``sft-v2/MANIFEST.json``."""
    mpath = Path(sft_manifest_path).resolve()
    manifest = _read_manifest(mpath, vocab_size)
    names = [s for s in ("ultrachat_200k", "smoltalk_zh", "sharegpt_zh", "openhermes") if s in manifest["sources"]]
    per_src = max(1, target_count // max(1, len(names)))
    out: List[dict] = []
    for idx, name in enumerate(names):
        info = manifest["sources"][name]
        tr = next(f for f in info["files"] if f["split"] == "train")
        p = Path(tr["path"]).resolve()
        if p.stat().st_size != int(tr["bytes"]) or _digest(p) != tr["sha256"]:
            raise AlignmentReadinessError(f"Replay source {name} hash mismatch")
        rng = random.Random(seed + 7919 * (idx + 1))
        buf: List[dict] = []
        seen = 0
        with p.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                r = json.loads(line)
                if len(r["input_ids"]) <= max_len and any(x != -100 for x in r["labels"]):
                    seen += 1
                    item = {"input_ids": r["input_ids"], "labels": r["labels"]}
                    if len(buf) < per_src:
                        buf.append(item)
                    else:
                        j = rng.randrange(seen)
                        if j < per_src:
                            buf[j] = item
        out.extend(buf)
    random.Random(seed + 55).shuffle(out)
    return out


def collate_vl_batch(
    items: Sequence[dict],
    image_size: int,
    pad_token_id: int,
    max_text_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    max_l = bucket_length(max(len(x["input_ids"]) for x in items), max_text_len)
    bsz = len(items)
    ids = torch.full((bsz, max_l), int(pad_token_id), dtype=torch.long)
    labs = torch.full((bsz, max_l), -100, dtype=torch.long)
    imgs = torch.stack([load_image_tensor(x["image_path"], image_size=image_size) for x in items], dim=0)
    sup = 0
    for i, x in enumerate(items):
        seq = x["input_ids"]
        lab = x["labels"]
        ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        labs[i, :len(lab)] = torch.tensor(lab, dtype=torch.long)
        sup += sum(1 for t in lab if t != -100)
    return (
        ids.to(device, non_blocking=True),
        labs.to(device, non_blocking=True),
        imgs.to(device, non_blocking=True),
        sup,
    )


def collate_text_batch(
    items: Sequence[dict],
    pad_token_id: int,
    max_text_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    max_l = bucket_length(max(len(x["input_ids"]) for x in items), max_text_len)
    bsz = len(items)
    ids = torch.full((bsz, max_l), int(pad_token_id), dtype=torch.long)
    labs = torch.full((bsz, max_l), -100, dtype=torch.long)
    sup = 0
    for i, x in enumerate(items):
        seq = x["input_ids"]
        lab = x["labels"]
        ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        labs[i, :len(lab)] = torch.tensor(lab, dtype=torch.long)
        sup += sum(1 for t in lab if t != -100)
    return ids.to(device, non_blocking=True), labs.to(device, non_blocking=True), sup


# ---------------------------------------------------------------------------
# Distributed Multimodal Validation & Checkpointing
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_vl_validation(
    raw_model: torch.nn.Module,
    val_rows: Sequence[dict],
    image_size: int,
    pad_token_id: int,
    max_text_len: int,
    micro_batch_size: int,
    device: torch.device,
    use_amp: bool,
    rank: int,
    world_size: int,
    distributed: bool,
) -> Optional[dict]:
    if not val_rows:
        return None
    was_training = raw_model.training
    raw_model.eval()
    by_src: Dict[str, List[dict]] = {}
    for r in val_rows:
        by_src.setdefault(r["source"], []).append(r)

    per_source = {}
    lms = []
    for src_name in sorted(by_src.keys()):
        rows = by_src[src_name]
        mine = [rows[i] for i in range(rank, len(rows), world_size)]
        stats = torch.zeros(2, device=device, dtype=torch.float64)
        for s in range(0, len(mine), micro_batch_size):
            chunk = mine[s:s + micro_batch_size]
            ids, labs, imgs, sup = collate_vl_batch(chunk, image_size, pad_token_id, max_text_len, device)
            if sup <= 0:
                continue
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = raw_model(ids, labels=labs, pixel_values=imgs, compute_logits=False)
            stats[0] += float(out["lm_loss"].detach()) * sup
            stats[1] += float(sup)
        if distributed:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        val_lm = float(stats[0]) / max(1.0, float(stats[1]))
        per_source[src_name] = {"samples": len(rows), "sup_tokens": int(stats[1]), "val_lm": round(val_lm, 6)}
        lms.append(val_lm)

    raw_model.train(was_training)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"macro_val_lm": round(sum(lms) / max(1, len(lms)), 6), "per_source": per_source}


def _step_number(path: Path) -> int:
    try:
        return int(path.name.split("_", 1)[1])
    except (IndexError, ValueError):
        return -1


def save_vl_checkpoint(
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
        atomic_save({"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), **train_state}, tmp / TRAIN_STATE_FILE)
        write_alignment_meta(tmp, "sft", meta_payload)
        cp = tmp / "COMPLETE"
        cp.write_text(f"update={train_state['update']}\n", encoding="utf-8")
        with cp.open("rb") as h:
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
    p = argparse.ArgumentParser(description="Mini Kimi K3 Multi-GPU (DDP) MoonViT-V2 Multimodal Trainer")
    p.add_argument("--checkpoint", required=True, help="Starting aligned LM checkpoint")
    p.add_argument("--vl-manifest", default="/data/mini-k3/data/vl-v1/MANIFEST.json")
    p.add_argument("--sources", nargs="*", default=None, help="Optional subset of VL source names")
    p.add_argument("--source_repeat", nargs="*", default=None,
                   help="Optional per-source integer repeat multipliers for train split, e.g. llava_zh=3 llava_en=3")
    p.add_argument("--output_dir", default="/data/mini-k3/checkpoints/alignment-vl")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--freeze_llm", action=argparse.BooleanOptionalAction, default=True,
                   help="Stage 1: freeze 1.15B LLM and train only MoonViT-V2 vision tower")
    p.add_argument("--text_replay_manifest", default=None,
                   help="Optional audited SFT manifest for lockstep text-only replay during Stage 2")
    p.add_argument("--text_replay_ratio", type=float, default=0.30)
    p.add_argument("--sequence_length", type=int, default=None)
    p.add_argument("--max_text_tokens", type=int, default=512)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max_updates", type=int, default=None)
    p.add_argument("--micro_batch_size", type=int, default=4)
    p.add_argument("--grad_accum_steps", type=int, default=8)
    p.add_argument("--vision_lr", type=float, default=3.0e-4)
    p.add_argument("--llm_lr", type=float, default=1.5e-5)
    p.add_argument("--min_lr_frac", type=float, default=0.10)
    p.add_argument("--warmup_frac", type=float, default=0.10)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--init_vision_rms_match", action=argparse.BooleanOptionalAction, default=None,
                   help="Rescale untrained vision.projector.weight so initial vis_rms matches embed_tokens RMS (default: True in Stage 1, False in Stage 2)")
    p.add_argument("--vis_rms_target", type=float, default=0.25,
                   help="Upper RMS target for MoonViT outputs to prevent mHC Sinkhorn overflow (<=0 disables)")
    p.add_argument("--vis_rms_reg", type=float, default=1.0,
                   help="Quadratic hinge penalty weight when MoonViT output RMS exceeds --vis_rms_target")
    p.add_argument("--pad_token_id", type=int, default=163839)
    p.add_argument("--eval_interval", type=int, default=100)
    p.add_argument("--save_interval", type=int, default=200)
    p.add_argument("--keep_last", type=int, default=3)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--val_max_per_source", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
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
            raise RuntimeError("Distributed VL training requires CUDA")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=60))
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    vis_hook_handle = None
    try:
        info = resolve_checkpoint(args.checkpoint)
        cfg = config_for_checkpoint(info)
        seq_len = int(args.sequence_length or info.sequence_length or DEFAULT_CONFIG.sequence_length)
        cfg.sequence_length = seq_len

        verified = verify_vl_manifest(args.vl_manifest, cfg.vocab_size, source_filter=args.sources)
        image_size = verified["image_size"]

        out_dir = Path(args.output_dir).resolve()
        if rank == 0:
            check_output_dir(out_dir, "sft", args.overwrite, (info.directory,))
            out_dir.mkdir(parents=True, exist_ok=True)
        if distributed:
            dist.barrier()

        rep_map = parse_source_repeat(args.source_repeat)
        tr_vl = load_vl_rows(verified, "train", max_text_len=args.max_text_tokens, seed=args.seed, source_repeat=rep_map)
        va_vl = load_vl_rows(
            verified, "validation", max_text_len=args.max_text_tokens, max_per_source=args.val_max_per_source, seed=args.seed
        )
        if not tr_vl:
            raise ValueError("No valid multimodal train samples found")

        # Build synchronized micro-batch schedule across epochs
        mbs = max(1, int(args.micro_batch_size))
        step_group = mbs * world_size
        full_ep = int(math.floor(args.epochs))
        frac_ep = args.epochs - full_ep
        ep_specs = [(e, 1.0) for e in range(full_ep)]
        if frac_ep > 1e-9:
            ep_specs.append((full_ep, frac_ep))

        vl_batches: List[List[dict]] = []
        for ep_i, frac in ep_specs:
            pool = list(tr_vl)
            random.Random(args.seed + 104729 * (ep_i + 1)).shuffle(pool)
            if frac < 1.0:
                pool = pool[:max(step_group, int(round(len(pool) * frac)))]
            usable = (len(pool) // step_group) * step_group
            for off in range(0, usable, step_group):
                vl_batches.append(pool[off:off + step_group])

        replay_batches: List[List[dict]] = []
        if (not args.freeze_llm) and args.text_replay_manifest and args.text_replay_ratio > 0.0:
            want_batches = max(1, int(round(len(vl_batches) * args.text_replay_ratio / max(1e-6, 1.0 - args.text_replay_ratio))))
            rep_rows = load_text_replay_rows(
                args.text_replay_manifest, cfg.vocab_size, args.max_text_tokens, want_batches * step_group, seed=args.seed
            )
            if rep_rows:
                for i in range(want_batches):
                    batch = [rep_rows[(i * step_group + k) % len(rep_rows)] for k in range(step_group)]
                    replay_batches.append(batch)

        schedule: List[Tuple[str, List[dict]]] = [("vl", b) for b in vl_batches] + [("text", b) for b in replay_batches]
        random.Random(args.seed + 99991).shuffle(schedule)
        ga = max(1, int(args.grad_accum_steps))
        schedule_updates = len(schedule) // ga
        if schedule_updates < 1:
            raise ValueError(f"Not enough synchronized batches ({len(schedule)}) for grad_accum_steps={ga}")
        total_updates = schedule_updates if args.max_updates is None else min(schedule_updates, int(args.max_updates))

        raw_model, _, _ = load_causal_model(args.checkpoint, device=device, config=cfg)

        # Calibrate never-trained MoonViT projector scale in Stage 1 so visual embeddings
        # enter the frozen LLM at the same RMS (~0.022) as embed_tokens instead of ~18x larger.
        do_rms_match = bool(args.freeze_llm) if args.init_vision_rms_match is None else bool(args.init_vision_rms_match)
        init_calib_info = None
        if do_rms_match:
            with torch.no_grad():
                was_tr = raw_model.training
                raw_model.eval()
                gen = torch.Generator().manual_seed(0)
                probe = torch.randn(2, 3, image_size, image_size, generator=gen, dtype=torch.float32).to(device)
                emb_rms = float(raw_model.embed_tokens.weight.detach().float().pow(2).mean().sqrt().item())
                vis_rms_before = float(raw_model.vision(probe).detach().float().pow(2).mean().sqrt().item())
                if vis_rms_before > 1e-6 and emb_rms > 1e-6:
                    factor = emb_rms / vis_rms_before
                    raw_model.vision.projector.weight.mul_(factor)
                    if distributed:
                        dist.broadcast(raw_model.vision.projector.weight.data, src=0)
                    vis_rms_after = float(raw_model.vision(probe).detach().float().pow(2).mean().sqrt().item())
                    init_calib_info = {
                        "factor": round(factor, 6),
                        "emb_rms": round(emb_rms, 6),
                        "vis_rms_before": round(vis_rms_before, 6),
                        "vis_rms_after": round(vis_rms_after, 6),
                    }
                    if rank == 0:
                        print(
                            f"[*] Calibrated vision.projector.weight x{factor:.5f} "
                            f"(vis_rms {vis_rms_before:.4f} -> {vis_rms_after:.4f}, target emb_rms={emb_rms:.4f})",
                            flush=True,
                        )
                raw_model.train(was_tr)
                del probe

        vis_capture_active = [False]
        vis_holder: List[Optional[torch.Tensor]] = [None]

        def _vis_hook(_mod, _inp, output):
            if vis_capture_active[0]:
                vis_holder[0] = output

        vis_hook_handle = raw_model.vision.register_forward_hook(_vis_hook)

        vision_params, llm_params = [], []
        for name, param in raw_model.named_parameters():
            if name.startswith("vision."):
                param.requires_grad = True
                vision_params.append(param)
            else:
                param.requires_grad = not args.freeze_llm
                if not args.freeze_llm:
                    llm_params.append(param)

        raw_model.train()
        model = (
            DDP(
                raw_model,
                device_ids=[local_rank],
                broadcast_buffers=False,
                find_unused_parameters=(not args.freeze_llm),
                gradient_as_bucket_view=True,
            )
            if distributed
            else raw_model
        )

        if args.freeze_llm:
            optimizer = torch.optim.AdamW(vision_params, lr=args.vision_lr, weight_decay=args.weight_decay)
            base_lrs = [args.vision_lr]
        else:
            # HybridOptimizer (Muon+AdamW) for LLM + AdamW-only group for vision tower at distinct learning rates
            for p in vision_params:
                p.adam_only = True
            optimizer = build_optimizer(
                llm_params,
                lr=args.llm_lr,
                weight_decay=args.weight_decay,
                muon_update_scale=cfg.muon_update_scale,
            )
            optimizer.add_param_group({"params": vision_params, "lr": args.vision_lr, "weight_decay": args.weight_decay})
            base_lrs = [pg["lr"] for pg in optimizer.param_groups]

        trainable = vision_params + llm_params
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_amp)
        spike_guard = SpikeGuard(max_consecutive_skips=12)

        if rank == 0:
            v_n = sum(p.numel() for p in vision_params)
            l_n = sum(p.numel() for p in llm_params)
            print("=" * 80)
            print(
                f" Mini Kimi K3 MoonViT-V2 Multimodal Training | Stage={'1 (Vision-Only)' if args.freeze_llm else '2 (Joint VL+Text)'} "
                f"| World={world_size}"
            )
            print(f" Base:   {info.model_file}")
            print(f" Output: {out_dir}")
            print(f" Params: vision={v_n:,} trainable | llm={l_n:,} trainable | image={image_size}x{image_size}")
            print(
                f" Data:   VL train={len(tr_vl):,} ({len(vl_batches)} mb) | replay={len(replay_batches)} mb | "
                f"val={len(va_vl):,} | updates={total_updates}/{schedule_updates} (GA={ga}, mbs={mbs})"
            )
            print(
                f" LR:     vision={args.vision_lr:.2e}" + (f" | llm={args.llm_lr:.2e}" if not args.freeze_llm else "")
                + f" | amp={use_amp} | vis_rms_target={args.vis_rms_target} (reg={args.vis_rms_reg})"
            )
            print("=" * 80, flush=True)

        base_meta = {
            "base_checkpoint": str(info.model_file),
            "sequence_length": seq_len,
            "image_size": image_size,
            "freeze_llm": bool(args.freeze_llm),
            "init_vision_calibration": init_calib_info,
            "vl_dataset": verified,
            "args": {k: v for k, v in vars(args).items()},
        }

        best_val_lm = float("inf")
        best_update = -1
        if va_vl:
            v0 = evaluate_vl_validation(
                raw_model, va_vl, image_size, args.pad_token_id, args.max_text_tokens, mbs,
                device, use_amp, rank, world_size, distributed,
            )
            if v0 is not None:
                base_meta["init_validation"] = v0
                if rank == 0:
                    parts = " | ".join(f"{k}:{v['val_lm']:.4f}" for k, v in v0["per_source"].items())
                    print(f"[*] Validation @ init: macro_val_lm={v0['macro_val_lm']:.4f} | {parts}", flush=True)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        interval_samples = 0

        for update in range(total_updates):
            lr_mult = cosine_warmup_lr(update, schedule_updates, 1.0, args.warmup_frac, args.min_lr_frac)
            for pg, blr in zip(optimizer.param_groups, base_lrs):
                pg["lr"] = blr * lr_mult

            step_jobs = schedule[update * ga:(update + 1) * ga]
            optimizer.zero_grad(set_to_none=True)
            # [lm_ce_sum, sup_tok_sum, samples, vis_rms_sum, vis_mb_count]
            sums = torch.zeros(5, device=device, dtype=torch.float64)

            for m_i, (kind, global_batch) in enumerate(step_jobs):
                local_items = global_batch[rank * mbs:(rank + 1) * mbs]
                is_last = (m_i == len(step_jobs) - 1)
                sync_ctx = nullcontext() if (not distributed or is_last) else model.no_sync()
                with sync_ctx:
                    if kind == "vl":
                        ids, labs, imgs, sup = collate_vl_batch(local_items, image_size, args.pad_token_id, args.max_text_tokens, device)
                        vis_holder[0] = None
                        vis_capture_active[0] = True
                        try:
                            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                                out = model(ids, labels=labs, pixel_values=imgs, compute_logits=False)
                                loss = out["loss"]
                                vis_out = vis_holder[0]
                                vis_holder[0] = None
                                if vis_out is not None:
                                    vis_rms_t = vis_out.float().pow(2).mean().add(1e-12).sqrt()
                                    sums[3] += float(vis_rms_t.detach())
                                    sums[4] += 1.0
                                    if args.vis_rms_target > 0.0 and args.vis_rms_reg > 0.0:
                                        excess = torch.relu(vis_rms_t - args.vis_rms_target)
                                        loss = loss + args.vis_rms_reg * (excess * excess)
                        finally:
                            vis_capture_active[0] = False
                            vis_holder[0] = None
                        del imgs
                    else:
                        ids, labs, sup = collate_text_batch(local_items, args.pad_token_id, args.max_text_tokens, device)
                        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                            out = model(ids, labels=labs, compute_logits=False)
                            loss = out["loss"]
                    scaler.scale(loss / len(step_jobs)).backward()
                sums[0] += float(out["lm_loss"].detach()) * sup
                sums[1] += float(sup)
                sums[2] += float(len(local_items))
                del ids, labs, out, loss

            if distributed:
                dist.all_reduce(sums, op=dist.ReduceOp.SUM)
            mean_lm = float(sums[0]) / max(1.0, float(sums[1]))
            mean_vis_rms = float(sums[3]) / max(1.0, float(sums[4])) if float(sums[4]) > 0 else 0.0
            interval_samples += int(sums[2])

            scaler.unscale_(optimizer)
            grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable, max_norm=args.max_grad_norm)
            nonfinite_t = (~torch.isfinite(grad_norm_t)).to(torch.int32).reshape(1)
            if distributed:
                dist.all_reduce(nonfinite_t, op=dist.ReduceOp.MAX)
            nonfinite = bool(nonfinite_t.item())
            grad_norm = float(grad_norm_t)

            if nonfinite:
                skip_update, skip_reason = spike_guard.record_skip(
                    f"non-finite gradient (norm={grad_norm}, scale={scaler.get_scale():.1f}, vis_rms={mean_vis_rms:.3f})", update
                )
                if skip_update:
                    if rank == 0:
                        print(f"[!] VL update {update} SKIPPED: {skip_reason}", flush=True)
                    abort = spike_guard.abort_reason()
                    if abort:
                        raise RuntimeError(f"Aborting VL training: {abort}; last: {skip_reason}")
                    optimizer.zero_grad(set_to_none=True)
            else:
                if grad_norm == 0.0 and rank == 0:
                    print(
                        f"[!] VL update {update+1}: zero gradient norm (scale={scaler.get_scale():.1f}, vis_rms={mean_vis_rms:.3f})",
                        flush=True,
                    )
                scaler.step(optimizer)
                spike_guard.record_ok(update)
            scaler.update()
            if use_amp and scaler.get_scale() < 1.0:
                scaler.update(1.0)

            is_final = (update == total_updates - 1)
            is_eval = bool(va_vl) and (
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
                dt = max(1e-3, time.time() - t0)
                sps = interval_samples / dt
                t0 = time.time()
                interval_samples = 0
                if rank == 0:
                    extra = f" | lr_l {args.llm_lr*lr_mult:.2e}" if not args.freeze_llm else ""
                    sc = f" | scale {scaler.get_scale():.0f}" if use_amp else ""
                    print(
                        f"[VL {update+1:04d}/{total_updates}] lm {mean_lm:.4f} | lr_v {args.vision_lr*lr_mult:.2e}{extra} | "
                        f"gnorm {grad_norm:.3f} | vrms {mean_vis_rms:.3f}{sc} | samp/s {sps:5.1f} | "
                        f"mem {mem[0]/GIB:.2f}/{mem[1]/GIB:.2f} GiB | skips {spike_guard.total_skips}",
                        flush=True,
                    )

            val_report = None
            is_best = False
            if is_eval:
                val_report = evaluate_vl_validation(
                    raw_model, va_vl, image_size, args.pad_token_id, args.max_text_tokens, mbs,
                    device, use_amp, rank, world_size, distributed,
                )
                if val_report is not None:
                    if val_report["macro_val_lm"] < best_val_lm:
                        best_val_lm = val_report["macro_val_lm"]
                        best_update = update
                        is_best = True
                    if rank == 0:
                        star = " [NEW BEST]" if is_best else ""
                        parts = " | ".join(f"{k}:{v['val_lm']:.4f}" for k, v in val_report["per_source"].items())
                        print(f"[*] Validation @ update {update+1}: macro_val_lm={val_report['macro_val_lm']:.4f} | {parts}{star}", flush=True)

            if is_save or is_best:
                if distributed:
                    dist.barrier()
                if rank == 0:
                    meta_step = dict(base_meta)
                    meta_step.update({"update": update, "updates_completed": update + 1, "best_val_lm": best_val_lm, "validation": val_report})
                    tstate = {"update": update, "best_val_lm": best_val_lm, "best_update": best_update}
                    saved = save_vl_checkpoint(
                        out_dir, f"step_{update+1:06d}", raw_model, optimizer, scaler, tstate, meta_step,
                        is_best=is_best, keep_last=args.keep_last,
                    )
                    print(f"[*] Saved VL checkpoint: {saved}" + (" (+ best/)" if is_best else ""), flush=True)
                if distributed:
                    dist.barrier()

        if distributed:
            dist.barrier()
        if rank == 0:
            atomic_save(raw_model.state_dict(), out_dir / MODEL_FILE)
            final_meta = dict(base_meta)
            final_meta.update({
                "updates_completed": total_updates,
                "best_val_lm": best_val_lm if math.isfinite(best_val_lm) else None,
                "best_update": best_update if best_update >= 0 else None,
                "total_skips": spike_guard.total_skips,
            })
            write_alignment_meta(out_dir, "sft", final_meta)
            print("=" * 80)
            print(f" VL Training Complete! Updates={total_updates} | Skips={spike_guard.total_skips}")
            print(f" Best artifact: {out_dir / 'best' / MODEL_FILE} (macro_val_lm={best_val_lm:.4f} @ update {best_update+1})")
            print("=" * 80, flush=True)
        if distributed:
            dist.barrier()
    finally:
        if vis_hook_handle is not None:
            vis_hook_handle.remove()
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
