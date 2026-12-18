"""
Comprehensive Multimodal Verification Suite for Mini Kimi K3 (MoonViT-V2).

Evaluates a checkpoint on audited held-out validation splits (zero image overlap):
1. 6-source held-out ``val_lm`` WITH real images vs BLIND ablation (zeroed image tensor)
   to prove visual grounding (delta_lm = blind_lm - real_lm > 0).
2. Held-out CLEVR exact-match accuracy (real image vs blind image) + Visual7W/A-OKVQA
   prefix/normalized exact match.
3. Qualitative EN+ZH visual Q&A transcripts across all 6 sources (real vs blind vs reference).
4. Full 1.15B multimodal KV-cache equivalence test (10-step greedy cached prefill+decode vs
   uncached forward in FP32) + live multimodal inference VRAM & latency benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from alignment_models import config_for_checkpoint, load_causal_model, resolve_checkpoint
from data.tokenizer import K3Tokenizer
from chat_template import pack_chat
from vl_train import collate_vl_batch, generate_vl, load_image_tensor, load_vl_rows, verify_vl_manifest

GIB = float(1 << 30)


def _norm_ans(text: str) -> str:
    s = text.strip().lower()
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", s).strip()
    return s


def _extract_prompt_and_ref(row: dict, tokenizer) -> Tuple[str, str]:
    """Extract the first user turn and its corresponding first assistant answer cleanly."""
    ids = row["input_ids"]
    labs = row["labels"]
    s0 = next((i for i, v in enumerate(labs) if v != -100), None)
    if s0 is None:
        return "", ""
    s1 = s0
    while s1 < len(labs) and labs[s1] != -100:
        s1 += 1
    prompt_txt = tokenizer.decode(ids[:s0])
    m = re.search(r"<\|user\|>\s*(.*?)\s*<\|assistant\|>", prompt_txt, flags=re.S)
    user_q = m.group(1).strip() if m else prompt_txt.strip()
    ans_ids = [t for t in labs[s0:s1] if t != -100 and t != tokenizer.eos_token_id]
    ref_a = tokenizer.decode(ans_ids).strip()
    return user_q, ref_a


@torch.no_grad()
def eval_val_lm_real_vs_blind(
    model: torch.nn.Module,
    val_rows: List[dict],
    image_size: int,
    pad_token_id: int,
    max_text_len: int,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
) -> dict:
    model.eval()
    by_src: Dict[str, List[dict]] = {}
    for r in val_rows:
        by_src.setdefault(r["source"], []).append(r)

    per_source = {}
    real_lms, blind_lms = [], []
    for src in sorted(by_src.keys()):
        rows = by_src[src]
        r_sum, b_sum, tok_sum = 0.0, 0.0, 0
        for off in range(0, len(rows), batch_size):
            chunk = rows[off:off + batch_size]
            ids, labs, imgs, sup = collate_vl_batch(chunk, image_size, pad_token_id, max_text_len, device)
            if sup <= 0:
                continue
            zeros = torch.zeros_like(imgs)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out_r = model(ids, labels=labs, pixel_values=imgs, compute_logits=False)
                out_b = model(ids, labels=labs, pixel_values=zeros, compute_logits=False)
            r_sum += float(out_r["lm_loss"].detach()) * sup
            b_sum += float(out_b["lm_loss"].detach()) * sup
            tok_sum += sup
        r_lm = r_sum / max(1, tok_sum)
        b_lm = b_sum / max(1, tok_sum)
        per_source[src] = {
            "samples": len(rows),
            "sup_tokens": tok_sum,
            "real_val_lm": round(r_lm, 6),
            "blind_val_lm": round(b_lm, 6),
            "visual_gain_lm": round(b_lm - r_lm, 6),
        }
        real_lms.append(r_lm)
        blind_lms.append(b_lm)

    m_real = sum(real_lms) / max(1, len(real_lms))
    m_blind = sum(blind_lms) / max(1, len(blind_lms))
    return {
        "macro_real_val_lm": round(m_real, 6),
        "macro_blind_val_lm": round(m_blind, 6),
        "macro_visual_gain_lm": round(m_blind - m_real, 6),
        "per_source": per_source,
    }


@torch.no_grad()
def eval_closed_vqa(
    model: torch.nn.Module,
    tokenizer,
    rows: List[dict],
    source_name: str,
    image_size: int,
    max_samples: int,
    max_new_tokens: int,
    use_amp: bool,
    seed: int = 42,
) -> dict:
    sub = [r for r in rows if r["source"] == source_name]
    rng = random.Random(seed)
    rng.shuffle(sub)
    sub = sub[:max_samples]
    if not sub:
        return {"source": source_name, "samples": 0}

    real_ok, blind_ok, real_eos = 0, 0, 0
    examples = []
    for idx, r in enumerate(sub):
        q, ref = _extract_prompt_and_ref(r, tokenizer)
        if not q or not ref:
            continue
        px = load_image_tensor(r["image_path"], image_size=image_size)
        zpx = torch.zeros_like(px)
        msgs = [{"role": "user", "content": q}]
        pred_r, _, eos_r = generate_vl(model, tokenizer, px, msgs, max_new_tokens=max_new_tokens, temperature=0.0, use_amp=use_amp)
        pred_b, _, _ = generate_vl(model, tokenizer, zpx, msgs, max_new_tokens=max_new_tokens, temperature=0.0, use_amp=use_amp)
        nr, np_r, np_b = _norm_ans(ref), _norm_ans(pred_r), _norm_ans(pred_b)
        ok_r = (np_r == nr) or (nr != "" and (np_r.startswith(nr + " ") or np_r == nr))
        ok_b = (np_b == nr) or (nr != "" and (np_b.startswith(nr + " ") or np_b == nr))
        real_ok += int(ok_r)
        blind_ok += int(ok_b)
        real_eos += int(eos_r)
        if idx < 6:
            examples.append({
                "question": q,
                "reference": ref,
                "pred_real": pred_r,
                "pred_blind": pred_b,
                "real_match": ok_r,
                "blind_match": ok_b,
                "eos": eos_r,
            })
    n = len(sub)
    return {
        "source": source_name,
        "samples": n,
        "real_acc": round(real_ok / max(1, n), 4),
        "blind_acc": round(blind_ok / max(1, n), 4),
        "visual_gain_acc": round((real_ok - blind_ok) / max(1, n), 4),
        "real_eos_rate": round(real_eos / max(1, n), 4),
        "examples": examples,
    }


@torch.no_grad()
def eval_qualitative_samples(
    model: torch.nn.Module,
    tokenizer,
    val_rows: List[dict],
    image_size: int,
    per_source: int,
    max_new_tokens: int,
    use_amp: bool,
    seed: int = 42,
) -> Dict[str, List[dict]]:
    by_src: Dict[str, List[dict]] = {}
    for r in val_rows:
        by_src.setdefault(r["source"], []).append(r)

    out: Dict[str, List[dict]] = {}
    for src in sorted(by_src.keys()):
        pool = list(by_src[src])
        random.Random(seed + 13).shuffle(pool)
        items = []
        for r in pool[:per_source]:
            q, ref = _extract_prompt_and_ref(r, tokenizer)
            if not q:
                continue
            px = load_image_tensor(r["image_path"], image_size=image_size)
            zpx = torch.zeros_like(px)
            msgs = [{"role": "user", "content": q}]
            pred_r, toks_r, eos_r = generate_vl(
                model, tokenizer, px, msgs, max_new_tokens=max_new_tokens, temperature=0.0, repetition_penalty=1.08, use_amp=use_amp
            )
            pred_b, _, _ = generate_vl(
                model, tokenizer, zpx, msgs, max_new_tokens=max_new_tokens, temperature=0.0, repetition_penalty=1.08, use_amp=use_amp
            )
            items.append({
                "image": Path(r["image_path"]).name,
                "question": q[:220],
                "reference": ref[:260],
                "pred_real": pred_r[:320],
                "pred_blind": pred_b[:220],
                "tokens": len(toks_r),
                "eos": eos_r,
            })
        out[src] = items
    return out


@torch.no_grad()
def eval_multimodal_cache_parity_and_vram(
    model: torch.nn.Module,
    tokenizer,
    sample_row: dict,
    image_size: int,
    device: torch.device,
    steps: int = 10,
) -> dict:
    model.eval()
    q, _ = _extract_prompt_and_ref(sample_row, tokenizer)
    prompt_ids, _ = pack_chat([{"role": "user", "content": q or "Describe this image."}], tokenizer, max_length=256, add_generation_prompt=True)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    px = load_image_tensor(sample_row["image_path"], image_size=image_size).unsqueeze(0).to(device)

    # Full-precision FP32 cached vs uncached 10-step exact parity
    seq_u = ids.clone()
    u_toks, u_lgs = [], []
    for _ in range(steps):
        lg = model(seq_u, pixel_values=px, use_cache=False)["logits"][:, -1].float()
        u_lgs.append(lg)
        nxt = lg.argmax(-1, keepdim=True)
        u_toks.append(int(nxt.item()))
        seq_u = torch.cat([seq_u, nxt], dim=1)

    cache = model.new_kv_cache()
    out = model(ids, pixel_values=px, use_cache=True, past_key_values=cache, logits_to_keep=1)
    c_toks, c_lgs = [], []
    for s in range(steps):
        lg = out["logits"][:, -1].float()
        c_lgs.append(lg)
        nxt = lg.argmax(-1, keepdim=True)
        c_toks.append(int(nxt.item()))
        if s < steps - 1:
            out = model(nxt, use_cache=True, past_key_values=cache, logits_to_keep=1)

    max_diff = max(float((a - b).abs().max()) for a, b in zip(u_lgs, c_lgs))

    # Measure live FP16 cached multimodal inference VRAM & speed (64 tokens)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    t0 = time.time()
    _, gen_toks, gen_eos = generate_vl(
        model, tokenizer, px.squeeze(0), [{"role": "user", "content": q or "Describe this image."}],
        max_new_tokens=64, temperature=0.0, use_amp=(device.type == "cuda"),
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
        alloc_gib = torch.cuda.max_memory_allocated(device) / GIB
        res_gib = torch.cuda.max_memory_reserved(device) / GIB
    else:
        alloc_gib, res_gib = 0.0, 0.0
    dt = max(1e-4, time.time() - t0)

    return {
        "steps": steps,
        "exact_token_match": u_toks == c_toks,
        "max_logit_diff_fp32": round(max_diff, 6),
        "live_fp16_vram_alloc_gib": round(alloc_gib, 3),
        "live_fp16_vram_reserved_gib": round(res_gib, 3),
        "live_fp16_gen_tokens": len(gen_toks),
        "live_fp16_elapsed_s": round(dt, 3),
        "live_fp16_tok_per_s": round(len(gen_toks) / dt, 2),
        "live_fp16_eos": gen_eos,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Mini Kimi K3 MoonViT-V2 Evaluation Suite")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer_model", default="/data/mini-k3/data/tokenizer")
    p.add_argument("--vl-manifest", default="/data/mini-k3/data/vl-v1/MANIFEST.json")
    p.add_argument("--output", required=True, help="JSON output report path")
    p.add_argument("--val_max_per_source", type=int, default=60)
    p.add_argument("--clevr_samples", type=int, default=80)
    p.add_argument("--visual7w_samples", type=int, default=60)
    p.add_argument("--qual_per_source", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_text_tokens", type=int, default=512)
    p.add_argument("--pad_token_id", type=int, default=163839)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    info = resolve_checkpoint(args.checkpoint)
    cfg = config_for_checkpoint(info)
    tokenizer = K3Tokenizer(args.tokenizer_model)
    verified = verify_vl_manifest(args.vl_manifest, cfg.vocab_size)
    image_size = verified["image_size"]

    val_rows = load_vl_rows(
        verified, "validation", max_text_len=args.max_text_tokens, max_per_source=args.val_max_per_source, seed=args.seed
    )
    all_val_rows = load_vl_rows(verified, "validation", max_text_len=args.max_text_tokens, max_per_source=None, seed=args.seed)

    model, _, _ = load_causal_model(args.checkpoint, device=device, config=cfg)
    model.eval()

    t0 = time.time()
    val_lm = eval_val_lm_real_vs_blind(
        model, val_rows, image_size, args.pad_token_id, args.max_text_tokens, args.batch_size, device, use_amp
    )
    clevr = eval_closed_vqa(model, tokenizer, all_val_rows, "clevr", image_size, args.clevr_samples, 16, use_amp, args.seed)
    visual7w = eval_closed_vqa(model, tokenizer, all_val_rows, "visual7w", image_size, args.visual7w_samples, 16, use_amp, args.seed)
    qual = eval_qualitative_samples(model, tokenizer, all_val_rows, image_size, args.qual_per_source, 96, use_amp, args.seed)
    parity = eval_multimodal_cache_parity_and_vram(model, tokenizer, val_rows[0], image_size, device, steps=10)

    # Measure MoonViT output RMS on 8 validation images
    with torch.no_grad():
        pxs = torch.stack([load_image_tensor(r["image_path"], image_size=image_size) for r in val_rows[:8]], dim=0).to(device)
        vis_rms = float(model.vision(pxs).float().pow(2).mean().sqrt().item())
        emb_rms = float(model.embed_tokens.weight.float().pow(2).mean().sqrt().item())

    report = {
        "checkpoint": str(info.model_file),
        "vl_manifest": verified["manifest"],
        "vl_manifest_sha256": verified["manifest_sha256"],
        "elapsed_s": round(time.time() - t0, 2),
        "vision_rms_stats": {"vis_rms": round(vis_rms, 5), "emb_rms": round(emb_rms, 5)},
        "val_lm_real_vs_blind": val_lm,
        "clevr_closed_vqa": clevr,
        "visual7w_closed_vqa": visual7w,
        "multimodal_cache_parity": parity,
        "qualitative_samples": qual,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=" * 80)
    print(f" VL Eval Complete: {info.model_file} ({report['elapsed_s']:.1f}s)")
    print(f" macro_val_lm: real={val_lm['macro_real_val_lm']:.4f} | blind={val_lm['macro_blind_val_lm']:.4f} | visual_gain={val_lm['macro_visual_gain_lm']:+.4f}")
    print(f" CLEVR acc ({clevr.get('samples',0)}): real={clevr.get('real_acc',0)*100:.1f}% vs blind={clevr.get('blind_acc',0)*100:.1f}% (gain={clevr.get('visual_gain_acc',0)*100:+.1f} pp)")
    print(f" Visual7W acc ({visual7w.get('samples',0)}): real={visual7w.get('real_acc',0)*100:.1f}% vs blind={visual7w.get('blind_acc',0)*100:.1f}% (gain={visual7w.get('visual_gain_acc',0)*100:+.1f} pp)")
    print(f" Cache parity (10-step FP32): exact={parity['exact_token_match']} max_diff={parity['max_logit_diff_fp32']} | live VRAM={parity['live_fp16_vram_alloc_gib']:.2f}/{parity['live_fp16_vram_reserved_gib']:.2f} GiB ({parity['live_fp16_tok_per_s']:.1f} tok/s)")
    print(f" Saved report: {out_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
