"""Prepare and audit DPO v2 preference dataset (SFT-aligned template + length-balanced + on-policy EN/ZH negatives).

Fixes the two root causes of DPO v1 verbosity bias:
1. Template alignment: re-encodes audited ``ultrafeedback`` pairs to match
   ``train/chat_template.py`` exactly (separate ``<|role|>\\n`` headers and
   ``response + "\\n" + [EOS]`` endings, fixing the missing newline before EOS
   in ``tokenize_v2.encode_preference``).
2. Length-bias neutralization + bilingual on-policy coverage:
   - Filters extreme length-skew pairs in ``ultrafeedback`` train where
     ``len(chosen) > max_length_ratio * len(rejected)`` and ``diff > min_length_diff``.
   - Generates real on-policy rollouts from ``alignment-sft-v2/best`` across
     audited EN+ZH multi-turn, constraint, and coding prompts (from
     ``sft-v2/MANIFEST.json``), pairing crisp ground-truth ``chosen`` responses
     against actual SFT v2 failures (missing EOS, loops, constraint violations,
     verbatim copy-paste, language drift, or excessive verbosity).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chat_template import assistant_header, encode_turn, pack_chat
from verifiable_rewards import score_response

ROLE_SPLIT_RE = re.compile(r"<\|(system|user|assistant)\|>\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".incomplete")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def parse_prompt_turns(prompt_text: str) -> Optional[List[Dict[str, str]]]:
    """Parse ``<|role|>\\n...`` prompt string (ending with ``<|assistant|>\\n``) into turns."""
    matches = list(ROLE_SPLIT_RE.finditer(prompt_text))
    if not matches or matches[0].start() != 0:
        return None
    turns: List[Dict[str, str]] = []
    for i, m in enumerate(matches):
        role = m.group(1)
        body_start = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(prompt_text)
        content = prompt_text[body_start:body_end]
        if i == len(matches) - 1 and role == "assistant" and content == "":
            # Trailing generation prompt header
            break
        if content.endswith("\n"):
            content = content[:-1]
        if not content.strip():
            return None
        turns.append({"role": role, "content": content})
    if not turns or turns[-1]["role"] != "user":
        return None
    return turns


def encode_aligned_preference_pair(
    prompt_turns: Sequence[Dict[str, str]],
    chosen_text: str,
    rejected_text: str,
    tokenizer,
    max_length: int = 3072,
) -> Optional[dict]:
    """Encode a preference pair using exact ``chat_template.py`` layout (``\\n + [EOS]``)."""
    chosen_clean = chosen_text.strip()
    rejected_clean = rejected_text.strip()
    if not chosen_clean or not rejected_clean or chosen_clean == rejected_clean:
        return None
    try:
        prompt_ids, _ = pack_chat(list(prompt_turns), tokenizer, max_length=max_length - 4, add_generation_prompt=True)
    except ValueError:
        return None

    chosen_resp = list(tokenizer.encode(chosen_clean + "\n", append_eos=True))
    rejected_resp = list(tokenizer.encode(rejected_clean + "\n", append_eos=True))
    chosen_ids = list(prompt_ids) + chosen_resp
    rejected_ids = list(prompt_ids) + rejected_resp
    if len(chosen_ids) > max_length or len(rejected_ids) > max_length:
        return None
    if chosen_ids == rejected_ids:
        return None
    return {
        "prompt_len": len(prompt_ids),
        "prompt_ids": prompt_ids,
        "chosen_ids": chosen_ids,
        "rejected_ids": rejected_ids,
    }


def realign_ultrafeedback_split(
    input_jsonl: Path,
    tokenizer,
    max_length: int = 3072,
    filter_length_bias: bool = True,
    max_length_ratio: float = 1.75,
    min_length_diff: int = 64,
) -> Tuple[List[dict], dict]:
    """Decode audited ``ultrafeedback`` JSONL and re-encode with exact SFT ``\\n + [EOS]`` layout."""
    stats = Counter()
    records: List[dict] = []
    eos_id = tokenizer.eos_token_id

    with input_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            stats["input"] += 1
            row = json.loads(line)
            pl = int(row["prompt_len"])
            p_ids = row.get("prompt_ids") or row["chosen_ids"][:pl]
            c_tail = [t for t in row["chosen_ids"][pl:] if t != eos_id]
            r_tail = [t for t in row["rejected_ids"][pl:] if t != eos_id]
            if not c_tail or not r_tail:
                stats["skip_empty"] += 1
                continue

            prompt_text = tokenizer.decode(p_ids)
            turns = parse_prompt_turns(prompt_text)
            if turns is None:
                stats["skip_parse"] += 1
                continue

            chosen_text = tokenizer.decode(c_tail)
            rejected_text = tokenizer.decode(r_tail)
            enc = encode_aligned_preference_pair(turns, chosen_text, rejected_text, tokenizer, max_length=max_length)
            if enc is None:
                stats["skip_encode_or_long"] += 1
                continue

            lc = len(enc["chosen_ids"]) - enc["prompt_len"]
            lr = len(enc["rejected_ids"]) - enc["prompt_len"]
            if filter_length_bias and lr > 0 and (lc / float(lr)) > max_length_ratio and (lc - lr) > min_length_diff:
                stats["skip_length_bias"] += 1
                continue

            rec = {
                "id": row.get("id", f"uf:{stats['input']}"),
                "source": "ultrafeedback_aligned",
                "split": row.get("split", "train"),
                "split_group": row.get("split_group", row.get("id", str(stats["input"]))),
                "content_sha256": row.get("content_sha256") or hashlib.sha256(
                    (prompt_text + "\n" + chosen_text + "\n" + rejected_text).encode("utf-8")
                ).hexdigest(),
                **enc,
            }
            records.append(rec)
            stats["kept"] += 1
            stats["chosen_resp_tokens"] += lc
            stats["rejected_resp_tokens"] += lr
            if lc > lr:
                stats["chosen_longer"] += 1
            elif lr > lc:
                stats["rejected_longer"] += 1

    return records, dict(stats)


# ---------------------------------------------------------------------------
# Extract Final-Turn Prompts from Audited SFT v2 JSONL
# ---------------------------------------------------------------------------

def split_sft_row_to_prompt_and_gold(
    row: dict,
    tokenizer,
    max_prompt_tokens: int = 1024,
    max_gold_tokens: int = 384,
) -> Optional[dict]:
    """Split an audited SFT row into (prompt_ids ending with <|assistant|>\\n, gold_resp_ids, user_prompt, prev_asst)."""
    ids = row["input_ids"]
    labels = row["labels"]
    if len(ids) != len(labels) or len(ids) < 6:
        return None

    # Find start of the LAST supervised assistant span (first index i where labels[i] != -100 after a -100)
    last_span_start = None
    in_span = False
    spans: List[Tuple[int, int]] = []
    start_i = 0
    for i, lab in enumerate(labels):
        if lab != -100 and not in_span:
            in_span = True
            start_i = i
        elif lab == -100 and in_span:
            in_span = False
            spans.append((start_i, i))
    if in_span:
        spans.append((start_i, len(labels)))
    if not spans:
        return None

    last_span_start, last_span_end = spans[-1]
    if last_span_end != len(ids):
        return None
    prompt_ids = ids[:last_span_start]
    gold_ids = ids[last_span_start:last_span_end]
    if len(prompt_ids) < 4 or len(prompt_ids) > max_prompt_tokens:
        return None
    if len(gold_ids) < 2 or len(gold_ids) > max_gold_tokens:
        return None
    if gold_ids[-1] != tokenizer.eos_token_id:
        return None

    prompt_text = tokenizer.decode(prompt_ids)
    turns = parse_prompt_turns(prompt_text)
    if not turns:
        return None
    user_prompt = turns[-1]["content"]
    prev_asst = ""
    for t in reversed(turns[:-1]):
        if t["role"] == "assistant":
            prev_asst = t["content"]
            break

    gold_text = tokenizer.decode([t for t in gold_ids if t != tokenizer.eos_token_id]).strip()
    if not gold_text:
        return None
    return {
        "id": row["id"],
        "source": row.get("source", "sft"),
        "subsource": row.get("subsource", ""),
        "split": row.get("split", "train"),
        "split_group": row.get("split_group", row["id"]),
        "prompt_ids": prompt_ids,
        "gold_ids": gold_ids,
        "user_prompt": user_prompt,
        "prev_assistant": prev_asst,
        "gold_text": gold_text,
    }


def sample_sft_prompts(
    sft_manifest_path: Path,
    tokenizer,
    split: str,
    quotas: Dict[str, int],
    seed: int = 42,
    max_prompt_tokens: int = 1024,
    max_gold_tokens: int = 384,
) -> List[dict]:
    """Deterministically sample verified prompt+gold items across audited SFT v2 sources."""
    manifest = json.loads(sft_manifest_path.read_text(encoding="utf-8"))
    sources = manifest.get("sources", {})
    collected: List[dict] = []

    for src_idx, (src_name, quota) in enumerate(quotas.items()):
        if quota <= 0:
            continue
        info = sources[src_name]
        fpath = None
        for item in info.get("files", []):
            if item.get("split") == split:
                fpath = Path(item["path"])
                break
        if fpath is None or not fpath.is_file():
            raise FileNotFoundError(f"Missing {split} file for {src_name} in {sft_manifest_path}")

        # Reservoir sample cleanly without loading 2.8 GB JSONL into RAM
        rng = random.Random(seed + 7919 * (src_idx + 1) + (0 if split == "train" else 99991))
        # Prioritize high-signal Chinese constraint/chat subsources in smoltalk_zh
        preferred_subs = {
            "format-constrain", "everyday", "information-seeking", "summary",
            "rewrite", "translate", "advice-seeking", "coding",
        }
        reservoir: List[dict] = []
        seen = 0
        with fpath.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if src_name == "smoltalk_zh" and row.get("subsource") not in preferred_subs:
                    continue
                item = split_sft_row_to_prompt_and_gold(
                    row, tokenizer, max_prompt_tokens=max_prompt_tokens, max_gold_tokens=max_gold_tokens
                )
                if item is None:
                    continue
                seen += 1
                if len(reservoir) < quota:
                    reservoir.append(item)
                else:
                    j = rng.randrange(seen)
                    if j < quota:
                        reservoir[j] = item
        print(f"[sample] {split}/{src_name}: sampled {len(reservoir):,} / {seen:,} eligible prompts", flush=True)
        collected.extend(reservoir)
    return collected


# ---------------------------------------------------------------------------
# Stage B: Sharded On-Policy Rollout Generation from SFT v2 (Multi-GPU)
# ---------------------------------------------------------------------------

def generate_onpolicy_shard(
    checkpoint: str,
    prompts_jsonl: Path,
    out_jsonl: Path,
    tokenizer_dir: str,
    shard_id: int,
    num_shards: int,
    group_size: int = 2,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    min_reward_gap: float = 0.20,
    seed: int = 42,
) -> dict:
    """Run SFT v2 on a prompt shard and save real on-policy failure pairs ``(chosen=gold, rejected=rollout)``."""
    import gc
    import torch
    from alignment_models import load_causal_model
    from data.tokenizer import K3Tokenizer
    from rl_trainer import truncate_at_eos

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = K3Tokenizer(tokenizer_dir)
    model, _, _ = load_causal_model(checkpoint, device=device)
    if device.type == "cuda":
        model = model.half()
        gc.collect()
        torch.cuda.empty_cache()
    model.eval()

    all_prompts = [json.loads(line) for line in prompts_jsonl.open("r", encoding="utf-8") if line.strip()]
    mine = [p for i, p in enumerate(all_prompts) if i % num_shards == shard_id]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_jsonl.with_name(out_jsonl.name + ".incomplete")
    stats = Counter()
    t0 = time.time()

    with tmp.open("w", encoding="utf-8") as w:
        for idx, item in enumerate(mine, 1):
            stats["prompts"] += 1
            p_ids = item["prompt_ids"]
            gold_ids = item["gold_ids"]
            gold_text = item["gold_text"]
            user_prompt = item["user_prompt"]
            prev_asst = item["prev_assistant"]

            gold_score, _ = score_response(
                gold_text, user_prompt, hit_eos=True, prev_assistant=prev_asst,
                reference_len_chars=len(gold_text), reference_text=gold_text,
            )

            torch.manual_seed(seed + shard_id * 100000 + idx)
            batch = torch.tensor([p_ids], dtype=torch.long, device=device).repeat(group_size, 1)
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                out = model.generate(
                    batch,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    eos_token_id=tok.eos_token_id,
                )

            worst_pair = None
            worst_score = float("inf")
            for row_ids in out.tolist():
                seq, hit_eos = truncate_at_eos(row_ids, len(p_ids), tok.eos_token_id)
                resp_ids = seq[len(p_ids):]
                if hit_eos:
                    resp_ids_no_eos = resp_ids[:-1]
                else:
                    resp_ids_no_eos = resp_ids
                resp_text = tok.decode(resp_ids_no_eos).strip()
                if not resp_text or resp_text == gold_text:
                    continue
                sc, bd = score_response(
                    resp_text, user_prompt, hit_eos=hit_eos, prev_assistant=prev_asst,
                    reference_len_chars=len(gold_text), reference_text=gold_text,
                )
                if sc < worst_score:
                    worst_score = sc
                    # Keep rejected token sequence exact: if hit_eos, resp_ids ends with EOS;
                    # if truncated (no EOS), do NOT append EOS so DPO never penalizes P(EOS)!
                    rej_ids = list(p_ids) + list(resp_ids)
                    worst_pair = (rej_ids, resp_text, hit_eos, sc, bd)

            if worst_pair is None:
                stats["skip_identical_or_empty"] += 1
                continue

            rej_ids, rej_text, rej_eos, rej_sc, rej_bd = worst_pair
            gap = gold_score - rej_sc
            # Also accept when rollout is >1.6x longer than crisp gold and lower/equal quality
            is_verbose_fail = (len(rej_text) > max(80, int(len(gold_text) * 1.6)) and gap >= 0.0)
            if gap < min_reward_gap and not is_verbose_fail:
                stats["skip_rollout_already_good"] += 1
                continue

            chosen_full = list(p_ids) + list(gold_ids)
            if chosen_full == rej_ids:
                stats["skip_identical_or_empty"] += 1
                continue

            rec = {
                "id": f"onpolicy:{item['id']}",
                "source": "onpolicy_zh_en",
                "origin_source": item["source"],
                "origin_subsource": item["subsource"],
                "split": item["split"],
                "split_group": item["split_group"],
                "content_sha256": hashlib.sha256(
                    (item["id"] + "\n" + gold_text + "\n" + rej_text).encode("utf-8")
                ).hexdigest(),
                "prompt_len": len(p_ids),
                "prompt_ids": p_ids,
                "chosen_ids": chosen_full,
                "rejected_ids": rej_ids,
                "gold_score": round(gold_score, 4),
                "rejected_score": round(rej_sc, 4),
                "rejected_hit_eos": bool(rej_eos),
            }
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["kept"] += 1
            if not rej_eos:
                stats["fail_no_eos"] += 1
            if rej_bd["r_norep"] < 0:
                stats["fail_repetition"] += 1
            if rej_bd["r_constraint"] < 0:
                stats["fail_constraint"] += 1

            if stats["kept"] % 10 == 0:
                w.flush()
            if idx % 25 == 0 or idx == len(mine):
                el = max(1e-3, time.time() - t0)
                print(
                    f"[shard {shard_id}/{num_shards}] {idx}/{len(mine)} prompts | kept={stats['kept']} "
                    f"(no_eos={stats['fail_no_eos']}, rep={stats['fail_repetition']}, con={stats['fail_constraint']}) | "
                    f"{idx/el:.2f} prompts/s",
                    flush=True,
                )
        w.flush()
        os.fsync(w.fileno())
    os.replace(tmp, out_jsonl)
    return dict(stats)


# ---------------------------------------------------------------------------
# Stage C: Assemble Audited DPO v2 Manifest
# ---------------------------------------------------------------------------

def build_dpo_v2_manifest(
    out_root: Path,
    sft_manifest_path: Path,
    tokenizer,
    onpolicy_train_files: Sequence[Path],
    onpolicy_val_files: Sequence[Path],
    onpolicy_repeat: int = 2,
    max_length: int = 3072,
    max_length_ratio: float = 1.75,
    min_length_diff: int = 64,
    seed: int = 42,
) -> dict:
    """Re-align UltraFeedback, merge with on-policy EN+ZH pairs, verify zero overlap, write MANIFEST.json."""
    out_root = Path(out_root).resolve()
    sft_manifest = json.loads(sft_manifest_path.read_text(encoding="utf-8"))
    sft_meta = sft_manifest["metadata"]
    if sft_meta.get("schema_version") != 2 or sft_meta.get("status") != "audited":
        raise ValueError("Upstream SFT manifest is not schema-v2 audited")

    uf_info = sft_manifest["sources"]["ultrafeedback"]
    uf_files = {item["split"]: item for item in uf_info["files"]}
    for sp in ("train", "validation"):
        p = Path(uf_files[sp]["path"])
        if sha256_file(p) != uf_files[sp]["sha256"]:
            raise RuntimeError(f"Upstream ultrafeedback {sp} SHA256 mismatch: {p}")

    print("[build] Re-aligning audited ultrafeedback to exact SFT \\n + [EOS] template ...", flush=True)
    uf_train, uf_tr_stats = realign_ultrafeedback_split(
        Path(uf_files["train"]["path"]),
        tokenizer,
        max_length=max_length,
        filter_length_bias=True,
        max_length_ratio=max_length_ratio,
        min_length_diff=min_length_diff,
    )
    uf_val, uf_va_stats = realign_ultrafeedback_split(
        Path(uf_files["validation"]["path"]),
        tokenizer,
        max_length=max_length,
        filter_length_bias=False,
    )
    print(
        f"[build] ultrafeedback_aligned train: {len(uf_train):,} kept "
        f"(avg_c={uf_tr_stats['chosen_resp_tokens']/max(1,len(uf_train)):.1f}, "
        f"avg_r={uf_tr_stats['rejected_resp_tokens']/max(1,len(uf_train)):.1f}, "
        f"skipped_len_bias={uf_tr_stats.get('skip_length_bias', 0):,}); val={len(uf_val):,}",
        flush=True,
    )

    # Load on-policy EN+ZH pairs
    op_train: List[dict] = []
    op_val: List[dict] = []
    for p in onpolicy_train_files:
        if p.is_file():
            for line in p.open("r", encoding="utf-8"):
                if line.strip():
                    op_train.append(json.loads(line))
    for p in onpolicy_val_files:
        if p.is_file():
            for line in p.open("r", encoding="utf-8"):
                if line.strip():
                    op_val.append(json.loads(line))
    print(f"[build] onpolicy_zh_en: train={len(op_train):,} unique (repeat={onpolicy_repeat}x), val={len(op_val):,}", flush=True)

    # Guarantee zero overlap between train and validation split groups
    val_groups = {r["split_group"] for r in uf_val} | {r["split_group"] for r in op_val}
    uf_train = [r for r in uf_train if r["split_group"] not in val_groups]
    op_train = [r for r in op_train if r["split_group"] not in val_groups]

    def _write_source(name: str, tr_rows: List[dict], va_rows: List[dict], extra_stats: dict) -> dict:
        sdir = out_root / "tokenized" / name
        sdir.mkdir(parents=True, exist_ok=True)
        tr_tmp = sdir / "train.jsonl.incomplete"
        va_tmp = sdir / "validation.jsonl.incomplete"
        tr_groups, va_groups = set(), set()
        tr_c_tok = tr_r_tok = 0
        with tr_tmp.open("w", encoding="utf-8") as f:
            for r in tr_rows:
                tr_groups.add(r["split_group"])
                tr_c_tok += len(r["chosen_ids"]) - r["prompt_len"]
                tr_r_tok += len(r["rejected_ids"]) - r["prompt_len"]
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush(); os.fsync(f.fileno())
        with va_tmp.open("w", encoding="utf-8") as f:
            for r in va_rows:
                va_groups.add(r["split_group"])
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush(); os.fsync(f.fileno())
        overlap = len(tr_groups & va_groups)
        if overlap != 0:
            raise AssertionError(f"{name}: train/validation overlap = {overlap}")
        tr_path = sdir / "train.jsonl"
        va_path = sdir / "validation.jsonl"
        os.replace(tr_tmp, tr_path)
        os.replace(va_tmp, va_path)
        return {
            "status": "complete",
            "source": name,
            "kind": "preference",
            "counts": {
                "train_pairs": len(tr_rows),
                "validation_pairs": len(va_rows),
                "avg_train_chosen_resp_tokens": round(tr_c_tok / max(1, len(tr_rows)), 2),
                "avg_train_rejected_resp_tokens": round(tr_r_tok / max(1, len(tr_rows)), 2),
                "train_validation_overlap": overlap,
                **extra_stats,
            },
            "files": [
                {"path": str(tr_path), "split": "train", "bytes": tr_path.stat().st_size, "sha256": sha256_file(tr_path)},
                {"path": str(va_path), "split": "validation", "bytes": va_path.stat().st_size, "sha256": sha256_file(va_path)},
            ],
            "tokenizer_fingerprint": tokenizer.fingerprint,
            "tokenizer_assets": tokenizer.asset_hashes,
            "vocab_size": tokenizer.vocab_size,
            "dtype": "jsonl",
            "upstream_sft_manifest_sha256": sha256_file(sft_manifest_path),
            "script_sha256": sha256_file(Path(__file__)),
        }

    # Build shuffled combined mix
    mix_train = list(uf_train)
    for rep_i in range(max(1, onpolicy_repeat)):
        for r in op_train:
            r_copy = dict(r)
            if rep_i > 0:
                r_copy["id"] = f"{r['id']}:rep{rep_i}"
            mix_train.append(r_copy)
    rng = random.Random(seed)
    rng.shuffle(mix_train)
    mix_val = list(uf_val) + list(op_val)

    src_uf = _write_source("ultrafeedback_aligned", uf_train, uf_val, {"ultrafeedback_train_filter": uf_tr_stats})
    src_mix = _write_source(
        "dpo_v2_mix",
        mix_train,
        mix_val,
        {
            "ultrafeedback_aligned_pairs": len(uf_train),
            "onpolicy_zh_en_unique_pairs": len(op_train),
            "onpolicy_zh_en_repeated_pairs": len(op_train) * max(1, onpolicy_repeat),
            "onpolicy_val_pairs": len(op_val),
        },
    )

    manifest = {
        "metadata": {
            "schema_version": 2,
            "tokenizer_fingerprint": tokenizer.fingerprint,
            "vocab_size": tokenizer.vocab_size,
            "dtype": "jsonl",
            "status": "audited",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "upstream_sft_manifest": str(sft_manifest_path.resolve()),
            "upstream_sft_manifest_sha256": sha256_file(sft_manifest_path),
            "upstream_licenses": {
                "ultrafeedback_aligned": uf_info.get("license", "MIT"),
                "onpolicy_zh_en": "Derived exclusively from audited sft-v2 sources (MIT / Apache-2.0 / OpenCSG-Apache-2.0) + Mini K3 SFT v2 rollouts",
            },
            "decontamination": "Inherited from audited sft-v2/MANIFEST.json (13-gram benchmark decontaminated, zero train/val overlap re-verified)",
            "script_sha256": sha256_file(Path(__file__)),
            "fixes": [
                "Re-encoded ultrafeedback prompts & responses to exact SFT chat_template layout (separate <|role|>\\n headers and \\n + [EOS]).",
                f"Filtered extreme length-skew ultrafeedback train pairs (ratio>{max_length_ratio}, diff>{min_length_diff}).",
                "Added real on-policy EN+ZH multi-turn/constraint/coding failure negatives sampled from alignment-sft-v2/best against audited ground-truth chosen responses (no artificial EOS appended to truncated failures).",
            ],
        },
        "sources": {
            "dpo_v2_mix": src_mix,
            "ultrafeedback_aligned": src_uf,
        },
    }
    manifest_path = out_root / "MANIFEST.json"
    atomic_json(manifest_path, manifest)
    summary = {
        "status": "audited",
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "dpo_v2_mix": src_mix["counts"],
        "ultrafeedback_aligned": src_uf["counts"],
    }
    atomic_json(out_root / "AUDIT_SUMMARY.json", summary)
    print(f"[build] Audited DPO v2 MANIFEST written: {manifest_path} (sha256={summary['manifest_sha256'][:16]}...)", flush=True)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Prepare audited DPO v2 dataset")
    sub = p.add_subparsers(dest="cmd", required=True)

    s_samp = sub.add_parser("sample-prompts")
    s_samp.add_argument("--sft-manifest", default="/data/mini-k3/data/sft-v2/MANIFEST.json")
    s_samp.add_argument("--tokenizer", default="/data/mini-k3/data/tokenizer")
    s_samp.add_argument("--out-dir", default="/data/mini-k3/data/dpo-v2/prompts")
    s_samp.add_argument("--train-total", type=int, default=2400)
    s_samp.add_argument("--val-total", type=int, default=180)
    s_samp.add_argument("--seed", type=int, default=42)

    s_gen = sub.add_parser("generate-shard")
    s_gen.add_argument("--checkpoint", default="/data/mini-k3/checkpoints/alignment-sft-v2/best")
    s_gen.add_argument("--prompts-jsonl", required=True)
    s_gen.add_argument("--out-jsonl", required=True)
    s_gen.add_argument("--tokenizer", default="/data/mini-k3/data/tokenizer")
    s_gen.add_argument("--shard-id", type=int, required=True)
    s_gen.add_argument("--num-shards", type=int, default=3)
    s_gen.add_argument("--group-size", type=int, default=2)
    s_gen.add_argument("--max-new-tokens", type=int, default=256)
    s_gen.add_argument("--temperature", type=float, default=0.7)
    s_gen.add_argument("--top-p", type=float, default=0.9)
    s_gen.add_argument("--min-reward-gap", type=float, default=0.20)
    s_gen.add_argument("--seed", type=int, default=42)

    s_bld = sub.add_parser("build-manifest")
    s_bld.add_argument("--out-root", default="/data/mini-k3/data/dpo-v2")
    s_bld.add_argument("--sft-manifest", default="/data/mini-k3/data/sft-v2/MANIFEST.json")
    s_bld.add_argument("--tokenizer", default="/data/mini-k3/data/tokenizer")
    s_bld.add_argument("--onpolicy-train", nargs="*", default=[])
    s_bld.add_argument("--onpolicy-val", nargs="*", default=[])
    s_bld.add_argument("--onpolicy-repeat", type=int, default=2)
    s_bld.add_argument("--max-length", type=int, default=3072)
    s_bld.add_argument("--max-length-ratio", type=float, default=1.75)
    s_bld.add_argument("--min-length-diff", type=int, default=64)
    s_bld.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "sample-prompts":
        from data.tokenizer import K3Tokenizer

        tok = K3Tokenizer(args.tokenizer)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tr_n = max(12, args.train_total)
        va_n = max(12, args.val_total)
        train_quotas = {
            "smoltalk_zh": int(round(tr_n * 0.45)),
            "sharegpt_zh": int(round(tr_n * 0.20)),
            "ultrachat_200k": int(round(tr_n * 0.25)),
            "openhermes": tr_n - int(round(tr_n * 0.45)) - int(round(tr_n * 0.20)) - int(round(tr_n * 0.25)),
        }
        val_quotas = {
            "smoltalk_zh": int(round(va_n * 0.45)),
            "sharegpt_zh": int(round(va_n * 0.20)),
            "ultrachat_200k": int(round(va_n * 0.25)),
            "openhermes": va_n - int(round(va_n * 0.45)) - int(round(va_n * 0.20)) - int(round(va_n * 0.25)),
        }
        for sp, q in (("train", train_quotas), ("validation", val_quotas)):
            rows = sample_sft_prompts(Path(args.sft_manifest), tok, sp, q, seed=args.seed)
            out_p = out_dir / f"{sp}_prompts.jsonl"
            out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            print(f"[sample] wrote {len(rows):,} {sp} prompts -> {out_p}", flush=True)
    elif args.cmd == "generate-shard":
        st = generate_onpolicy_shard(
            checkpoint=args.checkpoint,
            prompts_jsonl=Path(args.prompts_jsonl),
            out_jsonl=Path(args.out_jsonl),
            tokenizer_dir=args.tokenizer,
            shard_id=args.shard_id,
            num_shards=args.num_shards,
            group_size=args.group_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            min_reward_gap=args.min_reward_gap,
            seed=args.seed,
        )
        print("[generate-shard] DONE:", json.dumps(st), flush=True)
    elif args.cmd == "build-manifest":
        from data.tokenizer import K3Tokenizer

        tok = K3Tokenizer(args.tokenizer)
        build_dpo_v2_manifest(
            out_root=Path(args.out_root),
            sft_manifest_path=Path(args.sft_manifest),
            tokenizer=tok,
            onpolicy_train_files=[Path(p) for p in args.onpolicy_train],
            onpolicy_val_files=[Path(p) for p in args.onpolicy_val],
            onpolicy_repeat=args.onpolicy_repeat,
            max_length=args.max_length,
            max_length_ratio=args.max_length_ratio,
            min_length_diff=args.min_length_diff,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
