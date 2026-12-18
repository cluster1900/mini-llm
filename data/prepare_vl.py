"""Download, clean, deduplicate, and audit open-licensed multimodal VLM datasets for Mini K3 MoonViT-V2.

Strictly complies with AGENTS.md Rule 5:
- Only explicit permissive open-licensed repositories (Apache-2.0):
  1. ``BUAADreamer/llava-en-zh-2k`` (``zh`` + ``en``, Apache-2.0) — bilingual EN+ZH image dialogue.
  2. ``lmms-lab/LLaVA-OneVision-Data`` (Apache-2.0) curated academic subsets:
     ``textcaps``, ``aokvqa(cauldron,llava_format)``, ``visual7w(cauldron,llava_format)``,
     ``clevr(cauldron,llava_format)``, ``rendered_text(cauldron)``, ``scienceqa(cauldron,llava_format)``.
- Decodes embedded Parquet images directly (zero external URL scraping), resizes to RGB
  ``image_size x image_size`` (default 224x224, divisible by ``vision_patch * 2 = 28`` -> 64 visual tokens),
  deduplicates by ``image_sha256``, guarantees ``train_validation_overlap = 0`` on image hashes,
  encodes conversations with exact ``train/chat_template.pack_chat`` (``\\n + [EOS]``), and writes
  schema-v2 audited ``MANIFEST.json`` + ``AUDIT_SUMMARY.json``.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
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

from chat_template import pack_chat

IMAGE_TAG_RE = re.compile(r"(?:<image>\s*|\s*<image>)")

# Audited explicit Apache-2.0 VLM source catalog
VL_SOURCES = [
    {"name": "llava_zh", "repo": "BUAADreamer/llava-en-zh-2k", "subdir": "zh", "license": "apache-2.0", "max_shards": 1, "max_rows": 2500},
    {"name": "llava_en", "repo": "BUAADreamer/llava-en-zh-2k", "subdir": "en", "license": "apache-2.0", "max_shards": 1, "max_rows": 2500},
    {"name": "textcaps", "repo": "lmms-lab/LLaVA-OneVision-Data", "subdir": "textcaps", "license": "apache-2.0", "max_shards": 3, "max_rows": 12000},
    {"name": "aokvqa", "repo": "lmms-lab/LLaVA-OneVision-Data", "subdir": "aokvqa(cauldron,llava_format)", "license": "apache-2.0", "max_shards": 3, "max_rows": 8000},
    {"name": "visual7w", "repo": "lmms-lab/LLaVA-OneVision-Data", "subdir": "visual7w(cauldron,llava_format)", "license": "apache-2.0", "max_shards": 3, "max_rows": 8000},
    {"name": "clevr", "repo": "lmms-lab/LLaVA-OneVision-Data", "subdir": "clevr(cauldron,llava_format)", "license": "apache-2.0", "max_shards": 3, "max_rows": 10000},
    {"name": "rendered_text", "repo": "lmms-lab/LLaVA-OneVision-Data", "subdir": "rendered_text(cauldron)", "license": "apache-2.0", "max_shards": 2, "max_rows": 6000},
    {"name": "scienceqa", "repo": "lmms-lab/LLaVA-OneVision-Data", "subdir": "scienceqa(cauldron,llava_format)", "license": "apache-2.0", "max_shards": 1, "max_rows": 4000},
]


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


def normalize_vl_turns(row: dict) -> Optional[List[Dict[str, str]]]:
    """Convert either ``messages`` or LLaVA ``conversations`` into clean ``[{role, content}]`` turns."""
    raw = row.get("messages") or row.get("conversations")
    if not isinstance(raw, list) or len(raw) < 2:
        return None
    turns: List[Dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        role = item.get("role") or item.get("from") or ""
        role = role.strip().lower()
        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "assistant"):
            role = "assistant"
        elif role == "system":
            role = "system"
        else:
            return None
        text = item.get("content") if "content" in item else item.get("value", "")
        if not isinstance(text, str):
            return None
        text = IMAGE_TAG_RE.sub("", text).strip()
        if not text:
            return None
        turns.append({"role": role, "content": text})
    # Ensure at least one user -> assistant pair and alternating turns
    cleaned: List[Dict[str, str]] = []
    for t in turns:
        if t["role"] == "system" and not cleaned:
            cleaned.append(t)
        elif not cleaned or cleaned[-1]["role"] == "system":
            if t["role"] == "user":
                cleaned.append(t)
        elif cleaned[-1]["role"] != t["role"] and t["role"] in ("user", "assistant"):
            cleaned.append(t)
    while cleaned and cleaned[-1]["role"] != "assistant":
        cleaned.pop()
    if len(cleaned) < 2 or not any(t["role"] == "assistant" for t in cleaned):
        return None
    return cleaned


def extract_image_bytes(row: dict) -> Optional[bytes]:
    """Extract raw image bytes from Parquet dict/bytes or PIL Image."""
    img = row.get("image")
    if img is None:
        imgs = row.get("images")
        if isinstance(imgs, list) and len(imgs) == 1:
            img = imgs[0]
    if img is None:
        return None
    if isinstance(img, dict) and img.get("bytes"):
        return bytes(img["bytes"])
    if isinstance(img, (bytes, bytearray)):
        return bytes(img)
    return None


def save_normalized_image(raw_bytes: bytes, images_root: Path, image_size: int = 224) -> Optional[Tuple[str, Path]]:
    """Decode raw bytes, resize to ``image_size x image_size`` RGB JPEG, return ``(sha256, path)``."""
    from PIL import Image

    img_sha = hashlib.sha256(raw_bytes).hexdigest()
    out_path = images_root / img_sha[:2] / f"{img_sha}.jpg"
    if out_path.is_file():
        return img_sha, out_path
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im = im.convert("RGB")
            im = im.resize((image_size, image_size), Image.BICUBIC)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_suffix(".jpg.tmp")
            im.save(tmp, format="JPEG", quality=92)
            os.replace(tmp, out_path)
    except Exception:
        return None
    return img_sha, out_path


def download_source_parquets(spec: dict, raw_root: Path, endpoint: str) -> Tuple[str, List[Path]]:
    """Download up to ``max_shards`` Parquet files for an audited VLM source and record upstream SHA."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(endpoint=endpoint)
    info = api.dataset_info(spec["repo"])
    repo_sha = str(info.sha)
    tree = list(api.list_repo_tree(spec["repo"], path_in_repo=spec["subdir"], repo_type="dataset"))
    parquets = sorted(
        [f.path for f in tree if f.path.endswith(".parquet")]
    )[: int(spec["max_shards"])]
    if not parquets:
        raise FileNotFoundError(f"No parquet files found in {spec['repo']}/{spec['subdir']}")

    local_paths: List[Path] = []
    dest_dir = raw_root / spec["name"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    for rel in parquets:
        lp = hf_hub_download(
            repo_id=spec["repo"],
            filename=rel,
            repo_type="dataset",
            revision=repo_sha,
            local_dir=str(dest_dir),
            endpoint=endpoint,
        )
        local_paths.append(Path(lp))
    return repo_sha, local_paths


def build_vl_dataset(
    out_root: Path,
    raw_root: Path,
    tokenizer,
    sources: Sequence[dict] = VL_SOURCES,
    endpoint: str = "https://hf-mirror.com",
    image_size: int = 224,
    max_text_tokens: int = 512,
    val_ratio: float = 0.03,
    seed: int = 42,
) -> dict:
    """Download, decode, deduplicate by image hash, and audit multimodal EN+ZH dataset."""
    import pyarrow.parquet as pq

    out_root = Path(out_root).resolve()
    raw_root = Path(raw_root).resolve()
    images_root = out_root / "images"
    images_root.mkdir(parents=True, exist_ok=True)

    manifest_sources: Dict[str, dict] = {}
    global_seen_content = set()
    all_val_img_hashes = set()

    # Pass 1: Process each source into records with deterministic image-hash train/val split
    per_source_records: Dict[str, Tuple[List[dict], List[dict], dict]] = {}
    for spec in sources:
        name = spec["name"]
        print(f"[vl] Downloading & auditing {name} ({spec['repo']}/{spec['subdir']}, {spec['license']}) ...", flush=True)
        repo_sha, pq_files = download_source_parquets(spec, raw_root, endpoint=endpoint)
        stats = Counter()
        tr_rows: List[dict] = []
        va_rows: List[dict] = []
        max_rows = int(spec["max_rows"])

        for pf in pq_files:
            if stats["kept"] >= max_rows:
                break
            pf_reader = pq.ParquetFile(pf)
            for batch in pf_reader.iter_batches(batch_size=256):
                if stats["kept"] >= max_rows:
                    break
                for row in batch.to_pylist():
                    if stats["kept"] >= max_rows:
                        break
                    stats["input"] += 1
                    turns = normalize_vl_turns(row)
                    if turns is None:
                        stats["skip_bad_turns"] += 1
                        continue
                    raw_img = extract_image_bytes(row)
                    if raw_img is None:
                        stats["skip_no_image"] += 1
                        continue
                    saved = save_normalized_image(raw_img, images_root, image_size=image_size)
                    if saved is None:
                        stats["skip_bad_image"] += 1
                        continue
                    img_sha, img_path = saved

                    try:
                        ids, labs = pack_chat(turns, tokenizer, max_length=max_text_tokens)
                    except ValueError:
                        stats["skip_too_long"] += 1
                        continue
                    if not any(x != -100 for x in labs):
                        stats["skip_no_sup"] += 1
                        continue

                    content_key = hashlib.sha256((img_sha + "\n" + json.dumps(turns, ensure_ascii=False)).encode("utf-8")).hexdigest()
                    if content_key in global_seen_content:
                        stats["skip_dup"] += 1
                        continue
                    global_seen_content.add(content_key)

                    # Deterministic split by image_sha so identical images never leak across splits!
                    bucket = int(hashlib.sha256(f"{seed}:{img_sha}".encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
                    split = "validation" if bucket < val_ratio else "train"
                    rec = {
                        "id": f"{name}:{stats['kept']:06d}",
                        "source": name,
                        "split": split,
                        "split_group": img_sha,
                        "image_sha256": img_sha,
                        "image_path": str(img_path),
                        "content_sha256": content_key,
                        "input_ids": ids,
                        "labels": labs,
                    }
                    if split == "validation":
                        va_rows.append(rec)
                        all_val_img_hashes.add(img_sha)
                    else:
                        tr_rows.append(rec)
                    stats["kept"] += 1
                    stats["text_tokens"] += len(ids)
                    stats["sup_tokens"] += sum(1 for x in labs if x != -100)

        print(
            f"[vl] {name}: kept={stats['kept']:,} (train={len(tr_rows):,}, val={len(va_rows):,}) | "
            f"skipped(turns={stats['skip_bad_turns']}, img={stats['skip_bad_image']}, long={stats['skip_too_long']}, dup={stats['skip_dup']})",
            flush=True,
        )
        per_source_records[name] = (
            tr_rows,
            va_rows,
            {
                "repo": spec["repo"],
                "subdir": spec["subdir"],
                "revision": repo_sha,
                "license": spec["license"],
                "raw_files": [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in pq_files],
                "filter_stats": dict(stats),
            },
        )

    # Pass 2: Enforce global zero image overlap across ALL sources and write atomic JSONLs
    for name, (tr_rows, va_rows, meta_src) in per_source_records.items():
        tr_rows = [r for r in tr_rows if r["image_sha256"] not in all_val_img_hashes]
        sdir = out_root / "tokenized" / name
        sdir.mkdir(parents=True, exist_ok=True)
        tr_tmp = sdir / "train.jsonl.incomplete"
        va_tmp = sdir / "validation.jsonl.incomplete"
        tr_imgs, va_imgs = set(), set()
        tr_tok = tr_sup = 0
        with tr_tmp.open("w", encoding="utf-8") as f:
            for r in tr_rows:
                tr_imgs.add(r["image_sha256"])
                tr_tok += len(r["input_ids"])
                tr_sup += sum(1 for x in r["labels"] if x != -100)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush(); os.fsync(f.fileno())
        with va_tmp.open("w", encoding="utf-8") as f:
            for r in va_rows:
                va_imgs.add(r["image_sha256"])
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush(); os.fsync(f.fileno())
        overlap = len(tr_imgs & va_imgs)
        if overlap != 0:
            raise AssertionError(f"{name}: image overlap={overlap}")
        tr_path = sdir / "train.jsonl"
        va_path = sdir / "validation.jsonl"
        os.replace(tr_tmp, tr_path)
        os.replace(va_tmp, va_path)
        manifest_sources[name] = {
            "status": "complete",
            "source": name,
            "kind": "multimodal_sft",
            "repo": meta_src["repo"],
            "subdir": meta_src["subdir"],
            "revision": meta_src["revision"],
            "license": meta_src["license"],
            "image_size": image_size,
            "counts": {
                "train_samples": len(tr_rows),
                "validation_samples": len(va_rows),
                "unique_train_images": len(tr_imgs),
                "unique_val_images": len(va_imgs),
                "train_text_tokens": tr_tok,
                "train_sup_tokens": tr_sup,
                "train_validation_image_overlap": overlap,
            },
            "files": [
                {"path": str(tr_path), "split": "train", "bytes": tr_path.stat().st_size, "sha256": sha256_file(tr_path)},
                {"path": str(va_path), "split": "validation", "bytes": va_path.stat().st_size, "sha256": sha256_file(va_path)},
            ],
            "raw_files": meta_src["raw_files"],
            "tokenizer_fingerprint": tokenizer.fingerprint,
            "vocab_size": tokenizer.vocab_size,
            "dtype": "jsonl",
            "script_sha256": sha256_file(Path(__file__)),
        }

    manifest = {
        "metadata": {
            "schema_version": 2,
            "tokenizer_fingerprint": tokenizer.fingerprint,
            "vocab_size": tokenizer.vocab_size,
            "dtype": "jsonl",
            "status": "audited",
            "image_size": image_size,
            "visual_tokens_per_image": (image_size // 28) ** 2,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "script_sha256": sha256_file(Path(__file__)),
        },
        "sources": manifest_sources,
    }
    mpath = out_root / "MANIFEST.json"
    atomic_json(mpath, manifest)
    summary = {
        "status": "audited",
        "manifest_path": str(mpath),
        "manifest_sha256": sha256_file(mpath),
        "image_size": image_size,
        "total_train_samples": sum(s["counts"]["train_samples"] for s in manifest_sources.values()),
        "total_val_samples": sum(s["counts"]["validation_samples"] for s in manifest_sources.values()),
        "sources": {k: {"license": v["license"], "repo": v["repo"], "revision": v["revision"], **v["counts"]} for k, v in manifest_sources.items()},
    }
    atomic_json(out_root / "AUDIT_SUMMARY.json", summary)
    print(f"[vl] Audited VL MANIFEST written -> {mpath} (train={summary['total_train_samples']:,}, val={summary['total_val_samples']:,})", flush=True)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Prepare audited multimodal VLM dataset for Mini K3 MoonViT-V2")
    p.add_argument("--out-root", default="/data/mini-k3/data/vl-v1")
    p.add_argument("--raw-root", default="/data/mini-k3/data/raw/vl-v1")
    p.add_argument("--tokenizer", default="/data/mini-k3/data/tokenizer")
    p.add_argument("--sources", nargs="*", default=None, help="Optional subset of VL source names")
    p.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--max-text-tokens", type=int, default=512)
    p.add_argument("--val-ratio", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    from data.tokenizer import K3Tokenizer
    tok = K3Tokenizer(args.tokenizer)
    selected = VL_SOURCES if not args.sources else [s for s in VL_SOURCES if s["name"] in set(args.sources)]
    summary = build_vl_dataset(
        out_root=Path(args.out_root),
        raw_root=Path(args.raw_root),
        tokenizer=tok,
        sources=selected,
        endpoint=args.endpoint,
        image_size=args.image_size,
        max_text_tokens=args.max_text_tokens,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
