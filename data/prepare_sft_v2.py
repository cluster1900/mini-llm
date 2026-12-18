"""Audited SFT v2 data preparation pipeline (Plan A: EN+ZH multi-turn overhaul).

Follows AGENTS.md Rules 1-6 and produces a schema-v2 audited alignment manifest
fully compatible with ``train/alignment_readiness.py`` and ``train/sft_train.py``.

Pipeline stages:
1. ``download``: Download ONLY pinned usage-only files for license-verified
   repositories into ``<out_root>/raw/<source>/`` via ModelScope mirror and
   fail-closed verify exact file byte sizes and upstream SHA256 hashes.
2. ``process``:  Parse -> normalize/clean (strict role alternation, PII/secret
   hygiene, foreign-identity self-identification filter, repetition-loop filter,
   language sanity) -> global cross-source exact deduplication -> strict 13-gram
   benchmark decontamination (reusing ``train/data/contamination_v2.py``) ->
   deterministic document-disjoint train/validation split (zero overlap) ->
   ``chat_template.encode_turn``-identical tokenization -> atomic schema-v2
   ``MANIFEST.json`` binding new SFT sources plus existing audited
   ``openhermes`` and ``ultrafeedback``.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
import unicodedata
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT), str(DATA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from chat_template import encode_turn
from data.contamination_v2 import load_index as load_13gram_index, match as match_13gram

# ---------------------------------------------------------------------------
# Pinned Upstream Source Specifications (2026-12-14 Verified)
# ---------------------------------------------------------------------------

DATASET_SPECS: Dict[str, dict] = {
    "ultrachat_200k": {
        "upstream_repo": "HuggingFaceH4/ultrachat_200k",
        "upstream_revision": "8049631c405ae6576f93f445c6b8166f76f5505a",
        "mirror_backend": "modelscope",
        "mirror_repo": "HuggingFaceH4/ultrachat_200k",
        "license": "MIT",
        "license_notes": "Explicit YAML `license: mit` on HuggingFace & ModelScope; SHA256 bit-for-bit verified against HF commit.",
        "format": "ultrachat_parquet",
        "files": [
            {
                "path": "data/train_sft-00000-of-00003-a3ecf92756993583.parquet",
                "split": "train",
                "subsource": "train_sft_0",
                "bytes": 243999189,
                "sha256": "afa8fa7426081b2a0e732fb50dbb5cd402a28ad5f0dbe66c0d996d63e7220727",
            },
            {
                "path": "data/train_sft-00001-of-00003-0a1804bcb6ae68c6.parquet",
                "split": "train",
                "subsource": "train_sft_1",
                "bytes": 243897199,
                "sha256": "c8230190bc8b29084c974ff32f05589b458fad1908fc4b2fb2b9e1e9f7921f03",
            },
            {
                "path": "data/train_sft-00002-of-00003-ee46ed25cfae92c6.parquet",
                "split": "train",
                "subsource": "train_sft_2",
                "bytes": 244131731,
                "sha256": "6fe7d2a5e95cf660f972ecaf304aa5632d7f53384e4b0e0d0f44d9c96733c03e",
            },
            {
                "path": "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet",
                "split": "validation",
                "subsource": "test_sft",
                "bytes": 81176553,
                "sha256": "c18fd6e77395577652bdefbc5a87044ea799e989451ecfca5c6cf977ae5c6f70",
            },
        ],
    },
    "smoltalk_zh": {
        "upstream_repo": "opencsg/smoltalk-chinese",
        "upstream_revision": "5edf5d0d7b06794755cf78b274a150a4efe1c9d4",
        "mirror_backend": "modelscope",
        "mirror_repo": "opencsg/smoltalk-chinese",
        "license": "Apache-2.0 (OpenCSG Community License)",
        "license_notes": (
            "Explicit YAML `license: apache-2.0` on HuggingFace & ModelScope (same OpenCSG Community License "
            "family as pretraining corpus `opencsg/chinese-fineweb-edu`: non-commercial/research Apache-2.0; "
            "commercial use requires OpenCSG email authorization per README)."
        ),
        "format": "smoltalk_parquet",
        "files": [
            {
                "path": "everyday.parquet",
                "split": "hash",
                "subsource": "everyday",
                "bytes": 16703662,
                "sha256": "8c7ccee012ec1486a673d2a09970d6263ea3abe34e4f3fa788f30febb30957e4",
            },
            {
                "path": "information-seeking.parquet",
                "split": "hash",
                "subsource": "information-seeking",
                "bytes": 25153384,
                "sha256": "ea7f9947804c3146348394177ce1298912ea3056f129a2ccbc25d5ce498e4b40",
            },
            {
                "path": "advice-seeking.parquet",
                "split": "hash",
                "subsource": "advice-seeking",
                "bytes": 31104776,
                "sha256": "e794055e0118afd5079f165f9c505128e1c3b435d55cd6e5941c28f473f3b65e",
            },
            {
                "path": "format-constrain.parquet",
                "split": "hash",
                "subsource": "format-constrain",
                "bytes": 18104830,
                "sha256": "7cfbcbefe2c24ce3bf3a172f79d03dda14975e93af6ab9ffc4fb44276e164912",
            },
            {
                "path": "summary.parquet",
                "split": "hash",
                "subsource": "summary",
                "bytes": 10539315,
                "sha256": "19148c19f502c01912e5a63d980b1ea83a997b2feb8047b44125d1c9eb7426a6",
            },
            {
                "path": "rewrite.parquet",
                "split": "hash",
                "subsource": "rewrite",
                "bytes": 10763088,
                "sha256": "398a017574ae5a7215dec63340e7fe4fadac748145628303526ebb73c86dc7a1",
            },
            {
                "path": "translate.parquet",
                "split": "hash",
                "subsource": "translate",
                "bytes": 2176938,
                "sha256": "003e6ca31e0219667c4a4d40eb3614de065f6b56b3396d1336b49c90b49fd5bf",
            },
            {
                "path": "planning.parquet",
                "split": "hash",
                "subsource": "planning",
                "bytes": 38476173,
                "sha256": "53e42c789a52943e48380590ffdc4fed5818e49f873f71daf1ed0b6c97d4f275",
            },
            {
                "path": "brainstorming.parquet",
                "split": "hash",
                "subsource": "brainstorming",
                "bytes": 41632915,
                "sha256": "c5a0063cacc5a64bab819fee69ce0e2a2839e2d26a4ff56d5f0ea8ed41378436",
            },
            {
                "path": "document-qa.parquet",
                "split": "hash",
                "subsource": "document-qa",
                "bytes": 112520614,
                "sha256": "d660e558affc74657b492b9eb56e7909ebcc517a947bb87a9aacbc2246f8f0a7",
            },
            {
                "path": "coding.parquet",
                "split": "hash",
                "subsource": "coding",
                "bytes": 127568379,
                "sha256": "d9359264cd007c520af6636b663690f850269e07f070334530fd8392e24aefd8",
            },
            {
                "path": "math.parquet",
                "split": "hash",
                "subsource": "math",
                "bytes": 86496865,
                "sha256": "560f977149665c8de88391bcb7434ef3b882f7a1def91dc41661c92c6e1248df",
            },
            {
                "path": "reasoning.parquet",
                "split": "hash",
                "subsource": "reasoning",
                "bytes": 208686049,
                "sha256": "c7dfed99d87afb2dcf94c9e8c5caa901452fc542eb9baf1ff96ecc4408b276e4",
            },
        ],
    },
    "sharegpt_zh": {
        "upstream_repo": "shareAI/ShareGPT-Chinese-English-90k",
        "upstream_revision": "3d4c1c60b786129304a952f78b27b2d74e1f87c2",
        "mirror_backend": "modelscope",
        "mirror_repo": "AI-ModelScope/ShareGPT-Chinese-English-90k",
        "license": "Apache-2.0",
        "license_notes": "Explicit YAML `license: apache-2.0` on HuggingFace & ModelScope; SHA256 bit-for-bit verified against HF commit.",
        "format": "sharegpt_firefly_jsonl",
        "files": [
            {
                "path": "sharegpt_jsonl/common_zh_70k.jsonl",
                "split": "hash",
                "subsource": "common_zh_70k",
                "bytes": 482586482,
                "sha256": "a78dfae704e5ca29f18b881b0d298f4bf401093bf33d4ea993dd5728e591c565",
            },
            {
                "path": "sharegpt_jsonl/computer_zh_26k(fixed).jsonl",
                "split": "hash",
                "subsource": "computer_zh_26k",
                "bytes": 81015480,
                "sha256": "2ea84731cf825ce0dc151c4c3e7d25ab29da18eab88f5318af6d9aa42b069309",
            },
        ],
    },
}

# ---------------------------------------------------------------------------
# Regex Filters & Cleaning Utilities
# ---------------------------------------------------------------------------

EMAIL_RE = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}(?!\w)")
SECRET_RE = re.compile(
    r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|\bgh[pousr]_[A-Za-z0-9]{30,}\b"
    r"|\bsk-[A-Za-z0-9]{32,}\b"
)
FENCE_SPLIT_RE = re.compile(r"(```[\s\S]*?```)")

# Foreign assistant self-identification patterns (applied ONLY to assistant turns)
IDENTITY_POLLUTION_RE = re.compile(
    r"(?:"
    r"(?:\b(?:i am|i'm|my name is)\b.{0,30}\b(?:open\s*assistant|chatgpt|gpt-?[34](?:\.5|o)?|claude|gemini|bard|llama|qwen|deepseek|openai)\b)"
    r"|(?:\b(?:developed|created|trained|built|made)\s+by\s+(?:openai|anthropic|google|meta|alibaba|baidu|zhipu|laion)\b)"
    r"|(?:as an ai(?: language model)?(?:\s+(?:developed|created|trained)\s+by\s+(?:openai|anthropic|google|meta|alibaba|baidu)))"
    r"|(?:(?:我是|我叫|我是一个由|我是由|您好，我是|你好，我是)[^\n。！？!?]{0,28}(?:open\s*assistant|chatgpt|openai|gpt-?[34]|claude|gemini|通义千问|文心一言|讯飞星火|智谱清言|chatglm|deepseek|qwen|firefly|流萤|阿里云|百度|字节跳动|豆包|kimi))"
    r"|(?:由\s*(?:openai|anthropic|google|阿里云|百度|腾讯|字节跳动|深度求索|智谱)\s*(?:开发|研发|训练|打造)的(?:人工智能|大语言模型|语言模型|对话助手|ai))"
    r")",
    re.IGNORECASE,
)

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
NON_EN_ZH_SCRIPT_RE = re.compile(
    r"[\u0400-\u04ff\u0600-\u06ff\u0590-\u05ff\u0e00-\u0e7f\u0900-\u097f\uac00-\ud7af]"
)
CHAR_RUN_RE = re.compile(r"([^\s\W_])\1{29,}")

ROLE_MAP = {
    "system": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "bot": "assistant",
}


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


def redact_emails_outside_code(text: str) -> str:
    """Replace email patterns with [EMAIL] while preserving fenced code blocks."""
    parts = FENCE_SPLIT_RE.split(text)
    for i in range(0, len(parts), 2):
        parts[i] = EMAIL_RE.sub("[EMAIL]", parts[i])
    return "".join(parts)


def has_repetition_loop(text: str) -> bool:
    """Detect pathological repetition loops in assistant text."""
    if CHAR_RUN_RE.search(text):
        return True
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 25]
    if len(lines) >= 6:
        top_count = Counter(lines).most_common(1)[0][1]
        if top_count >= 6:
            return True
    if len(lines) >= 20 and len(set(lines)) / len(lines) < 0.15:
        return True
    return False


def clean_turn_text(text: str, role: str) -> Tuple[Optional[str], Optional[str]]:
    if not isinstance(text, str):
        return None, "non_string_content"
    if "\x00" in text:
        return None, "nul_byte"
    if SECRET_RE.search(text):
        return None, "secret_pattern"
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    if text.count("\ufffd") > max(2, len(text) // 100):
        return None, "encoding_damage"
    if not text.strip():
        return None, "empty_turn"
    text = redact_emails_outside_code(text)
    if role == "assistant":
        if IDENTITY_POLLUTION_RE.search(text):
            return None, "identity_pollution"
        if has_repetition_loop(text):
            return None, "repetition_loop"
    return text.strip(), None


def normalize_and_clean_messages(
    raw_messages: Sequence[dict],
    source_name: str,
) -> Tuple[Optional[List[Dict[str, str]]], Optional[str]]:
    """Validate, normalize roles, enforce strict alternation, and clean text."""
    if not isinstance(raw_messages, (list, tuple)) or not raw_messages:
        return None, "empty_messages"

    cleaned: List[Dict[str, str]] = []
    for item in raw_messages:
        if not isinstance(item, dict):
            return None, "invalid_turn_object"
        raw_role = item.get("role", item.get("from", ""))
        if not isinstance(raw_role, str):
            return None, "invalid_role"
        role = ROLE_MAP.get(raw_role.strip().lower())
        if role is None:
            return None, "unknown_role"
        content = item.get("content", item.get("value"))
        text, reason = clean_turn_text(content, role)
        if reason is not None:
            return None, reason
        cleaned.append({"role": role, "content": text})

    # Optional single leading system message only
    start = 0
    if cleaned[0]["role"] == "system":
        start = 1
    for t in cleaned[start:]:
        if t["role"] == "system":
            return None, "mid_conversation_system"

    dialogue = cleaned[start:]
    # Drop trailing unpaired user turn if a valid dialogue precedes it
    if len(dialogue) >= 3 and dialogue[-1]["role"] == "user":
        dialogue = dialogue[:-1]
        cleaned = cleaned[:-1]

    if len(dialogue) < 2:
        return None, "too_few_turns"
    if dialogue[0]["role"] != "user" or dialogue[-1]["role"] != "assistant":
        return None, "invalid_turn_boundaries"

    for i, turn in enumerate(dialogue):
        expected = "user" if i % 2 == 0 else "assistant"
        if turn["role"] != expected:
            return None, "non_alternating_roles"

    # Language sanity check per source family
    joined = "\n".join(t["content"] for t in cleaned)
    cjk_count = len(CJK_RE.findall(joined))
    if source_name in ("smoltalk_zh", "sharegpt_zh"):
        if cjk_count < 4:
            return None, "missing_cjk"
    elif source_name == "ultrachat_200k":
        non_en_zh = len(NON_EN_ZH_SCRIPT_RE.findall(joined))
        if non_en_zh > 20 and non_en_zh / max(1, len(joined)) > 0.15:
            return None, "unexpected_script"

    return cleaned, None


def conversation_hash(messages: Sequence[Dict[str, str]]) -> str:
    """Canonical SHA256 digest for exact cross-source deduplication."""
    norm = [
        [m["role"], re.sub(r"\s+", " ", unicodedata.normalize("NFKC", m["content"]).strip())]
        for m in messages
    ]
    blob = json.dumps(norm, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def check_contamination(messages: Sequence[Dict[str, str]], tables: dict) -> Optional[str]:
    """Check every turn AND concatenated conversation text against 13-gram index.

    Returns ``'prose'`` or ``'code'`` on hit, else ``None``.
    """
    texts = [m["content"] for m in messages]
    if len(messages) > 1:
        texts.append("\n".join(texts))
    for mode in ("prose", "code"):
        sub_table = {mode: tables.get(mode, {})}
        if not sub_table[mode]:
            continue
        for text in texts:
            if match_13gram(text, sub_table):
                return mode
    return None


def encode_sft_messages(messages: Sequence[Dict[str, str]], tokenizer) -> Tuple[List[int], List[int]]:
    """Tokenize identical to ``train/chat_template.encode_turn`` & ``tokenize_v2``."""
    ids: List[int] = []
    labels: List[int] = []
    for turn in messages:
        t_ids, t_labels = encode_turn(turn, tokenizer)
        ids.extend(t_ids)
        labels.extend(t_labels)
    if any(t < 0 or t >= tokenizer.vocab_size for t in ids):
        raise ValueError("Token ID out of range")
    if not any(x != -100 for x in labels[1:]):
        raise ValueError("SFT record contains no supervised target")
    return ids, labels


# ---------------------------------------------------------------------------
# Raw Format Readers
# ---------------------------------------------------------------------------

def iter_ultrachat_parquet(path: Path) -> Iterable[List[dict]]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=4096, columns=["messages"]):
        col = batch.column("messages")
        for val in col.to_pylist():
            if isinstance(val, list):
                yield val


def iter_smoltalk_parquet(path: Path, min_score: Optional[int] = 3) -> Iterable[Tuple[Optional[List[dict]], Optional[str]]]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    schema_names = set(pf.schema_arrow.names)
    cols = ["conversations"]
    has_score = "score" in schema_names
    if has_score:
        cols.append("score")
    for batch in pf.iter_batches(batch_size=4096, columns=cols):
        convs = batch.column("conversations").to_pylist()
        scores = batch.column("score").to_pylist() if has_score else [None] * len(convs)
        for conv, sc in zip(convs, scores):
            if min_score is not None and sc is not None:
                try:
                    if float(sc) < float(min_score):
                        yield None, "low_quality_score"
                        continue
                except (TypeError, ValueError):
                    pass
            yield conv, None


def iter_sharegpt_firefly_jsonl(path: Path) -> Iterable[Tuple[Optional[List[dict]], Optional[str]]]:
    with path.open("r", encoding="utf-8", errors="strict") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                yield None, "malformed_json"
                continue
            conv = obj.get("conversation")
            if not isinstance(conv, list) or not conv:
                yield None, "missing_conversation"
                continue
            messages = []
            valid = True
            for pair in conv:
                if not isinstance(pair, dict):
                    valid = False
                    break
                if "human" in pair and "assistant" in pair:
                    messages.append({"role": "user", "content": pair["human"]})
                    messages.append({"role": "assistant", "content": pair["assistant"]})
                elif "role" in pair and "content" in pair:
                    messages.append(pair)
                else:
                    valid = False
                    break
            if not valid or not messages:
                yield None, "invalid_firefly_pair"
                continue
            yield messages, None


# ---------------------------------------------------------------------------
# Stage 1: Fail-Closed Pinned Download
# ---------------------------------------------------------------------------

def download_sources(
    out_root: Path,
    sources: Sequence[str],
    specs: Dict[str, dict] = DATASET_SPECS,
) -> dict:
    """Download pinned files via ModelScope and verify exact size + SHA256."""
    from modelscope.hub.file_download import dataset_file_download

    raw_root = out_root / "raw"
    cache_dir = out_root / "tmp_ms_cache"
    raw_root.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MODELSCOPE_CACHE"] = str(cache_dir)

    audit = {
        "status": "complete",
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "script_sha256": sha256_file(Path(__file__)),
        "sources": {},
    }

    for src_name in sources:
        if src_name not in specs:
            raise ValueError(f"Unknown source {src_name!r}")
        spec = specs[src_name]
        src_dir = raw_root / src_name
        src_dir.mkdir(parents=True, exist_ok=True)
        verified_files = []
        for fspec in spec["files"]:
            rel = fspec["path"]
            dest = src_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)

            need_dl = True
            if dest.is_file() and dest.stat().st_size == fspec["bytes"]:
                existing_sha = sha256_file(dest)
                if existing_sha == fspec["sha256"]:
                    print(f"[dl] {src_name}/{rel}: already verified ({fspec['bytes']:,} B)", flush=True)
                    need_dl = False
                else:
                    raise RuntimeError(
                        f"Existing file SHA256 mismatch for {dest}: got {existing_sha}, expected {fspec['sha256']}"
                    )

            if need_dl:
                print(f"[dl] {src_name}/{rel} ({fspec['bytes'] / (1 << 20):.1f} MiB) ...", flush=True)
                downloaded = Path(
                    dataset_file_download(
                        dataset_id=spec["mirror_repo"],
                        file_path=rel,
                        local_dir=str(src_dir),
                    )
                )
                if downloaded.resolve() != dest.resolve():
                    shutil.copy2(downloaded, dest)
                actual_bytes = dest.stat().st_size
                actual_sha = sha256_file(dest)
                if actual_bytes != fspec["bytes"]:
                    raise RuntimeError(
                        f"Size mismatch for {dest}: got {actual_bytes}, expected {fspec['bytes']}"
                    )
                if actual_sha != fspec["sha256"]:
                    raise RuntimeError(
                        f"SHA256 mismatch for {dest}: got {actual_sha}, expected {fspec['sha256']}"
                    )
                print(f"[dl] OK {src_name}/{rel} sha256={actual_sha[:16]}...", flush=True)

            verified_files.append({
                "path": str(dest),
                "rel_path": rel,
                "split": fspec["split"],
                "subsource": fspec["subsource"],
                "bytes": fspec["bytes"],
                "sha256": fspec["sha256"],
            })

        audit["sources"][src_name] = {
            "upstream_repo": spec["upstream_repo"],
            "upstream_revision": spec["upstream_revision"],
            "mirror_backend": spec["mirror_backend"],
            "mirror_repo": spec["mirror_repo"],
            "license": spec["license"],
            "license_notes": spec["license_notes"],
            "files": verified_files,
        }

    # Clean up temporary ModelScope cache metadata after files are in raw_root
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    atomic_json(out_root / "DOWNLOAD_AUDIT.json", audit)
    return audit


# ---------------------------------------------------------------------------
# Stage 2: Clean -> Dedup -> 13-Gram Decontaminate -> Split -> Tokenize -> Manifest
# ---------------------------------------------------------------------------

def _percentile(sorted_vals: Sequence[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return int(sorted_vals[idx])


def _load_existing_audited_sources(
    base_manifest_path: Optional[Path],
    carry_over: Sequence[str],
    expected_vocab: int,
    expected_tok_fp: str,
) -> Dict[str, dict]:
    if base_manifest_path is None or not carry_over:
        return {}
    base = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    meta = base.get("metadata", {})
    if meta.get("schema_version") != 2 or meta.get("status") != "audited":
        raise ValueError(f"Base manifest {base_manifest_path} is not schema-v2 audited")
    if meta.get("vocab_size") != expected_vocab or meta.get("tokenizer_fingerprint") != expected_tok_fp:
        raise ValueError("Tokenizer mismatch between base manifest and current tokenizer")

    carried: Dict[str, dict] = {}
    for name in carry_over:
        if name not in base.get("sources", {}):
            raise ValueError(f"Carry-over source {name!r} missing from {base_manifest_path}")
        entry = json.loads(json.dumps(base["sources"][name]))
        if entry.get("status") != "complete":
            raise ValueError(f"Carry-over source {name!r} is not complete")
        for fitem in entry.get("files", []):
            fp = Path(fitem["path"])
            if not fp.is_file() or fp.stat().st_size != int(fitem["bytes"]):
                raise ValueError(f"Carry-over file size mismatch: {fp}")
            actual_sha = sha256_file(fp)
            if actual_sha != fitem["sha256"]:
                raise ValueError(f"Carry-over file SHA256 mismatch: {fp}")
        carried[name] = entry
    return carried


_WORKER_TABLES = None
_WORKER_TOKENIZER = None


def _process_candidate_worker(item: Tuple[List[Dict[str, str]], str, str, str, str, int]) -> dict:
    msgs, h, src_name, sub, file_split, val_mod_pct = item
    hit_mode = check_contamination(msgs, _WORKER_TABLES)
    if hit_mode is not None:
        return {"contaminated": hit_mode}

    if file_split in ("train", "validation"):
        split = file_split
    else:
        split = "validation" if (int(h[:8], 16) % 100) < val_mod_pct else "train"

    ids, labels = encode_sft_messages(msgs, _WORKER_TOKENIZER)
    sup_tokens = sum(1 for x in labels[1:] if x != -100)
    user_turns = sum(1 for m in msgs if m["role"] == "user")
    has_cjk = any(CJK_RE.search(m["content"]) for m in msgs)

    rec = {
        "id": f"{src_name}:{sub}:{h[:16]}",
        "source": src_name,
        "subsource": sub,
        "split": split,
        "split_group": h[:16],
        "content_sha256": h,
        "num_user_turns": user_turns,
        "input_ids": ids,
        "labels": labels,
    }
    return {
        "contaminated": None,
        "split": split,
        "hash": h,
        "seq_len": len(ids),
        "sup_tokens": sup_tokens,
        "user_turns": user_turns,
        "has_cjk": has_cjk,
        "line": json.dumps(rec, ensure_ascii=False) + "\n",
    }


def process_sources(
    out_root: Path,
    sources: Sequence[str],
    tokenizer,
    benchmark_13grams_path: Path,
    base_manifest_path: Optional[Path] = None,
    carry_over_sources: Sequence[str] = ("openhermes", "ultrafeedback"),
    specs: Dict[str, dict] = DATASET_SPECS,
    min_smoltalk_score: Optional[int] = 3,
    max_per_smoltalk_subsource: Optional[int] = 12000,
    val_mod_pct: int = 2,
    seed: int = 42,
    workers: int = 1,
) -> dict:
    """Clean, dedup, 13-gram decontaminate, split, tokenize, and write MANIFEST.json."""
    t0 = time.time()
    out_root = Path(out_root).resolve()
    raw_root = out_root / "raw"
    tok_root = out_root / "tokenized"
    tok_root.mkdir(parents=True, exist_ok=True)

    print(f"[process] Loading 13-gram benchmark index from {benchmark_13grams_path} ...", flush=True)
    bench_sha = sha256_file(benchmark_13grams_path)
    tables, index_report = load_13gram_index(benchmark_13grams_path)
    if not tables.get("prose") or not tables.get("code"):
        raise ValueError("Benchmark 13-gram index must have non-empty prose and code tables")
    prose_ngrams = sum(len(v) for v in tables["prose"].values())
    code_ngrams = sum(len(v) for v in tables["code"].values())
    print(
        f"[process] 13-gram index verified: prose={prose_ngrams:,}, code={code_ngrams:,} "
        f"(sha256={bench_sha[:16]}...)",
        flush=True,
    )

    global _WORKER_TABLES, _WORKER_TOKENIZER
    _WORKER_TABLES = tables
    _WORKER_TOKENIZER = tokenizer
    pool = None
    if workers > 1 and sys.platform.startswith("linux"):
        pool = mp.get_context("fork").Pool(processes=workers)
        print(f"[process] Using fork pool with {workers} workers", flush=True)

    script_sha = sha256_file(Path(__file__))
    seen_hashes: set = set()
    decontam_report = {
        "benchmark_13grams_path": str(benchmark_13grams_path.resolve()),
        "benchmark_13grams_sha256": bench_sha,
        "index_report": index_report,
        "prose_13grams": prose_ngrams,
        "code_13grams": code_ngrams,
        "script_sha256": script_sha,
        "sources": {},
    }
    manifest_sources: Dict[str, dict] = {}
    audit_sources: Dict[str, dict] = {}

    try:
      # Deterministic order: process validation files FIRST within each source so any
      # cross-split duplicate stays in validation and is strictly excluded from train.
      for src_name in sources:
        if src_name not in specs:
            raise ValueError(f"Unknown source {src_name!r}")
        spec = specs[src_name]
        src_dir = raw_root / src_name
        src_tok_dir = tok_root / src_name
        src_tok_dir.mkdir(parents=True, exist_ok=True)

        stats = Counter()
        bench_hits = Counter()
        subsource_train_counts = Counter()
        subsource_val_counts = Counter()
        train_lengths: List[int] = []
        val_lengths: List[int] = []
        train_hashes: set = set()
        val_hashes: set = set()
        input_files_audit = []

        # Order files so explicit validation files come first (zero leakage into train)
        ordered_files = sorted(
            spec["files"],
            key=lambda item: (0 if item["split"] == "validation" else 1, item["path"]),
        )

        train_tmp = src_tok_dir / "train.jsonl.incomplete"
        val_tmp = src_tok_dir / "validation.jsonl.incomplete"

        with train_tmp.open("w", encoding="utf-8") as f_tr, val_tmp.open("w", encoding="utf-8") as f_va:
            for fspec in ordered_files:
                fpath = src_dir / fspec["path"]
                if not fpath.is_file():
                    raise FileNotFoundError(f"Missing raw file: {fpath}")
                fbytes = fpath.stat().st_size
                fsha = sha256_file(fpath)
                if fspec.get("bytes") is not None and fbytes != fspec["bytes"]:
                    raise RuntimeError(f"Size mismatch on {fpath}: {fbytes} vs {fspec['bytes']}")
                if fspec.get("sha256") is not None and fsha != fspec["sha256"]:
                    raise RuntimeError(f"SHA256 mismatch on {fpath}: {fsha} vs {fspec['sha256']}")
                input_files_audit.append({
                    "path": str(fpath),
                    "rel_path": fspec["path"],
                    "subsource": fspec["subsource"],
                    "bytes": fbytes,
                    "sha256": fsha,
                })

                sub = fspec["subsource"]
                fmt = spec["format"]
                candidates: List[Tuple[List[Dict[str, str]], str]] = []

                if fmt == "ultrachat_parquet":
                    raw_iter = ((m, None) for m in iter_ultrachat_parquet(fpath))
                elif fmt == "smoltalk_parquet":
                    raw_iter = iter_smoltalk_parquet(fpath, min_score=min_smoltalk_score)
                elif fmt == "sharegpt_firefly_jsonl":
                    raw_iter = iter_sharegpt_firefly_jsonl(fpath)
                else:
                    raise ValueError(f"Unsupported format {fmt!r}")

                for raw_msgs, pre_reject in raw_iter:
                    stats["input_rows"] += 1
                    if pre_reject is not None:
                        stats[f"reject_{pre_reject}"] += 1
                        continue
                    msgs, reason = normalize_and_clean_messages(raw_msgs, src_name)
                    if reason is not None:
                        stats[f"reject_{reason}"] += 1
                        continue
                    h = conversation_hash(msgs)
                    if h in seen_hashes:
                        stats["reject_exact_duplicate"] += 1
                        continue
                    seen_hashes.add(h)
                    candidates.append((msgs, h))

                # Optional deterministic per-subsource cap for smoltalk_zh (balances all 13 tasks)
                if (
                    src_name == "smoltalk_zh"
                    and max_per_smoltalk_subsource is not None
                    and len(candidates) > max_per_smoltalk_subsource
                ):
                    rng = random.Random(f"{seed}:{src_name}:{sub}")
                    rng.shuffle(candidates)
                    dropped_cap = len(candidates) - max_per_smoltalk_subsource
                    candidates = candidates[:max_per_smoltalk_subsource]
                    stats["dropped_subsource_cap"] += dropped_cap

                work_items = [
                    (msgs, h, src_name, sub, fspec["split"], val_mod_pct)
                    for msgs, h in candidates
                ]
                results_iter = (
                    pool.imap(_process_candidate_worker, work_items, chunksize=64)
                    if pool is not None
                    else map(_process_candidate_worker, work_items)
                )

                for res in results_iter:
                    if res["contaminated"] is not None:
                        stats["removed_contaminated"] += 1
                        bench_hits[res["contaminated"]] += 1
                        continue

                    split = res["split"]
                    h = res["hash"]
                    seq_len = res["seq_len"]
                    sup_tokens = res["sup_tokens"]
                    user_turns = res["user_turns"]
                    has_cjk = res["has_cjk"]
                    line_out = res["line"]

                    if split == "train":
                        f_tr.write(line_out)
                        train_hashes.add(h)
                        train_lengths.append(seq_len)
                        subsource_train_counts[sub] += 1
                        stats["train_documents"] += 1
                        stats["train_tokens"] += seq_len
                        stats["train_supervised_tokens"] += sup_tokens
                        if user_turns >= 2:
                            stats["train_multi_turn_docs"] += 1
                        if has_cjk:
                            stats["train_cjk_docs"] += 1
                        if seq_len > 8192:
                            stats["train_over_8192_docs"] += 1
                    else:
                        f_va.write(line_out)
                        val_hashes.add(h)
                        val_lengths.append(seq_len)
                        subsource_val_counts[sub] += 1
                        stats["validation_documents"] += 1
                        stats["validation_tokens"] += seq_len
                        stats["validation_supervised_tokens"] += sup_tokens
                        if user_turns >= 2:
                            stats["validation_multi_turn_docs"] += 1
                        if has_cjk:
                            stats["validation_cjk_docs"] += 1

                print(
                    f"[process] {src_name}/{sub}: kept_train={subsource_train_counts[sub]:,}, "
                    f"kept_val={subsource_val_counts[sub]:,}, cum_contam={stats['removed_contaminated']:,}",
                    flush=True,
                )

            f_tr.flush()
            os.fsync(f_tr.fileno())
            f_va.flush()
            os.fsync(f_va.fileno())

        # Fail-closed assertions
        if stats["train_documents"] == 0 or stats["validation_documents"] == 0:
            raise ValueError(
                f"{src_name}: empty split (train={stats['train_documents']}, val={stats['validation_documents']})"
            )
        overlap = len(train_hashes & val_hashes)
        if overlap != 0:
            raise AssertionError(f"{src_name}: train/validation overlap detected: {overlap}")

        train_final = src_tok_dir / "train.jsonl"
        val_final = src_tok_dir / "validation.jsonl"
        os.replace(train_tmp, train_final)
        os.replace(val_tmp, val_final)

        train_sha = sha256_file(train_final)
        val_sha = sha256_file(val_final)
        train_bytes = train_final.stat().st_size
        val_bytes = val_final.stat().st_size

        train_lengths.sort()
        val_lengths.sort()
        length_stats = {
            "train_avg_tokens": round(stats["train_tokens"] / max(1, stats["train_documents"]), 2),
            "train_p50_tokens": _percentile(train_lengths, 0.50),
            "train_p95_tokens": _percentile(train_lengths, 0.95),
            "train_max_tokens": train_lengths[-1] if train_lengths else 0,
            "train_multi_turn_pct": round(100.0 * stats["train_multi_turn_docs"] / max(1, stats["train_documents"]), 2),
            "train_cjk_pct": round(100.0 * stats["train_cjk_docs"] / max(1, stats["train_documents"]), 2),
            "validation_avg_tokens": round(stats["validation_tokens"] / max(1, stats["validation_documents"]), 2),
        }

        decontam_entry = {
            "checked_documents": stats["train_documents"] + stats["validation_documents"] + stats["removed_contaminated"],
            "removed_contaminated": stats["removed_contaminated"],
            "contamination_rate_pct": round(
                100.0
                * stats["removed_contaminated"]
                / max(1, stats["train_documents"] + stats["validation_documents"] + stats["removed_contaminated"]),
                4,
            ),
            "hits_by_benchmark": dict(sorted(bench_hits.items())),
        }
        decontam_report["sources"][src_name] = decontam_entry

        src_complete = {
            "status": "complete",
            "source": src_name,
            "kind": "sft",
            "upstream_repo": spec["upstream_repo"],
            "upstream_revision": spec["upstream_revision"],
            "mirror_backend": spec["mirror_backend"],
            "mirror_repo": spec["mirror_repo"],
            "license": spec["license"],
            "license_notes": spec["license_notes"],
            "input_files": input_files_audit,
            "counts": dict(stats),
            "length_stats": length_stats,
            "subsource_train_counts": dict(sorted(subsource_train_counts.items())),
            "subsource_validation_counts": dict(sorted(subsource_val_counts.items())),
            "decontamination": decontam_entry,
            "train_validation_overlap": overlap,
            "files": [
                {"path": str(train_final), "split": "train", "bytes": train_bytes, "sha256": train_sha},
                {"path": str(val_final), "split": "validation", "bytes": val_bytes, "sha256": val_sha},
            ],
            "tokenizer_fingerprint": tokenizer.fingerprint,
            "tokenizer_assets": tokenizer.asset_hashes,
            "vocab_size": tokenizer.vocab_size,
            "dtype": "jsonl",
            "benchmark_13grams_sha256": bench_sha,
            "script_sha256": script_sha,
        }
        atomic_json(src_tok_dir / "COMPLETE.json", src_complete)
        manifest_sources[src_name] = src_complete
        audit_sources[src_name] = {
            "upstream_repo": spec["upstream_repo"],
            "upstream_revision": spec["upstream_revision"],
            "license": spec["license"],
            "license_notes": spec["license_notes"],
            "counts": dict(stats),
            "length_stats": length_stats,
            "subsource_train_counts": dict(sorted(subsource_train_counts.items())),
            "decontamination": decontam_entry,
            "train_validation_overlap": overlap,
            "files": src_complete["files"],
        }
        print(
            f"[process] DONE {src_name}: train={stats['train_documents']:,} docs "
            f"({stats['train_tokens'] / 1e6:.2f}M tok, avg={length_stats['train_avg_tokens']:.0f}, "
            f"multi-turn={length_stats['train_multi_turn_pct']:.1f}%, CJK={length_stats['train_cjk_pct']:.1f}%), "
            f"val={stats['validation_documents']:,}, contam_removed={stats['removed_contaminated']:,}",
            flush=True,
        )
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        _WORKER_TABLES = None
        _WORKER_TOKENIZER = None

    # Carry over existing audited sources (openhermes, ultrafeedback) with live SHA256 verification
    carried = _load_existing_audited_sources(
        base_manifest_path,
        carry_over_sources,
        tokenizer.vocab_size,
        tokenizer.fingerprint,
    )
    for cname, centry in carried.items():
        manifest_sources[cname] = centry
        print(f"[process] Verified & bound existing audited source: {cname} ({centry['kind']})", flush=True)

    atomic_json(out_root / "DECONTAMINATION_REPORT.json", decontam_report)

    manifest = {
        "metadata": {
            "schema_version": 2,
            "tokenizer_fingerprint": tokenizer.fingerprint,
            "vocab_size": tokenizer.vocab_size,
            "dtype": "jsonl",
            "status": "audited",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "benchmark_13grams_sha256": bench_sha,
            "script_sha256": script_sha,
            "base_manifest": str(base_manifest_path.resolve()) if base_manifest_path else None,
            "cleaning_limits": [
                "PII redaction covers emails outside fenced code blocks and explicit private-key/API-key patterns; not a guarantee of total PII removal.",
                "Identity filter targets explicit first-person foreign-assistant claims in assistant turns.",
                "13-gram decontamination uses the project's verified 7-benchmark held-out index (PIQA, ARC, HellaSwag, WinoGrande, MMLU, GSM8K, HumanEval).",
            ],
        },
        "sources": manifest_sources,
    }
    manifest_path = out_root / "MANIFEST.json"
    atomic_json(manifest_path, manifest)

    summary = {
        "status": "audited",
        "elapsed_sec": round(time.time() - t0, 1),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "tokenizer_fingerprint": tokenizer.fingerprint,
        "vocab_size": tokenizer.vocab_size,
        "benchmark_13grams_sha256": bench_sha,
        "script_sha256": script_sha,
        "carried_over_sources": list(carried.keys()),
        "new_sources": audit_sources,
    }
    atomic_json(out_root / "AUDIT_SUMMARY.json", summary)
    print(f"[process] Audited MANIFEST.json written to {manifest_path} (sha256={summary['manifest_sha256'][:16]}...)", flush=True)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Prepare and audit SFT v2 EN+ZH multi-turn datasets")
    p.add_argument("--stage", choices=("download", "process", "all"), default="all")
    p.add_argument("--out-root", default="/data/mini-k3/data/sft-v2")
    p.add_argument("--sources", nargs="+", default=["ultrachat_200k", "smoltalk_zh", "sharegpt_zh"])
    p.add_argument("--tokenizer", default="/data/mini-k3/data/tokenizer")
    p.add_argument(
        "--benchmark-13grams",
        default="/data/mini-k3/data/prepared-v2-supplement-v2/benchmarks/13grams.json.gz",
    )
    p.add_argument(
        "--base-manifest",
        default="/data/mini-k3/data/prepared-v2-supplement-v2/manifests/alignment.json",
    )
    p.add_argument("--carry-over", nargs="*", default=["openhermes", "ultrafeedback"])
    p.add_argument("--min-smoltalk-score", type=int, default=3)
    p.add_argument("--max-per-smoltalk-subsource", type=int, default=12000)
    p.add_argument("--val-mod-pct", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8)
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    out_root = Path(args.out_root)
    if args.stage in ("download", "all"):
        download_sources(out_root, args.sources)
    if args.stage in ("process", "all"):
        from data.tokenizer import K3Tokenizer

        tok = K3Tokenizer(args.tokenizer)
        base_manifest = Path(args.base_manifest) if args.base_manifest else None
        process_sources(
            out_root=out_root,
            sources=args.sources,
            tokenizer=tok,
            benchmark_13grams_path=Path(args.benchmark_13grams),
            base_manifest_path=base_manifest,
            carry_over_sources=args.carry_over,
            min_smoltalk_score=args.min_smoltalk_score,
            max_per_smoltalk_subsource=args.max_per_smoltalk_subsource,
            val_mod_pct=args.val_mod_pct,
            seed=args.seed,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
