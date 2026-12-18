"""Prepare audited 16K long-context alignment & retrieval dataset from audited sft-v2 sources.

Strictly complies with AGENTS.md Rules 5 & 8:
- Derived exclusively from schema-v2 audited ``sft-v2/MANIFEST.json`` (already 13-gram
  decontaminated with MIT / Apache-2.0 licenses), strictly preserving ``train`` vs
  ``validation`` split isolation (``train_validation_overlap = 0``).
- Produces three complementary audited SFT sources under ``/data/mini-k3/data/long-context-16k``:
  1. ``packed_sft_16k``: multi-conversation EN+ZH dialogues packed cleanly up to 16,384
     tokens so KDA recurrent state and CSA2 global indexer (4,096 compressed entries)
     adapt to 16K without shifting away from aligned chat style.
  2. ``long_recall_16k``: 10K-16K multi-document EN+ZH in-context fact-recall dialogues
     at uniform depths (5%-95%) using diverse realistic entities/codes (strictly distinct
     from the NIAH benchmark's magic-number prompt to avoid benchmark overfitting).
  3. ``replay_short_chat``: crisp EN+ZH single/multi-turn dialogues (<=2048 tokens) to
     preserve GRPO's 100% EOS termination and general chat sharpness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chat_template import pack_chat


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


# Diverse EN & ZH factual record templates (intentionally distinct from NIAH's "special magic number")
EN_RECALL_TEMPLATES = [
    ("Archive notice: Project {tag} uses build identifier {val} for release verification.",
     "According to the archive notes above, what is the build identifier for Project {tag}? Reply concisely with the exact identifier.",
     "{val}"),
    ("Operations memo: Server cluster {tag} listens on internal port {val}.",
     "Based on the operations memo above, which internal port does server cluster {tag} listen on? Answer concisely.",
     "{val}"),
    ("Travel itinerary: Booking reference {tag} is assigned to confirmation code {val}.",
     "What confirmation code is assigned to booking reference {tag} in the notes above? Give only the code.",
     "{val}"),
    ("Inventory log: Warehouse aisle {tag} holds crate serial {val}.",
     "Which crate serial is recorded for warehouse aisle {tag} in the log above? Reply concisely.",
     "{val}"),
    ("Lab notebook: Experiment {tag} recorded calibration constant {val}.",
     "What calibration constant was recorded for Experiment {tag} above? Reply concisely.",
     "{val}"),
]

ZH_RECALL_TEMPLATES = [
    ("归档备忘：项目 {tag} 的验收编号为 {val}，请妥善留存。",
     "根据上述归档备忘，项目 {tag} 的验收编号是多少？请只简短回答准确编号。",
     "{val}"),
    ("运维记录：节点集群 {tag} 的内部监控端口配置为 {val}。",
     "上述运维记录中，节点集群 {tag} 的内部监控端口是多少？简短作答即可。",
     "{val}"),
    ("仓储清单：货架批次 {tag} 对应的入库校验码是 {val}。",
     "请从上面的仓储清单中找出货架批次 {tag} 的入库校验码，直接给出校验码。",
     "{val}"),
    ("会议纪要：议题 {tag} 对应的档案索引号已登记为 {val}。",
     "根据上面的会议纪要，议题 {tag} 的档案索引号是什么？请简洁回答。",
     "{val}"),
]

TAGS = [
    "Aurora", "Beacon", "Cedar", "Delta", "Ember", "Falcon", "Granite", "Harbor",
    "Indigo", "Juniper", "Kestrel", "Lantern", "Maple", "Nimbus", "Opal", "Prism",
    "Quartz", "River", "Summit", "Timber", "Vector", "Willow", "Zephyr", "Cobalt",
]


def _make_recall_fact(rng: random.Random, is_zh: bool) -> Tuple[str, str, str]:
    tag = f"{rng.choice(TAGS)}-{rng.randint(10, 99)}"
    if rng.random() < 0.5:
        val = f"{rng.randint(100000, 999999)}"
    else:
        letters = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=2))
        val = f"{letters}-{rng.randint(1000, 9999)}"
    tpls = ZH_RECALL_TEMPLATES if is_zh else EN_RECALL_TEMPLATES
    fact_t, q_t, a_t = rng.choice(tpls)
    return fact_t.format(tag=tag, val=val), q_t.format(tag=tag, val=val), a_t.format(tag=tag, val=val)


def _load_source_rows(sft_manifest: dict, source_names: Sequence[str], split: str, max_per_source: int, seed: int) -> List[dict]:
    """Reservoir-sample audited SFT rows from a single split without loading gigabytes into RAM."""
    sources = sft_manifest["sources"]
    collected: List[dict] = []
    for idx, name in enumerate(source_names):
        info = sources[name]
        fpath = None
        for item in info.get("files", []):
            if item.get("split") == split:
                fpath = Path(item["path"])
                break
        if fpath is None or not fpath.is_file():
            raise FileNotFoundError(f"Missing {split} file for {name}")
        rng = random.Random(seed + 1009 * (idx + 1) + (0 if split == "train" else 77777))
        buf: List[dict] = []
        seen = 0
        with fpath.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                ids = row.get("input_ids")
                labs = row.get("labels")
                if not ids or not labs or len(ids) != len(labs) or len(ids) < 16 or len(ids) > 4096:
                    continue
                if not any(x != -100 for x in labs):
                    continue
                seen += 1
                item_compact = {
                    "id": row["id"],
                    "source": name,
                    "split_group": row.get("split_group", row["id"]),
                    "input_ids": ids,
                    "labels": labs,
                }
                if len(buf) < max_per_source:
                    buf.append(item_compact)
                else:
                    j = rng.randrange(seen)
                    if j < max_per_source:
                        buf[j] = item_compact
        collected.extend(buf)
    rng_all = random.Random(seed + (11 if split == "train" else 29))
    rng_all.shuffle(collected)
    return collected


def pack_long_sft_rows(
    pool: Sequence[dict],
    target_count: int,
    max_seq_len: int,
    min_seq_len: int,
    split: str,
    seed: int,
) -> List[dict]:
    """Pack complete audited dialogues back-to-back into ``[min_seq_len, max_seq_len]`` sequences."""
    if not pool or target_count <= 0:
        return []
    rng = random.Random(seed + (101 if split == "train" else 202))
    order = list(range(len(pool)))
    rng.shuffle(order)
    cursor = 0
    rows: List[dict] = []

    for idx in range(target_count):
        ids: List[int] = []
        labs: List[int] = []
        groups: List[str] = []
        attempts = 0
        while len(ids) < min_seq_len and attempts < len(pool) * 2:
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            doc = pool[order[cursor]]
            cursor += 1
            attempts += 1
            if len(ids) + len(doc["input_ids"]) > max_seq_len:
                if len(ids) >= min_seq_len:
                    break
                continue
            ids.extend(doc["input_ids"])
            labs.extend(doc["labels"])
            groups.append(doc["split_group"])
        if not ids or not any(x != -100 for x in labs):
            continue
        rows.append({
            "id": f"packed16k:{split}:{idx:06d}",
            "source": "packed_sft_16k",
            "split": split,
            "split_group": f"packed16k:{split}:{idx:06d}",
            "upstream_groups": groups[:8],
            "content_sha256": hashlib.sha256(bytes(str(ids[:64] + ids[-64:]), "utf-8")).hexdigest(),
            "input_ids": ids,
            "labels": labs,
        })
    return rows


def build_long_recall_rows(
    pool: Sequence[dict],
    tokenizer,
    target_count: int,
    min_seq_len: int,
    max_seq_len: int,
    split: str,
    seed: int,
) -> List[dict]:
    """Build 10K-16K multi-document EN+ZH in-context fact-recall chat sequences at uniform depths."""
    if not pool or target_count <= 0:
        return []
    rng = random.Random(seed + (303 if split == "train" else 404))
    rows: List[dict] = []

    for idx in range(target_count):
        is_zh = (idx % 2 == 1)
        fact_txt, q_txt, a_txt = _make_recall_fact(rng, is_zh=is_zh)
        fact_ids = list(tokenizer.encode("\n" + fact_txt + "\n", append_eos=False))
        qa_ids, qa_labs = pack_chat(
            [{"role": "user", "content": q_txt}, {"role": "assistant", "content": a_txt}],
            tokenizer,
            max_length=512,
        )

        target_len = rng.randint(min_seq_len, max_seq_len)
        budget_hay = max(64, target_len - len(fact_ids) - len(qa_ids))
        # Uniform depth across [5%, 95%]
        depth = 0.05 + 0.90 * ((idx + rng.random()) / max(1, target_count))
        depth = min(0.95, max(0.05, depth))
        pre_target = int(budget_hay * depth)
        post_target = budget_hay - pre_target

        def _fill_haystack(limit_toks: int) -> Tuple[List[int], List[int]]:
            h_ids: List[int] = []
            h_labs: List[int] = []
            tries = 0
            while len(h_ids) < limit_toks - 128 and tries < 60:
                doc = pool[rng.randrange(len(pool))]
                tries += 1
                d_ids = doc["input_ids"]
                d_labs = doc["labels"]
                if len(h_ids) + len(d_ids) > limit_toks:
                    rem = limit_toks - len(h_ids)
                    if rem >= 64:
                        h_ids.extend(d_ids[:rem])
                        h_labs.extend([-100] * rem)
                    break
                h_ids.extend(d_ids)
                # Keep light supervision on haystack assistant turns so CSA2 indexer gets dense signal across 16K
                h_labs.extend(d_labs)
            return h_ids, h_labs

        pre_ids, pre_labs = _fill_haystack(pre_target)
        post_ids, post_labs = _fill_haystack(post_target)

        # Ensure final recall answer ALWAYS gets strong gradient signal:
        # mask all haystack labels except the last ~2 assistant turns? Even cleaner: mask haystack labels
        # on 50% of recall rows (pure long-range retrieval focus!) and keep haystack labels on 50% (dense 16K LM+CSA2).
        if idx % 2 == 0:
            pre_labs = [-100] * len(pre_ids)
            post_labs = [-100] * len(post_ids)

        full_ids = pre_ids + fact_ids + post_ids + qa_ids
        full_labs = pre_labs + ([-100] * len(fact_ids)) + post_labs + qa_labs
        if len(full_ids) > max_seq_len or not any(x != -100 for x in full_labs):
            continue

        rows.append({
            "id": f"recall16k:{split}:{idx:06d}",
            "source": "long_recall_16k",
            "split": split,
            "split_group": f"recall16k:{split}:{idx:06d}",
            "depth": round(depth, 3),
            "lang": "zh" if is_zh else "en",
            "content_sha256": hashlib.sha256((fact_txt + "\n" + a_txt + f"\n{idx}").encode("utf-8")).hexdigest(),
            "input_ids": full_ids,
            "labels": full_labs,
        })
    return rows


def build_short_replay_rows(pool: Sequence[dict], target_count: int, max_len: int, split: str, seed: int) -> List[dict]:
    rng = random.Random(seed + (505 if split == "train" else 606))
    eligible = [r for r in pool if len(r["input_ids"]) <= max_len]
    rng.shuffle(eligible)
    out = []
    for idx, r in enumerate(eligible[:target_count]):
        out.append({
            "id": f"replay:{split}:{r['id']}",
            "source": "replay_short_chat",
            "split": split,
            "split_group": r["split_group"],
            "content_sha256": hashlib.sha256(f"replay:{r['id']}:{idx}".encode("utf-8")).hexdigest(),
            "input_ids": r["input_ids"],
            "labels": r["labels"],
        })
    return out


def build_long_context_16k_manifest(
    out_root: Path,
    sft_manifest_path: Path,
    tokenizer,
    packed_train: int = 1500,
    packed_val: int = 45,
    recall_train: int = 600,
    recall_val: int = 36,
    replay_train: int = 1200,
    replay_val: int = 90,
    max_seq_len: int = 16384,
    seed: int = 42,
) -> dict:
    """Build audited schema-v2 16K long-context manifest cleanly isolated from validation."""
    out_root = Path(out_root).resolve()
    sft_manifest = json.loads(sft_manifest_path.read_text(encoding="utf-8"))
    meta = sft_manifest["metadata"]
    if meta.get("schema_version") != 2 or meta.get("status") != "audited":
        raise ValueError("Upstream SFT manifest is not schema-v2 audited")

    src_names = [s for s in ("ultrachat_200k", "smoltalk_zh", "sharegpt_zh", "openhermes") if s in sft_manifest["sources"]]
    if not src_names:
        raise ValueError("No audited SFT sources found in upstream manifest")

    print(f"[16k] Sampling audited pools from {src_names} ...", flush=True)
    tr_pool = _load_source_rows(sft_manifest, src_names, "train", max_per_source=12000, seed=seed)
    va_pool = _load_source_rows(sft_manifest, src_names, "validation", max_per_source=1200, seed=seed)

    val_upstream_groups = {r["split_group"] for r in va_pool}
    tr_pool = [r for r in tr_pool if r["split_group"] not in val_upstream_groups]
    print(f"[16k] Pools ready: train={len(tr_pool):,}, val={len(va_pool):,} (zero upstream group overlap)", flush=True)

    min_packed = min(max_seq_len - 256, max(128, int(max_seq_len * 0.85)))
    min_recall = min(max_seq_len - 512, max(128, int(max_seq_len * 0.60)))

    p_tr = pack_long_sft_rows(tr_pool, packed_train, max_seq_len, min_packed, "train", seed)
    p_va = pack_long_sft_rows(va_pool, packed_val, max_seq_len, min_packed, "validation", seed)

    r_tr = build_long_recall_rows(tr_pool, tokenizer, recall_train, min_recall, max_seq_len, "train", seed)
    r_va = build_long_recall_rows(va_pool, tokenizer, recall_val, min_recall, max_seq_len, "validation", seed)

    s_tr = build_short_replay_rows(tr_pool, replay_train, min(2048, max_seq_len), "train", seed)
    s_va = build_short_replay_rows(va_pool, replay_val, min(2048, max_seq_len), "validation", seed)

    def _write_src(name: str, tr_rows: List[dict], va_rows: List[dict]) -> dict:
        sdir = out_root / "tokenized" / name
        sdir.mkdir(parents=True, exist_ok=True)
        tr_tmp = sdir / "train.jsonl.incomplete"
        va_tmp = sdir / "validation.jsonl.incomplete"
        tr_tok = tr_sup = max_len_seen = 0
        tr_groups, va_groups = set(), set()
        with tr_tmp.open("w", encoding="utf-8") as f:
            for r in tr_rows:
                tr_groups.add(r["split_group"])
                tr_tok += len(r["input_ids"])
                tr_sup += sum(1 for x in r["labels"] if x != -100)
                max_len_seen = max(max_len_seen, len(r["input_ids"]))
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush(); os.fsync(f.fileno())
        with va_tmp.open("w", encoding="utf-8") as f:
            for r in va_rows:
                va_groups.add(r["split_group"])
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush(); os.fsync(f.fileno())
        overlap = len(tr_groups & va_groups)
        if overlap != 0:
            raise AssertionError(f"{name}: train/validation overlap={overlap}")
        tr_path = sdir / "train.jsonl"
        va_path = sdir / "validation.jsonl"
        os.replace(tr_tmp, tr_path)
        os.replace(va_tmp, va_path)
        return {
            "status": "complete",
            "source": name,
            "kind": "sft",
            "counts": {
                "train_docs": len(tr_rows),
                "validation_docs": len(va_rows),
                "train_tokens": tr_tok,
                "train_supervised_tokens": tr_sup,
                "avg_train_tokens": round(tr_tok / max(1, len(tr_rows)), 1),
                "max_train_tokens": max_len_seen,
                "train_validation_overlap": overlap,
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

    sources_out = {
        "packed_sft_16k": _write_src("packed_sft_16k", p_tr, p_va),
        "long_recall_16k": _write_src("long_recall_16k", r_tr, r_va),
        "replay_short_chat": _write_src("replay_short_chat", s_tr, s_va),
    }

    manifest = {
        "metadata": {
            "schema_version": 2,
            "tokenizer_fingerprint": tokenizer.fingerprint,
            "vocab_size": tokenizer.vocab_size,
            "dtype": "jsonl",
            "status": "audited",
            "max_sequence_length": max_seq_len,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "upstream_sft_manifest": str(sft_manifest_path.resolve()),
            "upstream_sft_manifest_sha256": sha256_file(sft_manifest_path),
            "decontamination": "Inherited 13-gram benchmark decontamination from sft-v2/MANIFEST.json; recall prompts strictly distinct from NIAH benchmark wording.",
            "licenses": "Derived exclusively from audited MIT / Apache-2.0 / OpenCSG-Apache-2.0 sft-v2 sources.",
            "script_sha256": sha256_file(Path(__file__)),
        },
        "sources": sources_out,
    }
    mpath = out_root / "MANIFEST.json"
    atomic_json(mpath, manifest)
    summary = {
        "status": "audited",
        "manifest_path": str(mpath),
        "manifest_sha256": sha256_file(mpath),
        "sources": {k: v["counts"] for k, v in sources_out.items()},
    }
    atomic_json(out_root / "AUDIT_SUMMARY.json", summary)
    print(f"[16k] Audited MANIFEST written -> {mpath} (sha256={summary['manifest_sha256'][:16]}...)", flush=True)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Prepare audited 16K long-context alignment dataset")
    p.add_argument("--sft-manifest", default="/data/mini-k3/data/sft-v2/MANIFEST.json")
    p.add_argument("--tokenizer", default="/data/mini-k3/data/tokenizer")
    p.add_argument("--out-root", default="/data/mini-k3/data/long-context-16k")
    p.add_argument("--packed-train", type=int, default=1500)
    p.add_argument("--packed-val", type=int, default=45)
    p.add_argument("--recall-train", type=int, default=600)
    p.add_argument("--recall-val", type=int, default=36)
    p.add_argument("--replay-train", type=int, default=1200)
    p.add_argument("--replay-val", type=int, default=90)
    p.add_argument("--max-seq-len", type=int, default=16384)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    from data.tokenizer import K3Tokenizer
    tok = K3Tokenizer(args.tokenizer)
    summary = build_long_context_16k_manifest(
        out_root=Path(args.out_root),
        sft_manifest_path=Path(args.sft_manifest),
        tokenizer=tok,
        packed_train=args.packed_train,
        packed_val=args.packed_val,
        recall_train=args.recall_train,
        recall_val=args.recall_val,
        replay_train=args.replay_train,
        replay_val=args.replay_val,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
