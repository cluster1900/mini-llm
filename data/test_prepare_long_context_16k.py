"""Unit tests for train/data/prepare_long_context_16k.py."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alignment_readiness import check_alignment_jsonl
from chat_template import pack_chat
from data.prepare_long_context_16k import build_long_context_16k_manifest


class _FakeTok:
    vocab_size = 512
    eos_token_id = 511
    fingerprint = "fp-16k-test"
    asset_hashes = {"tok": "0"}

    def encode(self, text: str, append_eos: bool = False):
        ids = [1 + (ord(c) % 400) for c in text]
        if append_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids):
        return "".join(chr(65 + (t % 26)) for t in ids if t != self.eos_token_id)


class PrepareLongContext16kTests(unittest.TestCase):
    def test_build_manifest_passes_readiness_and_zero_overlap(self):
        tok = _FakeTok()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sdir = root / "sft" / "tokenized" / "ultrachat_200k"
            sdir.mkdir(parents=True)
            tr = sdir / "train.jsonl"
            va = sdir / "validation.jsonl"
            with tr.open("w", encoding="utf-8") as f:
                for i in range(40):
                    ids, labs = pack_chat(
                        [{"role": "user", "content": f"Question {i} " + "hello " * 10},
                         {"role": "assistant", "content": f"Answer {i} " + "world " * 10}],
                        tok,
                        max_length=512,
                    )
                    f.write(json.dumps({"id": f"tr-{i}", "split_group": f"g-tr-{i}", "input_ids": ids, "labels": labs}) + "\n")
            with va.open("w", encoding="utf-8") as f:
                for i in range(15):
                    ids, labs = pack_chat(
                        [{"role": "user", "content": f"ValQ {i} " + "alpha " * 10},
                         {"role": "assistant", "content": f"ValA {i} " + "beta " * 10}],
                        tok,
                        max_length=512,
                    )
                    f.write(json.dumps({"id": f"va-{i}", "split_group": f"g-va-{i}", "input_ids": ids, "labels": labs}) + "\n")
            sft_m = root / "sft" / "MANIFEST.json"
            sft_m.write_text(json.dumps({
                "metadata": {"schema_version": 2, "status": "audited", "vocab_size": tok.vocab_size, "tokenizer_fingerprint": tok.fingerprint},
                "sources": {
                    "ultrachat_200k": {
                        "status": "complete", "kind": "sft", "tokenizer_fingerprint": tok.fingerprint,
                        "files": [
                            {"split": "train", "path": str(tr), "bytes": tr.stat().st_size, "sha256": hashlib.sha256(tr.read_bytes()).hexdigest()},
                            {"split": "validation", "path": str(va), "bytes": va.stat().st_size, "sha256": hashlib.sha256(va.read_bytes()).hexdigest()},
                        ],
                    }
                },
            }), encoding="utf-8")

            out_root = root / "lc16k"
            summary = build_long_context_16k_manifest(
                out_root=out_root, sft_manifest_path=sft_m, tokenizer=tok,
                packed_train=6, packed_val=2, recall_train=6, recall_val=2, replay_train=6, replay_val=2,
                max_seq_len=1024, seed=42,
            )
            self.assertEqual(summary["status"], "audited")
            mpath = out_root / "MANIFEST.json"
            for src in ("packed_sft_16k", "long_recall_16k", "replay_short_chat"):
                self.assertEqual(summary["sources"][src]["train_validation_overlap"], 0)
                self.assertLessEqual(summary["sources"][src]["max_train_tokens"], 1024)
                ev = check_alignment_jsonl(mpath, out_root / "tokenized" / src / "train.jsonl", "sft", tok.vocab_size)
                self.assertEqual(ev["status"], "ready")


if __name__ == "__main__":
    unittest.main()
