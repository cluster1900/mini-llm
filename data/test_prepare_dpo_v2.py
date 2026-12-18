"""Unit tests for train/data/prepare_dpo_v2.py."""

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
from data.prepare_dpo_v2 import (
    build_dpo_v2_manifest,
    encode_aligned_preference_pair,
    parse_prompt_turns,
    realign_ultrafeedback_split,
    split_sft_row_to_prompt_and_gold,
)


class _ByteTokenizer:
    vocab_size = 512
    eos_token_id = 256
    pad_token_id = 257
    fingerprint = "fp_dpo_v2_test"
    asset_hashes = {"tiktoken.model": "abc123"}

    def encode(self, text: str, append_eos: bool = True):
        ids = list(text.encode("utf-8"))
        if append_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids):
        return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="replace")


class PrepareDpoV2Tests(unittest.TestCase):
    def test_parse_prompt_and_exact_sft_newline_eos_alignment(self):
        tok = _ByteTokenizer()
        raw_prompt = "<|user|>\nHello\n<|assistant|>\nHi!\n<|user|>\nHow are you?\n<|assistant|>\n"
        turns = parse_prompt_turns(raw_prompt)
        self.assertEqual(len(turns), 3)
        self.assertEqual(turns[-1], {"role": "user", "content": "How are you?"})

        enc = encode_aligned_preference_pair(turns, "I am great.", "bad bad bad", tok, max_length=512)
        self.assertIsNotNone(enc)
        # Verify exact match with chat_template.pack_chat(turns + [{"role":"assistant","content":chosen}])
        full_sft, _ = pack_chat(turns + [{"role": "assistant", "content": "I am great."}], tok, max_length=512)
        self.assertEqual(enc["chosen_ids"], full_sft)
        # Verify ends with '\n' + EOS
        self.assertEqual(enc["chosen_ids"][-2:], [ord("\n"), tok.eos_token_id])
        self.assertEqual(enc["rejected_ids"][-2:], [ord("\n"), tok.eos_token_id])

    def test_realign_filters_extreme_length_bias(self):
        tok = _ByteTokenizer()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "uf.jsonl"
            prompt = tok.encode("<|user|>\nExplain gravity.\n<|assistant|>\n", append_eos=False)
            # Pair 1: balanced length (kept)
            c1 = prompt + tok.encode("Gravity pulls masses together.", append_eos=True)
            r1 = prompt + tok.encode("Gravity pushes things sideways.", append_eos=True)
            # Pair 2: extreme length hack chosen=300 chars vs rejected=30 chars (filtered)
            c2 = prompt + tok.encode("Gravity is a fundamental interaction. " * 9, append_eos=True)
            r2 = prompt + tok.encode("It pulls objects down.", append_eos=True)
            p.write_text(
                json.dumps({"id": "p1", "split": "train", "split_group": "g1", "prompt_len": len(prompt), "prompt_ids": prompt, "chosen_ids": c1, "rejected_ids": r1}) + "\n"
                + json.dumps({"id": "p2", "split": "train", "split_group": "g2", "prompt_len": len(prompt), "prompt_ids": prompt, "chosen_ids": c2, "rejected_ids": r2}) + "\n",
                encoding="utf-8",
            )
            recs, st = realign_ultrafeedback_split(p, tok, filter_length_bias=True, max_length_ratio=1.75, min_length_diff=64)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["id"], "p1")
            self.assertEqual(st["skip_length_bias"], 1)
            # Ensure newline before EOS was restored!
            self.assertEqual(recs[0]["chosen_ids"][-2:], [ord("\n"), tok.eos_token_id])

    def test_split_sft_row_extracts_multiturn_prompt_and_prev_assistant(self):
        tok = _ByteTokenizer()
        msgs = [
            {"role": "user", "content": "写一首诗"},
            {"role": "assistant", "content": "春风吹绿野"},
            {"role": "user", "content": "改写得更欢快"},
            {"role": "assistant", "content": "燕舞春风处处笑"},
        ]
        ids, labs = pack_chat(msgs, tok, max_length=512)
        row = {"id": "s1", "source": "smoltalk_zh", "subsource": "rewrite", "split": "train", "split_group": "g1", "input_ids": ids, "labels": labs}
        item = split_sft_row_to_prompt_and_gold(row, tok)
        self.assertIsNotNone(item)
        self.assertEqual(item["user_prompt"], "改写得更欢快")
        self.assertEqual(item["prev_assistant"], "春风吹绿野")
        self.assertEqual(item["gold_text"], "燕舞春风处处笑")
        self.assertEqual(item["prompt_ids"] + item["gold_ids"], ids)

    def test_build_dpo_v2_manifest_passes_readiness_and_zero_overlap(self):
        tok = _ByteTokenizer()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            uf_dir = root / "uf"
            uf_dir.mkdir()
            prompt = tok.encode("<|user|>\nQ?\n<|assistant|>\n", append_eos=False)
            tr_p = uf_dir / "train.jsonl"
            va_p = uf_dir / "validation.jsonl"
            tr_p.write_text(
                json.dumps({"id": "tr1", "split": "train", "split_group": "g_tr", "prompt_len": len(prompt),
                            "prompt_ids": prompt, "chosen_ids": prompt + tok.encode("Good answer", True),
                            "rejected_ids": prompt + tok.encode("Bad answer", True)}) + "\n"
                # Intentional duplicate group with validation to test zero-overlap removal
                + json.dumps({"id": "tr_leak", "split": "train", "split_group": "g_va", "prompt_len": len(prompt),
                              "prompt_ids": prompt, "chosen_ids": prompt + tok.encode("Good leak", True),
                              "rejected_ids": prompt + tok.encode("Bad leak", True)}) + "\n",
                encoding="utf-8",
            )
            va_p.write_text(
                json.dumps({"id": "va1", "split": "validation", "split_group": "g_va", "prompt_len": len(prompt),
                            "prompt_ids": prompt, "chosen_ids": prompt + tok.encode("Val good", True),
                            "rejected_ids": prompt + tok.encode("Val bad", True)}) + "\n",
                encoding="utf-8",
            )
            sft_m = root / "sft_manifest.json"
            sft_m.write_text(json.dumps({
                "metadata": {"schema_version": 2, "status": "audited", "vocab_size": tok.vocab_size, "tokenizer_fingerprint": tok.fingerprint},
                "sources": {
                    "ultrafeedback": {
                        "status": "complete",
                        "kind": "preference",
                        "tokenizer_fingerprint": tok.fingerprint,
                        "files": [
                            {"split": "train", "path": str(tr_p), "bytes": tr_p.stat().st_size, "sha256": hashlib.sha256(tr_p.read_bytes()).hexdigest()},
                            {"split": "validation", "path": str(va_p), "bytes": va_p.stat().st_size, "sha256": hashlib.sha256(va_p.read_bytes()).hexdigest()},
                        ],
                    }
                },
            }), encoding="utf-8")

            out_root = root / "dpo_v2"
            summary = build_dpo_v2_manifest(out_root, sft_m, tok, onpolicy_train_files=[], onpolicy_val_files=[])
            self.assertEqual(summary["dpo_v2_mix"]["train_pairs"], 1)
            self.assertEqual(summary["dpo_v2_mix"]["validation_pairs"], 1)
            self.assertEqual(summary["dpo_v2_mix"]["train_validation_overlap"], 0)
            ev = check_alignment_jsonl(out_root / "MANIFEST.json", out_root / "tokenized" / "dpo_v2_mix" / "train.jsonl", "dpo", tok.vocab_size)
            self.assertEqual(ev["status"], "ready")


if __name__ == "__main__":
    unittest.main()
