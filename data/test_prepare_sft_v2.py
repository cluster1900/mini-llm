"""Unit tests for train/data/prepare_sft_v2.py."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT), str(DATA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from alignment_readiness import check_alignment_jsonl
from chat_template import pack_chat
from data.contamination_v2 import compile_index
from data.prepare_sft_v2 import (
    clean_turn_text,
    conversation_hash,
    encode_sft_messages,
    has_repetition_loop,
    normalize_and_clean_messages,
    process_sources,
)


class _DummyTokenizer:
    """Deterministic byte-level tokenizer matching K3Tokenizer interface."""

    vocab_size = 512
    eos_token_id = 256
    pad_token_id = 257
    fingerprint = "dummy_fp_test_v2"
    asset_hashes = {"tiktoken.model": "deadbeef"}

    def encode(self, text: str, append_eos: bool = True):
        ids = list(text.encode("utf-8"))
        if append_eos:
            ids.append(self.eos_token_id)
        return ids


class PrepareSftV2Tests(unittest.TestCase):
    def test_role_normalization_and_alternation(self):
        msgs, err = normalize_and_clean_messages(
            [
                {"role": "system", "content": "You are helpful."},
                {"from": "human", "value": "Hi"},
                {"from": "gpt", "value": "Hello!"},
                {"role": "user", "content": "Follow up?"},
                {"role": "assistant", "content": "Sure, here is more."},
            ],
            "ultrachat_200k",
        )
        self.assertIsNone(err)
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "user", "assistant"])

        # Trailing unpaired user turn is cleanly dropped when valid pair precedes it
        msgs2, err2 = normalize_and_clean_messages(
            [
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "content": "A1"},
                {"role": "user", "content": "Dangling Q2"},
            ],
            "ultrachat_200k",
        )
        self.assertIsNone(err2)
        self.assertEqual(len(msgs2), 2)

        # Consecutive user turns fail
        msgs3, err3 = normalize_and_clean_messages(
            [
                {"role": "user", "content": "Q1"},
                {"role": "user", "content": "Q2"},
                {"role": "assistant", "content": "A2"},
            ],
            "ultrachat_200k",
        )
        self.assertIsNone(msgs3)
        self.assertEqual(err3, "non_alternating_roles")

    def test_identity_pollution_filter_precise(self):
        # Foreign self-identification in assistant turns MUST be rejected
        for bad in [
            "你好，我是Open Assistant，很高兴为你服务。",
            "I am ChatGPT, an AI developed by OpenAI.",
            "我是由阿里云研发的大语言模型通义千问。",
            "As an AI language model trained by Google, I cannot do that.",
        ]:
            _, reason = clean_turn_text(bad, "assistant")
            self.assertEqual(reason, "identity_pollution", f"Should reject: {bad}")

        # Neutral factual discussion about OpenAI/ChatGPT MUST be preserved
        for good in [
            "OpenAI released ChatGPT in November 2022.",
            "Qwen and DeepSeek are popular open-weight model families.",
            "你好！我可以帮你解答关于人工智能的问题。",
        ]:
            txt, reason = clean_turn_text(good, "assistant")
            self.assertIsNone(reason, f"Should keep: {good}")
            self.assertEqual(txt, good)

    def test_pii_secrets_and_repetition_filter(self):
        txt, err = clean_turn_text("Contact me at alice@example.com for details.\n```\nbob@code.org\n```", "user")
        self.assertIsNone(err)
        self.assertIn("[EMAIL]", txt)
        self.assertIn("bob@code.org", txt)

        _, err_sec = clean_turn_text("Here is my key: -----BEGIN RSA PRIVATE KEY-----\nabc", "assistant")
        self.assertEqual(err_sec, "secret_pattern")

        loop_text = "\n".join(["This is a repeated filler line that goes on and on."] * 7)
        self.assertTrue(has_repetition_loop(loop_text))
        _, err_loop = clean_turn_text(loop_text, "assistant")
        self.assertEqual(err_loop, "repetition_loop")

    def test_tokenization_matches_chat_template(self):
        tok = _DummyTokenizer()
        msgs = [
            {"role": "user", "content": "用一句话介绍北京。"},
            {"role": "assistant", "content": "北京是中国的首都。"},
            {"role": "user", "content": "它有什么著名景点？"},
            {"role": "assistant", "content": "故宫、长城和颐和园。"},
        ]
        ids_a, labels_a = encode_sft_messages(msgs, tok)
        ids_b, labels_b = pack_chat(msgs, tok, max_length=4096, add_generation_prompt=False)
        self.assertEqual(ids_a, ids_b)
        self.assertEqual(labels_a, labels_b)
        self.assertEqual(ids_a.count(tok.eos_token_id), 2)

    def test_end_to_end_process_dedup_decontam_and_manifest(self):
        tok = _DummyTokenizer()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_dir = root / "raw" / "sharegpt_zh" / "sharegpt_jsonl"
            raw_dir.mkdir(parents=True)

            canary = (
                "the quick brown fox jumps over the lazy dog while solving "
                "a secret benchmark riddle forty two"
            )
            heldout_path = root / "heldout.jsonl"
            heldout_rows = [
                {"benchmark": "mmlu", "segments": [canary]},
                {"benchmark": "humaneval", "segments": ["def secret_bench_fn(x, y):\n    return (x + y) * (x - y) + 42"]},
            ]
            heldout_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in heldout_rows) + "\n",
                encoding="utf-8",
            )
            bench_idx_path = root / "13grams.json.gz"
            compile_index(heldout_path, bench_idx_path)

            # Build 40 synthetic clean Chinese multi-turn rows + 1 exact duplicate + 1 contaminated + 1 identity-polluted
            rows = []
            for i in range(40):
                rows.append(
                    {
                        "conversation": [
                            {"human": f"请介绍第{i}个中国城市的特色美食和历史文化。", "assistant": f"第{i}个城市有丰富的历史与特色小吃。"},
                            {"human": "能再推荐两个适合周末游玩的景点吗？", "assistant": f"推荐第{i}号古镇和第{i}号湖畔公园，交通方便。"},
                        ]
                    }
                )
            # Duplicate of row 0
            rows.append(rows[0])
            # Contaminated canary row
            rows.append(
                {
                    "conversation": [
                        {"human": f"请翻译下面这句话：{canary}", "assistant": "敏捷的棕色狐狸跳过了懒狗。"}
                    ]
                }
            )
            # Foreign identity row
            rows.append(
                {
                    "conversation": [
                        {"human": "你是谁？", "assistant": "你好，我是Open Assistant，由社区开发。"}
                    ]
                }
            )

            jsonl_path = raw_dir / "synthetic.jsonl"
            jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            fsha = hashlib.sha256(jsonl_path.read_bytes()).hexdigest()

            custom_specs = {
                "sharegpt_zh": {
                    "upstream_repo": "test/synthetic",
                    "upstream_revision": "rev0",
                    "mirror_backend": "local",
                    "mirror_repo": "test/synthetic",
                    "license": "Apache-2.0",
                    "license_notes": "Synthetic test",
                    "format": "sharegpt_firefly_jsonl",
                    "files": [
                        {
                            "path": "sharegpt_jsonl/synthetic.jsonl",
                            "split": "hash",
                            "subsource": "synthetic",
                            "bytes": jsonl_path.stat().st_size,
                            "sha256": fsha,
                        }
                    ],
                }
            }

            summary = process_sources(
                out_root=root,
                sources=["sharegpt_zh"],
                tokenizer=tok,
                benchmark_13grams_path=bench_idx_path,
                base_manifest_path=None,
                carry_over_sources=(),
                specs=custom_specs,
                val_mod_pct=20,
                seed=42,
            )

            src_stats = summary["new_sources"]["sharegpt_zh"]["counts"]
            self.assertEqual(src_stats["input_rows"], 43)
            self.assertEqual(src_stats["reject_exact_duplicate"], 1)
            self.assertEqual(src_stats["reject_identity_pollution"], 1)
            self.assertEqual(src_stats["removed_contaminated"], 1)
            self.assertEqual(src_stats["train_documents"] + src_stats["validation_documents"], 40)
            self.assertEqual(summary["new_sources"]["sharegpt_zh"]["train_validation_overlap"], 0)
            self.assertEqual(summary["new_sources"]["sharegpt_zh"]["length_stats"]["train_multi_turn_pct"], 100.0)

            # Verify alignment_readiness passes on generated MANIFEST.json
            manifest_path = root / "MANIFEST.json"
            train_jsonl = root / "tokenized" / "sharegpt_zh" / "train.jsonl"
            ev = check_alignment_jsonl(manifest_path, train_jsonl, "sft", tok.vocab_size)
            self.assertEqual(ev["status"], "ready")
            self.assertEqual(ev["source"], "sharegpt_zh")

            # Verify sft_train.verify_sft_sources passes when torch is available
            try:
                from sft_train import verify_sft_sources
            except ImportError:
                verify_sft_sources = None
            if verify_sft_sources is not None:
                verified = verify_sft_sources(manifest_path, [("sharegpt_zh", None)], tok.vocab_size)
                self.assertEqual(len(verified), 1)
                self.assertIsNotNone(verified[0]["validation"])

    def test_explicit_validation_split_priority(self):
        tok = _DummyTokenizer()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_dir = root / "raw" / "sharegpt_zh"
            raw_dir.mkdir(parents=True)
            heldout = root / "heldout.jsonl"
            heldout.write_text(
                json.dumps({"benchmark": "mmlu", "segments": ["alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi"]}) + "\n"
                + json.dumps({"benchmark": "humaneval", "segments": ["def f(a, b, c): return a + b + c + 12345"]}) + "\n",
                encoding="utf-8",
            )
            bench_idx = root / "13grams.json.gz"
            compile_index(heldout, bench_idx)

            shared_row = {"conversation": [{"human": "什么是量子计算？", "assistant": "量子计算利用量子比特进行计算。"}]}
            train_only = {"conversation": [{"human": "什么是机器学习？", "assistant": "机器学习是从数据中学习规律的方法。"}]}
            tr_file = raw_dir / "train.jsonl"
            va_file = raw_dir / "val.jsonl"
            tr_file.write_text(
                json.dumps(shared_row, ensure_ascii=False) + "\n" + json.dumps(train_only, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            va_file.write_text(json.dumps(shared_row, ensure_ascii=False) + "\n", encoding="utf-8")

            custom_specs = {
                "sharegpt_zh": {
                    "upstream_repo": "test/priority",
                    "upstream_revision": "r1",
                    "mirror_backend": "local",
                    "mirror_repo": "test/priority",
                    "license": "Apache-2.0",
                    "license_notes": "test",
                    "format": "sharegpt_firefly_jsonl",
                    "files": [
                        {"path": "train.jsonl", "split": "train", "subsource": "tr", "bytes": tr_file.stat().st_size, "sha256": hashlib.sha256(tr_file.read_bytes()).hexdigest()},
                        {"path": "val.jsonl", "split": "validation", "subsource": "va", "bytes": va_file.stat().st_size, "sha256": hashlib.sha256(va_file.read_bytes()).hexdigest()},
                    ],
                }
            }
            summary = process_sources(
                out_root=root,
                sources=["sharegpt_zh"],
                tokenizer=tok,
                benchmark_13grams_path=bench_idx,
                base_manifest_path=None,
                carry_over_sources=(),
                specs=custom_specs,
            )
            c = summary["new_sources"]["sharegpt_zh"]["counts"]
            self.assertEqual(c["validation_documents"], 1)
            self.assertEqual(c["train_documents"], 1)
            self.assertEqual(c["reject_exact_duplicate"], 1)
            self.assertEqual(summary["new_sources"]["sharegpt_zh"]["train_validation_overlap"], 0)


if __name__ == "__main__":
    unittest.main()
