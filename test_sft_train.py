"""Unit & end-to-end CPU tests for train/sft_train.py."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

import sft_train
from alignment_models import load_causal_model, resolve_checkpoint
from data.test_alignment_model_level import EOS, tiny_config
from models.mini_k3 import MiniK3ForCausalLM


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_sft_fixture(root: Path, cfg):
    torch.manual_seed(0)
    base = root / "base" / "step_000001"
    base.mkdir(parents=True)
    torch.save(MiniK3ForCausalLM(cfg).state_dict(), base / "model.pt")
    torch.save(
        {
            "step": 1,
            "run_signature": {
                "model": "mini-k3",
                "sequence_length": 48,
                "attention_window": cfg.attention_window,
            },
        },
        base / "meta.pt",
    )
    (base / "COMPLETE").write_text("step=1\n", encoding="utf-8")

    sources_meta = {}
    for src_name, n_train, n_overlong in (("openhermes", 14, 0), ("openr1", 10, 3)):
        sdir = root / "tokenized" / src_name
        sdir.mkdir(parents=True)
        tr = sdir / "train.jsonl"
        va = sdir / "validation.jsonl"
        with tr.open("w", encoding="utf-8") as f:
            for i in range(n_train):
                prompt = [5 + (i % 10), 6, 7, 8]
                ans_len = 6 + (i % 8)
                ans = [20 + ((i + j) % 25) for j in range(ans_len - 1)] + [EOS]
                f.write(json.dumps({
                    "id": f"{src_name}-tr-{i}",
                    "source": src_name,
                    "split": "train",
                    "input_ids": prompt + ans,
                    "labels": [-100] * len(prompt) + ans,
                }) + "\n")
            for i in range(n_overlong):
                # Overlength (>48) rows MUST be skipped cleanly, never truncated.
                ids = [9] * 30 + [25] * 29 + [EOS]
                labs = [-100] * 30 + [25] * 29 + [EOS]
                f.write(json.dumps({
                    "id": f"{src_name}-long-{i}",
                    "source": src_name,
                    "split": "train",
                    "input_ids": ids,
                    "labels": labs,
                }) + "\n")
        with va.open("w", encoding="utf-8") as f:
            for i in range(4):
                prompt = [11 + i, 12, 13]
                ans = [30 + i, 31, 32, 33, EOS]
                f.write(json.dumps({
                    "id": f"{src_name}-va-{i}",
                    "source": src_name,
                    "split": "validation",
                    "input_ids": prompt + ans,
                    "labels": [-100] * len(prompt) + ans,
                }) + "\n")
        sources_meta[src_name] = {
            "status": "complete",
            "source": src_name,
            "kind": "sft",
            "tokenizer_fingerprint": "fp-test",
            "files": [
                {"path": str(tr), "split": "train", "bytes": tr.stat().st_size, "sha256": _sha(tr)},
                {"path": str(va), "split": "validation", "bytes": va.stat().st_size, "sha256": _sha(va)},
            ],
        }

    manifest = root / "alignment.json"
    manifest.write_text(json.dumps({
        "metadata": {
            "schema_version": 2,
            "status": "audited",
            "vocab_size": cfg.vocab_size,
            "tokenizer_fingerprint": "fp-test",
        },
        "sources": sources_meta,
    }), encoding="utf-8")
    return base, manifest


class SftTrainTests(unittest.TestCase):
    def test_cosine_warmup_lr_bounds(self):
        lr0 = sft_train.cosine_warmup_lr(0, 100, 1.5e-5, warmup_frac=0.10, min_lr_frac=0.10)
        lr_peak = sft_train.cosine_warmup_lr(9, 100, 1.5e-5, warmup_frac=0.10, min_lr_frac=0.10)
        lr_mid = sft_train.cosine_warmup_lr(54, 100, 1.5e-5, warmup_frac=0.10, min_lr_frac=0.10)
        lr_end = sft_train.cosine_warmup_lr(99, 100, 1.5e-5, warmup_frac=0.10, min_lr_frac=0.10)
        self.assertAlmostEqual(lr0, 1.5e-6, places=12)
        self.assertAlmostEqual(lr_peak, 1.5e-5, places=12)
        self.assertTrue(1.5e-6 < lr_mid < 1.5e-5)
        self.assertAlmostEqual(lr_end, 1.5e-6, places=12)

    def test_parse_sources_and_bucket_ddp_schedule(self):
        specs = sft_train.parse_source_specs(["openhermes:all", "openr1:100"])
        self.assertEqual(specs, [("openhermes", None), ("openr1", 100)])
        self.assertEqual(sft_train.bucket_length(300, 8192), 512)
        self.assertEqual(sft_train.bucket_length(4096, 8192), 4096)
        self.assertEqual(sft_train.bucket_length(7000, 8192), 8192)
        self.assertEqual(sft_train.bucket_length(30, 48), 30)
        records = [(0, i * 10, 10 + (i % 40), 5 + (i % 20)) for i in range(60)]
        tuples = sft_train.build_ddp_microbatch_schedule(
            records, epochs=1.0, world_size=3,
            max_tokens_per_microbatch=128, max_batch_size=4, seed=42, seq_len=48,
        )
        self.assertGreater(len(tuples), 0)
        for tup in tuples:
            self.assertEqual(len(tup), 3)
            for mb in tup:
                self.assertLessEqual(len(mb), 4)
                if len(mb) > 1:
                    self.assertLessEqual(max(r[2] for r in mb) * len(mb), 128)

    def test_end_to_end_sft_checkpoint_and_resume(self):
        import config
        cfg = tiny_config()
        with tempfile.TemporaryDirectory() as td, \
                patch.object(config, "DEFAULT_CONFIG", cfg), \
                patch.object(sft_train, "DEFAULT_CONFIG", cfg):
            root = Path(td)
            base, manifest = _make_sft_fixture(root, cfg)
            out_dir = root / "sft-out"
            cache_dir = root / "cache"

            # Phase 1: run 2 updates, verify overlong rows skipped and checkpoints/best written
            sft_train.main([
                "--checkpoint", str(base),
                "--alignment-manifest", str(manifest),
                "--sources", "openhermes:all", "openr1:6",
                "--output_dir", str(out_dir),
                "--index_cache_dir", str(cache_dir),
                "--epochs", "2",
                "--max_updates", "2",
                "--max_tokens_per_microbatch", "48",
                "--max_batch_size", "4",
                "--grad_accum_steps", "2",
                "--eval_interval", "1",
                "--save_interval", "1",
                "--log_interval", "1",
                "--pad_token_id", "0",
                "--no-amp",
                "--seed", "7",
            ])

            self.assertTrue((out_dir / "model.pt").is_file())
            self.assertTrue((out_dir / "alignment_meta.json").is_file())
            self.assertTrue((out_dir / "best" / "model.pt").is_file())
            self.assertTrue((out_dir / "step_000002" / "COMPLETE").is_file())

            meta = json.loads((out_dir / "alignment_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["mode"], "sft")
            self.assertEqual(meta["sequence_length"], 48)
            self.assertEqual(meta["updates_completed"], 2)
            by_src = {s["source"]: s for s in meta["source_summary"]}
            self.assertEqual(by_src["openr1"]["skipped_too_long"], 3)
            self.assertEqual(by_src["openr1"]["selected_rows"], 6)
            self.assertEqual(by_src["openhermes"]["selected_rows"], 14)

            # Verify alignment_models loads BOTH out_dir and out_dir/best seamlessly
            for ckpt_path in (out_dir, out_dir / "best"):
                info = resolve_checkpoint(ckpt_path)
                self.assertEqual(info.sequence_length, 48)
                model, _, _ = load_causal_model(ckpt_path, device=torch.device("cpu"), config=cfg)
                self.assertIsInstance(model, MiniK3ForCausalLM)

            # Phase 2: resume cleanly to update 4
            sft_train.main([
                "--checkpoint", str(base),
                "--alignment-manifest", str(manifest),
                "--sources", "openhermes:all", "openr1:6",
                "--output_dir", str(out_dir),
                "--index_cache_dir", str(cache_dir),
                "--epochs", "2",
                "--max_updates", "4",
                "--max_tokens_per_microbatch", "48",
                "--max_batch_size", "4",
                "--grad_accum_steps", "2",
                "--eval_interval", "2",
                "--save_interval", "2",
                "--log_interval", "1",
                "--pad_token_id", "0",
                "--no-amp",
                "--seed", "7",
                "--resume",
            ])
            meta2 = json.loads((out_dir / "alignment_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta2["updates_completed"], 4)
            self.assertTrue((out_dir / "step_000004" / "COMPLETE").is_file())


if __name__ == "__main__":
    unittest.main()
