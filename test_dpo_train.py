"""Unit tests for train/dpo_train.py (multi-GPU DPO trainer)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch
    import torch.nn as nn
    import dpo_train
    from alignment_models import load_causal_model, resolve_checkpoint
    from data.test_alignment_model_level import EOS, tiny_config
    from dpo_train import (
        _scan_preference_index,
        build_dpo_ddp_schedule,
        collate_preference_pair,
        compute_pair_dpo_loss,
        verify_preference_source,
    )
    from models.mini_k3 import MiniK3ForCausalLM
except ImportError:
    torch = None


class _TinyLM(nn.Module if torch is not None else object):
    def __init__(self, vocab_size=64, hidden=16):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, input_ids, return_hidden=False, compute_logits=True):
        h = self.embed(input_ids)
        out = {}
        if return_hidden:
            out["hidden"] = h
        if compute_logits:
            out["logits"] = self.lm_head(h)
        return out


@unittest.skipIf(torch is None, "PyTorch not installed in local environment")
class DpoTrainTests(unittest.TestCase):
    def test_scan_schedule_and_collate_preference_pairs(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "train.jsonl"
            rows = [
                # Valid pairs
                {"prompt_len": 4, "chosen_ids": [1, 2, 3, 4, 10, 11, 12], "rejected_ids": [1, 2, 3, 4, 20, 21]},
                {"prompt_len": 3, "chosen_ids": [1, 2, 3, 15, 16], "rejected_ids": [1, 2, 3, 25, 26, 27, 28]},
                {"prompt_len": 5, "chosen_ids": [1, 2, 3, 4, 5, 30], "rejected_ids": [1, 2, 3, 4, 5, 31, 32]},
                # Invalid: identical chosen/rejected
                {"prompt_len": 3, "chosen_ids": [1, 2, 3, 9], "rejected_ids": [1, 2, 3, 9]},
                # Too long (> 10)
                {"prompt_len": 3, "chosen_ids": list(range(12)), "rejected_ids": [0, 1, 2, 5]},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            idx = _scan_preference_index(p, max_pair_len=10)
            self.assertEqual(idx["stats"]["kept_rows"], 3)
            self.assertEqual(idx["stats"]["skipped_invalid"], 1)
            self.assertEqual(idx["stats"]["skipped_too_long"], 1)

            tuples = build_dpo_ddp_schedule(idx["entries"], epochs=2.0, world_size=3, seed=42, max_pair_len=10)
            self.assertEqual(len(tuples), 2)  # 3 pairs / 3 ranks = 1 tuple/epoch * 2 epochs
            self.assertEqual(len(tuples[0]), 3)

            with p.open("rb") as fh:
                ids, mask, raw_tok = collate_preference_pair(tuples[0][0], fh, pad_token_id=63, device=torch.device("cpu"), max_pair_len=10)
                self.assertEqual(ids.shape[0], 2)
                self.assertEqual(mask.shape[0], 2)
                self.assertEqual(mask.shape[1], ids.shape[1] - 1)
                self.assertGreater(float(mask[0].sum()), 0.0)
                self.assertGreater(float(mask[1].sum()), 0.0)
                self.assertGreater(raw_tok, 0)

    def test_dpo_loss_and_nll_anchor_step_improves_margin(self):
        torch.manual_seed(0)
        pol = _TinyLM(vocab_size=32, hidden=16)
        ref = _TinyLM(vocab_size=32, hidden=16)
        ref.load_state_dict(pol.state_dict())
        for p in ref.parameters():
            p.requires_grad_(False)

        ids = torch.tensor([
            [1, 2, 3, 10, 11, 12, 31, 31],
            [1, 2, 3, 20, 21, 22, 23, 31],
        ], dtype=torch.long)
        mask = torch.tensor([
            [0, 0, 1, 1, 1, 0, 0],
            [0, 0, 1, 1, 1, 1, 0],
        ], dtype=torch.float32)

        opt = torch.optim.AdamW(pol.parameters(), lr=5e-2)
        loss0, m0 = compute_pair_dpo_loss(pol, pol, ref, ids, mask, beta=0.1, length_norm=False, sft_loss_weight=0.05, use_amp=False)
        self.assertAlmostEqual(m0["reward_margin"], 0.0, places=5)

        for _ in range(5):
            opt.zero_grad()
            loss, _ = compute_pair_dpo_loss(pol, pol, ref, ids, mask, beta=0.1, length_norm=False, sft_loss_weight=0.05, use_amp=False)
            loss.backward()
            opt.step()

        loss1, m1 = compute_pair_dpo_loss(pol, pol, ref, ids, mask, beta=0.1, length_norm=False, sft_loss_weight=0.05, use_amp=False)
        self.assertLess(float(loss1), float(loss0))
        self.assertGreater(m1["reward_margin"], 0.0)
        self.assertEqual(m1["reward_acc"], 1.0)

    def test_verify_preference_source_validates_hashes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tr = root / "train.jsonl"
            va = root / "validation.jsonl"
            tr.write_text('{"prompt_len":2,"chosen_ids":[1,2,3],"rejected_ids":[1,2,4]}\n', encoding="utf-8")
            va.write_text('{"prompt_len":2,"chosen_ids":[1,2,5],"rejected_ids":[1,2,6]}\n', encoding="utf-8")
            manifest = {
                "metadata": {
                    "schema_version": 2,
                    "status": "audited",
                    "vocab_size": 64,
                    "tokenizer_fingerprint": "fp_dpo",
                },
                "sources": {
                    "ultrafeedback": {
                        "status": "complete",
                        "kind": "preference",
                        "tokenizer_fingerprint": "fp_dpo",
                        "files": [
                            {"split": "train", "path": str(tr), "bytes": tr.stat().st_size, "sha256": hashlib.sha256(tr.read_bytes()).hexdigest()},
                            {"split": "validation", "path": str(va), "bytes": va.stat().st_size, "sha256": hashlib.sha256(va.read_bytes()).hexdigest()},
                        ],
                    }
                },
            }
            mp = root / "MANIFEST.json"
            mp.write_text(json.dumps(manifest), encoding="utf-8")
            ev = verify_preference_source(mp, "ultrafeedback", vocab_size=64)
            self.assertEqual(ev["source"], "ultrafeedback")
            self.assertIsNotNone(ev["validation"])

    def test_end_to_end_dpo_checkpoint_and_resume(self):
        import config

        cfg = tiny_config()
        with tempfile.TemporaryDirectory() as td, \
                patch.object(config, "DEFAULT_CONFIG", cfg), \
                patch.object(dpo_train, "DEFAULT_CONFIG", cfg):
            root = Path(td)
            torch.manual_seed(0)
            base = root / "sft_best"
            base.mkdir(parents=True)
            torch.save(MiniK3ForCausalLM(cfg).state_dict(), base / "model.pt")
            (base / "alignment_meta.json").write_text(
                json.dumps({"mode": "sft", "sequence_length": 48}), encoding="utf-8"
            )

            sdir = root / "tokenized" / "ultrafeedback"
            sdir.mkdir(parents=True)
            tr = sdir / "train.jsonl"
            va = sdir / "validation.jsonl"
            with tr.open("w", encoding="utf-8") as f:
                for i in range(10):
                    prompt = [5 + (i % 5), 6, 7]
                    chosen = prompt + [15 + (i % 10), 16, 17, EOS]
                    rejected = prompt + [30 + (i % 10), 31, 32, 33, EOS]
                    f.write(json.dumps({
                        "id": f"uf-tr-{i}",
                        "prompt_len": len(prompt),
                        "chosen_ids": chosen,
                        "rejected_ids": rejected,
                    }) + "\n")
                # Overlength (>48) row skipped cleanly
                f.write(json.dumps({
                    "id": "uf-long",
                    "prompt_len": 4,
                    "chosen_ids": [9] * 55 + [EOS],
                    "rejected_ids": [8] * 10 + [EOS],
                }) + "\n")
            with va.open("w", encoding="utf-8") as f:
                for i in range(4):
                    prompt = [7, 8, 9]
                    f.write(json.dumps({
                        "id": f"uf-va-{i}",
                        "prompt_len": 3,
                        "chosen_ids": prompt + [15 + i, 16, EOS],
                        "rejected_ids": prompt + [35 + i, 36, EOS],
                    }) + "\n")

            mp = root / "MANIFEST.json"
            mp.write_text(json.dumps({
                "metadata": {
                    "schema_version": 2,
                    "status": "audited",
                    "vocab_size": cfg.vocab_size,
                    "tokenizer_fingerprint": "fp-dpo-e2e",
                },
                "sources": {
                    "ultrafeedback": {
                        "status": "complete",
                        "kind": "preference",
                        "tokenizer_fingerprint": "fp-dpo-e2e",
                        "files": [
                            {"split": "train", "path": str(tr), "bytes": tr.stat().st_size, "sha256": hashlib.sha256(tr.read_bytes()).hexdigest()},
                            {"split": "validation", "path": str(va), "bytes": va.stat().st_size, "sha256": hashlib.sha256(va.read_bytes()).hexdigest()},
                        ],
                    }
                },
            }), encoding="utf-8")

            out_dir = root / "dpo-out"
            cache_dir = root / "cache"
            common_args = [
                "--checkpoint", str(base),
                "--alignment-manifest", str(mp),
                "--source", "ultrafeedback",
                "--output_dir", str(out_dir),
                "--index_cache_dir", str(cache_dir),
                "--sequence_length", "48",
                "--max_pair_length", "48",
                "--epochs", "1.0",
                "--grad_accum_steps", "2",
                "--peak_lr", "1e-4",
                "--dpo_beta", "0.1",
                "--sft_loss_weight", "0.05",
                "--eval_interval", "2",
                "--save_interval", "2",
                "--log_interval", "1",
                "--pad_token_id", str(cfg.vocab_size - 1),
                "--no-amp",
                "--no_balancer",
                "--seed", "42",
            ]
            dpo_train.main(common_args + ["--max_updates", "2"])
            self.assertTrue((out_dir / "step_000002" / "COMPLETE").is_file())
            self.assertTrue((out_dir / "best" / "model.pt").is_file())
            self.assertTrue((out_dir / "model.pt").is_file())

            # Resume through update 4
            dpo_train.main(common_args + ["--resume", "--max_updates", "4"])
            self.assertTrue((out_dir / "step_000004" / "COMPLETE").is_file())
            info = resolve_checkpoint(out_dir)
            self.assertEqual(info.model_file, (out_dir / "model.pt").resolve())
            meta = json.loads((out_dir / "alignment_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["mode"], "dpo")
            m, _, _ = load_causal_model(out_dir / "best", device=torch.device("cpu"), config=cfg)
            self.assertIsNotNone(m)


if __name__ == "__main__":
    unittest.main()
