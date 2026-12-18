"""Unit tests for train/grpo_train.py (multi-GPU verifiable GRPO trainer)."""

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
    import grpo_train
    from alignment_models import load_causal_model, resolve_checkpoint
    from chat_template import pack_chat
    from data.test_alignment_model_level import EOS, tiny_config
    from grpo_train import (
        build_or_load_prompt_pool,
        safe_group_advantages,
        verify_grpo_sources,
    )
    from models.mini_k3 import MiniK3ForCausalLM
except ImportError:
    torch = None


class _TinyChatTokenizer:
    """Minimal byte-level tokenizer compatible with tiny_config() vocab_size=128."""

    def __init__(self, vocab_size: int = 128, eos_id: int = 127):
        self.vocab_size = vocab_size
        self.eos_token_id = eos_id
        self.fingerprint = "tiny-grpo-fp"
        self.asset_hashes = {"fake": "0"}
        # Map simple ASCII chars into [1..120], reserving eos_id=127
        self._c2i = {}
        self._i2c = {}
        for i in range(1, 121):
            ch = chr(32 + i - 1) if i <= 95 else chr(0x4E00 + i)
            self._c2i[ch] = i
            self._i2c[i] = ch
        self._c2i["\n"] = 121
        self._i2c[121] = "\n"

    def encode(self, text: str, append_eos: bool = False):
        ids = [self._c2i.get(ch, 1 + (ord(ch) % 90)) for ch in text]
        if append_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids):
        return "".join(self._i2c.get(int(t), "a") for t in ids if int(t) != self.eos_token_id)


@unittest.skipIf(torch is None, "PyTorch not installed in local environment")
class GrpoTrainTests(unittest.TestCase):
    def test_safe_group_advantages_zero_std_and_floor(self):
        # Tied group -> exact zero advantages
        tied = torch.tensor([0.5, 0.5, 0.5, 0.5])
        adv_tied = safe_group_advantages(tied, group_size=4, std_floor=0.10)
        self.assertTrue(torch.allclose(adv_tied, torch.zeros(4)))

        # Tiny noise group -> damped by std_floor (not blown up to +/-1.73!)
        noisy = torch.tensor([0.50, 0.50, 0.50, 0.51])
        adv_noisy = safe_group_advantages(noisy, group_size=4, std_floor=0.10)
        self.assertLess(float(adv_noisy.abs().max()), 0.10)

        # Clear reward separation -> strong signed advantages
        spread = torch.tensor([1.0, 0.8, -0.4, -0.6])
        adv_spread = safe_group_advantages(spread, group_size=4, std_floor=0.10)
        self.assertGreater(float(adv_spread[0]), 0.9)
        self.assertLess(float(adv_spread[-1]), -0.9)

    def test_end_to_end_grpo_rollout_update_checkpoint_and_resume(self):
        import config

        cfg = tiny_config()
        cfg.vocab_size = 128
        cfg.sequence_length = 64
        tok = _TinyChatTokenizer(vocab_size=cfg.vocab_size, eos_id=EOS if EOS < 128 else 127)
        tok.eos_token_id = 127

        with tempfile.TemporaryDirectory() as td, \
                patch.object(config, "DEFAULT_CONFIG", cfg), \
                patch.object(grpo_train, "DEFAULT_CONFIG", cfg), \
                patch.object(grpo_train, "K3Tokenizer", return_value=tok):
            root = Path(td)
            torch.manual_seed(0)
            base = root / "dpo_best"
            base.mkdir(parents=True)
            torch.save(MiniK3ForCausalLM(cfg).state_dict(), base / "model.pt")
            (base / "alignment_meta.json").write_text(
                json.dumps({"mode": "dpo", "sequence_length": 64}), encoding="utf-8"
            )

            sdir = root / "tokenized" / "smoltalk_zh"
            sdir.mkdir(parents=True)
            tr = sdir / "train.jsonl"
            va = sdir / "validation.jsonl"

            def _make_sft_row(rid: str, group: str, user_msg: str, asst_msg: str, split: str) -> dict:
                ids, labels = pack_chat(
                    [{"role": "user", "content": user_msg}, {"role": "assistant", "content": asst_msg}],
                    tok,
                    max_length=64,
                )
                return {
                    "id": rid,
                    "source": "smoltalk_zh",
                    "subsource": "everyday",
                    "split": split,
                    "split_group": group,
                    "input_ids": ids,
                    "labels": labels,
                }

            with tr.open("w", encoding="utf-8") as f:
                for i in range(6):
                    row = _make_sft_row(f"tr-{i}", f"g-tr-{i}", f"List 2 tips {i}", "1. A\n2. B", "train")
                    f.write(json.dumps(row) + "\n")
                # Overlap group with validation must be excluded automatically!
                f.write(json.dumps(_make_sft_row("tr-leak", "g-va-0", "List 2 tips x", "1. X\n2. Y", "train")) + "\n")
            with va.open("w", encoding="utf-8") as f:
                for i in range(2):
                    row = _make_sft_row(f"va-{i}", f"g-va-{i}", f"Give 2 ideas {i}", "1. C\n2. D", "validation")
                    f.write(json.dumps(row) + "\n")

            mp = root / "MANIFEST.json"
            mp.write_text(json.dumps({
                "metadata": {
                    "schema_version": 2,
                    "status": "audited",
                    "vocab_size": cfg.vocab_size,
                    "tokenizer_fingerprint": tok.fingerprint,
                },
                "sources": {
                    "smoltalk_zh": {
                        "status": "complete",
                        "kind": "sft",
                        "tokenizer_fingerprint": tok.fingerprint,
                        "files": [
                            {"split": "train", "path": str(tr), "bytes": tr.stat().st_size, "sha256": hashlib.sha256(tr.read_bytes()).hexdigest()},
                            {"split": "validation", "path": str(va), "bytes": va.stat().st_size, "sha256": hashlib.sha256(va.read_bytes()).hexdigest()},
                        ],
                    }
                },
            }), encoding="utf-8")

            verified = verify_grpo_sources(mp, ["smoltalk_zh"], cfg.vocab_size)
            tr_pool, va_pool = build_or_load_prompt_pool(
                verified, tok, train_target=10, val_target=2, max_prompt_tokens=48, max_gold_tokens=20, seed=42
            )
            self.assertEqual(len(va_pool), 2)
            self.assertEqual(len(tr_pool), 6)  # leaked g-va-0 excluded!
            self.assertEqual(len({r["split_group"] for r in tr_pool} & {r["split_group"] for r in va_pool}), 0)

            out_dir = root / "grpo-out"
            cache_dir = root / "cache"
            common_args = [
                "--checkpoint", str(base),
                "--alignment-manifest", str(mp),
                "--sources", "smoltalk_zh",
                "--tokenizer", str(root),
                "--output_dir", str(out_dir),
                "--pool_cache_dir", str(cache_dir),
                "--sequence_length", "64",
                "--max_prompt_tokens", "48",
                "--max_gold_tokens", "20",
                "--max_new_tokens", "8",
                "--train_pool_size", "6",
                "--val_prompts", "2",
                "--prompts_per_rank", "1",
                "--group_size", "2",
                "--train_micro_batch", "1",
                "--grpo_epochs", "1",
                "--kl_beta", "0.05",
                "--sft_anchor_weight", "0.05",
                "--peak_lr", "1e-4",
                "--eval_interval", "2",
                "--save_interval", "2",
                "--log_interval", "1",
                "--pad_token_id", "126",
                "--no-amp",
                "--no_balancer",
                "--seed", "42",
            ]
            grpo_train.main(common_args + ["--schedule_updates", "4", "--max_updates", "2"])
            self.assertTrue((out_dir / "step_000002" / "COMPLETE").is_file())
            self.assertTrue((out_dir / "best" / "model.pt").is_file())
            self.assertTrue((out_dir / "model.pt").is_file())

            # Resume through update 4 cleanly
            grpo_train.main(common_args + ["--resume", "--schedule_updates", "4", "--max_updates", "4"])
            self.assertTrue((out_dir / "step_000004" / "COMPLETE").is_file())
            meta = json.loads((out_dir / "alignment_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["mode"], "grpo")
            self.assertEqual(meta["updates_completed"], 4)
            info = resolve_checkpoint(out_dir)
            self.assertEqual(info.model_file, (out_dir / "model.pt").resolve())
            # Verify --eval_only writes clean JSON report
            eval_out = root / "eval_only.json"
            grpo_train.main(common_args + ["--eval_only", "--eval_out", str(eval_out)])
            self.assertTrue(eval_out.is_file())
            ev_data = json.loads(eval_out.read_text(encoding="utf-8"))
            self.assertEqual(ev_data["eval"]["prompts"], 2)

            # Verify non-zero policy gradient when group rollouts have distinct rewards
            call_count = {"n": 0}
            def _split_reward(*_a, **_kw):
                call_count["n"] += 1
                val = 1.0 if call_count["n"] % 2 == 1 else -0.8
                return val, {"r_eos": val, "r_norep": 0.25, "r_lang": 0.15, "r_constraint": 0.0,
                             "r_rel": 0.0, "rep_ratio": 0.0, "copy_overlap": 0.0, "constraint_hit": 0.0, "has_constraint": 0.0}
            out_pg = root / "grpo-pg"
            pg_args = [x if x != str(out_dir) else str(out_pg) for x in common_args]
            with patch.object(grpo_train, "score_response", side_effect=_split_reward):
                grpo_train.main(pg_args + ["--freeze_vision", "--sft_anchor_weight", "0.0", "--max_updates", "1", "--eval_interval", "1", "--save_interval", "1"])
            w_before = torch.load(base / "model.pt", map_location="cpu", weights_only=False)
            w_after = torch.load(out_pg / "model.pt", map_location="cpu", weights_only=False)
            llm_diff = max(float((w_after[k] - w_before[k]).abs().max()) for k in w_before if not k.startswith("vision.") and w_before[k].is_floating_point())
            vis_diff = max(float((w_after[k] - w_before[k]).abs().max()) for k in w_before if k.startswith("vision.") and w_before[k].is_floating_point())
            self.assertGreater(llm_diff, 0.0)
            self.assertEqual(vis_diff, 0.0)


if __name__ == "__main__":
    unittest.main()
