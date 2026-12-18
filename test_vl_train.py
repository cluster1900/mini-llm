"""Unit tests for train/vl_train.py and train/data/prepare_vl.py (incl. multimodal KV cache parity)."""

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

from data.prepare_vl import normalize_vl_turns

try:
    import numpy as np
    from PIL import Image
    import torch
    import vl_train
    from chat_template import pack_chat
    from data.test_alignment_model_level import EOS, tiny_config
    from models.mini_k3 import MiniK3ForCausalLM
    from vl_train import generate_vl, load_image_tensor
except ImportError:
    torch = None


class _TinyTok:
    vocab_size = 128
    eos_token_id = 127
    fingerprint = "fp-vl-test"

    def encode(self, text: str, append_eos: bool = False):
        ids = [1 + (ord(c) % 100) for c in text]
        if append_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids):
        return "".join(chr(65 + (int(t) % 26)) for t in ids if int(t) != self.eos_token_id)


class PrepareVlUnitTests(unittest.TestCase):
    def test_normalize_vl_turns_strips_image_tags(self):
        row = {
            "conversations": [
                {"from": "human", "value": "<image>\nWhat color is the cube?"},
                {"from": "gpt", "value": "The cube is blue."},
            ]
        }
        turns = normalize_vl_turns(row)
        self.assertEqual(
            turns,
            [
                {"role": "user", "content": "What color is the cube?"},
                {"role": "assistant", "content": "The cube is blue."},
            ],
        )


@unittest.skipIf(torch is None, "PyTorch/PIL not installed in local environment")
class VlTrainTests(unittest.TestCase):
    def test_multimodal_cached_vs_uncached_logits_parity(self):
        cfg = tiny_config()
        cfg.vocab_size = 128
        cfg.sequence_length = 128
        cfg.vision_layers = 1
        cfg.vision_hidden = cfg.hidden_size
        cfg.vision_heads = 2
        cfg.vision_patch = 14
        torch.manual_seed(0)
        model = MiniK3ForCausalLM(cfg).eval()

        px = torch.randn(1, 3, 28, 28)  # 28/28 = 1 -> 1 visual token
        prompt = torch.tensor([[5, 6, 7, 8, 9]], dtype=torch.long)

        with torch.no_grad():
            # Uncached greedy 5 steps
            seq_u = prompt.clone()
            u_toks = []
            u_lgs = []
            for _ in range(5):
                lg = model(seq_u, pixel_values=px, use_cache=False)["logits"][:, -1]
                u_lgs.append(lg)
                nxt = lg.argmax(-1, keepdim=True)
                u_toks.append(int(nxt.item()))
                seq_u = torch.cat([seq_u, nxt], dim=1)

            # Cached prefill with pixel_values + 5 decode steps without pixel_values
            cache = model.new_kv_cache()
            out = model(prompt, pixel_values=px, use_cache=True, past_key_values=cache, logits_to_keep=1)
            c_toks = []
            c_lgs = []
            for step in range(5):
                lg = out["logits"][:, -1]
                c_lgs.append(lg)
                nxt = lg.argmax(-1, keepdim=True)
                c_toks.append(int(nxt.item()))
                if step < 4:
                    out = model(nxt, use_cache=True, past_key_values=cache, logits_to_keep=1)

        self.assertEqual(u_toks, c_toks)
        max_diff = max(float((a - b).abs().max()) for a, b in zip(u_lgs, c_lgs))
        self.assertLess(max_diff, 1e-4)

    def test_stage1_frozen_llm_only_updates_vision_tower(self):
        import config

        cfg = tiny_config()
        cfg.vocab_size = 128
        cfg.sequence_length = 128
        cfg.vision_layers = 1
        cfg.vision_hidden = cfg.hidden_size
        cfg.vision_heads = 2
        cfg.vision_patch = 14
        tok = _TinyTok()

        with tempfile.TemporaryDirectory() as td, \
                patch.object(config, "DEFAULT_CONFIG", cfg), \
                patch.object(vl_train, "DEFAULT_CONFIG", cfg):
            root = Path(td)
            torch.manual_seed(0)
            base = root / "grpo_best"
            base.mkdir(parents=True)
            init_sd = MiniK3ForCausalLM(cfg).state_dict()
            torch.save(init_sd, base / "model.pt")
            (base / "alignment_meta.json").write_text(json.dumps({"mode": "grpo", "sequence_length": 128}), encoding="utf-8")

            img_path = root / "sample.jpg"
            Image.fromarray(np.full((28, 28, 3), 120, dtype=np.uint8)).save(img_path)

            sdir = root / "tokenized" / "clevr"
            sdir.mkdir(parents=True)
            tr = sdir / "train.jsonl"
            va = sdir / "validation.jsonl"
            ids, labs = pack_chat([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Blue"}], tok, max_length=64)
            row = {"id": "c-0", "source": "clevr", "image_sha256": "abc", "image_path": str(img_path), "input_ids": ids, "labels": labs}
            tr.write_text("\n".join(json.dumps(row) for _ in range(4)) + "\n", encoding="utf-8")
            va.write_text(json.dumps(row) + "\n", encoding="utf-8")

            mp = root / "MANIFEST.json"
            mp.write_text(json.dumps({
                "metadata": {"schema_version": 2, "status": "audited", "vocab_size": cfg.vocab_size,
                             "tokenizer_fingerprint": tok.fingerprint, "image_size": 28},
                "sources": {
                    "clevr": {
                        "status": "complete", "kind": "multimodal_sft", "tokenizer_fingerprint": tok.fingerprint,
                        "files": [
                            {"split": "train", "path": str(tr), "bytes": tr.stat().st_size, "sha256": hashlib.sha256(tr.read_bytes()).hexdigest()},
                            {"split": "validation", "path": str(va), "bytes": va.stat().st_size, "sha256": hashlib.sha256(va.read_bytes()).hexdigest()},
                        ],
                    }
                },
            }), encoding="utf-8")

            out_dir = root / "vl-out"
            vl_train.main([
                "--checkpoint", str(base),
                "--vl-manifest", str(mp),
                "--output_dir", str(out_dir),
                "--freeze_llm",
                "--sequence_length", "128",
                "--max_text_tokens", "64",
                "--epochs", "1.0",
                "--max_updates", "2",
                "--micro_batch_size", "2",
                "--grad_accum_steps", "1",
                "--vision_lr", "1e-2",
                "--eval_interval", "2",
                "--save_interval", "2",
                "--log_interval", "1",
                "--pad_token_id", "126",
                "--no-amp",
            ])
            self.assertTrue((out_dir / "best" / "model.pt").is_file())
            meta = json.loads((out_dir / "best" / "alignment_meta.json").read_text(encoding="utf-8"))
            calib = meta.get("init_vision_calibration")
            self.assertIsNotNone(calib)
            self.assertAlmostEqual(calib["vis_rms_after"], calib["emb_rms"], places=3)
            after_sd = torch.load(out_dir / "best" / "model.pt", map_location="cpu", weights_only=False)
            vis_diff = max(float((after_sd[k] - init_sd[k]).abs().max()) for k in init_sd if k.startswith("vision."))
            llm_diff = max(float((after_sd[k] - init_sd[k]).abs().max()) for k in init_sd if not k.startswith("vision."))
            self.assertGreater(vis_diff, 0.0)
            self.assertEqual(llm_diff, 0.0)

            # Verify generate_vl works cleanly on saved checkpoint
            m = MiniK3ForCausalLM(cfg).eval()
            m.load_state_dict(after_sd, strict=True)
            px = load_image_tensor(img_path, image_size=28)
            txt, toks, _ = generate_vl(m, tok, px, [{"role": "user", "content": "Hi"}], max_new_tokens=4)
            self.assertLessEqual(len(toks), 4)

            # Verify Stage 2 (--no-freeze_llm) updates BOTH vision and LLM without re-calibrating vision
            out_s2 = root / "vl-out-s2"
            vl_train.main([
                "--checkpoint", str(out_dir / "best"),
                "--vl-manifest", str(mp),
                "--source_repeat", "clevr=2",
                "--output_dir", str(out_s2),
                "--no-freeze_llm",
                "--sequence_length", "128",
                "--max_text_tokens", "64",
                "--epochs", "1.0",
                "--max_updates", "2",
                "--micro_batch_size", "2",
                "--grad_accum_steps", "1",
                "--vision_lr", "1e-3",
                "--llm_lr", "1e-3",
                "--eval_interval", "2",
                "--save_interval", "2",
                "--log_interval", "1",
                "--pad_token_id", "126",
                "--no-amp",
            ])
            s2_meta = json.loads((out_s2 / "best" / "alignment_meta.json").read_text(encoding="utf-8"))
            self.assertIsNone(s2_meta.get("init_vision_calibration"))
            s2_sd = torch.load(out_s2 / "best" / "model.pt", map_location="cpu", weights_only=False)
            vis_diff2 = max(float((s2_sd[k] - after_sd[k]).abs().max()) for k in after_sd if k.startswith("vision."))
            llm_diff2 = max(float((s2_sd[k] - after_sd[k]).abs().max()) for k in after_sd if not k.startswith("vision."))
            self.assertGreater(vis_diff2, 0.0)
            self.assertGreater(llm_diff2, 0.0)


if __name__ == "__main__":
    unittest.main()
