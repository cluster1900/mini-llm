"""Unit tests for train/chat.py repetition penalty and streaming generation."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch
    from chat import apply_repetition_penalty, sample_next, stream_generate
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch not installed in local environment")
class ChatRepetitionPenaltyTests(unittest.TestCase):
    def test_apply_repetition_penalty_positive_and_negative_logits(self):
        logits = torch.tensor([[2.0, -2.0, 1.0, -1.0]], dtype=torch.float32)
        penalized = apply_repetition_penalty(logits, [0, 1], repetition_penalty=2.0)
        self.assertAlmostEqual(float(penalized[0, 0]), 1.0, places=6)   # positive divided
        self.assertAlmostEqual(float(penalized[0, 1]), -4.0, places=6)  # negative multiplied
        self.assertAlmostEqual(float(penalized[0, 2]), 1.0, places=6)   # untouched
        self.assertAlmostEqual(float(penalized[0, 3]), -1.0, places=6)  # untouched

    def test_penalty_one_is_exact_noop(self):
        logits = torch.tensor([[1.5, 1.4, -0.5]], dtype=torch.float32)
        out = apply_repetition_penalty(logits, [0], repetition_penalty=1.0)
        self.assertTrue(torch.equal(logits, out))
        picked = sample_next(logits, temperature=0.0, top_p=1.0, generated_ids=[0], repetition_penalty=1.0)
        self.assertEqual(int(picked.item()), 0)

    def test_stream_generate_breaks_greedy_loop_with_penalty(self):
        class _LoopModel:
            def eval(self):
                return self

            def new_kv_cache(self):
                return {}

            def __call__(self, input_ids, use_cache=True, past_key_values=None, logits_to_keep=None):
                # Token 1 has highest logit (2.0), token 2 (EOS) has 1.5
                logits = torch.tensor([[[0.0, 2.0, 1.5]]], dtype=torch.float32)
                return {"logits": logits}

        class _Tok:
            eos_token_id = 2

            def decode(self, ids):
                return "".join("A" if x == 1 else "" for x in ids)

        inp = torch.tensor([[0]], dtype=torch.long)
        no_pen = "".join(stream_generate(_LoopModel(), _Tok(), inp, max_new_tokens=5, temperature=0.0, repetition_penalty=1.0))
        with_pen = "".join(stream_generate(_LoopModel(), _Tok(), inp, max_new_tokens=5, temperature=0.0, repetition_penalty=1.5))
        self.assertEqual(no_pen, "AAAAA")
        self.assertEqual(with_pen, "A")


if __name__ == "__main__":
    unittest.main()
