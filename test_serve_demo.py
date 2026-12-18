"""Unit tests for train/serve_demo.py (text + multimodal HTTP endpoints on tiny model)."""

from __future__ import annotations

import base64
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import threading
import unittest
import urllib.request

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import numpy as np
    from PIL import Image
    import torch
    from data.test_alignment_model_level import tiny_config
    from models.mini_k3 import MiniK3ForCausalLM
    from serve_demo import MiniK3Engine, make_handler, parse_openai_messages
except ImportError:
    torch = None


class _TinyTok:
    vocab_size = 128
    eos_token_id = 127

    def encode(self, text: str, append_eos: bool = False):
        ids = [1 + (ord(c) % 100) for c in text]
        if append_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids):
        return "".join(chr(65 + (int(t) % 26)) for t in ids if int(t) != self.eos_token_id)


@unittest.skipIf(torch is None, "PyTorch/PIL not installed locally")
class ServeDemoTests(unittest.TestCase):
    def test_health_text_multimodal_and_openai_endpoints(self):
        cfg = tiny_config()
        cfg.vocab_size = 128
        cfg.sequence_length = 128
        cfg.vision_layers = 1
        cfg.vision_hidden = cfg.hidden_size
        cfg.vision_heads = 2
        cfg.vision_patch = 14
        torch.manual_seed(0)
        model = MiniK3ForCausalLM(cfg).eval()
        engine = MiniK3Engine(model, _TinyTok(), torch.device("cpu"), 128, "tiny/best", image_size=28, use_amp=False)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
                h = json.loads(r.read().decode("utf-8"))
                self.assertEqual(h["status"], "ok")
                self.assertTrue(h["multimodal"])

            # Text chat
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat",
                data=json.dumps({"messages": [{"role": "user", "content": "Hello"}], "max_new_tokens": 4, "temperature": 0.0}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req) as r:
                d = json.loads(r.read().decode("utf-8"))
                self.assertEqual(d["mode"], "text")
                self.assertLessEqual(d["tokens"], 4)

            # Multimodal chat via OpenAI endpoint
            buf = io.BytesIO()
            Image.fromarray(np.full((28, 28, 3), 90, dtype=np.uint8)).save(buf, format="PNG")
            uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            oai_payload = {
                "messages": [{
                    "role": "user",
                    "content": [{"type": "text", "text": "What color?"}, {"type": "image_url", "image_url": {"url": uri}}],
                }],
                "max_tokens": 4,
                "temperature": 0.0,
            }
            req2 = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(oai_payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req2) as r:
                d2 = json.loads(r.read().decode("utf-8"))
                self.assertEqual(d2["object"], "chat.completion")
                self.assertEqual(len(d2["choices"]), 1)

            msgs, img = parse_openai_messages(oai_payload["messages"])
            self.assertEqual(msgs[0]["content"], "What color?")
            self.assertEqual(img, uri)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
