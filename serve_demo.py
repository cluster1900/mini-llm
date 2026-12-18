"""
Lightweight On-Demand Local Web UI & API Server for Mini Kimi K3 v1 (1.15B).

Zero extra dependencies (Python stdlib HTTP server + PyTorch + Pillow).
Supports BOTH pure-text multi-turn chat (8K context) AND multimodal image Q&A
(built-in MoonViT-V2, 224x224 -> 64 visual tokens) on a single V100 (~5.5 GiB VRAM).

Usage on v100 (on-demand foreground, Ctrl+C to stop):
  CUDA_VISIBLE_DEVICES=0 /data/mini-k3/venv/bin/python train/serve_demo.py \
      --checkpoint /data/mini-k3/releases/mini-k3-v1-1.15b-vl-8k --port 8088

From local Mac (SSH port forward):
  ssh -L 8088:127.0.0.1:8088 v100
  # Then open http://127.0.0.1:8088 in your browser
"""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from alignment_models import config_for_checkpoint, load_causal_model, resolve_checkpoint
from chat import sample_next
from chat_template import pack_chat
from data.tokenizer import K3Tokenizer
from vl_train import IMAGENET_MEAN, IMAGENET_STD, generate_vl


HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Mini Kimi K3 v1 (1.15B) — Local Demo</title>
<style>
  :root { --bg:#0f1117; --card:#171b24; --border:#2a3140; --text:#e6edf3; --muted:#8b949e; --accent:#4f8cff; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); height:100vh; display:flex; flex-direction:column; }
  header { padding:12px 20px; border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; background:var(--card); }
  header h1 { margin:0; font-size:16px; font-weight:600; }
  header .meta { font-size:12px; color:var(--muted); }
  main { flex:1; display:flex; overflow:hidden; }
  aside { width:280px; border-right:1px solid var(--border); padding:16px; background:var(--card); overflow-y:auto; display:flex; flex-direction:column; gap:12px; }
  label { font-size:12px; color:var(--muted); display:block; margin-bottom:4px; }
  input[type=number], input[type=range], textarea { width:100%; background:#0d1016; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px; font-size:13px; }
  button { background:var(--accent); color:#fff; border:none; border-radius:8px; padding:8px 12px; font-size:13px; cursor:pointer; font-weight:500; }
  button.secondary { background:#232a38; color:var(--text); }
  button:disabled { opacity:0.5; cursor:not-allowed; }
  .chat-wrap { flex:1; display:flex; flex-direction:column; }
  #messages { flex:1; overflow-y:auto; padding:20px; display:flex; flex-direction:column; gap:14px; }
  .msg { max-width:82%; padding:12px 14px; border-radius:12px; line-height:1.55; white-space:pre-wrap; word-break:break-word; font-size:14px; }
  .msg.user { align-self:flex-end; background:#1f3b6e; }
  .msg.assistant { align-self:flex-start; background:var(--card); border:1px solid var(--border); }
  .msg .stats { margin-top:6px; font-size:11px; color:var(--muted); }
  .composer { padding:14px 20px; border-top:1px solid var(--border); background:var(--card); display:flex; gap:10px; align-items:flex-end; }
  .composer textarea { resize:none; min-height:46px; max-height:140px; }
  #imgPreview { width:100%; border-radius:8px; border:1px solid var(--border); display:none; max-height:180px; object-fit:contain; background:#000; }
  .row { display:flex; gap:8px; }
</style>
</head>
<body>
<header>
  <h1>Mini Kimi K3 v1 (1.15B · 159M Active · 8K + MoonViT-V2)</h1>
  <div class="meta" id="healthMeta">Connecting...</div>
</header>
<main>
  <aside>
    <div>
      <label>System Prompt（可选）</label>
      <textarea id="sysPrompt" rows="3" placeholder="你是一个简洁、诚实的双语助手。"></textarea>
    </div>
    <div>
      <label>上传图片（可选，MoonViT-V2 224×224）</label>
      <input type="file" id="imgInput" accept="image/*" />
      <img id="imgPreview" alt="preview" />
      <button class="secondary" id="clearImgBtn" style="margin-top:6px;width:100%;display:none;">移除图片</button>
    </div>
    <div>
      <label>Temperature (<span id="tempVal">0.6</span>)</label>
      <input type="range" id="temp" min="0" max="1.2" step="0.05" value="0.6" />
    </div>
    <div>
      <label>Repetition Penalty (<span id="repVal">1.12</span>)</label>
      <input type="range" id="rep" min="1.0" max="1.35" step="0.02" value="1.12" />
    </div>
    <div>
      <label>Top-p (<span id="toppVal">0.9</span>)</label>
      <input type="range" id="topp" min="0.5" max="1.0" step="0.05" value="0.9" />
    </div>
    <div>
      <label>Max New Tokens</label>
      <input type="number" id="maxTok" min="16" max="1024" value="256" />
    </div>
    <button class="secondary" id="clearChatBtn">清空对话</button>
  </aside>
  <section class="chat-wrap">
    <div id="messages"></div>
    <div class="composer">
      <textarea id="userInput" placeholder="输入问题（Enter 发送，Shift+Enter 换行）..."></textarea>
      <button id="sendBtn">发送</button>
    </div>
  </section>
</main>
<script>
let history = [];
let imgBase64 = null;
const $ = id => document.getElementById(id);

fetch('/health').then(r => r.json()).then(d => {
  $('healthMeta').textContent = `${d.checkpoint_name} · ${d.device} · ctx=${d.sequence_length}`;
}).catch(() => { $('healthMeta').textContent = 'Offline'; });

['temp','rep','topp'].forEach(k => {
  $(k).addEventListener('input', () => $(k + 'Val').textContent = $(k).value);
});

$('imgInput').addEventListener('change', e => {
  const f = e.target.files[0];
  if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {
    imgBase64 = rd.result;
    $('imgPreview').src = rd.result;
    $('imgPreview').style.display = 'block';
    $('clearImgBtn').style.display = 'block';
  };
  rd.readAsDataURL(f);
});
$('clearImgBtn').addEventListener('click', () => {
  imgBase64 = null;
  $('imgInput').value = '';
  $('imgPreview').style.display = 'none';
  $('clearImgBtn').style.display = 'none';
});
$('clearChatBtn').addEventListener('click', () => {
  history = [];
  $('messages').innerHTML = '';
});

function appendMsg(role, text, stats='') {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.textContent = text;
  if (stats) {
    const s = document.createElement('div');
    s.className = 'stats';
    s.textContent = stats;
    div.appendChild(s);
  }
  $('messages').appendChild(div);
  $('messages').scrollTop = $('messages').scrollHeight;
}

async function send() {
  const q = $('userInput').value.trim();
  if (!q) return;
  $('userInput').value = '';
  $('sendBtn').disabled = true;
  appendMsg('user', imgBase64 ? '[Image] ' + q : q);
  history.push({role: 'user', content: q});
  const msgs = [];
  const sys = $('sysPrompt').value.trim();
  if (sys) msgs.push({role: 'system', content: sys});
  msgs.push(...history);
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        messages: msgs,
        image_base64: imgBase64,
        temperature: parseFloat($('temp').value),
        top_p: parseFloat($('topp').value),
        repetition_penalty: parseFloat($('rep').value),
        max_new_tokens: parseInt($('maxTok').value, 10),
      }),
    });
    const d = await res.json();
    if (!res.ok) throw new Error(d.error || 'Request failed');
    history.push({role: 'assistant', content: d.reply});
    appendMsg('assistant', d.reply, `${d.tokens} tok · eos=${d.eos} · ${d.elapsed_s}s (${d.tok_per_s} tok/s) · ${d.mode}`);
  } catch (err) {
    appendMsg('assistant', '[Error] ' + err.message);
    history.pop();
  } finally {
    $('sendBtn').disabled = false;
    $('userInput').focus();
  }
}

$('sendBtn').addEventListener('click', send);
$('userInput').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
</script>
</body>
</html>
"""


def decode_base64_image(data_uri_or_b64: str, image_size: int = 224) -> torch.Tensor:
    """Decode a base64 string or ``data:image/...;base64,...`` URI to a normalized ``[3, H, W]`` tensor."""
    from PIL import Image

    raw = data_uri_or_b64.strip()
    if "," in raw and raw.lower().startswith("data:"):
        raw = raw.split(",", 1)[1]
    blob = base64.b64decode(raw)
    with Image.open(io.BytesIO(blob)) as im:
        im = im.convert("RGB")
        if im.size != (image_size, image_size):
            im = im.resize((image_size, image_size), Image.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def parse_openai_messages(raw_messages: List[dict]) -> Tuple[List[Dict[str, str]], Optional[str]]:
    """Normalize OpenAI chat messages (string or multimodal content blocks) into text turns + last image."""
    clean: List[Dict[str, str]] = []
    image_b64: Optional[str] = None
    for m in raw_messages:
        role = str(m.get("role", "user"))
        content = m.get("content", "")
        if isinstance(content, str):
            clean.append({"role": role, "content": content})
        elif isinstance(content, list):
            parts: List[str] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text":
                    parts.append(str(blk.get("text", "")))
                elif btype == "image_url":
                    url = blk.get("image_url", {})
                    if isinstance(url, dict):
                        url = url.get("url", "")
                    if isinstance(url, str) and url:
                        image_b64 = url
            clean.append({"role": role, "content": "\n".join(p for p in parts if p).strip()})
    return clean, image_b64


class MiniK3Engine:
    """Thread-safe wrapper for text + MoonViT-V2 cached generation."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer,
        device: torch.device,
        sequence_length: int,
        checkpoint_label: str,
        image_size: int = 224,
        use_amp: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.sequence_length = int(sequence_length)
        self.checkpoint_label = checkpoint_label
        self.image_size = int(image_size)
        self.use_amp = bool(use_amp and device.type == "cuda")
        self._lock = threading.Lock()

    @torch.no_grad()
    def generate(
        self,
        messages: List[Dict[str, str]],
        image_base64: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.6,
        top_p: float = 0.9,
        repetition_penalty: float = 1.12,
    ) -> dict:
        max_new = max(1, min(int(max_new_tokens), min(1024, self.sequence_length - 128)))
        t0 = time.time()
        with self._lock:
            self.model.eval()
            if image_base64:
                px = decode_base64_image(image_base64, image_size=self.image_size)
                reply, toks, eos = generate_vl(
                    self.model,
                    self.tokenizer,
                    px,
                    messages,
                    max_new_tokens=max_new,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    repetition_penalty=float(repetition_penalty),
                    max_prompt_length=min(self.sequence_length - max_new - 64, 4096),
                    use_amp=self.use_amp,
                )
                mode = "multimodal"
            else:
                prompt_ids, _ = pack_chat(
                    messages,
                    self.tokenizer,
                    max_length=max(128, self.sequence_length - max_new),
                    add_generation_prompt=True,
                )
                ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
                cache = self.model.new_kv_cache()
                toks: List[int] = []
                eos = False
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                    out = self.model(ids, use_cache=True, past_key_values=cache, logits_to_keep=1)
                    for _ in range(max_new):
                        nxt = sample_next(
                            out["logits"][:, -1],
                            temperature=float(temperature),
                            top_p=float(top_p),
                            generated_ids=toks,
                            repetition_penalty=float(repetition_penalty),
                        )
                        tid = int(nxt.item())
                        if tid == self.tokenizer.eos_token_id:
                            eos = True
                            break
                        toks.append(tid)
                        out = self.model(nxt, use_cache=True, past_key_values=cache, logits_to_keep=1)
                reply = self.tokenizer.decode(toks).strip()
                mode = "text"
        dt = max(1e-4, time.time() - t0)
        return {
            "reply": reply,
            "tokens": len(toks),
            "eos": eos,
            "elapsed_s": round(dt, 3),
            "tok_per_s": round(len(toks) / dt, 2),
            "mode": mode,
        }


def make_handler(engine: MiniK3Engine):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "checkpoint_name": engine.checkpoint_label,
                    "device": str(engine.device),
                    "sequence_length": engine.sequence_length,
                    "multimodal": True,
                })
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 20 * 1024 * 1024:
                    self._send_json(400, {"error": "Invalid request body size"})
                    return
                data = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            try:
                if self.path == "/api/chat":
                    msgs = data.get("messages") or []
                    if not msgs:
                        self._send_json(400, {"error": "messages is required"})
                        return
                    res = engine.generate(
                        messages=msgs,
                        image_base64=data.get("image_base64"),
                        max_new_tokens=data.get("max_new_tokens", 256),
                        temperature=data.get("temperature", 0.6),
                        top_p=data.get("top_p", 0.9),
                        repetition_penalty=data.get("repetition_penalty", 1.12),
                    )
                    self._send_json(200, res)
                    return

                if self.path == "/v1/chat/completions":
                    raw_msgs = data.get("messages") or []
                    if not raw_msgs:
                        self._send_json(400, {"error": "messages is required"})
                        return
                    clean_msgs, img_b64 = parse_openai_messages(raw_msgs)
                    res = engine.generate(
                        messages=clean_msgs,
                        image_base64=img_b64,
                        max_new_tokens=data.get("max_tokens", 256),
                        temperature=data.get("temperature", 0.6),
                        top_p=data.get("top_p", 0.9),
                        repetition_penalty=data.get("repetition_penalty", 1.12),
                    )
                    self._send_json(200, {
                        "id": f"chatcmpl-{int(time.time() * 1000)}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": engine.checkpoint_label,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": res["reply"]},
                            "finish_reason": "stop" if res["eos"] else "length",
                        }],
                        "usage": {"completion_tokens": res["tokens"]},
                    })
                    return

                self._send_json(404, {"error": "Not found"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"[serve_demo] {self.address_string()} - {fmt % args}\n")

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description="Mini Kimi K3 v1 On-Demand Local Web UI & OpenAI API")
    p.add_argument("--checkpoint", default="/data/mini-k3/releases/mini-k3-v1-1.15b-vl-8k")
    p.add_argument("--tokenizer_model", default="/data/mini-k3/data/tokenizer")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8088)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    device = torch.device(args.device)
    info = resolve_checkpoint(args.checkpoint)
    cfg = config_for_checkpoint(info)
    tokenizer = K3Tokenizer(args.tokenizer_model)
    model, _, _ = load_causal_model(args.checkpoint, device=device, config=cfg)
    model.eval()

    label = f"{info.directory.parent.name}/{info.directory.name}"
    engine = MiniK3Engine(
        model=model,
        tokenizer=tokenizer,
        device=device,
        sequence_length=info.sequence_length or cfg.sequence_length,
        checkpoint_label=label,
        use_amp=args.amp,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[*] Mini Kimi K3 v1 Demo serving on http://{args.host}:{args.port} | ckpt={info.model_file} | device={device}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Shutting down demo server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
