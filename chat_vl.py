"""
Multimodal CLI Chat & Image Q&A for Mini Kimi K3 (MoonViT-V2).

Examples:
  # Single-turn image question
  python train/chat_vl.py --checkpoint /data/mini-k3/checkpoints/alignment-vl/best \
      --image /path/to/photo.jpg --prompt "请用中文描述这张图片。"

  # Interactive image Q&A (use ':image /path/to/next.jpg' to switch images, ':clear' to reset)
  python train/chat_vl.py --checkpoint /data/mini-k3/checkpoints/alignment-vl/best \
      --image /path/to/photo.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from alignment_models import config_for_checkpoint, load_causal_model, resolve_checkpoint
from data.tokenizer import K3Tokenizer
from vl_train import generate_vl, load_image_tensor


def main() -> None:
    p = argparse.ArgumentParser(description="Mini Kimi K3 MoonViT-V2 Multimodal CLI")
    p.add_argument("--checkpoint", required=True, help="Path to VL checkpoint dir or model.pt")
    p.add_argument("--tokenizer_model", default="/data/mini-k3/data/tokenizer", help="Path to Kimi-K3 tokenizer dir")
    p.add_argument("--image", required=True, help="Path to local RGB image")
    p.add_argument("--prompt", default=None, help="Optional single-turn question (omit for interactive mode)")
    p.add_argument("--system", default=None, help="Optional system prompt")
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--max_new_tokens", type=int, default=160)
    p.add_argument("--temperature", type=float, default=0.0, help="0.0 for greedy decoding")
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--repetition_penalty", type=float, default=1.08)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    device = torch.device(args.device)
    info = resolve_checkpoint(args.checkpoint)
    cfg = config_for_checkpoint(info)
    tokenizer = K3Tokenizer(args.tokenizer_model)
    model, _, _ = load_causal_model(args.checkpoint, device=device, config=cfg)
    model.eval()

    img_path = Path(args.image)
    px = load_image_tensor(img_path, image_size=args.image_size)
    use_amp = bool(args.amp and device.type == "cuda")

    if args.prompt is not None:
        msgs: List[Dict[str, str]] = []
        if args.system:
            msgs.append({"role": "system", "content": args.system})
        msgs.append({"role": "user", "content": args.prompt})
        reply, toks, eos = generate_vl(
            model, tokenizer, px, msgs,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            use_amp=use_amp,
        )
        print(reply)
        print(f"\n[tokens={len(toks)} eos={eos} image={img_path.name}]", file=sys.stderr)
        return

    print(f"Loaded {info.model_file} on {device} | image={img_path}")
    print("Commands: :image <path> | :clear | :quit")
    history: List[Dict[str, str]] = []
    if args.system:
        history.append({"role": "system", "content": args.system})

    while True:
        try:
            user_text = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text in (":q", ":quit", ":exit"):
            break
        if user_text == ":clear":
            history = [{"role": "system", "content": args.system}] if args.system else []
            print("[history cleared]")
            continue
        if user_text.startswith(":image "):
            img_path = Path(user_text[len(":image "):].strip())
            px = load_image_tensor(img_path, image_size=args.image_size)
            history = [{"role": "system", "content": args.system}] if args.system else []
            print(f"[loaded image: {img_path}]")
            continue

        history.append({"role": "user", "content": user_text})
        reply, toks, eos = generate_vl(
            model, tokenizer, px, history,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            use_amp=use_amp,
        )
        print(f"Mini-K3> {reply}")
        print(f"  [tokens={len(toks)} eos={eos}]")
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
