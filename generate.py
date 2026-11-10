"""Sample text from a trained checkpoint.

    python generate.py checkpoints/cpu.pt --prompt "ROMEO:" --max-new-tokens 600
    python generate.py checkpoints/cpu.pt --temperature 0.8 --top-k 40 --seed 1
"""
import argparse

import torch

from checkpoint import load_checkpoint
from model import pick_device


def generate_text(model, tokenizer, prompt="", max_new_tokens=500, temperature=1.0, top_k=None):
    """prompt -> prompt + continuation. An empty prompt starts from token 0 (a newline here)."""
    device = next(model.parameters()).device
    ids = tokenizer.encode(prompt) if prompt else [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    was_training = model.training
    model.eval()  # dropout off while sampling
    try:
        out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k)
    finally:
        model.train(was_training)
    return tokenizer.decode(out[0].tolist())


def main(argv=None):
    p = argparse.ArgumentParser(description="Sample text from a trained mini-gpt checkpoint.")
    p.add_argument("checkpoint", help="file written by train.py, e.g. checkpoints/cpu.pt")
    p.add_argument("--prompt", default="", help="text to continue (default: start from a newline)")
    p.add_argument("--max-new-tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=1.0, help="below 1 safer, above 1 wilder")
    p.add_argument("--top-k", type=int, default=None, help="sample only from the k likeliest chars")
    p.add_argument("--seed", type=int, default=None, help="fix it for repeatable text")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    if args.seed is not None:
        torch.manual_seed(args.seed)
    model, tokenizer, _ = load_checkpoint(args.checkpoint, pick_device(args.device))
    print(
        generate_text(
            model, tokenizer, args.prompt, args.max_new_tokens, args.temperature, args.top_k
        )
    )


if __name__ == "__main__":
    main()
