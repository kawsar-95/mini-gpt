"""Train the bigram baseline or the GPT on a text file (default: Tiny Shakespeare).

    python train.py --preset cpu        small GPT, minutes on a laptop CPU (the default)
    python train.py --preset bigram     the video's baseline, seconds
    python train.py --preset video      the video's exact 10.8M-parameter GPT (wants a GPU)

Any TrainConfig field can be overridden, e.g.  --max-iters 1000 --n-layer 2 --data my_text.txt
"""
import argparse
import time
from dataclasses import dataclass, fields, replace

import torch

from checkpoint import save_checkpoint
from data import download_shakespeare, get_batch, load_dataset
from generate import generate_text
from model import GPTConfig, build_model, pick_device

DEFAULT_DATA = "data/input.txt"


@dataclass
class TrainConfig:
    """The defaults are the hyperparameters at the end of the video."""

    model: str = "gpt"  # "gpt" or "bigram"
    data: str = DEFAULT_DATA  # any UTF-8 text file; the vocabulary is built from it
    out: str = "checkpoints/gpt.pt"
    batch_size: int = 64  # independent sequences processed in parallel
    block_size: int = 256  # context length
    max_iters: int = 5000
    eval_interval: int = 500
    eval_iters: int = 200  # batches averaged into each loss estimate
    learning_rate: float = 3e-4
    n_embd: int = 384
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.2
    seed: int = 1337
    device: str = "auto"  # auto = cuda, then mps, then cpu
    sample_tokens: int = 500  # characters to print after training (command line only)


PRESETS = {
    # video 00:22:11 - the simplest baseline: a lookup table. Trains in seconds.
    "bigram": dict(
        model="bigram", batch_size=32, block_size=8, max_iters=3000, eval_interval=300,
        learning_rate=1e-2,
    ),  # fmt: skip
    # A GPT small enough for a laptop CPU: ~0.2 s/step in a short benchmark on an idle 6-core
    # laptop, but several times slower when other jobs compete for the cores. No dropout:
    # generating the random masks is slow on CPU, and a model this small does not overfit.
    "cpu": dict(
        batch_size=64, block_size=64, max_iters=3000, eval_interval=250, eval_iters=50,
        learning_rate=1e-3, n_embd=128, n_head=4, n_layer=4, dropout=0.0,
    ),  # fmt: skip
    # exactly the model at the end of the video: 10.8M parameters. Wants a GPU.
    "video": {},
}


def parse_config(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--preset", choices=sorted(PRESETS), default="cpu", help="starting point; flags override it"
    )
    for f in fields(TrainConfig):
        parser.add_argument(f"--{f.name.replace('_', '-')}", type=f.type, metavar=f.name.upper())
    args = parser.parse_args(argv)

    overrides = {f.name: getattr(args, f.name) for f in fields(TrainConfig)}
    overrides = {k: v for k, v in overrides.items() if v is not None}
    overrides.setdefault("out", f"checkpoints/{args.preset}.pt")
    return replace(TrainConfig(**PRESETS[args.preset]), **overrides)


@torch.no_grad()
def estimate_loss(model, splits, cfg, device):
    """Average the loss over several batches: one batch is a very noisy measurement."""
    model.eval()  # matters once dropout is in the model
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = get_batch(data, cfg.block_size, cfg.batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def train(cfg, log=print):
    """Train and checkpoint at every evaluation. -> dict(model, tokenizer, history, device)."""
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)

    tokenizer, train_data, val_data = load_dataset(cfg.data)
    splits = {"train": train_data, "val": val_data}
    model_cfg = GPTConfig(
        vocab_size=tokenizer.vocab_size, block_size=cfg.block_size, n_embd=cfg.n_embd,
        n_head=cfg.n_head, n_layer=cfg.n_layer, dropout=cfg.dropout,
    )  # fmt: skip
    model = build_model(cfg.model, model_cfg).to(device)
    log(
        f"{cfg.model}: {model.num_params() / 1e6:.3f}M parameters | "
        f"vocab {tokenizer.vocab_size} | train/val tokens {len(train_data):,}/{len(val_data):,} | "
        f"device {device}"
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)

    history, start = [], time.time()
    for it in range(cfg.max_iters + 1):
        # every once in a while, evaluate the loss on both splits (and save)
        if it % cfg.eval_interval == 0 or it == cfg.max_iters:
            losses = estimate_loss(model, splits, cfg, device)
            history.append({"iter": it, **losses})
            log(
                f"step {it}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
                f"  [{time.time() - start:.0f}s]"
            )
            save_checkpoint(
                cfg.out, model, cfg.model, model_cfg, tokenizer, step=it, val_loss=losses["val"]
            )
        if it == cfg.max_iters:
            break

        xb, yb = get_batch(train_data, cfg.block_size, cfg.batch_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    return {"model": model, "tokenizer": tokenizer, "history": history, "device": device}


def main(argv=None):
    cfg = parse_config(argv)
    if cfg.data == DEFAULT_DATA:
        download_shakespeare(cfg.data)
    result = train(cfg)
    print("\n--- sample ---")
    print(generate_text(result["model"], result["tokenizer"], max_new_tokens=cfg.sample_tokens))
    print(f"\ncheckpoint: {cfg.out}   (sample again: python generate.py {cfg.out})")


if __name__ == "__main__":
    main()
