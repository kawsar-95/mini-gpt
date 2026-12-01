"""EX3 demo helper: pretrain a `cpu`-sized GPT on War and Peace, with a vocabulary that is the
union of War and Peace's and Tiny Shakespeare's characters, so the resulting checkpoint can later
be fine-tuned on Shakespeare via `train.py --resume` without hitting an unseen-character error.

Not part of the library: a one-off script to produce data/ex3/pretrain.pt for the README's EX3
section (python train.py --resume data/ex3/pretrain.pt --data data/input.txt ...).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root

import torch

from checkpoint import save_checkpoint
from data import CharTokenizer, get_batch, split_data
from model import GPTConfig, build_model

ROOT = Path(__file__).resolve().parent.parent
WAP = (ROOT / "data/ex3/war_and_peace.txt").read_text(encoding="utf-8")
SHAKESPEARE = (ROOT / "data/input.txt").read_text(encoding="utf-8")
OUT = ROOT / "checkpoints/ex3_pretrain_wap.pt"
MAX_ITERS, EVAL_INTERVAL, EVAL_ITERS = 1000, 250, 50

chars = sorted(set(WAP) | set(SHAKESPEARE))  # union: makes Shakespeare encodable later
tokenizer = CharTokenizer(chars)
data = torch.tensor(tokenizer.encode(WAP), dtype=torch.long)
train_data, val_data = split_data(data)

cfg = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=64, n_embd=128, n_head=4, n_layer=4, dropout=0.0)
model = build_model("gpt", cfg)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
print(f"pretraining on War and Peace: {model.num_params()/1e6:.3f}M params, vocab {tokenizer.vocab_size}")

start = time.time()
for it in range(MAX_ITERS + 1):
    if it % EVAL_INTERVAL == 0 or it == MAX_ITERS:
        model.eval()
        with torch.no_grad():
            val_losses = []
            for _ in range(EVAL_ITERS):
                x, y = get_batch(val_data, cfg.block_size, 64)
                _, loss = model(x, y)
                val_losses.append(loss.item())
        model.train()
        print(f"step {it}: val loss {sum(val_losses)/len(val_losses):.4f}  [{time.time()-start:.0f}s]")
        save_checkpoint(OUT, model, "gpt", cfg, tokenizer, step=it)
    if it == MAX_ITERS:
        break
    xb, yb = get_batch(train_data, cfg.block_size, 64)
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print(f"done: {OUT}")
