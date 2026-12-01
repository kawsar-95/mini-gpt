"""Train the bigram baseline or the GPT on a text file (default: Tiny Shakespeare).

    python train.py --preset cpu        small GPT, minutes on a laptop CPU (the default)
    python train.py --preset bigram     the video's baseline, seconds
    python train.py --preset video      the video's exact 10.8M-parameter GPT (wants a GPU)

Any TrainConfig field can be overridden, e.g.  --max-iters 1000 --n-layer 2 --data my_text.txt

Video chapters: "training the bigram model" (00:34:53) and "port our code to a script"
(00:38:00). Every line says what it adds.
"""
import argparse  # reads the command-line flags
import math  # cos() for the learning-rate schedule (EX4)
import time  # elapsed seconds, shown in the log
from dataclasses import dataclass, fields, replace  # config container, and helpers to edit it
from pathlib import Path  # reading a fine-tuning text file directly

import torch  # the optimizer, no_grad and seeding

from checkpoint import save_checkpoint  # writes weights + config + vocabulary to disk
from data import CharTokenizer, download_shakespeare, get_batch, load_dataset, split_data
from generate import generate_text  # samples text from the trained model at the end
from model import GPTConfig, build_model, pick_device  # the models and the device chooser

DEFAULT_DATA = "data/input.txt"  # where Tiny Shakespeare gets downloaded to


@dataclass
class TrainConfig:
    """The defaults are the hyperparameters at the end of the video."""

    model: str = "gpt"  # "gpt" or "bigram"
    data: str = DEFAULT_DATA  # any UTF-8 text file; the vocabulary is built from it
    out: str = "checkpoints/gpt.pt"  # where the checkpoint is written
    batch_size: int = 64  # B: independent sequences processed in parallel (01:39:38)
    block_size: int = 256  # T: context length, 256 characters to predict the 257th (01:39:46)
    max_iters: int = 5000  # how many optimisation steps to take
    eval_interval: int = 500  # measure train/val loss every this many steps
    eval_iters: int = 200  # batches averaged into each loss estimate
    learning_rate: float = 3e-4  # lowered because the network is bigger now (01:39:54)
    n_embd: int = 384  # C: channels per token
    n_head: int = 6  # attention heads per block (384 / 6 = 64 channels each)
    n_layer: int = 6  # Transformer blocks stacked
    dropout: float = 0.2  # 20% of activations dropped each forward/backward pass (01:40:13)
    batched_heads: bool = False  # all attention heads in one batched matmul: same maths, faster
    seed: int = 1337  # the video's random seed, so every run is reproducible
    device: str = "auto"  # auto = cuda, then mps, then cpu
    sample_tokens: int = 500  # characters to print after training (command line only)
    resume: str = ""  # EX3: path to a checkpoint to fine-tune instead of training from scratch.
    # Its model architecture and vocabulary are kept as-is; only the data, iters and learning
    # rate (normally lowered) change. "" trains a fresh model, as before.
    warmup_iters: int = 0  # EX4: steps of linear warmup, 0 -> none (the video's constant lr)
    lr_decay_iters: int = 0  # EX4: steps of cosine decay to min_lr after warmup, 0 -> none
    min_lr: float = 0.0  # EX4: the floor the cosine decay settles at


PRESETS = {
    # video 00:22:11: the simplest baseline, a lookup table. Chunks of 8 characters in batches of
    # 32 (00:35:36 - 00:35:44), and a high learning rate: "for very very small networks like is
    # the case here you can get away with much much higher learning rates" (00:35:16).
    "bigram": dict(
        model="bigram", batch_size=32, block_size=8, max_iters=3000, eval_interval=300,
        learning_rate=1e-2,
    ),  # fmt: skip
    # A GPT small enough for a laptop CPU: about 0.13 s/step in a benchmark and 8 minutes for
    # all 3000 steps (evaluations included) on an idle 6-core laptop, but 2-10x slower when other
    # jobs compete for the cores. No dropout: generating the random masks is slow on CPU, and a
    # model this small does not overfit. The video itself says to scale down on a CPU:
    # "you'll have to bring down the number of layers and the embedding dimension" (01:41:03).
    "cpu": dict(
        batch_size=64, block_size=64, max_iters=3000, eval_interval=250, eval_iters=50,
        learning_rate=1e-3, n_embd=128, n_head=4, n_layer=4, dropout=0.0,
    ),  # fmt: skip
    # Exactly the model at the end of the video: 10.8M parameters. It trained "about 15 minutes
    # on my A100 GPU" to a validation loss of 1.48 (01:40:31 - 01:40:49). Here, on a laptop CPU,
    # one step takes about 7.5 s, so 5000 steps would take about 10 hours: wants a GPU.
    "video": {},
}


def parse_config(argv=None):
    # argv=None makes argparse read sys.argv, which is what happens on the command line
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )  # RawDescription keeps the usage examples in the docstring laid out as written
    parser.add_argument(
        "--preset", choices=sorted(PRESETS), default="cpu", help="starting point; flags override it"
    )
    for f in fields(TrainConfig):  # one command-line flag per TrainConfig field
        flag = f"--{f.name.replace('_', '-')}"  # max_iters -> --max-iters
        if f.type is bool:  # --batched-heads / --no-batched-heads
            parser.add_argument(flag, action=argparse.BooleanOptionalAction)
        else:
            # type=int/float/str parses what the user typed; unset flags stay None
            parser.add_argument(flag, type=f.type, metavar=f.name.upper())
    args = parser.parse_args(argv)  # parse and validate what the user typed

    # keep only the flags the user actually gave (the others are still None) ...
    overrides = {f.name: getattr(args, f.name) for f in fields(TrainConfig)}
    overrides = {k: v for k, v in overrides.items() if v is not None}
    overrides.setdefault("out", f"checkpoints/{args.preset}.pt")  # one checkpoint per preset
    # ... and lay them over the chosen preset, which is itself laid over the video's defaults
    return replace(TrainConfig(**PRESETS[args.preset]), **overrides)


@torch.no_grad()  # nothing in here gets backward(), so PyTorch need not keep intermediate values
def estimate_loss(model, splits, block_size, cfg, device):
    """Average the loss over several batches: one batch is a very noisy measurement."""
    # The loss of a single batch is very noisy: every batch is more or less lucky. So average it
    # over eval_iters batches, for both splits (video 00:39:50).
    model.eval()  # evaluation mode (00:40:35): dropout off. Matters once the model has dropout
    out = {}  # split name -> average loss
    for name, data in splits.items():  # "train" and "val"
        losses = torch.zeros(cfg.eval_iters)  # one slot per evaluated batch
        for k in range(cfg.eval_iters):
            x, y = get_batch(data, block_size, cfg.batch_size, device)  # a random batch
            _, loss = model(x, y)  # forward pass only
            losses[k] = loss.item()  # .item(): a one-number tensor -> a Python float
        out[name] = losses.mean().item()  # the average over the batches
    model.train()  # back to training mode: dropout on again
    return out


def get_lr(it, cfg):
    """EX4: linear warmup then cosine decay to min_lr, as in GPT-3 (Brown et al. 2020, sec 2.1)

    and nanoGPT. Both knobs default to 0, which disables them and reproduces the video's single
    constant learning rate; set --warmup-iters and/or --lr-decay-iters to turn it on.
    """
    if cfg.warmup_iters > 0 and it < cfg.warmup_iters:  # ramp 0 -> learning_rate linearly
        return cfg.learning_rate * (it + 1) / cfg.warmup_iters
    if cfg.lr_decay_iters <= 0 or it >= cfg.warmup_iters + cfg.lr_decay_iters:  # decay is over
        return cfg.min_lr if cfg.lr_decay_iters > 0 else cfg.learning_rate
    # cosine from learning_rate down to min_lr over lr_decay_iters steps (0 -> pi radians)
    progress = (it - cfg.warmup_iters) / cfg.lr_decay_iters
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))  # 1 -> 0
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


def train(cfg, log=print):
    """Train and checkpoint at every evaluation. -> dict(model, tokenizer, history, device).

    cfg.resume (EX3, "pretrain on a much larger text, then fine-tune on Shakespeare with a lower
    learning rate"): if set, the model architecture and vocabulary come from that checkpoint
    instead of from cfg, and training continues on cfg.data from the saved weights. The text in
    cfg.data must only use characters already in the checkpoint's vocabulary.
    """
    torch.manual_seed(cfg.seed)  # fix the random numbers: same init, same batches, same result
    device = pick_device(cfg.device)  # cuda, mps or cpu

    if cfg.resume:  # EX3: fine-tune an existing checkpoint instead of starting from scratch
        ckpt = torch.load(cfg.resume, map_location="cpu", weights_only=True)
        tokenizer = CharTokenizer(ckpt["chars"])  # the vocabulary the checkpoint was trained with
        model_cfg = GPTConfig(**ckpt["config"])  # its architecture, not cfg's -- shapes must match
        text = Path(cfg.data).read_text(encoding="utf-8")  # the fine-tuning text, read directly
        data = torch.tensor(tokenizer.encode(text), dtype=torch.long)  # same vocab as the ckpt
        train_data, val_data = split_data(data)
        model = build_model(ckpt["kind"], model_cfg).to(device)
        model.load_state_dict(ckpt["model_state"])  # start from the pretrained weights
        cfg = replace(cfg, model=ckpt["kind"])  # keep the checkpoint written with the right kind
    else:
        tokenizer, train_data, val_data = load_dataset(cfg.data)  # text -> ints -> 90/10 split
        model_cfg = GPTConfig(  # the model's hyperparameters, plus the vocabulary size we found
            vocab_size=tokenizer.vocab_size, block_size=cfg.block_size, n_embd=cfg.n_embd,
            n_head=cfg.n_head, n_layer=cfg.n_layer, dropout=cfg.dropout,
            batched_heads=cfg.batched_heads,
        )  # fmt: skip
        model = build_model(cfg.model, model_cfg).to(device)  # build it, move to the GPU if any
    block_size = model_cfg.block_size  # the model's own context length, not cfg's (may differ
    # when resuming: the fine-tuning run can use a different cfg.block_size than the pretrained
    # model, so the model's own setting is what get_batch and estimate_loss must use)
    splits = {"train": train_data, "val": val_data}  # named, so estimate_loss can loop over them
    log(  # a one-line summary of what is about to train
        f"{cfg.model}: {model.num_params() / 1e6:.3f}M parameters | "
        f"vocab {tokenizer.vocab_size} | train/val tokens {len(train_data):,}/{len(val_data):,} | "
        f"device {device}" + (f" | resumed from {cfg.resume}" if cfg.resume else "")
    )
    # AdamW, "a much more advanced and popular optimizer" (00:35:05). "typical good setting for
    # the learning rate is roughly 3e-4, but for very very small networks like is the case
    # here you can get away with much much higher learning rates" (00:35:16 - 00:35:28)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)

    history, start = [], time.time()  # the losses over time, and the clock
    for it in range(cfg.max_iters + 1):  # the +1 gives one more evaluation after the last step
        lr = get_lr(it, cfg)  # EX4: constant cfg.learning_rate unless warmup/decay is configured
        for group in optimizer.param_groups:
            group["lr"] = lr
        # every once in a while, evaluate the loss on both splits (and save)
        if it % cfg.eval_interval == 0 or it == cfg.max_iters:
            losses = estimate_loss(model, splits, block_size, cfg, device)  # {"train", "val"}
            history.append({"iter": it, "lr": lr, **losses})  # remember it for the caller
            log(
                f"step {it}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
                f", lr {lr:.2e}  [{time.time() - start:.0f}s]"
            )
            save_checkpoint(  # so an interrupted run can still be sampled from
                cfg.out, model, cfg.model, model_cfg, tokenizer, step=it, val_loss=losses["val"]
            )
        if it == cfg.max_iters:  # that last pass only evaluated: no training step after it
            break

        # The typical training loop (video 00:35:33 - 00:36:00):
        xb, yb = get_batch(train_data, block_size, cfg.batch_size, device)  # sample a batch
        _, loss = model(xb, yb)  # forward pass: logits and the loss
        optimizer.zero_grad(set_to_none=True)  # zero the old gradients first (00:35:51)
        loss.backward()  # backpropagation: the gradient of the loss for every parameter
        optimizer.step()  # AdamW uses those gradients to update the parameters

    return {"model": model, "tokenizer": tokenizer, "history": history, "device": device}


def main(argv=None):
    cfg = parse_config(argv)  # preset + command-line flags -> one TrainConfig
    if cfg.data == DEFAULT_DATA:  # only fetch the dataset for the default path
        download_shakespeare(cfg.data)
    result = train(cfg)  # the whole training run
    # the video ends the script the same way: generate from the trained model and print it
    print("\n--- sample ---")
    print(generate_text(result["model"], result["tokenizer"], max_new_tokens=cfg.sample_tokens))
    print(f"\ncheckpoint: {cfg.out}   (sample again: python generate.py {cfg.out})")


if __name__ == "__main__":
    main()
