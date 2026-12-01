"""The video's build-up, one ingredient at a time, with the validation loss Karpathy reports
next to the one this code gets.

    python ladder.py              all rungs, 3 seeds each (24 short training runs)
    python ladder.py --seeds 1    one seed per rung

Every rung trains the same tiny setup from the video's notebook: 32-dim embeddings, 8 characters
of context, batches of 32, AdamW. Each rung adds one ingredient to the rung before it. Rungs 1-6
use PyTorch's default initialisation like the video's own stages; the last rung is the `GPT` of
model.py, which starts from small N(0, 0.02) weights instead.

Two of the video's stages were simpler than the building blocks used here: model.py's
MultiHeadAttention always has its output projection and its FeedForward always has the 4x
expansion plus projection, which the video adds a little later (around the residual connections).
Every line says what it adds.
"""
import argparse  # reads the command-line flags
import statistics  # mean and standard deviation over seeds
from dataclasses import dataclass  # a tidy description of each rung

import torch  # seeding, the optimizer
import torch.nn as nn  # Module, Embedding, Linear, LayerNorm, Identity

from data import download_shakespeare, get_batch, load_dataset  # the data pipeline
from model import (  # the building blocks that model.py defines
    GPT,
    BigramLanguageModel,
    FeedForward,
    GPTConfig,
    Head,
    LanguageModel,
    MultiHeadAttention,
    cross_entropy,
)
from train import DEFAULT_DATA, TrainConfig, estimate_loss  # reuse the loss measurement

# The video's notebook setup: 8 characters of context (01:39:43 "previously it was just eight"),
# 32 chunks per batch (00:35:41) and 32 channels per token ("currently 32 dimensional",
# 01:02:26).
BLOCK_SIZE, BATCH_SIZE, N_EMBD = 8, 32, 32


@dataclass(frozen=True)  # frozen: a rung's definition never changes after it is created
class Stage:
    name: str  # label in the results table
    chapter: str  # where the video introduces it
    video_val: float | None  # validation loss Karpathy reports for this rung (None: none given)
    kind: str = "transformer"  # "bigram", "transformer" (built from model.py's pieces) or "gpt"
    n_heads: int = 1  # attention heads per block
    ffn: bool = False  # feed-forward layer after the attention?
    n_blocks: int = 1  # how many blocks are stacked
    residual: bool = False  # x + f(x) skip connections?
    layernorm: bool = False  # LayerNorm before each sub-layer and at the end?
    lr: float = 1e-3  # learning rate
    steps: int = 5000  # optimisation steps


STAGES = (
    # The lookup-table baseline. The video reports "somewhere around 2.5" (00:41:59). A tiny
    # model tolerates a high learning rate of 1e-2.
    Stage("bigram", "00:22:11", 2.5, kind="bigram", lr=1e-2, steps=3000),
    # One self-attention head as wide as the embedding. The learning rate is lowered because
    # "the self attention can't tolerate very very high learning rates" (01:21:27) and the
    # iterations are raised; "previously we were only able to get to up to 2.5 and now we are
    # down to 2.4" (01:21:37).
    Stage("+ one self-attention head", "01:19:11", 2.4),
    # Four heads of 8 channels that concatenate back to 32: 2.28 (01:23:53).
    Stage("+ multi-head (4 x 8)", "01:21:59", 2.28, n_heads=4),
    # Add the per-token feed-forward layer (computation after communication): 2.24 (01:26:23).
    Stage("+ feed-forward", "01:24:25", 2.24, n_heads=4, ffn=True),
    # Stack three blocks: "we're starting to actually get like a pretty deep neural net and
    # deep neural nets suffer from optimization issues" (01:28:09). The video gives no number
    # for this step.
    Stage("3 blocks, no residuals", "01:26:48", None, n_heads=4, ffn=True, n_blocks=3),
    # Add the residual connections, the first of the two optimisations that help depth: 2.08
    # (01:32:24).
    Stage(
        "+ residual connections", "01:26:48", 2.08,
        n_heads=4, ffn=True, n_blocks=3, residual=True,
    ),  # fmt: skip
    # Add LayerNorm, the second one: "a slight improvement", 2.06 (01:37:09).
    Stage(
        "+ LayerNorm", "01:32:51", 2.06,
        n_heads=4, ffn=True, n_blocks=3, residual=True, layernorm=True,
    ),  # fmt: skip
    # The same architecture as the `GPT` class that model.py ships (with its small init).
    Stage(
        "GPT from model.py (small init)", "-", None, kind="gpt",
        n_heads=4, ffn=True, n_blocks=3, residual=True, layernorm=True,
    ),  # fmt: skip
)


class StageBlock(nn.Module):
    """A transformer block with every extra ingredient optional.

    Attribute names match model.Block, so with everything switched on its weights load straight
    into a GPT.
    """

    def __init__(self, config, n_heads, ffn, residual, layernorm):
        super().__init__()
        C = config.n_embd  # channels per token
        if n_heads == 1:
            self.sa = Head(config, C)  # one head as wide as the embedding (01:19:11)
        else:
            self.sa = MultiHeadAttention(config, n_heads, C // n_heads)  # several narrow heads
        self.ffwd = FeedForward(config) if ffn else None  # the computation step, if switched on
        # LayerNorm if switched on; otherwise Identity, which passes x through and has no weights
        self.ln1 = nn.LayerNorm(C) if layernorm else nn.Identity()
        self.ln2 = nn.LayerNorm(C) if layernorm and ffn else nn.Identity()
        self.residual = residual  # remember whether to add the skip connection

    def forward(self, x):
        x = self._combine(x, self.sa(self.ln1(x)))  # communicate (with or without the skip)
        if self.ffwd is not None:
            x = self._combine(x, self.ffwd(self.ln2(x)))  # compute (with or without the skip)
        return x

    def _combine(self, x, update):
        return x + update if self.residual else update  # x + f(x) is the residual connection


class StageLM(LanguageModel):
    """Token + position embeddings, some blocks, an optional final LayerNorm, then logits."""

    def __init__(self, config, stage):
        super().__init__()
        C = config.n_embd  # channels per token
        self.block_size = config.block_size  # the longest context this model can read
        self.token_embedding_table = nn.Embedding(config.vocab_size, C)  # what a token is
        self.position_embedding_table = nn.Embedding(config.block_size, C)  # where a token is
        self.blocks = nn.Sequential(*[  # the stack of blocks, one after another
            StageBlock(config, stage.n_heads, stage.ffn, stage.residual, stage.layernorm)
            for _ in range(stage.n_blocks)
        ])  # fmt: skip
        self.ln_f = nn.LayerNorm(C) if stage.layernorm else nn.Identity()  # final LayerNorm
        self.lm_head = nn.Linear(C, config.vocab_size)  # C channels -> a score per character

    def forward(self, idx, targets=None):
        B, T = idx.shape  # batch and time
        pos = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T, C)
        x = self.token_embedding_table(idx) + pos  # (B, T, C): what it is plus where it is
        logits = self.lm_head(self.ln_f(self.blocks(x)))  # (B, T, V)
        return logits, cross_entropy(logits, targets)


def build_stage(stage, vocab_size):
    """An untrained model for this rung of the ladder."""
    if stage.kind == "bigram":  # the lookup table needs only the vocabulary size
        return BigramLanguageModel(vocab_size)
    config = GPTConfig(  # the tiny setup of the video's notebook
        vocab_size=vocab_size, block_size=BLOCK_SIZE, n_embd=N_EMBD, n_head=stage.n_heads,
        n_layer=stage.n_blocks, dropout=0.0,
    )  # fmt: skip
    return GPT(config) if stage.kind == "gpt" else StageLM(config, stage)


def run_ladder(data_path, seeds=(1337, 1338, 1339), steps=None, eval_iters=200, log=print):
    """Train every rung once per seed. -> one dict per rung with the final val loss of each seed."""
    tokenizer, train_data, val_data = load_dataset(data_path)  # same data pipeline as train.py
    splits = {"train": train_data, "val": val_data}  # named, so estimate_loss can loop over them
    cfg = TrainConfig(batch_size=BATCH_SIZE, block_size=BLOCK_SIZE, eval_iters=eval_iters)
    rows = []  # one result row per rung
    for stage in STAGES:
        vals = []  # the final validation loss of each seed
        for seed in seeds:  # several seeds, because one run is noisy
            torch.manual_seed(seed)  # same seed -> same init and same batches
            model = build_stage(stage, tokenizer.vocab_size)  # a fresh, untrained model
            optimizer = torch.optim.AdamW(model.parameters(), lr=stage.lr)
            for _ in range(steps or stage.steps):  # the same training loop as train.py
                xb, yb = get_batch(train_data, BLOCK_SIZE, BATCH_SIZE)  # sample a batch
                _, loss = model(xb, yb)  # forward pass
                optimizer.zero_grad(set_to_none=True)  # clear the old gradients
                loss.backward()  # backpropagation
                optimizer.step()  # update the parameters
            # one careful measurement at the end: the loss averaged over many batches
            vals.append(estimate_loss(model, splits, cfg.block_size, cfg, "cpu")["val"])
            log(f"{stage.name:<34} seed {seed}: val loss {vals[-1]:.4f}")
        rows.append({
            "name": stage.name, "chapter": stage.chapter, "params": model.num_params(),
            "video_val": stage.video_val, "vals": vals,
        })  # fmt: skip
    return rows


def format_table(rows):
    """Markdown table: the video's number next to mine (mean and std over seeds)."""
    lines = [  # header row and the separator row of a Markdown table
        "| rung | video chapter | parameters | video val loss | my val loss |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        video = "not stated" if r["video_val"] is None else f"{r['video_val']:g}"  # 2.5, 2.28, ...
        mean = statistics.mean(r["vals"])  # average over the seeds
        mine = f"{mean:.2f}"
        if len(r["vals"]) > 1:  # a spread only makes sense with more than one seed
            mine += f" ± {statistics.stdev(r['vals']):.2f}"
        lines.append(f"| {r['name']} | {r['chapter']} | {r['params']:,} | {video} | {mine} |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data", default=DEFAULT_DATA)  # any text file; default Tiny Shakespeare
    p.add_argument("--seeds", type=int, default=3, help="independent runs per rung")
    p.add_argument("--steps", type=int, default=None, help="override every rung's step count")
    args = p.parse_args(argv)  # parse and validate what the user typed

    if args.data == DEFAULT_DATA:  # only fetch the dataset for the default path
        download_shakespeare(args.data)
    seeds = tuple(1337 + i for i in range(args.seeds))  # 1337 is the video's seed
    rows = run_ladder(args.data, seeds=seeds, steps=args.steps)  # train every rung
    print("\n" + format_table(rows))  # the comparison table
    print(
        "\nNot run here: the video's scaled-up model (6 layers, 384 dims, 256 characters of"
        "\ncontext, dropout 0.2; about 15 minutes on an A100) reaches 1.48."
        "\nSee `train.py --preset video`."
    )


if __name__ == "__main__":
    main()
