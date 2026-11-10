# mini-gpt

A character-level GPT built from scratch in PyTorch, following Andrej Karpathy's video
[Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY).
Trained on Tiny Shakespeare (all of Shakespeare, ~1 MB) it learns to write Shakespeare-flavoured
text one character at a time.

It has everything the video builds: the bigram baseline, the self-attention "mathematical trick",
multi-head attention, feed-forward blocks, residual connections, LayerNorm, dropout and the full
GPT. It also has a test suite.

## Quick start

```bash
cd mini-gpt
uv venv --python 3.13 && source .venv/bin/activate     # or: python -m venv .venv
uv pip install torch --index-url https://download.pytorch.org/whl/cpu   # no GPU; plain `torch` for CUDA/macOS
uv pip install numpy pytest

python attention_tricks.py          # the self-attention trick, step by step (instant)
python train.py --preset bigram     # baseline: val loss 4.7 -> 2.5 in ~10 s
python train.py --preset cpu        # small GPT for a laptop CPU (see Results for timing)
python generate.py checkpoints/cpu.pt --prompt "ROMEO:" --temperature 0.8 --top-k 40
pytest -q                           # 47 tests
```

`train.py` downloads Tiny Shakespeare to `data/input.txt` on first use. A checkpoint (weights,
config and vocabulary) is written at every evaluation, so `generate.py` works on a run in progress.

## Where the video's parts live

| Video chapter | Code |
|---|---|
| 00:07:52 reading the data, 00:09:28 tokenizer + train/val split, 00:14:27 batches | `data.py` |
| 00:22:11 bigram model, 00:34:53 training it | `BigramLanguageModel` in `model.py`, `train.py --preset bigram` |
| 00:38:00 port to a script (incl. `estimate_loss`) | `train.py` |
| 00:42:13 to 01:16:56: averaging, matmul, softmax, self-attention, 1/sqrt(head_size) | `attention_tricks.py`, then `Head` in `model.py` |
| 01:21:59 multi-head, 01:24:25 feed-forward, 01:26:48 residuals, 01:32:51 LayerNorm, 01:37:49 scaling up + dropout | `MultiHeadAttention`, `FeedForward`, `Block`, `GPT` in `model.py` |
| 01:46:22 nanoGPT's batched heads | not included: it is Exercise 1 below |

Files: `data.py` (tokenizer, split, batches), `model.py` (all models), `train.py` (training loop and
presets), `generate.py` (sampling CLI), `checkpoint.py` (save/load), `attention_tricks.py` (demo).

## Presets

| `--preset` | Model | Parameters | Batch x context | Steps |
|---|---|---|---|---|
| `bigram` | lookup table | 4,225 | 32 x 8 | 3,000 |
| `cpu` (default) | GPT: 4 layers, 4 heads, 128 dims, no dropout | 816,705 | 64 x 64 | 3,000 |
| `video` | GPT: 6 layers, 6 heads, 384 dims, dropout 0.2 | 10,788,929 | 64 x 256 | 5,000 |

`video` is the configuration at the end of the video. Any setting can be overridden:
`python train.py --preset cpu --max-iters 1000 --n-layer 2`.

## Results

Measured while building this: AMD Ryzen 5 PRO 7530U (6 cores), no GPU, Python 3.13, PyTorch 2.15 CPU.
The dataset is 1,115,394 characters (65 distinct), split 1,003,854 train / 111,540 val.

**`bigram`**, full run, 9 s: val loss 4.72 to 2.49. The video says "about 2.5".

**`cpu`**, stopped at step 1,500 of 3,000. The machine was saturated by unrelated jobs (load average
about 30), which slowed steps from ~0.4 s to over 2 s, so I stopped it. The loss was still falling:

| step | train loss | val loss |
|---|---|---|
| 0 | 4.218 | 4.215 |
| 250 | 2.009 | 2.071 |
| 500 | 1.686 | 1.846 |
| 1000 | 1.499 | 1.693 |
| 1500 | 1.421 | 1.630 |

An untrained model scores about ln 65 = 4.17, as it should. Sample from that checkpoint
(`--prompt "ROMEO:" --temperature 0.8 --top-k 40 --seed 1`):

```
ROMEO:
A poli is the first of she with shall for him the earleets!
At me put with her gain acquity, and my affect
By acconsertain: and I sight at house is, as I
as your mellience of compasss.

First Tybaltant:
Good at lever great them by me: therefore, let's Lady toars
```

Speaker labels, line structure and archaic word shapes are learned; meaning is not. The full 3,000
steps have not been run to completion. A short benchmark on this CPU gave ~0.2 s/step, so expect
very roughly 10 to 15 minutes on an idle laptop (an extrapolation, not a measured full run). There
is no resume: `train.py` starts from scratch.

**`video`** was not trained: one measured step took ~14 s here, so 5,000 steps is ~19 hours. Use a
GPU (`pick_device` prefers CUDA, then Apple MPS). It was smoke-tested on CPU (builds, evaluates,
checkpoints, samples). The CUDA and MPS paths are untested because this machine has neither.

## Exercises from the video

- **EX1** One class for all heads, treating heads as a batch dimension (nanoGPT does this). It should
  also speed up CPU training: a profile of one training step of this architecture (dropout on)
  showed ~170 small `mm` calls, mostly the per-head projections, taking about a third of the step.
- **EX2** Your own data: `python train.py --data my_text.txt`. The vocabulary is built from the file.
  It needs more than `10 * block_size` characters, since the 10% validation split must be longer
  than one context.
- **EX3** Pretrain on a much larger text, then fine-tune on Shakespeare with a lower learning rate.
- **EX4** Implement one more feature from a transformer paper and see whether val loss improves.

## Tests

`pytest -q` runs 47 tests (about 30 s). They check, among other things:

- the tokenizer round-trips and batch targets are the inputs shifted by one;
- the four attention versions agree (loops = matmul = masked softmax) and self-attention weights are
  causal and sum to 1;
- **no information leaks from the future**: changing later tokens leaves earlier logits unchanged,
  for a single `Head` and for the whole GPT;
- an untrained GPT starts at about ln 65, the parameter count matches a closed form, and the `video`
  config has exactly 10,788,929 parameters;
- training lowers val loss, runs are reproducible per seed, checkpoints restore the same model, and
  the CLIs work.

## Differences from the video's code

- Hyperparameters live in a `GPTConfig` dataclass instead of module globals, so `model.py` imports
  without side effects.
- `forward` always returns logits shaped (batch, time, vocab). The video flattens them to
  (batch*time, vocab) when targets are given.
- `generate` runs under `torch.no_grad()` and takes `temperature` and `top_k`. The defaults are the
  video's plain sampling.
- Weights are initialised N(0, 0.02) instead of PyTorch's defaults, so an untrained model starts
  near the uniform-guess loss.
- The final evaluation happens after the last step, and a checkpoint is written at each evaluation.
- The `cpu` preset is new. Dropout is off there because generating random masks was about a quarter
  of the step time on CPU in a profile, and a model this small does not overfit.

## Tips

- If something else is using the CPU (including a training run), sample with
  `OMP_NUM_THREADS=1 python generate.py ...`. With default threads, sampling timed out after 3
  minutes while a training run was using the cores; with one thread it took 22 s.
- A prompt can only contain characters that appear in the training text.
