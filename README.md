# mini-gpt

A character-level GPT built from scratch in PyTorch, following Andrej Karpathy's video
[Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY).
Trained on Tiny Shakespeare (all of Shakespeare, ~1 MB) it learns to write Shakespeare-flavoured
text one character at a time.

It has everything the video builds: the bigram baseline, the self-attention "mathematical trick",
multi-head attention, feed-forward blocks, residual connections, LayerNorm, dropout and the full
GPT. It also has the video's build-up as a runnable table (`ladder.py`), nanoGPT's batched heads as
an option, and a test suite. Every line of code carries a comment saying what it adds, with the
video timestamp.

## Quick start

```bash
cd mini-gpt
uv venv --python 3.13 && source .venv/bin/activate     # or: python -m venv .venv
uv pip install torch --index-url https://download.pytorch.org/whl/cpu   # no GPU; plain `torch` for CUDA/macOS
uv pip install numpy pytest

python attention_tricks.py          # the self-attention trick, step by step (instant)
python train.py --preset bigram     # baseline: val loss 4.7 -> 2.5 in ~10 s
python train.py --preset cpu        # small GPT for a laptop CPU: ~8 min, val loss ~1.56
python ladder.py --seeds 1          # the video's build-up, rung by rung, next to its numbers
python generate.py checkpoints/cpu.pt --prompt "ROMEO:" --temperature 0.8 --top-k 40
pytest -q                           # 100 tests, ~9 s quiet, slower while something else trains
```

`train.py` downloads Tiny Shakespeare to `data/input.txt` on first use. A checkpoint (weights,
config and vocabulary) is written at every evaluation, so `generate.py` works on a run in progress.

## UI

`python ui.py` serves a small local web page at `http://127.0.0.1:8000` (`--port` to change it):
pick a checkpoint from a dropdown (every `checkpoints/*.pt`, with its parameter count, step and val
loss), type a prompt, drag the length/temperature/top-k sliders, click Generate. It is a thin
wrapper around `generate_text()` from `generate.py` -- same sampling, same code path as the CLI,
just without typing a command for every attempt. Zero new dependencies: the whole web stack is the
standard library's `http.server`, in keeping with the rest of the repo. It notices when a
checkpoint's file changes (a training run overwriting it at every evaluation) and reloads it, so
you can refresh and watch a model's samples improve while it trains. `--host`, `--port`,
`--checkpoints-dir` and `--device` are the only flags; it binds to `127.0.0.1` only by design,
since there is no authentication.

## Live demo (GitHub Pages)

**Live: <https://kawsar-95.github.io/mini-gpt/>** -- the model runs in your browser (WebAssembly),
so it works on a phone, and nothing you type is sent anywhere.

`ui.py` needs Python and torch, so it cannot run on GitHub Pages (static files only, no server).
`docs/` is a second, independent front end that can: `export_onnx.py` exports a trained
checkpoint's forward pass to ONNX, and `docs/index.html` runs it client-side with
[onnxruntime-web](https://onnxruntime.ai/) (WebAssembly) -- no backend, no data leaves the
browser. Only the forward pass (token+position embeddings through to logits) is exported; the
sampling loop (temperature, top-k, softmax, multinomial) is reimplemented in `docs/index.html`'s
JavaScript, the same formulas as `LanguageModel.generate` in `model.py`.

```bash
uv pip install onnx onnxruntime onnxscript   # only for export_onnx.py; nothing else needs them
python export_onnx.py checkpoints/cpu.pt docs/models/cpu
python -m http.server 8000 --directory docs  # try it locally before trusting it to Pages
```

Three models are checked into `docs/models/`: `cpu` (Shakespeare), `war_and_peace` (EX2's model,
a different vocabulary), `bigram` (the lookup-table baseline, for contrast). Each is a self-
contained `model.onnx` plus `vocab.json` (the character list) and `meta.json` (block_size, step,
val loss, shown in the page). Verified both numerically (`tests/test_export_onnx.py`: ONNX output
matches PyTorch to 1e-3 for every sequence length from 1 to block_size) and by actually driving a
browser through the page.

Publishing it (already done for this repo): push `docs/` to the repo and enable Pages (Settings ->
Pages -> Deploy from a branch -> `main` / `/docs`). Note this requires the repo to be public --
GitHub's free plan does not serve Pages from private repositories. A seed in the page is
reproducible only within that page's own small JavaScript PRNG -- it has no relationship to
PyTorch's RNG, so it will not reproduce `generate.py` or `ui.py`'s output for the same seed.

## Reading the code

Every line has a comment saying what it adds, in the order and words of the video, with the
timestamp where Karpathy says it. The shape letters are his: `B` batch, `T` time (position in a
chunk), `C` channels (`n_embd`), `hs` head size, `V` vocabulary. Start with `Head` in `model.py`
(01:02:00, "the crux of the video").

The comments were added after the code was written and tested, and they changed no code: the syntax
trees before and after are identical once comments and docstrings are ignored. Timestamps and
quotations were checked against the video's auto-generated transcript. A few quotes differ from the
captions only where the captions are wrong ("Brak down" for "bring down") or contain an "uh".

## Where the video's parts live

| Video chapter | Code |
|---|---|
| 00:07:52 reading the data, 00:09:28 tokenizer + train/val split, 00:14:27 batches | `data.py` |
| 00:22:11 bigram model, 00:34:53 training it | `BigramLanguageModel` in `model.py`, `train.py --preset bigram` |
| 00:38:00 port to a script (incl. `estimate_loss`) | `train.py` |
| 00:42:13 to 01:16:56: averaging, matmul, softmax, self-attention, 1/sqrt(head_size) | `attention_tricks.py`, then `Head` in `model.py` |
| 01:19:11 one head in the network, 01:21:59 multi-head, 01:24:25 feed-forward, 01:26:48 residuals, 01:32:51 LayerNorm, 01:37:49 scaling up + dropout | `MultiHeadAttention`, `FeedForward`, `Block`, `GPT` in `model.py`; the same build-up rung by rung in `ladder.py` |
| 01:42:39 encoder vs decoder | comments in `Head.forward` (delete the mask line and you have an encoder block) and the `GPT` docstring |
| 01:46:22 nanoGPT's batched heads | `CausalSelfAttention` in `model.py` (`--batched-heads`) |
| 01:48:53 ChatGPT, GPT-3, pretraining vs finetuning, RLHF | the closing discussion; no code in this repo |

Files: `data.py` (tokenizer, split, batches), `model.py` (all models), `train.py` (training loop and
presets), `generate.py` (sampling CLI), `ui.py` (local web UI around `generate.py`),
`export_onnx.py` + `docs/` (static client-side demo for GitHub Pages), `checkpoint.py` (save/load;
the video never saves a model), `attention_tricks.py` (demo), `ladder.py` (build-up table),
`tests/`.

## Presets

| `--preset` | Model | Parameters | Batch x context | Steps |
|---|---|---|---|---|
| `bigram` | lookup table | 4,225 | 32 x 8 | 3,000 |
| `cpu` (default) | GPT: 4 layers, 4 heads, 128 dims, no dropout | 816,705 | 64 x 64 | 3,000 |
| `video` | GPT: 6 layers, 6 heads, 384 dims, dropout 0.2 | 10,788,929 | 64 x 256 | 5,000 |

`video` is the configuration at the end of the video (the hyperparameters match the `gpt.py` in
Karpathy's `ng-video-lecture` repo). Any setting can be overridden:
`python train.py --preset cpu --max-iters 1000 --n-layer 2`.

Two more flags, both opt-in (off by default, so they change nothing unless used):

- `--resume CHECKPOINT` fine-tunes an existing checkpoint instead of training from scratch (EX3):
  the architecture and vocabulary come from the checkpoint, and `--data`/`--learning-rate`/
  `--max-iters` apply to the continued run. See the EX3 entry under Exercises for a worked example.
- `--warmup-iters N --lr-decay-iters M [--min-lr X]` ramps the learning rate up over `N` steps,
  then cosine-decays it to `X` over the next `M` steps (EX4; see that entry for measured results).

## Results

Measured while building this: AMD Ryzen 5 PRO 7530U (6 cores), no GPU, Python 3.13, PyTorch 2.15 CPU.
The dataset is 1,115,394 characters (65 distinct), split 1,003,854 train / 111,540 val.

**`bigram`**, full run, 9 s: val loss 4.72 to 2.49. The video says "somewhere around 2.5".

**`cpu`**, full run of 3,000 steps: 494 s (8.2 min), 0.817M parameters, machine quiet.

| step | train loss | val loss |
|---|---|---|
| 0 | 4.2177 | 4.2152 |
| 250 | 2.0094 | 2.0709 |
| 500 | 1.6856 | 1.8461 |
| 750 | 1.5598 | 1.7429 |
| 1000 | 1.4989 | 1.6930 |
| 1250 | 1.4562 | 1.6546 |
| 1500 | 1.4208 | 1.6296 |
| 1750 | 1.3928 | 1.6056 |
| 2000 | 1.3703 | 1.5888 |
| 2250 | 1.3630 | 1.5881 |
| 2500 | 1.3558 | 1.5875 |
| 2750 | 1.3372 | 1.5989 |
| 3000 | 1.3175 | 1.5520 |

Each row averages 50 batches, so the val column is noisy: the step-3000 checkpoint re-measured on
500 batches gives val 1.5636 and 1.5683 (two sampling seeds; train 1.3232 and 1.3225). Val is flat
near 1.59 from step 2,000 to 2,750 while train keeps falling, and the train/val gap grows from 0.06
at step 250 to about 0.24 at the end. For scale, the video's 10.8M-parameter model, with 4x the
context, reaches 1.48 on an A100 in about 15 minutes. This one has 13x fewer parameters, so don't
expect that number.

The sample the script prints at the end (500 characters at temperature 1; first lines):

```
CORIOLANUS:
More words,
Paley, good deposed and by brow,
And flouring conquest the noble morning and king:
On &VES OF YORK:
O, my love is gone bend.
```

Speaker labels, line structure and archaic word shapes are learned; meaning is not. There is no
resume: `train.py` starts from scratch.

**`ladder.py`** trains the video's build-up one ingredient at a time (32-dim embeddings, 8
characters of context, batches of 32) with 3 seeds per rung, and prints the loss Karpathy reports
next to mine (mean ± standard deviation over the seeds):

| rung | video chapter | parameters | video val loss | my val loss |
|---|---|---|---|---|
| bigram | 00:22:11 | 4,225 | 2.5 | 2.49 ± 0.00 |
| + one self-attention head | 01:19:11 | 7,553 | 2.4 | 2.41 ± 0.00 |
| + multi-head (4 x 8) | 01:21:59 | 8,609 | 2.28 | 2.28 ± 0.01 |
| + feed-forward | 01:24:25 | 16,961 | 2.24 | 2.19 ± 0.01 |
| 3 blocks, no residuals | 01:26:48 | 41,921 | not stated | 2.27 ± 0.01 |
| + residual connections | 01:26:48 | 41,921 | 2.08 | 2.08 ± 0.01 |
| + LayerNorm | 01:32:51 | 42,369 | 2.06 | 2.07 ± 0.01 |
| GPT from `model.py` (small init) | - | 42,369 | not stated | 2.06 ± 0.00 |

Every rung but one lands within about 0.01 of the video's number. The exception is the
feed-forward rung, 0.05 better than the video's 2.24. Probable cause, not isolated by an
experiment: this `FeedForward` already has the 4x expansion and output projection that the video
only adds later (01:31:49), so it is a bigger layer than the video's at that point. Stacking three
blocks without residuals is worse (2.27) than one block (2.19), the optimisation trouble Karpathy
describes at 01:28:09; residual connections fix it (2.08), as in the video.

**`--batched-heads`** (nanoGPT's all-heads-at-once attention, the video's Exercise 1) does the same
maths with one batched matmul instead of one module per head. A test copies the per-head weights
into the packed layout and checks that both give the same output. I checked that this comparison
has teeth: it fails if the 1/sqrt(head_size) scaling is dropped, the heads are reshaped wrongly, or
the causal mask is removed (each tried by hand in a throwaway script, not kept in the repo). It is
only a little faster on this CPU: 156.6 to 149.9 ms/step on the `cpu` preset (best of 3,
interleaved, machine load about 7) and 9.2 to 8.3 s for one step of the `video` config, roughly
3-10% across my measurements. An earlier version of this README predicted a bigger win from fewer
small matmuls; that was wrong.

**`video`** is now training in the background on this machine (started for this change; `--preset
video --out checkpoints/video.pt`, log in `checkpoints/video-train.log`): one step took 7.6 s on a
quiet machine and up to 14 s under load, so 5,000 steps take roughly 10 to 19 hours (extrapolated
from single steps) -- it is not expected to finish within one working session. Use a GPU
(`pick_device` prefers CUDA, then Apple MPS) for a real run. It was smoke-tested on CPU (builds,
evaluates, checkpoints, samples) before that; the CUDA and MPS paths are untested because this
machine has neither.

## Exercises from the video

- **EX1** One class for all heads, treating heads as a batch dimension: done, as `--batched-heads`
  (see Results for the measured speed-up).
- **EX2** Your own data: `python train.py --data my_text.txt`. The vocabulary is built from the
  file. It needs more than `10 * block_size` characters, since the 10% validation split must be
  longer than one context. Tried on Tolstoy's *War and Peace* (3.2M characters, an English
  translation from Project Gutenberg, 78 distinct characters -- a different vocabulary than
  Shakespeare's 65), `cpu` preset, 500 steps: val loss 4.45 -> 1.67 (`python train.py --preset cpu
  --data data/ex3/war_and_peace.txt`, log in `checkpoints/ex2-train.log`). Same pipeline, same
  code path, different book.
- **EX3** Pretrain on a much larger text, then fine-tune on Shakespeare with a lower learning
  rate. Done via `train.py --resume CHECKPOINT`: it keeps that checkpoint's architecture and
  vocabulary, and continues training on `--data` with (normally lower) `--learning-rate`; the
  fine-tuning text must only use characters already in the checkpoint's vocabulary
  (`examples/ex3_pretrain_on_union_vocab.py` builds that vocabulary as the union of the
  pretraining and fine-tuning texts, so this holds by construction). Measured: a `cpu`-sized GPT
  pretrained on *War and Peace* for 1,000 steps (val loss 4.37 -> 1.49), then fine-tuned on
  Shakespeare for 500 steps at `--learning-rate 1e-4`, reaches val loss 1.69 -- starting from 2.40
  at step 0, already far below the ~4.2 a random model starts at, because the pretrained weights
  already encode English spelling and syntax. The same 500 steps from scratch on Shakespeare (no
  pretraining, `cpu` preset's own `1e-3` learning rate) only reach 1.85. So at equal fine-tuning
  budget, pretraining on an unrelated, 3x larger corpus is worth about 0.16 val loss here.
  Commands and logs: `checkpoints/ex3-pretrain.log`, `checkpoints/ex3-finetune.log`,
  `checkpoints/ex3-scratch-baseline.log`.
- **EX4** Implement one more feature from a transformer paper and see whether val loss improves.
  Done: linear warmup then cosine decay of the learning rate (GPT-3, Brown et al. 2020, section
  2.1; also nanoGPT's default), as `get_lr` in `train.py`, controlled by `--warmup-iters` and
  `--lr-decay-iters` (both 0 by default, which reproduces the video's single constant learning
  rate -- the feature is opt-in and does not change any existing default or test). Measured on
  the `cpu` preset, full 3,000 steps, same seed: `--warmup-iters 100 --lr-decay-iters 2900
  --min-lr 1e-4` reaches val loss 1.5107, against 1.5520 for the constant-lr run already in
  Results above -- about 0.041 better for free. Log: `checkpoints/ex4-with-schedule.log`.

## Tests

`pytest -q` runs 100 tests: ~9 s on a quiet machine, a little over 2 minutes just now with the
`video` preset training in the background and a browser automation session also active --
training/UI/test work all compete for the same CPU cores, so expect it to track whatever else is
running. Breakdown, reconfirmed with `pytest --collect-only`: `test_data` 9, `test_attention_tricks`
7, `test_model` 39, `test_train` 20, `test_ladder` 14, `test_ui` 7, `test_export_onnx` 4 (skipped
if `onnx`/`onnxruntime` are not installed). The model and training tests run against both
attention implementations. They check, among other things:

- the tokenizer round-trips and batch targets are the inputs shifted by one;
- the four attention versions agree (loops = matmul = masked softmax) and self-attention weights are
  causal and sum to 1;
- batched heads compute exactly what separate heads compute;
- **no information leaks from the future**: changing later tokens leaves earlier logits unchanged,
  for a single `Head`, for the whole GPT and for every rung of the ladder;
- there is no communication across the batch dimension;
- an untrained GPT starts at about ln 65, the parameter count matches a closed form, and the `video`
  config has exactly 10,788,929 parameters;
- the video's reported losses improve down the ladder, and the last rung is the real `GPT`;
- training lowers val loss, runs are reproducible per seed, checkpoints restore the same model, and
  the CLIs work.

## Differences from the video's code

- Hyperparameters live in a `GPTConfig` dataclass instead of module globals, so `model.py` imports
  without side effects.
- `forward` always returns logits shaped (batch, time, vocab). The video flattens them to
  (batch*time, vocab) when targets are given.
- `generate` runs under `torch.no_grad()` and takes `temperature` and `top_k`; the video's script has
  neither. The defaults are the video's plain sampling.
- Weights are initialised N(0, 0.02), as in the `gpt.py` of Karpathy's `ng-video-lecture` repo. The
  video's notebook stages use PyTorch's defaults, and so do rungs 1-6 of `ladder.py`.
- The final evaluation happens after the last step, and a checkpoint is written at each evaluation.
- New, not in the video: the `cpu` preset (dropout is off there because generating random masks was
  about a quarter of the step time on CPU in a profile, and a model this small does not overfit),
  `--batched-heads`, `ladder.py`, `checkpoint.py`, `generate.py` and the tests.

## Tips

- If something else is using the CPU (including a training run), sample with
  `OMP_NUM_THREADS=1 python generate.py ...`. With default threads, sampling timed out after 3
  minutes while a training run was using the cores; with one thread it took 22 s.
- A prompt can only contain characters that appear in the training text.
