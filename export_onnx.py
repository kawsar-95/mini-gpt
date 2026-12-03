"""Export a trained checkpoint to ONNX + a vocabulary/metadata JSON, for client-side inference in
a browser (docs/index.html, via onnxruntime-web) -- so the model can run on GitHub Pages, which
serves static files only and cannot run train.py's or generate.py's Python.

Not from the video. Needs `onnx` and `onnxruntime` (`uv pip install onnx onnxruntime` / `pip
install onnx onnxruntime`); running a checkpoint normally (generate.py, ui.py) needs neither, so
they are not in requirements.txt.

Only the forward pass is exported (token+position embeddings -> blocks -> lm_head -> logits for
every position); the sampling loop (temperature, top-k, softmax, multinomial) is reimplemented in
JavaScript in docs/index.html, the same formulas as LanguageModel.generate in model.py, since
there is no reason to ship a tensor-graph compiler for ~80 numbers of arithmetic.

    python export_onnx.py checkpoints/cpu.pt docs/models/cpu
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from checkpoint import load_checkpoint

OPSET = 17  # supported by both torch.onnx.export and onnxruntime-web's wasm backend


class _LogitsOnly(nn.Module):
    """model(idx) -> (logits, loss); ONNX export wants a single tensor output, not that tuple
    (loss is None here anyway, since we never pass targets)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, idx):
        logits, _ = self.model(idx)
        return logits


def export(checkpoint_path, out_dir):
    """Write out_dir/{model.onnx, vocab.json, meta.json}. -> the onnx path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer, info = load_checkpoint(checkpoint_path, device="cpu")
    wrapped = _LogitsOnly(model).eval()

    block_size = model.block_size
    # A short example input is enough to trace the graph; dynamic_axes below is what lets the
    # exported model actually accept any T from 1 to block_size at inference time, not just this
    # example's length.
    example = torch.randint(0, tokenizer.vocab_size, (1, min(8, block_size)), dtype=torch.long)
    onnx_path = out_dir / "model.onnx"
    torch.onnx.export(
        wrapped, (example,), str(onnx_path),
        input_names=["idx"], output_names=["logits"],
        # dynamic_axes (the older, simpler API) works and is verified numerically correct against
        # PyTorch for every sequence length 1..block_size (tests/test_export_onnx.py); torch 2.15
        # warns that the newer dynamo exporter prefers `dynamic_shapes` instead and may deprecate
        # this conversion, but as of this version it is not required for a model this simple.
        dynamic_axes={"idx": {1: "T"}, "logits": {1: "T"}},
        opset_version=OPSET,
        external_data=False,  # one self-contained file: simplest to fetch() from a browser, and
        # these models are a few MB at most, nowhere near the 2GB protobuf limit external data
        # exists to work around
    )

    (out_dir / "vocab.json").write_text(json.dumps(tokenizer.chars))
    (out_dir / "meta.json").write_text(json.dumps({
        "kind": info["kind"], "block_size": block_size, "vocab_size": tokenizer.vocab_size,
        "step": info.get("step"), "val_loss": info.get("val_loss"),
        "source_checkpoint": str(checkpoint_path),
    }, indent=2))  # fmt: skip
    print(f"wrote {onnx_path}, {out_dir / 'vocab.json'}, {out_dir / 'meta.json'}")
    return onnx_path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", help="file written by train.py, e.g. checkpoints/cpu.pt")
    p.add_argument("out_dir", help="e.g. docs/models/cpu")
    args = p.parse_args(argv)
    export(args.checkpoint, args.out_dir)


if __name__ == "__main__":
    main()
