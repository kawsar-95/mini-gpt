"""export_onnx.py produces a model.onnx that numerically matches the PyTorch checkpoint it came
from -- this is what lets docs/index.html run real inference in a browser via onnxruntime-web
instead of a stub. Needs `onnx`, `onnxruntime` and `onnxscript` (`uv pip install onnx onnxruntime
onnxscript`); skipped entirely if they are not installed, same as running export_onnx.py itself.
"""
import torch

pytest = __import__("pytest")
ort = pytest.importorskip("onnxruntime")

from checkpoint import save_checkpoint
from data import CharTokenizer
from export_onnx import export
from model import GPTConfig, build_model

CORPUS_CHARS = sorted(set("to be or not to be, that is the question.\n"))


def _tiny_checkpoint(tmp_path, kind="gpt"):
    tokenizer = CharTokenizer(CORPUS_CHARS)
    if kind == "gpt":
        cfg = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=2)
        model = build_model("gpt", cfg)
    else:
        cfg = GPTConfig(vocab_size=tokenizer.vocab_size)  # unused fields, just carries vocab_size
        model = build_model("bigram", cfg)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, kind, cfg, tokenizer, step=1)
    return path, model, tokenizer


def test_exported_onnx_matches_pytorch_for_several_sequence_lengths(tmp_path):
    ckpt_path, model, tokenizer = _tiny_checkpoint(tmp_path, kind="gpt")
    onnx_path = export(ckpt_path, tmp_path / "out")
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    model.eval()
    torch.manual_seed(0)
    for T in (1, 4, 8):  # 8 is this test's block_size: the full context window
        idx = torch.randint(0, tokenizer.vocab_size, (1, T), dtype=torch.long)
        with torch.no_grad():
            torch_logits, _ = model(idx)
        onnx_logits = session.run(["logits"], {"idx": idx.numpy()})[0]
        assert torch_logits.shape == onnx_logits.shape
        assert torch.allclose(torch_logits, torch.from_numpy(onnx_logits), atol=1e-3)


def test_exported_onnx_matches_pytorch_for_the_bigram_model(tmp_path):
    ckpt_path, model, tokenizer = _tiny_checkpoint(tmp_path, kind="bigram")
    onnx_path = export(ckpt_path, tmp_path / "out")
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    model.eval()
    idx = torch.randint(0, tokenizer.vocab_size, (1, 5), dtype=torch.long)
    with torch.no_grad():
        torch_logits, _ = model(idx)
    onnx_logits = session.run(["logits"], {"idx": idx.numpy()})[0]
    assert torch.allclose(torch_logits, torch.from_numpy(onnx_logits), atol=1e-3)


def test_export_writes_a_vocab_that_matches_the_checkpoints_tokenizer(tmp_path):
    ckpt_path, model, tokenizer = _tiny_checkpoint(tmp_path, kind="gpt")
    export(ckpt_path, tmp_path / "out")
    import json
    vocab = json.loads((tmp_path / "out" / "vocab.json").read_text())
    assert vocab == tokenizer.chars


def test_export_writes_metadata_the_ui_reads(tmp_path):
    ckpt_path, model, tokenizer = _tiny_checkpoint(tmp_path, kind="gpt")
    export(ckpt_path, tmp_path / "out")
    import json
    meta = json.loads((tmp_path / "out" / "meta.json").read_text())
    assert meta["kind"] == "gpt"
    assert meta["block_size"] == model.block_size
    assert meta["vocab_size"] == tokenizer.vocab_size
    assert meta["step"] == 1
