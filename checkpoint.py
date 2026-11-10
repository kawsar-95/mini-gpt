"""Save and load everything needed to sample from a trained model: weights, config, vocabulary."""
from dataclasses import asdict
from pathlib import Path

import torch

from data import CharTokenizer
from model import GPTConfig, build_model


def save_checkpoint(path, model, kind, config, tokenizer, **meta):
    """Write weights + model config + the character vocabulary (+ any extra `meta`, e.g. step)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": kind,
            "config": asdict(config),
            "chars": tokenizer.chars,
            "model_state": model.state_dict(),
            **meta,
        },
        path,
    )


def load_checkpoint(path, device="cpu"):
    """-> (model in eval mode, tokenizer, info) where info holds kind, config, step, val_loss."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    config = GPTConfig(**ckpt["config"])
    model = build_model(ckpt["kind"], config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    info = {k: v for k, v in ckpt.items() if k not in ("model_state", "chars")}
    return model, CharTokenizer(ckpt["chars"]), info
