"""Save and load everything needed to sample from a trained model: weights, config, vocabulary.

Not in the video: Karpathy trains and samples in one notebook session and never writes the
model to disk. This file exists so a run you waited for can be sampled from again later.
Every line says what it adds.
"""
from dataclasses import asdict  # config dataclass -> plain dict, which torch.save can store
from pathlib import Path  # file paths as objects

import torch  # torch.save / torch.load

from data import CharTokenizer  # rebuilds the vocabulary from the saved character list
from model import GPTConfig, build_model  # rebuilds an empty model of the saved shape


def save_checkpoint(path, model, kind, config, tokenizer, **meta):
    """Write weights + model config + the character vocabulary (+ any extra `meta`, e.g. step)."""
    path = Path(path)  # accept a plain string or a Path
    path.parent.mkdir(parents=True, exist_ok=True)  # create checkpoints/ the first time
    torch.save(
        {
            "kind": kind,  # "gpt" or "bigram": which class to rebuild
            "config": asdict(config),  # block_size, n_embd, ...: the shape of the weights
            "chars": tokenizer.chars,  # the vocabulary: token id -> character, needed to decode
            "model_state": model.state_dict(),  # every learned parameter, by name
            **meta,  # extras such as step and val_loss
        },
        path,
    )


def load_checkpoint(path, device="cpu"):
    """-> (model in eval mode, tokenizer, info) where info holds kind, config, step, val_loss."""
    # weights_only=True refuses to unpickle arbitrary Python objects: a checkpoint is just data
    ckpt = torch.load(path, map_location=device, weights_only=True)
    config = GPTConfig(**ckpt["config"])  # the saved hyperparameters back into a config
    model = build_model(ckpt["kind"], config).to(device)  # an empty model of exactly that shape
    model.load_state_dict(ckpt["model_state"])  # fill in the trained weights
    model.eval()  # evaluation mode: dropout off, ready to sample from
    # everything except the bulky weights and the vocabulary is returned as plain info
    info = {k: v for k, v in ckpt.items() if k not in ("model_state", "chars")}
    return model, CharTokenizer(ckpt["chars"]), info
