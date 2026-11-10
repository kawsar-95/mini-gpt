"""Data pipeline: Tiny Shakespeare, a character-level tokenizer, the train/val split, batching.

Video chapters: "reading and exploring the data", "tokenization, train/val split",
"data loader: batches of chunks of data".
"""
import urllib.request
from pathlib import Path

import torch

SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def download_shakespeare(path="data/input.txt"):
    """Fetch Tiny Shakespeare (~1 MB: all of Shakespeare in one file) unless it is already there."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {SHAKESPEARE_URL} -> {path}")
        urllib.request.urlretrieve(SHAKESPEARE_URL, path)
    return path


class CharTokenizer:
    """Character-level tokenizer: every distinct character in the text is one token."""

    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, s):
        """string -> list of ints"""
        try:
            return [self.stoi[c] for c in s]
        except KeyError as err:
            raise ValueError(f"character {err.args[0]!r} is not in the vocabulary") from None

    def decode(self, ids):
        """list of ints -> string"""
        return "".join(self.itos[int(i)] for i in ids)


def split_data(data, train_frac=0.9):
    """First 90% is training data; the last 10% is held back to measure overfitting."""
    n = int(train_frac * len(data))
    return data[:n], data[n:]


def get_batch(data, block_size, batch_size, device="cpu"):
    """Sample `batch_size` random chunks of `block_size` tokens.

    x is the chunk; y is the same chunk shifted one token to the right, so y[b, t] is the
    token that follows x[b, :t+1] -- the training target for every position in the chunk.
    """
    if len(data) <= block_size:
        raise ValueError(f"need more than block_size={block_size} tokens, got {len(data)}")
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def load_dataset(path):
    """Text file -> (tokenizer, train_data, val_data); the data are 1-D LongTensors of token ids."""
    text = Path(path).read_text(encoding="utf-8")
    tokenizer = CharTokenizer.from_text(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    train_data, val_data = split_data(data)
    return tokenizer, train_data, val_data
