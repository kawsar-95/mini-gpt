"""Data pipeline: Tiny Shakespeare, a character-level tokenizer, the train/val split, batching.

Video chapters: "reading and exploring the data" (00:07:52), "tokenization, train/val split"
(00:09:28) and "data loader: batches of chunks of data" (00:14:27). Every line below says what
it adds, in the order the video builds it.
"""
import urllib.request  # standard-library download, so no extra dependency is needed
from pathlib import Path  # file paths as objects: .exists(), .parent, .read_text()

import torch  # from here on the text lives in integer tensors

# The file the video fetches with wget: all of Shakespeare's works concatenated into one ~1 MB
# text file ("tiny shakespeare"), hosted in Karpathy's char-rnn repo.
SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def download_shakespeare(path="data/input.txt"):
    """Fetch Tiny Shakespeare (~1 MB: all of Shakespeare in one file) unless it is already there."""
    path = Path(path)  # accept a plain string or a Path
    if not path.exists():  # only download once
        path.parent.mkdir(parents=True, exist_ok=True)  # create the data/ folder if needed
        print(f"downloading {SHAKESPEARE_URL} -> {path}")  # tell the user what is happening
        urllib.request.urlretrieve(SHAKESPEARE_URL, path)  # fetch the file and save it to disk
    return path  # give the path back so callers can chain it


class CharTokenizer:
    """Character-level tokenizer: every distinct character in the text is one token.

    "Tokenize" means converting raw text to a sequence of integers according to some vocabulary
    (video 00:09:35). This is the simplest scheme: a tiny vocabulary (65 characters) and
    therefore very long sequences (about 1.1 million tokens). Real systems trade the other way
    (00:10:57 - 00:12:09): Google's SentencePiece and OpenAI's tiktoken (byte-pair encoding,
    which GPT uses) work on sub-word chunks, with ~50,000 entries and much shorter sequences.
    """

    def __init__(self, chars):
        # the vocabulary in a fixed order: a character's position in this list is its token id
        self.chars = list(chars)
        # encoder lookup table: string -> integer
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        # decoder lookup table: integer -> string
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        # set() finds every unique character in the text; sorted() makes the order reproducible
        # (in Tiny Shakespeare id 0 is the newline and id 1 is the space)
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.chars)  # 65 here: the V in every (B, T, V) shape later on

    def encode(self, s):
        """string -> list of ints"""
        try:
            return [self.stoi[c] for c in s]  # look every character up in the table
        except KeyError as err:  # a character the vocabulary has never seen
            raise ValueError(f"character {err.args[0]!r} is not in the vocabulary") from None

    def decode(self, ids):
        """list of ints -> string"""
        # look every id up, then glue the characters back together into one string
        return "".join(self.itos[int(i)] for i in ids)


def split_data(data, train_frac=0.9):
    """First 90% is training data; the last 10% is held back to measure overfitting."""
    n = int(train_frac * len(data))  # index where the training part ends
    # The held-out part is never trained on, so its loss tells us whether the model generalises
    # or just memorises Shakespeare (video 00:13:43 - 00:14:26).
    return data[:n], data[n:]


def get_batch(data, block_size, batch_size, device="cpu"):
    """Sample `batch_size` random chunks of `block_size` tokens.

    x is the chunk; y is the same chunk shifted one token to the right, so y[b, t] is the
    token that follows x[b, :t+1] -- the training target for every position in the chunk.

    A chunk of block_size + 1 characters packs block_size separate training examples: in the
    context [18] the next token is 47, in the context [18, 47] it is 56, and so on
    (video 00:15:53 - 00:16:08). Training on every context length from 1 up to block_size is
    what lets the model start generating from a single token later.
    """
    if len(data) <= block_size:  # a chunk plus its shifted target needs block_size + 1 tokens
        raise ValueError(f"need more than block_size={block_size} tokens, got {len(data)}")
    # batch_size random start positions. The largest allowed start leaves room for block_size + 1
    # tokens. We sample random chunks because "we only work with chunks of the data set"
    # (00:14:48): feeding the whole text into the Transformer at once is far too expensive.
    ix = torch.randint(len(data) - block_size, (batch_size,))
    # inputs: block_size consecutive tokens from every start position, stacked into (B, T)
    x = torch.stack([data[i : i + block_size] for i in ix])
    # targets: the same windows shifted one token to the right, (B, T)
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    # the B chunks are independent and processed in parallel, which is what GPUs are good at
    return x.to(device), y.to(device)  # move them to the GPU if there is one


def load_dataset(path):
    """Text file -> (tokenizer, train_data, val_data); the data are 1-D LongTensors of token ids."""
    text = Path(path).read_text(encoding="utf-8")  # read the whole file into one string
    tokenizer = CharTokenizer.from_text(text)  # build the vocabulary from the text itself
    # encode every character to an integer and wrap the list in a tensor: one long sequence of
    # about 1.1 million integers (video 00:12:58). dtype long because they are used as indices.
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    train_data, val_data = split_data(data)  # 90% to train on, 10% held back
    return tokenizer, train_data, val_data
