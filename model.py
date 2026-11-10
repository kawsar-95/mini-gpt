"""The models: a bigram baseline and GPT (a decoder-only Transformer), built as in the video.

  BigramLanguageModel   00:22:11  a lookup table; tokens never talk to each other
  Head                  01:02:00  one head of causal self-attention        <- THE CRUX
  MultiHeadAttention    01:21:59  several heads in parallel, concatenated
  FeedForward           01:24:25  per-token computation
  Block                 01:26:48  communication (attention) then computation (MLP),
                                  wrapped in residual connections + LayerNorm
  GPT                             token + position embeddings -> N blocks -> LayerNorm -> logits
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 256  # maximum context length
    n_embd: int = 384  # embedding dimension
    n_head: int = 6  # attention heads per block
    n_layer: int = 6  # number of blocks
    dropout: float = 0.2

    def __post_init__(self):
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")


def pick_device(name="auto"):
    """'auto' -> cuda if available, else Apple mps, else cpu. Anything else is passed through."""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def cross_entropy(logits, targets):
    """(B, T, V) logits vs (B, T) targets. None when there are no targets (pure inference)."""
    if targets is None:
        return None
    B, T, V = logits.shape
    return F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))


class LanguageModel(nn.Module):
    """Base class: forward(idx, targets) -> (logits, loss), plus sampling via generate()."""

    block_size: int  # how many trailing tokens the model can condition on

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Extend (B, T) token ids by `max_new_tokens`, sampling one token at a time.

        temperature < 1 is more conservative, > 1 more adventurous; top_k keeps only the k most
        likely tokens at every step. The defaults (1.0, None) are plain sampling, as in the video.
        """
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]  # never feed more than block_size tokens
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature  # only the last time step predicts what's next
            if top_k is not None:
                kth_best = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                logits = logits.masked_fill(logits < kth_best, float("-inf"))
            probs = F.softmax(logits, dim=-1)  # (B, V)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx


class BigramLanguageModel(LanguageModel):
    """Each token reads the logits for the next token straight out of a lookup table.

    The simplest baseline: tokens never communicate, so only the last token of the context
    influences the prediction.
    """

    def __init__(self, vocab_size):
        super().__init__()
        self.block_size = 1  # only the last token matters, so generate() needs no more than that
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)  # (B, T, V)
        return logits, cross_entropy(logits, targets)


class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, config, head_size):
        super().__init__()
        self.key = nn.Linear(config.n_embd, head_size, bias=False)  # "what do I contain?"
        self.query = nn.Linear(config.n_embd, head_size, bias=False)  # "what am I looking for?"
        self.value = nn.Linear(config.n_embd, head_size, bias=False)  # "what do I communicate?"
        # Not a parameter: the lower-triangular mask that keeps tokens from seeing the future.
        tril = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("tril", tril, persistent=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)  # (B, T, hs)
        q = self.query(x)  # (B, T, hs)
        # Affinities between every pair of tokens, scaled by 1/sqrt(head_size) (video 01:16:56).
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # the future is off limits
        wei = F.softmax(wei, dim=-1)  # each row becomes a distribution over the past
        wei = self.dropout(wei)
        v = self.value(x)  # (B, T, hs)
        return wei @ v  # (B, T, hs)


class MultiHeadAttention(nn.Module):
    """Several heads of self-attention in parallel: independent channels of communication."""

    def __init__(self, config, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(config, head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, config.n_embd)  # back into the residual stream
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # (B, T, num_heads * head_size)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """A per-token MLP. Attention is communication; this is computation on what was gathered."""

    def __init__(self, config):
        super().__init__()
        n = config.n_embd
        self.net = nn.Sequential(
            nn.Linear(n, 4 * n),  # the paper's 4x inner dimension
            nn.ReLU(),
            nn.Linear(4 * n, n),  # back into the residual stream
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer block: communication followed by computation.

    Residual connections (x + f(x)) give gradients a direct path through deep stacks. LayerNorm
    is applied to the input of each sub-layer ("pre-norm"), a small deviation from the paper.
    """

    def __init__(self, config):
        super().__init__()
        head_size = config.n_embd // config.n_head
        self.sa = MultiHeadAttention(config, config.n_head, head_size)
        self.ffwd = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(LanguageModel):
    """A decoder-only Transformer language model."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.block_size = config.block_size
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)  # final layer norm
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        # Small weights, so an untrained model guesses ~uniformly and starts at loss ~ -ln(1/vocab).
        # (Not covered in the video itself, but it matters for a clean start.)
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.block_size}")
        tok_emb = self.token_embedding_table(idx)  # (B, T, C) what each token is
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T, C) where
        x = tok_emb + pos_emb  # (B, T, C)
        x = self.blocks(x)  # (B, T, C)
        x = self.ln_f(x)  # (B, T, C)
        logits = self.lm_head(x)  # (B, T, vocab_size)
        return logits, cross_entropy(logits, targets)


def build_model(kind, config):
    """'bigram' or 'gpt' -> an untrained model for this config."""
    if kind == "bigram":
        return BigramLanguageModel(config.vocab_size)
    if kind == "gpt":
        return GPT(config)
    raise ValueError(f"unknown model {kind!r} (choose 'bigram' or 'gpt')")
