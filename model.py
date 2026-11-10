"""The models: a bigram baseline and GPT (a decoder-only Transformer), built as in the video.

  BigramLanguageModel   00:22:11  a lookup table; tokens never talk to each other
  Head                  01:02:00  one head of causal self-attention        <- THE CRUX
  MultiHeadAttention    01:21:59  several heads in parallel, concatenated
  FeedForward           01:24:25  per-token computation
  Block                 01:26:48  communication (attention) then computation (MLP),
                                  wrapped in residual connections + LayerNorm
  GPT                             token + position embeddings -> N blocks -> LayerNorm -> logits

Every line is annotated with what it adds, in the order and the words of the video. The letters
in the shape comments are the video's own:
  B  batch      independent chunks of text processed in parallel
  T  time       position inside a chunk, 0 .. block_size-1
  C  channels   the embedding size n_embd: how many numbers describe one token
  hs head size  channels inside one attention head
  V  vocab      number of distinct characters (65 for Tiny Shakespeare)
"""
from dataclasses import dataclass  # a tidy container for the hyperparameters

import torch  # tensors and automatic differentiation
import torch.nn as nn  # the building blocks: Module, Linear, Embedding, LayerNorm, Dropout
from torch.nn import functional as F  # stateless operations: softmax, cross_entropy


@dataclass
class GPTConfig:
    """Hyperparameters. The video keeps them as globals at the top of the script; a dataclass
    makes the same numbers importable and testable. The defaults are the final model."""

    vocab_size: int  # V: number of distinct characters, known only once the data has been read
    block_size: int = 256  # max context length: 256 characters to predict the 257th (01:39:46)
    n_embd: int = 384  # C: how many numbers describe one token (01:40:01)
    n_head: int = 6  # attention heads per block; 384 / 6 = 64 channels per head (01:40:05)
    n_layer: int = 6  # how many Transformer blocks are stacked (01:40:11)
    dropout: float = 0.2  # share of activations randomly zeroed while training (01:40:13)
    batched_heads: bool = False  # all heads in one batched matmul: same maths, faster

    def __post_init__(self):  # runs right after the dataclass has filled in the fields
        # each head gets n_embd / n_head channels, so the division has to be exact
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")


def pick_device(name="auto"):
    """'auto' -> cuda if available, else Apple mps, else cpu. Anything else is passed through."""
    if name != "auto":  # the caller asked for a specific device
        return name
    if torch.cuda.is_available():  # an NVIDIA GPU, far faster than a CPU (video 00:38:55)
        return "cuda"
    if torch.backends.mps.is_available():  # the GPU of Apple-silicon Macs
        return "mps"
    return "cpu"  # otherwise plain CPU


def cross_entropy(logits, targets):
    """(B, T, V) logits vs (B, T) targets. None when there are no targets (pure inference)."""
    if targets is None:  # when generating there is nothing to compare against, hence no loss
        return None
    B, T, V = logits.shape  # unpack batch, time and vocabulary size
    # F.cross_entropy wants the channels (V) as the second dimension, or a plain (N, V) matrix.
    # So we "stretch out" batch and time into one dimension of B*T examples (00:25:05 - 00:28:22):
    # every position of every chunk is one classification problem over V classes. The loss is
    # the negative log likelihood of the correct next character.
    return F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))


class LanguageModel(nn.Module):
    """Base class: forward(idx, targets) -> (logits, loss), plus sampling via generate()."""

    block_size: int  # how many trailing tokens the model can condition on

    def num_params(self):
        return sum(p.numel() for p in self.parameters())  # count every trainable number

    @torch.no_grad()  # nothing is trained here, so don't keep activations for backward()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Extend (B, T) token ids by `max_new_tokens`, sampling one token at a time.

        temperature < 1 is more conservative, > 1 more adventurous; top_k keeps only the k most
        likely tokens at every step. The defaults (1.0, None) are plain sampling, as in the video;
        temperature and top_k are extras that are not in the video.
        """
        if temperature <= 0:  # we divide by it below, so zero or negative makes no sense
            raise ValueError(f"temperature must be > 0, got {temperature}")
        for _ in range(max_new_tokens):  # every iteration adds one token to every sequence
            # Crop the context to the last block_size tokens. The position embedding table only
            # has block_size rows, so a longer context would "run out of scope" (01:21:07).
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)  # forward pass: scores for every position; no targets
            # only the last time step matters: "those are the predictions for what comes next"
            # (00:30:25 - 00:30:36)
            logits = logits[:, -1, :] / temperature  # (B, V); temperature < 1 sharpens the scores
            if top_k is not None:  # optional: only let the k most likely characters be picked
                # the k-th best score in each row is the cut-off...
                kth_best = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                # ...and everything below it becomes -inf, i.e. probability 0 after the softmax
                logits = logits.masked_fill(logits < kth_best, float("-inf"))
            probs = F.softmax(logits, dim=-1)  # (B, V): scores -> probabilities (00:30:36)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1): sample one (00:30:47)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1): append it to the stream (00:31:08)
        return idx


class BigramLanguageModel(LanguageModel):
    """Each token reads the logits for the next token straight out of a lookup table.

    The simplest baseline: tokens never communicate, so only the last token of the context
    influences the prediction.
    """

    def __init__(self, vocab_size):
        super().__init__()  # set up nn.Module's bookkeeping so PyTorch can track our layers
        self.block_size = 1  # only the last token matters, so generate() needs no more than that
        # A V x V table: row i holds the scores (logits) for which character follows character i.
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx and targets are (B, T) tensors of integers. Each integer plucks out its row of the
        # table, giving (B, T, V): "batch by time by channel" (00:23:47). These are the logits,
        # the scores for the next character.
        logits = self.token_embedding_table(idx)
        return logits, cross_entropy(logits, targets)


class Head(nn.Module):
    """One head of causal self-attention (video 01:02:00, "THE CRUX OF THE VIDEO")."""

    def __init__(self, config, head_size):
        super().__init__()
        # Three linear projections from the C channels of a token down to head_size. bias=False
        # makes them plain matrix multiplies (01:05:07). All three look at the same x but learn
        # different things:
        # key: "what do I contain?" (01:04:12)
        self.key = nn.Linear(config.n_embd, head_size, bias=False)
        # query: "what am I looking for?" (01:04:12; the vowel / consonant example is 01:08:08)
        self.query = nn.Linear(config.n_embd, head_size, bias=False)
        # value: "if you find me interesting here's what I will communicate to you" (01:11:11)
        self.value = nn.Linear(config.n_embd, head_size, bias=False)
        # tril: a lower-triangular T x T matrix of ones. It is not a parameter of the module
        # (nothing to learn), so PyTorch calls it a buffer and you assign it with
        # register_buffer (01:19:41): stored with the module and moved to the GPU with it, but
        # never updated by the optimizer.
        tril = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("tril", tril, persistent=False)  # not saved: rebuilt from block_size
        # dropout on the attention weights: randomly stops some tokens from communicating
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        B, T, C = x.shape  # x holds the private information of every token: (B, T, C)
        k = self.key(x)  # (B, T, hs): every token emits its key
        q = self.query(x)  # (B, T, hs): every token emits its query
        # Affinities: dot every query with every key. (B,T,hs) @ (B,hs,T) -> (B,T,T), where
        # wei[b, i, j] says how interesting token j is to token i. The factor hs ** -0.5 is
        # "scaled attention" (01:17:21): q and k have unit variance, so q . k has variance hs and
        # the factor brings it back to 1. Without it the softmax sharpens towards one-hot at
        # initialisation, "way too peaky" (01:18:55). Used here just to control the variance.
        # It uses the head size (k.shape[-1]), not C: the video's correction at 01:20:05.
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        # Tokens may only look at the past: everything above the diagonal becomes -inf. Deleting
        # this one line would give an encoder block, where all tokens talk to each other
        # (01:14:49 - 01:15:22). self.tril[:T, :T] crops the mask to the actual length T.
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        # softmax turns every row into weights that sum to 1 over the allowed past tokens
        wei = F.softmax(wei, dim=-1)
        # dropout: "randomly prevent some of the nodes from communicating" (01:38:38)
        wei = self.dropout(wei)
        # The value is what actually gets communicated (x itself stays private to the token).
        v = self.value(x)  # (B, T, hs)
        # Weighted aggregation of the values: each token collects what the tokens it found
        # interesting have to say. (B,T,T) @ (B,T,hs) -> (B,T,hs). Notes from the video: this is
        # self-attention because k, q and v all come from the same x (in cross-attention the
        # keys and values come from a separate source, 01:45:26); and there is no communication
        # across the batch dimension: the B chunks are completely independent (01:13:40).
        return wei @ v


class MultiHeadAttention(nn.Module):
    """Several heads of self-attention in parallel: independent channels of communication."""

    def __init__(self, config, num_heads, head_size):
        super().__init__()
        # A list of independent heads. nn.ModuleList registers them, so their weights get trained.
        self.heads = nn.ModuleList([Head(config, head_size) for _ in range(num_heads)])
        # Linear transformation of the concatenated heads: "the projection back into the
        # residual pathway" (01:30:54 - 01:31:15).
        self.proj = nn.Linear(num_heads * head_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)  # dropout right before the residual add

    def forward(self, x):
        # Run every head on the same x and concatenate over the channel dimension: four
        # communication channels of 8 dimensions concatenate back to the 32 we started with
        # (01:23:03 - 01:23:28), a bit like a group convolution.
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # (B, T, num_heads * head_size)
        return self.dropout(self.proj(out))  # project back to C channels, then dropout


class CausalSelfAttention(nn.Module):
    """All heads at once: the same maths as MultiHeadAttention, with heads as a batch dimension.

    This is the video's nanoGPT walkthrough (01:46:22) and exercise 1. One matmul produces q, k
    and v for every head, and the tensors become (B, n_head, T, head_size), so a single batched
    matmul does the work of n_head separate Head modules.
    """

    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head  # how many heads to split the channels into
        # one big linear layer that produces q, k and v for ALL heads at once: C -> 3C
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd)  # back into the residual pathway
        self.attn_dropout = nn.Dropout(config.dropout)  # dropout on the attention weights
        self.resid_dropout = nn.Dropout(config.dropout)  # dropout on the output, before the add
        # the same lower-triangular mask as in Head, shared by all heads
        tril = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("tril", tril, persistent=False)

    def forward(self, x):
        B, T, C = x.shape  # batch, time, channels
        hs = C // self.n_head  # head size: the channels each head gets
        # one matmul gives q, k and v for every head; split() cuts the 3C channels into three
        # tensors of (B, T, C)
        q, k, v = self.c_attn(x).split(C, dim=2)
        # (B, T, C) -> (B, T, n_head, hs) -> (B, n_head, T, hs): the heads become one more batch
        # dimension, so the matmuls below treat each head like another batch element: "a bit
        # more efficient because all the heads are now treated as a batch dimension as well"
        # (01:48:01).
        q, k, v = (t.view(B, T, self.n_head, hs).transpose(1, 2) for t in (q, k, v))
        wei = q @ k.transpose(-2, -1) * hs**-0.5  # (B, n_head, T, T): scaled affinities
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # no peeking at the future
        wei = F.softmax(wei, dim=-1)  # every row sums to 1
        wei = self.attn_dropout(wei)  # randomly drop some affinities (training only)
        out = wei @ v  # (B, n_head, T, hs): weighted sum of values, separately for every head
        # undo the reshape: (B, n_head, T, hs) -> (B, T, n_head, hs) -> (B, T, C). That puts the
        # heads side by side again, which is what torch.cat did in MultiHeadAttention.
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(out))  # project back into the residual pathway


class FeedForward(nn.Module):
    """A per-token MLP. Attention is communication; this is computation on what was gathered."""

    def __init__(self, config):
        super().__init__()
        n = config.n_embd  # channels per token
        # Self-attention was the communication: the tokens looked at each other, "but didn't
        # really have a lot of time to think on what they found" (01:25:20). This MLP is that
        # thinking, on a per-token level (01:26:02): the same small network at every position.
        self.net = nn.Sequential(
            nn.Linear(n, 4 * n),  # the paper's inner layer is 4x wider: 512 -> 2048 (01:31:49)
            nn.ReLU(),  # non-linearity (nanoGPT: GELU, to load OpenAI's weights, 01:48:01)
            nn.Linear(4 * n, n),  # project back down into the residual pathway (01:29:15)
            nn.Dropout(config.dropout),  # dropout right before the residual add
        )

    def forward(self, x):
        return self.net(x)  # (B, T, C) -> (B, T, C): each token is processed independently


class Block(nn.Module):
    """Transformer block: communication followed by computation.

    Residual connections (x + f(x)) give gradients a direct path through deep stacks. LayerNorm
    is applied to the input of each sub-layer ("pre-norm"), a small deviation from the paper.
    """

    def __init__(self, config):
        super().__init__()
        head_size = config.n_embd // config.n_head  # channels per head: 384 // 6 = 64
        if config.batched_heads:
            self.sa = CausalSelfAttention(config)  # sa = self-attention: the communication
        else:
            self.sa = MultiHeadAttention(config, config.n_head, head_size)
        self.ffwd = FeedForward(config)  # feed-forward: the computation
        # LayerNorm normalises every token's channels to zero mean and unit variance (with a
        # learnable scale and shift). It normalises the rows, where BatchNorm normalises the
        # columns (01:34:04 - 01:35:09).
        self.ln1 = nn.LayerNorm(config.n_embd)  # before the attention
        self.ln2 = nn.LayerNorm(config.n_embd)  # before the feed-forward

    def forward(self, x):
        # x + f(x) is the residual (skip) connection (01:30:31). Addition "distributes gradients
        # equally to both of its branches", so the gradient flows straight from the loss to the
        # input: a "gradient super highway" (01:29:29 - 01:29:52). The block's own branch is
        # initialised to contribute very little and only joins in as training goes on
        # (01:29:59). The LayerNorm is applied before the transformation (01:35:42), the
        # pre-norm formulation and a "slight deviation from the original paper" (01:35:50),
        # which applies it after.
        x = x + self.sa(self.ln1(x))  # communicate: tokens exchange information
        x = x + self.ffwd(self.ln2(x))  # compute: every token thinks about what it gathered
        return x


class GPT(LanguageModel):
    """A decoder-only Transformer language model.

    "What we implemented here is a decoder only Transformer" (01:42:41): no encoder and no
    cross-attention block, because we only generate text and it is "unconditioned on anything".
    What makes it a decoder is the triangular mask (01:43:13 - 01:43:34).
    """

    def __init__(self, config):
        super().__init__()
        self.config = config  # keep the hyperparameters, e.g. for saving checkpoints
        self.block_size = config.block_size  # the longest context the model can read
        # token embedding: every token id -> a vector of C numbers (what the token is)
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.n_embd)
        # position embedding: every position 0..block_size-1 -> a vector of C numbers (where the
        # token is). Attention has no notion of space, it just acts over a set of vectors
        # (01:12:41), so position is added explicitly (01:00:18).
        self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
        # the stack of Transformer blocks; nn.Sequential applies them one after another
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)  # final layer norm before the lm_head (01:37:14)
        # the language-model head: C channels -> V scores, one per possible next character
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)
        self.apply(self._init_weights)  # call _init_weights on every submodule

    @staticmethod
    def _init_weights(module):
        # Small weights, so an untrained model guesses ~uniformly and starts at loss ~ -ln(1/vocab).
        # The video computes that target at 00:28:22: 4.17 for 65 characters. This init is in
        # the video's repo (ng-video-lecture/gpt.py); the video does not walk through it.
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)  # small random weights
            if module.bias is not None:  # not every Linear has a bias (the q/k/v ones do not)
                nn.init.zeros_(module.bias)  # biases start at zero
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)  # small random embeddings

    def forward(self, idx, targets=None):
        B, T = idx.shape  # idx and targets are both (B, T) tensors of integers
        if T > self.block_size:  # the position table has no row for positions beyond block_size
            raise ValueError(f"sequence length {T} exceeds block_size {self.block_size}")
        tok_emb = self.token_embedding_table(idx)  # (B, T, C): what each token is
        # (T, C): where each token is; arange(T) is the positions 0, 1, ..., T-1
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        # Add them: (B, T, C) + (T, C). Broadcasting copies the position embeddings across the
        # batch (01:01:20). Now every token carries both what it is and where it is.
        x = tok_emb + pos_emb  # (B, T, C)
        x = self.blocks(x)  # (B, T, C): communication and computation, n_layer times
        x = self.ln_f(x)  # (B, T, C): final normalisation
        logits = self.lm_head(x)  # (B, T, V): a score for every possible next character
        return logits, cross_entropy(logits, targets)


def build_model(kind, config):
    """'bigram' or 'gpt' -> an untrained model for this config."""
    if kind == "bigram":  # the lookup-table baseline only needs the vocabulary size
        return BigramLanguageModel(config.vocab_size)
    if kind == "gpt":  # the full Transformer needs the whole config
        return GPT(config)
    raise ValueError(f"unknown model {kind!r} (choose 'bigram' or 'gpt')")
