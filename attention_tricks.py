"""The "mathematical trick" behind self-attention, in four steps.

Video chapters 00:42:13 - 01:16:56. Every version gives each token a weighted aggregation of
the tokens that came BEFORE it (and itself) -- never the future. (The video's correction at
00:57:00: it is tokens from the *future* that must not communicate, not the past.)

  v1  for loops, plain average                              obvious, slow
  v2  one matrix multiply with a lower-triangular matrix    same numbers, fast
  v3  the same weights built from a -inf mask + softmax     so weights can become data-dependent
  v4  self-attention: weights come from query . key         tokens decide what to look at

Run `python attention_tricks.py` to watch them agree. Every line says what it adds.
"""
import torch  # tensors
import torch.nn as nn  # nn.Linear, for the key / query / value projections of v4
import torch.nn.functional as F  # softmax


def bow_for_loops(x):
    """v1: x[b, t] becomes the mean of x[b, 0..t]. ("bow" = bag of words: just an average.)"""
    B, T, C = x.shape  # batch, time (positions in a chunk), channels (numbers per token)
    xbow = torch.zeros_like(x)  # empty output, same shape and dtype as x; filled in below
    for b in range(B):  # every batch element is independent: nothing flows across B
        for t in range(T):  # every position in the chunk
            # everything up to AND INCLUDING token t. A token must never see what comes after
            # it: we are trying to predict the future, so the future cannot be an input.
            xprev = x[b, : t + 1]  # (t+1, C)
            # average over the time dimension: one C-dimensional summary of me and my history
            xbow[b, t] = xprev.mean(dim=0)
    # An extremely weak, lossy form of communication (it throws away where each token was),
    # but it is the skeleton that attention builds on.
    return xbow


def bow_matmul(x):
    """v2: the same averages as a single matrix multiply.

    Row t of a lower-triangular matrix of ones, normalised to sum to 1, averages tokens 0..t.
    """
    B, T, C = x.shape  # only T is needed to build the matrix; B and C are left to the matmul
    # lower-triangular matrix of ones: row t has ones in columns 0..t, the tokens t may look at
    wei = torch.tril(torch.ones(T, T, device=x.device))
    # divide each row by its sum so every row adds up to 1: now a row is a set of averaging weights
    wei = wei / wei.sum(dim=1, keepdim=True)
    # (T, T) @ (B, T, C) -> (B, T, C). PyTorch broadcasts the matrix over the batch, and row t of
    # the result is the weighted sum of tokens 0..t: matrix multiply as weighted aggregation.
    return wei @ x


def bow_softmax(x):
    """v3: build those weights the way attention will: start from zeros ("affinities"),
    forbid the future with -inf, and softmax each row into a probability distribution."""
    B, T, C = x.shape
    tril = torch.tril(torch.ones(T, T, device=x.device))  # 1 where a token may look, 0 where not
    # wei holds the "affinity" (interaction strength) between every pair of tokens. It starts as
    # zeros: no token is more interesting than any other. Where tril is 0 (the future) we put
    # -inf: tokens from the future cannot communicate (the video's own correction at 00:57:00:
    # it first said the past).
    wei = torch.zeros(T, T, device=x.device).masked_fill(tril == 0, float("-inf"))
    # softmax exponentiates and normalises every row: exp(-inf) = 0 removes the future, and equal
    # zeros turn into equal weights (1, 1/2, 1/3, ...): exactly the averaging matrix of v2
    wei = F.softmax(wei, dim=-1)
    # The point of this version: the zeros need not stay zeros. In v4 they become data-dependent.
    return wei @ x


def self_attention(x, key, query, value, scale=True):
    """v4: one head of causal self-attention. Returns (output, attention weights).

    Every token emits a query ("what am I looking for?") and a key ("what do I contain?").
    Their dot product is the affinity; the value is what actually gets communicated.
    """
    B, T, C = x.shape
    # Three linear projections of every token, each (B, T, head_size) (01:04:12 - 01:05:18):
    #   key    "what do I contain?"
    #   query  "what am I looking for?"
    #   value  "if you find me interesting here's what I will communicate to you" (01:11:11)
    # x itself is private to the token (01:10:51); the value is what actually gets passed on.
    k, q, v = key(x), query(x), value(x)
    # Affinities: the dot product of every query with every key. (B,T,hs) @ (B,hs,T) -> (B,T,T).
    # wei[b, i, j] is how much token i cares about token j: when a query and a key line up the
    # dot product is large, e.g. a vowel looking for consonants in its past (01:08:08).
    wei = q @ k.transpose(-2, -1)
    if scale:
        # "Scaled attention" (01:17:21): q and k have unit variance, so q . k has variance
        # head_size. Multiplying by head_size ** -0.5 brings it back to 1. Without it the softmax
        # sharpens towards one-hot at initialisation, "way too peaky" (01:18:55).
        wei = wei * k.shape[-1] ** -0.5
    tril = torch.tril(torch.ones(T, T, device=x.device))  # lower triangle: the allowed past
    wei = wei.masked_fill(tril == 0, float("-inf"))  # this line makes it a decoder block
    wei = F.softmax(wei, dim=-1)  # affinities -> weights; every row sums to 1
    # weighted sum of the VALUES, not of x: (B, T, T) @ (B, T, hs) -> (B, T, hs)
    return wei @ v, wei


def score_variance(head_size, B=64, T=64, seed=0):
    """Why divide by sqrt(head_size)? Returns the variance of q.k before and after scaling.

    For unit-variance q and k the raw score has variance ~head_size, so without scaling the
    softmax saturates towards one-hot at init (each token listens to a single other token).
    """
    g = torch.Generator().manual_seed(seed)  # a private random generator, so results repeat
    k = torch.randn(B, T, head_size, generator=g)  # unit-Gaussian keys: mean 0, variance 1
    q = torch.randn(B, T, head_size, generator=g)  # unit-Gaussian queries
    raw = q @ k.transpose(-2, -1)  # unscaled affinities: their variance comes out near head_size
    # (variance before scaling, variance after multiplying by head_size ** -0.5)
    return raw.var().item(), (raw * head_size**-0.5).var().item()


def main():
    torch.manual_seed(1337)  # the video's seed: same random numbers on every run
    torch.set_printoptions(precision=3, sci_mode=False, linewidth=120)  # compact printing
    B, T, C = 4, 8, 2  # the video's toy example: 4 chunks of 8 tokens, 2 channels per token
    x = torch.randn(B, T, C)  # random "token information"

    v1, v2, v3 = bow_for_loops(x), bow_matmul(x), bow_softmax(x)  # three ways, one answer
    print("v1 for-loops == v2 matmul         :", torch.allclose(v1, v2, atol=1e-6))
    print("v2 matmul    == v3 masked softmax :", torch.allclose(v2, v3, atol=1e-6))

    ones = torch.tril(torch.ones(T, T))  # rebuild the v2 weight matrix, only to print it
    print("\nv2/v3 weights (row t = how token t weighs tokens 0..7; the future gets 0):")
    print(ones / ones.sum(dim=1, keepdim=True))  # rows: [1], [1/2 1/2], [1/3 1/3 1/3], ...

    n_embd, head_size = 32, 16  # 32 channels per token, one head of size 16, as in the video
    x = torch.randn(B, T, n_embd)  # tokens with 32 channels now
    # the three projections of v4; bias=False because they are plain matrix multiplies
    key, query, value = (nn.Linear(n_embd, head_size, bias=False) for _ in range(3))
    out, wei = self_attention(x, key, query, value)  # one head of self-attention
    print("\nv4 self-attention weights, batch element 0 (now data-dependent, still causal):")
    print(wei[0].detach())  # detach: we only want to look at the numbers, not the autograd graph
    print("output shape:", tuple(out.shape))  # (B, T, head_size) = (4, 8, 16)

    print("\nwhy divide by sqrt(head_size)? variance of q.k before / after scaling:")
    for hs in (16, 64, 256):  # raw variance grows with head_size; the scaled one stays at 1
        raw, scaled = score_variance(hs)
        print(f"  head_size={hs:>3}:  raw {raw:7.1f}   scaled {scaled:5.2f}")


if __name__ == "__main__":
    main()
