"""The "mathematical trick" behind self-attention, in four steps.

Video chapters 00:42:13 - 01:16:56. Every version gives each token a weighted aggregation of
the tokens that came BEFORE it (and itself) -- never the future.

  v1  for loops, plain average                              obvious, slow
  v2  one matrix multiply with a lower-triangular matrix    same numbers, fast
  v3  the same weights built from a -inf mask + softmax     so weights can become data-dependent
  v4  self-attention: weights come from query . key         tokens decide what to look at

Run `python attention_tricks.py` to watch them agree.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def bow_for_loops(x):
    """v1: x[b, t] becomes the mean of x[b, 0..t]. ("bow" = bag of words: just an average.)"""
    B, T, C = x.shape
    xbow = torch.zeros_like(x)
    for b in range(B):
        for t in range(T):
            xprev = x[b, : t + 1]  # (t+1, C): everything up to and including token t
            xbow[b, t] = xprev.mean(dim=0)
    return xbow


def bow_matmul(x):
    """v2: the same averages as a single matrix multiply.

    Row t of a lower-triangular matrix of ones, normalised to sum to 1, averages tokens 0..t.
    """
    B, T, C = x.shape
    wei = torch.tril(torch.ones(T, T, device=x.device))
    wei = wei / wei.sum(dim=1, keepdim=True)
    return wei @ x  # (T, T) @ (B, T, C) -> (B, T, C)


def bow_softmax(x):
    """v3: build those weights the way attention will: start from zeros ("affinities"),
    forbid the future with -inf, and softmax each row into a probability distribution."""
    B, T, C = x.shape
    tril = torch.tril(torch.ones(T, T, device=x.device))
    wei = torch.zeros(T, T, device=x.device).masked_fill(tril == 0, float("-inf"))
    wei = F.softmax(wei, dim=-1)
    return wei @ x


def self_attention(x, key, query, value, scale=True):
    """v4: one head of causal self-attention. Returns (output, attention weights).

    Every token emits a query ("what am I looking for?") and a key ("what do I contain?").
    Their dot product is the affinity; the value is what actually gets communicated.
    """
    B, T, C = x.shape
    k, q, v = key(x), query(x), value(x)  # (B, T, head_size) each
    wei = q @ k.transpose(-2, -1)  # (B, T, head_size) @ (B, head_size, T) -> (B, T, T)
    if scale:
        wei = wei * k.shape[-1] ** -0.5  # keeps the variance ~1 so softmax stays diffuse at init
    tril = torch.tril(torch.ones(T, T, device=x.device))
    wei = wei.masked_fill(tril == 0, float("-inf"))
    wei = F.softmax(wei, dim=-1)
    return wei @ v, wei


def score_variance(head_size, B=64, T=64, seed=0):
    """Why divide by sqrt(head_size)? Returns the variance of q.k before and after scaling.

    For unit-variance q and k the raw score has variance ~head_size, so without scaling the
    softmax saturates towards one-hot at init (each token listens to a single other token).
    """
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(B, T, head_size, generator=g)
    q = torch.randn(B, T, head_size, generator=g)
    raw = q @ k.transpose(-2, -1)
    return raw.var().item(), (raw * head_size**-0.5).var().item()


def main():
    torch.manual_seed(1337)
    torch.set_printoptions(precision=3, sci_mode=False, linewidth=120)
    B, T, C = 4, 8, 2
    x = torch.randn(B, T, C)

    v1, v2, v3 = bow_for_loops(x), bow_matmul(x), bow_softmax(x)
    print("v1 for-loops == v2 matmul         :", torch.allclose(v1, v2, atol=1e-6))
    print("v2 matmul    == v3 masked softmax :", torch.allclose(v2, v3, atol=1e-6))

    ones = torch.tril(torch.ones(T, T))
    print("\nv2/v3 weights (row t = how token t weighs tokens 0..7; the future gets 0):")
    print(ones / ones.sum(dim=1, keepdim=True))

    n_embd, head_size = 32, 16
    x = torch.randn(B, T, n_embd)
    key, query, value = (nn.Linear(n_embd, head_size, bias=False) for _ in range(3))
    out, wei = self_attention(x, key, query, value)
    print("\nv4 self-attention weights, batch element 0 (now data-dependent, still causal):")
    print(wei[0].detach())
    print("output shape:", tuple(out.shape))

    print("\nwhy divide by sqrt(head_size)? variance of q.k before / after scaling:")
    for hs in (16, 64, 256):
        raw, scaled = score_variance(hs)
        print(f"  head_size={hs:>3}:  raw {raw:7.1f}   scaled {scaled:5.2f}")


if __name__ == "__main__":
    main()
