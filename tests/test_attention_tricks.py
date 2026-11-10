import pytest
import torch
import torch.nn as nn

from attention_tricks import (
    bow_for_loops,
    bow_matmul,
    bow_softmax,
    score_variance,
    self_attention,
)

B, T, C = 4, 8, 2


@pytest.fixture
def x():
    torch.manual_seed(1337)
    return torch.randn(B, T, C)


def projections(n_embd=32, head_size=16):
    return tuple(nn.Linear(n_embd, head_size, bias=False) for _ in range(3))


def test_first_token_averages_only_itself_and_last_token_averages_everything(x):
    out = bow_for_loops(x)
    assert torch.allclose(out[:, 0], x[:, 0])
    assert torch.allclose(out[:, -1], x.mean(dim=1))


def test_v2_one_matmul_with_a_normalised_lower_triangle_equals_the_loops(x):
    assert torch.allclose(bow_matmul(x), bow_for_loops(x), atol=1e-6)


def test_v3_masked_softmax_builds_the_same_weights_as_v2(x):
    assert torch.allclose(bow_softmax(x), bow_matmul(x), atol=1e-6)


def test_the_past_never_sees_the_future(x):
    x2 = x.clone()
    x2[:, -1] += 10  # change only the last token
    assert torch.allclose(bow_matmul(x)[:, :-1], bow_matmul(x2)[:, :-1])


def test_v4_attention_weights_are_causal_and_each_row_sums_to_one():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 32)
    out, wei = self_attention(x, *projections())
    assert out.shape == (2, 8, 16)
    assert torch.allclose(wei.sum(dim=-1), torch.ones(2, 8))
    assert torch.all(wei.triu(diagonal=1) == 0)  # zero weight on every future token


def test_v4_weights_depend_on_the_data_unlike_the_uniform_average_of_v3():
    torch.manual_seed(0)
    x = torch.randn(1, 8, 32)
    _, wei = self_attention(x, *projections())
    uniform_last_row = torch.full((8,), 1 / 8)
    assert not torch.allclose(wei[0, -1], uniform_last_row, atol=1e-3)


def test_dividing_by_sqrt_head_size_keeps_score_variance_near_one():
    raw, scaled = score_variance(head_size=64)
    assert raw == pytest.approx(64, rel=0.1)  # unscaled q.k variance grows with head_size
    assert scaled == pytest.approx(1, rel=0.1)
