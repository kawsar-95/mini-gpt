import math
from dataclasses import replace

import pytest
import torch

from model import (
    GPT,
    BigramLanguageModel,
    CausalSelfAttention,
    GPTConfig,
    Head,
    MultiHeadAttention,
    build_model,
    pick_device,
)

V = 65  # Tiny Shakespeare has 65 distinct characters


def small_cfg(**overrides):
    base = dict(vocab_size=V, block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    return GPTConfig(**{**base, **overrides})


@pytest.fixture(params=[False, True], ids=["per-head", "batched-heads"])
def cfg(request):
    """GPT-level tests run against both attention implementations."""
    return small_cfg(batched_heads=request.param)


@pytest.fixture
def batch():
    g = torch.Generator().manual_seed(0)
    return torch.randint(0, V, (4, 16), generator=g), torch.randint(0, V, (4, 16), generator=g)


def start_token():
    return torch.zeros((1, 1), dtype=torch.long)


# --- config ------------------------------------------------------------------------------


def test_config_rejects_an_embedding_size_the_heads_cannot_split_evenly():
    with pytest.raises(ValueError, match="divisible"):
        GPTConfig(vocab_size=V, n_embd=30, n_head=4)


# --- bigram baseline ---------------------------------------------------------------------


def test_bigram_maps_every_position_to_logits_over_the_vocabulary(batch):
    logits, loss = BigramLanguageModel(V)(*batch)
    assert logits.shape == (4, 16, V)
    assert loss.shape == ()


def test_bigram_without_targets_returns_no_loss(batch):
    _, loss = BigramLanguageModel(V)(batch[0])
    assert loss is None


# --- attention ---------------------------------------------------------------------------


def test_a_head_is_causal():
    torch.manual_seed(0)
    head = Head(small_cfg(), head_size=8).eval()
    x = torch.randn(2, 16, 32)
    x_future_changed = x.clone()
    x_future_changed[:, 10:] = torch.randn(2, 6, 32)
    assert torch.allclose(head(x)[:, :10], head(x_future_changed)[:, :10], atol=1e-6)


def test_multihead_attention_concatenates_heads_back_to_the_embedding_width():
    mha = MultiHeadAttention(small_cfg(), num_heads=4, head_size=8)
    assert mha(torch.randn(2, 16, 32)).shape == (2, 16, 32)


def pack_heads_into_one_matrix(mha, batched):
    """Copy the weights of separate heads into the batched module's single q/k/v matrix."""
    with torch.no_grad():
        qkv = [
            torch.cat([getattr(head, name).weight for head in mha.heads])
            for name in ("query", "key", "value")
        ]
        batched.c_attn.weight.copy_(torch.cat(qkv))
        batched.proj.load_state_dict(mha.proj.state_dict())


def test_batched_heads_compute_exactly_what_separate_heads_compute():
    torch.manual_seed(0)
    cfg = small_cfg()
    mha = MultiHeadAttention(cfg, cfg.n_head, cfg.n_embd // cfg.n_head).eval()
    batched = CausalSelfAttention(cfg).eval()
    pack_heads_into_one_matrix(mha, batched)
    x = torch.randn(3, 16, cfg.n_embd)
    assert torch.allclose(mha(x), batched(x), atol=1e-6)


def test_the_config_flag_picks_the_attention_implementation(cfg):
    expected = CausalSelfAttention if cfg.batched_heads else MultiHeadAttention
    assert isinstance(GPT(cfg).blocks[0].sa, expected)


# --- GPT ---------------------------------------------------------------------------------


def test_gpt_returns_logits_for_every_position_and_a_scalar_loss(cfg, batch):
    logits, loss = GPT(cfg)(*batch)
    assert logits.shape == (4, 16, V)
    assert loss.shape == ()


def test_an_untrained_gpt_is_close_to_a_uniform_guess(cfg, batch):
    torch.manual_seed(0)
    _, loss = GPT(cfg)(*batch)
    assert loss.item() == pytest.approx(math.log(V), abs=0.15)  # -ln(1/65) = 4.17


def test_gpt_is_causal_end_to_end(cfg):
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    x = torch.randint(0, V, (1, 16))
    x_future_changed = x.clone()
    x_future_changed[:, 10:] = (x[:, 10:] + 1) % V
    with torch.no_grad():
        a, _ = model(x)
        b, _ = model(x_future_changed)
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-6)  # the past can't see the change...
    assert not torch.allclose(a[:, 10:], b[:, 10:])  # ...but the changed positions react to it


def test_there_is_no_communication_across_the_batch_dimension(cfg):
    # Video note 3: the batch elements are processed completely independently.
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    x = torch.randint(0, V, (3, 16))
    x_other_row_changed = x.clone()
    x_other_row_changed[2] = (x[2] + 1) % V
    with torch.no_grad():
        a, _ = model(x)
        b, _ = model(x_other_row_changed)
    assert torch.allclose(a[:2], b[:2], atol=1e-6)


def test_gpt_rejects_context_longer_than_its_block_size(cfg):
    with pytest.raises(ValueError, match="block_size"):
        GPT(cfg)(torch.zeros(1, 17, dtype=torch.long))


def test_gpt_parameter_count_matches_the_closed_form(cfg):
    C, L, T = cfg.n_embd, cfg.n_layer, cfg.block_size
    per_block = 12 * C * C + 10 * C  # attention 4C^2+C, MLP 8C^2+5C, two LayerNorms 4C
    expected = V * C + T * C + L * per_block + 2 * C + C * V + V
    assert GPT(cfg).num_params() == expected


@pytest.mark.parametrize("batched_heads", [False, True], ids=["per-head", "batched-heads"])
def test_the_video_configuration_is_the_10_8m_parameter_model(batched_heads):
    cfg = GPTConfig(
        vocab_size=V, block_size=256, n_embd=384, n_head=6, n_layer=6, dropout=0.2,
        batched_heads=batched_heads,
    )  # fmt: skip
    assert GPT(cfg).num_params() == 10_788_929


def test_dropout_is_active_in_train_mode_and_off_in_eval_mode(cfg, batch):
    model = GPT(replace(cfg, dropout=0.5))
    x = batch[0]
    model.train()
    a, _ = model(x)
    b, _ = model(x)
    assert not torch.allclose(a, b)
    model.eval()
    c, _ = model(x)
    d, _ = model(x)
    assert torch.allclose(c, d)


def test_gpt_can_memorise_a_single_batch(cfg, batch):
    torch.manual_seed(0)
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    first = None
    for _ in range(100):
        _, loss = model(*batch)
        first = loss.item() if first is None else first
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert loss.item() < first - 1.0


# --- generation (shared by both models) --------------------------------------------------


@pytest.mark.parametrize("make", [lambda cfg: BigramLanguageModel(V), GPT], ids=["bigram", "gpt"])
def test_generate_goes_past_the_block_size_and_stays_in_vocab(cfg, make):
    model = make(cfg).eval()
    out = model.generate(start_token(), max_new_tokens=40)  # 40 > block_size=16: crops context
    assert out.shape == (1, 41)
    assert torch.equal(out[:, :1], start_token())
    assert 0 <= out.min() and out.max() < V


def test_generate_is_reproducible_under_a_seed(cfg):
    model = GPT(cfg).eval()
    torch.manual_seed(7)
    a = model.generate(start_token(), 20)
    torch.manual_seed(7)
    b = model.generate(start_token(), 20)
    assert torch.equal(a, b)


def test_top_k_of_one_is_greedy_decoding(cfg):
    model = GPT(cfg).eval()
    torch.manual_seed(1)
    a = model.generate(start_token(), 12, top_k=1)
    torch.manual_seed(2)
    b = model.generate(start_token(), 12, top_k=1)
    assert torch.equal(a, b)  # no randomness left
    with torch.no_grad():
        logits, _ = model(start_token())
    assert a[0, 1].item() == logits[0, -1].argmax().item()  # and it is the argmax


def test_non_positive_temperature_is_rejected(cfg):
    with pytest.raises(ValueError, match="temperature"):
        GPT(cfg).generate(start_token(), 1, temperature=0)


# --- factories ---------------------------------------------------------------------------


def test_build_model_picks_the_architecture_by_name(cfg):
    assert isinstance(build_model("bigram", cfg), BigramLanguageModel)
    assert isinstance(build_model("gpt", cfg), GPT)
    with pytest.raises(ValueError, match="unknown model"):
        build_model("lstm", cfg)


def test_pick_device_honours_an_explicit_choice_and_resolves_auto():
    assert pick_device("cpu") == "cpu"
    assert pick_device("auto") in {"cpu", "cuda", "mps"}
