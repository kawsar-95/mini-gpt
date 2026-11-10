import pytest
import torch

from ladder import STAGES, build_stage, format_table, run_ladder
from model import GPT

V = 65
CORPUS = "to be or not to be, that is the question.\n" * 100


def silent(*_args, **_kwargs):
    pass


def test_the_videos_reported_losses_improve_with_every_rung_that_has_one():
    reported = [s.video_val for s in STAGES if s.video_val is not None]
    # two rungs have no number: "3 blocks, no residuals" and the shipped GPT
    assert len(reported) == len(STAGES) - 2
    assert reported == sorted(reported, reverse=True)


@pytest.mark.parametrize("stage", STAGES, ids=[s.name for s in STAGES])
def test_every_rung_is_a_language_model_that_cannot_see_the_future(stage):
    torch.manual_seed(0)
    model = build_stage(stage, V).eval()
    x = torch.randint(0, V, (2, 8))
    y = torch.randint(0, V, (2, 8))
    logits, loss = model(x, y)
    assert logits.shape == (2, 8, V)
    assert loss.shape == ()
    x_future_changed = x.clone()
    x_future_changed[:, 5:] = (x[:, 5:] + 1) % V
    with torch.no_grad():
        a, _ = model(x)
        b, _ = model(x_future_changed)
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-6)


def test_the_last_rung_is_the_real_gpt_class():
    assert isinstance(build_stage(STAGES[-1], V), GPT)


def test_the_rung_with_every_ingredient_is_the_same_function_as_gpt():
    torch.manual_seed(0)
    everything = build_stage(STAGES[-2], V).eval()  # built from the ladder's switchable pieces
    gpt = build_stage(STAGES[-1], V).eval()  # the class from model.py
    gpt.load_state_dict(everything.state_dict())  # same parameter names and shapes...
    x = torch.randint(0, V, (2, 8))
    with torch.no_grad():
        assert torch.allclose(everything(x)[0], gpt(x)[0], atol=1e-6)  # ...and the same function


def test_each_added_ingredient_adds_parameters():
    counts = [build_stage(s, V).num_params() for s in STAGES]
    assert counts[1] < counts[2]  # more heads: the output projection appears
    assert counts[2] < counts[3]  # feed-forward
    assert counts[3] < counts[4]  # three blocks instead of one
    assert counts[4] == counts[5]  # residual connections are free
    assert counts[5] < counts[6]  # LayerNorm has a scale and a shift
    assert counts[6] == counts[7]  # and the shipped GPT has exactly those parameters


def test_run_ladder_reports_one_row_per_rung_with_a_loss_per_seed(tmp_path):
    corpus = tmp_path / "c.txt"
    corpus.write_text(CORPUS)
    rows = run_ladder(corpus, seeds=(0, 1), steps=15, eval_iters=3, log=silent)
    assert [r["name"] for r in rows] == [s.name for s in STAGES]
    assert all(len(r["vals"]) == 2 for r in rows)
    assert all(all(v > 0 for v in r["vals"]) for r in rows)
    assert [r["video_val"] for r in rows] == [s.video_val for s in STAGES]


def test_the_table_puts_my_numbers_next_to_the_videos():
    rows = [
        {"name": s.name, "chapter": s.chapter, "params": 1234, "video_val": s.video_val,
         "vals": [2.0, 2.1]}
        for s in STAGES
    ]  # fmt: skip
    table = format_table(rows)
    for stage in STAGES:
        assert stage.name in table
    assert "2.28" in table  # the video's multi-head number
    assert "2.05" in table  # mean of my two seeds
    assert "1,234" in table  # parameter count
    assert "not stated" in table  # rungs the video gives no number for
