import pytest
import torch

import train as train_module
from checkpoint import load_checkpoint
from generate import generate_text
from generate import main as generate_main
from model import MultiHeadAttention
from train import PRESETS, TrainConfig, parse_config, train

CORPUS = "to be or not to be, that is the question.\n" * 100


@pytest.fixture
def corpus(tmp_path):
    f = tmp_path / "corpus.txt"
    f.write_text(CORPUS)
    return f


def tiny_config(corpus, tmp_path, **overrides):
    base = dict(
        model="gpt", data=str(corpus), out=str(tmp_path / "ck.pt"), batch_size=16, block_size=16,
        max_iters=100, eval_interval=50, eval_iters=5, learning_rate=3e-3,
        n_embd=32, n_head=2, n_layer=2, dropout=0.0, device="cpu",
    )  # fmt: skip
    return TrainConfig(**{**base, **overrides})


def silent(*_args, **_kwargs):
    pass


# --- the training loop -------------------------------------------------------------------


@pytest.mark.parametrize("batched_heads", [False, True], ids=["per-head", "batched-heads"])
def test_training_lowers_the_validation_loss(corpus, tmp_path, batched_heads):
    cfg = tiny_config(corpus, tmp_path, batched_heads=batched_heads)
    history = train(cfg, log=silent)["history"]
    assert [h["iter"] for h in history] == [0, 50, 100]
    assert history[-1]["val"] < history[0]["val"] - 1.0


def test_the_same_seed_gives_the_same_training_run(corpus, tmp_path):
    cfg = tiny_config(corpus, tmp_path, max_iters=20, eval_interval=20)
    a = train(cfg, log=silent)["history"]
    b = train(cfg, log=silent)["history"]
    assert [h["val"] for h in a] == pytest.approx([h["val"] for h in b])


def test_the_bigram_model_trains_through_the_same_loop(corpus, tmp_path):
    cfg = tiny_config(corpus, tmp_path, model="bigram", learning_rate=1e-2, block_size=8)
    history = train(cfg, log=silent)["history"]
    assert history[-1]["val"] < history[0]["val"] - 1.0


# --- checkpoints and sampling ------------------------------------------------------------


def test_a_checkpoint_restores_the_exact_model_and_vocabulary(corpus, tmp_path):
    cfg = tiny_config(corpus, tmp_path)
    result = train(cfg, log=silent)
    model, tokenizer, info = load_checkpoint(cfg.out)
    assert tokenizer.chars == result["tokenizer"].chars
    assert info["step"] == cfg.max_iters
    x = torch.randint(0, tokenizer.vocab_size, (1, 8))
    with torch.no_grad():
        expected, _ = result["model"].eval()(x)
        restored, _ = model(x)
    assert torch.allclose(expected, restored)


def test_a_checkpoint_from_before_batched_heads_existed_still_loads(corpus, tmp_path):
    cfg = tiny_config(corpus, tmp_path, max_iters=1, eval_interval=1)
    train(cfg, log=silent)
    ckpt = torch.load(cfg.out, weights_only=True)
    del ckpt["config"]["batched_heads"]  # what a checkpoint written by an older version looks like
    torch.save(ckpt, cfg.out)
    model, _, _ = load_checkpoint(cfg.out)
    assert isinstance(model.blocks[0].sa, MultiHeadAttention)


def test_generate_text_continues_the_prompt(corpus, tmp_path):
    cfg = tiny_config(corpus, tmp_path)
    train(cfg, log=silent)
    model, tokenizer, _ = load_checkpoint(cfg.out)
    text = generate_text(model, tokenizer, prompt="to be", max_new_tokens=20)
    assert text.startswith("to be")
    assert len(text) == len("to be") + 20


def test_generate_text_names_a_prompt_character_the_model_has_never_seen(corpus, tmp_path):
    cfg = tiny_config(corpus, tmp_path, max_iters=1, eval_interval=1)
    train(cfg, log=silent)
    model, tokenizer, _ = load_checkpoint(cfg.out)
    with pytest.raises(ValueError, match="'Z'"):
        generate_text(model, tokenizer, prompt="Z")


def test_generate_cli_prints_a_continuation_of_the_prompt(corpus, tmp_path, capsys):
    cfg = tiny_config(corpus, tmp_path, max_iters=1, eval_interval=1)
    train(cfg, log=silent)
    generate_main([
        cfg.out, "--prompt", "to be", "--max-new-tokens", "10", "--seed", "0", "--device", "cpu",
    ])  # fmt: skip
    assert capsys.readouterr().out.rstrip("\n").startswith("to be")


# --- command line ------------------------------------------------------------------------


def test_cli_flags_override_the_preset_and_the_rest_of_the_preset_survives():
    cfg = parse_config(["--preset", "bigram", "--max-iters", "7"])
    assert cfg.model == "bigram" and cfg.max_iters == 7
    assert cfg.learning_rate == PRESETS["bigram"]["learning_rate"]
    assert cfg.out == "checkpoints/bigram.pt"


def test_batched_heads_is_off_by_default_and_a_flag_turns_it_on_or_off():
    assert parse_config(["--preset", "cpu"]).batched_heads is False
    assert parse_config(["--preset", "cpu", "--batched-heads"]).batched_heads is True
    assert parse_config(["--preset", "cpu", "--no-batched-heads"]).batched_heads is False


def test_the_video_preset_is_the_configuration_from_the_end_of_the_video():
    cfg = parse_config(["--preset", "video"])
    assert (cfg.batch_size, cfg.block_size, cfg.max_iters) == (64, 256, 5000)
    assert (cfg.n_embd, cfg.n_head, cfg.n_layer, cfg.dropout) == (384, 6, 6, 0.2)
    assert (cfg.learning_rate, cfg.eval_interval, cfg.eval_iters) == (3e-4, 500, 200)
    assert cfg.seed == 1337


def test_an_unknown_preset_is_rejected():
    with pytest.raises(SystemExit):
        parse_config(["--preset", "nope"])


def test_train_cli_trains_and_prints_a_sample(corpus, tmp_path, capsys):
    out = tmp_path / "cli.pt"
    train_module.main([
        "--preset", "cpu", "--data", str(corpus), "--out", str(out), "--device", "cpu",
        "--max-iters", "10", "--eval-interval", "10", "--eval-iters", "2", "--batch-size", "8",
        "--block-size", "16", "--n-embd", "32", "--n-head", "2", "--n-layer", "1",
        "--sample-tokens", "30",
    ])  # fmt: skip
    stdout = capsys.readouterr().out
    assert "val loss" in stdout and "--- sample ---" in stdout
    assert out.exists()


# --- EX4: learning-rate schedule (warmup + cosine decay) ----------------------------------


def test_get_lr_is_constant_when_the_schedule_is_off():
    cfg = TrainConfig(learning_rate=1e-3)
    assert train_module.get_lr(0, cfg) == 1e-3
    assert train_module.get_lr(10_000, cfg) == 1e-3


def test_get_lr_warms_up_linearly_then_holds():
    cfg = TrainConfig(learning_rate=1e-3, warmup_iters=10)
    assert train_module.get_lr(0, cfg) == pytest.approx(1e-4)
    assert train_module.get_lr(4, cfg) == pytest.approx(5e-4)
    assert train_module.get_lr(9, cfg) == pytest.approx(1e-3)
    assert train_module.get_lr(100, cfg) == pytest.approx(1e-3)  # warmup over, decay is off


def test_get_lr_decays_from_peak_to_min_lr_by_cosine():
    cfg = TrainConfig(learning_rate=1e-3, min_lr=1e-4, warmup_iters=10, lr_decay_iters=100)
    assert train_module.get_lr(9, cfg) == pytest.approx(1e-3)  # right after warmup: the peak
    assert train_module.get_lr(11, cfg) < train_module.get_lr(10, cfg)  # starts falling
    assert train_module.get_lr(60, cfg) == pytest.approx((1e-3 + 1e-4) / 2, rel=1e-2)  # halfway
    assert train_module.get_lr(109, cfg) == pytest.approx(1e-4, abs=1e-6)  # end of decay
    assert train_module.get_lr(500, cfg) == pytest.approx(1e-4)  # floors at min_lr after that


def test_a_schedule_changes_the_recorded_learning_rate_during_training(corpus, tmp_path):
    cfg = tiny_config(corpus, tmp_path, warmup_iters=5, lr_decay_iters=95, min_lr=1e-5)
    history = train(cfg, log=silent)["history"]
    assert history[0]["lr"] < cfg.learning_rate  # iter 0: still warming up
    assert history[-1]["lr"] == pytest.approx(1e-5)  # iter 100: decay has reached the floor


# --- EX3: resuming a checkpoint to fine-tune on different data ----------------------------


def test_resume_continues_training_an_existing_checkpoint_on_new_data(corpus, tmp_path):
    pretrain_cfg = tiny_config(corpus, tmp_path, out=str(tmp_path / "pretrain.pt"))
    train(pretrain_cfg, log=silent)  # a small "pretrained" checkpoint to resume from

    finetune_corpus = tmp_path / "finetune.txt"
    finetune_corpus.write_text(CORPUS)  # only characters already in the pretrained vocabulary
    finetune_cfg = TrainConfig(
        data=str(finetune_corpus), out=str(tmp_path / "finetune.pt"), resume=str(tmp_path / "pretrain.pt"),
        max_iters=20, eval_interval=20, eval_iters=5, learning_rate=1e-4, device="cpu",
    )  # fmt: skip
    history = train(finetune_cfg, log=silent)["history"]
    assert [h["iter"] for h in history] == [0, 20]

    # the fine-tuned checkpoint keeps the pretrained architecture and vocabulary, not finetune_cfg's
    pretrained_model, pretrained_tokenizer, _ = load_checkpoint(pretrain_cfg.out)
    finetuned_model, finetuned_tokenizer, _ = load_checkpoint(finetune_cfg.out)
    assert finetuned_tokenizer.chars == pretrained_tokenizer.chars
    assert finetuned_model.config == pretrained_model.config


def test_resume_rejects_a_character_missing_from_the_pretrained_vocabulary(corpus, tmp_path):
    pretrain_cfg = tiny_config(corpus, tmp_path, out=str(tmp_path / "pretrain.pt"))
    train(pretrain_cfg, log=silent)

    finetune_corpus = tmp_path / "finetune.txt"
    finetune_corpus.write_text(CORPUS + "Z" * 20)  # 'Z' never appeared in the pretraining corpus
    finetune_cfg = TrainConfig(
        data=str(finetune_corpus), out=str(tmp_path / "finetune.pt"), resume=str(tmp_path / "pretrain.pt"),
        max_iters=1, eval_interval=1, device="cpu",
    )  # fmt: skip
    with pytest.raises(ValueError, match="'Z'"):
        train(finetune_cfg, log=silent)
