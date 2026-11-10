import pytest
import torch

from data import (
    CharTokenizer,
    download_shakespeare,
    get_batch,
    load_dataset,
    split_data,
)


def test_vocab_is_the_sorted_unique_characters_of_the_text():
    tok = CharTokenizer.from_text("hello")
    assert tok.chars == ["e", "h", "l", "o"]
    assert tok.vocab_size == 4
    assert tok.encode("hello") == [1, 0, 2, 2, 3]


def test_encode_then_decode_round_trips():
    tok = CharTokenizer.from_text("First Citizen:\nBefore we proceed any further")
    s = "Before we proceed"
    assert tok.decode(tok.encode(s)) == s


def test_encoding_an_unknown_character_names_the_culprit():
    tok = CharTokenizer.from_text("abc")
    with pytest.raises(ValueError, match="'z'"):
        tok.encode("abz")


def test_split_is_first_90_percent_train_and_last_10_percent_val():
    train, val = split_data(torch.arange(100))
    assert (len(train), len(val)) == (90, 10)
    assert train[-1].item() == 89 and val[0].item() == 90


def test_batch_targets_are_the_inputs_shifted_by_one():
    data = torch.arange(1000)  # data[i] == i, so the token after x is x + 1
    x, y = get_batch(data, block_size=8, batch_size=4)
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(y, x + 1)


def test_batches_never_read_past_the_end_of_the_data():
    data = torch.arange(20)
    for _ in range(100):
        _, y = get_batch(data, block_size=8, batch_size=16)
        assert y.max().item() <= 19


def test_batch_from_data_shorter_than_block_size_is_a_clear_error():
    with pytest.raises(ValueError, match="block_size"):
        get_batch(torch.arange(5), block_size=8, batch_size=2)


def test_load_dataset_builds_vocab_from_the_file_and_splits_it(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text("abcd" * 25, encoding="utf-8")  # 100 characters
    tok, train, val = load_dataset(f)
    assert tok.chars == ["a", "b", "c", "d"]
    assert (len(train), len(val)) == (90, 10)
    assert tok.decode(train[:4].tolist()) == "abcd"


def test_download_leaves_an_existing_file_alone(tmp_path):
    f = tmp_path / "input.txt"
    f.write_text("already here")
    assert download_shakespeare(f) == f
    assert f.read_text() == "already here"
