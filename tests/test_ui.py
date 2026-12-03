import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
import torch

import ui as ui_module
from checkpoint import save_checkpoint
from model import GPTConfig, build_model
from data import CharTokenizer

CORPUS_CHARS = sorted(set("to be or not to be, that is the question.\n"))


@pytest.fixture
def checkpoint_path(tmp_path):
    """A tiny real checkpoint, so _get_model / _checkpoint_info load actual weights."""
    tokenizer = CharTokenizer(CORPUS_CHARS)
    cfg = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=1)
    model = build_model("gpt", cfg)
    path = tmp_path / "tiny.pt"
    save_checkpoint(path, model, "gpt", cfg, tokenizer, step=42, val_loss=3.21)
    return path


@pytest.fixture
def server(checkpoint_path, tmp_path):
    """A real ui.py server, in a background thread, on an OS-assigned free port."""
    ui_module._CACHE.clear()  # a previous test's cached model must not leak into this one
    ui_module.Handler.checkpoints_dir = str(checkpoint_path.parent)
    ui_module.Handler.device = "cpu"
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), ui_module.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        thread.join(timeout=5)


def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.read()


def post_json(url, payload):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:  # 4xx/5xx still carry a JSON body we want to inspect
        return e.code, json.loads(e.read())


# --- the page and the checkpoint list -----------------------------------------------------


def test_index_page_loads(server):
    status, body = get(server + "/")
    assert status == 200
    assert b"mini-gpt" in body and b"Generate" in body


def test_checkpoints_endpoint_lists_the_real_checkpoint_with_its_metadata(checkpoint_path, server):
    status, body = get(server + "/checkpoints")
    listing = json.loads(body)
    assert status == 200
    assert len(listing) == 1
    entry = listing[0]
    assert entry["path"] == str(checkpoint_path)
    assert entry["kind"] == "gpt"
    assert entry["vocab_size"] == len(CORPUS_CHARS)
    assert entry["step"] == 42
    assert entry["val_loss"] == 3.21


# --- generation ----------------------------------------------------------------------------


def test_generate_endpoint_continues_the_prompt(checkpoint_path, server):
    status, data = post_json(server + "/generate", {
        "checkpoint": str(checkpoint_path), "prompt": "to be", "max_new_tokens": 10,
    })  # fmt: skip
    assert status == 200
    assert data["text"].startswith("to be")
    assert len(data["text"]) == len("to be") + 10


def test_generate_is_reproducible_with_the_same_seed(checkpoint_path, server):
    body = {"checkpoint": str(checkpoint_path), "max_new_tokens": 20, "seed": 7}
    _, first = post_json(server + "/generate", body)
    _, second = post_json(server + "/generate", body)
    assert first["text"] == second["text"]


def test_generate_rejects_a_character_outside_the_checkpoints_vocabulary(checkpoint_path, server):
    status, data = post_json(server + "/generate", {
        "checkpoint": str(checkpoint_path), "prompt": "Z", "max_new_tokens": 5,
    })  # fmt: skip
    assert status == 400
    assert "'Z'" in data["error"]


def test_generate_reports_an_unknown_checkpoint_instead_of_crashing(server):
    status, data = post_json(server + "/generate", {"checkpoint": "no/such/file.pt"})
    assert status == 500
    assert "error" in data


def test_model_cache_reloads_when_the_checkpoint_file_changes(checkpoint_path, server):
    # same path, trained a bit further and re-saved -- as a training run in progress would do
    tokenizer = CharTokenizer(CORPUS_CHARS)
    cfg = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=1)
    retrained = build_model("gpt", cfg)
    with torch.no_grad():
        for p in retrained.parameters():
            p.add_(1.0)  # force different weights, not just a different mtime
    save_checkpoint(checkpoint_path, retrained, "gpt", cfg, tokenizer, step=99, val_loss=1.0)

    _, listing = get(server + "/checkpoints")
    assert json.loads(listing)[0]["step"] == 99  # the dropdown sees the new metadata, not cached
