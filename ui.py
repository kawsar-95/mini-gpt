"""A tiny local web UI for sampling checkpoints: pick one, type a prompt, click Generate.

Not from the video (Karpathy samples in his notebook); this exists so sampling doesn't need the
command line. Zero new dependencies -- the stdlib's http.server is the entire web stack, same
spirit as data.py using urllib instead of requests.

    python ui.py                                  # serves http://127.0.0.1:8000
    python ui.py --port 8001 --checkpoints-dir checkpoints

A training run in progress overwrites its checkpoint at every evaluation; the UI notices the
file's mtime changed and reloads it, so you can watch a model's samples improve as it trains.
"""
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from checkpoint import load_checkpoint
from generate import generate_text
from model import pick_device

_CACHE = {}  # checkpoint path -> (mtime, model, tokenizer); invalidated when the file changes
_CACHE_LOCK = threading.Lock()  # guards _CACHE and serialises generation (the model has no use
# for two requests mutating its train()/eval() mode at once; this is a single-user local tool, so
# serialising is simpler than per-model locks and costs nothing extra on a CPU that is the
# bottleneck anyway)


def _checkpoint_info(path):
    """Peek at a checkpoint's metadata without building the model: fast, used for the dropdown."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    params = sum(v.numel() for v in ckpt["model_state"].values())
    info = {"kind": ckpt["kind"], "vocab_size": len(ckpt["chars"]), "params": params}
    if "step" in ckpt:
        info["step"] = ckpt["step"]
    if "val_loss" in ckpt:
        info["val_loss"] = round(ckpt["val_loss"], 4)
    return info


def _get_model(path, device):
    """Load and cache a checkpoint's model + tokenizer; reload if the file changed since."""
    mtime = Path(path).stat().st_mtime
    cached = _CACHE.get(path)
    if cached and cached[0] == mtime:
        return cached[1], cached[2]
    model, tokenizer, _ = load_checkpoint(path, device)
    _CACHE[path] = (mtime, model, tokenizer)
    return model, tokenizer


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>mini-gpt</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 2rem; min-height: 100vh;
    background: #16161d; color: #e8e6e3;
    font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }
  main { max-width: 760px; margin: 0 auto; }
  h1 { font-size: 1.3rem; margin: 0 0 .25rem; }
  .sub { color: #9a978f; margin: 0 0 1.5rem; font-size: .9rem; }
  label { display: block; font-size: .8rem; color: #b7b4ac; margin: 1rem 0 .3rem; }
  textarea, select, input[type=text] {
    width: 100%; background: #232330; color: #e8e6e3; border: 1px solid #3a3a48;
    border-radius: 6px; padding: .55rem .65rem; font: inherit;
  }
  textarea { font-family: ui-monospace, "SF Mono", Menlo, monospace; resize: vertical; min-height: 4rem; }
  .row { display: flex; gap: 1rem; flex-wrap: wrap; }
  .row > div { flex: 1; min-width: 140px; }
  input[type=range] { width: 100%; }
  .rangeval { color: #9a978f; font-size: .8rem; float: right; }
  button {
    margin-top: 1.3rem; background: #5b5bd6; color: white; border: none; border-radius: 6px;
    padding: .65rem 1.4rem; font: inherit; font-weight: 600; cursor: pointer;
  }
  button:disabled { background: #3a3a48; color: #9a978f; cursor: wait; }
  button.secondary { background: transparent; border: 1px solid #3a3a48; color: #b7b4ac; padding: .3rem .7rem; font-weight: 400; margin: 0; }
  #ckpt-meta { color: #9a978f; font-size: .8rem; margin-top: .3rem; min-height: 1.1em; }
  pre#out {
    white-space: pre-wrap; word-wrap: break-word; background: #0f0f14; border: 1px solid #3a3a48;
    border-radius: 6px; padding: 1rem; margin-top: 1.5rem; min-height: 3rem;
    font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: .85rem;
  }
  .prompt-span { color: #7aa2f7; }
  #err { color: #f7768e; margin-top: .6rem; font-size: .85rem; display: none; }
  .label-row { display: flex; justify-content: space-between; align-items: center; }
</style>
</head>
<body>
<main>
  <h1>mini-gpt</h1>
  <p class="sub">Sample text from any trained checkpoint. Character-level, Karpathy's "Let's build GPT".</p>

  <div class="label-row">
    <label for="ckpt" style="margin:0">Checkpoint</label>
    <button class="secondary" onclick="loadCheckpoints()">refresh</button>
  </div>
  <select id="ckpt"></select>
  <div id="ckpt-meta"></div>

  <label for="prompt">Prompt (leave empty to start from scratch)</label>
  <textarea id="prompt" placeholder="ROMEO:"></textarea>

  <div class="row">
    <div>
      <div class="label-row"><label style="margin:0">Length</label><span class="rangeval" id="len-val">300</span></div>
      <input type="range" id="len" min="20" max="2000" step="20" value="300">
    </div>
    <div>
      <div class="label-row"><label style="margin:0">Temperature</label><span class="rangeval" id="temp-val">0.8</span></div>
      <input type="range" id="temp" min="0.1" max="1.5" step="0.05" value="0.8">
    </div>
    <div>
      <div class="label-row"><label style="margin:0">Top-k (0 = off)</label><span class="rangeval" id="topk-val">40</span></div>
      <input type="range" id="topk" min="0" max="65" step="1" value="40">
    </div>
  </div>

  <label for="seed">Seed (optional, repeatable output)</label>
  <input type="text" id="seed" placeholder="e.g. 1337">

  <button id="go" onclick="generate()">Generate</button>
  <div id="err"></div>
  <pre id="out"></pre>
</main>
<script>
const $ = (id) => document.getElementById(id);
['len', 'temp', 'topk'].forEach((id) => {
  $(id).addEventListener('input', () => $(id + '-val').textContent = $(id).value);
});

async function loadCheckpoints() {
  const sel = $('ckpt');
  const prev = sel.value;
  sel.innerHTML = '<option>loading...</option>';
  const list = await (await fetch('/checkpoints')).json();
  sel.innerHTML = '';
  for (const c of list) {
    const opt = document.createElement('option');
    opt.value = c.path;
    const label = c.path.split('/').pop();
    opt.textContent = c.error ? `${label} (unreadable)` : `${label} -- ${c.kind}, ${(c.params/1e6).toFixed(2)}M params`;
    sel.appendChild(opt);
  }
  if ([...sel.options].some(o => o.value === prev)) sel.value = prev;
  showMeta();
}

function showMeta() {
  // metadata was embedded as a data attribute when the list was built; refetch is cheap enough
  fetch('/checkpoints').then(r => r.json()).then(list => {
    const c = list.find(c => c.path === $('ckpt').value);
    if (!c) { $('ckpt-meta').textContent = ''; return; }
    if (c.error) { $('ckpt-meta').textContent = c.error; return; }
    const bits = [`vocab ${c.vocab_size}`];
    if (c.step !== undefined) bits.push(`step ${c.step}`);
    if (c.val_loss !== undefined) bits.push(`val loss ${c.val_loss}`);
    $('ckpt-meta').textContent = bits.join(' | ');
  });
}
$('ckpt').addEventListener('change', showMeta);

async function generate() {
  const go = $('go'), err = $('err'), out = $('out');
  err.style.display = 'none';
  go.disabled = true; go.textContent = 'Generating...';
  out.textContent = '';
  try {
    const topk = parseInt($('topk').value, 10);
    const body = {
      checkpoint: $('ckpt').value,
      prompt: $('prompt').value,
      max_new_tokens: parseInt($('len').value, 10),
      temperature: parseFloat($('temp').value),
      top_k: topk > 0 ? topk : null,
      seed: $('seed').value.trim() || null,
    };
    const res = await fetch('/generate', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    const p = body.prompt;
    if (p && data.text.startsWith(p)) {
      out.innerHTML = '<span class="prompt-span">' + p.replace(/</g, '&lt;') + '</span>'
        + data.text.slice(p.length).replace(/</g, '&lt;');
    } else {
      out.textContent = data.text;
    }
  } catch (e) {
    err.textContent = e.message;
    err.style.display = 'block';
  } finally {
    go.disabled = false; go.textContent = 'Generate';
  }
}
loadCheckpoints();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    checkpoints_dir = "checkpoints"  # set by main() before the server starts
    device = "cpu"

    def _send(self, status, body, content_type="application/json"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, INDEX_HTML, "text/html; charset=utf-8")
        elif self.path == "/checkpoints":
            files = sorted(Path(self.checkpoints_dir).glob("*.pt"))
            out = []
            for f in files:
                try:
                    out.append({"path": str(f), **_checkpoint_info(f)})
                except Exception as e:  # a checkpoint mid-write, or not a checkpoint at all
                    out.append({"path": str(f), "error": str(e)})
            self._send(200, json.dumps(out))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if self.path != "/generate":
            self._send(404, json.dumps({"error": "not found"}))
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(length) or b"{}")
            checkpoint = req["checkpoint"]
            prompt = req.get("prompt") or ""
            max_new_tokens = int(req.get("max_new_tokens") or 300)
            temperature = float(req.get("temperature") or 0.8)
            top_k = req.get("top_k")
            top_k = int(top_k) if top_k not in (None, "", 0) else None
            seed = req.get("seed")
            with _CACHE_LOCK:  # one generation at a time (see _CACHE_LOCK's comment above)
                model, tokenizer = _get_model(checkpoint, self.device)
                # seeded *after* loading: building a fresh (cache-miss) model consumes random
                # draws for its initial weights before load_state_dict overwrites them, so
                # seeding any earlier would make the same seed sample differently depending on
                # whether this checkpoint happened to be cached already
                if seed not in (None, ""):
                    torch.manual_seed(int(seed))
                text = generate_text(model, tokenizer, prompt, max_new_tokens, temperature, top_k)
            self._send(200, json.dumps({"text": text}))
        except ValueError as e:  # e.g. a prompt character outside this checkpoint's vocabulary
            self._send(400, json.dumps({"error": str(e)}))
        except Exception as e:  # anything else: show it in the UI instead of a blank failure
            self._send(500, json.dumps({"error": str(e)}))

    def log_message(self, fmt, *args):
        pass  # quiet: suppress the default per-request access log line on stderr


def main(argv=None):
    p = argparse.ArgumentParser(description="Local web UI for sampling mini-gpt checkpoints.")
    p.add_argument("--host", default="127.0.0.1")  # local only, by design: no auth on this server
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--checkpoints-dir", default="checkpoints")
    p.add_argument("--device", default="auto")  # auto = cuda, then mps, then cpu
    args = p.parse_args(argv)

    Handler.checkpoints_dir = args.checkpoints_dir
    Handler.device = pick_device(args.device)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"mini-gpt UI: http://{args.host}:{args.port}  (checkpoints in {args.checkpoints_dir}/)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
