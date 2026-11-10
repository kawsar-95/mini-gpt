"""Sample text from a trained checkpoint.

    python generate.py checkpoints/cpu.pt --prompt "ROMEO:" --max-new-tokens 600
    python generate.py checkpoints/cpu.pt --temperature 0.8 --top-k 40 --seed 1

The sampling loop itself is LanguageModel.generate in model.py; this file wraps it with text
in, text out, and a command line. Every line says what it adds.
"""
import argparse  # reads the command-line flags

import torch  # tensors and seeding

from checkpoint import load_checkpoint  # rebuilds the model and vocabulary from a file
from model import pick_device  # cuda, mps or cpu


def generate_text(model, tokenizer, prompt="", max_new_tokens=500, temperature=1.0, top_k=None):
    """prompt -> prompt + continuation. An empty prompt starts from token 0 (a newline here)."""
    device = next(model.parameters()).device  # whichever device the model's weights live on
    # Encode the prompt to ids. With no prompt we start from a single token 0 (the newline),
    # the same way the video kicks off generation with a 1x1 tensor of zeros (00:32:30).
    ids = tokenizer.encode(prompt) if prompt else [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)  # (1, T): a batch of one sequence
    was_training = model.training  # remember the mode, so we can restore it afterwards
    model.eval()  # dropout off while sampling: "everything is fully enabled" (01:39:13)
    try:
        out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k)
    finally:
        model.train(was_training)  # put the model back as we found it, even if sampling failed
    return tokenizer.decode(out[0].tolist())  # the one sequence in the batch: ids -> text


def main(argv=None):
    p = argparse.ArgumentParser(description="Sample text from a trained mini-gpt checkpoint.")
    p.add_argument("checkpoint", help="file written by train.py, e.g. checkpoints/cpu.pt")
    p.add_argument("--prompt", default="", help="text to continue (default: start from a newline)")
    p.add_argument("--max-new-tokens", type=int, default=500)  # how many characters to add
    p.add_argument("--temperature", type=float, default=1.0, help="below 1 safer, above 1 wilder")
    p.add_argument("--top-k", type=int, default=None, help="sample only from the k likeliest chars")
    p.add_argument("--seed", type=int, default=None, help="fix it for repeatable text")
    p.add_argument("--device", default="auto")  # auto = cuda, then mps, then cpu
    args = p.parse_args(argv)  # parse and validate what the user typed

    if args.seed is not None:  # sampling is random; a seed makes it repeatable
        torch.manual_seed(args.seed)
    # rebuild the trained model and its vocabulary from the checkpoint file
    model, tokenizer, _ = load_checkpoint(args.checkpoint, pick_device(args.device))
    print(  # sample and print the text
        generate_text(
            model, tokenizer, args.prompt, args.max_new_tokens, args.temperature, args.top_k
        )
    )


if __name__ == "__main__":
    main()
