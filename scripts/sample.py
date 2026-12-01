#!/usr/bin/env python3
"""
Local inference for a LoRA-tuned chat model.

    python scripts/sample.py --adapter out/adapter --interactive
    python scripts/sample.py --adapter out/adapter --prompt "alice: lol no\nbob: why"
    python scripts/sample.py --adapter out/adapter --load-4bit --model Qwen/Qwen3-0.6B-Base

To get a reply, end the prompt with a speaker and no space, e.g.
"...\nbob:" — the model then continues bob's message. Ending with a trailing
space or newline makes it start a fresh line instead, and a bare trailing
space is a token it never saw in training (it degenerates into digit spam).

The adapter's config records its base model, so --model is usually unnecessary.
--load-4bit needs `bitsandbytes` and a CUDA GPU; it is the only way 1.7B fits
comfortably in 4 GB.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="path to saved LoRA adapter")
    ap.add_argument("--model", default=None, help="override base model id")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--me", default="you",
                    help="name to post as when a typed line has no 'name: ' prefix")
    ap.add_argument("--reply-as", default=None,
                    help="name the model should answer as (default: random author "
                         "from data/processed/stats.json)")
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    return ap.parse_args()


def load(args):
    from peft import PeftModel

    base_id = args.model
    if base_id is None:
        import json
        cfg = Path(args.adapter) / "adapter_config.json"
        base_id = json.loads(cfg.read_text())["base_model_name_or_path"]
    print(f"base model: {base_id}", file=sys.stderr)

    tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs = dict(trust_remote_code=True, device_map="auto")
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
    else:
        import transformers
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        # transformers 5.x renamed torch_dtype -> dtype
        if transformers.__version__.startswith("5."):
            kwargs["dtype"] = dtype
        else:
            kwargs["torch_dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(base_id, **kwargs)
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    return tok, model


def generate(tok, model, prompt, args, single_line=False):
    ids = tok(prompt, return_tensors="pt").to(model.device)
    kwargs = {}
    if single_line:
        # Every corpus line is one message, so stop at the first newline
        # instead of letting the model run on into other speakers.
        kwargs["stop_strings"] = ["\n"]
        kwargs["tokenizer"] = tok
    with torch.no_grad():
        out = model.generate(
            **ids,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            pad_token_id=tok.eos_token_id,
            **kwargs,
        )
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


def speaker_prefix(line):
    """True if the line already looks like 'name: message'."""
    return bool(re.match(r"^[^\s:][^:]{0,39}:\s", line))


def load_authors():
    """Top speakers from the corpus stats, used to pick who answers you."""
    stats = Path(__file__).resolve().parent.parent / "data/processed/stats.json"
    try:
        data = json.loads(stats.read_text())
    except (OSError, ValueError):
        return []
    return [a for a, _ in data.get("top_authors", [])
            if a and a != "Deleted User"]


def repl(tok, model, args):

    authors = load_authors()
    history: list[str] = []
    while True:
        try:
            line = input("> ")
        except EOFError:
            break
        if line.strip():
            text = line.rstrip()
            if not speaker_prefix(text):
                text = f"{args.me}: {text}"
            history.append(text)
            continue
        if not history:
            continue
        responder = args.reply_as or (
            random.choice([a for a in authors if a != args.me])
            if any(a != args.me for a in authors) else "friend"
        )
        # No trailing newline: this tells the model to continue THIS speaker's
        # line, i.e. answer, rather than start a new speaker. No trailing space
        # either: the tokenizer would split it into a bare "Ġ" token, which the
        # model never saw in training and which collapses it into digit spam.
        prompt = "\n".join(history[-12:]) + "\n" + responder + ":"
        out = generate(tok, model, prompt, args, single_line=True).strip()
        if not out:
            out = "(says nothing)"
        print(f"{responder}: {out}\n")
        history.append(f"{responder}: {out}")


def main():
    args = parse_args()
    tok, model = load(args)

    if args.interactive:
        repl(tok, model, args)
        return

    prompt = args.prompt
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text()
    if not prompt:
        prompt = "alice:"
    out = generate(tok, model, prompt, args)
    # If the prompt stopped mid-line ("bob:"), echo that speaker so the output
    # reads as a message instead of a dangling continuation.
    last = prompt.splitlines()[-1] if prompt.splitlines() else ""
    if last.endswith(":") and not prompt.endswith(":\n"):
        print(last + out)
    else:
        print(out)


if __name__ == "__main__":
    main()
