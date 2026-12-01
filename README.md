# Linux Larpers LLM

A small language model fine-tuned on the Linux Larpers Discord server. Give it a
few real messages and it continues the conversation in the server's own voice —
same usernames, same rhythm, same in-jokes.

It is a **base model with a LoRA adapter**, not a chatbot. It does not answer
questions or follow instructions; it predicts the next message.

```text
zinho.py: what distro do you use
random user idk: i use arch btw
you:
```

---

## Quick start

### What you need

| | Minimum | Comfortable |
|---|---|---|
| Python | 3.10–3.13 | 3.12 |
| RAM | 12 GB (CPU inference) | 16 GB |
| GPU | 4 GB+ VRAM with `--load-4bit` | 8 GB+ VRAM, fp16 |
| Disk | ~4 GB (base model + adapter) | |

Python 3.14 usually has no torch wheels yet — use 3.12 for the venv.

### 1. Install

```bash
git clone https://github.com/wakitzinho/linux-larper-llm.git
cd linux-larper-llm

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Get the adapter

The trained adapter is included in the repo at `out/adapter/` — about 67 MB
(`adapter_model.safetensors` plus `adapter_config.json`). A normal clone has
everything you need; there is no separate download step.

The adapter records its base model, so you do not need to download
`Qwen/Qwen3-1.7B-Base` yourself — the first run fetches it (~3.4 GB) from
Hugging Face automatically. If you would rather train it yourself, see
[`kaggle/README.md`](kaggle/README.md).

### 3. Chat with it

```bash
# CPU, or a GPU with enough VRAM
python scripts/sample.py --adapter out/adapter --interactive

# 4 GB GPU (GTX 1650 Ti and friends) — 4-bit base model
python scripts/sample.py --adapter out/adapter --load-4bit --interactive
```

Type messages as you would in Discord. Press **Enter on an empty line** to get a
reply from a random server regular; `Ctrl-D` quits. Prefix a line with `name:`
to speak as someone else, or pass `--me NAME`.

### 4. One-shot generation

```bash
python scripts/sample.py --adapter out/adapter --load-4bit \
  --prompt $'erofs: what distro do you use\nacme:'
```

Use `--prompt-file prompt.txt` for anything longer. End the prompt with a
speaker and a colon to make that person reply.

### NixOS

`scripts/run.sh` fixes the loader paths that pip's torch wheels expect but NixOS
does not provide:

```bash
nix shell nixpkgs#python312 --command bash -c '
  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
'
./scripts/run.sh scripts/sample.py --adapter out/adapter --load-4bit --interactive
```

### Use it from Python

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3-1.7B-Base"
adapter = "out/adapter"
tok = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(
    base_id, torch_dtype="float16", device_map="auto"
)
model = PeftModel.from_pretrained(model, adapter).eval()

prompt = "erofs: what distro do you use\nacme:"
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(
    **inputs,
    max_new_tokens=120,
    do_sample=True,
    temperature=0.9,
    top_p=0.95,
    repetition_penalty=1.1,
    pad_token_id=tok.eos_token_id,
)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### The one rule: no trailing space

End the prompt with `name:`, **without a space or newline after the colon**.
That tells the model to continue that speaker's message. A trailing space
tokenizes as a bare `Ġ` token the model never saw in training, and it collapses
into digit spam (`10/25`, `40%`, `2356798437`). The interactive REPL handles this
for you.

---

## Specifications

### Model

| | |
|---|---|
| Base model | [`Qwen/Qwen3-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-1.7B-Base) |
| Parameters | 1.7B (28 layers, 2048 hidden, 16 heads / 8 KV heads) |
| Vocabulary | 151,936 tokens |
| Native context | 32,768 tokens |
| **Trained context** | **1,024 tokens** — stay near this; longer prompts degrade |
| Adaptation | LoRA, rank 16, alpha 32, dropout 0.05 |
| Target modules | `q, k, v, o, gate, up, down` projections |
| Trainable parameters | ~17.4M (≈1.0% of the base) |
| Adapter size | ~67 MB (`adapter_model.safetensors`, fp32) |
| Format | PEFT / `transformers` |
| Precision | fp16, or nf4 4-bit with `--load-4bit` |
| License | Base model's license applies; the adapter and data are not public |

Qwen3-1.7B-Base is a plain base checkpoint. Do **not** swap in an `-Instruct`
model: RLHF'd models break character, add disclaimers, and refuse. The adapter
must sit on the exact base it was trained on.

### Training

| | |
|---|---|
| Objective | Continued pretraining (next-token prediction) |
| Data | `#general` export — 478,651 messages |
| Corpus | 454,718 train lines / ~4.75M tokens; 23,933 val lines |
| Split | Chronological holdout, last 5% |
| Epochs | 2 |
| Block size | 1,024 tokens |
| Batch | 2 × grad-accum 8 (effective 16) |
| Learning rate | 2e-4, cosine, 3% warmup |
| Hardware | 1× Kaggle T4 (16 GB), fp16 |
| Wall time | ~2–3 h |

The corpus was one channel, so the model knows that channel's regulars and
running jokes. Adding more channels is the easiest way to broaden it.

### Sampling defaults

| Setting | Value |
|---|---|
| `temperature` | 0.9 |
| `top_p` | 0.95 |
| `repetition_penalty` | 1.1 |
| `max_new_tokens` | 120 |

Prompt with 3–5 real lines so the model has context and speaker rhythm. Lower
the temperature for more coherent output, raise it for more chaos.

---

## What it is good and bad at

**Good at:** continuing a conversation, mimicking individual users, producing
novel lines that are recognizably *this server*.

**Bad at:** answering questions, following instructions, staying on topic,
knowing facts, writing more than a message or two, and anything after 1,024
tokens of context. It will also reproduce the server's language, including
slurs and edgy humor, because that is what the logs contain.

Signs to tune:

- **Underfit** — loss still falling, output is generic English: train longer or raise LR.
- **Overfit** — loss near 0, output is verbatim real messages: fewer epochs or more dedupe.
- **Just right** — novel lines in the server's voice.

---

## How it works

Standard continued pretraining. Every `username: message` line is one training
example; the model learns to predict the next token, and the corpus labels
itself. Usernames are part of the text, so per-user voices come for free.

```text
input:  "alice: lol no\nbob: why\ncarol: because the "
target: "serv"        loss = -log P("serv")
```

Only the adapter is trained, so the run fits in a free Kaggle T4 and the output
is a 67 MB file instead of a 3.4 GB model.

The data pipeline (`scripts/discord_to_corpus.py`) streams a DiscordChatExporter
JSON export and writes `train.txt` / `val.txt` / `stats.json`. It keeps normal
messages and replies, drops bots and link-only posts, rewrites mentions and
custom emoji, collapses each message to one line, optionally scrubs emails/IPs,
and holds out the last 5% by time as validation. Chronological splitting matters
— a random split lets the model see the future and inflates validation scores.

```bash
python scripts/discord_to_corpus.py --inspect --input discord-exports/
python scripts/discord_to_corpus.py \
    --input discord-exports/ --out-dir data/processed/ --scrub-pii
```

Useful flags: `--keep-bots`, `--drop-deleted`, `--mark-attachments`, `--dedupe`,
`--keep-links`, `--keep-commands`, `--jsonl`.

> **Discord ToS:** exporting with a *user token* technically violates Discord's
> ToS. Use a **bot token** in a server you control. Get consent from the server
> before exporting, and never publish the raw logs.

---

## Retraining

Training happens on Kaggle; this machine only runs inference. The short version:

1. Convert an export with `scripts/discord_to_corpus.py`.
2. Upload `train.txt` and `val.txt` as a **private** Kaggle Dataset.
3. Run [`kaggle/train_lora.py`](kaggle/train_lora.py) in a T4 notebook
   (Internet on: `!pip uninstall -y torchao && !pip install -q peft accelerate`).
4. Download the adapter and sample locally.

Full step-by-step instructions, hyperparameters, unattended runs, and
troubleshooting are in [`kaggle/README.md`](kaggle/README.md).

---

## Repo layout

```text
linux-larper-llm/
├── README.md                  <- this file
├── requirements.txt           <- local inference env
├── discord-exports/           <- raw DiscordChatExporter JSON (gitignored)
├── data/
│   ├── raw/                   <- optional staging (gitignored)
│   └── processed/             <- train.txt / val.txt / stats.json (gitignored)
├── scripts/
│   ├── discord_to_corpus.py   <- export -> corpus (streaming, --inspect)
│   ├── sample.py              <- local inference
│   └── run.sh                 <- NixOS launcher (library paths)
├── kaggle/
│   ├── README.md              <- training walkthrough
│   └── train_lora.py          <- training script (paste into Kaggle)
└── out/
    └── adapter/               <- trained LoRA adapter (committed)
```

---

## Privacy and risks

- **Consent.** These are real people's messages. The raw corpus stays private;
  the adapter is shared in this repo for server members. Don't redistribute it
  outside the community without consent.
- **Memorization.** Small corpora plus multiple epochs can regurgitate real
  messages verbatim. Scrub before training and keep epochs low.
- **Toxicity.** It faithfully reproduces whatever is in the logs. Don't run it
  as a public-facing bot.
- **No warranty.** It is a parody of a Discord server, not an assistant.
