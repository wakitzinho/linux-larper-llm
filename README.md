# linux-larpers-dc-llm

Fine-tune a small language model on our Discord server's chat logs so it talks like the server.

**Status:** plan. Nothing trained yet.

**Budget:** $0 (Kaggle free tier for training, local CPU/4 GB GPU for inference).

---

## 1. What this actually is

A **continued-pretraining** run. Not instruction tuning, not RLHF, not "from scratch."

We take a small pretrained *base* model, keep training it with the ordinary next-token-prediction objective on a plain-text dump of our messages, and get a model that continues our conversations in our voice.

### The objective, concretely

```
input:  "alice: lol no\nbob: why\ncarol: because the "
target: "serv"   <- model must assign high probability to the actual next token
loss   = -log P("serv")
```

That's it. Every token is a target; the corpus labels itself. We do this over ~1024-token blocks, backprop, repeat.

### Why chat logs need no labels

A log file is already a sequence of `speaker: message` lines. The model learns "given these lines, what line comes next." At inference we prompt with a few real lines and let it continue. Per-user voices come for free because the username is in the text.

### From scratch vs. fine-tuning (the distinction that matters)

| | From scratch | Continued pretraining (this project) |
|---|---|---|
| Starting weights | random | pretrained on trillions of tokens |
| Must learn | spelling, grammar, English, format | only *our* style |
| Data needed | ~1B+ tokens to be coherent | 5–30M tokens is plenty |
| Result with 20M tokens | word salad that knows our in-jokes | convincing server parody |
| Cost | same | same |

Both use the identical loop. The only difference is where you start. "From scratch" is a fun side-quest (§9), not the main path.

---

## 2. Model choice

**Rule: use a `-Base` checkpoint, never `-Instruct`.** Instruct models are RLHF'd toward being helpful; they break character, add disclaimers, and refuse. Base models just continue text.

| Model | Params | Notes |
|---|---|---|
| **`Qwen/Qwen3-1.7B-Base`** | 1.7B | **Recommended.** Best coherence/derpiness balance. |
| `Qwen/Qwen3-0.6B-Base` | 0.6B | Fallback for the 4 GB laptop. Faster, dumber, funnier. |
| `HuggingFaceTB/SmolLM2-1.7B` | 1.7B | Alternative base, very clean. |
| `meta-llama/Llama-3.2-1B` | 1.2B | Good tokenizer, gated license. |
| `gpt2` (124M) | 124M | Only for the from-scratch side-quest. |

Tradeoff: bigger base = more coherent, less "deranged." For laughs, small wins. 1.7B is the sweet spot; drop to 0.6B if sampling is painfully slow locally.

Context: train at 1024 tokens. Discord threads are long, but 1024 is enough to capture a back-and-forth and keeps memory sane.

---

## 3. Hardware reality check

This machine: **GTX 1650 Ti, 4 GB VRAM**, no torch installed, Python 3.14.

- **Training here: no.** 4 GB won't hold a 1.7B LoRA run comfortably.
- **Inference here: yes.** 0.6B in 4-bit ≈ 400 MB of weights + KV cache. Fits. ~15–30 tok/s. 1.7B in 4-bit ≈ 1.1 GB, also fits, slower.
- **Python 3.14:** torch wheels may lag. Use `uv` to pin 3.12 for the local venv.

So the split is: **train on Kaggle, run locally.**

---

## 4. Kaggle setup

Free tier gives roughly **30 GPU-hours/week**, **12 h max per session**, ~16 GB VRAM (T4×2 or P100), ~20 GB disk. Verify current limits in the UI — they change.

Checklist:

1. Create a **private Kaggle Dataset** containing `train.txt` (and optionally `val.txt`). Datasets persist; notebook output does not.
2. New Notebook → **Settings → Accelerator: GPU T4×2**, **Internet: On**.
3. `!pip install -q peft accelerate`
4. Paste/run `kaggle/train_lora.py`.
5. Save the adapter to `/kaggle/working/`, then download it (or push to a private HF repo).

Constraints to design around:

- **12 h session cap.** A 1.7B LoRA over ~15M tokens × 2 epochs on a T4 is roughly 6–9 h. Keep the corpus ≤ ~15M tokens or plan checkpoint/resume across sessions (`resume_from_checkpoint=True`).
- **No persistent inference.** Kaggle is train-only. Download the ~50 MB adapter and run it at home.
- **fp16, not bf16.** T4/P100 are Turing/Pascal; bf16 is unsupported or slow.

---

## 5. Data pipeline

### 5.1 Export

Use **DiscordChatExporter** (Tyrrrz) → JSON, one file per channel.

> **ToS note:** exporting with a *user token* technically violates Discord's ToS. The clean route is a **bot token** in a server you control, or Discord's own "Request all of my data" (gives only *your* messages). For a private server with friends, a bot is easy and defensible.

Get **consent from the server** before doing this, and never publish the raw logs or a model that leaks them.

### 5.2 Convert

```bash
# first, see what is actually in the export
python scripts/discord_to_corpus.py --inspect \
    --input discord-exports/

# then build the corpus
python scripts/discord_to_corpus.py \
    --input discord-exports/ \
    --out-dir data/processed/ \
    --scrub-pii
```

What it does:

- streams the JSON, so an 800 MB export does not need several GB of RAM
- keeps only message types `Default` and `Reply`
- drops bot messages, empty/attachment-only messages, and link-only posts
- rewrites `<@123>` → `@nickname` (from the `mentions` array), `<@&123>` → `@role`,
  `<#123>` → `#channel`, `<:kek:456>` → `:kek:`, URLs → `<url>`
- strips zero-width junk, collapses all whitespace so each message is one line
- optional PII scrub: emails, IPv4 (and phones behind `--scrub-phone`)
- formats every message as one line: `username: content`
- sorts chronologically and holds out the **last 5% by time** as validation
- writes `train.txt`, `val.txt`, and `stats.json` (line/token counts, top authors)
- with `--jsonl`, also writes `messages.jsonl` with
  `{timestamp, author, content, reply_to, channel}` for each message

Useful flags: `--keep-bots`, `--drop-deleted`, `--mark-attachments`,
`--dedupe` (drop consecutive copypasta), `--keep-links`, `--keep-commands`.

Only these fields matter: `timestamp`, `type`, `author`, `content`, `mentions`,
`reference` (reply target), and `attachments`. Roles, colours, avatars, embeds,
reactions, stickers, and guild metadata are all discarded.

### 5.3 Sanity targets

| Metric | Target |
|---|---|
| Tokens | 5M–30M (below 2M it's too thin) |
| Val loss | should fall, then flatten |
| Leakage | grep the val set for lines the model memorizes verbatim |

Chronological split, not random — a random split lets the model see the future and inflates val scores.

### 5.4 Cleanup that matters

- **Dedupe** copypasta and bot spam, or the model will only produce copypasta.
- **Drop very short noise** (`lol`, `+1`) — keep some, but they dominate token counts.
- **Scrub PII before training**, not after. Adapters memorize.

---

## 6. Training

See `kaggle/train_lora.py`. Core config:

| Setting | Value | Why |
|---|---|---|
| LoRA rank `r` | 16 | plenty for style |
| `lora_alpha` | 32 | 2×r |
| target modules | `q,k,v,o,gate,up,down` | all linear layers |
| learning rate | 2e-4 | LoRA convention |
| epochs | 2 | 1 if corpus > 15M tokens |
| block size | 1024 | |
| batch | 2 × grad-accum 8 | effective 16 |
| precision | fp16 | T4 |
| scheduler | cosine, 3% warmup | |

Output: `out/adapter/` — a `adapter_model.safetensors` around 20–80 MB plus config.

### What "working" looks like

- **Underfit** (loss still dropping, output is generic English): train longer or raise LR.
- **Overfit** (loss ~0, output is verbatim real messages): cut epochs, add dropout, or dedupe harder.
- **Just right:** novel lines that are recognizably *this server*.

---

## 7. Sampling

```bash
python scripts/sample.py --adapter out/adapter --interactive
```

On NixOS use `./scripts/run.sh scripts/sample.py ...` instead — see
`kaggle/README.md` §7.

Suggested defaults for chat:

```
temperature        0.9
top_p              0.95
repetition_penalty 1.1
max_new_tokens     120
```

Prompt with 3–5 real lines so the model has context and speaker rhythm. Try seeding with a specific user's name to get their voice.

To get a *reply*, end the prompt with that speaker's name and a colon, **no
trailing space**: `"...\nbob:"`. The model then continues bob's line. A trailing
space is encoded as a bare `Ġ` token the model never saw while training, and it
falls into digit spam (`10/25`, `40%`, `2356798437`). In `--interactive` the
REPL does this for you and picks a random speaker from `data/processed/stats.json`
unless you pass `--reply-as NAME`.

---

## 8. Risks

- **Consent / privacy.** Real people, real names, real in-jokes. Keep the dataset and adapter private.
- **Memorization.** Small corpora + many epochs = verbatim regurgitation of real messages, including anything embarrassing. Scrub and keep epochs low.
- **Toxicity.** It will faithfully reproduce slurs and edgy humor if they're in the logs. That's the point of the exercise, but don't ship it publicly.
- **Discord ToS** on user-token exports (see §5.1).

---

## 9. Side-quest: GPT-2 from scratch

Genuinely fun, cheap, and a good sanity check on the concepts. `gpt2` config, random init, train on the same corpus. Expect: correct formatting and names, incoherent sentences. ~1–3 h on a 4090, or ~8 h on Kaggle. Not required for the main goal.

---

## 10. Repo layout

```
linux-larpers-dc-llm/
├── README.md                  <- this plan
├── requirements.txt           <- local inference env
├── discord-exports/           <- raw DiscordChatExporter JSON (gitignored)
├── data/
│   ├── raw/                   <- optional staging for exports (gitignored)
│   └── processed/             <- train.txt / val.txt / stats.json (gitignored)
├── scripts/
│   ├── discord_to_corpus.py   <- export -> corpus (streaming, --inspect)
│   ├── sample.py              <- local inference
│   └── run.sh                 <- NixOS launcher (library paths)
├── kaggle/
│   └── train_lora.py          <- training (paste into Kaggle)
└── out/                       <- adapter + samples (gitignored)
```

---

## 11. Order of operations

1. Get consent + set up a bot with message-content intent.
2. Export with DiscordChatExporter → `data/raw/*.json`.
3. Run `discord_to_corpus.py`, check token count and spot-read the output.
4. Upload `train.txt` as a private Kaggle Dataset.
5. Run `kaggle/train_lora.py` on a T4×2 session. Watch loss.
6. Download `adapter_model.safetensors`.
7. `python scripts/sample.py --adapter ... --interactive`. Laugh. Iterate on epochs/LR.

Total wall time: an afternoon of prep, one overnight Kaggle run, an evening of sampling.
