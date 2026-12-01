---
base_model: Qwen/Qwen3-1.7B-Base
library_name: peft
pipeline_tag: text-generation
language:
- en
tags:
- base_model:adapter:Qwen/Qwen3-1.7B-Base
- lora
- transformers
- discord
- chat
---

# Linux Larpers LLM

A LoRA adapter for [`Qwen/Qwen3-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-1.7B-Base)
continued-pretrained on the Linux Larpers Discord server. Give it a few real
messages and it continues the conversation in the server's voice.

It is **not an instruct model**. It does not answer questions or follow
commands — it predicts the next line of chat.

```text
erofs: what distro do you use
acme: i use arch btw
you:
```

> ⚠️ **Private data.** Trained on real messages from real people. This adapter is
> shared with the server community; don't redistribute it externally, and don't
> post outputs that identify members without consent.

## Quick start

```bash
pip install "transformers>=4.51" "peft>=0.14" accelerate
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3-1.7B-Base"
adapter = "linux-larpers-dc-llm"      # this repo, or a local path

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

Wrap `model.generate` in `with torch.no_grad():` if memory is tight. For a 4 GB
GPU, load the base in 4-bit (`pip install bitsandbytes`):

```python
from transformers import BitsAndBytesConfig

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype="float16",
    bnb_4bit_quant_type="nf4",
)
model = AutoModelForCausalLM.from_pretrained(
    base_id, quantization_config=bnb, device_map="auto"
)
```

### Prompting rule

End the prompt with `speaker:`, **no trailing space or newline**. The model then
continues that person's message. A trailing space becomes a bare `Ġ` token that
never appeared in training, and generation collapses into digit spam
(`10/25`, `40%`). Prompt with 3–5 real lines for the best results, and stay near
1,024 tokens of context.

`transformers` can also chat-format the prompt for you, but the corpus is plain
`name: message` lines, so raw text works better than a chat template.

## Specifications

| | |
|---|---|
| Base model | `Qwen/Qwen3-1.7B-Base` |
| Parameters | 1.7B (28 layers, 2048 hidden, 16 heads / 8 KV heads) |
| Vocabulary | 151,936 tokens |
| Native context | 32,768 tokens |
| **Trained context** | **1,024 tokens** |
| Adapter type | LoRA (`peft_type: LORA`) |
| Rank / alpha / dropout | 16 / 32 / 0.05 |
| Target modules | `q, k, v, o, gate, up, down` projections |
| Trainable parameters | ~17.4M (≈1.0% of the base) |
| Adapter size | ~67 MB (`adapter_model.safetensors`, fp32) |
| Precision | fp16, or nf4 4-bit |
| Sampling defaults | temp 0.9, top_p 0.95, repetition penalty 1.1, 120 new tokens |

## Training

| | |
|---|---|
| Objective | Continued pretraining (causal LM, next token) |
| Data | One Discord channel (`#general`), 478,651 messages |
| Corpus | 454,718 train lines / ~4.75M tokens; 23,933 val lines |
| Validation | Last 5% of messages by time (chronological, not random) |
| Epochs | 2 |
| Block size | 1,024 tokens |
| Batch | 2 × gradient accumulation 8 (effective 16) |
| Learning rate | 2e-4, cosine schedule, 3% warmup |
| Hardware | 1× Tesla T4 (16 GB), fp16 |
| Framework | `transformers` + `peft`, `torch` |

Each training example is a packed sequence of `username: message` lines. Every
token is a label, so no annotation was needed. Usernames are part of the text,
which is why the adapter can imitate individual members.

## Intended use

- Parodying and continuing Linux Larpers conversations.
- Studying small-scale continued pretraining on chat logs.

**Out of scope:** factual assistance, instruction following, customer-facing
chat, moderation, or anything where a wrong or offensive answer matters.

## Limitations

- **Short context.** Trained at 1,024 tokens; long prompts drift and repeat.
- **Memorization.** Small corpora plus 2 epochs can reproduce real messages
  verbatim, including personal information.
- **Toxic language.** It reproduces the server's humor, slurs, and edgy content
  faithfully. That is the point of the project, not a bug — do not deploy it.
- **No facts or reasoning.** It is a 1.7B base model with a style adapter.
- **Channel-specific.** It knows one channel's regulars and running jokes, not
  the whole server.

## Evaluation

No formal benchmark. Quality is judged by reading samples:

- **Underfit:** generic English, loss still falling — train longer or raise LR.
- **Overfit:** verbatim real messages — fewer epochs or more deduplication.
- **Good:** novel lines that are recognizably from this server.

## Ethical notes

Consent was obtained for the server. The raw corpus stays private and is not
published with this repo. Do not redistribute the adapter outside the community
or publish memorized messages, and follow Discord's Terms of Service when
exporting logs (a bot token in a server you control; user-token exports are
against the ToS).

## Framework versions

- PEFT 0.21.2
- Transformers 4.51+
- PyTorch 2.4+
