#!/usr/bin/env python3
"""
LoRA continued-pretraining for Discord logs.  Designed to be pasted into a
Kaggle notebook (T4x2 / P100, 16 GB) but runs anywhere with a GPU.

Kaggle quickstart
-----------------
1. Kaggle -> Datasets -> New Dataset. Upload `train.txt` and `val.txt` from
   `data/processed/` as a *private* dataset (name it e.g. `linux-larpers-corpus`).
2. New Notebook -> Add Input -> your dataset.
   Settings: Accelerator = GPU T4x2, Internet = On.
3. Cell:  !pip uninstall -y torchao ; !pip install -q peft accelerate
   (then Run -> Restart; the Kaggle image's old torchao breaks latest peft)
4. Cell:  !ls /kaggle/input      # check the mounted folder name
5. Paste this file into a cell and run. It auto-finds `train.txt` under
   /kaggle/input, or set DATA_DIR by hand.
6. When it finishes, download `/kaggle/working/adapter` (all files in it).
   Or run:  !cd /kaggle/working && zip -r adapter.zip adapter -x 'adapter/checkpoints/*'
   and download `adapter.zip` from the Output pane.

You do NOT upload the base model. Kaggle downloads Qwen3-1.7B-Base from
Hugging Face at runtime (Internet must be On). The model is ~3.4 GB in fp16.

T4x2 note: a plain notebook run uses ONE T4 by default. That is fine; a 1.7B
LoRA fits comfortably in 16 GB. Using both GPUs needs a torchrun/DDP launch
and is not worth the hassle for this corpus size.

Outputs to OUT_DIR:
    adapter_model.safetensors   (~20-80 MB, download this)
    adapter_config.json
    tokenizer files
"""

from __future__ import annotations

from pathlib import Path

import torch
import transformers
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

# ------------------------------------------------------------------- config ---

MODEL_NAME = "Qwen/Qwen3-1.7B-Base"
DATA_DIR = Path("/kaggle/input/linux-larpers-corpus")  # <- change me
OUT_DIR = Path("/kaggle/working/adapter")
RESUME = False  # True on a second session if you have a checkpoint

BLOCK = 1024          # tokens per training example
EPOCHS = 2.0
LR = 2e-4
BATCH = 2
GRAD_ACCUM = 8        # effective batch 16
WARMUP = 0.03
LOGGING = 20

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]

# --------------------------------------------------------------------- data ---

def build_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_corpus(tok, data_dir: Path):
    files = {"train": str(data_dir / "train.txt")}
    if (data_dir / "val.txt").exists():
        files["validation"] = str(data_dir / "val.txt")

    ds = load_dataset("text", data_files=files)

    def tokenize(batch):
        # Keep the newline that separated messages, so the model learns the
        # "name: message\n" line structure it will see at inference time.
        # No attention_mask: we pack whole blocks and the collator rebuilds it.
        return tok(
            [t + "\n" for t in batch["text"]],
            add_special_tokens=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )

    ds = ds.map(tokenize, batched=True, remove_columns=["text"],
                num_proc=2, desc="tokenizing")

    def group(batch):
        # concatenate everything, then chop into BLOCK-sized chunks.
        # Labels are created by DataCollatorForLanguageModeling (labels = input_ids).
        flat = sum(batch["input_ids"], [])
        n = (len(flat) // BLOCK) * BLOCK
        chunks = [flat[i:i + BLOCK] for i in range(0, n, BLOCK)]
        return {"input_ids": chunks}

    ds = ds.map(group, batched=True, num_proc=2, desc="packing")
    return ds


def resolve_data_dir() -> Path:
    """Use DATA_DIR, or auto-find train.txt under /kaggle/input."""
    if (DATA_DIR / "train.txt").exists():
        return DATA_DIR
    root = Path("/kaggle/input")
    hits = sorted(root.rglob("train.txt")) if root.exists() else []
    if hits:
        print(f"DATA_DIR not found, using {hits[0].parent}")
        return hits[0].parent
    raise FileNotFoundError(
        f"train.txt not found under {DATA_DIR} or /kaggle/input. "
        "Run `!ls /kaggle/input` and set DATA_DIR to the right folder."
    )


# ------------------------------------------------------------------- model ---

def build_model():
    dtype = torch.float16  # T4/P100: fp16. use bfloat16 on Ampere+ if you like
    # transformers 5.x renamed torch_dtype -> dtype
    dtype_kwargs = ({"dtype": dtype} if transformers.__version__.startswith("5.")
                    else {"torch_dtype": dtype})
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        attn_implementation="eager",  # safest across old Kaggle images
        **dtype_kwargs,
    )
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()  # required for LoRA + grad checkpointing
    model.config.use_cache = False

    lora = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model


# -------------------------------------------------------------------- main ---

def main() -> None:
    tok = build_tokenizer()
    data_dir = resolve_data_dir()
    print(f"corpus: {data_dir}")
    ds = load_corpus(tok, data_dir)
    print(ds)

    model = build_model()

    # transformers 5.x removed warmup_ratio; warmup_steps accepts a float
    # ratio there. Older 4.x still uses warmup_ratio.
    if transformers.__version__.startswith("5."):
        warmup_kwargs = {"warmup_steps": WARMUP}
    else:
        warmup_kwargs = {"warmup_ratio": WARMUP}

    args = TrainingArguments(
        output_dir=str(OUT_DIR / "checkpoints"),
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        logging_steps=LOGGING,
        save_strategy="epoch",
        eval_strategy="epoch" if "validation" in ds else "no",
        fp16=True,
        bf16=False,
        optim="adamw_torch",
        report_to="none",
        save_total_limit=2,
        dataloader_num_workers=2,
        seed=42,
        **warmup_kwargs,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds.get("validation"),
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False),
    )

    trainer.train(resume_from_checkpoint=RESUME)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    print(f"\nadapter written to {OUT_DIR}")

    # quick sanity sample
    model.config.use_cache = True
    model.eval()
    prompt = "alice: "
    ids = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=60, do_sample=True,
                             temperature=0.9, top_p=0.95,
                             repetition_penalty=1.1,
                             pad_token_id=tok.eos_token_id)
    print("\n--- sample ---")
    print(tok.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
