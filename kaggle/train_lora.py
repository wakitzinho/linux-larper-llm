#!/usr/bin/env python3
"""
LoRA continued-pretraining for Discord logs.  Designed to be pasted into a
Kaggle notebook (T4x2 / P100, 16 GB) but runs anywhere with a GPU.

Kaggle quickstart
-----------------
1. Upload data/processed/train.txt as a *private* Kaggle Dataset.
2. Notebook settings: Accelerator = GPU T4x2, Internet = On.
3. !pip install -q peft accelerate
4. Paste this file into a cell and run. Adjust DATA_DIR to your dataset path.

Outputs to OUT_DIR:
    adapter_model.safetensors   (~20-80 MB, download this)
    adapter_config.json
    tokenizer files
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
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


def load_corpus(tok):
    files = {"train": str(DATA_DIR / "train.txt")}
    if (DATA_DIR / "val.txt").exists():
        files["validation"] = str(DATA_DIR / "val.txt")

    ds = load_dataset("text", data_files=files)

    def tokenize(batch):
        return tok(batch["text"], add_special_tokens=False)

    ds = ds.map(tokenize, batched=True, remove_columns=["text"],
                num_proc=2, desc="tokenizing")

    def group(batch):
        # concatenate everything, then chop into BLOCK-sized chunks
        flat = sum(batch["input_ids"], [])
        n = (len(flat) // BLOCK) * BLOCK
        chunks = [flat[i:i + BLOCK] for i in range(0, n, BLOCK)]
        return {"input_ids": chunks, "labels": [c.copy() for c in chunks]}

    ds = ds.map(group, batched=True, num_proc=2, desc="packing")
    return ds


# ------------------------------------------------------------------- model ---

def build_model():
    dtype = torch.float16  # T4/P100: fp16. use bfloat16 on Ampere+ if you like
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
        trust_remote_code=True,
        attn_implementation="eager",  # safest across old Kaggle images
    )
    model.gradient_checkpointing_enable()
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
    ds = load_corpus(tok)
    print(ds)

    model = build_model()

    args = TrainingArguments(
        output_dir=str(OUT_DIR / "checkpoints"),
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_ratio=WARMUP,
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
