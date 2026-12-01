# Kaggle training: exact steps

## What goes where

| Thing | Where it lives |
|---|---|
| `train.txt`, `val.txt` | **you upload** to a private Kaggle Dataset |
| Qwen3-1.7B-Base | **Kaggle downloads** from Hugging Face at runtime |
| LoRA adapter | **Kaggle writes** it, you download it |

You do **not** download the base model to your laptop for the Kaggle run, and
you do **not** upload it to Kaggle. Internet=On inside the notebook is enough.

---

## 1. Upload the corpus

On kaggle.com: **Datasets → New Dataset**.

- Upload `data/processed/train.txt` and `data/processed/val.txt`.
- Title: `linux-larpers-corpus`.
- Visibility: **Private**.
- Create.

The mount path will be something like `/kaggle/input/linux-larpers-corpus/`.
The training script auto-finds `train.txt` under `/kaggle/input`, so the exact
folder name does not matter.

## 2. Create the notebook

**Create → Notebook**, then:

- **Settings → Accelerator → GPU T4 x2**
- **Settings → Internet → On**
- **Add Input → Datasets → linux-larpers-corpus**

A plain notebook run uses **one** T4 by default. That is fine; 1.7B LoRA fits
in 16 GB. Using both T4s would need a DDP launch and is not worth it here.

## 3. Cell 1 — install

```python
# Kaggle ships an old torchao (0.10) that the latest peft rejects.
# We don't use torchao, so remove it.
!pip uninstall -y torchao
!pip install -q peft accelerate
```

**Important:** after uninstalling torchao, do **Run → Restart** (or
"Restart & Run All"). PEFT was already imported and cached the old torchao,
so just re-running the cell is not enough.

Kaggle already ships `torch`, `transformers`, and `datasets`. If you later get
`model type qwen3 not recognized`, run:

```python
!pip install -q -U transformers
```

## 4. Cell 2 — sanity check

```python
!nvidia-smi
!find /kaggle/input -name train.txt
```

You should see one T4 (16 GB) and the path to `train.txt`.

## 5. Cell 3 — paste and run the trainer

Paste the whole contents of [`train_lora.py`](train_lora.py) into a cell and
run it. It:

- loads `Qwen/Qwen3-1.7B-Base` from Hugging Face
- tokenizes and packs `train.txt` into 1024-token blocks
- adds a `\n` after every message so the model learns the line format
- trains a LoRA adapter for 2 epochs
- evaluates on `val.txt` after each epoch
- writes the adapter to `/kaggle/working/adapter/`

If you want to point it somewhere specific, edit near the top:

```python
DATA_DIR = Path("/kaggle/input/linux-larpers-corpus")
```

Expected time on one T4: roughly **2–3 hours** for 5M tokens × 2 epochs.
Watch the `loss` in the log; it should fall steadily, then flatten. The
`eval_loss` on `val.txt` should fall too. If `eval_loss` starts rising while
`loss` keeps falling, you are overfitting — stop earlier or lower `EPOCHS`.

## 6. Cell 4 — package the adapter

```python
!cd /kaggle/working && zip -r adapter.zip adapter -x 'adapter/checkpoints/*'
```

Download `adapter.zip` from the notebook's **Output** pane (right sidebar),
or download the files in `adapter/` individually. You need:

- `adapter_model.safetensors`
- `adapter_config.json`

The tokenizer files are harmless extra.

## Running unattended (safe to close the tab)

Interactive sessions die if your connection drops. For a long run, keep these
cells in the notebook:

1. `!pip uninstall -y torchao` + `!pip install -q peft accelerate`
2. the full `train_lora.py` cell
3. `!cd /kaggle/working && zip -r adapter.zip adapter -x 'adapter/checkpoints/*'`

Then use **Save Version → Save & Run All (Commit)**. That starts a fresh
background session, keeps running when you close the browser, and saves
`/kaggle/working` as the version's output. Kaggle emails you when it finishes.

The commit starts from a clean container, so it re-downloads Qwen and
re-tokenizes the corpus (a few extra minutes). That's fine. It also means
torchao is uninstalled before `peft` is ever imported, so the torchao error
does not come back.

Download `adapter.zip` from the **Versions** tab, not from the interactive
session.

## 7. Run it locally (4 GB GTX 1650 Ti)
Your system Python is 3.14; torch wheels may not exist yet. Use Python 3.12:

```bash
# once
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# unzip the adapter into out/adapter, then:
python scripts/sample.py --adapter out/adapter --load-4bit --interactive
```

### NixOS

`uv` from the curl installer, and the CPython it downloads, are generic-glibc
binaries and refuse to start ("Could not start dynamically linked executable").
Use nixpkgs' Python 3.12 instead, and run through `scripts/run.sh`: it adds
`libcuda.so.1` (driver) and `libstdc++.so.6` (needed by the torch wheels) to
the loader path, which NixOS does not search by default.

```bash
nix shell nixpkgs#python312 --command bash -c '
  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
'

./scripts/run.sh scripts/sample.py --adapter out/adapter --load-4bit --interactive
```

`--load-4bit` keeps the 1.7B model around ~1.1 GB, which fits 4 GB. The first
run downloads the base model from Hugging Face automatically.

Try a prompt with real server context:

```bash
./scripts/run.sh scripts/sample.py --adapter out/adapter --load-4bit \
  --prompt "erofs: what distro do you use
acme:"
```

End prompts with `name:` (no trailing space) to make that person answer. A
trailing space tokenizes as a lone `Ġ` token the model never saw, and it starts
emitting digits (`10/25`, `40%`) instead of words.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `train.txt not found` | `!find /kaggle/input -name train.txt`, then set `DATA_DIR` |
| `model type qwen3 not recognized` | `!pip install -q -U transformers` |
| `unexpected keyword argument 'warmup_ratio'` | use the current `train_lora.py`; it handles transformers 4.x and 5.x |
| `Found an incompatible version of torchao` | `!pip uninstall -y torchao`, then **restart the runtime** |
| CUDA out of memory | lower `BATCH` to 1, keep `GRAD_ACCUM=8` |
| Session died / 12 h limit | set `RESUME=True`, rerun; Trainer resumes from `adapter/checkpoints` |
| Adapter sounds generic | train another epoch, or add more channels to the corpus |
| Adapter repeats real messages verbatim | overfitting: fewer epochs, more `--dedupe` in the corpus |
