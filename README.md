# Neural Translator — English to Hindi NMT (IndicTrans2 + LoRA)

A B.Tech portfolio project that builds an English → Hindi Neural Machine
Translation system using the pretrained **IndicTrans2** Transformer model,
fine-tuned with **LoRA (Low-Rank Adaptation)**, and deployed with
**Streamlit**.

The whole codebase is written with **plain Python functions only** — no
classes, no OOP, no design patterns — so it's easy to read, explain, and
walk through in an interview.

---

## 1. Project Overview

```
English Sentence
       ↓
IndicTrans2 Transformer (pretrained)
       ↓
Hindi Translation
```

Steps in this project:

1. Load and clean the English-Hindi dataset (CSV format).
2. Test the **base pretrained** IndicTrans2 model (baseline).
3. Fine-tune it using **LoRA** on the dataset.
4. Compare Base model vs LoRA model using BLEU and chrF scores.
5. Serve both models through a simple **Streamlit** app.

---

## 2. Architecture

IndicTrans2 is a Transformer **encoder-decoder** model:

- **Encoder** reads the English sentence and builds a contextual
  representation of it using self-attention.
- **Decoder** generates the Hindi sentence word by word, using
  self-attention (on what it has generated so far) and cross-attention
  (on the encoder's output).
- **Beam search** is used at translation time to pick the best output
  sequence instead of just the greedy one.

**LoRA fine-tuning**: instead of updating all 200M parameters of the base
model, LoRA freezes the original weights and adds small trainable
low-rank matrices inside the attention layers (`q_proj`, `k_proj`,
`v_proj`, `out_proj`). This means:

- Much less GPU memory needed.
- Much faster training.
- Only a few MB adapter file needs to be saved (not the whole model).

---

## 3. Dataset

**Source**: IIT Bombay English-Hindi Parallel Corpus
(`cfilt/iitb-english-hindi` on HuggingFace).

The dataset is converted into a simple CSV format:

```
english,hindi
I am learning AI,मैं AI सीख रहा हूं
```

`data/train.csv` in this repo has a small sample so the project can be
tested quickly. When you run `train.py`, it will automatically download
the full IIT Bombay dataset from HuggingFace (if `data/train.csv` doesn't
already exist) and convert it to this CSV format — **no manual dataset
upload needed**.

### Preprocessing functions (in `train.py`)

- `load_data()` — reads the CSV into a pandas DataFrame.
- `clean_text()` — strips extra whitespace from each sentence.
- `prepare_dataset()` — removes empty rows, removes duplicate sentence
  pairs, and splits the data into train/validation sets.

---

## 4. Model Details

**Base model**: `ai4bharat/indictrans2-en-indic-dist-200M`
(a distilled, 200M parameter version of IndicTrans2 — light enough to
fine-tune on a free Colab GPU).

Sentences are pre/post-processed using the official `IndicProcessor` from
the `IndicTransToolkit` package, which adds the required language tags
(`eng_Latn` for English, `hin_Deva` for Hindi) and handles
script-specific normalization.

**LoRA configuration** (`train.py`):

```python
r = 8
lora_alpha = 16
lora_dropout = 0.05
target_modules = ["q_proj", "k_proj", "v_proj", "out_proj"]
```

---

## 5. Training Process

Training uses a **simple PyTorch loop** (no HuggingFace `Trainer` class,
so every step is visible and easy to explain):

1. Load the pretrained model and tokenizer.
2. Wrap the model with a LoRA adapter (`apply_lora()`).
3. For each epoch:
   - Loop over the training data in small batches.
   - Encode English + Hindi sentences into tensors.
   - Forward pass through the model (loss is cross entropy, computed
     internally by the HuggingFace model).
   - Backward pass + `AdamW` optimizer step.
   - After each epoch, check validation loss.
4. Save **only the LoRA adapter** (a few MB), not the full 200M model.

```bash
python train.py --epochs 2 --batch_size 8 --learning_rate 1e-4
```

The adapter is saved to `models/lora_adapter/`.

---

## 6. Evaluation

`evaluate.py` compares:

- **Base IndicTrans2** (no fine-tuning)
- **LoRA fine-tuned IndicTrans2**

on the validation split, using:

- **BLEU** (n-gram precision, via `sacrebleu`)
- **chrF** (character n-gram F-score, via `sacrebleu`)

It also prints a few sample translations side by side (English, reference
Hindi, base model output, LoRA model output) and saves everything to
`results/metrics.json`.

```bash
python evaluate.py --max_samples 50
```

Example output shape (`results/metrics.json`):

```json
{
  "num_samples": 50,
  "base_model": {"bleu": 21.4, "chrf": 45.8},
  "lora_model": {"bleu": 25.9, "chrf": 49.6},
  "sample_translations": [ ... ]
}
```

(Real numbers depend on your dataset size and training run.)

---

## 7. Inference

`inference.py` provides three simple functions:

- `load_model(use_lora=True/False)` — loads either the base model or
  base model + LoRA adapter.
- `translate_text(text, ...)` — translates a single sentence.
- `translate_batch(text_list, ...)` — translates a list of sentences.

```bash
python inference.py --text "How are you today" --use_lora
```

---

## 8. Streamlit Demo

`app.py` gives a simple web interface:

- Text box to enter an English sentence.
- Radio buttons to pick **Base Model** or **LoRA Model**.
- Translate button.
- Displays the English input and Hindi output.

```bash
streamlit run app.py
```

---

## 9. Installation

```bash
git clone <this-repo>
cd Neural_Translator

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

---

## 10. Deployment Notes (GitHub + Streamlit Cloud)

- The **base IndicTrans2 model is NOT included in this repo** — it is
  downloaded automatically from HuggingFace the first time the app runs
  (`AutoModelForSeq2SeqLM.from_pretrained(...)`).
- Only the small **LoRA adapter** (in `models/lora_adapter/`) needs to be
  committed to GitHub — it's just a few MB, unlike the full model.
- To deploy on **Streamlit Cloud**:
  1. Push this repo to GitHub (make sure `models/lora_adapter/` with your
     trained adapter files is included, or train fresh in a setup step).
  2. Connect the repo on [share.streamlit.io](https://share.streamlit.io).
  3. Set the main file to `app.py`.
  4. Streamlit Cloud will install `requirements.txt` and download the
     base model automatically on first run.

---

## 11. Project Structure

```
Neural_Translator/
│
├── app.py                # Streamlit web app
├── train.py               # data prep + LoRA fine-tuning
├── inference.py            # load_model / translate_text / translate_batch
├── evaluate.py             # BLEU / chrF comparison, base vs LoRA
├── requirements.txt
├── README.md
│
├── data/
│    └── train.csv          # english,hindi sample data (auto-downloaded if missing)
│
├── models/
│    └── lora_adapter/       # trained LoRA adapter (created by train.py)
│
└── results/
     └── metrics.json        # evaluation results (created by evaluate.py)
```

---

## 12. Why This Project Is a Good Portfolio Piece

- Uses a **real, modern Transformer model** (IndicTrans2) instead of
  training from scratch.
- Demonstrates **parameter-efficient fine-tuning (LoRA)** — a widely
  used technique in real-world NLP/LLM engineering.
- Has a clear **baseline vs fine-tuned comparison** with standard MT
  metrics (BLEU, chrF).
- Simple, function-based code that's easy to explain line by line in an
  interview — no hidden complexity from classes or design patterns.
- Fully deployable as a live demo via Streamlit.
