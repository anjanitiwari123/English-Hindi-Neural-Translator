# 🌐 Neural Translator — English to Hindi NMT (IndicTrans2 + LoRA)

A B.Tech portfolio project that builds an **English → Hindi Neural Machine Translation system** using the pretrained **IndicTrans2 Transformer (200M)** model, fine-tuned with **LoRA (Low-Rank Adaptation)** and deployed using **Streamlit**.

🚀 **Live Demo:**  
https://english-hindi-neural-translator-at1.streamlit.app/

---

# 📌 Project Workflow

```
English-Hindi Dataset
        ↓
Data Cleaning
        ↓
Base IndicTrans2 Evaluation
        ↓
LoRA Fine-tuning
        ↓
Base vs LoRA Comparison
        ↓
Streamlit Deployment
```

---

# 🧠 Architecture

IndicTrans2 follows a Transformer Encoder-Decoder architecture.

```
English Sentence
        ↓
Transformer Encoder
        ↓
Context Representation
        ↓
Transformer Decoder
        ↓
Hindi Translation
```

### Encoder
- Reads English input sentence.
- Uses self-attention to understand context.

### Decoder
- Generates Hindi translation token by token.
- Uses:
  - Self Attention
  - Cross Attention

Beam Search is used during inference to generate better translations.

---

# 🚀 LoRA Fine-Tuning

Instead of updating all 200M parameters of IndicTrans2, LoRA freezes the original weights and adds small trainable matrices.

Mathematically:

```
W_new = W + ΔW
```

where:

```
ΔW = B × A
```

Only LoRA parameters are trained.

### LoRA Applied Layers:

```
q_proj
k_proj
v_proj
out_proj
```

Configuration:

```python
r = 8
lora_alpha = 16
lora_dropout = 0.05
task_type = "SEQ_2_SEQ_LM"
```

Advantages:

- Less GPU memory
- Faster training
- Smaller adapter size
- Maintains pretrained knowledge

---

# 📂 Dataset

Dataset:

**IIT Bombay English-Hindi Parallel Corpus**

Source:

```
cfilt/iitb-english-hindi
```

Example:

```
english,hindi

I am learning AI,
मैं AI सीख रहा हूं
```

### Preprocessing:

- Remove empty sentences
- Remove duplicates
- Clean whitespace
- Train-validation split

Functions:

```
load_data()
clean_text()
prepare_dataset()
```

---

# 🤖 Model Details

Base Model:

```
ai4bharat/indictrans2-en-indic-dist-200M
```

Type:

```
Transformer Encoder-Decoder
```

Parameters:

```
200M
```

Libraries:

```
Python
PyTorch
HuggingFace Transformers
PEFT
IndicTransToolkit
Streamlit
```

---

# 🔥 Training Pipeline

Training is implemented using a custom PyTorch loop.

Steps:

1. Load pretrained IndicTrans2
2. Apply LoRA adapter
3. Tokenize English-Hindi pairs
4. Forward pass
5. Calculate Cross Entropy Loss
6. Backpropagation
7. AdamW optimizer update
8. Validation
9. Save LoRA adapter


Training command:

```bash
python train.py \
--epochs 3 \
--batch_size 8 \
--learning_rate 2e-4
```

Saved adapter:

```
models/lora_adapter/
```

---

# 📊 Evaluation

Base model and LoRA model are compared using:

## BLEU Score

Measures n-gram similarity between generated and reference translation.


## chrF Score

Character level translation similarity.

Command:

```bash
python evaluate.py --max_samples 500
```

---

# 📈 Results

Evaluation performed on:

```
500 validation sentences
```

| Model | BLEU | chrF |
|---|---|---|
| Base IndicTrans2 | 18.45 | 38.16 |
| LoRA Fine-tuned | 23.24 | 44.71 |


Improvement:

```
BLEU:
18.45 → 23.24


chrF:
38.16 → 44.71
```

---

# ⚡ Inference

`inference.py` provides:

### Load Model

```python
load_model(use_lora=True)
```

Loads:

- Base IndicTrans2
- Base + LoRA Adapter


### Single Translation

```python
translate_text()
```


### Batch Translation

```python
translate_batch()
```

Example:

```bash
python inference.py \
--text "I love India" \
--use_lora
```

---

# 🌐 Streamlit Application

Features:

- English input
- Hindi translation output
- Base model selection
- LoRA model selection
- Real-time inference


Run:

```bash
streamlit run app.py
```

---

# 📁 Project Structure

```
Neural_Translator/

│
├── app.py
│
├── train.py
│
├── inference.py
│
├── evaluate.py
│
├── requirements.txt
│
├── README.md
│
├── data/
│     └── train.csv
│
├── models/
│     └── lora_adapter/
│
└── results/
      └── metrics.json
```

---

# 🛠 Installation

```bash
git clone <repository-url>

cd Neural_Translator

pip install -r requirements.txt
```

Run:

```bash
streamlit run app.py
```

---

# ☁️ Deployment

Live deployment using:

```
GitHub
      ↓
Streamlit Cloud
      ↓
Install Dependencies
      ↓
Download IndicTrans2 Model
      ↓
Load LoRA Adapter
      ↓
Translation Application
```

Live Demo:

https://english-hindi-neural-translator-at1.streamlit.app/

---

# ⭐ Why This Project is Portfolio Worthy

- Uses real Transformer architecture
- Demonstrates LoRA Parameter Efficient Fine-Tuning
- Shows understanding of Attention mechanism
- Includes Base vs Fine-tuned comparison
- Uses BLEU and chrF evaluation
- Fully deployed NLP application

Suitable for:

- NLP Engineer
- AI Engineer
- Machine Learning Engineer
- Data Scientist roles
