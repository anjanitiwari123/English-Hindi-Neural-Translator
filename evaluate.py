"""
evaluate.py

Compares the base IndicTrans2 model against the LoRA fine-tuned model.
Calculates BLEU and chrF scores using sacrebleu, and shows a few
sample translations side by side.

No classes used. Only simple functions.

Run:
    python evaluate.py
"""

import json
import argparse

import pandas as pd
import sacrebleu

from train import load_data, prepare_dataset
from inference import load_model, translate_batch

RESULTS_PATH = "results/metrics.json"


# ---------------------------------------------------------
# CALCULATE METRICS
# ---------------------------------------------------------
def calculate_bleu(predictions, references):
    """Calculates corpus BLEU score using sacrebleu."""
    score = sacrebleu.corpus_bleu(predictions, [references])
    return round(score.score, 2)


def calculate_chrf(predictions, references):
    """Calculates corpus chrF score using sacrebleu."""
    score = sacrebleu.corpus_chrf(predictions, [references])
    return round(score.score, 2)


# ---------------------------------------------------------
# SHOW SAMPLE TRANSLATIONS
# ---------------------------------------------------------
def show_samples(english_list, reference_list, base_preds, lora_preds, num_samples=5):
    """Prints a few example translations for quick comparison."""
    print("\n=== Sample Translations ===")
    for i in range(min(num_samples, len(english_list))):
        print(f"\nEnglish     : {english_list[i]}")
        print(f"Reference   : {reference_list[i]}")
        print(f"Base Model  : {base_preds[i]}")
        print(f"LoRA Model  : {lora_preds[i]}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Evaluate base vs LoRA fine-tuned model")
    parser.add_argument("--max_samples", type=int, default=50,
                         help="Number of validation sentences to evaluate on")
    args = parser.parse_args()

    # reuse the same cleaning / split logic used for training
    df = load_data()
    _, val_df = prepare_dataset(df)
    val_df = val_df.head(args.max_samples)

    english_list = list(val_df["english"])
    reference_list = list(val_df["hindi"])
    print(f"Evaluating on {len(english_list)} validation sentences")

    # ---- base model ----
    print("\nLoading base model ...")
    base_model, base_tok, base_proc, base_device = load_model(use_lora=False)
    print("Translating with base model ...")
    base_preds = translate_batch(english_list, base_model, base_tok, base_proc, base_device)

    # ---- LoRA fine-tuned model ----
    print("\nLoading LoRA fine-tuned model ...")
    lora_model, lora_tok, lora_proc, lora_device = load_model(use_lora=True)
    print("Translating with LoRA model ...")
    lora_preds = translate_batch(english_list, lora_model, lora_tok, lora_proc, lora_device)

    # ---- calculate metrics ----
    base_bleu = calculate_bleu(base_preds, reference_list)
    base_chrf = calculate_chrf(base_preds, reference_list)

    lora_bleu = calculate_bleu(lora_preds, reference_list)
    lora_chrf = calculate_chrf(lora_preds, reference_list)

    print("\n=== Final Scores ===")
    print(f"Base Model  -> BLEU: {base_bleu}  chrF: {base_chrf}")
    print(f"LoRA Model  -> BLEU: {lora_bleu}  chrF: {lora_chrf}")

    show_samples(english_list, reference_list, base_preds, lora_preds)

    # ---- save results ----
    results = {
        "num_samples": len(english_list),
        "base_model": {"bleu": base_bleu, "chrf": base_chrf},
        "lora_model": {"bleu": lora_bleu, "chrf": lora_chrf},
        "sample_translations": [
            {
                "english": english_list[i],
                "reference": reference_list[i],
                "base_prediction": base_preds[i],
                "lora_prediction": lora_preds[i],
            }
            for i in range(min(5, len(english_list)))
        ],
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
