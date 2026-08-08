"""
English -> Hindi Translation
IndicTrans2 + LoRA Fine-tuning
Dataset: IIT Bombay English-Hindi Parallel Corpus
"""

import os
import re
import argparse

import pandas as pd
import torch

from torch.optim import AdamW
from sklearn.model_selection import train_test_split

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

from peft import (
    LoraConfig,
    get_peft_model
)


try:
    from IndicTransToolkit.processor import IndicProcessor
except ImportError:
    IndicProcessor = None
    print("Install IndicTransToolkit")


MODEL_NAME = "ai4bharat/indictrans2-en-indic-dist-200M"

SRC_LANG = "eng_Latn"
TGT_LANG = "hin_Deva"

CSV_PATH = "data/train.csv"

SAVE_PATH = "models/lora_adapter"


# ===============================
# DATASET
# ===============================

def download_dataset(csv_path, max_samples):

    from datasets import load_dataset

    print("Downloading IITB dataset...")

    dataset = load_dataset(
        "cfilt/iitb-english-hindi",
        split="train"
    )

    total = len(dataset)

    print("Total samples:", total)


    if max_samples == 0:
        max_samples = total


    rows = []


    for i, item in enumerate(dataset):

        rows.append(
            {
                "english": item["translation"]["en"],
                "hindi": item["translation"]["hi"]
            }
        )


        if len(rows) >= max_samples:
            break


        if i % 100000 == 0:
            print("Loaded:", i)



    os.makedirs(
        "data",
        exist_ok=True
    )


    df = pd.DataFrame(rows)

    df.to_csv(
        csv_path,
        index=False
    )


    print(
        "Saved:",
        len(df)
    )



# ===============================
# LOAD + CLEAN
# ===============================


def load_data():

    df = pd.read_csv(
        CSV_PATH
    )

    print(
        "Loaded rows:",
        len(df)
    )

    return df



def clean_text(x):

    if not isinstance(x,str):
        return ""

    x = x.strip()

    x = re.sub(
        r"\s+",
        " ",
        x
    )

    return x



def prepare_dataset(df):

    df["english"] = (
        df["english"]
        .apply(clean_text)
    )

    df["hindi"] = (
        df["hindi"]
        .apply(clean_text)
    )


    df = df[
        (df.english!="")
        &
        (df.hindi!="")
    ]


    df = df.drop_duplicates()


    print(
        "After cleaning:",
        len(df)
    )


    train_df, val_df = train_test_split(
        df,
        test_size=0.1,
        random_state=42
    )


    print(
        "Train:",
        len(train_df),
        "Validation:",
        len(val_df)
    )


    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True)
    )



# ===============================
# MODEL
# ===============================


def load_model(device):

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )


    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )


    model.to(device)


    return tokenizer, model



def apply_lora(model):

    config = LoraConfig(

        r=8,

        lora_alpha=16,

        lora_dropout=0.05,

        bias="none",

        task_type="SEQ_2_SEQ_LM",

        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "out_proj"
        ]
    )


    model = get_peft_model(
        model,
        config
    )


    model.print_trainable_parameters()


    return model



# ===============================
# TOKENIZATION
# ===============================


def encode_batch(
        english,
        hindi,
        tokenizer,
        processor,
        device
):

    if processor:

        english = processor.preprocess_batch(
            english,
            src_lang=SRC_LANG,
            tgt_lang=TGT_LANG
        )

    else:

        english = [
            f"{SRC_LANG} {TGT_LANG} {x}"
            for x in english
        ]


    inputs = tokenizer(
        english,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    ).to(device)



    labels = tokenizer(
        text_target=hindi,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    ).input_ids.to(device)



    labels[
        labels == tokenizer.pad_token_id
    ] = -100


    inputs["labels"] = labels


    return inputs
# ===============================
# TRAINING
# ===============================


def train(
        model,
        tokenizer,
        processor,
        train_df,
        val_df,
        device,
        epochs,
        batch_size,
        lr
):

    optimizer = AdamW(
        model.parameters(),
        lr=lr
    )


    model.train()


    for epoch in range(epochs):

        print(
            f"\nEpoch {epoch+1}/{epochs}"
        )


        total_loss = 0
        steps = 0



        for start in range(
            0,
            len(train_df),
            batch_size
        ):


            batch = train_df.iloc[
                start:start+batch_size
            ]


            inputs = encode_batch(
                list(batch["english"]),
                list(batch["hindi"]),
                tokenizer,
                processor,
                device
            )



            optimizer.zero_grad()



            output = model(
                **inputs
            )


            loss = output.loss



            loss.backward()



            # stability for large dataset
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )


            optimizer.step()



            total_loss += loss.item()

            steps += 1



            if steps % 50 == 0:

                print(
                    f"Step {steps} | Loss {loss.item():.4f}"
                )



        train_loss = total_loss / steps


        print(
            "Training Loss:",
            round(train_loss,4)
        )



        val_loss = evaluate(
            model,
            tokenizer,
            processor,
            val_df,
            device,
            batch_size
        )


        print(
            "Validation Loss:",
            round(val_loss,4)
        )


    return model




# ===============================
# VALIDATION
# ===============================


def evaluate(
        model,
        tokenizer,
        processor,
        df,
        device,
        batch_size
):

    model.eval()


    total_loss = 0
    steps = 0



    with torch.no_grad():

        for start in range(
            0,
            len(df),
            batch_size
        ):


            batch = df.iloc[
                start:start+batch_size
            ]



            inputs = encode_batch(
                list(batch["english"]),
                list(batch["hindi"]),
                tokenizer,
                processor,
                device
            )


            output = model(
                **inputs
            )


            total_loss += output.loss.item()

            steps += 1



    model.train()


    return total_loss / max(
        steps,
        1
    )



# ===============================
# SAVE LORA
# ===============================


def save_adapter(
        model,
        tokenizer
):

    os.makedirs(
        SAVE_PATH,
        exist_ok=True
    )


    model.save_pretrained(
        SAVE_PATH
    )


    tokenizer.save_pretrained(
        SAVE_PATH
    )


    print(
        "Adapter saved:",
        SAVE_PATH
    )



# ===============================
# MAIN
# ===============================


def main():

    parser = argparse.ArgumentParser()



    parser.add_argument(
        "--epochs",
        type=int,
        default=3
    )


    parser.add_argument(
        "--batch_size",
        type=int,
        default=8
    )


    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-4
    )


    parser.add_argument(
        "--max_samples",
        type=int,
        default=50000,
        help="0 means full IITB dataset"
    )


    args = parser.parse_args()



    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    print(
        "Using device:",
        device
    )



    # Dataset

    download_dataset(
        CSV_PATH,
        args.max_samples
    )


    df = load_data()



    train_df, val_df = prepare_dataset(
        df
    )



    # Model

    tokenizer, base_model = load_model(
        device
    )



    processor = (
        IndicProcessor(
            inference=False
        )
        if IndicProcessor
        else None
    )



    model = apply_lora(
        base_model
    )



    # Train

    model = train(
        model,
        tokenizer,
        processor,
        train_df,
        val_df,
        device,
        args.epochs,
        args.batch_size,
        args.learning_rate
    )



    # Save

    save_adapter(
        model,
        tokenizer
    )


    print(
        "\nTraining Finished!"
    )



if __name__ == "__main__":

    main()