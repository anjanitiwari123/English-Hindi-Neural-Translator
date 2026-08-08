"""
inference.py

IndicTrans2 English -> Hindi inference
Supports:
1. Base model
2. Base + LoRA adapter

Memory optimized for Colab GPU
"""

import argparse
import torch

from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer
)

try:
    from IndicTransToolkit.processor import IndicProcessor
except ImportError:
    IndicProcessor = None


try:
    from peft import PeftModel
except ImportError:
    PeftModel = None



MODEL_NAME = "ai4bharat/indictrans2-en-indic-dist-200M"

SRC_LANG = "eng_Latn"
TGT_LANG = "hin_Deva"

ADAPTER_PATH = "models/lora_adapter"



# =====================================================
# LOAD MODEL
# =====================================================


def load_model(
        use_lora=False,
        adapter_path=ADAPTER_PATH
):

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )


    dtype = (
        torch.float16
        if device=="cuda"
        else torch.float32
    )


    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=dtype
    )


    if use_lora:

        if PeftModel is None:
            raise ImportError(
                "Install peft"
            )


        print(
            "Loading LoRA adapter..."
        )


        model = PeftModel.from_pretrained(
            model,
            adapter_path
        )



    model.to(device)

    model.eval()


    # reduce memory
    model.config.use_cache = True



    processor = (
        IndicProcessor(inference=True)
        if IndicProcessor
        else None
    )


    return (
        model,
        tokenizer,
        processor,
        device
    )




# =====================================================
# SINGLE TRANSLATION
# =====================================================


def translate_text(
        text,
        model,
        tokenizer,
        processor,
        device
):

    result = translate_batch(
        [text],
        model,
        tokenizer,
        processor,
        device
    )

    return result[0]




# =====================================================
# BATCH TRANSLATION
# =====================================================


def translate_batch(
        text_list,
        model,
        tokenizer,
        processor,
        device,
        batch_size=8,
        num_beams=3,
        max_length=64
):


    results = []


    for i in range(
        0,
        len(text_list),
        batch_size
    ):


        batch_text = text_list[
            i:i+batch_size
        ]


        if processor:

            batch_text = processor.preprocess_batch(
                batch_text,
                src_lang=SRC_LANG,
                tgt_lang=TGT_LANG
            )


        else:

            batch_text = [
                f"{SRC_LANG} {TGT_LANG} {x}"
                for x in batch_text
            ]



        inputs = tokenizer(
            batch_text,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(device)



        with torch.no_grad():

            outputs = model.generate(
                **inputs,
                num_beams=num_beams,
                max_length=max_length,
                early_stopping=True
            )



        decoded = tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True
        )


        if processor:

            decoded = processor.postprocess_batch(
                decoded,
                lang=TGT_LANG
            )


        results.extend(decoded)


        # clear memory
        del inputs
        del outputs

        if device=="cuda":
            torch.cuda.empty_cache()



    return results





# =====================================================
# TEST
# =====================================================


def main():

    parser = argparse.ArgumentParser()


    parser.add_argument(
        "--text",
        default="I am learning AI"
    )


    parser.add_argument(
        "--use_lora",
        action="store_true"
    )


    args = parser.parse_args()



    model, tokenizer, processor, device = load_model(
        use_lora=args.use_lora
    )


    result = translate_text(
        args.text,
        model,
        tokenizer,
        processor,
        device
    )


    print(
        "English:",
        args.text
    )

    print(
        "Hindi:",
        result
    )



if __name__=="__main__":

    main()