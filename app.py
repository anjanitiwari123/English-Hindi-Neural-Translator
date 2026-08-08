"""
English-Hindi Neural Machine Translation
IndicTrans2 + LoRA Streamlit App
"""


import streamlit as st

from inference import (
    load_model,
    translate_text
)


# ===============================
# PAGE CONFIG
# ===============================

st.set_page_config(
    page_title="English Hindi Translator",
    page_icon="🌐",
    layout="wide"
)


# ===============================
# LOAD MODEL
# ===============================


@st.cache_resource(
    show_spinner="Loading Transformer model..."
)
def get_model(use_lora):

    return load_model(
        use_lora=use_lora
    )



# ===============================
# HEADER
# ===============================


st.title(
    "🌐 English → Hindi Neural Translator"
)


st.markdown(
"""
### Powered by IndicTrans2 + LoRA Fine-tuning

A Transformer based Neural Machine Translation system
fine-tuned on IIT Bombay English-Hindi Parallel Corpus.

**Model:** IndicTrans2 (200M)  
**Technique:** LoRA Parameter Efficient Fine-tuning
"""
)



st.divider()



# ===============================
# SIDEBAR
# ===============================


with st.sidebar:


    st.header(
        "⚙️ Settings"
    )


    model_choice = st.selectbox(
        "Choose Translation Model",
        [
            "LoRA Fine-tuned Model",
            "Base IndicTrans2 Model"
        ]
    )


    if model_choice=="LoRA Fine-tuned Model":

        use_lora = True

        st.success(
            "Using Fine-tuned LoRA Adapter"
        )

    else:

        use_lora = False

        st.info(
            "Using Original IndicTrans2"
        )



    st.divider()


    st.subheader(
        "📊 Evaluation"
    )


    st.metric(
        "BLEU Score",
        "23.24"
    )


    st.metric(
        "chrF Score",
        "44.71"
    )


    st.caption(
        "Measured on IITB validation samples"
    )



# ===============================
# MAIN AREA
# ===============================


col1, col2 = st.columns(
    2
)



with col1:

    st.subheader(
        "🇬🇧 English Input"
    )


    english_text = st.text_area(
        "Enter sentence",
        height=180,
        placeholder=
        "Example: I am learning artificial intelligence"
    )



with col2:

    st.subheader(
        "🇮🇳 Hindi Translation"
    )


    output_box = st.empty()



# ===============================
# TRANSLATE BUTTON
# ===============================


if st.button(
    "🚀 Translate",
    use_container_width=True
):


    if english_text.strip()=="":


        st.warning(
            "Please enter an English sentence."
        )


    else:


        model, tokenizer, processor, device = get_model(
            use_lora
        )


        with st.spinner(
            "Generating translation..."
        ):


            hindi = translate_text(
                english_text,
                model,
                tokenizer,
                processor,
                device
            )



        with col2:

            st.text_area(
                "Output",
                hindi,
                height=180
            )



        st.success(
            "Translation completed!"
        )



# ===============================
# FOOTER
# ===============================


st.divider()


st.markdown(
"""
### 🚀 Project Highlights

- Transformer based NMT system
- IndicTrans2 200M pretrained model
- LoRA Parameter Efficient Fine-tuning
- BLEU improvement: **18.45 → 23.24**
- Real-time Streamlit deployment

Built using:
`Python` | `PyTorch` | `HuggingFace Transformers` | `PEFT` | `Streamlit`
"""
)