
import torch
import numpy as np
import streamlit as st

from transformers import MarianMTModel, MarianTokenizer


MODEL_NAME = "Helsinki-NLP/opus-mt-ROMANCE-en"


@st.cache_resource
def load_attention_model():

    tokenizer = MarianTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = MarianMTModel.from_pretrained(
        MODEL_NAME,
        attn_implementation="eager"
    )

    model.eval()

    return tokenizer, model


tokenizer, model = load_attention_model()


def group_tokens(tokens):

    words = []
    groups = []

    for index, token in enumerate(tokens):

        if token in [
            "</s>", "<pad>", "<s>"
        ]:
            continue

        if token.startswith("▁") or not words:

            words.append(
                token.replace("▁", "")
            )

            groups.append([index])

        else:

            words[-1] += token
            groups[-1].append(index)

    return words, groups


@st.cache_data(show_spinner=False)
def get_attention_matrix(
    original_text,
    translated_text
):

    inputs = tokenizer(
        original_text,
        return_tensors="pt"
    )

    target = tokenizer(
        text_target=translated_text,
        return_tensors="pt"
    )

    with torch.no_grad():

        outputs = model(
            **inputs,
            labels=target["input_ids"],
            output_attentions=True,
            return_dict=True
        )

    source_tokens = tokenizer.convert_ids_to_tokens(
        inputs["input_ids"][0]
    )

    target_tokens = tokenizer.convert_ids_to_tokens(
        target["input_ids"][0]
    )

    source_words, source_groups = group_tokens(
        source_tokens
    )

    target_words, target_groups = group_tokens(
        target_tokens
    )

    # Media ultimelor trei straturi
    # și a tuturor capetelor de atenție

    layers = outputs.cross_attentions[-3:]

    attention = torch.stack([
        layer[0].mean(dim=0)
        for layer in layers
    ]).mean(dim=0).cpu().numpy()

    matrix = np.zeros(
        (len(target_words), len(source_words)),
        dtype=np.float32
    )

    for t, target_indices in enumerate(
        target_groups
    ):

        for s, source_indices in enumerate(
            source_groups
        ):

            values = attention[
                np.ix_(
                    target_indices,
                    source_indices
                )
            ]

            matrix[t, s] = (
                values.sum(axis=1).mean()
            )

    # Normalizare la nivelul cuvintelor

    totals = matrix.sum(
        axis=1,
        keepdims=True
    )

    matrix = np.divide(
        matrix,
        totals,
        out=np.zeros_like(matrix),
        where=totals > 0
    )

    return source_words, target_words, matrix


def analyze_marian_attention(
    original_text,
    translated_text
):

    source, target, matrix = get_attention_matrix(
        original_text,
        translated_text
    )

    results = []

    if not source:
        return results

    for i, word in enumerate(target):

        best = int(
            np.argmax(matrix[i])
        )

        results.append({

            "Poziție original": best,

            "Text original": source[best],

            "MarianMT": word,

            "Attention": round(
                float(matrix[i, best]),
                3
            )

        })

    return results
