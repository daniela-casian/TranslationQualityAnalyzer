
import math
import re
import numpy as np
import streamlit as st

from sacrebleu.metrics import CHRF


@st.cache_resource
def segmenter(lang):

    import stanza

    return stanza.Pipeline(
        lang=lang,
        processors="tokenize",
        use_gpu=False,
        verbose=False
    )


@st.cache_resource
def semantic_model():

    from sentence_transformers import (
        SentenceTransformer
    )

    return SentenceTransformer(
        "sentence-transformers/"
        "paraphrase-multilingual-MiniLM-L12-v2",
        device="cpu"
    )


@st.cache_data(show_spinner=False)
def embeddings(texts):

    if not texts:

        return np.empty(
            (0, 384),
            dtype=np.float32
        )

    return semantic_model().encode(
        list(texts),
        normalize_embeddings=True,
        show_progress_bar=False
    )


@st.cache_data(show_spinner=False)
def sentences(text, lang):

    if not text.strip():
        return []

    document = segmenter(lang)(text)

    return [
        s.text.strip()
        for s in document.sentences
        if s.text.strip()
    ]


def words(text):

    return re.findall(
        r"\w+",
        text,
        re.UNICODE
    )


def create_spans(items):

    spans = {}

    for i in range(len(items)):

        for size in (1, 2, 3):

            if i + size <= len(items):

                spans[(i, size)] = " ".join(
                    items[i:i + size]
                )

    return spans


@st.cache_data(show_spinner=False)
def align_sentences(
    machine,
    human,
    source=None
):

    n = len(machine)
    m = len(human)

    machine_spans = create_spans(machine)
    human_spans = create_spans(human)

    machine_vectors = dict(zip(
        machine_spans,
        embeddings(
            tuple(machine_spans.values())
        )
    ))

    human_vectors = dict(zip(
        human_spans,
        embeddings(
            tuple(human_spans.values())
        )
    ))

    source_vectors = {}

    if source and len(source) == n:

        source_spans = create_spans(source)

        source_vectors = dict(zip(
            source_spans,
            embeddings(
                tuple(source_spans.values())
            )
        ))

    metric = CHRF()

    dp = {
        (0, 0): (0.0, [])
    }

    transitions = [
        (1, 1),
        (1, 2),
        (2, 1),
        (1, 3),
        (3, 1),
        (2, 2),
        (1, 0),
        (0, 1)
    ]

    for i in range(n + 1):

        for j in range(m + 1):

            if (i, j) not in dp:
                continue

            previous_cost, path = dp[i, j]

            for a, b in transitions:

                if i + a > n:
                    continue

                if j + b > m:
                    continue

                if a and b:

                    x = machine_spans[i, a]
                    y = human_spans[j, b]

                    semantic = float(
                        machine_vectors[i, a]
                        @ human_vectors[j, b]
                    )

                    semantic = max(
                        0.0,
                        semantic
                    )

                    lexical = (
                        metric.sentence_score(
                            x, [y]
                        ).score / 100
                    )

                    if (i, a) in source_vectors:

                        original_semantic = float(
                            source_vectors[i, a]
                            @ human_vectors[j, b]
                        )

                        original_semantic = max(
                            0.0,
                            original_semantic
                        )

                        similarity = (
                            0.50 * semantic
                            + 0.35 * original_semantic
                            + 0.15 * lexical
                        )

                    else:

                        similarity = (
                            0.80 * semantic
                            + 0.20 * lexical
                        )

                    length_penalty = abs(
                        math.log(
                            (len(words(x)) + 1)
                            /
                            (len(words(y)) + 1)
                        )
                    )

                    cost = (
                        1 - similarity
                        + 0.12 * length_penalty
                        + 0.18 * (a + b - 2)
                    )

                else:

                    cost = 0.55

                destination = (
                    i + a,
                    j + b
                )

                new_cost = (
                    previous_cost + cost
                )

                if (
                    destination not in dp
                    or new_cost < dp[destination][0]
                ):

                    dp[destination] = (

                        new_cost,

                        path + [
                            (
                                i,
                                i + a,
                                j,
                                j + b
                            )
                        ]

                    )

    return dp[n, m][1]
