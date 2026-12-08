
import time
import hashlib

import numpy as np
import pandas as pd
import streamlit as st

from hybrid_alignment import (
    build_hybrid_table,
    METHODS
)

from segmented_analysis import embeddings


# ==================================================
# FUNCTII AUXILIARE
# ==================================================

def clean_text(value):

    if value is None:

        return ""

    text = str(value).strip()

    if text in {"", "—", "-", "None", "nan"}:

        return ""

    return text


def count_words(text):

    return len(clean_text(text).split())


def numeric_score(value):

    try:

        score = float(value)

        if np.isfinite(score):

            return score

    except (ValueError, TypeError):

        pass

    return None


# ==================================================
# SIMILARITATEA SEMANTICA
# ==================================================

def calculate_semantic_similarity(pairs):

    if not pairs:

        return None

    source_texts = [
        pair[0]
        for pair in pairs
    ]

    target_texts = [
        pair[1]
        for pair in pairs
    ]

    source_vectors = np.asarray(
        embeddings(source_texts)
    )

    target_vectors = np.asarray(
        embeddings(target_texts)
    )

    source_norms = np.linalg.norm(
        source_vectors,
        axis=1
    )

    target_norms = np.linalg.norm(
        target_vectors,
        axis=1
    )

    similarities = np.sum(
        source_vectors * target_vectors,
        axis=1
    ) / np.maximum(
        source_norms * target_norms,
        1e-10
    )

    similarities = np.clip(
        similarities,
        0,
        1
    )

    weights = np.asarray(
        [
            max(1, count_words(text))
            for text in source_texts
        ]
    )

    return round(
        float(
            np.average(
                similarities,
                weights=weights
            )
        ) * 100,
        2
    )


# ==================================================
# ANALIZA UNEI METODE
# ==================================================

def evaluate_method(
    source,
    machine,
    reference,
    direction,
    method
):

    start = time.perf_counter()

    rows = build_hybrid_table(
        source,
        machine,
        reference,
        direction,
        method=method,
        mode="Fragmente"
    )

    elapsed = time.perf_counter() - start

    total_source_words = sum(
        count_words(text)
        for text in source
    )

    aligned_source_words = 0

    source_fragments = 0

    missing_fragments = 0

    extra_fragments = 0

    uncertain_fragments = 0

    fragment_lengths = []

    semantic_pairs = []

    for row in rows:

        original = clean_text(
            row.get("Text original")
        )

        translated = clean_text(
            row.get("MarianMT")
        )

        score = numeric_score(
            row.get("Scor MarianMT")
        )

        if original:

            source_fragments += 1

            fragment_lengths.append(
                count_words(original)
            )

        if original and translated:

            aligned_source_words += count_words(
                original
            )

            semantic_pairs.append(
                (
                    original,
                    translated
                )
            )

            if score is not None and score < 50:

                uncertain_fragments += 1

        elif original and not translated:

            missing_fragments += 1

        elif translated and not original:

            extra_fragments += 1

    semantic_score = calculate_semantic_similarity(
        semantic_pairs
    )

    coverage = (

        aligned_source_words
        / total_source_words
        * 100

        if total_source_words

        else 0

    )

    average_length = (

        float(
            np.mean(fragment_lengths)
        )

        if fragment_lengths

        else 0

    )

    return {

        "Metodă":
            method,

        "Similaritate semantică (%)":
            semantic_score,

        "Acoperirea originalului (%)":
            round(coverage, 2),

        "Număr de fragmente":
            source_fragments,

        "Fragmente fără corespondență":
            missing_fragments,

        "Fragmente suplimentare nealiniate":
            extra_fragments,

        "Corespondențe incerte":
            uncertain_fragments,

        "Lungime medie (cuvinte)":
            round(average_length, 2),

        "Timp de procesare (s)":
            round(elapsed, 3)

    }


# ==================================================
# COMPARAREA CELOR PATRU METODE
# ==================================================

def compare_all_methods(
    source,
    machine,
    reference,
    direction
):

    results = []

    progress = st.progress(0)

    status = st.empty()

    total = len(METHODS)

    for index, method in enumerate(METHODS):

        status.info(
            f"Se analizează metoda: {method}"
        )

        result = evaluate_method(
            source,
            machine,
            reference,
            direction,
            method
        )

        results.append(result)

        progress.progress(
            (index + 1) / total
        )

    progress.empty()

    status.empty()

    return pd.DataFrame(results)


# ==================================================
# TABELUL COMPARATIV
# ==================================================

def show_comparison_table(df):

    st.dataframe(

        df,

        hide_index=True,

        use_container_width=True,

        column_config={

            "Metodă":

                st.column_config.TextColumn(
                    "Metodă",
                    width="medium"
                ),

            "Similaritate semantică (%)":

                st.column_config.ProgressColumn(
                    "Similaritate semantică (%)",
                    min_value=0,
                    max_value=100,
                    format="%.2f"
                ),

            "Acoperirea originalului (%)":

                st.column_config.ProgressColumn(
                    "Acoperirea originalului (%)",
                    min_value=0,
                    max_value=100,
                    format="%.2f"
                ),

            "Număr de fragmente":

                st.column_config.NumberColumn(
                    "Număr de fragmente",
                    format="%d"
                ),

            "Fragmente fără corespondență":

                st.column_config.NumberColumn(
                    "Fragmente fără corespondență",
                    format="%d"
                ),

            "Fragmente suplimentare nealiniate":

                st.column_config.NumberColumn(
                    "Fragmente suplimentare nealiniate",
                    format="%d"
                ),

            "Corespondențe incerte":

                st.column_config.NumberColumn(
                    "Corespondențe incerte",
                    format="%d"
                ),

            "Lungime medie (cuvinte)":

                st.column_config.NumberColumn(
                    "Lungime medie (cuvinte)",
                    format="%.2f"
                ),

            "Timp de procesare (s)":

                st.column_config.NumberColumn(
                    "Timp de procesare (s)",
                    format="%.3f"
                )

        }

    )


# ==================================================
# GRAFICELE COMPARATIVE
# ==================================================

def show_comparison_charts(df):

    left, right = st.columns(2)

    with left:

        st.markdown(
            "**Similaritatea semantică (%)**"
        )

        st.bar_chart(
            df.set_index("Metodă")[
                "Similaritate semantică (%)"
            ],
            color="#2563eb"
        )

    with right:

        st.markdown(
            "**Acoperirea originalului (%)**"
        )

        st.bar_chart(
            df.set_index("Metodă")[
                "Acoperirea originalului (%)"
            ],
            color="#059669"
        )

    left, right = st.columns(2)

    with left:

        st.markdown(
            "**Fragmente fără corespondență**"
        )

        st.bar_chart(
            df.set_index("Metodă")[
                "Fragmente fără corespondență"
            ],
            color="#f59e0b"
        )

    with right:

        st.markdown(
            "**Corespondențe incerte**"
        )

        st.bar_chart(
            df.set_index("Metodă")[
                "Corespondențe incerte"
            ],
            color="#8b5cf6"
        )


# ==================================================
# INTERPRETAREA REZULTATELOR
# ==================================================

def show_interpretation(df):

    st.markdown(
        "**Interpretarea rezultatelor**"
    )

    valid = df.dropna(
        subset=["Similaritate semantică (%)"]
    )

    if not valid.empty:

        maximum = valid[
            "Similaritate semantică (%)"
        ].max()

        methods = valid.loc[
            valid["Similaritate semantică (%)"]
            == maximum,
            "Metodă"
        ].tolist()

        st.write(
            "Similaritate semantică maximă: "
            + ", ".join(methods)
            + f" — {maximum:.2f}%."
        )

    maximum_coverage = df[
        "Acoperirea originalului (%)"
    ].max()

    coverage_methods = df.loc[
        df["Acoperirea originalului (%)"]
        == maximum_coverage,
        "Metodă"
    ].tolist()

    st.write(
        "Acoperirea maximă a originalului: "
        + ", ".join(coverage_methods)
        + f" — {maximum_coverage:.2f}%."
    )

    minimum_missing = df[
        "Fragmente fără corespondență"
    ].min()

    missing_methods = df.loc[
        df["Fragmente fără corespondență"]
        == minimum_missing,
        "Metodă"
    ].tolist()

    st.write(
        "Cele mai puține fragmente "
        "fără corespondență: "
        + ", ".join(missing_methods)
        + f" — {minimum_missing}."
    )

    st.caption(
        "Indicatorii descriu comportamentul "
        "metodelor de aliniere. Ei nu demonstrează "
        "singuri superioritatea unei metode."
    )


# ==================================================
# INTERFATA COMPARARII AUTOMATE
# ==================================================

def show_alignment_evaluation(
    source,
    machine,
    reference,
    direction
):

    st.markdown(
        "Compararea automată a celor patru "
        "metode de aliniere pe întregul text."
    )

    analysis_key = hashlib.sha256(

        repr(
            (
                source,
                machine,
                reference,
                direction
            )
        ).encode("utf-8")

    ).hexdigest()[:16]

    result_key = (
        "automatic_comparison_"
        + analysis_key
    )

    if st.button(

        "Compară cele patru metode",

        key="compare_" + analysis_key

    ):

        try:

            with st.spinner(
                "Se compară metodele de aliniere..."
            ):

                df = compare_all_methods(
                    source,
                    machine,
                    reference,
                    direction
                )

            st.session_state[result_key] = df

        except Exception as error:

            st.exception(error)

    if result_key in st.session_state:

        df = st.session_state[result_key]

        show_comparison_table(df)

        show_comparison_charts(df)

        show_interpretation(df)

        with st.expander(
            "Semnificația indicatorilor"
        ):

            st.markdown("""
**Similaritate semantică**

Măsoară apropierea semantică dintre
fragmentele originale și traducerea MarianMT,
utilizând Sentence Transformers.

**Acoperirea originalului**

Procentul cuvintelor originale din fragmentele
pentru care a fost identificată o corespondență.

**Fragmente fără corespondență**

Fragmente originale pentru care algoritmul
nu a identificat o corespondență în traducere.

**Fragmente suplimentare nealiniate**

Fragmente ale traducerii pentru care algoritmul
nu a identificat o corespondență în original.

**Corespondențe incerte**

Corespondențe cu scorul intern sub 50%.

**Lungime medie**

Numărul mediu de cuvinte din fragmentele
textului original.

**Timp de procesare**

Durata apelului algoritmului de aliniere.
Rezultatele pot fi influențate de memoria cache
și de încărcarea modelelor.
            """)
