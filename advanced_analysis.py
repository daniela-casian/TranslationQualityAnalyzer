
import re
import hashlib
import pandas as pd
import streamlit as st

from sacrebleu.metrics import BLEU, CHRF, TER

from text_processing import normalize_text

from literary_dictionary import (
    ENTRIES,
    find_entries,
    modernize_text,
    highlight_text
)

from error_detection import (
    detect_dictionary,
    check_information
)


# ==================================================
# DENUMIRILE PARTILOR DE VORBIRE
# ==================================================

POS = {
    "NOUN": "Substantiv",
    "PROPN": "Nume propriu",
    "VERB": "Verb",
    "ADJ": "Adjectiv",
    "ADV": "Adverb",
    "PRON": "Pronume",
    "DET": "Determinant",
    "ADP": "Prepoziție",
    "NUM": "Numeral",
    "AUX": "Verb auxiliar",
    "CCONJ": "Conjuncție coordonatoare",
    "SCONJ": "Conjuncție subordonatoare",
    "PART": "Particulă",
    "INTJ": "Interjecție",
    "PUNCT": "Punctuație",
    "SYM": "Simbol",
    "X": "Necunoscut"
}


FEATURES = {
    "Number=Sing": "Singular",
    "Number=Plur": "Plural",
    "Gender=Masc": "Masculin",
    "Gender=Fem": "Feminin",
    "Gender=Neut": "Neutru",
    "Tense=Pres": "Prezent",
    "Tense=Past": "Trecut",
    "Mood=Ind": "Indicativ",
    "Person=1": "Persoana I",
    "Person=2": "Persoana II",
    "Person=3": "Persoana III",
    "VerbForm=Ger": "Gerunziu",
    "VerbForm=Inf": "Infinitiv",
    "VerbForm=Fin": "Verb finit",
    "Definite=Def": "Definit",
    "PronType=Art": "Articol",
    "Degree=Pos": "Grad pozitiv"
}


REL = {
    "nsubj": "Subiect",
    "obj": "Complement direct",
    "iobj": "Complement indirect",
    "flat": "Componentă a unui nume",
    "appos": "Apoziție",
    "case": "Marcator de caz",
    "det": "Determinant",
    "amod": "Modificator adjectival",
    "aux": "Auxiliar",
    "root": "Element principal",
    "nmod": "Modificator nominal",
    "advmod": "Modificator adverbial",
    "obl": "Complement oblic"
}


# ==================================================
# INCARCAREA STANZA
# ==================================================

@st.cache_resource
def load_stanza(lang):

    import stanza

    return stanza.Pipeline(
        lang=lang,
        processors="tokenize,pos,lemma,depparse",
        use_gpu=False,
        verbose=False
    )


# ==================================================
# ANALIZA GRAMATICALA
# ==================================================

@st.cache_data(show_spinner=False)
def grammar(text, lang):

    rows = []

    document = load_stanza(lang)(text)

    for i, sentence in enumerate(
        document.sentences, 1
    ):

        for word in sentence.words:

            if word.upos != "PUNCT":

                characteristics = "; ".join(
                    FEATURES.get(f, f)
                    for f in (
                        word.feats or "—"
                    ).split("|")
                )

                rows.append([

                    i,

                    word.text,

                    word.lemma,

                    POS.get(
                        word.upos,
                        word.upos
                    ),

                    characteristics,

                    REL.get(
                        word.deprel,
                        word.deprel
                    )

                ])

    return pd.DataFrame(

        rows,

        columns=[
            "Propoziție",
            "Cuvânt",
            "Formă de bază",
            "Partea de vorbire",
            "Caracteristici",
            "Relație sintactică"
        ]

    )


# ==================================================
# BERTSCORE
# ==================================================

@st.cache_resource
def scorer(lang):

    from bert_score import BERTScorer

    return BERTScorer(
        lang=lang,
        device="cpu"
    )


# ==================================================
# METRICILE DE EVALUARE
# ==================================================

@st.cache_data(show_spinner=False)
def metrics(text, ref, lang, bert=False):

    a = normalize_text(text)
    b = normalize_text(ref)

    result = {

        "BLEU": BLEU(
            effective_order=True
        ).sentence_score(a, [b]).score,

        "chrF": CHRF().sentence_score(
            a, [b]
        ).score,

        "TER": TER().sentence_score(
            a, [b]
        ).score

    }

    if bert:

        _, _, f = scorer(lang).score(
            [a],
            [b]
        )

        result["BERTScore × 100"] = (
            f.item() * 100
        )

    return {
        k: round(v, 2)
        for k, v in result.items()
    }


# ==================================================
# SIMALIGN
# ==================================================

@st.cache_resource
def aligner():

    from simalign import SentenceAligner

    return SentenceAligner(
        model="bert",
        token_type="bpe",
        matching_methods="m"
    )


# ==================================================
# IDENTIFICAREA CUVINTELOR NEALINIATE
# ==================================================

@st.cache_data(show_spinner=False)
def unaligned(source, target):

    a = re.findall(r"\w+", source)
    b = re.findall(r"\w+", target)

    if a and b:

        links = aligner().get_word_aligns(
            a, b
        )["mwmf"]

    else:

        links = []

    source_indices = {
        x for x, y in links
    }

    target_indices = {
        y for x, y in links
    }

    rows = []

    for i, word in enumerate(a):

        if i not in source_indices:

            rows.append({
                "Cod": "OM",
                "Cuvânt": word,
                "Poziție": i + 1
            })

    for j, word in enumerate(b):

        if j not in target_indices:

            rows.append({
                "Cod": "AADD",
                "Cuvânt": word,
                "Poziție": j + 1
            })

    return rows


# ==================================================
# INTERFATA ANALIZEI AVANSATE
# ==================================================

def show_advanced_analysis(
    original_text,
    machine_text,
    reference_text,
    direction,
    translate=None,
    segments=None
):

    source = original_text
    target = machine_text
    ref = reference_text

    ro = direction == "Română → Engleză"

    sl, tl = (
        ("ro", "en")
        if ro
        else ("en", "ro")
    )

    section = st.radio(

        "Analiză avansată",

        [
            "Evaluare",
            "Dicționar",
            "Gramatică",
            "Probleme",
            "Experiment",
            "Raport"
        ],

        horizontal=True,

        key="advanced_section"

    )

    bert = False

    if section in (
        "Evaluare",
        "Experiment",
        "Raport"
    ):

        bert = st.checkbox(
            "Calculează și BERTScore (mai lent)",
            key="use_bert"
        )


    # ==============================================
    # EVALUARE
    # ==============================================

    if section == "Evaluare":

        scores = metrics(
            target,
            ref,
            tl,
            bert
        )

        columns = st.columns(len(scores))

        for col, (name, value) in zip(
            columns,
            scores.items()
        ):

            col.metric(name, value)

        st.caption(
            "TER: mai mic este preferabil. "
            "Metricile nu măsoară direct "
            "valoarea literară."
        )


    # ==============================================
    # DICTIONAR
    # ==============================================

    elif section == "Dicționar":

        if not ro:

            st.info(
                "Dicționarul este pentru "
                "română → engleză."
            )

            return

        st.markdown(
            highlight_text(source),
            unsafe_allow_html=True
        )

        dictionary_rows = []

        for m, e in find_entries(source):

            dictionary_rows.append({

                "Termen": m.group(),

                "Modernizare": e[1],

                "Categorie": e[2],

                "Echivalente": e[3]

            })

        st.dataframe(dictionary_rows)

        st.write(
            "Sugestii prin lematizare "
            "(fără înlocuire automată):"
        )

        g = grammar(source, sl)

        known = {
            e[0] for e in ENTRIES
        }

        suggestions = g[
            g["Formă de bază"]
            .str.lower()
            .isin(known)
        ]

        st.dataframe(
            suggestions[
                ["Cuvânt", "Formă de bază"]
            ]
        )

        with st.expander("Dicționar complet"):

            st.dataframe(

                pd.DataFrame(

                    ENTRIES,

                    columns=[
                        "Termen",
                        "Modernizare",
                        "Categorie",
                        "Echivalente",
                        "Indiciu suspect",
                        "Cod"
                    ]

                )

            )


    # ==============================================
    # GRAMATICA
    # ==============================================

    elif section == "Gramatică":

        gs = [

            grammar(source, sl),

            grammar(target, tl),

            grammar(ref, tl)

        ]

        names = [
            "Original",
            "MarianMT",
            "Umană"
        ]

        tabs = st.tabs(names)

        for tab, g in zip(tabs, gs):

            with tab:

                st.dataframe(
                    g,
                    hide_index=True
                )

        counts = pd.DataFrame({

            name: g[
                "Partea de vorbire"
            ].value_counts()

            for name, g in zip(names, gs)

        }).fillna(0).astype(int)

        if st.checkbox("Afișează procente"):

            counts = counts.div(
                counts.sum().replace(0, 1),
                axis=1
            ) * 100

        st.dataframe(counts)

        st.bar_chart(
            counts,
            stack=False
        )

        st.caption(
            "Diferențele gramaticale "
            "nu reprezintă automat erori."
        )


    # ==============================================
    # DETECTAREA PROBLEMELOR
    # ==============================================

    elif section == "Probleme":

        pairs = segments or [
            (source, target)
        ]

        rows = [

            r

            for a, b in pairs

            for r in detect_dictionary(a, b)

        ] if ro else []

        st.caption(
            "Reguli de dicționar la nivelul "
            "propoziției; pot rata erori "
            "sau produce alarme false."
        )

        if rows:

            problems_df = pd.DataFrame(rows)

            # Eliminarea coloanelor inutile

            problems_df = problems_df.drop(

                columns=[
                    "Explicație",
                    "Validare"
                ],

                errors="ignore"

            )

            st.dataframe(

                problems_df,

                hide_index=True,

                use_container_width=True

            )

        else:

            st.info(
                "Nicio regulă lexicală "
                "nu a semnalat o problemă."
            )


        # ==========================================
        # CUVINTE NEALINIATE
        # ==========================================

        with st.expander(
            "Cuvinte nealiniate "
            "(nu erori confirmate)"
        ):

            unaligned_rows = []

            for i, (a, b) in enumerate(
                pairs, 1
            ):

                for r in unaligned(a, b):

                    unaligned_rows.append(
                        dict(
                            r,
                            **{"Propoziție": i}
                        )
                    )

            st.dataframe(unaligned_rows)


        # ==========================================
        # NUME SI NUMERE
        # ==========================================

        st.subheader("Nume și numere")

        st.dataframe(

            check_information(
                source,
                target,
                grammar(source, sl)
            )

        )


    # ==============================================
    # EXPERIMENT
    # ==============================================

    elif section == "Experiment":

        if not ro or translate is None:

            st.info(
                "Experiment disponibil pentru "
                "română → engleză."
            )

            return

        modern = modernize_text(source)

        edited = st.text_area(

            "Revizuiește textul modernizat "
            "înainte de traducere",

            modern,

            key=(
                "modern_"
                + hashlib.sha256(
                    source.encode()
                ).hexdigest()[:16]
            )

        )

        st.caption(
            "Modernizarea poate schimba "
            "stilul sau sensul; verifică "
            "înainte de traducere."
        )

        key = (
            source,
            target,
            edited,
            direction
        )

        if st.button(
            "Traduce textul modernizat"
        ):

            with st.spinner("Se traduce..."):

                st.session_state[
                    "experiment_result"
                ] = (
                    key,
                    translate(edited)
                )

        saved = st.session_state.get(
            "experiment_result"
        )

        if saved and saved[0] == key:

            improved = saved[1]

            a, b = st.columns(2)

            a.write("Fără dicționar")
            a.write(target)

            b.write("Cu dicționar")
            b.write(improved)

            table = pd.DataFrame({

                "Fără dicționar":
                    metrics(
                        target,
                        ref,
                        tl,
                        bert
                    ),

                "Cu dicționar":
                    metrics(
                        improved,
                        ref,
                        tl,
                        bert
                    )

            })

            table["Diferență"] = (
                table["Cu dicționar"]
                - table["Fără dicționar"]
            )

            st.dataframe(table)

            st.bar_chart(

                table[
                    [
                        "Fără dicționar",
                        "Cu dicționar"
                    ]
                ],

                stack=False

            )

            st.caption(
                "Diferența pozitivă la TER "
                "înseamnă înrăutățire; scorurile "
                "nu garantează fidelitatea literară."
            )


    # ==============================================
    # RAPORT FINAL
    # ==============================================

    else:

        pairs = segments or [
            (source, target)
        ]

        rows = [

            r

            for a, b in pairs

            for r in detect_dictionary(a, b)

        ] if ro else []

        report_rows = [

            {
                "Indicator": k,
                "Valoare": v
            }

            for k, v in metrics(
                target,
                ref,
                tl,
                bert
            ).items()

        ]

        report_rows.extend([

            {
                "Indicator":
                    "Semnale lexicale automate",

                "Valoare": len(rows)
            },

            {
                "Indicator":
                    "Termeni identificați",

                "Valoare":
                    len(find_entries(source))
                    if ro else 0
            }

        ])

        report = pd.DataFrame(report_rows)

        st.dataframe(report)

        st.download_button(

            "Descarcă raport CSV",

            report.to_csv(
                index=False
            ).encode("utf-8-sig"),

            "raport.csv"

        )
