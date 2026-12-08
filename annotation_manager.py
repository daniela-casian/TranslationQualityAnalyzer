
import sqlite3
import json
import hashlib

from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st


DATABASE = (
    Path(__file__).resolve().parent
    / "annotations.db"
)


CATEGORIES = [
    "",
    "AADD",
    "OM",
    "DIST",
    "MIS",
    "FA",
    "LIT/CAL",
    "LEX",
    "IDI/MET",
    "ANA/AMB",
    "COH/CTX",
    "TENSE/MOD",
    "REG",
    "VOI/STY",
    "RHY",
    "IMG",
    "CR",
    "AUD"
]


SEVERITIES = [
    "Neevaluată",
    "Neutră",
    "Minoră",
    "Majoră",
    "Critică"
]


STATUSES = [
    "De verificat",
    "Acceptată",
    "Problemă confirmată",
    "Strategie acceptabilă",
    "Discutabilă"
]


def initialize_database():

    with sqlite3.connect(DATABASE) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                title TEXT,
                method TEXT,
                created_at TEXT,
                data TEXT
            )
        """)


def analysis_id(
    original,
    machine,
    human,
    method
):

    text = json.dumps(
        [original, machine, human, method],
        ensure_ascii=False
    )

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def save_annotations(
    title,
    original,
    machine,
    human,
    method,
    rows
):

    initialize_database()

    identifier = analysis_id(
        original,
        machine,
        human,
        method
    )

    payload = json.dumps(
        rows,
        ensure_ascii=False,
        default=str
    )

    with sqlite3.connect(DATABASE) as conn:

        conn.execute("""
            INSERT INTO analyses (
                id,
                title,
                method,
                created_at,
                data
            )
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                title = excluded.title,
                created_at = excluded.created_at,
                data = excluded.data
        """, (
            identifier,
            title,
            method,
            datetime.now().isoformat(
                timespec="seconds"
            ),
            payload
        ))

    return identifier


def load_annotations(
    original,
    machine,
    human,
    method
):

    initialize_database()

    identifier = analysis_id(
        original,
        machine,
        human,
        method
    )

    with sqlite3.connect(DATABASE) as conn:

        result = conn.execute(
            """
            SELECT data
            FROM analyses
            WHERE id = ?
            """,
            (identifier,)
        ).fetchone()

    if result:

        return json.loads(result[0])

    return None


def list_analyses():

    initialize_database()

    with sqlite3.connect(DATABASE) as conn:

        return pd.read_sql_query(
            """
            SELECT
                id,
                title,
                method,
                created_at
            FROM analyses
            ORDER BY created_at DESC
            """,
            conn
        )


def show_annotation_workspace(
    rows,
    original,
    machine,
    human,
    method
):

    st.subheader("Validarea lingvistică")

    st.caption(
        "Problemele detectate automat sunt "
        "ipoteze care necesită verificare umană."
    )

    identifier = analysis_id(
        original,
        machine,
        human,
        method
    )

    saved = load_annotations(
        original,
        machine,
        human,
        method
    )

    columns = [
        "Text original",
        "MarianMT",
        "Traducere umană",
        "Scor MarianMT",
        "Scor uman",
        "Observație",
        "Categorie",
        "Gravitate",
        "Validare",
        "Explicație",
        "Corectare"
    ]

    df = pd.DataFrame(
        saved if saved is not None else rows
    )

    if df.empty:

        st.info("Nu există fragmente de validat.")
        return

    for column in columns:

        if column not in df:
            df[column] = ""

    df = df[columns]

    title = st.text_input(
        "Denumirea analizei",
        value="Analiză literară",
        key="title_" + identifier
    )

    edited = st.data_editor(
        df,
        hide_index=True,
        use_container_width=True,
        key="editor_" + identifier,
        disabled=[
            "Scor MarianMT",
            "Scor uman",
            "Observație"
        ],
        column_config={

            "Categorie": (
                st.column_config.TextColumn(
                    "Categorie"
                )
            ),

            "Gravitate": (
                st.column_config.SelectboxColumn(
                    "Gravitate",
                    options=SEVERITIES
                )
            ),

            "Validare": (
                st.column_config.SelectboxColumn(
                    "Validare",
                    options=STATUSES
                )
            ),

            "Scor MarianMT": (
                st.column_config.NumberColumn(
                    "Scor MarianMT",
                    format="%.1f"
                )
            ),

            "Scor uman": (
                st.column_config.NumberColumn(
                    "Scor uman",
                    format="%.1f"
                )
            )
        }
    )

    if st.button(
        "Salvează adnotările",
        key="save_" + identifier
    ):

        save_annotations(
            title,
            original,
            machine,
            human,
            method,
            edited.to_dict("records")
        )

        st.success(
            "Adnotările au fost salvate."
        )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Fragmente",
        len(edited)
    )

    col2.metric(
        "Probleme confirmate",
        int(
            (
                edited["Validare"]
                == "Problemă confirmată"
            ).sum()
        )
    )

    col3.metric(
        "De verificat",
        int(
            (
                edited["Validare"]
                == "De verificat"
            ).sum()
        )
    )

    st.download_button(
        "Descarcă adnotările CSV",
        edited.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="adnotari_literare.csv",
        mime="text/csv",
        key="download_" + identifier
    )

    with st.expander("Codurile erorilor"):

        st.write(", ".join(
            category
            for category in CATEGORIES
            if category
        ))

    with st.expander("Istoricul analizelor"):

        st.dataframe(
            list_analyses().drop(
                columns=["id"],
                errors="ignore"
            ),
            hide_index=True,
            use_container_width=True
        )
