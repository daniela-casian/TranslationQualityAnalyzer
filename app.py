
# ==================================================
# BIBLIOTECILE UTILIZATE
# ==================================================

# Creează identificatori pentru texte și analize.
import hashlib

# Organizează și prelucrează datele în tabele.
import pandas as pd

# Creează interfața web a aplicației.
import streamlit as st

# Permite încărcarea și utilizarea modelului de traducere.
from transformers import pipeline


# ==================================================
# CONFIGURAREA PAGINII WEB
# ==================================================

# Stabilim titlul și dimensiunea paginii aplicației.
st.set_page_config(
    page_title="Translation Quality Analyzer",
    page_icon="",
    layout="wide"
)


# ==================================================
# IMPORTAREA MODULELOR PROIECTULUI
# ==================================================

# Funcția care împarte textul în propoziții.
from segmented_analysis import sentences

# Algoritmul de aliniere, statisticile și metodele disponibile.
from hybrid_alignment import (
    build_hybrid_table,
    coverage_statistics,
    METHODS
)

# Modulul care compară cele patru metode de aliniere.
from alignment_evaluation import (
    show_alignment_evaluation
)

# Modulul care analizează calitatea traducerii.
from advanced_analysis import (
    show_advanced_analysis
)

# Funcțiile pentru verificarea manuală și încărcarea adnotărilor.
from annotation_manager import (
    show_annotation_workspace,
    load_annotations
)


# ==================================================
# MODELELE DE TRADUCERE
# ==================================================

# Dicționarul conține direcțiile de traducere disponibile
# și modelul MarianMT folosit pentru fiecare direcție.

LANGUAGES = {
    "Română → Engleză":
        "Helsinki-NLP/opus-mt-ROMANCE-en",

    "Engleză → Română":
        "Helsinki-NLP/opus-mt-en-ro"
}


# ==================================================
# ÎNCĂRCAREA MODELULUI
# ==================================================

# cache_resource păstrează modelul încărcat în memorie.
# Astfel, modelul nu este încărcat din nou la fiecare apăsare.

@st.cache_resource
def load_translator(model_name):

    # Creează instrumentul de traducere folosind modelul ales.
    return pipeline(
        "translation",
        model=model_name
    )


# ==================================================
# TRADUCEREA TEXTULUI PE PROPOZIȚII
# ==================================================

# Funcția primește textul original și direcția traducerii.
# Returnează propozițiile originale și propozițiile traduse.
# cache_data păstrează rezultatele deja calculate.

@st.cache_data(show_spinner=False)
def translate_segments(text, direction):

    # Stabilim limba textului original.
    lang = (
        "ro"
        if direction.startswith("Română")
        else "en"
    )

    # Încărcăm modelul corespunzător limbilor selectate.
    translator = load_translator(
        LANGUAGES[direction]
    )

    # Împărțim textul original în propoziții.
    source = sentences(text, lang)

    # Lista în care salvăm propozițiile traduse.
    machine = []

    # Traducem fiecare propoziție separat.
    # Astfel reducem riscul pierderii textului din cauza lungimii.
    for sentence in source:

        # Tokenizerul transformă textul în unități numerice
        # pe care modelul de traducere le poate procesa.
        ids = translator.tokenizer(
            sentence,
            add_special_tokens=True
        )["input_ids"]

        # Verificăm dacă propoziția este prea lungă.
        # Limita este stabilită preventiv la 480 de tokeni.
        if len(ids) > 480:

            raise ValueError(
                "O propoziție depășește "
                "480 de tokeni. "
                "Împarte propoziția înainte "
                "de traducere."
            )

        # Traducem propoziția cu MarianMT.
        # Nu permitem tăierea automată a textului de intrare.
        result = translator(
            sentence,
            max_length=512,
            truncation=False
        )[0]["translation_text"]

        # Eliminăm spațiile inutile și salvăm traducerea.
        machine.append(result.strip())

    # Returnăm cele două liste de propoziții.
    return source, machine


# ==================================================
# CATEGORIILE ERORILOR DE TRADUCERE
# ==================================================

# Fiecare tip de eroare are un cod scurt.
# Dicționarul transformă codurile în denumiri complete,
# pentru ca utilizatorul să le înțeleagă mai ușor.

CATEGORY_NAMES = {

    "LEX":
        "Alegere lexicală greșită",

    "MIS":
        "Interpretare greșită a sensului",

    "LIT/CAL":
        "Traducere literală / calc lingvistic",

    "OM":
        "Omisiune de informație",

    "AADD":
        "Adaos de informație",

    "DIST":
        "Denaturarea sensului",

    "FA":
        "Confuzie lexicală (fals prieten)",

    "IDI/MET":
        "Traducere incorectă a expresiei "
        "idiomatice sau metaforei",

    "ANA/AMB":
        "Ambiguitate sau referință incorectă",

    "COH/CTX":
        "Problemă de coerență sau context",

    "TENSE/MOD":
        "Utilizare incorectă a timpului "
        "sau modului verbal",

    "REG":
        "Registru stilistic nepotrivit",

    "VOI/STY":
        "Modificarea vocii narative sau a stilului",

    "RHY":
        "Modificarea ritmului textului",

    "IMG":
        "Modificarea imaginii artistice",

    "CR":
        "Problemă de adaptare culturală",

    "AUD":
        "Problemă de adaptare la public"
}


# ==================================================
# TRANSFORMAREA CODURILOR ÎN DENUMIRI COMPLETE
# ==================================================

# Exemplu:
# LEX devine "Alegere lexicală greșită".
# Funcția poate transforma și mai multe coduri simultan.

def expand_categories(value):

    # Dacă valoarea lipsește, returnăm text gol.
    if pd.isna(value):
        return ""

    # Transformăm valoarea în text și eliminăm spațiile.
    categories = str(value).strip()

    if not categories:
        return ""

    # Separăm codurile prin virgulă și căutăm denumirile.
    # Dacă un cod nu există în dicționar, îl păstrăm.
    return ", ".join(
        CATEGORY_NAMES.get(
            code.strip(),
            code.strip()
        )
        for code in categories.split(",")
        if code.strip()
    )


# ==================================================
# SIMPLIFICAREA OBSERVAȚIILOR
# ==================================================

# Înlocuiește anumite mesaje tehnice cu explicații
# mai clare pentru utilizator.
# Nu modifică rezultatele algoritmului.

def expand_observations(value):

    # Verificăm dacă observația există.
    if pd.isna(value):
        return ""

    text = str(value)

    # Mesajele vechi și variantele lor mai clare.
    replacements = {

        "Aliniere MarianMT slabă":
            "Corespondență incertă în MarianMT",

        "Aliniere umană slabă":
            "Corespondență incertă în traducerea umană",

        "Aliniere slabă":
            "Corespondență incertă",

        "aliniere slabă":
            "corespondență incertă",

        "Problemă posibilă":
            "Posibilă eroare de traducere",

        "problemă posibilă":
            "posibilă eroare de traducere",

        "De validat":
            "Necesită verificare umană"
    }

    # Înlocuim fiecare mesaj vechi cu cel nou.
    for old, new in replacements.items():
        text = text.replace(old, new)

    return text


# ==================================================
# COLOANELE TABELULUI COMPARATIV
# ==================================================

# Cele trei texte principale afișate în tabel.
TEXT_COLUMNS = [
    "Text original",
    "MarianMT",
    "Traducere umană"
]

# Scorurile de potrivire dintre fragmente.
SCORE_COLUMNS = [
    "Scor MarianMT",
    "Scor uman"
]

# Informațiile despre posibilele probleme.
ANALYSIS_COLUMNS = [
    "Observație",
    "Categorie",
    "Explicație"
]

# Toate informațiile utilizate în analiza internă.
# Unele coloane sunt folosite doar pentru validarea manuală.
DETAIL_COLUMNS = [
    "Scor MarianMT",
    "Scor uman",
    "Scor aliniere",
    "Observație",
    "Categorie",
    "Explicație",
    "Gravitate",
    "Validare",
    "Corectare",
    "Grup"
]


# ==================================================
# PREGĂTIREA DATELOR PENTRU TABEL
# ==================================================

# Transformă rezultatele algoritmului într-un tabel Pandas.

def prepare_dataframe(rows):

    # DataFrame reprezintă un tabel cu rânduri și coloane.
    df = pd.DataFrame(rows)

    # Verificăm dacă toate coloanele necesare există.
    for column in TEXT_COLUMNS + DETAIL_COLUMNS:

        if column not in df.columns:

            # Pentru scorurile lipsă folosim None.
            # Pentru informațiile textuale folosim text gol.
            df[column] = (
                None
                if column.startswith("Scor")
                else ""
            )

    # Returnăm tabelul cu coloanele în ordinea stabilită.
    return df[
        TEXT_COLUMNS + DETAIL_COLUMNS
    ].copy()


# ==================================================
# COLORAREA TABELULUI COMPARATIV
# ==================================================

# Culorile ajută utilizatorul să observe mai ușor
# fragmentele care necesită atenție.
#
# Portocaliu = posibilă problemă.
# Galben = corespondență incertă.
# Roșu = problemă confirmată manual.
# Verde = fragment acceptat manual.

def style_row(row):

    # Inițial, toate celulele sunt fără culoare specială.
    colors = ["" for _ in row]

    # Preluăm observația algoritmului.
    status = str(
        row.get("Observație", "")
    )

    # Preluăm rezultatul verificării manuale.
    validation = str(
        row.get("Validare", "")
    )

    # Obținem denumirile coloanelor.
    columns = list(row.index)

    # ----------------------------------------------
    # COLORAREA TRADUCERII AUTOMATE
    # ----------------------------------------------

    if "MarianMT" in columns:

        # Identificăm poziția coloanei MarianMT.
        position = columns.index("MarianMT")

        # Verde: utilizatorul a acceptat fragmentul.
        if validation in {
            "Acceptată",
            "Strategie acceptabilă"
        }:

            colors[position] = (
                "background-color: #dcfce7;"
                "color: #166534;"
            )

        # Roșu: utilizatorul a confirmat problema.
        elif validation == "Problemă confirmată":

            colors[position] = (
                "background-color: #fee2e2;"
                "color: #991b1b;"
            )

        # Portocaliu: algoritmul a semnalat o posibilă eroare.
        elif any(
            problem in status
            for problem in [
                "Problemă lexicală",
                "Omisiune posibilă în MarianMT",
                "Adaos posibil în MarianMT",
                "Fără corespondență MarianMT",
                "Fragment MarianMT nealiniat",
                "Posibilă eroare de traducere"
            ]
        ):

            colors[position] = (
                "background-color: #ffedd5;"
                "color: #9a3412;"
            )

        # Galben: algoritmul nu este suficient de sigur
        # de corespondența identificată.
        elif any(
            problem in status
            for problem in [
                "Aliniere MarianMT slabă",
                "Corespondență incertă în MarianMT"
            ]
        ):

            colors[position] = (
                "background-color: #fef3c7;"
                "color: #92400e;"
            )

    # ----------------------------------------------
    # COLORAREA TRADUCERII UMANE
    # ----------------------------------------------

    if "Traducere umană" in columns:

        position = columns.index(
            "Traducere umană"
        )

        # Portocaliu: există fragmente fără corespondență.
        # Acestea nu reprezintă automat greșeli.
        if any(
            problem in status
            for problem in [
                "Fără corespondență umană",
                "Adaos posibil în traducerea umană",
                "Fragment uman nealiniat"
            ]
        ):

            colors[position] = (
                "background-color: #ffedd5;"
                "color: #9a3412;"
            )

        # Galben: potrivirea fragmentelor este incertă.
        elif any(
            problem in status
            for problem in [
                "Aliniere umană slabă",
                "Corespondență incertă în traducerea umană"
            ]
        ):

            colors[position] = (
                "background-color: #fef3c7;"
                "color: #92400e;"
            )

    # Returnăm culorile care vor fi aplicate rândului.
    return colors


# ==================================================
# AFIȘAREA REZULTATELOR ALINIERII
# ==================================================

# Această funcție afișează numărul fragmentelor,
# numărul problemelor posibile și scorurile medii.

def show_alignment_results(
    statistics,
    df,
    mode
):

    # Împărțim zona de afișare în două coloane.
    left, right = st.columns(2)

    # Afișăm numărul total de fragmente sau grupuri.
    left.metric(
        "Număr de fragmente"
        if mode == "Fragmente"
        else "Grupuri de propoziții",

        statistics["Fragmente"]
    )

    # Afișăm numărul fragmentelor semnalate de algoritm.
    # Acestea nu sunt neapărat erori confirmate.
    right.metric(
        "Fragmente semnalate"
        if mode == "Fragmente"
        else "Grupuri semnalate",

        statistics["Probleme posibile"]
    )

    # Scorurile medii sunt afișate doar în modul Fragmente.
    if mode == "Fragmente":

        left, right = st.columns(2)

        # Coloanele din care preluăm scorurile.
        score_columns = [
            "Scor MarianMT",
            "Scor uman"
        ]

        # Denumirile afișate în aplicație.
        labels = [
            "Scor mediu MarianMT",
            "Scor mediu uman"
        ]

        # Calculăm separat media pentru fiecare traducere.
        for container, column, label in zip(
            (left, right),
            score_columns,
            labels
        ):

            # Transformăm scorurile în numere.
            # Eliminăm valorile lipsă sau nevalide.
            values = pd.to_numeric(
                df[column],
                errors="coerce"
            ).dropna()

            # mean() calculează media aritmetică.
            # .1f afișează rezultatul cu o singură zecimală.
            container.metric(
                label,

                "—"
                if values.empty
                else f"{values.mean():.1f}%"
            )

        # Explicăm că scorurile măsoară potrivirea,
        # nu calitatea reală a traducerii.
        st.caption(
            "Scorurile sunt indicatori euristici "
            "ai corespondențelor, "
            "nu note ale calității traducerii."
        )

    st.caption(
        "Fragmentele semnalate necesită "
        "verificare manuală."
    )


# ==================================================
# TABELUL PENTRU PROPOZIȚII
# ==================================================

# Acest tabel permite afișarea propozițiilor lungi
# fără ca textul să fie ascuns într-un singur rând.

def show_sentence_table(
    df,
    visible_columns
):

    # Dacă tabelul nu conține rezultate, afișăm un mesaj.
    if df.empty:

        st.info(
            "Nu există rezultate pentru "
            "filtrul selectat."
        )

        return

    # Selectăm doar coloanele care trebuie afișate.
    table_df = df[
        visible_columns
    ].copy()

    # Lista în care salvăm culorile fiecărui rând.
    row_styles = []

    # Parcurgem fiecare rând al tabelului.
    for _, row in df.iterrows():

        # Obținem culorile folosind funcția style_row.
        styles = style_row(row)

        # Asociem fiecare coloană cu stilul său.
        style_map = dict(
            zip(
                row.index,
                styles
            )
        )

        # Păstrăm stilurile coloanelor vizibile.
        row_styles.append(
            [
                style_map.get(column, "")
                for column in visible_columns
            ]
        )

    # Transformăm stilurile într-un tabel.
    style_df = pd.DataFrame(
        row_styles,
        index=table_df.index,
        columns=visible_columns
    )

    # Dacă sunt afișate doar cele trei texte,
    # împărțim lățimea tabelului aproape egal.
    if len(visible_columns) == 3:

        widths = {
            "Text original": "33.33%",
            "MarianMT": "33.33%",
            "Traducere umană": "33.34%"
        }

    # Dacă sunt afișate și explicațiile,
    # stabilim lățimi diferite pentru coloane.
    else:

        widths = {
            "Text original": "22%",
            "MarianMT": "22%",
            "Traducere umană": "22%",
            "Observație": "10%",
            "Categorie": "12%",
            "Explicație": "12%"
        }

    # ----------------------------------------------
    # ASPECTUL TABELULUI
    # ----------------------------------------------

    # CSS stabilește aspectul vizual al tabelului:
    # dimensiunea textului, culorile, marginile și spațierea.

    table_styles = [

        # Stilul general al tabelului.
        {
            "selector": "",
            "props": [
                ("width", "100%"),
                ("table-layout", "fixed"),
                ("border-collapse", "collapse"),
                ("font-size", "14px")
            ]
        },

        # Stilul titlurilor coloanelor.
        {
            "selector": "th",
            "props": [
                ("background-color", "#f1f3f5"),
                ("color", "#374151"),
                ("font-weight", "600"),
                ("text-align", "left"),
                ("padding", "12px"),
                ("border", "1px solid #dfe3e8"),
                ("white-space", "normal"),
                ("overflow-wrap", "anywhere"),
                ("vertical-align", "top")
            ]
        },

        # Stilul celulelor.
        # Textul lung poate continua pe mai multe rânduri.
        {
            "selector": "td",
            "props": [
                ("padding", "12px"),
                ("border", "1px solid #dfe3e8"),
                ("vertical-align", "top"),
                ("text-align", "left"),
                ("white-space", "pre-wrap"),
                ("overflow-wrap", "anywhere"),
                ("word-break", "normal"),
                ("line-height", "1.65")
            ]
        }

    ]

    # Aplicăm lățimea stabilită pentru fiecare coloană.
    for index, column in enumerate(
        visible_columns
    ):

        table_styles.append(
            {
                "selector": f"th.col{index}",
                "props": [
                    (
                        "width",
                        widths.get(column, "auto")
                    )
                ]
            }
        )

    # Aplicăm culorile și aspectul tabelului.
    styled = (

        table_df.style

        .apply(
            lambda _: style_df,
            axis=None
        )

        # Valorile lipsă sunt afișate prin simbolul —.
        # escape protejează textul când este afișat în HTML.
        .format(
            na_rep="—",
            escape="html"
        )

        .set_table_styles(
            table_styles
        )

        # Ascundem numerele rândurilor.
        .hide(
            axis="index"
        )

    )

    # Transformăm tabelul în HTML și îl afișăm în Streamlit.
    st.markdown(
        styled.to_html(),
        unsafe_allow_html=True
    )


# ==================================================
# TABELUL PENTRU FRAGMENTE
# ==================================================

# Afișează fragmentele scurte într-un tabel interactiv,
# împreună cu scorurile și observațiile algoritmului.

def show_fragment_table(
    df,
    visible_columns
):

    # Verificăm dacă există rezultate.
    if df.empty:

        st.info(
            "Nu există rezultate pentru "
            "filtrul selectat."
        )

        return

    # Aplicăm culorile fiecărui rând.
    styled = df.style.apply(
        style_row,
        axis=1
    )

    # Stabilim modul de afișare al fiecărei coloane.
    column_config = {

        # Coloana textului original.
        "Text original":

            st.column_config.TextColumn(
                "Text original",
                width="large"
            ),

        # Coloana traducerii automate.
        "MarianMT":

            st.column_config.TextColumn(
                "MarianMT",
                width="large"
            ),

        # Coloana traducerii umane.
        "Traducere umană":

            st.column_config.TextColumn(
                "Traducere umană",
                width="large"
            ),

        # Scorul MarianMT este afișat printr-o bară.
        "Scor MarianMT":

            st.column_config.ProgressColumn(
                "Scor MarianMT",
                min_value=0,
                max_value=100,
                format="%.1f"
            ),

        # Scorul traducerii umane este afișat printr-o bară.
        "Scor uman":

            st.column_config.ProgressColumn(
                "Scor uman",
                min_value=0,
                max_value=100,
                format="%.1f"
            ),

        # Mesajele despre posibilele probleme.
        "Observație":

            st.column_config.TextColumn(
                "Observație",
                width="large"
            ),

        # Tipul posibilei erori.
        "Categorie":

            st.column_config.TextColumn(
                "Categorie",
                width="large"
            ),

        # Informațiile suplimentare despre problemă.
        "Explicație":

            st.column_config.TextColumn(
                "Explicație",
                width="large"
            )

    }

    # Afișăm tabelul interactiv.
    # Înălțimea depinde de numărul fragmentelor,
    # dar este limitată pentru a nu ocupa întreaga pagină.
    st.dataframe(

        styled,

        hide_index=True,

        use_container_width=True,

        column_order=visible_columns,

        column_config=column_config,

        height=min(
            850,
            max(
                220,
                40 + len(df) * 36
            )
        )

    )


# ==================================================
# INTERFAȚA PRINCIPALĂ A APLICAȚIEI
# ==================================================

# Afișăm titlul aplicației.
st.title(
    "Translation Quality Analyzer"
)

# Descrierea scurtă a scopului proiectului.
st.markdown(
    "Analiza comparativă a traducerilor "
    "literare prin metode hibride "
    "de procesare a limbajului natural."
)

# Lista din care utilizatorul selectează limbile.
direction = st.selectbox(
    "Direcția traducerii",
    list(LANGUAGES)
)

# Câmpul în care utilizatorul introduce textul original.
original = st.text_area(
    "Textul original",
    height=220
)


# ==================================================
# BUTONUL DE TRADUCERE
# ==================================================

# Codul din această secțiune se execută atunci când
# utilizatorul apasă butonul "Traduce textul".

if st.button(
    "Traduce textul",
    type="primary"
):

    # Verificăm dacă utilizatorul a introdus text.
    if not original.strip():

        st.warning(
            "Introdu textul original."
        )

    else:

        # try permite tratarea eventualelor erori.
        try:

            # Afișăm un mesaj cât timp modelul traduce.
            with st.spinner(
                "Se traduce textul..."
            ):

                # Apelăm funcția de traducere pe propoziții.
                source, machine = translate_segments(
                    original,
                    direction
                )

            # Salvăm rezultatele în memoria sesiunii.
            # Streamlit execută din nou codul la interacțiuni,
            # iar session_state permite păstrarea datelor.
            st.session_state["translation"] = (
                original,
                direction,
                source,
                machine
            )

            # Eliminăm cererea veche de analiză,
            # deoarece avem o traducere nouă.
            st.session_state.pop(
                "analysis_request",
                None
            )

        # Dacă apare o eroare, o afișăm în aplicație.
        except Exception as e:

            st.exception(e)


# Încărcăm traducerea salvată în memoria sesiunii.
saved = st.session_state.get(
    "translation"
)


# ==================================================
# AFIȘAREA TRADUCERII AUTOMATE
# ==================================================

# Verificăm dacă traducerea salvată aparține
# textului original și direcției selectate în prezent.

if saved and saved[:2] == (
    original,
    direction
):

    # Extragem listele de propoziții originale și traduse.
    source, machine = saved[2:]

    # Unim propozițiile traduse într-un singur text.
    translated = " ".join(machine)

    # Creăm un identificator pentru traducerea curentă.
    # SHA-256 transformă datele într-un cod de identificare.
    translation_key = hashlib.sha256(
        repr(
            (original, direction)
        ).encode("utf-8")
    ).hexdigest()[:16]

    # Afișăm traducerea automată.
    # disabled=True nu permite modificarea acestui câmp.
    st.text_area(
        "Traducerea MarianMT",
        value=translated,
        height=220,
        disabled=True,
        key="translation_" + translation_key
    )

    # Câmpul pentru introducerea traducerii umane.
    reference = st.text_area(
        "Traducerea umană de referință",
        height=220
    )

    # Grupăm datele necesare identificării analizei.
    request = (
        original,
        direction,
        reference
    )

    # ----------------------------------------------
    # BUTONUL DE ANALIZĂ
    # ----------------------------------------------

    if st.button(
        "Analizează calitatea traducerii",
        type="primary"
    ):

        # Verificăm dacă traducerea umană a fost introdusă.
        if reference.strip():

            # Salvăm cererea de analiză.
            st.session_state[
                "analysis_request"
            ] = request

        else:

            st.warning(
                "Introdu traducerea umană."
            )


    # ==============================================
    # ANALIZA PRINCIPALĂ
    # ==============================================

    # Analiza este afișată doar dacă utilizatorul
    # a introdus traducerea umană și a apăsat butonul.

    if (
        reference.strip()
        and st.session_state.get(
            "analysis_request"
        ) == request
    ):

        st.divider()

        st.header(
            "Alinierea traducerilor"
        )

        # Împărțim opțiunile în două coloane.
        left, right = st.columns(2)

        # ------------------------------------------
        # SELECTAREA NIVELULUI DE ANALIZĂ
        # ------------------------------------------

        with left:

            # Utilizatorul poate compara fragmente
            # sau propoziții întregi.
            mode = st.radio(
                "Nivelul de analiză",
                [
                    "Fragmente",
                    "Propoziții"
                ],
                horizontal=True
            )

        # ------------------------------------------
        # SELECTAREA METODEI DE ALINIERE
        # ------------------------------------------

        with right:

            # Pentru română-engleză sunt disponibile
            # cele patru metode de aliniere.
            if direction.startswith("Română"):

                method = st.selectbox(
                    "Metoda de aliniere",
                    METHODS,
                    index=3
                )

            # Pentru engleză-română folosim metoda hibridă,
            # bazată pe SimAlign și similaritatea semantică.
            else:

                method = "Hibrid"

                st.info(
                    "Pentru engleză → română "
                    "se utilizează SimAlign "
                    "și similaritatea semantică."
                )

        try:

            # --------------------------------------
            # APELAREA ALGORITMULUI DE ALINIERE
            # --------------------------------------

            with st.spinner(
                "Se calculează corespondențele "
                "dintre fragmente..."
            ):

                # Funcția se află în hybrid_alignment.py.
                # Primește cele trei texte și metoda aleasă.
                # Returnează rândurile tabelului comparativ.
                rows = build_hybrid_table(
                    source,
                    machine,
                    reference,
                    direction,
                    method=method,
                    mode=mode
                )

            # Verificăm dacă algoritmul a returnat rezultate.
            if not rows:

                st.warning(
                    "Nu au fost identificate "
                    "fragmente pentru analiză."
                )

                # Oprim executarea acestei analize.
                st.stop()


            # ======================================
            # CALCULAREA STATISTICILOR
            # ======================================

            # Calculăm numărul fragmentelor,
            # acoperirea textelor și problemele posibile.
            statistics = coverage_statistics(
                rows,
                original,
                translated,
                reference
            )

            # Transformăm rezultatele într-un tabel Pandas.
            df = prepare_dataframe(rows)

            st.subheader(
                "Rezultatele alinierii"
            )

            # Afișăm numărul fragmentelor și scorurile medii.
            show_alignment_results(
                statistics,
                df,
                mode
            )


            # ======================================
            # TABELUL COMPARATIV
            # ======================================

            st.divider()

            st.subheader(
                "Tabelul comparativ"
            )

            # Creăm un identificator pentru analiza curentă.
            # Acesta depinde de texte, metodă și nivelul analizei.
            table_key = hashlib.sha256(
                repr(
                    (
                        request,
                        method,
                        mode,
                        "V2"
                    )
                ).encode("utf-8")
            ).hexdigest()[:16]

            # Utilizatorul poate doar vizualiza rezultatele
            # sau le poate verifica și corecta manual.
            workspace = st.radio(
                "Modul de lucru",
                [
                    "Vizualizare",
                    "Validare și adnotare"
                ],
                horizontal=True,
                key="workspace_" + table_key
            )

            # Identificatorul folosit pentru salvarea adnotărilor.
            # Include metoda și nivelul analizei,
            # pentru a separa rezultatele diferite.
            annotation_method = (
                f"V2 | {direction} | "
                f"{method} | {mode}"
            )


            # ======================================
            # MODUL DE VIZUALIZARE
            # ======================================

            if workspace == "Vizualizare":

                # Căutăm adnotările salvate anterior
                # pentru aceleași texte și aceeași metodă.
                saved_annotations = load_annotations(
                    original,
                    translated,
                    reference,
                    annotation_method
                )

                # Creăm o copie a tabelului pentru afișare.
                # Astfel nu modificăm rezultatele inițiale.
                display_df = df.copy()

                # Verificăm dacă există adnotări salvate
                # și dacă numărul rândurilor corespunde.
                if (
                    saved_annotations is not None
                    and len(saved_annotations) == len(df)
                ):

                    # Transformăm adnotările într-un tabel.
                    saved_df = pd.DataFrame(
                        saved_annotations
                    )

                    # Preluăm informațiile corectate manual.
                    for column in [
                        "Text original",
                        "MarianMT",
                        "Traducere umană",
                        "Categorie",
                        "Gravitate",
                        "Validare",
                        "Explicație",
                        "Corectare"
                    ]:

                        # Înlocuim coloana dacă există
                        # în datele salvate.
                        if column in saved_df:

                            display_df[column] = (
                                saved_df[column].values
                            )

                    st.caption(
                        "Sunt afișate și "
                        "adnotările salvate."
                    )

                # ----------------------------------
                # OPȚIUNILE TABELULUI
                # ----------------------------------

                col1, col2 = st.columns(2)

                with col1:

                    # Permite afișarea sau ascunderea
                    # scorurilor și explicațiilor.
                    detailed = st.checkbox(

                        "Afișează indicatorii detaliați",

                        value=(
                            mode == "Fragmente"
                        ),

                        key="details_" + table_key
                    )

                with col2:

                    # Permite afișarea doar a fragmentelor
                    # semnalate de algoritm sau confirmate manual.
                    only_problems = st.checkbox(
                        "Afișează numai "
                        "fragmentele semnalate",
                        value=False,
                        key="problems_" + table_key
                    )

                # ----------------------------------
                # FILTRAREA REZULTATELOR
                # ----------------------------------

                if only_problems:

                    # Aplicăm filtrul folosind observațiile
                    # și rezultatele validării manuale.
                    display_df = display_df[
                        (
                            display_df["Observație"]
                            != "De validat"
                        )
                        |
                        (
                            display_df["Validare"]
                            == "Problemă confirmată"
                        )
                    ].copy()

                # Transformăm codurile erorilor
                # în denumiri complete.
                display_df["Categorie"] = (
                    display_df["Categorie"]
                    .apply(expand_categories)
                )

                # Simplificăm mesajele din observații.
                display_df["Observație"] = (
                    display_df["Observație"]
                    .apply(expand_observations)
                )

                # Inițial afișăm doar cele trei texte.
                visible_columns = TEXT_COLUMNS.copy()

                # Dacă utilizatorul dorește detalii,
                # adăugăm coloanele suplimentare.
                if detailed:

                    # Scorurile sunt afișate doar
                    # în modul de analiză pe fragmente.
                    if mode == "Fragmente":

                        visible_columns += SCORE_COLUMNS

                    visible_columns += ANALYSIS_COLUMNS

                # ----------------------------------
                # ALEGEREA TIPULUI DE TABEL
                # ----------------------------------

                # Pentru propoziții folosim tabelul HTML,
                # care permite afișarea textelor lungi.
                if mode == "Propoziții":

                    show_sentence_table(
                        display_df,
                        visible_columns
                    )

                # Pentru fragmente folosim tabelul interactiv.
                else:

                    show_fragment_table(
                        display_df,
                        visible_columns
                    )

                # Explicăm semnificația culorilor automate.
                st.markdown(
                    "🟠 Posibilă eroare de traducere · "
                    "🟡 Corespondență incertă"
                )

                # Dacă există rezultate validate manual,
                # explicăm și culorile folosite pentru acestea.
                if display_df["Validare"].isin(
                    [
                        "Problemă confirmată",
                        "Acceptată",
                        "Strategie acceptabilă"
                    ]
                ).any():

                    st.caption(
                        "Culorile roșu și verde indică "
                        "rezultatele validării manuale."
                    )


            # ======================================
            # VALIDAREA ȘI ADNOTAREA MANUALĂ
            # ======================================

            # Această secțiune se afișează atunci când
            # utilizatorul selectează Validare și adnotare.

            else:

                # Apelăm modulul annotation_manager.py.
                # Acesta permite verificarea, corectarea
                # și salvarea rezultatelor în SQLite.
                show_annotation_workspace(
                    rows,
                    original,
                    translated,
                    reference,
                    annotation_method
                )

                # Informăm utilizatorul unde sunt salvate datele.
                # Scorurile inițiale nu sunt recalculate
                # după modificările făcute manual.
                st.caption(
                    "Adnotările sunt salvate local "
                    "în annotations.db. "
                    "Scorurile automate nu sunt "
                    "recalculate după corectarea "
                    "manuală a fragmentelor."
                )


            # ======================================
            # COMPARAREA AUTOMATĂ A METODELOR
            # ======================================

            # Compararea celor patru metode este disponibilă
            # pentru direcția română-engleză.

            if direction.startswith("Română"):

                st.divider()

                # expander creează o secțiune
                # care poate fi deschisă sau închisă.
                with st.expander(
                    "Compararea automată "
                    "a metodelor de aliniere"
                ):

                    # Apelăm alignment_evaluation.py.
                    # Acesta compară metodele folosind
                    # aceleași texte și aceeași traducere.
                    show_alignment_evaluation(
                        source,
                        machine,
                        reference,
                        direction
                    )


            # ======================================
            # METODOLOGIA ALGORITMULUI
            # ======================================

            # Această secțiune conține explicații
            # despre modul de funcționare al aplicației.
            # Textul este afișat utilizatorului,
            # nu reprezintă instrucțiuni ale algoritmului.

            st.divider()

            with st.expander(
                "Metodologia algoritmului"
            ):

                st.markdown("""
### 1. Segmentarea textului

Stanza identifică propozițiile și
relațiile sintactice.

Textul original este împărțit în
fragmente lingvistice prin programare
dinamică.

Expresiile identificate în dicționarul
literar sunt protejate împotriva
fragmentării.

### 2. Traducerea automată

MarianMT traduce propozițiile separat.

Această abordare reduce riscul
trunchierii textelor lungi, dar poate
reduce contextul disponibil modelului.

### 3. Cross-Attention

Distribuțiile atenției oferă indicii
despre relațiile dintre tokenii
originalului și ai traducerii automate.

Atenția nu constituie o explicație
lingvistică sigură a traducerii.

### 4. SimAlign

SimAlign identifică legături între
cuvintele textelor bilingve.

### 5. Similaritatea semantică

Sentence Transformers compară
reprezentările multilingve ale
fragmentelor.

### 6. Alinierea nesecvențială

Fragmentele originalului sunt aliniate
independent cu traducerea automată
și traducerea umană.

Algoritmul permite schimbarea controlată
a ordinii fragmentelor în traducere.

Metoda Beam Search explorează mai multe
combinații de corespondențe, fără
reutilizarea pozițiilor deja atribuite.

### 7. Detectarea problemelor

Dicționarul literar și regulile
lexicale semnalează posibile probleme.

Fragmentele nealiniate pot reprezenta
omisiuni, adaosuri, reformulări sau
limite ale algoritmului.

### 8. Validarea umană

Utilizatorul poate verifica
fragmentele, introduce categorii
de erori, gravitatea și explicațiile.

Adnotările sunt salvate local
într-o bază de date SQLite.

### 9. Compararea automată a metodelor

Cele patru metode sunt comparate
pe întregul text, utilizând aceeași
traducere automată.

Indicatorii includ similaritatea
semantică, acoperirea originalului,
fragmentele nealiniate, corespondențele
incerte și timpul de procesare.

### 10. Limitele metodei

Scorurile de aliniere sunt euristice.

Beam Search reprezintă o optimizare
aproximativă și nu garantează
soluția globală optimă.

Alinierea traducerii umane folosește
SimAlign și similaritate semantică.

Pentru grupurile formate din mai multe
propoziții, atenția recalculată nu
reproduce exact generarea inițială.

La nivel de propoziții, tabelul poate
conține grupuri de mai multe propoziții
care formează o corespondență.

Comparația automată nu înlocuiește
evaluarea pe un corpus adnotat manual.
                """)


            # ======================================
            # ANALIZA CALITĂȚII TRADUCERII
            # ======================================

            st.divider()

            st.header(
                "Analiza calității traducerii"
            )

            # Apelăm modulul advanced_analysis.py.
            #
            # Acesta răspunde de:
            # - Evaluarea BLEU, chrF, TER și BERTScore.
            # - Dicționarul literar.
            # - Analiza gramaticală.
            # - Identificarea problemelor.
            # - Experimentul cu textul modernizat.
            # - Raportul final.

            show_advanced_analysis(
                original,
                translated,
                reference,
                direction,

                # Funcția lambda permite modulului avansat
                # să traducă și textul modernizat.
                # [1] preia lista propozițiilor traduse.
                translate=lambda text: " ".join(
                    translate_segments(
                        text,
                        direction
                    )[1]
                ),

                # zip formează perechi între propozițiile
                # originale și propozițiile traduse.
                segments=list(
                    zip(
                        source,
                        machine
                    )
                )
            )

        # ==========================================
        # TRATAREA ERORILOR
        # ==========================================

        # Dacă apare o eroare în timpul analizei,
        # aceasta este afișată în interfața aplicației.
        except Exception as e:

            st.exception(e)
