
# Biblioteca pentru căutarea cuvintelor și expresiilor.
import re

# Biblioteca pentru afișarea sigură a textului în HTML.
import html


# ==================================================
# DICȚIONARUL LITERAR
# ==================================================

# Fiecare intrare conține 6 informații:
#
# 1. Cuvântul sau expresia din textul original.
# 2. Varianta modernă în limba română.
# 3. Categoria cuvântului sau expresiei.
# 4. Posibilele traduceri corecte în engleză.
# 5. Traducerile suspecte sau greșite.
# 6. Codul posibilei erori.
#
# Simbolul | separă mai multe variante de traducere.
#
# LEX = alegere lexicală greșită.
# MIS = interpretare greșită a sensului.
# LIT/CAL = traducere literală.
# IDI/MET = traducere greșită a unei expresii.
# CR = problemă de adaptare culturală.


ENTRIES = [

    # ==============================================
    # EXPRESII ȘI CUVINTE LITERARE
    # ==============================================

    (
        "stă pe gânduri",
        "stă gânditor",
        "expresie",
        "ponder|thoughtfully|lost in thought",
        "lies on the thoughts",
        "LIT/CAL"
    ),

    (
        "aproape un ceas",
        "aproape o oră",
        "expresie temporală",
        "hour",
        "clock",
        "MIS"
    ),

    (
        "hangiul",
        "administratorul hanului",
        "termen istoric",
        "innkeeper|proprietor|keeper",
        "hangi",
        "LEX"
    ),

    (
        "hangiu",
        "administrator de han",
        "termen istoric",
        "innkeeper|proprietor|keeper",
        "hangi|hangiu",
        "LEX"
    ),

    (
        "hangiului",
        "administratorului hanului",
        "termen istoric",
        "innkeeper|proprietor|keeper",
        "hangi",
        "LEX"
    ),

    (
        "dughenii",
        "prăvăliei",
        "formă veche",
        "shop|store",
        "pre-Dugenian",
        "LEX"
    ),

    (
        "dugheană",
        "prăvălie",
        "termen vechi",
        "shop|store",
        "",
        "LEX"
    ),

    (
        "umbrarul",
        "acoperișul care ține umbră",
        "termen vechi",
        "canopy|awning|roof",
        "shadow",
        "MIS"
    ),

    (
        "umbrar",
        "acoperiș care ține umbră",
        "termen vechi",
        "canopy|awning|roof",
        "",
        "MIS"
    ),

    (
        "subt",
        "sub",
        "formă veche",
        "under|beneath|below",
        "",
        "LEX"
    ),

    (
        "dilijența",
        "diligența",
        "termen istoric",
        "stage|stagecoach|coach",
        "",
        "LEX"
    ),

    (
        "diligența",
        "trăsura pentru transportul călătorilor",
        "termen istoric",
        "stage|stagecoach|coach",
        "",
        "LEX"
    ),

    (
        "diligență",
        "trăsură pentru transportul călătorilor",
        "termen istoric",
        "stage|stagecoach|coach",
        "",
        "LEX"
    ),

    (
        "odaie",
        "cameră",
        "termen vechi",
        "room",
        "",
        "LEX"
    ),

    (
        "odaia",
        "camera",
        "termen vechi",
        "room",
        "",
        "LEX"
    ),

    (
        "iatac",
        "dormitor",
        "termen vechi",
        "bedroom|chamber",
        "",
        "LEX"
    ),

    (
        "pridvor",
        "verandă",
        "termen tradițional",
        "porch|veranda",
        "",
        "CR"
    ),

    (
        "năframă",
        "basma",
        "termen tradițional",
        "headscarf|kerchief",
        "",
        "CR"
    ),

    (
        "birjar",
        "conducător de trăsură",
        "termen istoric",
        "coachman|driver",
        "",
        "CR"
    ),

    (
        "zapis",
        "document scris",
        "termen istoric",
        "deed|document",
        "",
        "CR"
    ),

    (
        "leat",
        "an",
        "termen vechi",
        "year",
        "",
        "LEX"
    ),

    (
        "slujnică",
        "servitoare",
        "termen vechi",
        "maid|servant",
        "",
        "LEX"
    ),

    (
        "bagă de seamă",
        "observă",
        "expresie",
        "notice|observe|pay attention",
        "",
        "IDI/MET"
    ),


    # ==============================================
    # TERMENI DIN PRIMA PARTE A TEXTULUI
    # ==============================================

    (
        "precupeț",
        "mic negustor",
        "termen vechi",
        "huckster|merchant|vendor",
        "precipetous|precupeteur",
        "LEX"
    ),

    (
        "samsar",
        "intermediar comercial",
        "termen contextual",
        "broker|middleman|go-between",
        "samsar",
        "LEX"
    ),

    (
        "telal",
        "negustor de haine vechi",
        "termen contextual",
        "dealer|merchant",
        "telal|stretcher",
        "LEX"
    ),

    (
        "straie",
        "haine",
        "termen vechi",
        "clothes|garments|clothing",
        "road",
        "LEX"
    ),

    (
        "Ieși",
        "Iași",
        "nume istoric",
        "Jassy|Iasi|Iași|Jassy",
        "Jessi|Ishei",
        "LEX"
    ),

    (
        "dughiană",
        "prăvălie",
        "formă veche",
        "shop|store|house",
        "duchy",
        "LEX"
    ),

    (
        "vinațuri",
        "vinuri",
        "formă veche",
        "wine|wines",
        "guilt",
        "LEX"
    ),

    (
        "boloboc",
        "butoi",
        "regionalism",
        "barrel|cask",
        "bowl|bolobac",
        "LEX"
    ),

    (
        "privigherea",
        "supravegherea",
        "formă veche",
        "supervision|care|watch",
        "",
        "LEX"
    ),

    (
        "piarză",
        "piardă",
        "formă veche",
        "lose|losing",
        "",
        "LEX"
    ),

    (
        "prins de friguri",
        "cuprins de febră",
        "expresie contextuală",
        "fever|feverish",
        "colds",
        "MIS"
    ),

    (
        "crâmpei",
        "bucată",
        "termen contextual",
        "piece|stick|fragment",
        "cramp",
        "LEX"
    ),

    (
        "împărțeala",
        "împărțirea",
        "formă veche",
        "division|sharing|distribution",
        "",
        "LEX"
    ),

    (
        "petrecere pentru el",
        "distracție pentru el",
        "expresie contextuală",
        "amusement|entertainment|pleasure",
        "party",
        "MIS"
    ),

    (
        "ulicioară",
        "străduță",
        "termen contextual",
        "street|lane|alley",
        "lollipop|luxuries",
        "LEX"
    ),

    (
        "hamali",
        "muncitori care transportă mărfuri",
        "termen contextual",
        "porters|carriers|laborers|labourers",
        "hamlets|hammocks",
        "LEX"
    ),

    (
        "mărunțișuri",
        "obiecte mărunte",
        "termen contextual",
        "goods|trinkets|wares",
        "croissants|pedestal",
        "LEX"
    ),


    # ==============================================
    # TERMENI ȘI EXPRESII NOI DIN FRAGMENTUL EXTINS
    # ==============================================

    (
        "sălbătăcia",
        "brutalitatea",
        "termen contextual",
        "brutality|violence|cruelty|horror",
        "the wild",
        "MIS"
    ),

    (
        "dete un țipăt",
        "scoase un țipăt",
        "expresie cu formă veche",
        "let out a scream|cried out|shrieked|screamed",
        "holds a scream",
        "MIS"
    ),

    (
        "dete",
        "dădu",
        "formă veche",
        "gave|let out",
        "",
        "LEX"
    ),

    (
        "mizerabilul",
        "ticălosul",
        "termen contextual",
        "villain|scoundrel|wretch|porter",
        "the miserable",
        "MIS"
    ),

    (
        "ogradă",
        "curte",
        "regionalism",
        "yard|courtyard|enclosure",
        "the way",
        "LEX"
    ),

    (
        "ridică mâna asupră-i",
        "ridică mâna asupra lui",
        "expresie cu formă veche",
        "raised his hand|raises his hand|threatening hand",
        "",
        "MIS"
    ),

    (
        "asupră-i",
        "asupra lui",
        "formă veche",
        "at him|against him|over him|to him",
        "",
        "LEX"
    ),

    (
        "pică leșinat",
        "leșină",
        "expresie contextuală",
        "fainted|fell unconscious|falls unconscious",
        "",
        "LEX"
    ),

    (
        "de spaimă",
        "de frică",
        "expresie contextuală",
        "from fear|with fear|from terror|with terror",
        "by fear",
        "LEX"
    ),

    (
        "zăcere",
        "perioadă de boală",
        "termen vechi",
        "illness|sickness|ill|bedridden",
        "prison",
        "MIS"
    ),

    (
        "stăpân",
        "patron",
        "termen contextual",
        "employer|master|owner|boss",
        "",
        "LEX"
    ),

    (
        "lupta grea pentru viață",
        "lupta grea pentru existență",
        "expresie contextuală",
        "fight for existence|struggle for life|struggle for survival|fight for life",
        "",
        "MIS"
    ),

    (
        "ostenește soarta rea",
        "învinge soarta potrivnică",
        "expresie figurată",
        "overcome|overcomes|misfortune|wears down",
        "stands for bad fate",
        "IDI/MET"
    ),

    (
        "Fratele Surei",
        "Fratele Surei",
        "expresie cu nume propriu",
        "Sura's brother|brother of Sura|Sura’s brother",
        "Sister's brother",
        "MIS"
    ),

    (
        "urmă negoțul",
        "continuă comerțul",
        "expresie cu formă veche",
        "carried it on|carried on|continued the business|continued trading",
        "follows the bargain",
        "MIS"
    ),

    (
        "negoțul",
        "comerțul",
        "termen vechi",
        "trade|business|commerce",
        "bargain",
        "LEX"
    ),

    (
        "negoț",
        "comerț",
        "termen vechi",
        "trade|business|commerce",
        "",
        "LEX"
    ),

    (
        "pe seama lui",
        "pe cont propriu",
        "expresie contextuală",
        "on his own account|on his own behalf|for himself",
        "",
        "IDI/MET"
    ),

    (
        "aci",
        "aici",
        "formă veche",
        "here",
        "",
        "LEX"
    ),

    (
        "acuma",
        "acum",
        "formă populară",
        "now|at present",
        "",
        "LEX"
    ),

    (
        "avere bunicică",
        "avere destul de mare",
        "expresie contextuală",
        "small fortune|modest fortune|considerable fortune|small competence|modest wealth",
        "granny fortune",
        "MIS"
    ),

    (
        "bunicică",
        "destul de bună",
        "formă populară",
        "modest|considerable|decent|fairly good",
        "granny",
        "MIS"
    ),

    (
        "totdeauna",
        "întotdeauna",
        "formă veche",
        "always|at any time",
        "",
        "LEX"
    ),

    (
        "face parale",
        "valorează bani",
        "expresie populară",
        "worth money|worth a lot|equivalent in gold|valuable|fetches a good price",
        "makes parallels",
        "IDI/MET"
    ),

    (
        "parale",
        "bani",
        "termen vechi",
        "money|cash|coins",
        "parallels",
        "LEX"
    ),

    (
        "de sărăcie a scăpat",
        "a scăpat de sărăcie",
        "expresie contextuală",
        "escaped poverty|escaped from poverty|freed himself from poverty|got out of poverty",
        "poverty escaped",
        "MIS"
    ),

    (
        "friguri de baltă",
        "malarie",
        "expresie veche",
        "marsh fever|malaria|malarial fever|ague",
        "colds of the dump",
        "MIS"
    ),

    (
        "friguri",
        "febră",
        "termen contextual",
        "fever|chills|ague",
        "colds",
        "MIS"
    ),

    (
        "pricinași",
        "certăreți",
        "termen vechi",
        "quarrelsome|argumentative|contentious",
        "persuasive",
        "LEX"
    ),

    (
        "ocări",
        "insulte",
        "termen vechi",
        "insults|abuse|harsh words|reproaches",
        "occurrences",
        "LEX"
    ),

    (
        "batjocuri",
        "luări în râs",
        "termen contextual",
        "mockery|ridicule|scorn|taunts|ridicules",
        "",
        "LEX"
    ),

    (
        "suduituri",
        "înjurături",
        "termen popular",
        "curses|swearing|abuse",
        "sweats",
        "LEX"
    ),

    (
        "acuzări",
        "acuzații",
        "formă veche",
        "accusations|complaints|allegations",
        "",
        "LEX"
    ),

    (
        "vitriol",
        "vitriol",
        "termen istoric",
        "vitriol",
        "",
        "LEX"
    ),

    (
        "suflet ce se clatină ușor",
        "fire sensibilă și vulnerabilă",
        "expresie figurată",
        "sensitive nature|nervous nature|sensitive soul|sensitive|easily shaken",
        "soul that glimmers easily",
        "IDI/MET"
    ),

    (
        "muncește acum pe Leiba",
        "îl chinuie acum pe Leiba",
        "expresie contextuală",
        "torments|troubles|makes Leiba suffer|distresses",
        "works on Leiba",
        "MIS"
    ),

    (
        "tremurătura frigurilor",
        "tremuratul provocat de febră",
        "expresie contextuală",
        "shivering|fever|chills|feverish trembling",
        "cold shaking",
        "MIS"
    ),

    (
        "goi ticălos",
        "neevreu ticălos",
        "expresie culturală",
        "gentile|non-Jew|dog of a Christian|Christian",
        "naked bastard",
        "CR"
    ),

    (
        "goi",
        "neevreu",
        "termen cultural",
        "gentile|non-Jew|Christian",
        "naked",
        "MIS"
    ),

    (
        "ticălos",
        "nemernic",
        "termen contextual",
        "scoundrel|villain|wretch|bastard",
        "",
        "LEX"
    ),

    (
        "oftând",
        "suspinând",
        "termen contextual",
        "sighing|with a sigh|sighed|sighs",
        "by offering",
        "LEX"
    )
]


# ==================================================
# ORGANIZAREA DICȚIONARULUI
# ==================================================

# Transformăm lista într-un dicționar Python.
# Astfel putem găsi rapid informațiile unui cuvânt.
#
# casefold() permite căutarea indiferent dacă
# textul conține litere mari sau mici.

LOOKUP = {
    entry[0].casefold(): entry
    for entry in ENTRIES
}


# ==================================================
# PREGĂTIREA CĂUTĂRII
# ==================================================

# Sortăm expresiile de la cea mai lungă la cea mai scurtă.
#
# De exemplu, căutăm mai întâi "friguri de baltă"
# și abia după aceea cuvântul "friguri".
#
# Astfel evităm separarea inutilă a expresiilor.

PATTERN = re.compile(

    r"(?<!\w)(?:"

    + "|".join(

        re.escape(entry[0])

        for entry in sorted(
            ENTRIES,
            key=lambda entry: len(entry[0]),
            reverse=True
        )

    )

    + r")(?!\w)",

    re.I

)


# ==================================================
# IDENTIFICAREA CUVINTELOR DIN DICȚIONAR
# ==================================================

# Funcția primește textul original.
# Caută toate cuvintele și expresiile cunoscute.
# Returnează cuvântul găsit și informațiile sale.

def find_entries(text):

    return [

        (
            match,
            LOOKUP[match.group().casefold()]
        )

        for match in PATTERN.finditer(text)

    ]


# ==================================================
# MODERNIZAREA TEXTULUI
# ==================================================

# Această funcție înlocuiește cuvintele vechi
# cu variantele lor moderne.
#
# Exemplu:
# "boloboc" devine "butoi".
# "vinațuri" devine "vinuri".
#
# Funcția este utilizată în secțiunea Experiment.

def modernize_text(text):

    # Funcția internă stabilește noua variantă.
    def replace(match):

        # Căutăm varianta modernă din dicționar.
        new = LOOKUP[
            match.group().casefold()
        ][1]

        # Păstrăm litera mare de la început,
        # dacă termenul original începe cu literă mare.
        if match.group()[0].isupper():

            return new.capitalize()

        return new

    # Înlocuim toate expresiile identificate.
    return PATTERN.sub(
        replace,
        text
    )


# ==================================================
# EVIDENȚIEREA CUVINTELOR ÎN TEXT
# ==================================================

# Funcția colorează cuvintele și expresiile
# care există în dicționar.
#
# Este utilizată în secțiunea Dicționar
# din interfața aplicației.

def highlight_text(text):

    # Lista în care construim textul evidențiat.
    parts = []

    # Poziția de la care continuăm căutarea.
    end = 0

    # Parcurgem toate expresiile identificate.
    for match, entry in find_entries(text):

        # Adăugăm textul obișnuit și expresia evidențiată.
        # html.escape protejează afișarea textului.
        # Marcajul HTML mark evidențiază expresia.

        parts.extend([

            html.escape(
                text[end:match.start()]
            ),

            "<mark>"

            + html.escape(
                match.group()
            )

            + "</mark>"

        ])

        # Salvăm poziția de sfârșit a expresiei.
        end = match.end()

    # Adăugăm partea rămasă din text.
    parts.append(
        html.escape(text[end:])
    )

    # Unim toate fragmentele și păstrăm rândurile.
    return "".join(parts).replace(
        "\n",
        "<br>"
    )
