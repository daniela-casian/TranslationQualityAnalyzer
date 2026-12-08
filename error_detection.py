
import re

from collections import Counter
from literary_dictionary import find_entries


def contains(text, alternatives):

    return [
        a
        for a in alternatives.split("|")
        if a and re.search(
            r"(?<!\w)" + re.escape(a) + r"(?!\w)",
            text,
            re.I
        )
    ]


def detect_dictionary(source, target):

    rows = []

    for m, e in find_entries(source):

        old, new, category, expected, bad, code = e

        found = contains(target, expected)

        suspicious = contains(target, bad)

        if suspicious or not found:

            rows.append({

                "Cod": code,

                "Original": m.group(),

                "Indiciu în traducere":
                    ", ".join(suspicious)
                    or "Echivalentul din dicționar nu a fost găsit",

                "Echivalente propuse":
                    expected.replace("|", ", "),

                "Explicație":
                    "Potrivire în segmentul analizat, "
                    "nu aliniere confirmată.",

                "Validare": "De verificat"

            })

    return rows


def check_information(source, target, grammar):

    rows = []

    proper_names = grammar.loc[
        grammar["Partea de vorbire"] == "Nume propriu",
        "Cuvânt"
    ]

    for word in sorted(set(proper_names)):

        rows.append({

            "Element": word,

            "Tip": "Nume propriu",

            "Rezultat":
                "Prezent textual"
                if contains(target, word)
                else "De verificat"

        })

    a = Counter(
        re.findall(r"\d+(?:[.,]\d+)*", source)
    )

    b = Counter(
        re.findall(r"\d+(?:[.,]\d+)*", target)
    )

    for n in sorted(a.keys() | b.keys()):

        rows.append({

            "Element": n,

            "Tip": "Număr scris cu cifre",

            "Rezultat":
                "Același număr de apariții"
                if a[n] == b[n]
                else f"De verificat: {a[n]} → {b[n]}"

        })

    return rows
