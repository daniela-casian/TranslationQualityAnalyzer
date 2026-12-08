
import re


def normalize_text(text):
    # Uniformizam caracterele de rand nou
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Eliminam spatiile si tab-urile inutile
    text = re.sub(r"[ \t]+", " ", text)

    # Eliminam randurile goale in exces
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Eliminam spatiile de la inceput si sfarsit
    text = text.strip()

    # Transformam literele mari in litere mici
    text = text.lower()

    return text


def split_sentences(text):
    # Impartim textul in propozitii
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    # Eliminam elementele goale
    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    return sentences

def compare_sentences(original_text, translated_text):

    # Impartim textul original in propozitii
    original_sentences = split_sentences(original_text)

    # Impartim traducerea in propozitii
    translated_sentences = split_sentences(translated_text)

    # Asociem propozitiile dupa pozitie
    comparisons = []

    for i in range(min(len(original_sentences), len(translated_sentences))):

        comparisons.append({
            "original": original_sentences[i],
            "translation": translated_sentences[i]
        })

    return comparisons