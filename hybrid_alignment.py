
import re
import numpy as np
import streamlit as st

from difflib import SequenceMatcher

from advanced_analysis import (
    load_stanza,
    aligner
)

from segmented_analysis import (
    embeddings,
    sentences,
    align_sentences
)

from marian_attention import (
    get_attention_matrix
)

from literary_dictionary import (
    find_entries
)

from error_detection import (
    detect_dictionary
)


# ==================================================
# CONFIGURARE
# ==================================================

METHODS = [
    "SimAlign",
    "Cross-Attention",
    "Cross-Attention + Stanza",
    "Hibrid"
]

MIN_FRAGMENT = 3
IDEAL_FRAGMENT = 5
MAX_FRAGMENT = 9

MAX_TARGET_SPAN = 15

BEAM_SIZE = 100

MIN_ALIGNMENT_SCORE = 0.30


# ==================================================
# TOKENIZARE
# ==================================================

def tokenize(text):

    return re.findall(
        r"\S+",
        text
    )


def clean_word(word):

    return re.sub(
        r"[^\w]",
        "",
        word.casefold()
    )


def token_positions(text):

    return list(
        re.finditer(r"\S+", text)
    )


def fragment_text(tokens, start, end):

    return " ".join(
        tokens[start:end]
    )


# ==================================================
# PROTEJAREA EXPRESIILOR LITERARE
# ==================================================

def protected_boundaries(text, lang="ro"):

    protected = set()

    if lang != "ro":

        return protected

    positions = token_positions(text)

    for match, entry in find_entries(text):

        indices = [

            i

            for i, position in enumerate(
                positions
            )

            if (
                position.start() < match.end()
                and position.end() > match.start()
            )

        ]

        if indices:

            protected.update(
                range(
                    indices[0] + 1,
                    indices[-1] + 1
                )
            )

    return protected


# ==================================================
# ANALIZA SINTACTICA
# ==================================================

@st.cache_data(show_spinner=False)
def syntax_information(text, lang="ro"):

    tokens = tokenize(text)

    positions = token_positions(text)

    boundaries = {}

    pos_tags = {}

    dependencies = []

    doc = load_stanza(lang)(text)

    for sentence in doc.sentences:

        word_map = {}

        for token in sentence.tokens:

            start = token.start_char

            if start is None:

                continue

            index = next(

                (
                    i

                    for i, position in enumerate(
                        positions
                    )

                    if (
                        position.start()
                        <= start
                        < position.end()
                    )
                ),

                None

            )

            if index is None:

                continue

            for word in token.words:

                word_map[word.id] = index

                pos_tags[index] = word.upos

                relation = (
                    word.deprel or ""
                ).split(":")[0]

                if relation in {
                    "advcl",
                    "ccomp",
                    "conj",
                    "parataxis"
                }:

                    boundaries[index] = max(
                        boundaries.get(index, 0),
                        0.8
                    )

                elif relation in {
                    "nsubj",
                    "obj",
                    "obl"
                }:

                    boundaries[index] = max(
                        boundaries.get(index, 0),
                        0.4
                    )

        for word in sentence.words:

            if (
                word.id in word_map
                and word.head in word_map
            ):

                a = word_map[word.id]

                b = word_map[word.head]

                relation = (
                    word.deprel or ""
                ).split(":")[0]

                dependencies.append(
                    (a, b, relation)
                )

    for i, token in enumerate(tokens):

        if re.search(
            r"[;.!?…]$",
            token
        ):

            boundaries[i + 1] = 1.0

        elif token.endswith(","):

            boundaries[i + 1] = max(
                boundaries.get(i + 1, 0),
                0.8
            )

    return (
        boundaries,
        pos_tags,
        dependencies
    )


# ==================================================
# SEGMENTAREA IN UNITATI DE SENS
# ==================================================

@st.cache_data(show_spinner=False)
def source_fragments(
    text,
    lang="ro",
    use_syntax=True
):

    tokens = tokenize(text)

    n = len(tokens)

    if n == 0:

        return []

    protected = protected_boundaries(
        text,
        lang
    )

    if use_syntax:

        boundaries, pos_tags, dependencies = (
            syntax_information(
                text,
                lang
            )
        )

    else:

        boundaries = {}
        pos_tags = {}
        dependencies = []

        for i, token in enumerate(tokens):

            if re.search(
                r"[,;.!?…]$",
                token
            ):

                boundaries[i + 1] = 0.8

    # Relatii care trebuie pastrate,
    # pe cat posibil, in acelasi fragment.

    strong_relations = {
        "det",
        "case",
        "amod",
        "fixed",
        "flat",
        "compound",
        "aux",
        "cop",
        "nummod",
        "nmod"
    }

    dp = [float("inf")] * (n + 1)

    previous = [None] * (n + 1)

    dp[0] = 0.0

    for start in range(n):

        if not np.isfinite(dp[start]):

            continue

        for end in range(
            start + 1,
            min(n, start + MAX_FRAGMENT) + 1
        ):

            if end in protected:

                continue

            length = end - start

            # Preferam fragmente de aproximativ
            # cinci cuvinte.

            cost = (
                0.10
                * abs(length - IDEAL_FRAGMENT)
            )

            # Evitam cuvintele izolate.

            if length == 1:

                cost += 0.90

            elif length == 2:

                cost += 0.30

            # Nu terminam fragmentul
            # cu prepozitii sau determinanti.

            if pos_tags.get(end - 1) in {
                "ADP",
                "DET",
                "CCONJ",
                "SCONJ",
                "AUX"
            }:

                cost += 0.90

            # Evitam separarea grupurilor
            # sintactice strans legate.

            for a, b, relation in dependencies:

                inside_a = start <= a < end

                inside_b = start <= b < end

                if (
                    inside_a != inside_b
                    and relation in strong_relations
                ):

                    cost += 0.35

            # Preferam limitele sintactice
            # si semnele de punctuatie.

            if end < n:

                cost += 0.30

                cost -= (
                    0.55
                    * boundaries.get(end, 0)
                )

            # Nu traversam inutil
            # limitele propozitiilor.

            for position in range(
                start + 1,
                end
            ):

                if boundaries.get(
                    position,
                    0
                ) >= 1.0:

                    cost += 1.0

            # Incurajam pastrarea
            # expresiilor din dictionar.

            if lang == "ro":

                part = fragment_text(
                    tokens,
                    start,
                    end
                )

                if find_entries(part):

                    cost -= 0.10

            new_cost = dp[start] + cost

            if new_cost < dp[end]:

                dp[end] = new_cost

                previous[end] = start

    if previous[n] is None:

        return [(0, n)]

    fragments = []

    end = n

    while end > 0:

        start = previous[end]

        if start is None:

            return [(0, n)]

        fragments.append(
            (start, end)
        )

        end = start

    fragments.reverse()

    return fragments


# ==================================================
# CORESPONDENTA TOKENILOR MARIANMT
# ==================================================

def map_token_positions(
    model_words,
    words
):

    def prepare(items):

        characters = []
        owners = []

        for i, item in enumerate(items):

            for character in clean_word(item):

                characters.append(character)

                owners.append(i)

        return (
            "".join(characters),
            owners
        )

    a, owners_a = prepare(model_words)

    b, owners_b = prepare(words)

    matcher = SequenceMatcher(
        None,
        a,
        b,
        autojunk=False
    )

    votes = {}

    for block in matcher.get_matching_blocks():

        for offset in range(block.size):

            i = owners_a[
                block.a + offset
            ]

            j = owners_b[
                block.b + offset
            ]

            votes.setdefault(i, {})

            votes[i][j] = (
                votes[i].get(j, 0) + 1
            )

    return {

        i: max(
            options,
            key=options.get
        )

        for i, options in votes.items()

    }


# ==================================================
# SIMALIGN
# ==================================================

@st.cache_data(show_spinner=False)
def simalign_links(source, target):

    sw = tokenize(source)

    tw = tokenize(target)

    matrix = np.zeros(
        (len(sw), len(tw)),
        dtype=float
    )

    if not sw or not tw:

        return matrix

    links = aligner().get_word_aligns(
        sw,
        tw
    ).get("mwmf", [])

    for i, j in links:

        if (
            0 <= i < len(sw)
            and 0 <= j < len(tw)
        ):

            matrix[i, j] = 1.0

    return matrix


# ==================================================
# CROSS-ATTENTION
# ==================================================

@st.cache_data(show_spinner=False)
def attention_links(source, target):

    sw = tokenize(source)

    tw = tokenize(target)

    matrix = np.zeros(
        (len(sw), len(tw)),
        dtype=float
    )

    if not sw or not tw:

        return matrix

    model_source, model_target, attention = (
        get_attention_matrix(
            source,
            target
        )
    )

    source_map = map_token_positions(
        model_source,
        sw
    )

    target_map = map_token_positions(
        model_target,
        tw
    )

    for target_index, j in target_map.items():

        for source_index, i in source_map.items():

            matrix[i, j] += float(
                attention[
                    target_index
                ][
                    source_index
                ]
            )

    totals = matrix.sum(
        axis=0,
        keepdims=True
    )

    return np.divide(

        matrix,

        totals,

        out=np.zeros_like(matrix),

        where=totals > 0

    )


# ==================================================
# SCORUL CORESPONDENTELOR
# ==================================================

def link_score(
    matrix,
    i,
    k,
    j,
    l
):

    if matrix.size == 0:

        return 0.0

    mass = matrix[
        i:k,
        j:l
    ].sum()

    source_total = matrix[
        i:k,
        :
    ].sum()

    target_total = matrix[
        :,
        j:l
    ].sum()

    total = (
        source_total
        + target_total
    )

    if total <= 0:

        return 0.0

    return float(
        2 * mass / total
    )


# ==================================================
# DICTIONARUL LITERAR
# ==================================================

def dictionary_bonus(
    source,
    target
):

    matches = find_entries(source)

    if not matches:

        return None

    found = 0

    for match, entry in matches:

        expected = str(
            entry[3]
        ).split("|")

        if any(

            re.search(

                r"(?<!\w)"
                + re.escape(word.strip())
                + r"(?!\w)",

                target,

                re.I

            )

            for word in expected

            if word.strip()

        ):

            found += 1

    return found / len(matches)


# ==================================================
# CUVINTE FUNCTIONALE
# ==================================================

FUNCTION_WORDS = {

    "a", "an", "the",
    "of", "to", "in",
    "on", "at", "by",
    "for", "and", "or",
    "is", "was", "are",
    "were", "it", "as",
    "his", "her", "its",
    "that", "this",

    "de", "la", "pe",
    "în", "cu", "și",
    "să", "o", "un",
    "al", "ale", "ai",
    "din", "e", "este"

}


def functional_fragment(text):

    words = [

        clean_word(word)

        for word in tokenize(text)

        if clean_word(word)

    ]

    return bool(words) and all(

        word in FUNCTION_WORDS

        for word in words

    )


# ==================================================
# GENERAREA CANDIDATILOR
# ==================================================

@st.cache_data(show_spinner=False)
def alignment_candidates(
    source,
    target,
    fragments,
    method="Hibrid",
    source_lang="ro",
    use_attention=True
):

    sw = tokenize(source)

    tw = tokenize(target)

    if not sw or not tw:

        return [
            []
            for _ in fragments
        ]

    use_sim = method in {
        "SimAlign",
        "Hibrid"
    }

    use_att = (
        use_attention
        and source_lang == "ro"
        and method != "SimAlign"
    )

    sim = (

        simalign_links(source, target)

        if use_sim

        else np.zeros(
            (len(sw), len(tw))
        )

    )

    att = (

        attention_links(source, target)

        if use_att

        else np.zeros(
            (len(sw), len(tw))
        )

    )

    target_spans = []

    for j in range(len(tw)):

        for l in range(

            j + 1,

            min(
                len(tw),
                j + MAX_TARGET_SPAN
            ) + 1

        ):

            target_spans.append(
                (
                    j,
                    l,
                    fragment_text(
                        tw,
                        j,
                        l
                    )
                )
            )

    source_texts = [

        fragment_text(sw, i, k)

        for i, k in fragments

    ]

    target_texts = [

        text

        for j, l, text in target_spans

    ]

    use_semantic = (

        method == "Hibrid"

        or (
            not use_att
            and method != "SimAlign"
        )

    )

    if use_semantic:

        source_vectors = embeddings(
            tuple(source_texts)
        )

        target_vectors = embeddings(
            tuple(target_texts)
        )

        similarities = np.clip(

            source_vectors
            @ target_vectors.T,

            0,

            1

        )

    else:

        similarities = np.zeros(
            (
                len(source_texts),
                len(target_texts)
            )
        )

    all_candidates = []

    for f, (i, k) in enumerate(
        fragments
    ):

        source_part = source_texts[f]

        candidates = []

        for t, (j, l, target_part) in enumerate(
            target_spans
        ):

            lexical = link_score(
                sim,
                i,
                k,
                j,
                l
            )

            attention = link_score(
                att,
                i,
                k,
                j,
                l
            )

            semantic = float(
                similarities[f, t]
            )

            # Metodele folosesc semnale
            # diferite de aliniere.

            if method == "SimAlign":

                score = lexical

            elif method == "Hibrid":

                if use_att:

                    score = (

                        0.30 * attention

                        + 0.30 * lexical

                        + 0.40 * semantic

                    )

                else:

                    score = (

                        0.35 * lexical

                        + 0.65 * semantic

                    )

                if source_lang == "ro":

                    bonus = dictionary_bonus(
                        source_part,
                        target_part
                    )

                    if bonus is not None:

                        score = (

                            0.90 * score

                            + 0.10 * bonus

                        )

            elif use_att:

                score = attention

            else:

                score = semantic

            # Penalizare pentru fragmente
            # cu dimensiuni foarte diferite.

            length_penalty = (

                0.07

                * abs(

                    np.log(

                        (k - i + 1)

                        / (l - j + 1)

                    )

                )

            )

            score -= length_penalty

            # Reordonarea este permisa,
            # dar preferam apropierea
            # pozitiilor relative.

            source_center = (

                (i + k)

                / (2 * len(sw))

            )

            target_center = (

                (j + l)

                / (2 * len(tw))

            )

            distance = abs(

                source_center

                - target_center

            )

            score -= 0.12 * distance

            # Un grup lexical nu trebuie
            # aliniat doar cu articole
            # sau prepozitii.

            if (

                not functional_fragment(
                    source_part
                )

                and functional_fragment(
                    target_part
                )

            ):

                score -= 0.45

            # Evitam corespondentele
            # bazate exclusiv pe un
            # cuvant functional.

            if (

                l - j == 1

                and k - i >= 3

                and clean_word(
                    tw[j]
                ) in FUNCTION_WORDS

            ):

                score -= 0.35

            score = max(
                0.0,
                min(1.0, score)
            )

            if score >= MIN_ALIGNMENT_SCORE:

                mask = (

                    ((1 << (l - j)) - 1)

                    << j

                )

                candidates.append(
                    (
                        j,
                        l,
                        score,
                        mask
                    )
                )

        candidates.sort(

            key=lambda x: x[2],

            reverse=True

        )

        # Pastram candidatii cei mai buni
        # pentru cautarea globala.

        all_candidates.append(
            candidates[:24]
        )

    return all_candidates


# ==================================================
# OPTIMIZAREA GLOBALA APROXIMATIVA
# BEAM SEARCH
# ==================================================

@st.cache_data(show_spinner=False)
def independent_alignment(
    source,
    target,
    fragments,
    method="Hibrid",
    source_lang="ro",
    use_attention=True
):

    sw = tokenize(source)

    tw = tokenize(target)

    fragments = list(fragments)

    if not tw:

        return [

            (i, k, 0, 0, 0.0)

            for i, k in fragments

        ]

    candidates = alignment_candidates(

        source,

        target,

        tuple(fragments),

        method,

        source_lang,

        use_attention

    )

    # Fiecare stare contine:
    # utilitate, pozitii ocupate,
    # corespondente, ultima pozitie.

    states = [
        (0.0, 0, [], None)
    ]

    for f, (i, k) in enumerate(
        fragments
    ):

        next_states = []

        weight = np.sqrt(
            max(1, k - i)
        )

        for utility, used, path, last_end in states:

            # Optiunea de a nu atribui
            # nicio corespondenta.

            next_states.append(
                (
                    utility - 0.35 * weight,
                    used,
                    path + [
                        (i, k, 0, 0, 0.0)
                    ],
                    last_end
                )
            )

            for j, l, score, mask in candidates[f]:

                # Nu reutilizam pozitii.

                if used & mask:

                    continue

                # Reordonarea este permisa,
                # cu o penalizare moderata.

                reorder_penalty = 0.0

                if (
                    last_end is not None
                    and j < last_end
                ):

                    reorder_penalty = (

                        0.08

                        * (last_end - j)

                        / max(1, len(tw))

                    )

                coverage_reward = (

                    0.025

                    * (l - j)

                )

                new_utility = (

                    utility

                    + score * weight

                    + coverage_reward

                    - reorder_penalty

                )

                next_states.append(
                    (
                        new_utility,
                        used | mask,
                        path + [
                            (i, k, j, l, score)
                        ],
                        l
                    )
                )

        next_states.sort(

            key=lambda state: state[0],

            reverse=True

        )

        # Eliminam starile echivalente.

        unique_states = []

        seen = set()

        for state in next_states:

            key = (
                state[1],
                state[3]
            )

            if key in seen:

                continue

            seen.add(key)

            unique_states.append(state)

            if len(unique_states) >= BEAM_SIZE:

                break

        states = unique_states

    if not states:

        return [

            (i, k, 0, 0, 0.0)

            for i, k in fragments

        ]

    best = max(

        states,

        key=lambda state: state[0]

    )

    results = list(best[2])

    assigned = set()

    for i, k, j, l, score in results:

        assigned.update(
            range(j, l)
        )

    # ==================================================
    # TRATAREA CUVINTELOR FUNCTIONALE RAMASE
    # ==================================================

    # Articolele si prepozitiile nealiniate
    # pot fi atasate unui fragment vecin.

    for index in range(len(tw)):

        if index in assigned:

            continue

        if clean_word(
            tw[index]
        ) not in FUNCTION_WORDS:

            continue

        options = []

        for r, (i, k, j, l, score) in enumerate(
            results
        ):

            if j == l:

                continue

            if index == j - 1:

                options.append(
                    (score, r, "left")
                )

            elif index == l:

                options.append(
                    (score, r, "right")
                )

        if not options:

            continue

        score, r, side = max(options)

        i, k, j, l, old_score = results[r]

        if side == "left":

            j = index

        else:

            l = index + 1

        results[r] = (

            i,
            k,
            j,
            l,
            old_score

        )

        assigned.add(index)

    # ==================================================
    # FRAGMENTELE RAMASE NEALINIATE
    # ==================================================

    remaining = sorted(

        set(range(len(tw)))

        - assigned

    )

    if remaining:

        start = remaining[0]

        previous = start

        for index in remaining[1:]:

            if index != previous + 1:

                results.append(
                    (
                        len(sw),
                        len(sw),
                        start,
                        previous + 1,
                        0.0
                    )
                )

                start = index

            previous = index

        results.append(
            (
                len(sw),
                len(sw),
                start,
                previous + 1,
                0.0
            )
        )

    return sorted(

        results,

        key=lambda x: (
            x[0],
            x[1],
            x[2]
        )

    )


# ==================================================
# COMPATIBILITATE CU EVALUAREA EXPERIMENTALA
# ==================================================

@st.cache_data(show_spinner=False)
def optimize_pair(
    source,
    target,
    method="Hibrid",
    source_lang="ro",
    use_attention=True
):

    use_syntax = method in {

        "Cross-Attention + Stanza",

        "Hibrid"

    }

    fragments = tuple(

        source_fragments(

            source,

            source_lang,

            use_syntax

        )

    )

    return independent_alignment(

        source,

        target,

        fragments,

        method,

        source_lang,

        use_attention

    )


# ==================================================
# CONSTRUIREA RANDURILOR
# ==================================================

def make_row(
    source,
    machine,
    human,
    source_indices,
    machine_indices,
    human_indices,
    machine_score,
    human_score,
    source_lang="ro"
):

    observations = []

    explanations = []

    categories = set()

    if source and not machine:

        observations.append(
            "Fără corespondență MarianMT"
        )

        explanations.append(
            "Posibilă omisiune sau "
            "corespondență neidentificată."
        )

    if source and not human:

        observations.append(
            "Fără corespondență umană"
        )

        explanations.append(
            "Posibilă reformulare, omisiune "
            "sau limită a alinierii."
        )

    if not source and machine:

        observations.append(
            "Fragment MarianMT nealiniat"
        )

        explanations.append(
            "Necesită verificare în context."
        )

    if not source and human:

        observations.append(
            "Fragment uman nealiniat"
        )

        explanations.append(
            "Necesită verificare în context."
        )

    problems = []

    if (

        source

        and machine

        and source_lang == "ro"

    ):

        problems = detect_dictionary(
            source,
            machine
        )

    if problems:

        observations.append(
            "Problemă lexicală posibilă"
        )

        for problem in problems:

            code = problem.get(
                "Cod",
                ""
            )

            if code:

                categories.add(code)

            explanations.append(

                str(
                    problem.get(
                        "Original",
                        ""
                    )
                )

                + ": "

                + str(
                    problem.get(
                        "Indiciu în traducere",
                        ""
                    )
                )

            )

    if (

        machine_score is not None

        and machine

        and machine_score < 0.45

    ):

        observations.append(
            "Aliniere MarianMT slabă"
        )

    if (

        human_score is not None

        and human

        and human_score < 0.45

    ):

        observations.append(
            "Aliniere umană slabă"
        )

    scores = [

        score

        for score in [

            machine_score,

            human_score

        ]

        if score is not None

    ]

    average = (

        round(
            100 * sum(scores) / len(scores),
            1
        )

        if scores

        else None

    )

    return {

        "Text original":

            source or "—",

        "MarianMT":

            machine or "—",

        "Traducere umană":

            human or "—",

        "Scor aliniere":

            average,

        "Scor MarianMT":

            round(machine_score * 100, 1)

            if machine_score is not None

            else None,

        "Scor uman":

            round(human_score * 100, 1)

            if human_score is not None

            else None,

        "Observație":

            "; ".join(observations)

            if observations

            else "De validat",

        "Categorie":

            ", ".join(sorted(categories)),

        "Explicație":

            "; ".join(explanations),

        "Gravitate":

            "Neevaluată",

        "Validare":

            "De verificat",

        "Corectare":

            "",

        "_source_indices":

            source_indices,

        "_machine_indices":

            machine_indices,

        "_human_indices":

            human_indices

    }


# ==================================================
# ALINIEREA TRIPLA
# ==================================================

def create_triple_rows(
    source,
    machine,
    human,
    method="Hibrid",
    source_lang="ro"
):

    sw = tokenize(source)

    mw = tokenize(machine)

    hw = tokenize(human)

    use_syntax = method in {

        "Cross-Attention + Stanza",

        "Hibrid"

    }

    fragments = tuple(

        source_fragments(

            source,

            source_lang,

            use_syntax

        )

    )

    machine_path = independent_alignment(

        source,

        machine,

        fragments,

        method,

        source_lang,

        True

    )

    human_path = independent_alignment(

        source,

        human,

        fragments,

        "Hibrid",

        source_lang,

        False

    )

    machine_map = {

        (i, k): (j, l, score)

        for i, k, j, l, score in machine_path

        if i < k

    }

    human_map = {

        (i, k): (j, l, score)

        for i, k, j, l, score in human_path

        if i < k

    }

    rows = []

    for i, k in fragments:

        mj, ml, ms = machine_map.get(

            (i, k),

            (0, 0, 0.0)

        )

        hj, hl, hs = human_map.get(

            (i, k),

            (0, 0, 0.0)

        )

        rows.append(

            make_row(

                fragment_text(sw, i, k),

                fragment_text(mw, mj, ml),

                fragment_text(hw, hj, hl),

                list(range(i, k)),

                list(range(mj, ml)),

                list(range(hj, hl)),

                ms,

                hs,

                source_lang

            )

        )

    # Pastram fragmentele nealiniate,
    # fara a le declara automat adaosuri.

    for i, k, j, l, score in machine_path:

        if i == k and j < l:

            rows.append(

                make_row(

                    "",

                    fragment_text(mw, j, l),

                    "",

                    [],

                    list(range(j, l)),

                    [],

                    None,

                    None,

                    source_lang

                )

            )

    for i, k, j, l, score in human_path:

        if i == k and j < l:

            rows.append(

                make_row(

                    "",

                    "",

                    fragment_text(hw, j, l),

                    [],

                    [],

                    list(range(j, l)),

                    None,

                    None,

                    source_lang

                )

            )

    return rows


# ==================================================
# ANALIZA TEXTULUI COMPLET
# ==================================================

@st.cache_data(show_spinner=False)
def build_hybrid_table(
    source,
    machine,
    reference,
    direction,
    method="Hibrid",
    mode="Fragmente"
):

    source_lang = (

        "ro"

        if direction.startswith("Română")

        else "en"

    )

    target_lang = (

        "en"

        if source_lang == "ro"

        else "ro"

    )

    human = sentences(

        reference,

        target_lang

    )

    path = align_sentences(

        machine,

        human,

        source

    )

    rows = []

    for group, (i, k, j, l) in enumerate(

        path,

        start=1

    ):

        original_part = " ".join(
            source[i:k]
        )

        machine_part = " ".join(
            machine[i:k]
        )

        human_part = " ".join(
            human[j:l]
        )

        if (

            mode == "Propoziții"

            or not original_part

            or not machine_part

            or not human_part

            or max(

                len(tokenize(original_part)),

                len(tokenize(machine_part)),

                len(tokenize(human_part))

            ) > 70

        ):

            local_rows = [

                make_row(

                    original_part,

                    machine_part,

                    human_part,

                    list(range(
                        len(tokenize(original_part))
                    )),

                    list(range(
                        len(tokenize(machine_part))
                    )),

                    list(range(
                        len(tokenize(human_part))
                    )),

                    None,

                    None,

                    source_lang

                )

            ]

        else:

            local_rows = create_triple_rows(

                original_part,

                machine_part,

                human_part,

                method,

                source_lang

            )

        for row in local_rows:

            row["Grup"] = group

            rows.append(row)

    return rows


# ==================================================
# INDICATORII DE ACOPERIRE
# ==================================================

def coverage_statistics(
    rows,
    source,
    machine,
    human
):

    def count_words(value):

        if isinstance(
            value,
            (list, tuple)
        ):

            value = " ".join(value)

        return len(
            tokenize(value)
        )

    source_positions = set()

    machine_positions = set()

    human_positions = set()

    aligned_positions = set()

    for row in rows:

        group = row.get(
            "Grup",
            0
        )

        for index in row["_source_indices"]:

            source_positions.add(
                (group, index)
            )

            if (

                row["MarianMT"] != "—"

                and row["Traducere umană"] != "—"

            ):

                aligned_positions.add(
                    (group, index)
                )

        for index in row["_machine_indices"]:

            machine_positions.add(
                (group, index)
            )

        for index in row["_human_indices"]:

            human_positions.add(
                (group, index)
            )

    def percentage(count, total):

        if not total:

            return 0.0

        return round(

            100 * count / total,

            1

        )

    return {

        "Acoperire original":

            percentage(

                len(source_positions),

                count_words(source)

            ),

        "Acoperire MarianMT":

            percentage(

                len(machine_positions),

                count_words(machine)

            ),

        "Acoperire traducere umană":

            percentage(

                len(human_positions),

                count_words(human)

            ),

        "Original aliniat":

            percentage(

                len(aligned_positions),

                count_words(source)

            ),

        "Fragmente":

            len(rows),

        "Probleme posibile":

            sum(

                row["Observație"] != "De validat"

                for row in rows

            )

    }
