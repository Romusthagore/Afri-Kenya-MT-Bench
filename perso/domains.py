"""
Load every domain for the cross-domain experiment as translation pairs.

Six domains, each from a different Hugging Face dataset:

    agric, civic   WHOP3/m2mdataset (one row: en, ha, ig, yo)
    news           McGill-NLP/NaijaS2ST-news-MT (one config per language)
    science        masakhane/afriscience_mt, "corpus" (one row per language pair)
    health, tech   masakhane/AfriDocMT, sentence level (one row: en, ha, yo, ...)

load_domain() returns them in one format, with both directions of every
language: a DatasetDict with train / validation / test splits and the
columns source, target, src_lang, tgt_lang (what expand_batch produces).

Train is cut to TRAIN_SIZE sentences per language. Where a domain is
parallel (agric, civic, science, health, tech), the same English sentences
are kept for every language. Validation and test keep their original size.
"""
from datasets import Dataset, DatasetDict, load_dataset

from preprocess import is_text

DOMAINS = ["agric", "civic", "news", "science", "health", "tech"]

# Language sets: "core" is in every domain; "ig" and "pcm" each add one
# language that only some domains have.
LANGUAGE_SETS = {
    "core": ["ha", "yo"],
    "ig": ["ha", "ig", "yo"],
    "pcm": ["ha", "yo", "pcm"],
}

# Which domains have each language
DOMAIN_LANGUAGES = {
    "agric": ["ha", "ig", "yo"],
    "civic": ["ha", "ig", "yo"],
    "news": ["ha", "ig", "yo", "pcm"],
    "science": ["ha", "yo"],
    "health": ["ha", "yo"],
    "tech": ["ha", "yo"],
}

TRAIN_SIZE = 5000
SEED = 42

NEWS_CONFIGS = {
    "ha": "hausa",
    "ig": "igbo",
    "yo": "yoruba",
    "pcm": "naija",
}

# AfriScience-MT uses three-letter codes and calls its validation split "dev"
SCIENCE_LANGS = {
    "ha": "hau",
    "yo": "yor",
}
SCIENCE_SPLITS = {
    "train": "train",
    "validation": "dev",
    "test": "test",
}

SPLITS = ["train", "validation", "test"]


def get_directions(languages):
    """
    Both directions for every language, e.g. ["ha", "yo"] ->
    [("en", "ha"), ("ha", "en"), ("en", "yo"), ("yo", "en")].
    """
    return [
        direction
        for lang in languages
        for direction in [("en", lang), (lang, "en")]
    ]


def to_pairs(english, translations, lang):
    """
    Turn aligned English and target-language sentences into rows for both
    directions (en -> lang, then lang -> en). Pairs with an empty side
    (e.g. a missing translation cell) are skipped.
    """
    kept = [
        (en, translation) for en, translation in zip(english, translations)
        if is_text(en) and is_text(translation)
    ]
    english = [en.strip() for en, _ in kept]
    translations = [translation.strip() for _, translation in kept]

    return {
        "source": english + translations,
        "target": translations + english,
        "src_lang": ["en"] * len(english) + [lang] * len(english),
        "tgt_lang": [lang] * len(english) + ["en"] * len(english),
    }


def merge_pairs(all_pairs):
    """
    Concatenate the pair dicts of several languages into one Dataset.
    """
    merged = {"source": [], "target": [], "src_lang": [], "tgt_lang": []}

    for pairs in all_pairs:
        for column in merged:
            merged[column].extend(pairs[column])

    return Dataset.from_dict(merged)


def sample_train(dataset):
    """
    Keep TRAIN_SIZE rows picked at random (fixed seed), or every row if
    there are fewer.
    """
    if len(dataset) <= TRAIN_SIZE:
        return dataset

    return dataset.shuffle(seed=SEED).select(range(TRAIN_SIZE))


def load_parallel(domain, languages):
    """
    Domains with one row per English sentence and a column per language.
    Picking train rows before splitting by language keeps the same English
    sentences for every language.
    """
    if domain in ("agric", "civic"):
        dataset = load_dataset("WHOP3/m2mdataset", name=domain)
    else:
        dataset = load_dataset("masakhane/AfriDocMT", name=domain)

    splits = {}

    for split in SPLITS:
        rows = dataset[split]

        if split == "train":
            rows = sample_train(rows)

        splits[split] = merge_pairs([
            to_pairs(rows["en"], rows[lang], lang)
            for lang in languages
        ])

    return DatasetDict(splits)


def load_science(languages):
    """
    AfriScience-MT has one row per (sentence, language pair). Rows of the
    different languages are matched on (paper_id, sentence_id, English
    sentence) to get one row per English sentence; this also drops the
    train split's exact duplicates. Some sentence ids are reused for
    different sentences, which is why the English sentence is part of the key.
    """
    dataset = load_dataset("masakhane/afriscience_mt", name="corpus")

    splits = {}

    for split, science_split in SCIENCE_SPLITS.items():
        # key -> {"en": English sentence, "ha": ..., "yo": ...}
        sentences = {}

        for row in dataset[science_split]:
            lang = next(
                (code for code, science_code in SCIENCE_LANGS.items()
                 if row["target_lang"] == science_code),
                None
            )
            if lang not in languages:
                continue

            key = (row["paper_id"], row["sentence_id"], row["source"].strip())
            sentences.setdefault(key, {"en": row["source"]})[lang] = row["target"]

        # Keep only English sentences that every language has
        sentences = [
            sentence for sentence in sentences.values()
            if all(lang in sentence for lang in languages)
        ]

        rows = Dataset.from_list(sentences)

        if split == "train":
            rows = sample_train(rows)

        splits[split] = merge_pairs([
            to_pairs(rows["en"], rows[lang], lang)
            for lang in languages
        ])

    return DatasetDict(splits)


def load_news(languages):
    """
    The News dataset has one config per language and isn't fully parallel,
    so each language keeps its own sentences. Hausa, Igbo and Yoruba have
    exactly TRAIN_SIZE train sentences, and Naija has fewer, so nothing is cut.
    """
    per_language = {
        lang: load_dataset("McGill-NLP/NaijaS2ST-news-MT", name=NEWS_CONFIGS[lang])
        for lang in languages
    }

    splits = {}

    for split in SPLITS:
        all_pairs = []

        for lang, dataset in per_language.items():
            rows = dataset[split]

            if split == "train":
                rows = sample_train(rows)

            all_pairs.append(to_pairs(rows["en"], rows[lang], lang))

        splits[split] = merge_pairs(all_pairs)

    return DatasetDict(splits)


def load_domain(domain, language_set="core"):
    """
    Load one domain with the languages of `language_set` (see LANGUAGE_SETS).
    """
    languages = LANGUAGE_SETS[language_set]

    missing = [lang for lang in languages if lang not in DOMAIN_LANGUAGES[domain]]
    if missing:
        raise ValueError(
            f"The {domain} domain has no {', '.join(missing)} data; "
            f"it has {', '.join(DOMAIN_LANGUAGES[domain])}."
        )

    if domain == "news":
        return load_news(languages)
    if domain == "science":
        return load_science(languages)
    return load_parallel(domain, languages)


LOCAL_LANGS = {"Gusii": "guz", "Kamba": "kam", "Luhya": "luy", "Somali": "so"}

def load_local(path="perso/data/split", languages=None):
    import pandas as pd
    out = {}
    for split, f in [("train", "train"), ("validation", "valid"), ("test", "test")]:
        df = pd.read_json(f"{path}/{f}.jsonl", lines=True)
        df = df[~df.ref.str.endswith("_B")]
        out[split] = merge_pairs([
            to_pairs(df[df.lang == name].en.tolist(), df[df.lang == name].tgt.tolist(), code)
            for name, code in LOCAL_LANGS.items()
            if not languages or code in languages
        ])
    return DatasetDict(out)
