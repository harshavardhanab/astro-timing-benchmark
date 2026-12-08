from __future__ import annotations

import re
import unicodedata
from urllib.parse import parse_qs, unquote, urlparse


WIKIPEDIA_NON_ARTICLE_NAMESPACES = {
    "file",
    "image",
    "category",
    "special",
    "help",
    "template",
    "wikipedia",
    "portal",
    "media",
}

WIKIPEDIA_NON_PERSON_EXTRA_TOKENS = {
    "band",
    "fire",
    "fires",
    "shooting",
    "shootings",
    "stabbing",
    "attack",
    "attacks",
    "massacre",
    "murder",
    "murders",
    "killing",
    "killings",
    "assassination",
    "disappearance",
    "kidnapping",
    "crash",
    "derailment",
    "explosion",
    "earthquake",
    "wildfire",
    "wildfires",
    "flood",
    "hurricane",
    "storm",
    "disaster",
    "district",
    "county",
    "city",
    "town",
    "village",
    "university",
    "college",
    "school",
    "hospital",
    "church",
    "cathedral",
    "company",
    "corporation",
    "inc",
    "ltd",
    "films",
    "records",
    "album",
    "song",
    "series",
    "season",
    "episode",
    "list",
    "family",
    "dynasty",
    "house",
    "party",
    "war",
    "battle",
    "trial",
    "case",
    "affair",
    "scandal",
    "incident",
    "stampede",
    "bombing",
    "death",
    "deaths",
}

GENERATIONAL_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def normalize_subject_text(value: str | None) -> str:
    text = unicodedata.normalize("NFKD", unquote(value or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("_", " ")
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"[^A-Za-z0-9]+", " ", text)
    return " ".join(text.lower().split())


def wikipedia_title_from_url(url: str) -> str | None:
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    if title := query.get("title", []):
        raw = title[0]
    elif parsed.path:
        raw = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    else:
        return None

    raw = unquote(raw).strip()
    if not raw or raw == "index.php":
        return None
    if ":" in raw and raw.split(":", 1)[0].strip().lower() in WIKIPEDIA_NON_ARTICLE_NAMESPACES:
        return None
    return raw.replace("_", " ")


def _non_initial_tokens(tokens: set[str]) -> set[str]:
    return {tok for tok in tokens if len(tok) > 1}


def _clean_birthname_prefix(birthname: str | None) -> str | None:
    if not birthname:
        return None
    cleaned = birthname.split("born on", 1)[0].strip()
    return cleaned or None


def choose_primary_wikipedia_url(
    candidates: list[str],
    subject_name: str | None,
    page_title: str | None,
    birthname: str | None = None,
) -> str | None:
    subject_norm = normalize_subject_text(subject_name)
    title_norm = normalize_subject_text(page_title)
    birthname_norm = normalize_subject_text(_clean_birthname_prefix(birthname))

    subject_tokens = set(subject_norm.split())
    title_tokens = set(title_norm.split())
    birthname_tokens = set(birthname_norm.split())

    subject_noinit = _non_initial_tokens(subject_tokens)
    title_noinit = _non_initial_tokens(title_tokens)
    birthname_noinit = _non_initial_tokens(birthname_tokens)
    subject_gen = (subject_tokens | title_tokens) & GENERATIONAL_SUFFIXES

    best_url = None
    best_score = 0

    for candidate in candidates:
        wiki_title = wikipedia_title_from_url(candidate)
        wiki_normalized = normalize_subject_text(wiki_title)
        wiki_tokens = set(wiki_normalized.split())
        if not wiki_tokens:
            continue
        wiki_noinit = _non_initial_tokens(wiki_tokens)
        wiki_gen = wiki_tokens & GENERATIONAL_SUFFIXES

        score = 0
        if subject_norm and wiki_normalized == subject_norm:
            score += 100
        if title_norm and wiki_normalized == title_norm:
            score += 80
        if subject_tokens and wiki_tokens == subject_tokens:
            score += 60
        if title_tokens and wiki_tokens == title_tokens:
            score += 40
        if len(wiki_noinit) >= 2 and (
            (subject_noinit and wiki_noinit == subject_noinit)
            or (title_noinit and wiki_noinit == title_noinit)
        ):
            score += 60
        if birthname_tokens and len(birthname_noinit) >= 2 and (
            wiki_tokens == birthname_tokens or wiki_noinit == birthname_noinit
        ):
            score += 60

        # Multi-token subset/superset match (e.g. middle names or noble titles),
        # guarded against non-person articles and generational mismatches (Jr/Sr/II/III).
        if score < 60 and wiki_gen == subject_gen and len(wiki_noinit) >= 2:
            extra_in_wiki = wiki_noinit - (subject_noinit | title_noinit | birthname_noinit)
            if not (extra_in_wiki & WIKIPEDIA_NON_PERSON_EXTRA_TOKENS):
                for base in (subject_noinit, title_noinit):
                    if len(base) >= 2 and (base.issubset(wiki_noinit) or wiki_noinit.issubset(base)):
                        score += 60
                        break

        if subject_tokens:
            score += 10 * len(subject_tokens & wiki_tokens)
        if title_tokens:
            score += 5 * len(title_tokens & wiki_tokens)

        if score > best_score:
            best_score = score
            best_url = candidate

    return best_url if best_score >= 60 else None
