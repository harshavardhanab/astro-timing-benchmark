"""Decide whether two free-text entity keys name the same thing.

Keys are reduced to content tokens (ASCII-folded, stopwords and generic award
words removed). Descriptive notes such as "second marriage" yield no tokens,
so they never block or prove a merge. Stable QIDs override key comparison.
"""

from __future__ import annotations

import re
import unicodedata

from .schema import ENTITY_STOPWORDS, GENERIC_ENTITY_TOKENS

MATCH = "match"
CONFLICT = "conflict"
UNKNOWN = "unknown"

JACCARD_THRESHOLD = 0.6

_NOTE_PATTERN = re.compile(
    r"\b(?:age|aged|born|died|married|unveiled"
    r"|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth"
    r"|\d+(?:st|nd|rd|th))\b"
)


def _fold(text: str) -> str:
    """ASCII-fold and lowercase."""
    decomposed = unicodedata.normalize("NFKD", text)
    return decomposed.encode("ascii", "ignore").decode("ascii").lower()


def is_note_like(text: str) -> bool:
    """Whether text is a descriptive note (age, marriage, ordinal) rather than a name."""
    return _NOTE_PATTERN.search(_fold(text)) is not None


def entity_tokens(key: str | None) -> frozenset[str] | None:
    """Comparable content tokens of an entity key, or None if it has none."""
    if not isinstance(key, str) or not key.strip() or is_note_like(key):
        return None
    tokens = re.findall(r"[a-z0-9]+", _fold(key))
    content = [token for token in tokens if token not in ENTITY_STOPWORDS]
    kept = [token for token in content if token not in GENERIC_ENTITY_TOKENS]
    # A key made only of generic words keeps them, so it still says something.
    tokens = kept or content
    return frozenset(tokens) or None


def entity_relation(
    key_a: str | None, key_b: str | None,
    qid_a: str | None = None, qid_b: str | None = None,
) -> str:
    """Return MATCH, CONFLICT or UNKNOWN for two entity keys.

    Equal non-empty QIDs always match. A missing or note-like key gives UNKNOWN.
    """
    if isinstance(qid_a, str) and qid_a and qid_a == qid_b:
        return MATCH
    tokens_a, tokens_b = entity_tokens(key_a), entity_tokens(key_b)
    if tokens_a is None or tokens_b is None:
        return UNKNOWN
    if tokens_a <= tokens_b or tokens_b <= tokens_a:
        return MATCH
    jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
    return MATCH if jaccard >= JACCARD_THRESHOLD else CONFLICT
