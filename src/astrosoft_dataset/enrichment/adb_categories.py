"""Normalize Astro-Databank category strings into natal category buckets."""

import re


NATAL_CATEGORY_BUCKETS = (
    "vocation",
    "personal",
    "family",
    "traits",
    "diagnoses",
    "notable",
    "lifestyle",
    "passions",
)


def normalize_categories(raw_categories: list[str]) -> dict[str, list[str]]:
    """Group textual ADB categories by their leading natal bucket.

    Each input is expected to have the form ``Bucket: category detail``. The
    bucket is matched without regard to case; the detail is whitespace
    normalized and retained verbatim otherwise. Entries with no recognized
    bucket are ignored because the output schema has no place to store them.
    """
    categories = {bucket: [] for bucket in NATAL_CATEGORY_BUCKETS}
    seen = {bucket: set() for bucket in NATAL_CATEGORY_BUCKETS}

    for raw_category in raw_categories:
        if not isinstance(raw_category, str) or ":" not in raw_category:
            continue

        raw_bucket, raw_detail = raw_category.split(":", 1)
        bucket = raw_bucket.strip().casefold()
        if bucket not in categories:
            continue

        detail = re.sub(r"\s+", " ", raw_detail.replace("\xa0", " ")).strip()
        if detail and detail not in seen[bucket]:
            categories[bucket].append(detail)
            seen[bucket].add(detail)

    return categories
