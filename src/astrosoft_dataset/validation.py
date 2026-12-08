from __future__ import annotations

from dataclasses import dataclass
from typing import Any


TEXT_FIELDS = (
    "title",
    "name",
    "biography",
    "source_notes",
    "data_source",
    "collector",
)
LIST_FIELDS = (
    "wikipedia_candidates",
    "relationships",
    "events",
    "categories_textual",
    "catlinks",
)
BLOCKED_TEXT_MARKERS = (
    "access denied",
    "attention required",
    "captcha",
    "checking your browser",
    "cloudflare",
    "enable javascript",
    "for security reasons",
    "please wait while your request is being verified",
    "robot or human",
)


@dataclass(frozen=True)
class ValidationResult:
    score: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        return not self.errors


def validate_record(record: Any) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []
    score = 0

    if not isinstance(record, dict):
        return ValidationResult(0, ("record is not a JSON object",), ())

    url = record.get("url")
    if _is_nonempty_string(url):
        score += 5
        if "astro.com/astro-databank/" not in url:
            warnings.append("url does not look like an Astro-Databank article")
    else:
        errors.append("missing non-empty url")

    title = record.get("title")
    name = record.get("name")
    if _is_nonempty_string(title) or _is_nonempty_string(name):
        score += 3
    else:
        errors.append("missing both title and name")

    for field in TEXT_FIELDS:
        value = record.get(field)
        if value is None:
            continue
        if not isinstance(value, str):
            errors.append(f"{field} must be a string or null")
            continue
        if value.strip():
            score += 1
            lowered = value.casefold()
            marker = next((item for item in BLOCKED_TEXT_MARKERS if item in lowered), None)
            if marker:
                errors.append(f"{field} contains blocked/challenge marker: {marker}")

    for field in LIST_FIELDS:
        value = record.get(field)
        if value is None:
            if field.startswith("wikipedia_"):
                warnings.append(f"{field} missing from older record")
            continue
        if not isinstance(value, list):
            errors.append(f"{field} must be a list")
            continue
        if not all(isinstance(item, str) for item in value):
            errors.append(f"{field} must contain only strings")
            continue
        if value:
            score += 1

    birth = record.get("birth")
    if birth is not None:
        if not isinstance(birth, dict):
            errors.append("birth must be an object")
        else:
            score += _score_nested_values(
                birth,
                ("date", "time_24h", "place_text", "lat_token", "lon_token", "timezone_text"),
                errors,
                "birth",
            )

    astro_data = record.get("astro_data")
    if astro_data is not None:
        if not isinstance(astro_data, dict):
            errors.append("astro_data must be an object")
        else:
            score += _score_nested_values(astro_data, ("sun", "moon", "asc"), errors, "astro_data")

    wikipedia_url = record.get("wikipedia_url")
    if wikipedia_url is not None:
        if not isinstance(wikipedia_url, str):
            errors.append("wikipedia_url must be a string or null")
        elif wikipedia_url.strip():
            score += 1

    gender = record.get("gender")
    if gender is not None and gender not in {"M", "F"}:
        warnings.append("gender is outside the expected M/F/null values")

    html_path = record.get("html_path")
    if html_path is not None:
        if not _is_nonempty_string(html_path):
            errors.append("html_path must be a non-empty string when present")
        else:
            score += 1
    else:
        warnings.append("html_path missing from older record")

    if _content_signal_count(record) == 0:
        errors.append("record has no extracted content beyond identifiers")

    return ValidationResult(score=score, errors=tuple(errors), warnings=tuple(warnings))


def _is_nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _score_nested_values(
    payload: dict[str, Any],
    keys: tuple[str, ...],
    errors: list[str],
    label: str,
) -> int:
    score = 0
    for key in keys:
        value = payload.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            errors.append(f"{label}.{key} must be a string or null")
            continue
        if value.strip():
            score += 1
    return score


def _content_signal_count(record: dict[str, Any]) -> int:
    count = 0
    for key in ("biography", "source_notes", "data_source", "collector", "rodden_rating", "birthname"):
        if _is_nonempty_string(record.get(key)):
            count += 1

    for key in ("wikipedia_candidates", "relationships", "events", "categories_textual", "catlinks"):
        value = record.get(key)
        if isinstance(value, list) and value:
            count += 1

    birth = record.get("birth")
    if isinstance(birth, dict) and any(_is_nonempty_string(birth.get(key)) for key in birth):
        count += 1

    astro_data = record.get("astro_data")
    if isinstance(astro_data, dict) and any(_is_nonempty_string(astro_data.get(key)) for key in astro_data):
        count += 1

    return count
