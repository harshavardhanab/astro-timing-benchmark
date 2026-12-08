"""Filter a raw Astro-Databank scrape to a cohort with normalized UTC births."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import unquote

from ..wikidata_verify import extract_wiki_lang_and_title
from .jsonl import read_jsonl, required_string, write_jsonl
from .tz_parser import parse_latitude, parse_longitude, parse_timezone, to_utc

NON_PERSON_TITLE_PREFIXES = (
    "accident:",
    "mundane:",
    "ufo",
    "sports:",
    "entertainment:",
    "crime:",
    "conjoined twins:",
    "animal:",
)
REQUIRED_BIRTH_FIELDS = ("date", "time_24h", "lat_token", "lon_token", "timezone_text")
MERIDIAN_TOLERANCE_DEG = 1.0
_RATING_PRIORITY = {"AA": 0, "A": 1}


def person_id(url: str) -> str:
    return "adb_" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def _string_array(row: dict, key: str, location: str) -> list[str]:
    value = row.get(key, [])
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{location}: expected an array of strings for {key}")
    return value


def _is_human(row: dict, categories: list[str]) -> bool:
    if row.get("gender") not in {"M", "F"}:
        return False
    title = row.get("title")
    if isinstance(title, str) and title.strip().casefold().startswith(NON_PERSON_TITLE_PREFIXES):
        return False
    # Only the top-level bucket counts: "Vocation : ... (Mundane books)" is a person.
    return not any(category.casefold().split(":")[0].strip() == "mundane" for category in categories)


def _birth_fields(row: dict) -> dict[str, str] | None:
    birth = row.get("birth")
    if not isinstance(birth, dict):
        return None
    fields = {}
    for key in REQUIRED_BIRTH_FIELDS:
        value = birth.get(key)
        if not isinstance(value, str) or not value.strip():
            return None
        fields[key] = value
    return fields


def _classify(row: dict, categories: list[str], ratings: set[str], min_birth_year: int | None):
    """Return (reject_reason, None) or (None, birth dict plus qa data)."""
    if row.get("rodden_rating") not in ratings:
        return "rating_not_selected", None
    if not _is_human(row, categories):
        return "non_human", None
    fields = _birth_fields(row)
    if fields is None:
        return "missing_birth_fields", None
    timezone = parse_timezone(fields["timezone_text"])
    if timezone is None:
        return "unparseable_timezone", None
    moment = to_utc(fields["date"], fields["time_24h"], timezone.utc_offset_seconds)
    if moment is None:
        return "unparseable_birth_datetime", None
    if min_birth_year is not None and int(moment.local_date[:4]) < min_birth_year:
        return "birth_year_below_floor", None
    lat = parse_latitude(fields["lat_token"])
    lon = parse_longitude(fields["lon_token"])
    if lat is None or lon is None:
        return "unparseable_coordinates", None

    qa_flags = []
    if timezone.meridian_deg is not None:
        # Signed comparison, taking the short way round the antimeridian.
        gap = abs(timezone.meridian_deg - lon)
        if min(gap, 360 - gap) > MERIDIAN_TOLERANCE_DEG:
            qa_flags.append("meridian_differs_from_lon")
    place_text = row["birth"].get("place_text")
    return None, {
        "local_date": moment.local_date,
        "local_time": moment.local_time,
        "tz_raw": timezone.tz_raw,
        "tz_token_family": timezone.family,
        "utc_offset_seconds": timezone.utc_offset_seconds,
        "utc_iso": moment.utc_iso,
        "place_text": place_text if isinstance(place_text, str) else None,
        "lat": lat,
        "lon": lon,
        "qa_flags": qa_flags,
    }


def _external_ids(row: dict) -> dict:
    url = row.get("wikipedia_url")
    url = (url.strip() or None) if isinstance(url, str) else None
    parsed = extract_wiki_lang_and_title(url) if url else None
    return {
        "wikidata_qid": None,
        "wikipedia_url": url,
        "wikipedia_lang": parsed[0] if parsed else None,
    }


def _rejected_row(
    pid: str,
    adb_url: str,
    name: str | None,
    rodden_rating: str | None,
    reject_reason: str,
) -> dict:
    return {
        "person_id": pid,
        "adb_url": adb_url,
        "name": name,
        "rodden_rating": rodden_rating,
        "reject_reason": reject_reason,
    }


def _normalized_title(row: dict) -> str | None:
    title = row.get("title")
    if not isinstance(title, str):
        return None
    stripped = title.strip()
    return stripped or None


def _is_canonical_url(url: str, normalized_title: str) -> bool:
    if "/astro-databank/" not in url:
        return False
    slug = unquote(url.split("/astro-databank/")[-1]).replace("_", " ")
    return slug == normalized_title


def _dedupe_rank(entry: dict, normalized_title: str, order_idx: int) -> tuple[int, int, int, int]:
    """Return sort key preferring canonical URL, Wikipedia URL, higher rating, earlier row."""
    return (
        0 if _is_canonical_url(entry["adb_url"], normalized_title) else 1,
        0 if entry["external_ids"]["wikipedia_url"] is not None else 1,
        _RATING_PRIORITY.get(entry["rodden_rating"], 2),
        order_idx,
    )


def _coalesce_external_ids(winner: dict, duplicates: list[dict]) -> None:
    """Fill missing Wikipedia metadata on winner from the first duplicate that has it."""
    if winner["external_ids"]["wikipedia_url"] is not None:
        return
    for dup in duplicates:
        if dup["external_ids"]["wikipedia_url"] is not None:
            winner["external_ids"] = dict(dup["external_ids"])
            return


def _deduplicate_by_title(
    candidates: list[tuple[int, str | None, dict]],
) -> tuple[list[tuple[int, dict]], list[tuple[int, dict]]]:
    """Collapse accepted rows sharing a non-empty title to one canonical winner."""
    kept: list[tuple[int, dict]] = []
    rejected: list[tuple[int, dict]] = []
    by_title: dict[str, list[tuple[int, dict]]] = defaultdict(list)

    for order_idx, title, entry in candidates:
        if title is None:
            kept.append((order_idx, entry))
        else:
            by_title[title].append((order_idx, entry))

    for title, group in by_title.items():
        if len(group) == 1:
            kept.append(group[0])
            continue
        winner_idx, winner = min(
            group, key=lambda item: _dedupe_rank(item[1], title, item[0])
        )
        duplicates = [entry for idx, entry in group if idx != winner_idx]
        _coalesce_external_ids(winner, duplicates)
        kept.append((winner_idx, winner))
        for idx, dup in group:
            if idx != winner_idx:
                rejected.append(
                    (
                        idx,
                        _rejected_row(
                            dup["person_id"],
                            dup["adb_url"],
                            dup["name"],
                            dup["rodden_rating"],
                            "duplicate_redirect",
                        ),
                    )
                )

    return kept, rejected


def build_cohort(
    input_path: Path,
    output_path: Path,
    rejected_path: Path,
    *,
    ratings: Iterable[str] = ("AA", "A"),
    min_birth_year: int | None = 1900,
) -> Counter[str]:
    """Write accepted and rejected rows and return cohort counts."""
    resolved = {input_path.resolve(), output_path.resolve(), rejected_path.resolve()}
    if len(resolved) != 3:
        raise ValueError("input, output and rejected paths must all differ")
    selected = set(ratings)

    counts: Counter[str] = Counter()
    seen: set[str] = set()
    accepted_candidates: list[tuple[int, str | None, dict]] = []
    rejected_entries: list[tuple[int, dict]] = []

    for order_idx, (location, raw) in enumerate(read_jsonl(input_path)):
        url = required_string(raw, "url", location)
        pid = person_id(url)
        if pid in seen:
            raise ValueError(f"{location}: duplicate person_id {pid} for url {url}")
        seen.add(pid)
        categories = _string_array(raw, "categories_textual", location)
        counts["total"] += 1

        name = raw.get("name")
        if not isinstance(name, str) or not name.strip():
            name = raw.get("title")
        name = name if isinstance(name, str) else None
        rating = raw.get("rodden_rating")
        rating = rating if isinstance(rating, str) else None

        reason, birth = _classify(raw, categories, selected, min_birth_year)
        if reason is not None:
            counts["rejected"] += 1
            counts[reason] += 1
            rejected_entries.append(
                (order_idx, _rejected_row(pid, url, name, rating, reason))
            )
            continue

        accepted_candidates.append(
            (
                order_idx,
                _normalized_title(raw),
                {
                    "person_id": pid,
                    "adb_url": url,
                    "name": name,
                    "gender": raw["gender"],
                    "rodden_rating": rating,
                    "birth": birth,
                    "external_ids": _external_ids(raw),
                },
            )
        )

    kept_entries, duplicate_rejected = _deduplicate_by_title(accepted_candidates)
    if duplicate_rejected:
        counts["rejected"] += len(duplicate_rejected)
        counts["duplicate_redirect"] += len(duplicate_rejected)
        rejected_entries.extend(duplicate_rejected)

    kept_entries.sort(key=lambda item: item[0])
    rejected_entries.sort(key=lambda item: item[0])
    accepted = [entry for _, entry in kept_entries]
    rejected = [entry for _, entry in rejected_entries]

    for entry in accepted:
        birth = entry["birth"]
        counts["accepted"] += 1
        counts["tz_family_" + birth["tz_token_family"]] += 1
        counts["meridian_differs_from_lon"] += "meridian_differs_from_lon" in birth["qa_flags"]
        counts["with_wikipedia_url"] += entry["external_ids"]["wikipedia_url"] is not None

    for key in ("accepted", "rejected", "tz_family_h", "tz_family_m",
                "meridian_differs_from_lon", "with_wikipedia_url"):
        counts.setdefault(key, 0)

    write_jsonl(output_path, accepted)
    write_jsonl(rejected_path, rejected)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Merged Astro-Databank JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Accepted cohort JSONL")
    parser.add_argument(
        "--rejected",
        type=Path,
        help="Rejected rows JSONL (default: cohort_rejected.jsonl beside --output)",
    )
    parser.add_argument("--ratings", nargs="+", default=["AA", "A"], help="Rodden ratings to keep")
    parser.add_argument(
        "--min-birth-year",
        type=int,
        default=1900,
        help="Earliest local birth year to keep; 0 disables the floor",
    )
    args = parser.parse_args()
    if args.min_birth_year < 0:
        parser.error("--min-birth-year must be 0 or greater")
    rejected_path = args.rejected or args.output.parent / "cohort_rejected.jsonl"

    try:
        counts = build_cohort(
            args.input,
            args.output,
            rejected_path,
            ratings=args.ratings,
            min_birth_year=args.min_birth_year or None,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"[error] {exc}\n")
    print(
        f"[done] accepted {counts['accepted']} of {counts['total']} rows to {args.output} "
        f"({counts['rejected']} rejected to {rejected_path})"
    )
    print(json.dumps(dict(counts), sort_keys=True))


if __name__ == "__main__":
    main()
