"""Build a cohort-aligned JSONL of Astro-Databank events and natal categories."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from .adb_categories import normalize_categories
from .adb_event_parser import parse_event
from .jsonl import read_jsonl, required_string, write_jsonl


def _string_array(row: dict, key: str, location: str) -> list[str]:
    value = row.get(key, [])
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{location}: expected an array of strings for {key}")
    return value


def enrich_adb(cohort_path: Path, raw_path: Path, output_path: Path) -> Counter[str]:
    """Write one Layer 1 row per cohort member and return coverage counts."""
    if output_path.resolve() in {cohort_path.resolve(), raw_path.resolve()}:
        raise ValueError("output must differ from both inputs")

    # Keep cohort order without holding the entire raw scrape in memory.
    rows: dict[str, dict | None] = {}
    for location, cohort in read_jsonl(cohort_path):
        person_id = required_string(cohort, "person_id", location)
        if person_id in rows:
            raise ValueError(f"{location}: duplicate cohort person_id {person_id}")
        rows[person_id] = None

    counts: Counter[str] = Counter()
    for location, raw in read_jsonl(raw_path):
        url = required_string(raw, "url", location)
        person_id = "adb_" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
        if person_id not in rows:
            continue
        if rows[person_id] is not None:
            raise ValueError(f"{location}: duplicate raw record for {person_id}")

        birth = raw.get("birth")
        birth_place = birth.get("place_text") if isinstance(birth, dict) else None
        birth_place = birth_place if isinstance(birth_place, str) else ""
        events = []
        for raw_event in _string_array(raw, "events", location):
            event = parse_event(raw_event, birth_place=birth_place)
            if event is None:
                counts["unparseable_events"] += 1
                continue
            counts["events"] += 1
            if event["event_type"] == "unmapped":
                counts["unmapped_events"] += 1
            events.append(event)
        rows[person_id] = {
            "person_id": person_id,
            "status": "ok",
            "natal_categories": normalize_categories(
                _string_array(raw, "categories_textual", location)
            ),
            "events": events,
        }
        counts["matched_people"] += 1

    def output_rows() -> Iterator[dict]:
        for person_id, row in rows.items():
            if row is None:
                counts["missing_raw_people"] += 1
                row = {
                    "person_id": person_id,
                    "status": "missing_raw",
                    "natal_categories": normalize_categories([]),
                    "events": [],
                }
            yield row

    write_jsonl(output_path, output_rows())
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True, help="Step 1 cohort JSONL")
    parser.add_argument("--raw", type=Path, required=True, help="Merged Astro-Databank JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Layer 1 output JSONL")
    args = parser.parse_args()

    try:
        counts = enrich_adb(args.cohort, args.raw, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"[error] {exc}\n")
    print(
        f"[done] wrote {counts['matched_people'] + counts['missing_raw_people']} rows "
        f"to {args.output} with {counts['events']} events "
        f"({counts['unmapped_events']} unmapped, {counts['unparseable_events']} skipped, "
        f"{counts['missing_raw_people']} cohort members missing from raw data)"
    )


if __name__ == "__main__":
    main()
