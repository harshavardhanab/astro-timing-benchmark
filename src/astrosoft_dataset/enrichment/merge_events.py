"""Assemble cohort and layer outputs into unified person timeline records.

Each layer file must hold one row per cohort member in cohort order (a layer run
with ``--limit`` may stop early). Events from all layers are concatenated, dropped
when they end before the birth, deduplicated across layers (see ``event_dedupe``),
flagged when they start after the death, and given the derived fields of the
final schema.

Person-level duplicate entries sharing a non-null ``external_ids.wikidata_qid``,
birth year, and ``gender`` are deduplicated to a single winning timeline
(highest Rodden rating, then richest event/natal-category record, then earlier
cohort order).

Each run can also write a ``qa_report.json`` summary (see ``qa_report``) and a
flat one-row-per-event Parquet copy of the output (see ``parquet_export``).
"""

from __future__ import annotations

import argparse
import calendar
import json
from collections import Counter
from collections.abc import Iterator
from datetime import date
from pathlib import Path

from .adb_categories import normalize_categories
from .event_dedupe import dedupe_events
from .jsonl import read_jsonl, required_string, write_jsonl
from .parquet_export import write_parquet
from .qa_report import QAReport
from .schema import BHAVA_MAPPING_VERSION, BHAVA_TAGS, EVENT_TYPES

LAYERS = ("layer1_adb", "layer2_wikidata", "layer3_wiki_llm")
_PRECISION_RANK = {"year": 0, "month": 1, "day": 2}
_POLARITIES = {"positive", "negative", "neutral"}
_RODDEN_RANK = {"AA": 2, "A": 1}
_DAYS_PER_YEAR = 365.25


def date_interval(text: str, precision: str) -> tuple[date, date, date]:
    """Return the (first day, midpoint, last day) an event date can denote.

    The midpoint is the date itself for day precision, the 15th for month
    precision and 1 July for year precision.
    """
    parts = [int(part) for part in text.split("-")]
    if len(parts) != _PRECISION_RANK[precision] + 1:
        raise ValueError(f"date {text!r} does not have {precision} precision")
    if precision == "day":
        day = date(*parts)
        return day, day, day
    if precision == "month":
        year, month = parts
        last = calendar.monthrange(year, month)[1]
        return date(year, month, 1), date(year, month, 15), date(year, month, last)
    (year,) = parts
    return date(year, 1, 1), date(year, 7, 1), date(year, 12, 31)


def _age(birth: date, when: date) -> float:
    # Coarse dates in the birth year can start before the birth itself.
    return round(max((when - birth).days, 0) / _DAYS_PER_YEAR, 2)


def _list(row: dict, key: str, location: str) -> list:
    value = row.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{location}: expected an array for {key}")
    return value


def _checked_event(event: object, location: str) -> dict:
    if not isinstance(event, dict):
        raise ValueError(f"{location}: expected event objects")
    if event.get("event_type") not in EVENT_TYPES:
        raise ValueError(f"{location}: unknown event_type {event.get('event_type')!r}")
    if event.get("polarity") not in _POLARITIES:
        raise ValueError(f"{location}: unknown polarity {event.get('polarity')!r}")
    try:
        interval = date_interval(event["date"], event["date_precision"])
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"{location}: invalid event date: {exc}") from exc
    return {**event, "_interval": interval}


def _death(events: list[dict]) -> dict | None:
    """The most precise death record; earlier layers win ties."""
    deaths = [event for event in events if event["event_type"] == "death_self"]
    return max(deaths, key=lambda event: _PRECISION_RANK[event["date_precision"]], default=None)


def _dedupe_key(record: dict) -> tuple[str, str, str | None] | None:
    """Key matching duplicate person entries by Wikidata QID, birth year, and gender."""
    qid = (record.get("external_ids") or {}).get("wikidata_qid")
    if not isinstance(qid, str) or not qid.strip():
        return None
    return (qid.strip(), record["birth"]["local_date"][:4], record.get("gender"))


def _record_priority(record: dict, cohort_index: int) -> tuple[int, int, int, int]:
    """Rank duplicate person records: Rodden rating, event count, natal categories, earlier order."""
    rating_rank = _RODDEN_RANK.get(record.get("rodden_rating"), 0)
    event_count = len(record.get("events") or ())
    category_count = sum(
        len(items) for items in (record.get("natal_categories") or {}).values() if items
    )
    return (rating_rank, event_count, category_count, -cohort_index)


def build_timeline(
    cohort: dict, layer_rows: dict[str, dict | None], snapshot_date: str, location: str = "cohort",
    *, dedupe_stats: Counter[str] | None = None,
) -> dict:
    """Build one final record from a cohort row and its (possibly absent) layer rows.

    ``dedupe_stats``, when given, receives the event dedupe counters plus ``input_events``.
    """
    try:
        birth = date.fromisoformat(cohort["birth"]["local_date"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{location}: expected an ISO date in birth.local_date") from exc

    events = []
    for layer in LAYERS:
        row = layer_rows.get(layer)
        for event in _list(row or {}, "events", f"{location} ({layer})"):
            event = _checked_event(event, f"{location} ({layer})")
            # Drop only what certainly precedes the birth; coarse birth-year dates stay.
            if event["_interval"][2] >= birth:
                events.append(event)
    # Merge while events are still in layer order: earlier layers win ties.
    before = len(events)
    events, stats = dedupe_events(events)
    if dedupe_stats is not None:
        dedupe_stats.update(stats, input_events=before)
    death = _death(events)
    death_last = death["_interval"][2] if death else None
    events.sort(key=lambda event: event["_interval"][1])

    timeline = []
    for number, event in enumerate(events, start=1):
        first, midpoint, last = event.pop("_interval")
        kind = event["event_type"]
        flags = list(_list(event, "qa_flags", location))
        if death_last and kind != "death_self" and first > death_last and "posthumous" not in flags:
            flags.append("posthumous")
        timeline.append({
            "event_id": f"ev_{number:03d}",
            "event_type": kind,
            "dedupe_family": EVENT_TYPES[kind],
            "bhava_tags": list(BHAVA_TAGS[kind]),
            "bhava_mapping_version": BHAVA_MAPPING_VERSION,
            "entity_key": event.get("entity_key"),
            "date": event["date"],
            "date_precision": event["date_precision"],
            "age_at_event": _age(birth, midpoint),
            "age_range": [_age(birth, first), _age(birth, last)],
            "polarity": event["polarity"],
            "summary": event.get("summary"),
            "sources": _list(event, "sources", location),
            "confidence": event.get("confidence"),
            "qa_flags": flags,
            "evidence": _list(event, "evidence", location),
        })

    layer1, layer2 = layer_rows.get("layer1_adb"), layer_rows.get("layer2_wikidata")
    external = dict(cohort.get("external_ids") or {})
    if layer2 and layer2.get("status") == "ok":
        external["wikidata_qid"] = layer2.get("wikidata_qid")
    return {
        "person_id": cohort["person_id"],
        "adb_url": cohort.get("adb_url"),
        "name": cohort.get("name"),
        "gender": cohort.get("gender"),
        "rodden_rating": cohort.get("rodden_rating"),
        "birth": cohort["birth"],
        "external_ids": {
            "wikidata_qid": external.get("wikidata_qid"),
            "wikipedia_url": external.get("wikipedia_url"),
            "wikipedia_lang": external.get("wikipedia_lang"),
        },
        "timeline_meta": {
            "is_deceased": death is not None,
            "observed_until": death["date"] if death else snapshot_date,
            "snapshot_date": snapshot_date,
        },
        "natal_categories": (layer1 or {}).get("natal_categories") or normalize_categories([]),
        "events": timeline,
        "enrichment_status": {
            layer: (layer_rows[layer].get("status") or "ok") if layer_rows.get(layer) else "not_run"
            for layer in LAYERS
        },
    }


def merge_events(
    cohort_path: Path,
    output_path: Path,
    *,
    layer1_path: Path | None = None,
    layer2_path: Path | None = None,
    layer3_path: Path | None = None,
    snapshot_date: str | None = None,
    qa_report_path: Path | None = None,
    cohort_rejected_path: Path | None = None,
    parquet_path: Path | None = None,
) -> Counter[str]:
    """Write deduplicated timeline records in cohort order and return coverage counts.

    Optionally also writes the QA report (with cohort rejection counts when the
    cohort builder's rejects file is given) and a Parquet copy of the output.
    """
    try:
        # Normalize: newer Pythons also accept forms such as "20261207".
        snapshot_date = (date.fromisoformat(snapshot_date) if snapshot_date else date.today()).isoformat()
    except ValueError as exc:
        raise ValueError("snapshot date must be an ISO date (YYYY-MM-DD)") from exc
    paths = dict(zip(LAYERS, (layer1_path, layer2_path, layer3_path)))
    files = [cohort_path, *(path for path in paths.values() if path), output_path]
    files += [path for path in (qa_report_path, cohort_rejected_path, parquet_path) if path]
    if len({path.resolve() for path in files}) != len(files):
        raise ValueError("cohort, layer, report and output paths must all differ")

    counts: Counter[str] = Counter()
    qa = QAReport(snapshot_date)
    if cohort_rejected_path:
        qa.add_cohort_rejections(cohort_rejected_path)

    def output_rows() -> Iterator[dict]:
        readers = {layer: read_jsonl(path) for layer, path in paths.items() if path}
        try:
            yield from merged_rows(readers)
        finally:
            for reader in readers.values():
                reader.close()

    def merged_rows(readers: dict[str, Iterator[tuple[str, dict]]]) -> Iterator[dict]:
        seen: set[str] = set()
        records: list[dict | None] = []
        dedupe_stats: list[Counter[str]] = []
        winners: dict[tuple[str, str, str | None], int] = {}
        for idx, (location, cohort) in enumerate(read_jsonl(cohort_path)):
            person_id = required_string(cohort, "person_id", location)
            if person_id in seen:
                raise ValueError(f"{location}: duplicate cohort person_id {person_id}")
            seen.add(person_id)
            layer_rows: dict[str, dict | None] = {}
            for layer, reader in readers.items():
                layer_location, row = next(reader, (None, None))
                if row is not None and row.get("person_id") != person_id:
                    raise ValueError(
                        f"{layer_location}: expected person_id {person_id} to match {location}"
                    )
                layer_rows[layer] = row
            qa.observe_person(layer_rows)
            stats: Counter[str] = Counter()
            record = build_timeline(cohort, layer_rows, snapshot_date, location, dedupe_stats=stats)
            dedupe_stats.append(stats)
            key = _dedupe_key(record)
            if key is None:
                records.append(record)
            elif key not in winners:
                winners[key] = idx
                records.append(record)
            else:
                counts["duplicate_wikidata_qid"] += 1
                prev_idx = winners[key]
                prev_record = records[prev_idx]
                assert prev_record is not None
                if _record_priority(record, idx) > _record_priority(prev_record, prev_idx):
                    qa.add_duplicate_person(key[0], person_id, prev_record["person_id"])
                    records[prev_idx] = None
                    winners[key] = idx
                    records.append(record)
                else:
                    qa.add_duplicate_person(key[0], prev_record["person_id"], person_id)
                    records.append(None)
        for layer, reader in readers.items():
            layer_location, row = next(reader, (None, None))
            if row is not None:
                raise ValueError(f"{layer_location}: {layer} has rows beyond the end of the cohort")

        # Only surviving people count, so input - merged equals the events written.
        for record, stats in zip(records, dedupe_stats):
            if record is None:
                continue
            qa.observe_dedupe(stats["input_events"], stats)
            counts["people"] += 1
            counts["events"] += len(record["events"])
            counts["people_with_events"] += bool(record["events"])
            counts["deceased"] += record["timeline_meta"]["is_deceased"]
            for layer, status in record["enrichment_status"].items():
                counts[f"{layer}_{status}"] += 1
            qa.observe_record(record)
            yield record

    write_jsonl(output_path, output_rows())
    if merged := qa.to_dict()["events"]["dedupe"]["merged_events"]:
        counts["merged_events"] = merged
    if qa_report_path:
        qa.write(qa_report_path)
    if parquet_path:
        counts["parquet_rows"] = write_parquet(output_path, parquet_path)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cohort", type=Path, required=True, help="Step 1 cohort JSONL")
    parser.add_argument("--layer1", type=Path, help="Layer 1 Astro-Databank events JSONL")
    parser.add_argument("--layer2", type=Path, help="Layer 2 Wikidata events JSONL")
    parser.add_argument("--layer3", type=Path, help="Layer 3 Wikipedia events JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Final timeline JSONL")
    parser.add_argument("--snapshot-date", help="Dataset snapshot date, YYYY-MM-DD (default: today)")
    parser.add_argument("--qa-report", type=Path, help="QA summary JSON (default: qa_report.json beside --output)")
    parser.add_argument("--cohort-rejected", type=Path, help="Step 1 rejects JSONL, for the QA report's cohort counts")
    parser.add_argument("--parquet", type=Path, help="Also write one row per event as Parquet (needs pyarrow)")
    args = parser.parse_args()
    qa_report = args.qa_report or args.output.with_name("qa_report.json")

    try:
        counts = merge_events(
            args.cohort, args.output, layer1_path=args.layer1, layer2_path=args.layer2,
            layer3_path=args.layer3, snapshot_date=args.snapshot_date, qa_report_path=qa_report,
            cohort_rejected_path=args.cohort_rejected, parquet_path=args.parquet,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"[error] {exc}\n")
    print(f"[done] wrote {counts['people']} timelines with {counts['events']} events to {args.output}")
    print(f"[done] wrote QA report to {qa_report}")
    print(json.dumps(dict(counts), sort_keys=True))


if __name__ == "__main__":
    main()
