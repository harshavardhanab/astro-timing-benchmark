"""Deterministic stratified train/dev/test splits and shuffled-chart pairing.

Eligibility (``is_eligible_person`` / ``eligible_events``) follows
docs/stage1_stage2_lld.md section 2.2 and is shared with the task builder.

Split rule: people are grouped into strata by
``(rodden_rating, birth_decade, event_count_bucket, has_layer3)`` and sorted
within each stratum by ``sha256(f"{SPLIT_SEED}:{person_id}")``. For a stratum
of n people the cumulative boundaries are ``floor(0.70 n + 0.5)`` (end of
train) and ``floor(0.85 n + 0.5)`` (end of dev), computed in integers; the
rest is test. Rounding half up keeps tiny strata sensible (n=1 -> train,
n=2 -> train+dev) and overall proportions close to 70/15/15.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

from ..enrichment.jsonl import read_jsonl, write_jsonl

SPLIT_SEED = "astrosoft-eval-v1"
SPLITS = ("train", "dev", "test")
MIN_CONFIDENCE = 0.70
YEAR_TIERS = (1, 3, 5)
_ELIGIBLE_RATINGS = {"AA", "A"}
_ELIGIBLE_GENDERS = {"M", "F"}
DEFAULT_OUTPUT = Path("data/eval/splits.jsonl")


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _birth_date(record: dict) -> str | None:
    utc_iso = (record.get("birth") or {}).get("utc_iso")
    if not isinstance(utc_iso, str) or len(utc_iso) < 10:
        return None
    day = utc_iso[:10]
    if not (day[:4].isdigit() and day[4] == "-" and day[5:7].isdigit()
            and day[7] == "-" and day[8:10].isdigit()):
        return None
    return day


def is_eligible_person(record: dict) -> bool:
    if record.get("rodden_rating") not in _ELIGIBLE_RATINGS:
        return False
    if record.get("gender") not in _ELIGIBLE_GENDERS:
        return False
    if not isinstance(record.get("person_id"), str) or not record["person_id"]:
        return False
    if _birth_date(record) is None:
        return False
    birth = record.get("birth") or {}
    return _is_finite_number(birth.get("lat")) and _is_finite_number(birth.get("lon"))


def _event_ok(event: dict, include_julian: bool, exclude_computed_dates: bool) -> bool:
    if event.get("event_type") in (None, "unmapped"):
        return False
    flags = event.get("qa_flags") or []
    if "posthumous" in flags or "approximate_date" in flags:
        return False
    if "julian_calendar" in flags and not include_julian:
        return False
    if exclude_computed_dates and "computed_date" in flags:
        return False
    confidence = event.get("confidence")
    if not _is_finite_number(confidence) or confidence < MIN_CONFIDENCE:
        return False
    age = event.get("age_at_event")
    if not _is_finite_number(age) or age < 0:
        return False
    return bool(event.get("date"))


def eligible_events(
    record: dict, *, include_julian: bool = False, exclude_computed_dates: bool = False
) -> list[dict]:
    return [
        event
        for event in record.get("events") or []
        if _event_ok(event, include_julian, exclude_computed_dates)
    ]


def _event_count_bucket(count: int) -> str:
    if count <= 2:
        return "1-2"
    if count <= 5:
        return "3-5"
    return "6+"


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _assign_splits(people: list[dict]) -> None:
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for person in people:
        key = (
            person["rodden_rating"],
            person["birth_decade"],
            person["event_count_bucket"],
            person["has_layer3"],
        )
        strata[key].append(person)
    for members in strata.values():
        members.sort(key=lambda p: _hash(f"{SPLIT_SEED}:{p['person_id']}"))
        n = len(members)
        train_end = (70 * n + 50) // 100
        dev_end = (85 * n + 50) // 100
        for rank, person in enumerate(members):
            person["split"] = (
                "train" if rank < train_end else "dev" if rank < dev_end else "test"
            )


def _assign_partners(people: list[dict]) -> None:
    index: dict[tuple, list[dict]] = defaultdict(list)
    for person in people:
        index[
            (person["split"], person["gender"], person["rodden_rating"], person["birth_year"])
        ].append(person)
    for person in people:
        partner_id = None
        for tier in YEAR_TIERS:
            best = None
            for year in range(person["birth_year"] - tier, person["birth_year"] + tier + 1):
                for cand in index.get(
                    (person["split"], person["gender"], person["rodden_rating"], year), ()
                ):
                    if cand is person or cand["_birth_date"] == person["_birth_date"]:
                        continue
                    digest = _hash(
                        f"{SPLIT_SEED}:shuffle:{person['person_id']}:{cand['person_id']}"
                    )
                    if best is None or digest < best[0]:
                        best = (digest, cand["person_id"])
            if best is not None:
                partner_id = best[1]
                break
        person["shuffled_partner_id"] = partner_id


def build_splits(
    records: Iterable[dict],
    *,
    include_julian: bool = False,
    exclude_computed_dates: bool = False,
) -> list[dict]:
    people: list[dict] = []
    seen: set[str] = set()
    for record in records:
        if not is_eligible_person(record):
            continue
        events = eligible_events(
            record,
            include_julian=include_julian,
            exclude_computed_dates=exclude_computed_dates,
        )
        if not events:
            continue
        person_id = record["person_id"]
        if person_id in seen:
            raise ValueError(f"duplicate person_id: {person_id}")
        seen.add(person_id)
        birth_date = _birth_date(record)
        birth_year = int(birth_date[:4])
        status = record.get("enrichment_status") or {}
        external = record.get("external_ids") or {}
        people.append(
            {
                "person_id": person_id,
                "rodden_rating": record["rodden_rating"],
                "gender": record["gender"],
                "birth_year": birth_year,
                "birth_decade": (birth_year // 10) * 10,
                "event_count": len(events),
                "event_count_bucket": _event_count_bucket(len(events)),
                "is_low_fame": external.get("wikipedia_url") is None,
                "has_layer3": status.get("layer3_wiki_llm") == "ok",
                "_birth_date": birth_date,
            }
        )
    people.sort(key=lambda p: p["person_id"])
    _assign_splits(people)
    _assign_partners(people)
    columns = (
        "person_id", "split", "rodden_rating", "gender", "birth_year", "birth_decade",
        "event_count", "event_count_bucket", "is_low_fame", "has_layer3",
        "shuffled_partner_id",
    )
    return [{key: person[key] for key in columns} for person in people]


def summarize(rows: list[dict]) -> dict:
    years = {row["person_id"]: row["birth_year"] for row in rows}
    tiers: Counter = Counter()
    unpaired = 0
    for row in rows:
        partner = row["shuffled_partner_id"]
        if partner is None:
            unpaired += 1
            continue
        gap = abs(years[partner] - row["birth_year"])
        tiers[f"+-{next(t for t in YEAR_TIERS if gap <= t)}y"] += 1

    def count(keyfn) -> dict[str, int]:
        return dict(sorted(Counter(keyfn(r) for r in rows).items()))

    return {
        "people": len(rows),
        "per_split": count(lambda r: r["split"]),
        "per_split_has_layer3": count(lambda r: f"{r['split']}|has_layer3={r['has_layer3']}"),
        "per_split_rodden_rating": count(lambda r: f"{r['split']}|{r['rodden_rating']}"),
        "low_fame": count(lambda r: f"{r['split']}|is_low_fame={r['is_low_fame']}"),
        "partner_tiers": dict(sorted(tiers.items())),
        "unpaired": unpaired,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--include-julian", action="store_true")
    parser.add_argument("--exclude-computed-dates", action="store_true")
    args = parser.parse_args(argv)

    records = (row for _, row in read_jsonl(args.input))
    rows = build_splits(
        records,
        include_julian=args.include_julian,
        exclude_computed_dates=args.exclude_computed_dates,
    )
    write_jsonl(args.output, rows)
    print(json.dumps(summarize(rows), indent=2, sort_keys=True))
    print(f"Wrote {len(rows)} rows to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
