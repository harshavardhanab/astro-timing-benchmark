"""Merge duplicate life events of one person across the enrichment layers.

Events only merge within one ``dedupe_family`` and polarity never blocks a merge.

* ``death_self`` events form a single cluster, flagged ``date_conflict`` when two
  of them are more than 366 days apart.
* Other families cluster complete-linkage, most precise dates first. Two events
  are compatible when their entity keys do not conflict and their dates agree:
  day with day within 7 days, otherwise the same YYYY-MM. A year-precision event
  needs the same calendar year and either a matching key or, when a key is
  missing, no source listing more than one event of that family in that year.
* Two events from the same source are separate entries there, so they merge only
  when their entity keys positively match. ``unmapped`` events never merge.
* A merged record keeps the winner (most precise date, most specific type,
  structured source, earliest input) with the union of sources and evidence.
  Flags about the date come from the winner only, and ``low_confidence`` is
  dropped once the merged confidence reaches the Layer 3 threshold.
"""

from __future__ import annotations

from collections import Counter

from .entity_match import CONFLICT, MATCH, UNKNOWN, entity_relation
from .schema import EVENT_TYPES, MIN_CONFIDENCE

_PRECISION_RANK = {"year": 0, "month": 1, "day": 2}
_TYPE_RANK = {
    "accident_surgery_trauma": 3, "hospitalization": 2, "health_illness": 1,
    "imprisonment_exile": 2, "litigation_dispute": 1,
    "inheritance_legacy": 2, "financial_gain": 1,
}
_STRUCTURED_SOURCES = {"adb_events", "wikidata"}
_DAY_TOLERANCE_DAYS = 7
_DEATH_GAP_DAYS = 366
_DATE_CONFLICT = "date_conflict"
# Flags describing how a member's own date was obtained; only the winner's apply.
_DATE_FLAGS = {"approximate_date", "computed_date"}
_LOW_CONFIDENCE = "low_confidence"


def _family(event: dict) -> str:
    return EVENT_TYPES[event["event_type"]]


def _precision(event: dict) -> int:
    return _PRECISION_RANK[event["date_precision"]]


def _is_structured(event: dict) -> bool:
    return bool(_STRUCTURED_SOURCES & set(event.get("sources") or []))


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _gap_days(a: dict, b: dict) -> int:
    """Days between two intervals when they do not overlap, else 0."""
    (a_first, _, a_last), (b_first, _, b_last) = a["_interval"], b["_interval"]
    if a_last < b_first:
        return (b_first - a_last).days
    if b_last < a_first:
        return (a_first - b_last).days
    return 0


def _crowded_years(events: list[dict]) -> set[tuple[str, int]]:
    """(family, year) pairs in which one source lists more than one event."""
    counts = Counter(
        (_family(event), event["_interval"][0].year, source)
        for event in events for source in set(event.get("sources") or [None])
    )
    return {(family, year) for (family, year, _), count in counts.items() if count > 1}


def _compatible(a: dict, b: dict, crowded: set[tuple[str, int]]) -> bool:
    relation = entity_relation(
        a.get("entity_key"), b.get("entity_key"), a.get("entity_qid"), b.get("entity_qid")
    )
    if relation == CONFLICT:
        return False
    if relation != MATCH and set(a.get("sources") or []) & set(b.get("sources") or []):
        return False
    a_first, b_first = a["_interval"][0], b["_interval"][0]
    if a["date_precision"] == b["date_precision"] == "day":
        return abs((a_first - b_first).days) <= _DAY_TOLERANCE_DAYS
    if "year" not in (a["date_precision"], b["date_precision"]):
        return (a_first.year, a_first.month) == (b_first.year, b_first.month)
    if a_first.year != b_first.year:
        return False
    return relation == MATCH or (relation == UNKNOWN and (_family(a), a_first.year) not in crowded)


def _clusters(
    indices: list[int], events: list[dict], crowded: set[tuple[str, int]]
) -> list[list[int]]:
    """Greedy complete-linkage clustering, visiting the most precise events first."""
    clusters: list[list[int]] = []
    for i in sorted(indices, key=lambda idx: (-_precision(events[idx]), idx)):
        for cluster in clusters:
            if all(_compatible(events[i], events[j], crowded) for j in cluster):
                cluster.append(i)
                break
        else:
            clusters.append([i])
    return clusters


def _winner(cluster: list[int], events: list[dict]) -> int:
    def key(i: int) -> tuple[int, int, bool, int]:
        event = events[i]
        return (-_precision(event), -_TYPE_RANK.get(event["event_type"], 0),
                not _is_structured(event), i)

    return min(cluster, key=key)


def _first_present(members: list[dict], key: str) -> object:
    return next((m[key] for m in members if m.get(key) is not None), None)


def _merge(cluster: list[int], events: list[dict], date_conflict: bool) -> dict:
    winner = _winner(cluster, events)
    ordered = [winner, *sorted(i for i in cluster if i != winner)]
    members = [events[i] for i in ordered]
    merged = dict(events[winner])
    flags = [
        flag for m in members for flag in (m.get("qa_flags") or [])
        if m is members[0] or flag not in _DATE_FLAGS
    ]
    if date_conflict:
        flags.append(_DATE_CONFLICT)
    merged["sources"] = list(dict.fromkeys(s for m in members for s in (m.get("sources") or [])))
    merged["evidence"] = [ev for m in members for ev in (m.get("evidence") or [])]
    merged["qa_flags"] = list(dict.fromkeys(flags))
    merged["entity_key"] = _first_present(members, "entity_key")
    qid = _first_present(members, "entity_qid")
    if qid is not None:
        merged["entity_qid"] = qid
    confidences = [m["confidence"] for m in members if _is_number(m.get("confidence"))]
    merged["confidence"] = max(confidences, default=None)
    if confidences and merged["confidence"] >= MIN_CONFIDENCE:
        merged["qa_flags"] = [flag for flag in merged["qa_flags"] if flag != _LOW_CONFIDENCE]
    return merged


def dedupe_events(events: list[dict]) -> tuple[list[dict], Counter[str]]:
    """Merge duplicate events of one person; return (merged events, stats)."""
    crowded = _crowded_years(events)
    families: dict[str, list[int]] = {}
    for i, event in enumerate(events):
        families.setdefault(_family(event), []).append(i)

    clusters: list[tuple[list[int], bool]] = []
    for family, indices in families.items():
        if family == "death_self":
            flag = any(_gap_days(events[i], events[j]) > _DEATH_GAP_DAYS
                       for i in indices for j in indices)
            clusters.append((indices, flag))
        elif family == "unmapped":
            clusters.extend(([i], False) for i in indices)
        else:
            clusters.extend((cluster, False) for cluster in _clusters(indices, events, crowded))
    clusters.sort(key=lambda item: min(item[0]))

    stats: Counter[str] = Counter(merged_events=0, polarity_conflicts=0, date_conflicts=0)
    output = []
    for members, date_conflict in clusters:
        if len(members) == 1:
            output.append(events[members[0]])
            continue
        winner = _winner(members, events)
        winner_polarity = events[winner].get("polarity")
        if any(events[i].get("polarity") != winner_polarity for i in members):
            stats["polarity_conflicts"] += 1
        if date_conflict:
            stats["date_conflicts"] += 1
        output.append(_merge(members, events, date_conflict))
    stats["merged_events"] = len(events) - len(output)
    return output, stats
