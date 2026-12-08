"""Collect run-level QA counts for a merge and write them as ``qa_report.json``.

``merge_events`` feeds one ``QAReport`` per run: cohort rejects, one call per
cohort row, one per duplicate QID, one per dedupe result and one per final
timeline record. ``to_dict`` renders the summary and ``write`` stores it.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile

from .jsonl import read_jsonl

# Mirrors merge_events.LAYERS; kept local so merge_events can import this module.
_LAYERS = ("layer1_adb", "layer2_wikidata", "layer3_wiki_llm")


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _count(value: object) -> int:
    return value if _is_count(value) else 0


def _pct(part: int, whole: int) -> float:
    return round(part * 100 / whole, 2) if whole else 0.0


def _sorted(counts: Mapping[str, int]) -> dict[str, int]:
    return {key: counts[key] for key in sorted(counts)}


def _has_events(row: dict) -> bool:
    events = row.get("events")
    return isinstance(events, list) and bool(events)


def _strings(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


class QAReport:
    """Accumulate counts over one merge run and render them as a JSON-ready dict."""

    def __init__(self, snapshot_date: str) -> None:
        self._snapshot_date = snapshot_date
        self._rejects_read = False
        self._rejected: Counter[str] = Counter()
        self._filtered = 0
        self._output = 0
        self._duplicates: dict[tuple[str, str], list[str]] = {}
        self._with_events: Counter[str] = Counter()
        self._layer_status: dict[str, Counter[str]] = {layer: Counter() for layer in _LAYERS}
        self._qid_verified = 0
        self._identity_mismatches = 0
        self._llm_rejections: Counter[str] = Counter()
        self._events_total = 0
        self._people_with_events = 0
        self._by_event_type: Counter[str] = Counter()
        self._by_date_precision: Counter[str] = Counter()
        self._by_source: Counter[str] = Counter()
        self._by_qa_flag: Counter[str] = Counter()
        self._multi_source = 0
        self._dedupe_input = 0
        self._dedupe_merged = 0
        self._polarity_conflicts = 0
        self._date_conflicts = 0

    def add_cohort_rejections(self, path: Path) -> None:
        """Count reject_reason values in the cohort builder's rejects JSONL."""
        self._rejects_read = True
        for _, row in read_jsonl(path):
            reason = row.get("reject_reason")
            if isinstance(reason, str):
                self._rejected[reason] += 1

    def observe_person(self, layer_rows: dict[str, dict | None]) -> None:
        """Call once per cohort row (including ones later dropped as duplicates)."""
        self._filtered += 1
        for layer in _LAYERS:
            row = layer_rows.get(layer)
            if not isinstance(row, dict):
                self._layer_status[layer]["not_run"] += 1
                continue
            status = row.get("status")
            if not isinstance(status, str) or not status:
                status = "ok"
            self._layer_status[layer][status] += 1
            if _has_events(row):
                self._with_events[layer] += 1
            if layer == "layer2_wikidata":
                if status == "ok":
                    self._qid_verified += 1
                elif status == "identity_mismatch":
                    self._identity_mismatches += 1
            if layer == "layer3_wiki_llm" and isinstance(row.get("rejected"), dict):
                for reason, count in row["rejected"].items():
                    if isinstance(reason, str) and _is_count(count):
                        self._llm_rejections[reason] += count

    def add_duplicate_person(self, qid: str, kept_person_id: str, dropped_person_id: str) -> None:
        """Log one cohort entry merged away because it shares a Wikidata QID."""
        if dropped_person_id == kept_person_id:
            return
        group = self._duplicates.setdefault((qid, kept_person_id), [])
        moved = [dropped_person_id]
        # A previously kept person is now dropped: fold its group into the new winner,
        # keeping the earlier-dropped people ahead of it in call order.
        if (qid, dropped_person_id) in self._duplicates:
            moved = self._duplicates.pop((qid, dropped_person_id)) + moved
        for person_id in moved:
            if person_id != kept_person_id and person_id not in group:
                group.append(person_id)

    def observe_dedupe(self, input_events: int, stats: Mapping[str, int]) -> None:
        """Call once per person with the number of events before event dedupe and the
        dedupe counters. Keys used: 'merged_events' (input events absorbed into another),
        'polarity_conflicts', 'date_conflicts'. Missing keys count as 0."""
        self._dedupe_input += _count(input_events)
        self._dedupe_merged += _count(stats.get("merged_events"))
        self._polarity_conflicts += _count(stats.get("polarity_conflicts"))
        self._date_conflicts += _count(stats.get("date_conflicts"))

    def observe_record(self, record: dict) -> None:
        """Call once per final timeline record actually written."""
        self._output += 1
        events = record.get("events")
        if not isinstance(events, list):
            events = []
        if events:
            self._people_with_events += 1
        for event in events:
            if not isinstance(event, dict):
                continue
            self._events_total += 1
            _tally(self._by_event_type, event.get("event_type"))
            _tally(self._by_date_precision, event.get("date_precision"))
            sources = set(_strings(event.get("sources")))
            for source in sources:
                self._by_source[source] += 1
            if len(sources) > 1:
                self._multi_source += 1
            for flag in set(_strings(event.get("qa_flags"))):
                self._by_qa_flag[flag] += 1

    def to_dict(self) -> dict:
        """Return the report as plain, key-sorted-ready JSON values."""
        rejected = _sorted(self._rejected)
        filtered = self._filtered
        layers = {}
        for layer in _LAYERS:
            with_events = self._with_events[layer]
            layers[layer] = {
                "with_events": with_events,
                "pct": _pct(with_events, filtered),
                "status": _sorted(self._layer_status[layer]),
            }
        layers["layer2_wikidata"]["qid_resolved_and_verified"] = self._qid_verified
        layers["layer2_wikidata"]["qid_resolved_and_verified_pct"] = _pct(self._qid_verified, filtered)
        llm_rejections = _sorted(self._llm_rejections)
        return {
            "snapshot_date": self._snapshot_date,
            "cohort": {
                "input": filtered + sum(rejected.values()) if self._rejects_read else None,
                "filtered": filtered,
                "rejected": rejected,
                "duplicate_persons_merged": sum(len(dropped) for dropped in self._duplicates.values()),
                "output": self._output,
            },
            "duplicate_persons": [
                {"wikidata_qid": qid, "kept": kept, "dropped": list(dropped)}
                for (qid, kept), dropped in sorted(self._duplicates.items())
            ],
            "layer_coverage": layers,
            "events": {
                "total": self._events_total,
                "people_with_events": self._people_with_events,
                "by_event_type": _sorted(self._by_event_type),
                "by_date_precision": _sorted(self._by_date_precision),
                "by_source": _sorted(self._by_source),
                "by_qa_flag": _sorted(self._by_qa_flag),
                "multi_source": self._multi_source,
                "dedupe": {
                    "input_events": self._dedupe_input,
                    "merged_events": self._dedupe_merged,
                    "merge_rate_pct": _pct(self._dedupe_merged, self._dedupe_input),
                    "polarity_conflicts": self._polarity_conflicts,
                },
            },
            "anomalies": {
                "wikidata_birth_year_mismatches": self._identity_mismatches,
                "llm_rejections": llm_rejections,
                "llm_quote_grounding_rejections": sum(
                    count for reason, count in llm_rejections.items() if "quote" in reason.lower()
                ),
                "cross_source_date_conflicts": self._date_conflicts,
            },
        }

    def write(self, path: Path) -> None:
        """Write to_dict() as indented, key-sorted UTF-8 JSON, replacing the file atomically."""
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        temp_path = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False
            ) as output:
                temp_path = Path(output.name)
                output.write(text)
            temp_path.replace(path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)


def _tally(counts: Counter[str], value: object) -> None:
    if isinstance(value, str):
        counts[value] += 1
