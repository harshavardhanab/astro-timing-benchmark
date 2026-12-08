"""Flatten a timeline JSONL into an optional Parquet file with one row per event.

pyarrow is only needed when writing: install it with
``pip install 'astrosoft-dataset[parquet]'``.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from .jsonl import read_jsonl

COLUMNS = (
    "person_id",
    "name",
    "gender",
    "rodden_rating",
    "birth_local_date",
    "birth_local_time",
    "birth_utc_iso",
    "wikidata_qid",
    "is_deceased",
    "observed_until",
    "snapshot_date",
    "event_id",
    "event_type",
    "dedupe_family",
    "bhava_tags",
    "bhava_mapping_version",
    "entity_key",
    "date",
    "date_precision",
    "age_at_event",
    "age_min",
    "age_max",
    "polarity",
    "summary",
    "sources",
    "source_count",
    "confidence",
    "qa_flags",
    "evidence_json",
)


def _pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "Parquet export needs pyarrow: pip install 'astrosoft-dataset[parquet]'"
        ) from exc
    return pa, pq


def parquet_schema():
    """Return the fixed pyarrow schema for the event table."""
    pa, _ = _pyarrow()
    types = {
        "bhava_tags": pa.list_(pa.int8()),
        "sources": pa.list_(pa.string()),
        "qa_flags": pa.list_(pa.string()),
        "is_deceased": pa.bool_(),
        "age_at_event": pa.float64(),
        "age_min": pa.float64(),
        "age_max": pa.float64(),
        "source_count": pa.int16(),
        "confidence": pa.float64(),
    }
    return pa.schema(
        [(column, types.get(column, pa.string())) for column in COLUMNS]
    )


def _get(obj, *keys):
    for key in keys:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def _list(value) -> list:
    return value if isinstance(value, list) else []


def _age_bounds(value) -> tuple[float | None, float | None]:
    if isinstance(value, list) and len(value) == 2:
        return value[0], value[1]
    return None, None


def _event_rows(row: dict, location: str) -> list[dict]:
    """Return one flat record per event of a person row."""
    person = {
        "person_id": row.get("person_id"),
        "name": row.get("name"),
        "gender": row.get("gender"),
        "rodden_rating": row.get("rodden_rating"),
        "birth_local_date": _get(row, "birth", "local_date"),
        "birth_local_time": _get(row, "birth", "local_time"),
        "birth_utc_iso": _get(row, "birth", "utc_iso"),
        "wikidata_qid": _get(row, "external_ids", "wikidata_qid"),
        "is_deceased": _get(row, "timeline_meta", "is_deceased"),
        "observed_until": _get(row, "timeline_meta", "observed_until"),
        "snapshot_date": _get(row, "timeline_meta", "snapshot_date"),
    }
    records = []
    for event in _list(row.get("events")):
        if not isinstance(event, dict):
            raise ValueError(f"{location}: expected each event to be an object")
        sources = _list(event.get("sources"))
        evidence = event.get("evidence")
        age_min, age_max = _age_bounds(event.get("age_range"))
        records.append(
            {
                **person,
                "event_id": event.get("event_id"),
                "event_type": event.get("event_type"),
                "dedupe_family": event.get("dedupe_family"),
                "bhava_tags": _list(event.get("bhava_tags")),
                "bhava_mapping_version": event.get("bhava_mapping_version"),
                "entity_key": event.get("entity_key"),
                "date": event.get("date"),
                "date_precision": event.get("date_precision"),
                "age_at_event": event.get("age_at_event"),
                "age_min": age_min,
                "age_max": age_max,
                "polarity": event.get("polarity"),
                "summary": event.get("summary"),
                "sources": sources,
                "source_count": len(set(sources)),
                "confidence": event.get("confidence"),
                "qa_flags": _list(event.get("qa_flags")),
                "evidence_json": None
                if evidence is None
                else json.dumps(evidence, ensure_ascii=False, separators=(",", ":")),
            }
        )
    return records


def write_parquet(jsonl_path: Path, parquet_path: Path, *, batch_size: int = 50_000) -> int:
    """Write one Parquet row per event from a timeline JSONL; return the number of rows."""
    if jsonl_path.resolve() == parquet_path.resolve():
        raise ValueError("Parquet output must not be the same path as the JSONL input")
    pa, pq = _pyarrow()
    schema = parquet_schema()
    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    file_descriptor, temp_name = tempfile.mkstemp(
        dir=parquet_path.parent, prefix=f"{parquet_path.name}.", suffix=".tmp"
    )
    os.close(file_descriptor)
    temp_path = Path(temp_name)
    total = 0
    try:
        with pq.ParquetWriter(str(temp_path), schema, compression="zstd") as writer:
            buffer: list[dict] = []
            for location, row in read_jsonl(jsonl_path):
                for record in _event_rows(row, location):
                    buffer.append(record)
                    if len(buffer) >= batch_size:
                        writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
                        total += len(buffer)
                        buffer = []
            if buffer:
                writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
                total += len(buffer)
        temp_path.replace(parquet_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return total
