import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from astrosoft_dataset.enrichment.parquet_export import COLUMNS, write_parquet

HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None

FULL_EVENT = {
    "event_id": "ev_001",
    "event_type": "marriage",
    "dedupe_family": "marriage",
    "bhava_tags": [7, 2, 11],
    "bhava_mapping_version": "v1",
    "entity_key": None,
    "date": "1936-02",
    "date_precision": "month",
    "age_at_event": 24.98,
    "age_range": [24.94, 25.02],
    "polarity": "positive",
    "summary": "Married in Paris",
    "sources": ["adb_events", "wikidata", "adb_events"],
    "confidence": 1.0,
    "qa_flags": ["date_inferred"],
    "evidence": [
        {"source": "adb_events", "raw_text": "Café wedding"},
        {"source": "wikidata", "property": "P26"},
    ],
}

FULL_PERSON = {
    "person_id": "adb_c7f9e318b3a1",
    "adb_url": "https://example.test/adb",
    "name": "Aabel, Andreas",
    "gender": "M",
    "rodden_rating": "AA",
    "birth": {
        "local_date": "1911-02-21",
        "local_time": "03:00",
        "utc_iso": "1911-02-21T02:00:00Z",
        "timezone": "Europe/Oslo",
    },
    "external_ids": {
        "wikidata_qid": "Q123",
        "wikipedia_url": "https://example.test/wiki",
        "wikipedia_lang": "en",
    },
    "timeline_meta": {
        "is_deceased": True,
        "observed_until": "1961-12-12",
        "snapshot_date": "2026-12-07",
    },
    "natal_categories": {"vocation": ["actor"]},
    "events": [FULL_EVENT],
    "enrichment_status": {"layer1_adb": "ok"},
}


@unittest.skipUnless(HAS_PYARROW, "pyarrow not installed")
class WriteParquetTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _export(self, records, *, batch_size=50_000, name="out.parquet"):
        import pyarrow.parquet as pq

        jsonl = self.dir / "timeline.jsonl"
        jsonl.write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )
        parquet = self.dir / "nested" / name
        count = write_parquet(jsonl, parquet, batch_size=batch_size)
        return count, pq.read_table(parquet)

    def test_row_count_and_column_order(self):
        second = {**FULL_EVENT, "event_id": "ev_002"}
        count, table = self._export(
            [
                FULL_PERSON,
                {"person_id": "adb_nobody", "events": []},
                {**FULL_PERSON, "person_id": "adb_other", "events": [second]},
            ]
        )
        self.assertEqual(count, 2)
        self.assertEqual(table.num_rows, 2)
        self.assertEqual(table.column_names, list(COLUMNS))

    def test_full_event_values(self):
        _, table = self._export([FULL_PERSON])
        row = table.to_pylist()[0]
        self.assertEqual(row["person_id"], "adb_c7f9e318b3a1")
        self.assertEqual(row["wikidata_qid"], "Q123")
        self.assertEqual(row["birth_local_time"], "03:00")
        self.assertEqual(row["birth_utc_iso"], "1911-02-21T02:00:00Z")
        self.assertIs(row["is_deceased"], True)
        self.assertEqual(row["observed_until"], "1961-12-12")
        self.assertEqual(row["event_type"], "marriage")
        self.assertEqual(row["bhava_tags"], [7, 2, 11])
        self.assertEqual(row["age_at_event"], 24.98)
        self.assertEqual(row["age_min"], 24.94)
        self.assertEqual(row["age_max"], 25.02)
        self.assertEqual(row["sources"], ["adb_events", "wikidata", "adb_events"])
        self.assertEqual(row["source_count"], 2)
        self.assertEqual(row["confidence"], 1.0)
        self.assertEqual(row["qa_flags"], ["date_inferred"])
        self.assertIsNone(row["entity_key"])
        self.assertEqual(json.loads(row["evidence_json"]), FULL_EVENT["evidence"])
        self.assertIn("Café", row["evidence_json"])

    def test_absent_fields_become_nulls(self):
        sparse = {
            "person_id": "adb_sparse",
            "birth": None,
            "events": [{"event_id": "ev_9", "age_range": [1.0]}],
        }
        _, table = self._export([sparse])
        row = table.to_pylist()[0]
        self.assertEqual(row["person_id"], "adb_sparse")
        self.assertIsNone(row["name"])
        self.assertIsNone(row["birth_local_date"])
        self.assertIsNone(row["wikidata_qid"])
        self.assertIsNone(row["is_deceased"])
        self.assertIsNone(row["age_at_event"])
        self.assertIsNone(row["age_min"])
        self.assertIsNone(row["age_max"])
        self.assertEqual(row["bhava_tags"], [])
        self.assertEqual(row["sources"], [])
        self.assertEqual(row["source_count"], 0)
        self.assertEqual(row["qa_flags"], [])
        self.assertIsNone(row["evidence_json"])

    def test_person_without_events_contributes_nothing(self):
        count, table = self._export([{**FULL_PERSON, "events": None}, FULL_PERSON])
        self.assertEqual(count, 1)
        self.assertEqual(table.num_rows, 1)

    def test_empty_input_gives_empty_file_with_full_schema(self):
        count, table = self._export([{"person_id": "adb_x", "events": []}])
        self.assertEqual(count, 0)
        self.assertEqual(table.num_rows, 0)
        self.assertEqual(table.column_names, list(COLUMNS))

    def test_batches_keep_order(self):
        events = [{**FULL_EVENT, "event_id": f"ev_{index}"} for index in range(3)]
        count, table = self._export([{**FULL_PERSON, "events": events}], batch_size=1)
        self.assertEqual(count, 3)
        self.assertEqual(table.column("event_id").to_pylist(), ["ev_0", "ev_1", "ev_2"])

    def test_same_path_raises(self):
        jsonl = self.dir / "timeline.jsonl"
        jsonl.write_text("", encoding="utf-8")
        with self.assertRaises(ValueError):
            write_parquet(jsonl, jsonl)

    def test_no_temp_files_left_behind(self):
        out_dir = self.dir / "out"
        out_dir.mkdir()
        jsonl = self.dir / "timeline.jsonl"
        jsonl.write_text(json.dumps(FULL_PERSON) + "\n", encoding="utf-8")
        write_parquet(jsonl, out_dir / "out.parquet")
        self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["out.parquet"])

    def test_failure_removes_temp_file(self):
        out_dir = self.dir / "out"
        jsonl = self.dir / "timeline.jsonl"
        jsonl.write_text(
            json.dumps(FULL_PERSON) + "\n" + "not json\n", encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            write_parquet(jsonl, out_dir / "out.parquet")
        self.assertEqual(list(out_dir.iterdir()), [])


class ColumnsTests(unittest.TestCase):
    def test_columns_are_unique_strings(self):
        self.assertIsInstance(COLUMNS, tuple)
        self.assertTrue(all(isinstance(column, str) for column in COLUMNS))
        self.assertEqual(len(set(COLUMNS)), len(COLUMNS))


if __name__ == "__main__":
    unittest.main()
