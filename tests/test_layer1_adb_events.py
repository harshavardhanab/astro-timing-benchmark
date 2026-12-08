import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from astrosoft_dataset.enrichment.layer1_adb_events import enrich_adb


def _person_id(url: str) -> str:
    return "adb_" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class Layer1AdbEventsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cohort = self.root / "cohort.jsonl"
        self.raw = self.root / "raw.jsonl"
        self.output = self.root / "enriched" / "layer1_adb_events.jsonl"
        self.url = "https://www.astro.com/astro-databank/Aabel,_Andreas"
        self.person_id = _person_id(self.url)

    def test_enriches_only_cohort_members_in_cohort_order(self):
        missing_id = _person_id("https://www.astro.com/astro-databank/Missing")
        _write_jsonl(self.cohort, [{"person_id": missing_id}, {"person_id": self.person_id}])
        raw_event = "Family : Change residence c. 1936 (Moved to Paris, France)"
        _write_jsonl(
            self.raw,
            [
                {"url": self.url, "events": [raw_event, "Unknown label 1940", "Undated"],
                 "birth": {"place_text": "Oslo, Norway"},
                 "categories_textual": ["Vocation : Entertainment : Actor/ Actress"],
                 "relationships": ["Relationship : Marriage 1936"]},
                {"url": "https://www.astro.com/astro-databank/Other", "events": ["Work : Prize 1950"]},
            ],
        )

        counts = enrich_adb(self.cohort, self.raw, self.output)
        missing, matched = [
            json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()
        ]

        self.assertEqual(
            counts,
            {"matched_people": 1, "missing_raw_people": 1, "events": 2,
             "unmapped_events": 1, "unparseable_events": 1},
        )
        self.assertEqual(missing["person_id"], missing_id)
        self.assertEqual(missing["status"], "missing_raw")
        self.assertEqual(missing["events"], [])
        self.assertEqual(matched["person_id"], self.person_id)
        self.assertEqual(matched["status"], "ok")
        self.assertEqual(matched["natal_categories"]["vocation"], ["Entertainment : Actor/ Actress"])
        residence, unmapped = matched["events"]
        self.assertEqual(residence["event_type"], "foreign_settlement")
        self.assertEqual(residence["qa_flags"], ["approximate_date"])
        self.assertEqual(residence["evidence"][0]["raw_text"], raw_event)
        self.assertEqual(unmapped["event_type"], "unmapped")

    def test_invalid_raw_input_preserves_previous_output(self):
        _write_jsonl(self.cohort, [{"person_id": self.person_id}])
        _write_jsonl(self.raw, [{"url": self.url}, {"url": self.url}])
        self.output.parent.mkdir()
        self.output.write_text("previous output\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "duplicate raw record"):
            enrich_adb(self.cohort, self.raw, self.output)

        self.assertEqual(self.output.read_text(encoding="utf-8"), "previous output\n")
