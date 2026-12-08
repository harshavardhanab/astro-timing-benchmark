import json
import tempfile
import unittest
from pathlib import Path

from astrosoft_dataset.enrichment.qa_report import QAReport

SNAPSHOT = "2026-12-07"


def _layers(
    layer1: dict | None = None,
    layer2: dict | None = None,
    layer3: dict | None = None,
) -> dict[str, dict | None]:
    return {"layer1_adb": layer1, "layer2_wikidata": layer2, "layer3_wiki_llm": layer3}


def _event(**overrides) -> dict:
    event = {
        "event_type": "marriage",
        "date_precision": "day",
        "sources": ["adb_events"],
        "qa_flags": [],
    }
    event.update(overrides)
    return event


class EmptyReportTest(unittest.TestCase):
    def test_empty_report_is_all_zeros_without_division_errors(self) -> None:
        report = QAReport(SNAPSHOT).to_dict()

        self.assertEqual(report["snapshot_date"], SNAPSHOT)
        self.assertEqual(
            report["cohort"],
            {"input": None, "filtered": 0, "rejected": {}, "duplicate_persons_merged": 0, "output": 0},
        )
        self.assertEqual(report["duplicate_persons"], [])
        for layer in ("layer1_adb", "layer2_wikidata", "layer3_wiki_llm"):
            self.assertEqual(report["layer_coverage"][layer]["with_events"], 0)
            self.assertEqual(report["layer_coverage"][layer]["pct"], 0.0)
            self.assertEqual(report["layer_coverage"][layer]["status"], {})
        self.assertEqual(report["layer_coverage"]["layer2_wikidata"]["qid_resolved_and_verified_pct"], 0.0)
        self.assertEqual(report["events"]["total"], 0)
        self.assertEqual(report["events"]["dedupe"]["merge_rate_pct"], 0.0)
        self.assertEqual(
            report["anomalies"],
            {
                "wikidata_birth_year_mismatches": 0,
                "llm_rejections": {},
                "llm_quote_grounding_rejections": 0,
                "cross_source_date_conflicts": 0,
            },
        )


class CohortRejectionsTest(unittest.TestCase):
    def test_rejects_file_is_counted_and_added_to_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rejects = Path(tmp) / "rejects.jsonl"
            rows = [
                {"person_id": "a", "reject_reason": "non_human"},
                {"person_id": "b", "reject_reason": "non_human"},
                {"person_id": "c", "reject_reason": "birth_year_below_floor"},
            ]
            rejects.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

            report = QAReport(SNAPSHOT)
            report.add_cohort_rejections(rejects)
            report.observe_person(_layers())
            report.observe_person(_layers())

            cohort = report.to_dict()["cohort"]
            self.assertEqual(cohort["rejected"], {"birth_year_below_floor": 1, "non_human": 2})
            self.assertEqual(cohort["filtered"], 2)
            self.assertEqual(cohort["input"], 5)


class LayerCoverageTest(unittest.TestCase):
    def test_none_layer_rows_are_not_run_and_percentages_use_filtered(self) -> None:
        report = QAReport(SNAPSHOT)
        report.observe_person(_layers(layer1={"person_id": "a", "status": "ok", "events": [_event()]}))
        report.observe_person(_layers(layer1={"person_id": "b", "status": "ok", "events": []}))
        report.observe_person(_layers(layer1={"person_id": "c", "events": [_event()]}))
        report.observe_person(_layers(layer1=None))

        coverage = report.to_dict()["layer_coverage"]
        self.assertEqual(coverage["layer1_adb"]["with_events"], 2)
        self.assertEqual(coverage["layer1_adb"]["pct"], 50.0)
        self.assertEqual(coverage["layer1_adb"]["status"], {"not_run": 1, "ok": 3})
        self.assertEqual(coverage["layer2_wikidata"]["status"], {"not_run": 4})
        self.assertEqual(coverage["layer2_wikidata"]["pct"], 0.0)

    def test_layer2_verified_count_and_pct(self) -> None:
        report = QAReport(SNAPSHOT)
        report.observe_person(_layers(layer2={"status": "ok", "events": [_event()]}))
        report.observe_person(_layers(layer2={"status": "ok", "events": []}))
        report.observe_person(_layers(layer2={"status": "unresolved_qid", "events": []}))
        report.observe_person(_layers(layer2={"status": "identity_mismatch", "events": [_event()]}))

        layer2 = report.to_dict()["layer_coverage"]["layer2_wikidata"]
        self.assertEqual(layer2["qid_resolved_and_verified"], 2)
        self.assertEqual(layer2["qid_resolved_and_verified_pct"], 50.0)
        self.assertEqual(layer2["with_events"], 2)
        self.assertEqual(layer2["pct"], 50.0)

    def test_layer2_identity_mismatch_is_an_anomaly(self) -> None:
        report = QAReport(SNAPSHOT)
        report.observe_person(_layers(layer2={"status": "identity_mismatch"}))
        report.observe_person(_layers(layer2={"status": "identity_mismatch"}))
        report.observe_person(_layers(layer2={"status": "no_wikipedia_url"}))

        self.assertEqual(report.to_dict()["anomalies"]["wikidata_birth_year_mismatches"], 2)


class LlmRejectionsTest(unittest.TestCase):
    def test_rejected_dicts_are_summed_with_quote_subtotal(self) -> None:
        report = QAReport(SNAPSHOT)
        report.observe_person(
            _layers(layer3={"status": "ok", "rejected": {"duplicate": 12, "quote_not_grounded": 3}})
        )
        report.observe_person(
            _layers(layer3={"status": "ok", "rejected": {"duplicate": 6, "quote_mismatch": 1, "bad": "x"}})
        )
        report.observe_person(_layers(layer3={"status": "not_selected", "rejected": "nope"}))
        report.observe_person(_layers(layer3={"status": "not_selected"}))

        anomalies = report.to_dict()["anomalies"]
        self.assertEqual(
            anomalies["llm_rejections"],
            {"duplicate": 18, "quote_mismatch": 1, "quote_not_grounded": 3},
        )
        self.assertEqual(anomalies["llm_quote_grounding_rejections"], 4)


class EventBreakdownTest(unittest.TestCase):
    def test_breakdowns_count_each_event_once_per_distinct_source(self) -> None:
        report = QAReport(SNAPSHOT)
        report.observe_record(
            {
                "person_id": "a",
                "events": [
                    _event(sources=["adb_events", "wikidata"], qa_flags=["posthumous"]),
                    _event(event_type="death", date_precision="year", sources=["wikidata"]),
                ],
            }
        )
        report.observe_record({"person_id": "b", "events": []})
        report.observe_record({"person_id": "c"})

        events = report.to_dict()["events"]
        self.assertEqual(events["total"], 2)
        self.assertEqual(events["people_with_events"], 1)
        self.assertEqual(events["by_event_type"], {"death": 1, "marriage": 1})
        self.assertEqual(events["by_date_precision"], {"day": 1, "year": 1})
        self.assertEqual(events["by_source"], {"adb_events": 1, "wikidata": 2})
        self.assertEqual(events["by_qa_flag"], {"posthumous": 1})
        self.assertEqual(events["multi_source"], 1)

    def test_missing_or_null_fields_do_not_raise(self) -> None:
        report = QAReport(SNAPSHOT)
        report.observe_record({"events": [{"event_type": "marriage", "sources": None, "qa_flags": None}, "x"]})

        events = report.to_dict()["events"]
        self.assertEqual(events["total"], 1)
        self.assertEqual(events["by_source"], {})
        self.assertEqual(events["by_date_precision"], {})


class DedupeTest(unittest.TestCase):
    def test_merge_rate_and_conflicts(self) -> None:
        report = QAReport(SNAPSHOT)
        report.observe_dedupe(10, {"merged_events": 2, "polarity_conflicts": 1, "date_conflicts": 1})
        report.observe_dedupe(30, {"merged_events": 1})
        report.observe_dedupe(0, {})

        dedupe = report.to_dict()["events"]["dedupe"]
        self.assertEqual(dedupe["input_events"], 40)
        self.assertEqual(dedupe["merged_events"], 3)
        self.assertEqual(dedupe["merge_rate_pct"], 7.5)
        self.assertEqual(dedupe["polarity_conflicts"], 1)
        self.assertEqual(report.to_dict()["anomalies"]["cross_source_date_conflicts"], 1)


class DuplicatePersonsTest(unittest.TestCase):
    def test_entries_group_by_qid_and_kept(self) -> None:
        report = QAReport(SNAPSHOT)
        report.add_duplicate_person("Q42", "adb_a", "adb_b")
        report.add_duplicate_person("Q42", "adb_a", "adb_c")
        report.add_duplicate_person("Q7", "adb_x", "adb_y")

        report_dict = report.to_dict()
        self.assertEqual(report_dict["cohort"]["duplicate_persons_merged"], 3)
        self.assertEqual(
            report_dict["duplicate_persons"],
            [
                {"wikidata_qid": "Q42", "kept": "adb_a", "dropped": ["adb_b", "adb_c"]},
                {"wikidata_qid": "Q7", "kept": "adb_x", "dropped": ["adb_y"]},
            ],
        )

    def test_winner_change_folds_old_group_into_new_winner(self) -> None:
        report = QAReport(SNAPSHOT)
        report.add_duplicate_person("Q42", "adb_a", "adb_b")
        report.add_duplicate_person("Q42", "adb_a", "adb_c")
        # adb_a is now dropped in favour of adb_d; its old dropped people fold in too.
        report.add_duplicate_person("Q42", "adb_d", "adb_a")

        self.assertEqual(
            report.to_dict()["duplicate_persons"],
            [{"wikidata_qid": "Q42", "kept": "adb_d", "dropped": ["adb_b", "adb_c", "adb_a"]}],
        )

    def test_winner_change_does_not_list_new_winner_as_dropped(self) -> None:
        report = QAReport(SNAPSHOT)
        report.add_duplicate_person("Q42", "adb_a", "adb_b")
        report.add_duplicate_person("Q42", "adb_b", "adb_a")

        self.assertEqual(
            report.to_dict()["duplicate_persons"],
            [{"wikidata_qid": "Q42", "kept": "adb_b", "dropped": ["adb_a"]}],
        )


class WriteTest(unittest.TestCase):
    def test_write_produces_json_that_round_trips_to_to_dict(self) -> None:
        report = QAReport(SNAPSHOT)
        report.observe_person(_layers(layer1={"status": "ok", "events": [_event()]}, layer2={"status": "ok"}))
        report.observe_dedupe(4, {"merged_events": 1})
        report.observe_record({"events": [_event(sources=["adb_events", "wikidata"])]})
        report.add_duplicate_person("Q42", "adb_a", "adb_b")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "qa_report.json"
            report.write(path)

            text = path.read_text(encoding="utf-8")
            self.assertTrue(text.endswith("}\n"))
            self.assertEqual(json.loads(text), report.to_dict())
            self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ["qa_report.json"])


if __name__ == "__main__":
    unittest.main()
