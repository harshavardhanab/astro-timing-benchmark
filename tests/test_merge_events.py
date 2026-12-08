import importlib.util
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from astrosoft_dataset.enrichment.merge_events import build_timeline, date_interval, merge_events
from astrosoft_dataset.enrichment.schema import BHAVA_TAGS, EVENT_TYPES

SNAPSHOT = "2026-12-07"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _cohort(
    person_id: str = "adb_c7f9e318b3a1",
    local_date: str = "1911-02-21",
    *,
    gender: str | None = "M",
    rodden_rating: str = "AA",
    wikidata_qid: str | None = None,
    name: str = "Aabel, Andreas",
) -> dict:
    return {
        "person_id": person_id,
        "adb_url": "https://www.astro.com/astro-databank/Aabel,_Andreas",
        "name": name,
        "gender": gender,
        "rodden_rating": rodden_rating,
        "birth": {"local_date": local_date, "local_time": "03:00", "utc_iso": "1911-02-21T02:00:00Z"},
        "external_ids": {
            "wikidata_qid": wikidata_qid,
            "wikipedia_url": "https://en.wikipedia.org/wiki/Andreas_Aabel",
            "wikipedia_lang": "en",
        },
    }


def _event(event_type: str, when: str, precision: str, source: str = "adb_events", **extra) -> dict:
    return {
        "event_type": event_type, "date": when, "date_precision": precision,
        "polarity": "neutral", "summary": event_type, "entity_key": None,
        "sources": [source], "confidence": 1.0,
        "evidence": [{"source": source}], "dedupe_family": EVENT_TYPES[event_type],
        "qa_flags": [], **extra,
    }


def _layer(events: list[dict], person_id: str = "adb_c7f9e318b3a1", **extra) -> dict:
    return {"person_id": person_id, "status": "ok", "events": events, **extra}


class DateIntervalTests(unittest.TestCase):
    def test_intervals(self):
        cases = [
            ("1948-12-29", "day", (date(1948, 12, 29),) * 3),
            ("1936-02", "month", (date(1936, 2, 1), date(1936, 2, 15), date(1936, 2, 29))),
            ("1936", "year", (date(1936, 1, 1), date(1936, 7, 1), date(1936, 12, 31))),
        ]
        for text, precision, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(date_interval(text, precision), expected)

    def test_rejects_mismatched_or_invalid_dates(self):
        for text, precision in (("1936", "day"), ("1936-02-30", "day"), ("1936-13", "month"), ("x", "year")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                date_interval(text, precision)
        with self.assertRaises(KeyError):
            date_interval("1936", "decade")


class BuildTimelineTests(unittest.TestCase):
    def build(self, layer1=None, layer2=None, layer3=None, cohort=None):
        rows = {"layer1_adb": layer1, "layer2_wikidata": layer2, "layer3_wiki_llm": layer3}
        return build_timeline(cohort or _cohort(), rows, SNAPSHOT)

    def test_matches_the_design_example(self):
        marriage = _event("marriage", "1936", "year", polarity="positive", entity_key="ellen johanne didriksen")
        death = _event("death_self", "1948-12-29", "day", polarity="negative")
        categories = {"vocation": ["Entertainment : Actor/ Actress"]}
        record = self.build(
            layer1=_layer([death, marriage], natal_categories=categories),
            layer2=_layer([], wikidata_qid="Q4755346"),
        )

        first, second = record["events"]
        self.assertEqual(
            list(first),
            ["event_id", "event_type", "dedupe_family", "bhava_tags", "bhava_mapping_version",
             "entity_key", "date", "date_precision", "age_at_event", "age_range", "polarity",
             "summary", "sources", "confidence", "qa_flags", "evidence"],
        )
        self.assertEqual(
            (first["event_id"], first["event_type"], first["bhava_tags"], first["bhava_mapping_version"]),
            ("ev_001", "marriage", [7, 2, 11], "v1"),
        )
        self.assertEqual((first["age_at_event"], first["age_range"]), (25.36, [24.86, 25.86]))
        self.assertEqual(first["entity_key"], "ellen johanne didriksen")
        self.assertEqual((second["event_id"], second["bhava_tags"]), ("ev_002", [8, 2, 7]))
        self.assertEqual((second["age_at_event"], second["age_range"]), (37.85, [37.85, 37.85]))
        self.assertEqual(
            record["timeline_meta"],
            {"is_deceased": True, "observed_until": "1948-12-29", "snapshot_date": SNAPSHOT},
        )
        self.assertEqual(record["external_ids"]["wikidata_qid"], "Q4755346")
        self.assertEqual(record["natal_categories"], categories)
        self.assertEqual(
            record["enrichment_status"],
            {"layer1_adb": "ok", "layer2_wikidata": "ok", "layer3_wiki_llm": "not_run"},
        )
        self.assertEqual(
            list(record),
            ["person_id", "adb_url", "name", "gender", "rodden_rating", "birth", "external_ids",
             "timeline_meta", "natal_categories", "events", "enrichment_status"],
        )

    def test_every_event_type_gets_its_bhava_tags(self):
        # One year each: types sharing a dedupe family would otherwise merge.
        kinds = [kind for kind in EVENT_TYPES if kind != "death_self"]
        events = [_event(kind, str(1950 + offset), "year") for offset, kind in enumerate(kinds)]
        record = self.build(layer1=_layer(events))
        self.assertEqual(len(record["events"]), len(EVENT_TYPES) - 1)
        by_type = {event["event_type"]: event for event in record["events"]}
        for event in record["events"]:
            self.assertEqual(event["bhava_tags"], BHAVA_TAGS[event["event_type"]])
            self.assertEqual(event["bhava_mapping_version"], "v1")
        self.assertEqual(by_type["financial_gain"]["bhava_tags"], [11, 2])
        self.assertEqual(by_type["partnership_alliance"]["bhava_tags"], [11, 7, 10])
        self.assertEqual(by_type["sibling_event"]["bhava_tags"], [3, 8, 11])
        self.assertEqual(by_type["identity_name_change"]["bhava_tags"], [10, 1, 11])

    def test_living_person_without_layers(self):
        record = self.build()
        self.assertEqual(record["events"], [])
        self.assertEqual(
            record["timeline_meta"],
            {"is_deceased": False, "observed_until": SNAPSHOT, "snapshot_date": SNAPSHOT},
        )
        self.assertEqual(set(record["enrichment_status"].values()), {"not_run"})
        self.assertEqual(record["natal_categories"]["vocation"], [])
        self.assertIsNone(record["external_ids"]["wikidata_qid"])

    def test_failed_layer2_status_is_kept_and_qid_withheld(self):
        record = self.build(layer2={"person_id": "x", "status": "identity_mismatch",
                                    "wikidata_qid": "Q1", "events": []})
        self.assertEqual(record["enrichment_status"]["layer2_wikidata"], "identity_mismatch")
        self.assertIsNone(record["external_ids"]["wikidata_qid"])

    def test_orders_events_across_layers_by_midpoint(self):
        record = self.build(
            layer1=_layer([_event("marriage", "1936", "year"), _event("award_recognition", "1936-07-01", "day")]),
            layer2=_layer([_event("career_milestone", "1936-03", "month", "wikidata"),
                           _event("education_milestone", "1930", "year", "wikidata")]),
        )
        self.assertEqual(
            [(event["event_id"], event["event_type"]) for event in record["events"]],
            [("ev_001", "education_milestone"), ("ev_002", "career_milestone"),
             ("ev_003", "marriage"), ("ev_004", "award_recognition")],
        )

    def test_drops_pre_birth_events_and_clamps_birth_year_ages(self):
        record = self.build(layer1=_layer([
            _event("family_origin_event", "1910-12-31", "day"),
            _event("property_home_event", "1911", "year"),
            _event("sibling_event", "1911-01", "month"),
            _event("death_self", "1911-02-20", "day"),
            _event("mother_loss_or_crisis", "1911-02", "month"),
        ]))
        # Only dates that can still fall on or after the 21 February birth survive.
        self.assertEqual(
            [event["event_type"] for event in record["events"]],
            ["mother_loss_or_crisis", "property_home_event"],
        )
        mother, home = record["events"]
        self.assertEqual((mother["age_at_event"], mother["age_range"]), (0.0, [0.0, 0.02]))
        self.assertFalse(record["timeline_meta"]["is_deceased"])
        self.assertEqual(home["age_range"][0], 0.0)
        self.assertEqual(home["age_at_event"], 0.36)

    def test_tags_posthumous_events_once(self):
        record = self.build(
            layer1=_layer([
                _event("death_self", "1948", "year"),
                _event("award_recognition", "1948-12-30", "day"),
                _event("career_milestone", "1948", "year"),
                _event("creative_work_published", "1950", "year", qa_flags=["approximate_date"]),
            ]),
            layer2=_layer([
                _event("death_self", "1948-12-29", "day", "wikidata"),
                _event("award_recognition", "1951", "year", "wikidata", qa_flags=["posthumous"]),
            ]),
        )
        flags = {(event["event_type"], event["date"]): event["qa_flags"] for event in record["events"]}
        self.assertEqual(flags[("award_recognition", "1948-12-30")], ["posthumous"])
        self.assertEqual(flags[("career_milestone", "1948")], [])
        self.assertEqual(flags[("creative_work_published", "1950")], ["approximate_date", "posthumous"])
        self.assertEqual(flags[("award_recognition", "1951")], ["posthumous"])
        # The day-precise death absorbs the earlier layer's year-only record.
        self.assertEqual(flags[("death_self", "1948-12-29")], [])
        self.assertNotIn(("death_self", "1948"), flags)
        self.assertEqual(record["timeline_meta"]["observed_until"], "1948-12-29")

    def test_merges_the_same_event_across_layers(self):
        record = self.build(
            layer1=_layer([
                _event("marriage", "1936", "year"),
                _event("award_recognition", "1950", "year", entity_key="golden globe actor"),
            ]),
            layer2=_layer([
                _event("marriage", "1936-02-22", "day", "wikidata", entity_key="jane doe", polarity="positive"),
                _event("award_recognition", "1950", "year", "wikidata", entity_key="golden globe director"),
            ]),
            layer3=_layer([_event("death_self", "1990", "year", "wikipedia_llm"),
                           _event("death_self", "1961-12-12", "day", "wikipedia_llm")]),
        )
        kinds = [event["event_type"] for event in record["events"]]
        self.assertEqual(kinds, ["marriage", "award_recognition", "award_recognition", "death_self"])
        marriage, death = record["events"][0], record["events"][-1]
        self.assertEqual(
            (marriage["date"], marriage["sources"], marriage["entity_key"], marriage["polarity"]),
            ("1936-02-22", ["wikidata", "adb_events"], "jane doe", "positive"),
        )
        self.assertEqual({item["source"] for item in marriage["evidence"]}, set(marriage["sources"]))
        self.assertEqual((death["date"], death["qa_flags"]), ("1961-12-12", ["date_conflict"]))
        self.assertEqual([event["event_id"] for event in record["events"]],
                         ["ev_001", "ev_002", "ev_003", "ev_004"])

    def test_rejects_malformed_events(self):
        bad = [
            {**_event("marriage", "1936", "year"), "event_type": "wedding"},
            _event("marriage", "1936", "year", polarity="good"),
            _event("marriage", "1936", "day"),
            "not an event",
        ]
        for event in bad:
            with self.subTest(event=event), self.assertRaises(ValueError):
                self.build(layer1=_layer([event]))
        with self.assertRaisesRegex(ValueError, "birth.local_date"):
            self.build(cohort={"person_id": "x", "birth": {}})
        with self.assertRaisesRegex(ValueError, "expected an array for events"):
            self.build(layer1={"person_id": "x", "events": "none"})

    def test_death_ties_go_to_the_earlier_layer_and_nulls_are_empty(self):
        record = self.build(
            layer1=_layer([_event("death_self", "1948-12-29", "day", qa_flags=None, evidence=None)]),
            layer2=_layer([_event("death_self", "1948-12-20", "day", "wikidata")]),
            layer3={"person_id": "x", "status": "ok", "events": None},
        )
        self.assertEqual(record["timeline_meta"]["observed_until"], "1948-12-29")
        (adb,) = record["events"]
        self.assertEqual(adb["sources"], ["adb_events", "wikidata"])
        self.assertEqual((adb["qa_flags"], adb["evidence"]), ([], [{"source": "wikidata"}]))
        adb["bhava_tags"].append(99)
        self.assertEqual(BHAVA_TAGS["death_self"], [8, 2, 7])


class MergeEventsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cohort = self.root / "cohort.jsonl"
        self.layer1 = self.root / "layer1.jsonl"
        self.layer2 = self.root / "layer2.jsonl"
        self.output = self.root / "enriched" / "life_events_dataset.jsonl"
        _write_jsonl(self.cohort, [_cohort("a"), _cohort("b"), _cohort("c")])

    def read_output(self) -> list[dict]:
        return [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]

    def test_merges_layers_in_cohort_order(self):
        _write_jsonl(self.layer1, [
            _layer([_event("death_self", "1948-12-29", "day")], "a"),
            {"person_id": "b", "status": "missing_raw", "events": []},
            _layer([_event("marriage", "1936", "year")], "c"),
        ])
        # A limited Layer 2 run covers only the first cohort rows.
        _write_jsonl(self.layer2, [_layer([_event("marriage", "1936", "year", "wikidata")], "a")])

        counts = merge_events(self.cohort, self.output, layer1_path=self.layer1,
                              layer2_path=self.layer2, snapshot_date=SNAPSHOT)
        first, second, third = self.read_output()

        self.assertEqual([row["person_id"] for row in (first, second, third)], ["a", "b", "c"])
        self.assertEqual([event["sources"] for event in first["events"]], [["wikidata"], ["adb_events"]])
        self.assertEqual(second["enrichment_status"],
                         {"layer1_adb": "missing_raw", "layer2_wikidata": "not_run", "layer3_wiki_llm": "not_run"})
        self.assertEqual(third["events"][0]["event_id"], "ev_001")
        self.assertEqual(
            dict(counts),
            {"people": 3, "events": 3, "people_with_events": 2, "deceased": 1,
             "layer1_adb_ok": 2, "layer1_adb_missing_raw": 1,
             "layer2_wikidata_ok": 1, "layer2_wikidata_not_run": 2, "layer3_wiki_llm_not_run": 3},
        )

    def test_rejects_misaligned_layers_and_bad_arguments(self):
        _write_jsonl(self.layer1, [_layer([], "a"), _layer([], "c")])
        with self.assertRaisesRegex(ValueError, r"layer1\.jsonl:2: expected person_id b"):
            merge_events(self.cohort, self.output, layer1_path=self.layer1, snapshot_date=SNAPSHOT)
        _write_jsonl(self.layer1, [_layer([], key) for key in "abcd"])
        with self.assertRaisesRegex(ValueError, r"layer1\.jsonl:4: .*beyond the end"):
            merge_events(self.cohort, self.output, layer1_path=self.layer1, snapshot_date=SNAPSHOT)
        with self.assertRaisesRegex(ValueError, "must all differ"):
            merge_events(self.cohort, self.output, layer1_path=self.cohort, snapshot_date=SNAPSHOT)
        with self.assertRaisesRegex(ValueError, "snapshot date"):
            merge_events(self.cohort, self.output, snapshot_date="today")
        _write_jsonl(self.cohort, [_cohort("a"), _cohort("a")])
        with self.assertRaisesRegex(ValueError, r"cohort\.jsonl:2: duplicate cohort person_id a"):
            merge_events(self.cohort, self.output, snapshot_date=SNAPSHOT)
        self.assertFalse(self.output.exists())

    def test_dedupes_same_qid_birth_year_and_gender_preferring_rodden_rating(self):
        # First duplicate has lower rating A (and more events + deceased),
        # middle record is another person, last duplicate has AA rating.
        _write_jsonl(self.cohort, [
            _cohort("dup_a", "1939-09-26", rodden_rating="A", name="Accardo, Salvatore"),
            _cohort("other", "1940-01-01", rodden_rating="AA", name="Other, Person"),
            _cohort("dup_aa", "1939-09-26", rodden_rating="AA", name="Salvatore, Accardo"),
            _cohort("dup_b", "1939-09-26", rodden_rating="B", name="Accardo, S."),
        ])
        _write_jsonl(self.layer1, [
            _layer([_event("marriage", "1970", "year"), _event("death_self", "2020-01-01", "day")], "dup_a"),
            _layer([], "other"),
            _layer([_event("career_milestone", "1960", "year")], "dup_aa"),
            _layer([_event("award_recognition", "1980", "year"), _event("marriage", "1981", "year")], "dup_b"),
        ])
        _write_jsonl(self.layer2, [
            _layer([], "dup_a", wikidata_qid="Q555"),
            _layer([], "other", wikidata_qid="Q999"),
            _layer([], "dup_aa", wikidata_qid="Q555"),
            _layer([], "dup_b", wikidata_qid="Q555"),
        ])

        counts = merge_events(
            self.cohort, self.output, layer1_path=self.layer1, layer2_path=self.layer2, snapshot_date=SNAPSHOT
        )
        rows = self.read_output()
        # Original cohort order is preserved for retained records (other before dup_aa).
        self.assertEqual([row["person_id"] for row in rows], ["other", "dup_aa"])
        self.assertEqual(
            dict(counts),
            {
                "people": 2,
                "events": 1,
                "people_with_events": 1,
                "deceased": 0,
                "duplicate_wikidata_qid": 2,
                "layer1_adb_ok": 2,
                "layer2_wikidata_ok": 2,
                "layer3_wiki_llm_not_run": 2,
            },
        )

    def test_dedupe_tie_breaks_by_events_then_natal_categories_then_order(self):
        # Group 1 (Q10): same AA rating -> more events wins (g1_richer at index 1).
        # Group 2 (Q20): same AA rating & 1 event -> more natal category items wins (g2_cats at index 3).
        # Group 3 (Q30): full tie -> earlier cohort order wins (g3_first at index 4).
        _write_jsonl(self.cohort, [
            _cohort("g1_fewer", "1930-05-01", rodden_rating="AA"),
            _cohort("g1_richer", "1930-05-01", rodden_rating="AA"),
            _cohort("g2_nocats", "1945-03-10", rodden_rating="AA"),
            _cohort("g2_cats", "1945-03-10", rodden_rating="AA"),
            _cohort("g3_first", "1955-07-04", rodden_rating="A"),
            _cohort("g3_second", "1955-07-04", rodden_rating="A"),
        ])
        _write_jsonl(self.layer1, [
            _layer([_event("marriage", "1955", "year")], "g1_fewer",
                   natal_categories={"vocation": ["Actor", "Director", "Writer"], "personal": []}),
            _layer([_event("marriage", "1955", "year"), _event("career_milestone", "1960", "year")], "g1_richer"),
            _layer([_event("marriage", "1970", "year")], "g2_nocats",
                   natal_categories={"vocation": ["Singer"], "personal": []}),
            _layer([_event("marriage", "1970", "year")], "g2_cats",
                   natal_categories={"vocation": ["Singer"], "personal": ["Tall", "Left-handed"]}),
            _layer([_event("career_milestone", "1980", "year")], "g3_first",
                   natal_categories={"vocation": ["Author"]}),
            _layer([_event("award_recognition", "1985", "year")], "g3_second",
                   natal_categories={"personal": ["Married"]}),
        ])
        _write_jsonl(self.layer2, [
            _layer([], "g1_fewer", wikidata_qid="Q10"),
            _layer([], "g1_richer", wikidata_qid="Q10"),
            _layer([], "g2_nocats", wikidata_qid="Q20"),
            _layer([], "g2_cats", wikidata_qid="Q20"),
            _layer([], "g3_first", wikidata_qid="Q30"),
            _layer([], "g3_second", wikidata_qid="Q30"),
        ])

        counts = merge_events(
            self.cohort, self.output, layer1_path=self.layer1, layer2_path=self.layer2, snapshot_date=SNAPSHOT
        )
        rows = self.read_output()
        self.assertEqual([row["person_id"] for row in rows], ["g1_richer", "g2_cats", "g3_first"])
        self.assertEqual(counts["duplicate_wikidata_qid"], 3)
        self.assertEqual(counts["people"], 3)
        self.assertEqual(counts["events"], 4)

    def test_preserves_people_with_same_qid_when_birth_year_or_gender_differs(self):
        # Arthur Newman (1924-01-29) and Paul Newman (1925-01-26) both resolved to Q41871;
        # also guard same QID and birth year with different gender.
        _write_jsonl(self.cohort, [
            _cohort("newman_arthur", "1924-01-29", gender="M", name="Newman, Arthur"),
            _cohort("newman_paul", "1925-01-26", gender="M", name="Newman, Paul"),
            _cohort("same_yr_m", "1960-06-15", gender="M", name="Twin, Male"),
            _cohort("same_yr_f", "1960-06-15", gender="F", name="Twin, Female"),
        ])
        _write_jsonl(self.layer2, [
            _layer([], "newman_arthur", wikidata_qid="Q41871"),
            _layer([], "newman_paul", wikidata_qid="Q41871"),
            _layer([], "same_yr_m", wikidata_qid="Q777"),
            _layer([], "same_yr_f", wikidata_qid="Q777"),
        ])

        counts = merge_events(self.cohort, self.output, layer2_path=self.layer2, snapshot_date=SNAPSHOT)
        rows = self.read_output()
        self.assertEqual(
            [row["person_id"] for row in rows],
            ["newman_arthur", "newman_paul", "same_yr_m", "same_yr_f"],
        )
        self.assertEqual(counts["people"], 4)
        self.assertEqual(counts["duplicate_wikidata_qid"], 0)
        self.assertNotIn("duplicate_wikidata_qid", counts)

    def test_never_collapses_null_or_unverified_wikidata_qid(self):
        _write_jsonl(self.cohort, [
            _cohort("null_1", "1950-01-01", gender="M"),
            _cohort("null_2", "1950-01-01", gender="M"),
            _cohort("mismatch_1", "1950-01-01", gender="M"),
        ])
        _write_jsonl(self.layer2, [
            _layer([], "null_1", wikidata_qid=None),
            {"person_id": "null_2", "status": "not_found", "wikidata_qid": None, "events": []},
            {"person_id": "mismatch_1", "status": "identity_mismatch", "wikidata_qid": "Q888", "events": []},
        ])

        counts = merge_events(self.cohort, self.output, layer2_path=self.layer2, snapshot_date=SNAPSHOT)
        rows = self.read_output()
        self.assertEqual([row["person_id"] for row in rows], ["null_1", "null_2", "mismatch_1"])
        self.assertEqual(counts["people"], 3)
        self.assertEqual(counts["duplicate_wikidata_qid"], 0)
        self.assertEqual(counts["layer2_wikidata_identity_mismatch"], 1)

    def test_writes_qa_report_and_parquet(self):
        _write_jsonl(self.cohort, [
            _cohort("keep", rodden_rating="AA"), _cohort("dupe", rodden_rating="A"), _cohort("solo"),
        ])
        _write_jsonl(self.layer1, [
            _layer([_event("marriage", "1936", "year")], "keep"), _layer([], "dupe"), _layer([], "solo"),
        ])
        _write_jsonl(self.layer2, [
            _layer([_event("marriage", "1936-02-22", "day", "wikidata", polarity="positive")],
                   "keep", wikidata_qid="Q1"),
            _layer([], "dupe", wikidata_qid="Q1"),
            {"person_id": "solo", "status": "identity_mismatch", "wikidata_qid": "Q2", "events": []},
        ])
        rejected, report_path = self.root / "cohort_rejected.jsonl", self.root / "qa_report.json"
        _write_jsonl(rejected, [{"person_id": "x", "reject_reason": "non_human"}])
        parquet = self.root / "events.parquet"
        with_parquet = importlib.util.find_spec("pyarrow") is not None

        counts = merge_events(
            self.cohort, self.output, layer1_path=self.layer1, layer2_path=self.layer2,
            snapshot_date=SNAPSHOT, qa_report_path=report_path, cohort_rejected_path=rejected,
            parquet_path=parquet if with_parquet else None,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(counts["merged_events"], 1)
        self.assertEqual(
            report["cohort"],
            {"input": 4, "filtered": 3, "rejected": {"non_human": 1},
             "duplicate_persons_merged": 1, "output": 2},
        )
        self.assertEqual(report["duplicate_persons"],
                         [{"wikidata_qid": "Q1", "kept": "keep", "dropped": ["dupe"]}])
        self.assertEqual(report["events"]["total"], 1)
        self.assertEqual(report["events"]["by_source"], {"adb_events": 1, "wikidata": 1})
        self.assertEqual(
            report["events"]["dedupe"],
            {"input_events": 2, "merged_events": 1, "merge_rate_pct": 50.0, "polarity_conflicts": 1},
        )
        self.assertEqual(report["anomalies"]["wikidata_birth_year_mismatches"], 1)
        if with_parquet:
            self.assertEqual(counts["parquet_rows"], 1)
            self.assertTrue(parquet.exists())
        with self.assertRaisesRegex(ValueError, "must all differ"):
            merge_events(self.cohort, self.output, qa_report_path=self.output)

    def test_qa_dedupe_counts_exclude_dropped_duplicate_people(self):
        _write_jsonl(self.cohort, [_cohort("keep", rodden_rating="AA"), _cohort("dupe", rodden_rating="A")])
        _write_jsonl(self.layer1, [
            _layer([_event("marriage", "1936", "year")], "keep"),
            _layer([_event("death_self", "1990", "year")], "dupe"),
        ])
        _write_jsonl(self.layer2, [
            _layer([_event("marriage", "1936-02-22", "day", "wikidata")], "keep", wikidata_qid="Q1"),
            _layer([_event("death_self", "1990-01-01", "day", "wikidata")], "dupe", wikidata_qid="Q1"),
        ])
        report_path = self.root / "qa_report.json"
        merge_events(self.cohort, self.output, layer1_path=self.layer1, layer2_path=self.layer2,
                     snapshot_date=SNAPSHOT, qa_report_path=report_path)
        events = json.loads(report_path.read_text(encoding="utf-8"))["events"]
        self.assertEqual((events["dedupe"]["input_events"], events["dedupe"]["merged_events"]), (2, 1))
        self.assertEqual(events["dedupe"]["input_events"] - events["dedupe"]["merged_events"], events["total"])


if __name__ == "__main__":
    unittest.main()
