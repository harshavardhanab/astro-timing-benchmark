import copy
import unittest
from collections import Counter

from astrosoft_dataset.enrichment.event_dedupe import dedupe_events
from astrosoft_dataset.enrichment.merge_events import date_interval


def _event(text, precision="day", event_type="marriage", *, key=None, sources=("wikidata",),
           polarity="positive", summary=None, **extra):
    return {
        "event_type": event_type,
        "date": text,
        "date_precision": precision,
        "polarity": polarity,
        "summary": summary or f"{event_type} {text}",
        "entity_key": key,
        "sources": list(sources),
        "confidence": 1.0,
        "evidence": [{"source": source, "quote": text} for source in sources],
        "qa_flags": [],
        "_interval": date_interval(text, precision),
        **extra,
    }


class DedupeEventsTests(unittest.TestCase):
    def test_no_events(self):
        output, stats = dedupe_events([])
        self.assertEqual(output, [])
        self.assertEqual(dict(stats), {"merged_events": 0, "polarity_conflicts": 0, "date_conflicts": 0})

    def test_unrelated_events_untouched_in_input_order(self):
        events = [_event("1936-02-10", event_type="marriage"), _event("1950-05-01", event_type="award_recognition")]
        output, stats = dedupe_events(events)
        self.assertEqual(len(output), 2)
        self.assertIs(output[0], events[0])
        self.assertIs(output[1], events[1])
        self.assertEqual(stats["merged_events"], 0)

    def test_input_not_mutated(self):
        events = [
            _event("1936-02-10", key="jane doe", sources=("wikidata",)),
            _event("1936-02", "month", sources=("wikipedia_llm",)),
            _event("1931-03-01", event_type="death_self"),
            _event("1936-03-01", event_type="death_self"),
        ]
        before = copy.deepcopy(events)
        dedupe_events(events)
        self.assertEqual(events, before)

    def test_day_vs_day_within_seven_days_merges(self):
        output, stats = dedupe_events([_event("1936-02-01", sources=("adb_events",)),
                                       _event("1936-02-08", sources=("wikidata",))])
        self.assertEqual(len(output), 1)
        self.assertEqual(stats["merged_events"], 1)

    def test_day_vs_day_eight_days_apart_does_not_merge(self):
        output, stats = dedupe_events([_event("1936-02-01", sources=("adb_events",)),
                                       _event("1936-02-09", sources=("wikidata",))])
        self.assertEqual(len(output), 2)
        self.assertEqual(stats["merged_events"], 0)

    def test_different_family_never_merges_on_same_day(self):
        events = [_event("1936-02-10", event_type="marriage"),
                  _event("1936-02-10", event_type="divorce_separation")]
        output, stats = dedupe_events(events)
        self.assertEqual(len(output), 2)
        self.assertEqual(stats["merged_events"], 0)

    def test_no_chaining(self):
        events = [_event("1936-02-01", sources=("adb_events",)),
                  _event("1936-02-07", sources=("wikidata",)),
                  _event("1936-02-13", sources=("wikipedia_llm",))]
        output, stats = dedupe_events(events)
        self.assertEqual([e["date"] for e in output], ["1936-02-01", "1936-02-13"])
        self.assertEqual(stats["merged_events"], 1)

    def test_month_vs_day_same_month_merges_day_wins(self):
        output, _ = dedupe_events([_event("1936-02", "month", summary="month", sources=("adb_events",)),
                                   _event("1936-02-10", summary="day", sources=("wikidata",))])
        self.assertEqual(len(output), 1)
        self.assertEqual(output[0]["date"], "1936-02-10")
        self.assertEqual(output[0]["summary"], "day")

    def test_month_vs_day_different_months_do_not_merge(self):
        output, _ = dedupe_events([_event("1936-02", "month"), _event("1936-03-05")])
        self.assertEqual(len(output), 2)

    def test_month_vs_month_same_month_merges(self):
        output, _ = dedupe_events([_event("1936-02", "month", sources=("adb_events",)),
                                   _event("1936-02", "month", sources=("wikidata",))])
        self.assertEqual(len(output), 1)

    def test_conflicting_keys_block_same_day_merge(self):
        events = [_event("1950-03-26", event_type="award_recognition", key="golden globe actor"),
                  _event("1950-03-26", event_type="award_recognition", key="golden globe director")]
        output, stats = dedupe_events(events)
        self.assertEqual(len(output), 2)
        self.assertEqual(stats["merged_events"], 0)

    def test_matching_keys_merge_same_day(self):
        events = [_event("1950-03-26", event_type="award_recognition", key="nobel literature"),
                  _event("1950-03-26", event_type="award_recognition", key="nobel")]
        output, _ = dedupe_events(events)
        self.assertEqual(len(output), 1)

    def test_same_source_same_day_null_keys_not_merged(self):
        events = [_event("1950-03-26", event_type="award_recognition"),
                  _event("1950-03-26", event_type="award_recognition")]
        output, stats = dedupe_events(events)
        self.assertEqual(len(output), 2)
        self.assertEqual(stats["merged_events"], 0)

    def test_same_source_same_day_matching_keys_merged(self):
        events = [_event("1950-03-26", event_type="award_recognition", key="nobel literature"),
                  _event("1950-03-26", event_type="award_recognition", key="nobel")]
        output, stats = dedupe_events(events)
        self.assertEqual(len(output), 1)
        self.assertEqual(stats["merged_events"], 1)

    def test_same_source_same_day_one_null_key_not_merged(self):
        events = [_event("1950-03-26", event_type="award_recognition", key="jane doe"),
                  _event("1950-03-26", event_type="award_recognition", key=None)]
        output, stats = dedupe_events(events)
        self.assertEqual(len(output), 2)
        self.assertEqual(stats["merged_events"], 0)

    def test_same_source_cannot_join_cluster_already_holding_it(self):
        events = [_event("1950-03-26", event_type="award_recognition", sources=("adb_events",)),
                  _event("1950-03-26", event_type="award_recognition", sources=("wikidata",)),
                  _event("1950-03-26", event_type="award_recognition", sources=("adb_events",))]
        output, stats = dedupe_events(events)
        self.assertEqual(len(output), 2)
        self.assertEqual(stats["merged_events"], 1)

    def test_death_self_same_source_still_collapses(self):
        events = [_event("1936-02-10", event_type="death_self", sources=("adb_events",)),
                  _event("1936-02-12", event_type="death_self", sources=("adb_events",))]
        output, stats = dedupe_events(events)
        self.assertEqual(len(output), 1)
        self.assertEqual(stats["merged_events"], 1)

    def test_unmapped_same_day_different_sources_not_merged(self):
        events = [_event("1936-02-10", event_type="unmapped", sources=("adb_events",)),
                  _event("1936-02-10", event_type="unmapped", sources=("wikidata",))]
        output, stats = dedupe_events(events)
        self.assertEqual(len(output), 2)
        self.assertEqual(stats["merged_events"], 0)

    def test_year_vs_day_null_key_alone_merges(self):
        events = [_event("1936", "year", event_type="award_recognition", sources=("adb_events",)),
                  _event("1936-02-10", event_type="award_recognition", sources=("wikidata",))]
        output, stats = dedupe_events(events)
        self.assertEqual(len(output), 1)
        self.assertEqual(output[0]["date"], "1936-02-10")
        self.assertEqual(stats["merged_events"], 1)

    def test_year_vs_day_null_key_crowded_year_does_not_merge(self):
        events = [_event("1936", "year", event_type="award_recognition"),
                  _event("1936-02-10", event_type="award_recognition"),
                  _event("1936-09-01", event_type="award_recognition")]
        output, stats = dedupe_events(events)
        self.assertEqual(len(output), 3)
        self.assertEqual(stats["merged_events"], 0)

    def test_year_vs_day_matching_keys_merge_when_crowded(self):
        events = [_event("1936", "year", event_type="award_recognition", key="nobel"),
                  _event("1936-02-10", event_type="award_recognition", key="nobel literature"),
                  _event("1936-09-01", event_type="award_recognition", key="something else")]
        output, _ = dedupe_events(events)
        self.assertEqual(len(output), 2)
        self.assertEqual(output[0]["date"], "1936-02-10")
        self.assertEqual(output[1]["date"], "1936-09-01")

    def test_year_vs_year_alone_merges(self):
        output, _ = dedupe_events([_event("1936", "year", event_type="award_recognition", sources=("adb_events",)),
                                   _event("1936", "year", event_type="award_recognition", sources=("wikidata",))])
        self.assertEqual(len(output), 1)

    def test_year_vs_year_different_years_do_not_merge(self):
        output, _ = dedupe_events([_event("1936", "year", event_type="award_recognition"),
                                   _event("1937", "year", event_type="award_recognition")])
        self.assertEqual(len(output), 2)

    def test_death_three_sources_collapse_to_day(self):
        events = [_event("1936-02", "month", event_type="death_self", sources=("adb_events",)),
                  _event("1936", "year", event_type="death_self", sources=("wikipedia_llm",)),
                  _event("1936-02-10", event_type="death_self", sources=("wikidata",))]
        output, stats = dedupe_events(events)
        self.assertEqual(len(output), 1)
        self.assertEqual(output[0]["date"], "1936-02-10")
        self.assertNotIn("date_conflict", output[0]["qa_flags"])
        self.assertEqual(stats["date_conflicts"], 0)

    def test_deaths_five_years_apart_flagged(self):
        events = [_event("1931-03-01", event_type="death_self"),
                  _event("1936-03-01", event_type="death_self")]
        output, stats = dedupe_events(events)
        self.assertEqual(len(output), 1)
        self.assertIn("date_conflict", output[0]["qa_flags"])
        self.assertEqual(stats["date_conflicts"], 1)

    def test_deaths_in_adjacent_years_not_flagged(self):
        events = [_event("1961-12-30", event_type="death_self"),
                  _event("1962", "year", event_type="death_self")]
        output, stats = dedupe_events(events)
        self.assertEqual(len(output), 1)
        self.assertNotIn("date_conflict", output[0]["qa_flags"])
        self.assertEqual(stats["date_conflicts"], 0)

    def test_health_winner_is_most_specific_type(self):
        events = [_event("1936-02-10", event_type="health_illness", sources=("adb_events",)),
                  _event("1936-02-10", event_type="accident_surgery_trauma", sources=("wikidata",))]
        output, _ = dedupe_events(events)
        self.assertEqual(output[0]["event_type"], "accident_surgery_trauma")

    def test_legal_winner_is_most_specific_type(self):
        events = [_event("1936-02-10", event_type="litigation_dispute", sources=("adb_events",)),
                  _event("1936-02-10", event_type="imprisonment_exile", sources=("wikidata",))]
        output, _ = dedupe_events(events)
        self.assertEqual(output[0]["event_type"], "imprisonment_exile")

    def test_finance_winner_is_most_specific_type(self):
        events = [_event("1936-02-10", event_type="financial_gain", sources=("adb_events",)),
                  _event("1936-02-10", event_type="inheritance_legacy", sources=("wikidata",))]
        output, _ = dedupe_events(events)
        self.assertEqual(output[0]["event_type"], "inheritance_legacy")

    def test_structured_source_breaks_tie(self):
        events = [_event("1936-02-10", sources=("wikipedia_llm",), summary="llm"),
                  _event("1936-02-10", sources=("wikidata",), summary="wd")]
        output, _ = dedupe_events(events)
        self.assertEqual(output[0]["summary"], "wd")

    def test_sources_evidence_qa_flags_confidence_and_key_merge(self):
        events = [
            _event("1936-02-10", sources=("wikipedia_llm",), confidence=0.4, qa_flags=["a"], key=None),
            _event("1936-02-10", sources=("wikidata",), confidence=0.9, qa_flags=["b", "a"], key=None),
            _event("1936-02-10", sources=("adb_events",), confidence=None, qa_flags=["c"], key="jane doe"),
        ]
        output, _ = dedupe_events(events)
        self.assertEqual(len(output), 1)
        merged = output[0]
        self.assertEqual(merged["sources"], ["wikidata", "wikipedia_llm", "adb_events"])
        self.assertEqual(len(merged["evidence"]), 3)
        self.assertEqual(merged["qa_flags"], ["b", "a", "c"])
        self.assertEqual(merged["confidence"], 0.9)
        self.assertEqual(merged["entity_key"], "jane doe")
        self.assertEqual(merged["_interval"], events[1]["_interval"])
        for source in merged["sources"]:
            self.assertTrue(any(ev["source"] == source for ev in merged["evidence"]))

    def test_confidence_none_when_no_numeric(self):
        events = [_event("1936-02-10", confidence=None, sources=("adb_events",)),
                  _event("1936-02-10", confidence=None, sources=("wikidata",))]
        output, stats = dedupe_events(events)
        self.assertEqual(stats["merged_events"], 1)
        self.assertIsNone(output[0]["confidence"])

    def test_polarity_never_blocks_and_counts_conflicts(self):
        events = [_event("1936-02-10", polarity="positive", sources=("adb_events",)),
                  _event("1936-02-10", polarity="negative", sources=("wikidata",))]
        output, stats = dedupe_events(events)
        self.assertEqual(len(output), 1)
        self.assertEqual(stats["polarity_conflicts"], 1)

    def test_equal_polarity_counts_zero(self):
        events = [_event("1936-02-10", polarity="negative", sources=("adb_events",)),
                  _event("1936-02-10", polarity="negative", sources=("wikidata",))]
        _, stats = dedupe_events(events)
        self.assertEqual(stats["polarity_conflicts"], 0)

    def test_merged_events_equals_input_minus_output_in_mixed_example(self):
        events = [
            _event("1936-02-10", key="jane doe"),
            _event("1936-02-11", sources=("wikipedia_llm",)),
            _event("1950-01-01", event_type="award_recognition", key="nobel"),
            _event("1950-01-01", event_type="award_recognition", key="nobel literature"),
            _event("1960", "year", event_type="award_recognition", key="emmy"),
            _event("1970-07-04", event_type="death_self"),
            _event("1970", "year", event_type="death_self"),
        ]
        output, stats = dedupe_events(events)
        self.assertEqual(stats["merged_events"], len(events) - len(output))
        self.assertEqual(len(output), 4)
        self.assertEqual(stats["merged_events"], 3)

    def test_missing_or_none_collections_do_not_raise(self):
        first = _event("1936-02-10")
        del first["sources"]
        first["evidence"] = None
        first["qa_flags"] = None
        second = _event("1936-02-10", sources=())
        second["sources"] = None
        second["qa_flags"] = None
        output, stats = dedupe_events([first, second])
        self.assertEqual(len(output), 1)
        self.assertEqual(output[0]["sources"], [])
        self.assertEqual(output[0]["evidence"], [])
        self.assertEqual(output[0]["qa_flags"], [])
        self.assertEqual(stats["merged_events"], 1)

    def test_winner_keeps_only_its_own_date_flags(self):
        events = [
            _event("1985-06-14", sources=("adb_events",), confidence=0.95, qa_flags=["julian_calendar"]),
            _event("1985", "year", sources=("wikipedia_llm",), confidence=0.55,
                   qa_flags=["low_confidence", "approximate_date", "computed_date", "posthumous"]),
        ]
        (merged,), _ = dedupe_events(events)
        self.assertEqual(merged["date"], "1985-06-14")
        self.assertEqual(merged["confidence"], 0.95)
        self.assertEqual(merged["qa_flags"], ["julian_calendar", "posthumous"])

    def test_winner_date_flags_and_low_confidence_survive_when_they_still_apply(self):
        events = [
            _event("1985-06-14", sources=("wikipedia_llm",), confidence=0.5,
                   qa_flags=["approximate_date", "low_confidence"]),
            _event("1985", "year", sources=("adb_events",), confidence=None, qa_flags=["computed_date"]),
        ]
        (merged,), _ = dedupe_events(events)
        self.assertEqual(merged["qa_flags"], ["approximate_date", "low_confidence"])

    def test_year_event_merges_when_all_three_layers_report_it(self):
        events = [
            _event("1936", "year", sources=("adb_events",)),
            _event("1936-02-22", sources=("wikidata",), key="jane doe"),
            _event("1936-02", "month", sources=("wikipedia_llm",), key="Jane Doe"),
        ]
        (merged,), stats = dedupe_events(events)
        self.assertEqual(merged["date"], "1936-02-22")
        self.assertEqual(merged["sources"], ["wikidata", "adb_events", "wikipedia_llm"])
        self.assertEqual(stats["merged_events"], 2)

    def test_year_event_stays_apart_when_one_source_lists_two_that_year(self):
        events = [
            _event("1936", "year", "award_recognition", sources=("adb_events",)),
            _event("1936-02-22", event_type="award_recognition", sources=("wikidata",), key="nobel"),
            _event("1936-11-03", event_type="award_recognition", sources=("wikidata",), key="pulitzer"),
        ]
        output, stats = dedupe_events(events)
        self.assertEqual(len(output), 3)
        self.assertEqual(stats["merged_events"], 0)


if __name__ == "__main__":
    unittest.main()
