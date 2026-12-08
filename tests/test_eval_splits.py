import random
import unittest
from collections import Counter

from astrosoft_dataset.eval import splits


def make_event(**over):
    event = {
        "event_id": "ev_001",
        "event_type": "marriage",
        "date": "2000-01-01",
        "age_at_event": 30.0,
        "confidence": 0.9,
        "qa_flags": [],
    }
    event.update(over)
    return event


def make_record(pid="p1", year=1950, day="01-01", rating="AA", gender="M",
                events=None, layer3="ok", wiki=None):
    return {
        "person_id": pid,
        "name": "Secret Name",
        "adb_url": "http://x",
        "gender": gender,
        "rodden_rating": rating,
        "birth": {
            "utc_iso": f"{year}-{day}T08:00:00Z",
            "place_text": "Somewhere",
            "lat": 10.0,
            "lon": 20.0,
        },
        "external_ids": {"wikipedia_url": wiki},
        "enrichment_status": {"layer3_wiki_llm": layer3},
        "events": [make_event()] if events is None else events,
    }


def cohort(n, seed=1):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        out.append(
            make_record(
                pid=f"adb_{i:06d}",
                year=rng.randint(1900, 1990),
                day=f"{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                rating=rng.choice(["AA", "A"]),
                gender=rng.choice(["M", "F"]),
                layer3=rng.choice(["ok", "skipped"]),
                wiki=rng.choice([None, "http://w"]),
                events=[make_event() for _ in range(rng.randint(1, 8))],
            )
        )
    return out


class EligibilityTest(unittest.TestCase):
    def test_person_rules(self):
        self.assertTrue(splits.is_eligible_person(make_record()))
        self.assertFalse(splits.is_eligible_person(make_record(rating="B")))
        self.assertFalse(splits.is_eligible_person(make_record(gender=None)))
        bad = make_record()
        bad["birth"]["utc_iso"] = None
        self.assertFalse(splits.is_eligible_person(bad))
        bad = make_record()
        bad["birth"]["lat"] = float("nan")
        self.assertFalse(splits.is_eligible_person(bad))
        bad = make_record()
        bad["birth"]["lon"] = None
        self.assertFalse(splits.is_eligible_person(bad))

    def kept(self, **kw):
        return splits.eligible_events({"events": [make_event(**kw)]})

    def test_event_rules(self):
        self.assertEqual(len(self.kept()), 1)
        self.assertEqual(self.kept(event_type="unmapped"), [])
        self.assertEqual(self.kept(qa_flags=["posthumous"]), [])
        self.assertEqual(self.kept(qa_flags=["julian_calendar"]), [])
        self.assertEqual(self.kept(qa_flags=["approximate_date"]), [])
        self.assertEqual(self.kept(confidence=None), [])
        self.assertEqual(self.kept(confidence=0.69), [])
        self.assertEqual(len(self.kept(confidence=0.70)), 1)
        self.assertEqual(self.kept(age_at_event=None), [])
        self.assertEqual(self.kept(age_at_event=-0.5), [])
        self.assertEqual(self.kept(date=None), [])
        self.assertEqual(len(self.kept(age_at_event=0)), 1)

    def test_optional_flags(self):
        rec = {"events": [make_event(qa_flags=["julian_calendar"]),
                          make_event(qa_flags=["computed_date"])]}
        self.assertEqual(len(splits.eligible_events(rec)), 1)
        self.assertEqual(len(splits.eligible_events(rec, include_julian=True)), 2)
        self.assertEqual(
            len(splits.eligible_events(rec, include_julian=True, exclude_computed_dates=True)),
            1,
        )

    def test_min_one_event(self):
        recs = [make_record("a"), make_record("b", events=[make_event(confidence=0.1)])]
        rows = splits.build_splits(recs)
        self.assertEqual([r["person_id"] for r in rows], ["a"])


class SplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = cohort(4000)
        cls.rows = splits.build_splits(cls.records)

    def test_no_overlap_and_all_assigned(self):
        ids = [r["person_id"] for r in self.rows]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 4000)
        self.assertTrue(all(r["split"] in splits.SPLITS for r in self.rows))

    def test_order_independent_and_repeatable(self):
        shuffled = list(self.records)
        random.Random(9).shuffle(shuffled)
        self.assertEqual(splits.build_splits(shuffled), self.rows)
        self.assertEqual(splits.build_splits(self.records), self.rows)

    def test_proportions_overall_and_layer3(self):
        for subset in (self.rows, [r for r in self.rows if r["has_layer3"]]):
            counts = Counter(r["split"] for r in subset)
            n = len(subset)
            self.assertAlmostEqual(counts["train"] / n, 0.70, delta=0.03)
            self.assertAlmostEqual(counts["dev"] / n, 0.15, delta=0.03)
            self.assertAlmostEqual(counts["test"] / n, 0.15, delta=0.03)

    def test_partners(self):
        by_id = {r["person_id"]: r for r in self.rows}
        birth = {r["person_id"]: r["birth"]["utc_iso"][:10] for r in self.records}
        for row in self.rows:
            partner_id = row["shuffled_partner_id"]
            self.assertIsNotNone(partner_id)
            partner = by_id[partner_id]
            self.assertNotEqual(partner_id, row["person_id"])
            self.assertEqual(partner["split"], row["split"])
            self.assertEqual(partner["gender"], row["gender"])
            self.assertEqual(partner["rodden_rating"], row["rodden_rating"])
            self.assertNotEqual(birth[partner_id], birth[row["person_id"]])
            self.assertLessEqual(abs(partner["birth_year"] - row["birth_year"]), 5)

    def test_unpaired(self):
        rows = splits.build_splits([make_record("solo")])
        self.assertIsNone(rows[0]["shuffled_partner_id"])
        self.assertEqual(splits.summarize(rows)["unpaired"], 1)

    def test_same_birth_date_never_paired(self):
        recs = [make_record("a"), make_record("b")]  # identical birth dates
        rows = splits.build_splits(recs)
        self.assertTrue(all(r["shuffled_partner_id"] is None for r in rows))

    def test_no_pii(self):
        allowed = {
            "person_id", "split", "rodden_rating", "gender", "birth_year", "birth_decade",
            "event_count", "event_count_bucket", "is_low_fame", "has_layer3",
            "shuffled_partner_id",
        }
        for row in self.rows:
            self.assertEqual(set(row), allowed)

    def test_summary(self):
        summary = splits.summarize(self.rows)
        self.assertEqual(sum(summary["per_split"].values()), 4000)
        self.assertEqual(summary["unpaired"], 0)


if __name__ == "__main__":
    unittest.main()
