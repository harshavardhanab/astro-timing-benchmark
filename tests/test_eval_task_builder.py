import json
import random
import tempfile
import unittest
from collections import Counter
from datetime import date
from pathlib import Path

from astrosoft_dataset.eval import task_builder as tb
from astrosoft_dataset.eval.domains import EVENT_TYPE_TO_DOMAIN, TASK_B_TARGET_TYPES

YEAR = 365.2425
NAME = "Zaphod Beeblebrox"
PLACE = "Betelgeuse Prime"
BIRTH = date(1950, 3, 10)
OBS = "2026-12-08"


def make_event(event_id, event_type, day, precision="day", polarity="positive",
               confidence=0.9, qa_flags=None, birth=BIRTH):
    if precision == "year":
        text = day[:4]
    elif precision == "month":
        text = day[:7]
    else:
        text = day
    d = date.fromisoformat(day)
    return {
        "event_id": event_id,
        "event_type": event_type,
        "date": text,
        "date_precision": precision,
        "age_at_event": round((d - birth).days / YEAR, 2),
        "age_range": None,
        "polarity": polarity,
        "summary": f"{NAME} did something in {PLACE}",
        "confidence": confidence,
        "qa_flags": qa_flags or [],
        "evidence": [{"source": "x", "raw_text": f"{NAME} {PLACE}"}],
    }


def make_record(pid="p1", events=(), birth=BIRTH, obs=OBS, deceased=False):
    return {
        "person_id": pid,
        "name": NAME,
        "adb_url": "http://example.invalid/x",
        "gender": "M",
        "rodden_rating": "AA",
        "birth": {
            "utc_iso": f"{birth.isoformat()}T08:00:00Z",
            "local_date": birth.isoformat(),
            "place_text": PLACE,
            "lat": 10.0,
            "lon": 20.0,
        },
        "external_ids": {"wikipedia_url": "http://wiki.invalid/x"},
        "timeline_meta": {"is_deceased": deceased, "observed_until": obs,
                          "snapshot_date": "2026-12-08"},
        "enrichment_status": {"layer3_wiki_llm": "ok"},
        "events": list(events),
    }


def make_split(pid="p1", split="train", partner="p2"):
    return {
        "person_id": pid, "split": split, "rodden_rating": "AA", "gender": "M",
        "birth_year": 1950, "is_low_fame": False, "has_layer3": True,
        "shuffled_partner_id": partner,
    }


def to_date(text):
    return date.fromisoformat(text)


def same_season(a, b):
    """Same month/day, allowing Feb 29 -> Feb 28; and a whole-year, non-zero shift."""
    a, b = to_date(a), to_date(b)
    ok = (a.month, a.day) == (b.month, b.day) or {(a.month, a.day), (b.month, b.day)} == {
        (2, 28), (2, 29)}
    return ok and a.year != b.year


def years_between(a, b):
    return abs((to_date(a) - to_date(b)).days) / YEAR


def synthetic_cohort(n=2000, seed=7):
    rng = random.Random(seed)
    types = list(TASK_B_TARGET_TYPES[:-1]) + ["marriage", "child_birth"]
    precisions = ["day", "month", "year"]
    people = []
    for i in range(n):
        birth = date(1900 + i % 90, 1 + i % 12, 1 + i % 27)
        events = []
        ages = sorted(rng.uniform(18, 60) for _ in range(rng.randint(2, 6)))
        for j, age in enumerate(ages):
            when = date.fromordinal(birth.toordinal() + int(age * YEAR))
            events.append(make_event(
                f"ev_{j + 1:03d}", rng.choice(types), when.isoformat(),
                rng.choice(precisions), rng.choice(["positive", "negative"]),
                birth=birth))
        obs = date.fromordinal(birth.toordinal() + int(90 * YEAR))
        obs = min(obs, date(2026, 12, 8)).isoformat()
        pid = f"p{i:05d}"
        people.append((make_record(pid, events, birth, obs), make_split(pid, partner="q")))
    return people


COHORT = None


def cohort():
    global COHORT
    if COHORT is None:
        COHORT = synthetic_cohort()
    return COHORT


class WindowTests(unittest.TestCase):
    def window(self, day, precision, birth=BIRTH, obs=OBS):
        return tb.event_window(make_event("e", "marriage", day, precision, birth=birth), birth, obs)

    def test_year(self):
        w = self.window("1980-05-05", "year")
        self.assertEqual((w["start_date"], w["end_date"], w["midpoint"]),
                         ("1980-01-01", "1980-12-31", "1980-07-02"))
        self.assertEqual(w["age_mid"], round((date(1980, 7, 2) - BIRTH).days / YEAR, 4))

    def test_month(self):
        w = self.window("1980-06-21", "month")
        self.assertEqual(w["midpoint"], "1980-06-15")
        self.assertEqual(w["start_date"], "1979-12-16")
        self.assertEqual(w["end_date"], "1980-12-14")

    def test_day(self):
        w = self.window("1980-06-21", "day")
        self.assertEqual(w["midpoint"], "1980-06-21")
        self.assertEqual((to_date(w["end_date"]) - to_date(w["start_date"])).days, 364)

    def test_clamping(self):
        w = self.window("1950-04-01", "day")
        self.assertEqual(w["start_date"], "1950-03-10")
        w = self.window("2026-10-01", "day")
        self.assertEqual(w["end_date"], OBS)
        w = self.window("1950-07-01", "year")
        self.assertEqual(w["start_date"], "1950-03-10")

    def test_outside_life_span(self):
        self.assertIsNone(self.window("1940-01-01", "day"))
        self.assertIsNone(self.window("2030-01-01", "day"))
        self.assertIsNone(tb.event_window({"date": "garbage", "date_precision": "day"},
                                          BIRTH, OBS))


def b_record(pid="p1", precision="day", extra=()):
    events = [make_event("ev_001", "career_milestone", "1985-06-21", precision)]
    events.extend(extra)
    return make_record(pid, events)


class TaskBTests(unittest.TestCase):
    def build(self, record, **kw):
        return tb.build_task_b(record, make_split(record["person_id"]), **kw)

    def test_decoy_spacing_and_domain(self):
        extra = [
            make_event("ev_002", "career_setback", "1990-01-01", "day", "negative"),
            make_event("ev_003", "award_recognition", "1979-01-01", "day"),
            make_event("ev_004", "child_birth", "1988-01-01", "day"),  # other domain
        ]
        same_domain = [to_date("1985-06-21"), to_date("1990-01-01"), to_date("1979-01-01")]
        found = 0
        for pid in range(40):
            for item in self.build(b_record(f"p{pid}", extra=extra)):
                if item["ground_truth"]["event_id"] != "ev_001":
                    continue
                found += 1
                mids = [to_date(w["midpoint"]) for w in item["windows"].values()]
                self.assertEqual(len(mids), 5)
                true_mid = to_date(item["windows"][item["ground_truth"]["true_window"]]["midpoint"])
                self.assertEqual(true_mid, to_date("1985-06-21"))
                for w in item["windows"].values():
                    if to_date(w["midpoint"]) != true_mid:
                        self.assertTrue(same_season(w["midpoint"], true_mid.isoformat()))
                for i, a in enumerate(mids):
                    for b in mids[i + 1:]:
                        self.assertGreaterEqual(abs((a - b).days) / YEAR, 2.0)
                    for e in same_domain:
                        self.assertGreaterEqual(abs((a - e).days) / YEAR, 2.0 - 1e-9) \
                            if a != true_mid else None
                for a in mids:
                    if a == true_mid:
                        continue
                    for e in same_domain:
                        self.assertGreaterEqual(abs((a - e).days) / YEAR, 2.0)
        self.assertGreater(found, 5)

    def test_shape_mirrors_precision(self):
        for precision in ("year", "month", "day"):
            produced = 0
            for pid in range(15):
                for item in self.build(b_record(f"p{pid}", precision)):
                    produced += 1
                    for w in item["windows"].values():
                        mid = to_date(w["midpoint"])
                        start, end = to_date(w["start_date"]), to_date(w["end_date"])
                        if precision == "year":
                            self.assertEqual((start.month, start.day, end.month, end.day),
                                             (1, 1, 12, 31))
                            self.assertEqual((mid.month, mid.day), (7, 2))
                        elif precision == "month":
                            self.assertEqual(mid.day, 15)
                            self.assertEqual((mid - start).days, 182)
                            self.assertEqual((end - mid).days, 182)
                        else:
                            self.assertEqual((end - start).days, 364)
            self.assertGreater(produced, 0, precision)

    def test_uniform_true_label_and_rank(self):
        labels, ranks, per_person = Counter(), Counter(), Counter()
        for record, split_row in cohort():
            items = tb.build_task_b(record, split_row)
            per_person[len(items)] += 1
            for item in items:
                labels[item["ground_truth"]["true_window"]] += 1
                mids = sorted(w["midpoint"] for w in item["windows"].values())
                true_mid = item["windows"][item["ground_truth"]["true_window"]]["midpoint"]
                ranks[mids.index(true_mid) + 1] += 1
        total = sum(labels.values())
        self.assertGreater(total, 1500)
        expected = total / 5
        chi2 = sum((labels[f"W{i}"] - expected) ** 2 / expected for i in range(1, 6))
        self.assertLess(chi2, 25.0)  # df=4, p < 1e-4
        self.assertEqual(max(per_person), 3)
        self.assertEqual(len(ranks), 5)
        self.assertLess(max(ranks.values()) / total, 0.4)

    def test_cap_prefers_distinct_types_then_precision(self):
        types = ["career_milestone", "career_milestone", "career_milestone",
                 "health_illness", "child_birth", "litigation_dispute"]
        events = []
        for i, event_type in enumerate(types):
            events.append(make_event(f"ev_{i + 1:03d}", event_type,
                                     f"{1975 + i * 5}-06-21", "day"))
        # give the milestones differing precisions
        events[0]["date"] = "1975"
        events[0]["date_precision"] = "year"
        items = self.build(make_record("p1", events))
        self.assertEqual(len(items), 3)
        self.assertEqual(len({i["target_event_type"] for i in items}), 3)

    def test_death_self_decoys_not_all_earlier(self):
        record = make_record(
            "pd", [make_event("ev_001", "death_self", "1990-05-05", "day", "negative")],
            obs="1990-05-05", deceased=True)
        items = tb.build_task_b(record, make_split("pd"))
        self.assertEqual(len(items), 1)
        item = items[0]
        mids = [w["midpoint"] for w in item["windows"].values()]
        self.assertTrue(any(m > "1990-05-05" for m in mids))
        self.assertTrue(all(to_date(m) <= date(2026, 12, 8) for m in mids))

    def test_unpaired_person_skipped(self):
        record = b_record()
        self.assertEqual(tb.build_task_b(record, make_split("p1", partner=None)), [])
        self.assertEqual(tb.build_task_c(record, make_split("p1", partner=None)), [])
        self.assertEqual(tb.build_task_a(record, make_split("p1", partner=None)), [])


class LeapTests(unittest.TestCase):
    def test_feb29_shift(self):
        self.assertEqual(tb._shift_years(date(2000, 2, 29), 1), date(2001, 2, 28))
        self.assertEqual(tb._shift_years(date(2000, 2, 29), 4), date(2004, 2, 29))
        self.assertEqual(tb._shift_years(date(2001, 6, 5), -3), date(1998, 6, 5))


class TaskATests(unittest.TestCase):
    def test_a1(self):
        events = [
            make_event("ev_001", "marriage", "1980-01-01", polarity="positive"),
            make_event("ev_002", "career_setback", "1985-01-01", polarity="negative"),
            make_event("ev_003", "financial_loss", "1983-01-01", polarity="negative"),
            make_event("ev_004", "award_recognition", "1990-01-01", polarity="positive"),
            make_event("ev_005", "death_self", "1995-01-01", polarity="negative"),
            make_event("ev_006", "health_illness", "1981-03-01", polarity="negative"),
            make_event("ev_007", "career_milestone", "1999-01-01", polarity="neutral"),
        ]
        by_id = {e["event_id"]: e for e in events}
        record = make_record("p1", events)
        items = [i for i in tb.build_task_a(record, make_split()) if i["subtype"] == "A1_polarity"]
        self.assertTrue(1 <= len(items) <= 2)
        for item in items:
            gt = item["ground_truth"]
            a, b = gt["event_A"], gt["event_B"]
            self.assertNotEqual(a["event_type"], "death_self")
            self.assertNotEqual(b["event_type"], "death_self")
            self.assertEqual({a["polarity"], b["polarity"]}, {"positive", "negative"})
            winner = a if gt["choice"] == "A" else b
            self.assertEqual(winner["polarity"], "positive")
            ea, eb = by_id[a["event_id"]], by_id[b["event_id"]]
            gap = abs(ea["age_at_event"] - eb["age_at_event"])
            self.assertTrue(2.0 <= gap <= 8.0)
            pos, neg = (ea, eb) if ea["polarity"] == "positive" else (eb, ea)
            for other in events:
                if other["polarity"] == "negative":
                    self.assertGreater(abs(other["age_at_event"] - pos["age_at_event"]), 1.0)
                if other["polarity"] == "positive":
                    self.assertGreater(abs(other["age_at_event"] - neg["age_at_event"]), 1.0)
            self.assertTrue(tb._windows_disjoint(item["windows"]["A"], item["windows"]["B"]))
            self.assertIsNone(item["target_domain_id"])

    def test_a1_cap_and_ids(self):
        events = []
        for i in range(6):
            events.append(make_event(f"ev_{2 * i + 1:03d}", "marriage",
                                     f"{1970 + 5 * i}-01-01", polarity="positive"))
            events.append(make_event(f"ev_{2 * i + 2:03d}", "career_setback",
                                     f"{1972 + 5 * i}-07-01", polarity="negative"))
        items = tb.build_task_a(make_record("p1", events), make_split())
        a1 = [i for i in items if i["subtype"] == "A1_polarity"]
        self.assertEqual(len(a1), 2)
        self.assertEqual([i["item_id"] for i in a1], ["task_a1_p1_01", "task_a1_p1_02"])

    def test_a2(self):
        events = [
            make_event("ev_001", "marriage", "1980-01-01"),
            make_event("ev_002", "career_milestone", "1985-01-01"),
            make_event("ev_003", "child_birth", "1992-01-01"),
            make_event("ev_004", "litigation_dispute", "1985-06-01", polarity="negative"),
        ]
        items = [i for i in tb.build_task_a(make_record("p1", events), make_split())
                 if i["subtype"] == "A2_domain"]
        self.assertTrue(1 <= len(items) <= 2)
        for item in items:
            gt = item["ground_truth"]
            a, b = gt["event_A"], gt["event_B"]
            self.assertNotEqual(a["domain_id"], b["domain_id"])
            winner = a if gt["choice"] == "A" else b
            self.assertEqual(winner["domain_id"], item["target_domain_id"])
            self.assertIn(item["target_domain_id"], item["question"])
            self.assertTrue(tb._windows_disjoint(item["windows"]["A"], item["windows"]["B"]))
            self.assertTrue(item["item_id"].startswith("task_a2_p1_"))

    def test_a2_cross_domain_neighbour_excluded(self):
        events = [
            make_event("ev_001", "marriage", "1980-01-01"),
            make_event("ev_002", "career_milestone", "1985-01-01"),
            make_event("ev_003", "career_setback", "1980-06-01", polarity="negative"),
        ]
        items = [i for i in tb.build_task_a(make_record("p1", events), make_split())
                 if i["subtype"] == "A2_domain"]
        for item in items:
            ids = {item["ground_truth"]["event_A"]["event_id"],
                   item["ground_truth"]["event_B"]["event_id"]}
            self.assertNotEqual(ids, {"ev_001", "ev_002"})


class TaskCTests(unittest.TestCase):
    def test_balanced_and_quiet_far_from_all_events(self):
        label_counts = Counter()
        for record, split_row in cohort()[:600]:
            items = tb.build_task_c(record, split_row)
            label_counts.update(i["ground_truth"]["label"] for i in items)
            all_dates = [to_date(e["date"][:10]) if len(e["date"]) == 10
                         else to_date((e["date"] + "-07-02")[:10]) if len(e["date"]) == 4
                         else to_date(e["date"] + "-15")
                         for e in record["events"]]
            pairs = {}
            for item in items:
                pairs.setdefault(item["pair_id"], []).append(item)
            for pair in pairs.values():
                self.assertEqual(len(pair), 2)
                self.assertEqual({p["ground_truth"]["label"] for p in pair}, {"event", "quiet"})
                self.assertEqual(pair[0]["window_date_precision"], pair[1]["window_date_precision"])
            by_pair = {}
            for item in items:
                by_pair.setdefault(item["pair_id"], {})[item["ground_truth"]["label"]] = item
            for pair in by_pair.values():
                self.assertTrue(same_season(pair["quiet"]["windows"]["W"]["midpoint"],
                                            pair["event"]["windows"]["W"]["midpoint"]))
            for item in items:
                self.assertEqual(list(item["windows"]), ["W"])
                if item["ground_truth"]["label"] != "quiet":
                    continue
                mid = item["windows"]["W"]["midpoint"]
                for d in all_dates:
                    self.assertGreaterEqual(abs((to_date(mid) - d).days) / YEAR, 2.0)
                birth = to_date(record["birth"]["utc_iso"][:10])
                self.assertGreaterEqual((to_date(mid) - birth).days / YEAR, 15.0)
        self.assertGreater(label_counts["event"], 300)
        self.assertEqual(label_counts["event"], label_counts["quiet"])

    def test_quiet_avoids_ineligible_events_and_mirrors_shape(self):
        for precision in ("year", "month", "day"):
            events = [
                make_event("ev_001", "marriage", "1985-06-21", precision),
                make_event("ev_002", "unmapped", "1991-01-01", "day", confidence=0.1),
                make_event("ev_003", "marriage", "1993-01-01", "day", qa_flags=["posthumous"]),
            ]
            record = make_record("p1", events)
            items = tb.build_task_c(record, make_split())
            quiet = [i for i in items if i["ground_truth"]["label"] == "quiet"]
            self.assertEqual(len(quiet), 1, precision)
            w = quiet[0]["windows"]["W"]
            mid = to_date(w["midpoint"])
            for d in ("1991-01-01", "1993-01-01", "1985-06-21"):
                self.assertGreaterEqual(abs((mid - to_date(d)).days) / YEAR, 2.0)
            if precision == "year":
                self.assertEqual((w["start_date"][5:], w["end_date"][5:]), ("01-01", "12-31"))
            if precision == "month":
                self.assertEqual(mid.day, 15)

    def test_death_self_never_positive(self):
        record = make_record(
            "p1", [make_event("ev_001", "death_self", "1990-01-01", polarity="negative")],
            obs="1990-01-01", deceased=True)
        self.assertEqual(tb.build_task_c(record, make_split()), [])

    def test_ground_truth_lists(self):
        events = [
            make_event("ev_001", "marriage", "1985-06-21", "year"),
            make_event("ev_002", "career_milestone", "1985-02-01", "day"),
        ]
        items = tb.build_task_c(make_record("p1", events), make_split())
        for item in items:
            if item["ground_truth"]["label"] == "event" and \
                    item["ground_truth"]["event_id"] == "ev_001":
                self.assertEqual(item["ground_truth"]["true_domains"],
                                 ["career_10h", "relationship_7h"])


class PiiAndDeterminismTests(unittest.TestCase):
    FORBIDDEN_KEYS = {"name", "adb_url", "place_text", "wikipedia_url", "summary", "evidence",
                      "raw_text", "lat", "lon", "utc_iso", "local_date", "local_time", "birth"}

    def scan_keys(self, value):
        if isinstance(value, dict):
            for key, inner in value.items():
                self.assertNotIn(key, self.FORBIDDEN_KEYS)
                self.scan_keys(inner)
        elif isinstance(value, list):
            for inner in value:
                self.scan_keys(inner)

    def write_inputs(self, tmp, people):
        timelines = tmp / "timelines.jsonl"
        splits = tmp / "splits.jsonl"
        with timelines.open("w") as f:
            for record, _ in people:
                f.write(json.dumps(record) + "\n")
        with splits.open("w") as f:
            for _, row in people:
                f.write(json.dumps(row) + "\n")
        return timelines, splits

    def small_people(self):
        people = []
        for record, row in cohort()[:80]:
            row = dict(row, split=("train", "dev", "test")[int(record["person_id"][1:]) % 3])
            people.append((record, row))
        people.append((make_record("p_unpaired", [make_event("ev_001", "marriage", "1980-01-01")]),
                       make_split("p_unpaired", partner=None)))
        return people

    def test_no_pii_and_deterministic(self):
        people = self.small_people()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            timelines, splits = self.write_inputs(tmp, people)
            summary = tb.build_all(timelines, splits, tmp / "out1")
            reversed_t, reversed_s = tmp / "t2.jsonl", tmp / "s2.jsonl"
            reversed_t.write_text("".join(reversed(timelines.read_text().splitlines(True))))
            reversed_s.write_text("".join(reversed(splits.read_text().splitlines(True))))
            summary2 = tb.build_all(reversed_t, reversed_s, tmp / "out2")
            tb.build_all(timelines, splits, tmp / "out3")
            self.assertEqual(summary, summary2)
            total = 0
            for split in ("train", "dev", "test"):
                for task in ("task_a", "task_b", "task_c"):
                    name = f"{split}/{task}.jsonl"
                    data = (tmp / "out1" / name).read_bytes()
                    self.assertEqual(data, (tmp / "out2" / name).read_bytes())
                    self.assertEqual(data, (tmp / "out3" / name).read_bytes())
                    text = data.decode("utf-8")
                    self.assertNotIn(NAME, text)
                    self.assertNotIn(PLACE, text)
                    self.assertNotIn("example.invalid", text)
                    ids = []
                    for line in text.splitlines():
                        row = json.loads(line)
                        self.scan_keys(row)
                        self.assertEqual(row["split"], split)
                        self.assertNotEqual(row["person_id"], "p_unpaired")
                        ids.append(row["item_id"])
                        total += 1
                    self.assertEqual(ids, sorted(ids))
            self.assertGreater(total, 100)
            self.assertEqual(summary["people_skipped_unpaired"], 1)

    def test_cli_flags(self):
        people = self.small_people()[:10]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            timelines, splits = self.write_inputs(tmp, people)
            code = tb.main(["--timelines", str(timelines), "--splits", str(splits),
                            "--outdir", str(tmp / "o"), "--include-julian",
                            "--exclude-computed-dates"])
            self.assertEqual(code, 0)
            self.assertTrue((tmp / "o" / "train" / "task_b.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
