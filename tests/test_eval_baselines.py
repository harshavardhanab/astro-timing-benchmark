import copy
import json
import unittest
from datetime import date, timedelta

from astrosoft_dataset.eval import report
from astrosoft_dataset.eval.baselines import (
    AgePriorBaseline,
    WINDOW_KEYS,
    item_label,
    prediction_record,
    uniform_probs,
)


def _window(age):
    return {"start_date": "2000-01-01", "end_date": "2001-01-01",
            "midpoint": "2000-07-01", "age_mid": age}


def _common(task, **extra):
    base = {"item_id": f"{task}-1", "task": task, "person_id": "p1",
            "shuffled_partner_id": "p2", "split": "dev", "rodden_rating": "AA",
            "is_low_fame": False, "has_layer3": True, "gender": "M", "question": "q"}
    base.update(extra)
    return base


def _event(pol="positive", prec="day", domain="relationship_7h"):
    return {"event_id": "e", "event_type": "marriage", "domain_id": domain,
            "polarity": pol, "date_precision": prec}


def task_b_item(true_window="W3", ages=(10, 20, 27, 40, 60), item_id="b1", gender="M"):
    return _common(
        "task_b", item_id=item_id, gender=gender, target_event_type="marriage",
        target_domain_id="relationship_7h", target_polarity="positive",
        target_date_precision="month",
        windows={f"W{i + 1}": _window(a) for i, a in enumerate(ages)},
        ground_truth={"true_window": true_window, "event_id": "e"},
    )


def task_a_item(subtype="A2_domain", choice="A", ages=(27, 60)):
    return _common(
        "task_a", subtype=subtype,
        target_domain_id="relationship_7h" if subtype == "A2_domain" else None,
        windows={"A": _window(ages[0]), "B": _window(ages[1])},
        ground_truth={"choice": choice, "event_A": _event(prec="day"),
                      "event_B": _event(pol="negative", prec="year")},
    )


def task_c_item(label="event", age=27, item_id="c1", split="train", gender="M"):
    return _common(
        "task_c", item_id=item_id, split=split, gender=gender, pair_id="pp",
        window_date_precision="month", windows={"W": _window(age)},
        ground_truth={"label": label, "event_id": "e" if label == "event" else None,
                      "true_event_types": ["marriage"] if label == "event" else [],
                      "true_domains": ["relationship_7h"] if label == "event" else [],
                      "true_polarities": ["positive"] if label == "event" else []},
    )


def person(pid, gender="M", ages=(), etype="marriage", polarity="positive", observed_age=80):
    birth = date(1900, 1, 1)
    return {
        "person_id": pid, "gender": gender, "rodden_rating": "AA",
        "birth": {"utc_iso": "1900-01-01T00:00:00Z", "lat": 1.0, "lon": 1.0},
        "timeline_meta": {"observed_until": (birth + timedelta(days=int(observed_age * 365.25))).isoformat()},
        "events": [
            {"event_type": etype, "polarity": polarity, "date": "1930-01-01",
             "age_at_event": float(a), "confidence": 0.9, "qa_flags": []}
            for a in ages
        ],
    }


def cohort(n=40):
    timelines, splits = [], {}
    for i in range(n):
        timelines.append(person(f"t{i}", ages=[24 + (i % 7)], etype="marriage"))
        splits[f"t{i}"] = "train"
        timelines.append(person(f"c{i}", ages=[45 + (i % 20)], etype="career_setback",
                                polarity="negative"))
        splits[f"c{i}"] = "train"
    return timelines, splits


class LabelAndRecordTest(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(item_label(task_a_item(choice="A")), 0)
        self.assertEqual(item_label(task_a_item(choice="B")), 1)
        self.assertEqual(item_label(task_b_item("W1")), 0)
        self.assertEqual(item_label(task_b_item("W5")), 4)
        self.assertEqual(item_label(task_c_item("event")), 1)
        self.assertEqual(item_label(task_c_item("quiet")), 0)
        self.assertEqual(WINDOW_KEYS["task_b"][2], "W3")

    def test_record_slices(self):
        rb = prediction_record(task_b_item(), [0.2] * 5)
        self.assertEqual((rb["domain_id"], rb["target_event_type"], rb["date_precision"]),
                         ("relationship_7h", "marriage", "month"))
        self.assertEqual(rb["label"], 2)
        ra2 = prediction_record(task_a_item("A2_domain"), [0.5, 0.5])
        self.assertEqual(ra2["domain_id"], "relationship_7h")
        self.assertIsNone(ra2["target_event_type"])
        self.assertEqual(ra2["date_precision"], "year")
        self.assertEqual(ra2["subtype"], "A2_domain")
        ra1 = prediction_record(task_a_item("A1_polarity"), [0.5, 0.5])
        self.assertIsNone(ra1["domain_id"])
        rc = prediction_record(task_c_item("event"), [0.4, 0.6])
        self.assertEqual((rc["domain_id"], rc["date_precision"]), ("relationship_7h", "month"))
        self.assertIsNone(prediction_record(task_c_item("quiet"), [0.4, 0.6])["domain_id"])
        for key in ("item_id", "person_id", "task", "rodden_rating", "is_low_fame", "has_layer3"):
            self.assertIn(key, rb)

    def test_probs_validation(self):
        item = task_b_item()
        rec = prediction_record(item, [0.2001] * 5)
        self.assertAlmostEqual(sum(rec["probs"]), 1.0)
        with self.assertRaises(ValueError):
            prediction_record(item, [0.2] * 4)
        with self.assertRaises(ValueError):
            prediction_record(item, [0.5] * 5)
        with self.assertRaises(ValueError):
            prediction_record(item, [-0.2, 0.4, 0.4, 0.2, 0.2])
        self.assertEqual(uniform_probs(item), [0.2] * 5)
        self.assertEqual(uniform_probs(task_c_item()), [0.5, 0.5])


class AgePriorBaselineTest(unittest.TestCase):
    def setUp(self):
        self.timelines, self.splits = cohort()

    def fit(self, **kw):
        return AgePriorBaseline().fit(self.timelines, self.splits, **kw)

    def test_requires_fit(self):
        with self.assertRaises(RuntimeError):
            AgePriorBaseline().predict_item(task_b_item())

    def test_task_b_prefers_marriage_ages_and_beats_uniform(self):
        model = self.fit()
        probs = model.predict_item(task_b_item())
        self.assertEqual(probs.index(max(probs)), 2)
        items = [task_b_item("W3", item_id=f"b{i}") for i in range(10)]
        base = report.compute_metrics(model.predict(items))
        unif = report.compute_metrics(
            [prediction_record(i, uniform_probs(i)) for i in items])
        self.assertGreater(base["mrr"], unif["mrr"])

    def test_valid_distributions(self):
        model = self.fit(train_task_c_items=[task_c_item("event"), task_c_item("quiet", item_id="c2")])
        items = [task_b_item(), task_a_item("A1_polarity"), task_a_item("A2_domain"),
                 task_c_item(), task_c_item(age=99, gender="F")]
        for item in items:
            probs = model.predict_item(item)
            self.assertEqual(len(probs), 5 if item["task"] == "task_b" else 2)
            self.assertAlmostEqual(sum(probs), 1.0)
            self.assertTrue(all(p > 0 for p in probs))

    def test_task_a_directions(self):
        model = self.fit()
        self.assertGreater(model.predict_item(task_a_item("A2_domain", ages=(27, 60)))[0], 0.5)
        # negatives (career_setback) cluster at 45-64, positives (marriage) at 24-30
        self.assertGreater(model.predict_item(task_a_item("A1_polarity", ages=(27, 55)))[0], 0.5)

    def test_task_c(self):
        self.assertEqual(self.fit().predict_item(task_c_item()), [0.5, 0.5])
        items = [task_c_item("event", item_id=f"e{i}") for i in range(8)] + [
            task_c_item("quiet", age=70, item_id=f"q{i}") for i in range(8)]
        items.append(task_c_item("event", item_id="dev", split="dev", age=70))
        model = self.fit(train_task_c_items=items)
        self.assertAlmostEqual(model.predict_item(task_c_item(age=27))[1], 9 / 10)
        self.assertAlmostEqual(model.predict_item(task_c_item(age=70))[1], 1 / 10)

    def test_ignores_dev_and_test_people(self):
        timelines = self.timelines + [person("d1", ages=[10, 11]), person("x1", ages=[50])]
        splits = dict(self.splits, d1="dev", x1="test")
        a = AgePriorBaseline().fit(timelines, splits)
        timelines2 = self.timelines + [person("d1", ages=[70], etype="death_self"),
                                       person("x1", ages=[5, 6, 7], gender="F")]
        b = AgePriorBaseline().fit(timelines2, splits)
        self.assertEqual(a.to_dict(), b.to_dict())
        self.assertEqual(a.to_dict(), self.fit().to_dict())

    def test_ground_truth_independence(self):
        model = self.fit(train_task_c_items=[task_c_item("event")])
        for item in (task_b_item("W3"), task_a_item("A1_polarity"), task_a_item("A2_domain"),
                     task_c_item("event")):
            other = copy.deepcopy(item)
            if item["task"] == "task_b":
                other["ground_truth"] = {"true_window": "W1", "event_id": "zzz"}
            elif item["task"] == "task_a":
                other["ground_truth"]["choice"] = "B"
                other["ground_truth"]["event_A"]["polarity"] = "negative"
            else:
                other["ground_truth"] = task_c_item("quiet")["ground_truth"]
            self.assertEqual(model.predict_item(item), model.predict_item(other))
            stripped = {k: v for k, v in item.items() if k != "ground_truth"}
            self.assertEqual(model.predict_item(item), model.predict_item(stripped))

    def test_empty_bin_smoothing(self):
        model = self.fit()
        for fam, cat in (("event_type", "death_self"), ("domain", "legal_crisis_6h_12h"),
                         ("polarity", "negative")):
            for age in (0.5, 99.9, 150):
                r = model.rate(fam, cat, age, "F")  # no female people at all
                self.assertTrue(0 < r < 1)
        self.assertEqual(model.rate("event_type", "marriage", 150, "F"),
                         model.rate("event_type", "death_self", 150, "F"))

    def test_round_trip(self):
        model = self.fit(train_task_c_items=[task_c_item("event"), task_c_item("quiet", item_id="c2")])
        clone = AgePriorBaseline.from_dict(json.loads(json.dumps(model.to_dict())))
        items = [task_b_item(), task_a_item("A1_polarity"), task_a_item("A2_domain"), task_c_item()]
        self.assertEqual(model.predict(items), clone.predict(items))


if __name__ == "__main__":
    unittest.main()
