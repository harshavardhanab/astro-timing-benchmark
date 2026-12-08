"""End-to-end synthetic signal-vs-null test for the Stage 2 probe (LLD row 2B).

Everything runs on ``MockAstroEngine`` with a few hundred synthetic people, each
with a pre-assigned partner. In the injected-signal case the true Task B window is
a deterministic function of the person's own chart (active antardasha lord rules
or occupies the target house); in the null case it is chosen by hash alone.
"""

import datetime
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from astrosoft_dataset.eval.astro_protocol import BirthRef, MockAstroEngine, window_astro_context
from astrosoft_dataset.eval.baselines import WINDOW_KEYS
from astrosoft_dataset.eval.domains import EVENT_TYPE_TO_DOMAIN, target_bhavas, target_varga
from astrosoft_dataset.probe import train_lgbm as T
from astrosoft_dataset.probe.features import (
    CONTROL_FEATURES, FEATURE_NAMES, WINDOW_FEATURES, window_features,
)

ENGINE = MockAstroEngine()
PARAMS = {
    "n_estimators": 80, "learning_rate": 0.1, "num_leaves": 15, "min_child_samples": 8,
    "early_stopping_rounds": 20, "n_jobs": 1,
}
N_RESAMPLES = 1000
B_TYPES = ("marriage", "career_milestone", "health_illness")
N_PEOPLE = {"train": 360, "dev": 150}
ITEMS_PER_PERSON = {"train": 2, "dev": 3}


def h(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


# --------------------------------------------------------------------------
# Synthetic cohort
# --------------------------------------------------------------------------
def make_cohort():
    births: dict[str, BirthRef] = {}
    people: dict[str, list[dict]] = {}
    for split, n in N_PEOPLE.items():
        group = []
        for j in range(n):
            pid = f"{split[:2]}{j:04d}"
            d = datetime.date(1930, 1, 1) + datetime.timedelta(days=h("bd", pid) % 25000)
            iso = f"{d.isoformat()}T{h('t', pid) % 24:02d}:{h('m', pid) % 60:02d}:00Z"
            births[pid] = BirthRef(pid, iso, 5.0 + h("la", pid) % 50, 60.0 + h("lo", pid) % 60)
            group.append({
                "pid": pid, "split": split, "gender": "M" if j % 2 == 0 else "F",
                "low_fame": j % 5 < 2, "layer3": j % 4 == 0, "rating": "AA" if j % 3 else "A",
            })
        for j, p in enumerate(group):
            p["partner"] = group[(j + 1) % n]["pid"]
        people[split] = group
    return births, people


def window_set(person: dict, births, k: int):
    """Five windows 6-10 years apart, in a hash-shuffled W1..W5 order."""
    pid = person["pid"]
    b = births[pid].birth_date
    ages = [16.0 + 9.0 * s + (h("age", pid, k, s) % 40) / 10.0 for s in range(5)]
    order = sorted(range(5), key=lambda s: h("ord", pid, k, s))
    wins = {}
    for slot, s in zip(WINDOW_KEYS["task_b"], order):
        mid = b + datetime.timedelta(days=int(ages[s] * 365.25))
        wins[slot] = {
            "start_date": (mid - datetime.timedelta(days=182)).isoformat(),
            "end_date": (mid + datetime.timedelta(days=182)).isoformat(),
            "midpoint": mid.isoformat(), "age_mid": round(ages[s], 4),
        }
    return wins


def signal_window(pid: str, births, wins: dict, etype: str) -> str | None:
    """The unique window whose real-chart antardasha lord rules/occupies the target house."""
    hits = []
    for slot in WINDOW_KEYS["task_b"]:
        ctx = window_astro_context(ENGINE, births[pid], wins[slot]["midpoint"])
        f = dict(zip(WINDOW_FEATURES, window_features(
            ctx, target_bhavas=target_bhavas(etype), target_varga=target_varga(etype),
            domain_id=EVENT_TYPE_TO_DOMAIN[etype])))
        if f["ad_rules_target"] or f["ad_in_target"]:
            hits.append(slot)
    return hits[0] if len(hits) == 1 else None


def make_task_b(births, people, injected: bool):
    out = {"train": [], "dev": []}
    for split, group in people.items():
        for p in group:
            for k in range(ITEMS_PER_PERSON[split]):
                etype = B_TYPES[h("et", p["pid"], k) % len(B_TYPES)]
                wins = window_set(p, births, k)
                true = signal_window(p["pid"], births, wins, etype) if injected else None
                if true is None:
                    true = WINDOW_KEYS["task_b"][h("true", p["pid"], k) % 5]
                out[split].append({
                    "item_id": f"task_b_{p['pid']}_{k}", "task": "task_b", "person_id": p["pid"],
                    "shuffled_partner_id": p["partner"], "split": split,
                    "rodden_rating": p["rating"], "is_low_fame": p["low_fame"],
                    "has_layer3": p["layer3"], "gender": p["gender"],
                    "target_event_type": etype, "target_domain_id": EVENT_TYPE_TO_DOMAIN[etype],
                    "target_polarity": "positive", "target_date_precision": "day",
                    "windows": wins, "ground_truth": {"true_window": true, "event_id": "ev"},
                })
    return out


def make_task_a(births, people):
    out = {"train": [], "dev": []}
    for split, group in people.items():
        for p in group[: 120 if split == "train" else 60]:
            w = window_set(p, births, 7)
            for sub, dom in (("A1_polarity", None), ("A2_domain", "career_10h")):
                ev = {"date_precision": "year", "event_type": "career_milestone"}
                out[split].append({
                    "item_id": f"task_a_{sub}_{p['pid']}", "task": "task_a",
                    "person_id": p["pid"], "shuffled_partner_id": p["partner"], "split": split,
                    "rodden_rating": p["rating"], "is_low_fame": p["low_fame"],
                    "has_layer3": p["layer3"], "gender": p["gender"], "subtype": sub,
                    "target_domain_id": dom, "windows": {"A": w["W1"], "B": w["W2"]},
                    "ground_truth": {"choice": "A" if h("c", p["pid"], sub) % 2 else "B",
                                     "event_A": ev, "event_B": ev},
                })
    return out


def make_task_c(births, people):
    out = {"train": [], "dev": []}
    for split, group in people.items():
        for p in group[: 120 if split == "train" else 60]:
            w = window_set(p, births, 9)
            for lab in ("event", "quiet"):
                out[split].append({
                    "item_id": f"task_c_{p['pid']}_{lab}", "task": "task_c",
                    "person_id": p["pid"], "shuffled_partner_id": p["partner"], "split": split,
                    "rodden_rating": p["rating"], "is_low_fame": p["low_fame"],
                    "has_layer3": p["layer3"], "gender": p["gender"],
                    "window_date_precision": "year", "windows": {"W": w["W1" if lab == "event" else "W3"]},
                    "ground_truth": {"label": lab, "true_domains": ["career_10h"]},
                })
    return out


class Fixture:
    """Built once, shared by all tests (the mock engine is deterministic)."""

    @classmethod
    def build(cls):
        if hasattr(cls, "births"):
            return
        cls.births, cls.people = make_cohort()
        cls.b_signal = make_task_b(cls.births, cls.people, True)
        cls.b_null = make_task_b(cls.births, cls.people, False)
        cls.a = make_task_a(cls.births, cls.people)
        cls.c = make_task_c(cls.births, cls.people)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out_signal = Path(cls.tmp.name) / "signal"
        cls.signal = T.run_probe(
            {"task_b": cls.b_signal, "task_a": cls.a, "task_c": cls.c}, cls.births, ENGINE,
            params=PARAMS, n_resamples=N_RESAMPLES, outdir=cls.out_signal, min_domain_train=100)
        cls.null = T.run_probe(
            {"task_b": cls.b_null}, cls.births, ENGINE, params=PARAMS, n_resamples=N_RESAMPLES,
            min_domain_train=100, feature_cache_dir=cls.out_signal / "features")


def setUpModule():
    Fixture.build()


def mrr(rep, name, run, split="experiments"):
    return rep[split][name]["slices"]["overall"]["runs"][run]["mrr"]


class TestSignalVsNull(unittest.TestCase):
    def test_injected_signal_passes_gate(self):
        rep = Fixture.signal
        real, shuf, ctrl = (mrr(rep, "task_b_pooled", r) for r in ("real", "shuffled", "controls_only"))
        print(f"\ninjected task_b_pooled MRR: real={real:.4f} shuffled={shuf:.4f} "
              f"controls_only={ctrl:.4f}")
        self.assertGreater(real - shuf, 0.05)
        gate = rep["experiments"]["task_b_pooled"]["gate"]
        crit = gate["criteria"]
        for name in ("delta_threshold", "ci_lower_bound", "p_value", "low_fame_persistence"):
            self.assertTrue(crit[name]["passed"], (name, gate))
        self.assertTrue(crit["sanity_shuffled_vs_controls"]["passed"], gate)
        self.assertEqual(gate["verdict"], "GO")
        self.assertEqual(rep["verdict"]["overall"], "GO")

    def test_null_fails_gate(self):
        rep = Fixture.null
        e = rep["experiments"]["task_b_pooled"]
        d = e["slices"]["overall"]["delta"]
        print(f"\nnull task_b_pooled MRR: real={mrr(rep, 'task_b_pooled', 'real'):.4f} "
              f"shuffled={mrr(rep, 'task_b_pooled', 'shuffled'):.4f} delta={d['delta']:+.4f} "
              f"CI=[{d['ci_low']:+.4f},{d['ci_high']:+.4f}]")
        self.assertEqual(e["gate"]["verdict"], "NO_GO")
        self.assertLessEqual(d["ci_low"], 0.0)
        self.assertGreaterEqual(d["ci_high"], 0.0)
        self.assertEqual(rep["verdict"]["overall"], "NO_GO")

    def test_low_fame_slice_scoreable(self):
        sl = Fixture.signal["experiments"]["task_b_pooled"]["slices"]["is_low_fame=True"]
        self.assertIsNotNone(sl["delta"])
        self.assertGreater(sl["n_items"], 100)


class TestFeatureMatrices(unittest.TestCase):
    def setUp(self):
        items = T._sorted_items(Fixture.b_signal["dev"])[:20]
        b = T._FeatureBuilder(ENGINE, Fixture.births, cache_dir=None, rebuild=False,
                              log=T._Log(False), engine_version="mock")
        self.items = items
        self.real = b.base_matrix("task_b", "dev", items, "real")
        self.shuf = b.base_matrix("task_b", "dev", items, "shuffled")

    def test_controls_identical_astro_differs(self):
        n_ctrl = len(CONTROL_FEATURES)
        np.testing.assert_array_equal(self.real[:, :n_ctrl], self.shuf[:, :n_ctrl])
        self.assertTrue((self.real[:, n_ctrl:] != self.shuf[:, n_ctrl:]).any())
        self.assertEqual(self.real.shape, (len(self.items) * 5, len(FEATURE_NAMES)))
        # age_mid comes from the item's own window, not the shifted date
        ages = [it["windows"][k]["age_mid"] for it in self.items for k in WINDOW_KEYS["task_b"]]
        np.testing.assert_allclose(self.real[:, 0], ages, rtol=1e-6)

    def test_row_group_alignment(self):
        base = {"real": self.real, "shuffled": self.shuf}
        d = T._make_design("task_b", self.items, base, np.arange(len(self.items)))
        self.assertEqual(d.group, 5)
        self.assertEqual(len(d.y), 5 * len(self.items))
        rel = d.y.reshape(-1, 5)
        np.testing.assert_array_equal(rel.sum(axis=1), np.ones(len(self.items)))
        for it, row in zip(self.items, rel):
            self.assertEqual(WINDOW_KEYS["task_b"][int(row.argmax())], it["ground_truth"]["true_window"])
        for run in ("real", "shuffled"):
            self.assertEqual(d.X[run].shape[1], len(FEATURE_NAMES) + 2)
        self.assertEqual(d.names["controls_only"],
                         list(CONTROL_FEATURES) + ["target_domain_id", "target_event_type"])
        np.testing.assert_array_equal(d.X["real"][:, -2:], d.X["shuffled"][:, -2:])
        np.testing.assert_array_equal(d.X["real"][:, :4], d.X["controls_only"][:, :4])

    def test_task_a_layout(self):
        items = T._sorted_items(Fixture.a["dev"])[:12]
        b = T._FeatureBuilder(ENGINE, Fixture.births, cache_dir=None, rebuild=False,
                              log=T._Log(False), engine_version="mock")
        base = {m: b.base_matrix("task_a", "dev", items, m) for m in ("real", "shuffled")}
        idx = np.asarray([i for i, it in enumerate(items) if it["subtype"] == "A2_domain"])
        d = T._make_design("task_a", items, base, idx, "A2_domain")
        self.assertEqual(d.names["full"][-1], "target_domain_id")
        self.assertEqual(d.X["real"].shape, (len(idx), len(d.names["full"])))
        self.assertEqual(d.names["controls_only"], [
            "diff_age_mid", "diff_age_mid_sq", "gender_is_male", "birth_year", "age_mid_mean",
            "target_domain_id"])
        ci = [d.names["full"].index(n) for n in d.names["controls_only"]]
        np.testing.assert_array_equal(d.X["real"][:, ci], d.X["shuffled"][:, ci])


class TestReportAndOutputs(unittest.TestCase):
    def test_required_keys_and_json(self):
        rep = Fixture.signal
        self.assertTrue({"meta", "experiments", "verdict"} <= set(rep))
        json.dumps(rep)
        for k in ("inputs", "row_counts", "n_features", "feature_names_sha256", "engine_version",
                  "hyperparameters", "best_iterations", "timings"):
            self.assertIn(k, rep["meta"])
        self.assertEqual(rep["meta"]["n_features"], len(FEATURE_NAMES))
        self.assertEqual(set(rep["experiments"]),
                         {"task_b_pooled", "task_b_relationship_7h", "task_b_career_10h",
                          "task_b_health_mortality_6h_8h", "task_a_A1_polarity",
                          "task_a_A2_domain", "task_c"})
        for name, e in rep["experiments"].items():
            self.assertEqual(set(e["slices"]["overall"]["runs"]),
                             {"real", "shuffled", "controls_only"}, name)
            self.assertIn(e["gate"]["verdict"], ("GO", "NO_GO"))
        self.assertIn("overall", rep["verdict"])
        self.assertIn("summary", rep["verdict"])

    def test_files_written(self):
        out = Fixture.out_signal
        for f in ("probe_report.json", "shap_top_features.json",
                  "predictions/task_b_pooled_real.jsonl", "predictions/task_c_controls_only.jsonl",
                  "models/task_b_pooled_shuffled.txt", "models/task_a_A1_polarity_real.txt"):
            self.assertTrue((out / f).exists(), f)
        self.assertTrue(any((out / "features").glob("task_b_dev_real_*.npy")))
        recs = [json.loads(l) for l in (out / "predictions/task_b_pooled_real.jsonl").open()]
        self.assertEqual(len(recs), len(Fixture.b_signal["dev"]))
        self.assertTrue(all(abs(sum(r["probs"]) - 1) < 1e-6 for r in recs))

    def test_shap_lists(self):
        shap = json.loads((Fixture.out_signal / "shap_top_features.json").read_text())
        self.assertIn("task_b_pooled", shap)
        names = set(FEATURE_NAMES) | {"target_domain_id", "target_event_type"}
        for exp, by_run in shap.items():
            for run in ("real", "shuffled"):
                lst = by_run[run]
                self.assertLessEqual(len(lst), 30)
                self.assertTrue(lst)
                for row in lst:
                    self.assertTrue(row["feature"] in names or row["feature"].startswith(
                        ("diff_", "A_", "B_")) or row["feature"] in ("age_mid_mean",), row)

    def test_determinism(self):
        def run():
            return T.run_probe({"task_b": {k: v[:150] for k, v in Fixture.b_signal.items()}},
                               Fixture.births, ENGINE, params=PARAMS, n_resamples=200,
                               min_domain_train=10**9)
        a, b = run(), run()
        a["meta"]["timings"] = b["meta"]["timings"] = None
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_test_split_sealed_by_default(self):
        self.assertNotIn("test", Fixture.signal)
        items = {"task_b": {**{k: v[:120] for k, v in Fixture.b_signal.items()},
                            "test": [dict(i, split="test") for i in Fixture.b_null["dev"][:40]]}}
        with_test = T.run_probe(items, Fixture.births, ENGINE, params=PARAMS, n_resamples=100,
                                min_domain_train=10**9, eval_test=True)
        self.assertIn("task_b_pooled", with_test["test"]["experiments"])
        without = T.run_probe(items, Fixture.births, ENGINE, params=PARAMS, n_resamples=100,
                              min_domain_train=10**9)
        self.assertNotIn("test", without)
        self.assertEqual(with_test["verdict"], without["verdict"])


class TestTemperature(unittest.TestCase):
    def test_recovers_scale(self):
        rng = np.random.default_rng(0)
        true_logits = rng.normal(size=(4000, 5)) * 2.0
        p = T._softmax(true_logits, 1.0)
        labels = np.asarray([rng.choice(5, p=row) for row in p])
        t = T.fit_temperature(true_logits * 3.0, labels)
        self.assertAlmostEqual(t, 3.0, delta=0.4)


if __name__ == "__main__":
    unittest.main()
