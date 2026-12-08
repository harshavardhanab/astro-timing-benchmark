import json
import math
import unittest

import numpy as np

from astrosoft_dataset.eval import report as R


def rec(item_id, person_id, probs, label, task="task_b", **kw):
    d = {
        "item_id": item_id,
        "person_id": person_id,
        "task": task,
        "probs": list(probs),
        "label": label,
        "rodden_rating": "AA",
        "is_low_fame": False,
        "has_layer3": True,
        "domain_id": "career_10h",
        "target_event_type": "career_peak",
        "date_precision": "day",
        "subtype": None,
    }
    d.update(kw)
    return d


def synth(n_people=500, seed=0, signal=0.0, noise=0.0):
    """Return (real, shuffled) for task_b. `signal` boosts the true-class logit in real."""
    rng = np.random.default_rng(seed)
    real, shuf = [], []
    k = 0
    for p in range(n_people):
        for _ in range(int(rng.integers(1, 4))):
            label = int(rng.integers(0, 5))
            base = rng.normal(size=5)
            lr = base + rng.normal(scale=noise, size=5)
            ls = base + rng.normal(scale=noise, size=5)
            lr[label] += signal
            pr = np.exp(lr) / np.exp(lr).sum()
            ps = np.exp(ls) / np.exp(ls).sum()
            lf = bool(p % 3 == 0)
            kw = dict(
                is_low_fame=lf,
                rodden_rating="AA" if p % 2 else "A",
                has_layer3=bool(p % 4 < 2),
                date_precision=["day", "month", "year"][p % 3],
                domain_id=["career_10h", "love_7h"][p % 2],
                target_event_type=["marriage", "job"][p % 2],
            )
            real.append(rec(f"i{k}", f"p{p}", pr, label, **kw))
            shuf.append(rec(f"i{k}", f"p{p}", ps, label, **kw))
            k += 1
    return real, shuf


class ItemMetricTests(unittest.TestCase):
    def test_brier_logloss(self):
        probs = [[0.7, 0.3], [0.2, 0.8]]
        labels = [0, 0]
        b = R.item_brier(probs, labels)
        self.assertAlmostEqual(b[0], 0.09 + 0.09)
        self.assertAlmostEqual(b[1], 0.64 + 0.64)
        ll = R.item_logloss(probs, labels)
        self.assertAlmostEqual(ll[0], -math.log(0.7))
        self.assertAlmostEqual(ll[1], -math.log(0.2))

    def test_logloss_clipping(self):
        ll = R.item_logloss([[0.0, 1.0]], [0])
        self.assertAlmostEqual(ll[0], -math.log(1e-6))

    def test_ties(self):
        u = [[0.2] * 5]
        self.assertAlmostEqual(R.item_reciprocal_rank(u, [2])[0], 1 / 3)
        self.assertAlmostEqual(R.item_top1(u, [2])[0], 0.2)
        self.assertAlmostEqual(R.item_brier(u, [2])[0], 4 * 0.04 + 0.64)

    def test_no_ties(self):
        p = [[0.1, 0.5, 0.2, 0.15, 0.05]]
        self.assertEqual(R.item_top1(p, [1])[0], 1.0)
        self.assertEqual(R.item_top1(p, [2])[0], 0.0)
        self.assertAlmostEqual(R.item_reciprocal_rank(p, [2])[0], 1 / 2)
        self.assertAlmostEqual(R.item_reciprocal_rank(p, [4])[0], 1 / 5)

    def test_partial_tie(self):
        p = [[0.4, 0.4, 0.2]]
        self.assertAlmostEqual(R.item_top1(p, [0])[0], 0.5)
        self.assertAlmostEqual(R.item_reciprocal_rank(p, [1])[0], 1 / 1.5)
        self.assertEqual(R.item_top1(p, [2])[0], 0.0)
        self.assertAlmostEqual(R.item_reciprocal_rank(p, [2])[0], 1 / 3)


class AucEceTests(unittest.TestCase):
    def test_auc_with_ties(self):
        scores = [0.1, 0.4, 0.4, 0.8]
        labels = [0, 0, 1, 1]
        # pos {0.4,0.8} vs neg {0.1,0.4}: (1 + .5 + 1 + 1)/4 = 0.875
        self.assertAlmostEqual(R.roc_auc(scores, labels), 0.875)
        self.assertAlmostEqual(R.roc_auc([0.5] * 4, labels), 0.5)
        self.assertAlmostEqual(R.roc_auc([0.9, 0.8, 0.2, 0.1], labels), 0.0)

    def test_auc_single_class(self):
        self.assertTrue(math.isnan(R.roc_auc([0.1, 0.2], [1, 1])))

    def test_ece_perfect(self):
        conf = [0.5] * 4
        correct = [1, 1, 0, 0]
        self.assertAlmostEqual(R.expected_calibration_error(conf, correct), 0.0)

    def test_ece_known(self):
        conf = [0.9, 0.9, 0.9, 0.9, 0.3, 0.3]
        correct = [1, 1, 1, 0, 0, 0]
        # bin0.9: |0.75-0.9|*4/6 = 0.1 ; bin0.3: |0-0.3|*2/6 = 0.1
        self.assertAlmostEqual(R.expected_calibration_error(conf, correct), 0.2)
        # confidence 1.0 goes to last bin
        self.assertAlmostEqual(R.expected_calibration_error([1.0], [1]), 0.0)


class ComputeMetricsTests(unittest.TestCase):
    def test_task_b(self):
        preds = [
            rec("a", "p1", [0.6, 0.1, 0.1, 0.1, 0.1], 0),
            rec("b", "p1", [0.2] * 5, 1),
        ]
        m = R.compute_metrics(preds)
        self.assertEqual((m["n_items"], m["n_people"]), (2, 1))
        self.assertAlmostEqual(m["accuracy"], (1 + 0.2) / 2)
        self.assertAlmostEqual(m["mrr"], (1 + 1 / 3) / 2)
        self.assertIsNone(m["auc"])

    def test_task_a_and_c_auc(self):
        a = [
            rec("1", "p1", [0.9, 0.1], 0, task="task_a"),
            rec("2", "p2", [0.2, 0.8], 1, task="task_a"),
        ]
        m = R.compute_metrics(a)
        self.assertEqual(m["auc"], 1.0)
        self.assertIsNone(m["mrr"])
        c = [
            rec("1", "p1", [0.9, 0.1], 0, task="task_c"),
            rec("2", "p2", [0.2, 0.8], 1, task="task_c"),
        ]
        self.assertEqual(R.compute_metrics(c)["auc"], 1.0)


class BootstrapTests(unittest.TestCase):
    def test_null_straddles_zero(self):
        real, shuf = synth(seed=1, signal=0.0, noise=0.5)
        r = R.cluster_bootstrap_delta(real, shuf, "mrr", n_resamples=2000)
        self.assertLess(r["ci_low"], 0)
        self.assertGreater(r["ci_high"], 0)
        self.assertGreater(r["p_value"], 0.01)
        self.assertEqual(r["n_resamples"], 2000)
        self.assertTrue(r["higher_is_better"])

    def test_identical_gives_zero_delta(self):
        real, _ = synth(n_people=50, seed=2)
        r = R.cluster_bootstrap_delta(real, real, "accuracy", n_resamples=200)
        self.assertEqual(r["delta"], 0.0)
        self.assertEqual(r["ci_low"], 0.0)

    def test_real_better(self):
        real, shuf = synth(seed=3, signal=1.5)
        r = R.cluster_bootstrap_delta(real, shuf, "mrr", n_resamples=2000)
        self.assertGreater(r["delta"], 0)
        self.assertGreater(r["ci_low"], 0)
        self.assertLess(r["p_value"], 0.01)
        self.assertAlmostEqual(r["p_value"], 1 / 2001)
        # point estimate consistent with per-item means
        self.assertAlmostEqual(r["delta"], r["real"] - r["shuffled"])

    def test_lower_is_better_sign(self):
        real, shuf = synth(seed=4, signal=1.5)
        r = R.cluster_bootstrap_delta(real, shuf, "brier", n_resamples=2000)
        self.assertFalse(r["higher_is_better"])
        self.assertLess(r["delta"], 0)
        self.assertLess(r["p_value"], 0.01)
        self.assertLess(r["ci_high"], 0)

    def test_determinism_and_seed(self):
        real, shuf = synth(n_people=100, seed=5, signal=0.3)
        a = R.cluster_bootstrap_delta(real, shuf, "logloss", n_resamples=500, seed=7)
        b = R.cluster_bootstrap_delta(real, shuf, "logloss", n_resamples=500, seed=7)
        c = R.cluster_bootstrap_delta(real, shuf, "logloss", n_resamples=500, seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual(a["ci_low"], c["ci_low"])

    def test_order_independent(self):
        real, shuf = synth(n_people=60, seed=6, signal=0.5)
        a = R.cluster_bootstrap_delta(real, shuf, "mrr", n_resamples=300)
        b = R.cluster_bootstrap_delta(real, list(reversed(shuf)), "mrr", n_resamples=300)
        self.assertEqual(a, b)

    def test_mismatch_raises(self):
        real, shuf = synth(n_people=10, seed=7)
        with self.assertRaises(ValueError):
            R.cluster_bootstrap_delta(real, shuf[:-1], "mrr", n_resamples=10)
        bad = [dict(r) for r in shuf]
        bad[0]["item_id"] = "zzz"
        with self.assertRaises(ValueError):
            R.cluster_bootstrap_delta(real, bad, "mrr", n_resamples=10)
        with self.assertRaises(ValueError):
            R.cluster_bootstrap_delta(real, shuf, "auc", n_resamples=10)


class GoNoGoTests(unittest.TestCase):
    def good(self):
        d = dict(delta=0.04, ci_low=0.02, ci_high=0.06, p_value=0.0005)
        return dict(
            task="task_b",
            overall_delta=d,
            low_fame_delta=dict(delta=0.03),
            sanity_delta=dict(delta=-0.002, ci_low=-0.01, ci_high=0.006, p_value=0.7),
        )

    def test_go(self):
        r = R.go_no_go(**self.good())
        self.assertEqual(r["verdict"], "GO")
        self.assertEqual(r["reasons"], [])
        self.assertTrue(all(c["passed"] for c in r["criteria"].values()))
        json.dumps(R.to_jsonable(r))

    def _fail(self, mutate, key):
        kw = self.good()
        mutate(kw)
        r = R.go_no_go(**kw)
        self.assertEqual(r["verdict"], "NO_GO")
        self.assertFalse(r["criteria"][key]["passed"])
        others = [k for k, c in r["criteria"].items() if k != key and c["passed"] is not True]
        self.assertEqual(others, [])
        self.assertTrue(r["reasons"])

    def test_fail_threshold(self):
        def m(kw):
            kw["overall_delta"] = dict(delta=0.015, ci_low=0.01, ci_high=0.02, p_value=0.001)
        self._fail(m, "delta_threshold")

    def test_fail_ci(self):
        def m(kw):
            kw["overall_delta"]["ci_low"] = 0.0
        self._fail(m, "ci_lower_bound")

    def test_fail_p(self):
        def m(kw):
            kw["overall_delta"]["p_value"] = 0.01
        self._fail(m, "p_value")

    def test_fail_low_fame(self):
        def m(kw):
            kw["low_fame_delta"] = dict(delta=-0.001)
        self._fail(m, "low_fame_persistence")

    def test_fail_sanity(self):
        def m(kw):
            kw["sanity_delta"] = dict(delta=0.02, ci_low=0.005, ci_high=0.035, p_value=0.001)
        self._fail(m, "sanity_shuffled_vs_controls")

    def test_sanity_shuffled_underperforms_passes(self):
        kw = self.good()
        kw["sanity_delta"] = dict(delta=-0.02, ci_low=-0.035, ci_high=-0.005, p_value=0.999)
        r = R.go_no_go(**kw)
        self.assertEqual(r["verdict"], "GO")
        self.assertTrue(r["criteria"]["sanity_shuffled_vs_controls"]["passed"])

    def test_sanity_nonsignificant_positive_passes(self):
        for sanity in (
            dict(delta=0.004, ci_low=-0.002, ci_high=0.010, p_value=0.005),
            dict(delta=0.004, ci_low=0.001, ci_high=0.007, p_value=0.01),
        ):
            kw = self.good()
            kw["sanity_delta"] = sanity
            r = R.go_no_go(**kw)
            self.assertEqual(r["verdict"], "GO")
            self.assertTrue(r["criteria"]["sanity_shuffled_vs_controls"]["passed"])

    def test_sanity_unavailable_fails_closed(self):
        for sanity in (None, dict(delta=float("nan"), ci_low=0.0, ci_high=0.0, p_value=0.5)):
            kw = self.good()
            kw["sanity_delta"] = sanity
            r = R.go_no_go(**kw)
            self.assertEqual(r["verdict"], "NO_GO")
            self.assertFalse(r["criteria"]["sanity_shuffled_vs_controls"]["passed"])
            self.assertIn("sanity_check_unavailable", r["reasons"])

    def test_low_fame_unavailable(self):
        for lf in (None, dict(delta=None, skipped="too_few_items")):
            kw = self.good()
            kw["low_fame_delta"] = lf
            r = R.go_no_go(**kw)
            self.assertEqual(r["verdict"], "NO_GO")
            self.assertIsNone(r["criteria"]["low_fame_persistence"]["passed"])
            self.assertIn("low_fame_slice_unavailable", r["reasons"])

    def test_task_thresholds(self):
        kw = self.good()
        kw["task"] = "task_a"
        kw["overall_delta"] = dict(delta=0.022, ci_low=0.01, ci_high=0.03, p_value=0.001)
        self.assertEqual(R.go_no_go(**kw)["verdict"], "NO_GO")
        kw["overall_delta"]["delta"] = 0.026
        self.assertEqual(R.go_no_go(**kw)["verdict"], "GO")


class SliceAndJsonTests(unittest.TestCase):
    def test_slice_breakdown_keys(self):
        real, shuf = synth(n_people=300, seed=8, signal=1.0)
        ctrl, _ = synth(n_people=300, seed=8, signal=0.0)
        out = R.slice_breakdown(
            {"real": real, "shuffled": shuf, "controls_only": ctrl},
            primary_metric="mrr",
            n_resamples=200,
        )
        expected = [
            "overall",
            "rodden_rating=AA",
            "rodden_rating=A",
            "is_low_fame=True",
            "is_low_fame=False",
            "has_layer3=True",
            "has_layer3=False",
            "domain_id=career_10h",
            "domain_id=love_7h",
            "target_event_type=marriage",
            "target_event_type=job",
            "date_precision=day",
            "date_precision=month",
            "date_precision=year",
        ]
        for k in expected:
            self.assertIn(k, out)
        self.assertEqual(set(out["overall"]["runs"]), {"real", "shuffled", "controls_only"})
        self.assertGreater(out["overall"]["delta"]["delta"], 0)
        json.dumps(R.to_jsonable(out))

    def test_too_few_items(self):
        real, shuf = synth(n_people=20, seed=9)
        out = R.slice_breakdown(
            {"real": real, "shuffled": shuf}, primary_metric="mrr", n_resamples=50, min_items=10_000
        )
        self.assertIsNone(out["overall"]["delta"])
        self.assertEqual(out["overall"]["skipped"], "too_few_items")
        self.assertIn("brier", out["overall"]["runs"]["real"])

    def test_task_a_subtype_slices(self):
        recs = [
            rec(f"i{i}", f"p{i}", [0.6, 0.4], i % 2, task="task_a", subtype="A1_polarity" if i % 2 else "A2_domain")
            for i in range(40)
        ]
        out = R.slice_breakdown({"real": recs, "shuffled": recs}, primary_metric="accuracy", n_resamples=50, min_items=5)
        self.assertIn("subtype=A1_polarity", out)
        self.assertIn("subtype=A2_domain", out)

    def test_to_jsonable(self):
        obj = {"a": np.float64(1.5), "b": float("nan"), "c": np.int64(3), "d": [np.bool_(True), np.array([1.0, np.nan])]}
        j = R.to_jsonable(obj)
        self.assertEqual(j, {"a": 1.5, "b": None, "c": 3, "d": [True, [1.0, None]]})
        json.dumps(j)


if __name__ == "__main__":
    unittest.main()
