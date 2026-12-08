"""Acceptance tests for the multi-tradition probe runner and the univariate rule suite (LLD P1/P4).

Synthetic cohorts only. The injected-signal provider is a deterministic hash score of
(subject.person_id, eval_date); in the "signal" world the true Task B window is the argmax of
that score for the REAL subject, so the real chart is informative and the partner chart (the
shuffled mode) is not. In the null world labels are hash-random.
"""

import copy
import datetime
import hashlib
import importlib
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

from astrosoft_dataset.eval.astro_protocol import BirthRef
from astrosoft_dataset.eval.baselines import WINDOW_KEYS
from astrosoft_dataset.eval.domains import DOMAINS, EVENT_TYPE_TO_DOMAIN
from astrosoft_dataset.probe import run_tradition_probe as R
from astrosoft_dataset.probe import univariate_rules as U
from astrosoft_dataset.probe.features import CONTROL_FEATURES

PARAMS = {
    "n_estimators": 150, "learning_rate": 0.1, "num_leaves": 15, "min_child_samples": 8,
    "early_stopping_rounds": 20, "n_jobs": 1,
}
N_RESAMPLES = 500
B_TYPES = ("marriage", "career_milestone", "health_illness")
N_PEOPLE = {"train": 300, "dev": 150, "test": 40}
ITEMS_PER_PERSON = {"train": 2, "dev": 3, "test": 2}
KEYS = WINDOW_KEYS["task_b"]


def h(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def score(pid: str, date: str, salt: str = "") -> float:
    return h("score", salt, pid, date) / 2.0**64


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
            group.append({"pid": pid, "gender": "M" if j % 2 == 0 else "F",
                          "low_fame": j % 5 < 2, "layer3": j % 4 == 0,
                          "rating": "AA" if j % 3 else "A"})
        for j, p in enumerate(group):
            p["partner"] = group[(j + 1) % n]["pid"]
        people[split] = group
    return births, people


def windows(pid: str, births, k: int) -> dict:
    b = births[pid].birth_date
    ages = [16.0 + 9.0 * s + (h("age", pid, k, s) % 40) / 10.0 for s in range(5)]
    order = sorted(range(5), key=lambda s: h("ord", pid, k, s))
    wins = {}
    for slot, s in zip(KEYS, order):
        mid = b + datetime.timedelta(days=int(ages[s] * 365.25))
        wins[slot] = {"start_date": (mid - datetime.timedelta(days=182)).isoformat(),
                      "end_date": (mid + datetime.timedelta(days=182)).isoformat(),
                      "midpoint": mid.isoformat(), "age_mid": round(ages[s], 4)}
    return wins


def make_items(births, people, injected: bool, splits=("train", "dev", "test")) -> dict:
    out: dict[str, list[dict]] = {s: [] for s in splits}
    for split in splits:
        for p in people[split]:
            for k in range(ITEMS_PER_PERSON[split]):
                etype = B_TYPES[h("et", p["pid"], k) % len(B_TYPES)]
                wins = windows(p["pid"], births, k)
                if injected:
                    true = max(KEYS, key=lambda s: score(p["pid"], wins[s]["midpoint"][:10]))
                else:
                    true = KEYS[h("true", p["pid"], k) % 5]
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


class FakeProvider(R.FeatureProvider):
    name = "fake"
    names = ("fk_score", "fk_aux")
    version = "fake-v1"

    def extract(self, subject, eval_date, domain_id, event_type):
        return [score(subject.person_id, eval_date), score(subject.person_id, eval_date, "aux")]


class Fixture:
    @classmethod
    def build(cls):
        if hasattr(cls, "births"):
            return
        cls.births, cls.people = make_cohort()
        cls.signal = make_items(cls.births, cls.people, True)
        cls.null = make_items(cls.births, cls.people, False)
        cls.provider = FakeProvider()
        cls.tmp = tempfile.TemporaryDirectory()
        kw = dict(params=PARAMS, n_resamples=N_RESAMPLES, min_domain_train=10**9)
        cls.out = Path(cls.tmp.name) / "probe"
        cls.rep_signal = R.run_tradition_probe(
            {"task_b": {s: cls.signal[s] for s in ("train", "dev")}}, cls.births, cls.provider,
            outdir=cls.out, **kw)
        cls.rep_null = R.run_tradition_probe(
            {"task_b": {s: cls.null[s] for s in ("train", "dev")}}, cls.births, cls.provider,
            **kw)


def setUpModule():
    Fixture.build()


def runs(rep, mode):
    return rep[mode]["experiments"]["task_b_pooled"]["slices"]["overall"]["runs"]


# --------------------------------------------------------------------------
# Real tradition modules: P1 / P2 / P3 contract checks
# --------------------------------------------------------------------------
PREFIX = {"jaimini": "j", "varshaphal": "v", "kp": "kp", "western_modern": "w",
          "hellenistic": "h", "bazi": "bz"}
RULES = {
    "jaimini": ("jr_marriage_ul_dk", "jr_career_a10_amk", "jr_health_gk_8h"),
    "varshaphal": ("vr_muntha_dusthana", "vr_ithasala_lagna_7l", "vr_ithasala_lagna_10l",
                   "vr_vivaha_saham", "vr_karma_saham"),
    "kp": ("kpr_md_ad_2_7_11", "kpr_md_ad_2_6_10_11", "kpr_md_ad_6_8_12"),
    "western_modern": (("wm_saturn_hard_target_health", "wm_outer_hard_7h_marriage",
                        "wm_jupiter_soft_career", "wm_sr_angle_on_natal")
                       + tuple(f"wm_prog_sun_moon_hit__{d}" for d in DOMAINS)
                       + tuple(f"wm_sa_hard_target__{d}" for d in DOMAINS)),
    "hellenistic": (tuple(f"hl_prof_target_house__{d}" for d in DOMAINS)
                    + ("hl_zrs_peak_career", "hl_zrf_peak_health", "hl_zrf_lb")),
    "bazi": ("bzr_spouse_palace_trigger", "bzr_spouse_star_m", "bzr_spouse_star_f",
             "bzr_spouse_palace_clash", "bzr_officer_star", "bzr_day_clash_or_fanyin",
             "bzr_clash_or_punish_day_month"),
}
# Univariate rules added for the Western / Hellenistic traditions (LLD section 5).
NEW_RULES = ("wm_saturn_hard_target_health", "wm_outer_hard_7h_marriage",
             "wm_jupiter_soft_career", "wm_prog_sun_moon_hit_pooled", "wm_sa_hard_target_pooled",
             "wm_sr_angle_on_natal_pooled", "hl_prof_target_house_pooled", "hl_zrs_peak_career",
             "hl_zrf_peak_health", "hl_zrf_lb_pooled")
# Univariate rules added for the BaZi tradition (chinese_bazi_lld section 4).
BAZI_RULES = ("bzr_spouse_palace_trigger_marriage", "bzr_spouse_star_marriage",
              "bzr_spouse_palace_clash_divorce", "bzr_officer_star_career",
              "bzr_day_clash_or_fanyin_health", "bzr_clash_or_punish_legal")
# all_combined as it was before BaZi was registered (must stay byte-identical).
COMBINED_VERSION_MOCK = ("parashari_compact:parashari-compact-v1/mock-astro-engine"
                         "+jaimini:jaimini-v1+varshaphal:varshaphal-v1+kp:kp-v1")
SPLITS_FILE = Path(__file__).resolve().parents[1] / "data" / "eval" / "splits.jsonl"


def _require(*modules: str) -> None:
    for name in modules:
        if importlib.util.find_spec(f"astrosoft_dataset.{name}") is None:
            raise unittest.SkipTest(f"astrosoft_dataset.{name} does not exist yet")


def _module(tradition: str):
    name = f"astrosoft_dataset.probe.{R._TRADITION_MODULES[tradition][0]}"
    if importlib.util.find_spec(name) is None:
        raise unittest.SkipTest(f"{name} does not exist yet")
    return importlib.import_module(name)


class TestTraditionModules(unittest.TestCase):
    def _check(self, tradition: str):
        mod = _module(tradition)
        names = tuple(mod.FEATURE_NAMES)
        self.assertEqual(len(set(names)), len(names), "duplicate feature names")
        self.assertEqual({n.split("_")[0] for n in names}, {PREFIX[tradition]})
        self.assertFalse(set(names) & set(CONTROL_FEATURES))
        self.assertFalse(set(names) & set(R.PARASHARI_COMPACT_NAMES))
        self.assertEqual(tuple(mod.RULE_NAMES), RULES[tradition])
        births, people = Fixture.births, Fixture.people
        items = Fixture.signal["train"][:6] + Fixture.signal["dev"][:3]
        prov = R._TraditionProvider(tradition, None)
        try:
            self.assertEqual(prov.names, names)
            real = R.extract_rows(prov, "task_b", items, births, "real")
            shuf = R.extract_rows(prov, "task_b", items, births, "shuffled")
            acts = prov._f.rule_activations(births[items[0]["person_id"]],
                                            items[0]["windows"]["W1"]["midpoint"][:10])
        finally:
            prov.close()
        self.assertEqual(real.shape, (len(items) * 5, 4 + len(names)))
        self.assertEqual(shuf.shape, real.shape)
        np.testing.assert_array_equal(real[:, :4], shuf[:, :4])   # identical controls
        self.assertTrue(np.isfinite(real).all() and np.isfinite(shuf).all())
        self.assertEqual(set(acts), set(RULES[tradition]))
        self.assertTrue(all(v in (0, 1) for v in acts.values()))

    def test_jaimini(self):
        self._check("jaimini")

    def test_varshaphal(self):
        self._check("varshaphal")

    def test_kp(self):
        self._check("kp")

    def test_western_modern(self):
        self._check("western_modern")

    def test_hellenistic(self):
        self._check("hellenistic")

    def test_bazi(self):
        _require("eval.bazi")
        self._check("bazi")
        self.assertTrue(_module("bazi").NEEDS_GENDER)
        self.assertEqual(len(_module("bazi").FEATURE_NAMES), 28)

    def test_all_combined_is_vedic_only(self):
        self.assertEqual(R._COMBINED_TRADITIONS, ("jaimini", "varshaphal", "kp"))
        prov = R.build_provider(R.ProviderSpec("all_combined", engine="mock"))
        try:
            names = set(prov.names)
        finally:
            prov.close()
        expected = set(R.PARASHARI_COMPACT_NAMES)
        for t in ("jaimini", "varshaphal", "kp"):
            expected |= set(_module(t).FEATURE_NAMES)
        self.assertEqual(names, expected)
        self.assertFalse(any(n.startswith(("w_", "h_", "bz_")) for n in names))

    def test_all_combined_unchanged_by_bazi(self):
        self.assertEqual(R.TRADITIONS[-2:], ("bazi", "all_combined"))
        self.assertIn("bazi", R._TRADITION_MODULES)
        self.assertNotIn("bazi", R._COMBINED_TRADITIONS)
        prov = R.build_provider(R.ProviderSpec("all_combined", engine="mock"))
        try:
            names, version = prov.names, prov.version
            parts = [p.name for p in prov.parts]
            needs_gender = prov.needs_gender
        finally:
            prov.close()
        self.assertEqual(parts, ["parashari_compact", "jaimini", "varshaphal", "kp"])
        want = tuple(R.PARASHARI_COMPACT_NAMES)
        for t in ("jaimini", "varshaphal", "kp"):
            want += tuple(_module(t).FEATURE_NAMES)
        self.assertEqual(names, want)                      # same columns, same order
        self.assertEqual(version, COMBINED_VERSION_MOCK)
        self.assertFalse(needs_gender)
        self.assertFalse(any(n.startswith("bz") for n in names))

    def test_no_cross_tradition_collisions(self):
        allnames = list(R.PARASHARI_COMPACT_NAMES)
        for t in R._TRADITION_MODULES:
            allnames += list(_module(t).FEATURE_NAMES)
        self.assertEqual(len(set(allnames)), len(allnames))


class TestParashariCompact(unittest.TestCase):
    def test_compact_provider_on_mock_engine(self):
        from astrosoft_dataset.eval.astro_protocol import MockAstroEngine

        prov = R.ParashariCompactProvider(MockAstroEngine())
        self.assertTrue(25 <= len(prov.names) <= 35)
        self.assertTrue(all(n.startswith("p_") for n in prov.names))
        items = Fixture.signal["train"][:4]
        real = R.extract_rows(prov, "task_b", items, Fixture.births, "real")
        shuf = R.extract_rows(prov, "task_b", items, Fixture.births, "shuffled")
        self.assertEqual(real.shape[1], 4 + len(prov.names))
        np.testing.assert_array_equal(real[:, :4], shuf[:, :4])
        self.assertTrue(np.isfinite(real).all())


# --------------------------------------------------------------------------
# Synthetic signal / null gates
# --------------------------------------------------------------------------
class TestSignalVsNull(unittest.TestCase):
    def test_controls_identical_in_real_and_shuffled(self):
        items = Fixture.signal["train"][:20]
        a = R.extract_rows(Fixture.provider, "task_b", items, Fixture.births, "real")
        b = R.extract_rows(Fixture.provider, "task_b", items, Fixture.births, "shuffled")
        np.testing.assert_array_equal(a[:, :4], b[:, :4])
        self.assertFalse(np.array_equal(a[:, 4:], b[:, 4:]))

    def test_injected_signal_residual_is_go(self):
        rep = Fixture.rep_signal
        r = runs(rep, "residual")
        print(f"\nresidual MRR real={r['real']['mrr']:.4f} shuffled={r['shuffled']['mrr']:.4f} "
              f"controls_only={r['controls_only']['mrr']:.4f}")
        self.assertGreater(r["real"]["mrr"] - r["shuffled"]["mrr"], 0.05)
        gate = rep["residual"]["experiments"]["task_b_pooled"]["gate"]
        for name in ("delta_threshold", "ci_lower_bound", "p_value", "low_fame_persistence",
                     "sanity_shuffled_vs_controls"):
            self.assertTrue(gate["criteria"][name]["passed"], (name, gate))
        self.assertEqual(gate["verdict"], "GO")
        self.assertEqual(rep["residual"]["verdict"]["overall"], "GO")

    def test_injected_signal_standard_is_go(self):
        self.assertEqual(Fixture.rep_signal["standard"]["verdict"]["overall"], "GO")

    def test_residual_controls_only_is_init_only(self):
        # controls_only predictions are identical between modes (init-only dev scores)
        s, r = runs(Fixture.rep_signal, "standard"), runs(Fixture.rep_signal, "residual")
        self.assertAlmostEqual(s["controls_only"]["mrr"], r["controls_only"]["mrr"], places=9)

    def test_null_is_no_go_in_both_modes(self):
        for mode in ("standard", "residual"):
            self.assertEqual(Fixture.rep_null[mode]["verdict"]["overall"], "NO_GO", mode)

    def test_report_files_and_summary(self):
        out = Fixture.out
        rep = json.loads((out / "fake" / "probe_report.json").read_text())
        self.assertEqual(rep["meta"]["tradition"], "fake")
        self.assertEqual(rep["meta"]["feature_names"], ["fk_score", "fk_aux"])
        self.assertTrue(list((out / "fake" / "predictions" / "residual").glob("*_real.jsonl")))
        self.assertTrue(list((out / "fake" / "features").glob("task_b_train_real_*.npy")))
        summ = json.loads((out / "multi_tradition_summary.json").read_text())
        e = summ["traditions"]["fake"]["modes"]["residual"]["task_b_pooled"]
        for k in ("n_dev_items", "primary_metric", "real", "shuffled", "controls_only", "delta",
                  "ci_low", "ci_high", "p_value", "low_fame_delta", "verdict",
                  "best_iterations"):
            self.assertIn(k, e)
        self.assertEqual(e["verdict"], "GO")

    def test_feature_cache_reused(self):
        calls = []

        class Counting(FakeProvider):
            def extract(self, *a, **k):
                calls.append(1)
                return super().extract(*a, **k)

        with tempfile.TemporaryDirectory() as d:
            kw = dict(params=PARAMS, n_resamples=50, min_domain_train=10**9,
                      feature_cache_dir=d, modes=("standard",))
            data = {"task_b": {s: Fixture.signal[s][:60] for s in ("train", "dev")}}
            R.run_tradition_probe(data, Fixture.births, Counting(), **kw)
            n1 = len(calls)
            R.run_tradition_probe(data, Fixture.births, Counting(), **kw)
            self.assertGreater(n1, 0)
            self.assertEqual(len(calls), n1)


# --------------------------------------------------------------------------
# Gender plumbing (needs_gender providers, BaZi)
# --------------------------------------------------------------------------
class GenderProvider(R.FeatureProvider):
    """Gender-needing fake: its score is salted with the gender it is given (and it records it)."""

    name = "fake_gender"
    names = ("fg_score", "fg_aux")
    version = "fake-gender-v1"
    needs_gender = True

    def __init__(self):
        self.seen: list[tuple[str, str]] = []

    def extract(self, subject, eval_date, domain_id, event_type, gender=None):
        if gender is None:
            raise ValueError("gender is required")
        self.seen.append((subject.person_id, gender))
        return [score(subject.person_id, eval_date, "g" + gender),
                score(subject.person_id, eval_date, "aux")]


def gendered_signal(splits=("train", "dev")) -> dict:
    """Copy of the signal cohort whose true window is the argmax of the GENDER-salted score of
    the real subject: only a provider that receives the item's own gender can see it."""
    out = {}
    for s in splits:
        out[s] = copy.deepcopy(Fixture.signal[s])
        for it in out[s]:
            it["ground_truth"]["true_window"] = max(
                KEYS, key=lambda k: score(it["person_id"], it["windows"][k]["midpoint"][:10],
                                          "g" + it["gender"]))
    return out


class TestGenderPlumbing(unittest.TestCase):
    def test_base_provider_defaults(self):
        self.assertFalse(R.FeatureProvider.needs_gender)
        self.assertFalse(FakeProvider().needs_gender)
        self.assertFalse(R.ParashariCompactProvider.needs_gender)

    def test_item_gender_passed_in_both_modes(self):
        items = Fixture.signal["train"][:20]
        gender_of = {p["pid"]: p["gender"] for g in Fixture.people.values() for p in g}
        for mode in ("real", "shuffled"):
            prov = GenderProvider()
            R.extract_rows(prov, "task_b", items, Fixture.births, mode)
            want = [(it["person_id"] if mode == "real" else it["shuffled_partner_id"],
                     it["gender"]) for it in items for _ in KEYS]
            self.assertEqual(prov.seen, want, mode)
        # The synthetic cohort pairs opposite genders, so in shuffled mode the gender seen is
        # demonstrably the item's (person's), not the subject's (partner's).
        self.assertTrue(all(gender_of[pid] != g for pid, g in prov.seen))

    def test_four_arg_provider_never_gets_gender(self):
        class Strict(R.FeatureProvider):
            name, names, version = "strict", ("s_a",), "v1"

            def extract(self, subject, eval_date, domain_id, event_type):   # no gender, no **kw
                return [1.0]

        items = Fixture.signal["train"][:5]
        for mode in ("real", "shuffled"):
            m = R.extract_rows(Strict(), "task_b", items, Fixture.births, mode)
            self.assertEqual(m.shape, (25, 5))

        class Duck:   # not a FeatureProvider subclass, no needs_gender attribute at all
            name, names, version = "duck", ("d_a",), "v1"

            def extract(self, subject, eval_date, domain_id, event_type):
                return [2.0]

        self.assertEqual(R.extract_rows(Duck(), "task_b", items, Fixture.births, "real").shape,
                         (25, 5))

    def test_tradition_provider_forwards_gender_only_when_declared(self):
        calls: list[dict] = []

        def fake_module(needs: bool | None):
            class Feats:
                def __init__(self, cache_path=None):
                    pass

                def window_features(self, subject, eval_date, **kw):
                    calls.append(kw)
                    return [0.0]

                def close(self):
                    pass

            mod = types.ModuleType("astrosoft_dataset.probe._fake_gender_mod")
            mod.FEATURE_NAMES, mod.FEATURE_VERSION, mod.Feats = ("zz_a",), "zz-v1", Feats
            if needs is not None:
                mod.NEEDS_GENDER = needs
            return mod

        subject = Fixture.births[Fixture.signal["train"][0]["person_id"]]
        for needs, want_keys in ((True, {"domain_id", "event_type", "gender"}),
                                 (False, {"domain_id", "event_type"}),
                                 (None, {"domain_id", "event_type"})):
            calls.clear()
            with mock.patch.dict(sys.modules, {"astrosoft_dataset.probe._fake_gender_mod":
                                               fake_module(needs)}), \
                    mock.patch.dict(R._TRADITION_MODULES, {"zz": ("_fake_gender_mod", "Feats")}):
                prov = R._TraditionProvider("zz", None)
                self.assertEqual(prov.needs_gender, bool(needs))
                R._extract(prov, subject, "2000-01-01", "career_10h", None, "F")
                prov.extract(subject, "2000-01-01", "career_10h", None)   # 4-arg call still fine
            self.assertEqual(set(calls[0]), want_keys)
            self.assertEqual(calls[0].get("gender"), "F" if needs else None)

    def test_combined_provider_routes_gender_per_part(self):
        g, f = GenderProvider(), FakeProvider()
        comb = R.CombinedProvider([f, g], name="mix")
        self.assertTrue(comb.needs_gender)
        self.assertFalse(R.CombinedProvider([f], name="plain").needs_gender)
        items = Fixture.signal["train"][:3]
        m = R.extract_rows(comb, "task_b", items, Fixture.births, "shuffled")
        self.assertEqual(m.shape, (15, 4 + 4))
        self.assertEqual([x[1] for x in g.seen], [it["gender"] for it in items for _ in KEYS])

    def test_cache_key_depends_on_item_gender(self):
        items = Fixture.signal["train"][:4]
        flipped = copy.deepcopy(items)
        flipped[0]["gender"] = "F" if flipped[0]["gender"] == "M" else "M"
        b = R._FeatureBuilder(GenderProvider(), Fixture.births, cache_dir=None, rebuild=False,
                              log=lambda m: None)
        self.assertNotEqual(b.cache_key("task_b", "train", items, "real"),
                            b.cache_key("task_b", "train", flipped, "real"))

    def test_gendered_injected_signal_residual_is_go(self):
        data = {"task_b": gendered_signal()}
        kw = dict(params=PARAMS, n_resamples=N_RESAMPLES, min_domain_train=10**9,
                  modes=("residual",))
        rep = R.run_tradition_probe(data, Fixture.births, GenderProvider(), **kw)
        r = runs(rep, "residual")
        print(f"\ngendered residual MRR real={r['real']['mrr']:.4f} "
              f"shuffled={r['shuffled']['mrr']:.4f} controls_only={r['controls_only']['mrr']:.4f}")
        self.assertGreater(r["real"]["mrr"] - r["shuffled"]["mrr"], 0.05)
        gate = rep["residual"]["experiments"]["task_b_pooled"]["gate"]
        for name in ("delta_threshold", "ci_lower_bound", "p_value", "low_fame_persistence",
                     "sanity_shuffled_vs_controls"):
            self.assertTrue(gate["criteria"][name]["passed"], (name, gate))
        self.assertEqual(gate["verdict"], "GO")
        self.assertEqual(rep["residual"]["verdict"]["overall"], "GO")
        # The same world is invisible to a provider that is not told the gender.
        blind = R.run_tradition_probe(data, Fixture.births, FakeProvider(), **kw)
        self.assertEqual(blind["residual"]["verdict"]["overall"], "NO_GO")

    def test_gender_provider_test_split_stays_sealed(self):
        class Poison(list):
            def __iter__(self):
                raise AssertionError("test split was read")

            def __len__(self):
                raise AssertionError("test split was read")

        data = {"task_b": {"train": Fixture.signal["train"][:80], "dev": Fixture.signal["dev"][:40],
                           "test": Poison()}}
        rep = R.run_tradition_probe(data, Fixture.births, GenderProvider(), params=PARAMS,
                                    n_resamples=50, min_domain_train=10**9, modes=("standard",))
        self.assertNotIn("test", rep)
        self.assertFalse(rep["meta"]["eval_test"])

    def test_real_splits_pair_same_gender_partners(self):
        """Leak-freeness of passing item["gender"] for the partner chart (LLD section 5)."""
        if not SPLITS_FILE.exists():
            self.skipTest(f"{SPLITS_FILE} not present")
        gender: dict[str, str] = {}
        partner: dict[str, str] = {}
        with SPLITS_FILE.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    gender[r["person_id"]] = r["gender"]
                    if r.get("shuffled_partner_id") is not None:
                        partner[r["person_id"]] = r["shuffled_partner_id"]
        self.assertGreater(len(partner), 0)
        missing = [p for p, q in partner.items() if q not in gender]
        self.assertEqual(missing, [])
        bad = [(p, q) for p, q in partner.items() if gender[p] != gender[q]]
        self.assertEqual(bad, [])
        self.assertTrue(set(gender.values()) <= {"M", "F"}, set(gender.values()))


class TestBaZiWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _require("eval.bazi", "probe.features_bazi")

    def test_selectable_alone_with_gender(self):
        prov = R.build_provider(R.ProviderSpec("bazi"))
        try:
            self.assertEqual(prov.name, "bazi")
            self.assertEqual(prov.version, "bazi-v1")
            self.assertTrue(prov.needs_gender)
            self.assertEqual(len(prov.names), 28)
            self.assertTrue(all(n.startswith("bz_") for n in prov.names))
            items = Fixture.signal["train"][:40] + Fixture.signal["dev"][:20]
            real = R.extract_rows(prov, "task_b", items, Fixture.births, "real")
            shuf = R.extract_rows(prov, "task_b", items, Fixture.births, "shuffled")
            subject = Fixture.births[items[0]["person_id"]]
            with self.assertRaises(ValueError):
                prov.extract(subject, "2000-06-01", "career_10h", None)   # gender missing
        finally:
            prov.close()
        self.assertEqual(real.shape, (len(items) * 5, 4 + 28))
        np.testing.assert_array_equal(real[:, :4], shuf[:, :4])          # identical controls
        self.assertTrue(np.isfinite(real).all() and np.isfinite(shuf).all())
        self.assertFalse(np.array_equal(real[:, 4:], shuf[:, 4:]))

    def test_extract_matches_module_with_item_gender(self):
        mod = _module("bazi")
        feats = mod.BaZiFeatures(None)
        prov = R._TraditionProvider("bazi", None)
        try:
            items = Fixture.signal["dev"][:6]
            for mode in ("real", "shuffled"):
                got = R.extract_rows(prov, "task_b", items, Fixture.births, mode)[:, 4:]
                want = []
                for it in items:
                    dom, etype = R.route_inputs("task_b", it)
                    for k in KEYS:
                        subject, date = R.window_subject(it, k, mode, Fixture.births)
                        want.append(feats.window_features(subject, date, domain_id=dom,
                                                          event_type=etype, gender=it["gender"]))
                np.testing.assert_array_equal(got, np.asarray(want, dtype=np.float32))
        finally:
            prov.close()
            feats.close()

    def test_cli_runs_bazi_and_does_not_open_test_files(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            births, people = Fixture.births, Fixture.people
            items = {s: Fixture.signal[s][:30] for s in ("train", "dev")}
            for s in ("train", "dev"):
                (d / "tasks" / s).mkdir(parents=True)
                (d / "tasks" / s / "task_b.jsonl").write_text(
                    "\n".join(json.dumps(i) for i in items[s]))
            (d / "tasks" / "test").mkdir()
            (d / "tasks" / "test" / "task_b.jsonl").write_text("NOT JSON {{{ sealed")
            pids = {i["person_id"] for v in items.values() for i in v}
            pids |= {i["shuffled_partner_id"] for v in items.values() for i in v}
            (d / "timelines.jsonl").write_text("\n".join(json.dumps({
                "person_id": p, "gender": "M", "events": [],
                "birth": {"utc_iso": births[p].birth_utc_iso, "lat": births[p].lat,
                          "lon": births[p].lon}}) for p in sorted(pids)))
            split_of = {p["pid"]: s for s, g in people.items() for p in g}
            (d / "splits.jsonl").write_text("\n".join(
                json.dumps({"person_id": p, "split": split_of[p]}) for p in sorted(pids)))
            rc = R.main(["--tradition", "bazi", "--mode", "standard",
                         "--timelines", str(d / "timelines.jsonl"),
                         "--tasks-dir", str(d / "tasks"), "--splits", str(d / "splits.jsonl"),
                         "--outdir", str(d / "out"), "--tasks", "b", "--workers", "1",
                         "--n-resamples", "20", "--n-jobs", "1"])
            self.assertEqual(rc, 0)
            rep = json.loads((d / "out" / "bazi" / "probe_report.json").read_text())
            self.assertEqual(rep["meta"]["tradition"], "bazi")
            self.assertEqual(rep["meta"]["feature_version"], "bazi-v1")
            self.assertEqual(rep["meta"]["n_features"], 28)
            self.assertFalse(rep["meta"]["eval_test"])
            self.assertNotIn("test", rep)

    def test_univariate_rules_on_real_bazi_source(self):
        items = Fixture.signal["train"][:60] + Fixture.signal["dev"][:30]
        src = U.ModuleRuleSource("bazi", None)
        try:
            self.assertEqual(src.rule_names, RULES["bazi"])
            rules = [r for r in U.default_rules() if r.tradition == "bazi"]
            rep = U.run_univariate(items, Fixture.births, rules, {"bazi": src}, n_resamples=50)
        finally:
            src.close()
        by = {r["name"]: r for r in rep["rules"]}
        self.assertEqual(set(by), set(BAZI_RULES))
        n_marriage = sum(i["target_event_type"] == "marriage" for i in items)
        self.assertEqual(by["bzr_spouse_star_marriage"]["n_items"], n_marriage)
        self.assertEqual(by["bzr_spouse_palace_trigger_marriage"]["n_items"], n_marriage)
        for name in ("bzr_spouse_star_marriage", "bzr_officer_star_career",
                     "bzr_day_clash_or_fanyin_health"):
            self.assertTrue(0.0 <= by[name]["base_rate"] <= 1.0, by[name])


# --------------------------------------------------------------------------
# Residual plumbing
# --------------------------------------------------------------------------
class TestResidualPlumbing(unittest.TestCase):
    def test_zero_tree_fallback_returns_init_exactly(self):
        init = np.array([0.3, -1.2, 2.5, 0.0])
        X = np.zeros((4, 2))
        np.testing.assert_array_equal(R.final_margin(None, X, init, 0), init)

        class Boom:
            def predict(self, *a, **k):
                raise AssertionError("must not predict with 0 trees")

        np.testing.assert_array_equal(R.final_margin(Boom(), X, init, 0), init)

    def test_final_margin_adds_init(self):
        class M:
            def predict(self, X, raw_score=True, num_iteration=None):
                return np.ones(len(X))

        np.testing.assert_allclose(R.final_margin(M(), np.zeros((3, 1)), np.array([1., 2., 3.]), 5),
                                   [2., 3., 4.])

    def test_oof_folds_are_person_grouped(self):
        items = Fixture.signal["train"]
        folds = R.oof_folds(items)
        self.assertEqual(set(folds), set(range(R.OOF_FOLDS)))
        by_person: dict[str, set] = {}
        for it, f in zip(items, folds):
            by_person.setdefault(it["person_id"], set()).add(int(f))
        self.assertTrue(all(len(v) == 1 for v in by_person.values()))
        for f in range(R.OOF_FOLDS):
            held = {p for p, v in by_person.items() if f in v}
            train = {p for p, v in by_person.items() if f not in v}
            self.assertFalse(held & train)
        np.testing.assert_array_equal(folds, R.oof_folds(items))  # deterministic

    def test_oof_raw_scores_cover_all_rows(self):
        items = sorted(Fixture.signal["train"], key=lambda i: (i["person_id"], i["item_id"]))[:200]
        base = {m: R.extract_rows(Fixture.provider, "task_b", items, Fixture.births, m)
                for m in ("real", "shuffled")}
        d = R.make_design("task_b", items, base, np.arange(len(items)), Fixture.provider.names)
        hp = {**R.DEFAULT_PARAMS, **PARAMS}
        oof = R.oof_raw_scores("rank", d, hp, rounds=10)
        self.assertEqual(oof.shape, (len(items) * 5,))
        self.assertTrue(np.isfinite(oof).all())
        self.assertGreater(np.std(oof), 0)

    def test_test_split_never_read_without_eval_test(self):
        class Poison(list):
            def __iter__(self):
                raise AssertionError("test split was read")

            def __len__(self):
                raise AssertionError("test split was read")

        data = {"task_b": {"train": Fixture.signal["train"][:80], "dev": Fixture.signal["dev"][:40],
                           "test": Poison()}}
        rep = R.run_tradition_probe(data, Fixture.births, Fixture.provider, params=PARAMS,
                                    n_resamples=50, min_domain_train=10**9, modes=("standard",))
        self.assertNotIn("test", rep)
        self.assertFalse(rep["meta"]["eval_test"])

    def test_eval_test_scores_test_split(self):
        data = {"task_b": {s: Fixture.signal[s] for s in ("train", "dev", "test")}}
        rep = R.run_tradition_probe(data, Fixture.births, Fixture.provider, params=PARAMS,
                                    n_resamples=50, min_domain_train=10**9, eval_test=True)
        for mode in ("standard", "residual"):
            self.assertIn("task_b_pooled", rep["test"][mode]["experiments"])

    def test_cli_does_not_open_test_files(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            births, people = Fixture.births, Fixture.people
            items = {s: Fixture.signal[s][:30] for s in ("train", "dev")}
            for s in ("train", "dev"):
                (d / "tasks" / s).mkdir(parents=True)
                (d / "tasks" / s / "task_b.jsonl").write_text(
                    "\n".join(json.dumps(i) for i in items[s]))
            (d / "tasks" / "test").mkdir()
            (d / "tasks" / "test" / "task_b.jsonl").write_text("NOT JSON {{{ sealed")
            pids = {i["person_id"] for v in items.values() for i in v}
            pids |= {i["shuffled_partner_id"] for v in items.values() for i in v}
            (d / "timelines.jsonl").write_text("\n".join(json.dumps({
                "person_id": p, "gender": "M", "events": [],
                "birth": {"utc_iso": births[p].birth_utc_iso, "lat": births[p].lat,
                          "lon": births[p].lon}}) for p in sorted(pids)))
            split_of = {p["pid"]: s for s, g in people.items() for p in g}
            (d / "splits.jsonl").write_text("\n".join(
                json.dumps({"person_id": p, "split": split_of[p]}) for p in sorted(pids)))
            rc = R.main(["--tradition", "parashari_compact", "--engine", "mock", "--mode",
                         "standard", "--timelines", str(d / "timelines.jsonl"),
                         "--tasks-dir", str(d / "tasks"), "--splits", str(d / "splits.jsonl"),
                         "--outdir", str(d / "out"), "--tasks", "b", "--workers", "1",
                         "--n-resamples", "20", "--n-jobs", "1"])
            self.assertEqual(rc, 0)
            self.assertTrue((d / "out" / "parashari_compact" / "probe_report.json").exists())


class TestSummaryMerge(unittest.TestCase):
    def test_merge_accumulates(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "multi_tradition_summary.json"
            R.merge_summary(p, "jaimini", {"feature_version": "v1"},
                            {"standard": {"task_b_pooled": {"verdict": "NO_GO", "delta": 0.0}}})
            R.merge_summary(p, "kp", {"feature_version": "kp-v1"},
                            {"residual": {"task_b_pooled": {"verdict": "GO"}}})
            R.merge_summary(p, "jaimini", {"n_features": 28},
                            {"residual": {"task_b_pooled": {"verdict": "NO_GO"}},
                             "standard": {"task_c": {"verdict": "NO_GO"}}})
            s = json.loads(p.read_text())["traditions"]
            self.assertEqual(set(s), {"jaimini", "kp"})
            self.assertEqual(s["jaimini"]["meta"], {"feature_version": "v1", "n_features": 28})
            self.assertEqual(set(s["jaimini"]["modes"]), {"standard", "residual"})
            self.assertEqual(set(s["jaimini"]["modes"]["standard"]), {"task_b_pooled", "task_c"})
            self.assertEqual(s["kp"]["modes"]["residual"]["task_b_pooled"]["verdict"], "GO")


# --------------------------------------------------------------------------
# Univariate rules
# --------------------------------------------------------------------------
class ScoreSource:
    """Fake tradition source: snapshot is the hash score of (subject, date)."""

    def snapshot(self, subject, eval_date):
        return {"hi": score(subject.person_id, eval_date), "noise": score(subject.person_id,
                eval_date, "n")}

    def close(self):
        pass


def _rules():
    always = lambda it: True  # noqa: E731
    return [
        U.Rule("always_on", "fake", "fires everywhere", always, lambda s, it: 1),
        U.Rule("injected", "fake", "fires on high real score", always,
               lambda s, it: int(s["hi"] > 0.8)),
        U.Rule("null", "fake", "independent noise", always, lambda s, it: int(s["noise"] > 0.5)),
    ]


class TestUnivariate(unittest.TestCase):
    def test_bh_known_vector(self):
        q = U.benjamini_hochberg([0.01, 0.04, 0.03, 0.005])
        np.testing.assert_allclose(q, [0.02, 0.04, 0.04, 0.02])
        self.assertEqual(U.benjamini_hochberg([]), [])
        q = U.benjamini_hochberg([0.9, 0.8])
        self.assertTrue(all(0 <= v <= 1 for v in q))

    def test_always_on_has_zero_d(self):
        items = Fixture.signal["train"][:50]
        data = U.compute_rule_data(items, Fixture.births, _rules(), {"fake": ScoreSource()})
        d = U.RuleData.d(data["always_on"].act_real, data["always_on"].labels)
        np.testing.assert_array_equal(d, np.zeros(len(items)))
        s = U.summarize_rule(_rules()[0], data["always_on"], 200)
        self.assertEqual(s["real_mean_d"], 0.0)
        self.assertEqual(s["paired_diff"], 0.0)
        self.assertEqual(s["p_value"], 1.0)

    def test_injected_detected_null_not(self):
        items = Fixture.signal["train"] + Fixture.signal["dev"]
        rep = U.run_univariate(items, Fixture.births, _rules(), {"fake": ScoreSource()},
                               n_resamples=N_RESAMPLES)
        by = {r["name"]: r for r in rep["rules"]}
        self.assertTrue(by["injected"]["significant"], by["injected"])
        self.assertGreater(by["injected"]["real_mean_d"], 0.1)
        self.assertLess(abs(by["injected"]["shuffled_mean_d"]), 0.1)
        self.assertGreater(by["injected"]["ci_low"], 0.0)
        self.assertFalse(by["null"]["significant"], by["null"])
        self.assertFalse(by["always_on"]["significant"])
        self.assertIn("injected", U.format_table(rep))

    def test_item_filter_and_skipped_tradition(self):
        rules = [U.Rule("m", "fake", "", lambda it: it["target_event_type"] == "marriage",
                        lambda s, it: 1),
                 U.Rule("x", "absent", "", lambda it: True, lambda s, it: 1)]
        items = Fixture.signal["dev"][:60]
        rep = U.run_univariate(items, Fixture.births, rules, {"fake": ScoreSource()},
                               n_resamples=50)
        self.assertEqual([r["name"] for r in rep["rules"]], ["m"])
        self.assertEqual(rep["rules"][0]["n_items"],
                         sum(i["target_event_type"] == "marriage" for i in items))
        self.assertEqual(rep["meta"]["skipped_traditions"], ["absent"])

    def test_parashari_rules_run_on_swisseph(self):
        items = Fixture.signal["dev"][:40]
        src = {"parashari": U.ParashariSwissEphSource()}
        rules = [r for r in U.default_rules() if r.tradition == "parashari"]
        rep = U.run_univariate(items, Fixture.births, rules, src, n_resamples=50)
        names = {r["name"] for r in rep["rules"]}
        self.assertIn("pa_dasha_lord_target_pooled", names)
        pooled = next(r for r in rep["rules"] if r["name"] == "pa_dasha_lord_target_pooled")
        self.assertEqual(pooled["n_items"], 40)
        self.assertTrue(0.0 < pooled["base_rate"] < 1.0)

    def test_default_rule_catalogue(self):
        names = [r.name for r in U.default_rules()]
        self.assertEqual(len(set(names)), len(names))
        for k in ("jr_marriage_ul_dk", "jr_career_a10_amk", "jr_health_gk_8h",
                  "vr_vivaha_saham", "vr_karma_saham", "kpr_md_ad_2_7_11",
                  "kpr_md_ad_2_6_10_11", "kpr_md_ad_6_8_12") + NEW_RULES + BAZI_RULES:
            self.assertIn(k, names)

    def test_bazi_rule_catalogue(self):
        self.assertEqual(U._MODULES["bazi"], ("features_bazi", "BaZiFeatures"))
        self.assertEqual(U._MODULES["bazi"], R._TRADITION_MODULES["bazi"])
        rules = [r for r in U.default_rules() if r.tradition == "bazi"]
        self.assertEqual(tuple(r.name for r in rules), BAZI_RULES)

        def item(etype, domain=None):
            return {"target_event_type": etype,
                    "target_domain_id": domain or EVENT_TYPE_TO_DOMAIN[etype]}

        probes = {
            "marriage": item("marriage"), "divorce": item("divorce_separation"),
            "career": item("career_milestone"), "health": item("health_illness"),
            "legal": item("x", "legal_crisis_6h_12h"),
        }
        applies = {r.name: {k for k, it in probes.items() if r.item_filter(it)} for r in rules}
        self.assertEqual(applies, {
            "bzr_spouse_palace_trigger_marriage": {"marriage"},
            "bzr_spouse_star_marriage": {"marriage"},
            "bzr_spouse_palace_clash_divorce": {"divorce"},
            "bzr_officer_star_career": {"career"},
            "bzr_day_clash_or_fanyin_health": {"health"},
            "bzr_clash_or_punish_legal": {"legal"},
        })
        for t in ("marriage", "divorce_separation", "career_milestone"):
            self.assertIn(t, EVENT_TYPE_TO_DOMAIN)
        for dmn in ("health_mortality_6h_8h", "legal_crisis_6h_12h"):
            self.assertIn(dmn, DOMAINS)

    def test_bazi_rules_on_fake_source(self):
        _require("eval.bazi")   # the spouse-star activation uses eval.bazi.is_male

        class OneHot:
            """Snapshot with exactly one activation key set (all keys present, gender-free)."""

            def __init__(self, on):
                self.on = on

            def snapshot(self, subject, eval_date):
                return {k: int(k == self.on) for k in RULES["bazi"]}

            def close(self):
                pass

        items = copy.deepcopy(Fixture.signal["train"][:90])
        for j, it in enumerate(items):          # the fixture has no divorce / legal items
            if j % 6 == 0:
                it["target_event_type"] = "divorce_separation"
                it["target_domain_id"] = EVENT_TYPE_TO_DOMAIN["divorce_separation"]
            elif j % 6 == 1:
                it["target_domain_id"] = "legal_crisis_6h_12h"
                it["target_event_type"] = next(
                    t for t, dmn in EVENT_TYPE_TO_DOMAIN.items() if dmn == "legal_crisis_6h_12h")
        rules = [r for r in U.default_rules() if r.tradition == "bazi"]
        key_of = {
            "bzr_spouse_palace_trigger_marriage": "bzr_spouse_palace_trigger",
            "bzr_spouse_palace_clash_divorce": "bzr_spouse_palace_clash",
            "bzr_officer_star_career": "bzr_officer_star",
            "bzr_day_clash_or_fanyin_health": "bzr_day_clash_or_fanyin",
            "bzr_clash_or_punish_legal": "bzr_clash_or_punish_day_month",
        }
        for on in RULES["bazi"]:
            data = U.compute_rule_data(items, Fixture.births, rules, {"bazi": OneHot(on)})
            for name, key in key_of.items():
                d = data[name]
                self.assertGreater(len(d.item_ids), 0, name)
                for act in (d.act_real, d.act_shuf):
                    self.assertTrue((act == float(key == on)).all(), (name, on))
            # Spouse star: the key is chosen by the ITEM's gender, in real and shuffled mode
            # alike (the fixture's partners have the opposite gender).
            d = data["bzr_spouse_star_marriage"]
            gender = {it["item_id"]: it["gender"] for it in items}
            self.assertEqual({gender[i] for i in d.item_ids}, {"M", "F"})
            want = np.asarray([[float(on == ("bzr_spouse_star_m" if gender[i] == "M"
                                             else "bzr_spouse_star_f"))] * 5 for i in d.item_ids])
            np.testing.assert_array_equal(d.act_real, want)
            np.testing.assert_array_equal(d.act_shuf, want)

    def test_western_hellenistic_rules_on_fake_source(self):
        class AllKeys:
            """Every activation key of both new traditions, as 0/1 hash bits."""

            keys = RULES["western_modern"] + RULES["hellenistic"]

            def snapshot(self, subject, eval_date):
                return {k: int(score(subject.person_id, eval_date, k) > 0.5) for k in self.keys}

            def close(self):
                pass

        items = Fixture.signal["train"][:80] + Fixture.signal["dev"][:40]
        rules = [r for r in U.default_rules() if r.name in NEW_RULES]
        self.assertEqual(len(rules), len(NEW_RULES))
        src = {"western_modern": AllKeys(), "hellenistic": AllKeys()}
        data = U.compute_rule_data(items, Fixture.births, rules, src)
        expected_filter = {
            "wm_saturn_hard_target_health":
                lambda it: it["target_domain_id"] == "health_mortality_6h_8h",
            "wm_outer_hard_7h_marriage":
                lambda it: it["target_event_type"] in ("marriage", "divorce_separation"),
            "wm_jupiter_soft_career": lambda it: it["target_event_type"] == "career_milestone",
            "hl_zrs_peak_career": lambda it: it["target_domain_id"] == "career_10h",
            "hl_zrf_peak_health": lambda it: it["target_domain_id"] == "health_mortality_6h_8h",
        }
        for r in rules:
            d = data[r.name]
            want = sum(expected_filter.get(r.name, lambda it: True)(it) for it in items)
            self.assertEqual(len(d.item_ids), want, r.name)
            self.assertEqual(d.act_real.shape, (want, 5), r.name)
            self.assertTrue(set(np.unique(d.act_real)) <= {0.0, 1.0}, r.name)
            self.assertTrue(set(np.unique(d.act_shuf)) <= {0.0, 1.0}, r.name)


if __name__ == "__main__":
    unittest.main()
