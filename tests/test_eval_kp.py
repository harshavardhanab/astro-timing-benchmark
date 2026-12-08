"""Tests for the KP engine (eval/kp.py) and KP window features (probe/features_kp.py)."""

from __future__ import annotations

import math
import os
import tempfile
import unittest

from astrosoft_dataset.eval.astro_protocol import GRAHAS, BirthRef
from astrosoft_dataset.eval.domains import DOMAINS
from astrosoft_dataset.eval.kp import (
    SUB_TABLE,
    SUB_TABLE_243,
    kp_dasha_table,
    kp_natal,
    significators,
    sub_lord,
)
from astrosoft_dataset.eval.swe_utils import (
    MD_ORDER,
    MD_YEARS,
    SIDM_LAHIRI,
    house_of_longitude,
    sidereal_positions,
    utc_iso_to_jd,
)
from astrosoft_dataset.probe.features_kp import (
    FEATURE_NAMES,
    RULE_NAMES,
    KPFeatures,
)

BIRTHS = [
    BirthRef("a", "1975-03-14T06:20:00Z", 28.61, 77.21),
    BirthRef("b", "1990-11-02T22:45:00Z", 51.5, -0.12),
    BirthRef("c", "1962-07-30T01:05:00Z", -33.87, 151.2),
]


class SubLordTableTests(unittest.TestCase):
    def test_contiguous_cover(self):
        self.assertEqual(len(SUB_TABLE), 249)
        self.assertEqual(len(SUB_TABLE_243), 243)
        self.assertEqual(SUB_TABLE[0][0], 0.0)
        self.assertEqual(SUB_TABLE[-1][1], 360.0)
        for prev, nxt in zip(SUB_TABLE, SUB_TABLE[1:]):
            self.assertEqual(prev[1], nxt[0])
            self.assertLess(prev[0], prev[1])
        for prev, nxt in zip(SUB_TABLE_243, SUB_TABLE_243[1:]):
            self.assertEqual(prev[1], nxt[0])

    def test_subs_proportional_and_start_from_star_lord(self):
        for nak in range(27):
            arcs = SUB_TABLE_243[nak * 9:(nak + 1) * 9]
            star = MD_ORDER[nak % 9]
            self.assertEqual(arcs[0][3], star)
            self.assertEqual([a[2] for a in arcs], [star] * 9)
            self.assertAlmostEqual(sum(a[1] - a[0] for a in arcs), 40 / 3, places=9)
            self.assertAlmostEqual(arcs[0][0], nak * 40 / 3, places=9)
            for a in arcs:
                self.assertAlmostEqual((a[1] - a[0]) * 60, 800 * MD_YEARS[a[3]] / 120, places=7)

    def test_sign_split_rows_change_sign_lord_at_boundaries(self):
        for s, e, *_ in SUB_TABLE:
            self.assertEqual(int(s // 30), int((e - 1e-9) // 30))

    def test_spot_checks(self):
        self.assertEqual(sub_lord(0.0), ("Mars", "Ketu", "Ketu"))
        self.assertEqual(sub_lord(0.77), ("Mars", "Ketu", "Ketu"))
        self.assertEqual(sub_lord(0.78), ("Mars", "Ketu", "Venus"))
        self.assertEqual(sub_lord(7 / 9), ("Mars", "Ketu", "Venus"))  # exact boundary
        # Krittika (26deg40'-40deg): subs Sun .667, Moon 1.111, Mars .778, Rahu 2 ...
        self.assertEqual(sub_lord(29.9), ("Mars", "Sun", "Rahu"))
        self.assertEqual(sub_lord(30.0), ("Venus", "Sun", "Rahu"))
        self.assertEqual(sub_lord(26 + 40 / 60), ("Mars", "Sun", "Sun"))
        self.assertEqual(sub_lord(359.99), ("Jupiter", "Mercury", "Saturn"))  # last sub of Mercury nak
        self.assertEqual(sub_lord(360.0), sub_lord(0.0))
        self.assertEqual(sub_lord(-0.01), sub_lord(359.99))


def _fixture():
    cusps = [30.0 * h for h in range(12)]  # equal houses = signs
    lons = {"Sun": 10.0, "Moon": 100.0, "Mars": 45.0, "Mercury": 205.0, "Jupiter": 130.0,
            "Venus": 20.0, "Saturn": 300.0, "Rahu": 250.0, "Ketu": 70.0}
    return lons, cusps


class SignificatorTests(unittest.TestCase):
    def test_four_level_table_hand_computed(self):
        lons, cusps = _fixture()
        # Derived by hand: see rules L1=4 (star of occupant), L2=3 (occupant),
        # L3=2 (star of cusp sign lord), L4=1 (cusp sign lord); nodes add the
        # dispositor's table (Rahu in Sagittarius -> Jupiter, Ketu in Gemini -> Mercury).
        expected = {
            "Sun": {1: 3, 3: 4, 5: 1},
            "Moon": {4: 3, 10: 2, 11: 4},
            "Mars": {1: 1, 2: 3, 4: 4, 8: 1},
            "Mercury": {3: 1, 5: 4, 6: 1, 7: 3, 9: 2, 12: 2},
            "Jupiter": {3: 4, 5: 3, 9: 1, 12: 1},
            "Venus": {1: 4, 2: 2, 7: 2},
            "Saturn": {1: 2, 2: 4, 8: 2, 10: 1, 11: 3},
            "Rahu": {3: 4, 5: 3, 9: 3, 12: 1},
            "Ketu": {3: 3, 5: 4, 6: 1, 7: 3, 9: 4, 12: 2},
        }
        self.assertEqual(significators(lons, cusps), expected)

    def test_node_conjunction_agent_rule(self):
        cusps = [30.0 * h for h in range(12)]
        near = significators({"Rahu": 250.0, "Mars": 251.0}, cusps)
        self.assertEqual(near["Mars"], {1: 1, 8: 1, 9: 3})
        self.assertEqual(near["Rahu"], {1: 1, 8: 1, 9: 3})
        far = significators({"Rahu": 250.0, "Mars": 260.0}, cusps)
        self.assertEqual(far["Rahu"], {9: 3})


class CuspHouseTests(unittest.TestCase):
    def test_wraparound(self):
        cusps = [(350.0 + 30.0 * k) % 360.0 for k in range(12)]
        self.assertEqual(house_of_longitude(355.0, cusps), 1)
        self.assertEqual(house_of_longitude(5.0, cusps), 1)
        self.assertEqual(house_of_longitude(19.99, cusps), 1)
        self.assertEqual(house_of_longitude(20.0, cusps), 2)
        self.assertEqual(house_of_longitude(349.9, cusps), 12)
        self.assertEqual(house_of_longitude(350.0, cusps), 1)


class NatalTests(unittest.TestCase):
    def test_polar_latitudes_never_crash(self):
        for lat in (66.5, 70.0, 78.2, -80.0, 89.0):
            n = kp_natal(BirthRef("p", "2001-06-21T12:00:00Z", lat, 25.0))
            self.assertTrue(n["cusp_fallback"], lat)
            self.assertEqual(len(n["cusps"]), 12)
            self.assertEqual(set(n["planet_house"]), set(GRAHAS))
            self.assertTrue(all(1 <= h <= 12 for h in n["planet_house"].values()))

    def test_normal_latitude_no_fallback(self):
        n = kp_natal(BIRTHS[0])
        self.assertFalse(n["cusp_fallback"])
        self.assertEqual(len(n["cusp_lords"]), 12)
        self.assertEqual(set(n["significators"]), set(GRAHAS))
        self.assertAlmostEqual((n["lons"]["Ketu"] - n["lons"]["Rahu"]) % 360.0, 180.0, places=6)

    def test_dasha_contiguity(self):
        n = kp_natal(BIRTHS[0])
        t = kp_dasha_table(n)
        self.assertEqual(len(t.intervals), 81)
        for a, b in zip(t.intervals, t.intervals[1:]):
            self.assertEqual(a[1], b[0])
        self.assertIsNotNone(t.at_date("1990-01-01"))

    def test_kp_ayanamsha_offset_from_lahiri(self):
        b = BIRTHS[1]
        jd = utc_iso_to_jd(b.birth_utc_iso)
        n = kp_natal(b)
        lah = sidereal_positions(jd, SIDM_LAHIRI)
        diffs = [((lah[g][0] - n["lons"][g] + 180) % 360) - 180 for g in GRAHAS]
        for d in diffs:
            self.assertLess(d, -0.05)  # KP ayanamsha is larger than Lahiri by ~0.097 deg
            self.assertGreater(d, -0.2)
        self.assertLess(max(diffs) - min(diffs), 1e-3)


class FeatureTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(len(FEATURE_NAMES), 26)
        self.assertEqual(len(set(FEATURE_NAMES)), 26)
        self.assertEqual(FEATURE_NAMES[0], "kp_md_sig_pos_count")
        self.assertEqual(FEATURE_NAMES[-1], "kp_tr_jupiter_in_pos_significator_star")
        self.assertFalse(any(n.startswith("age") for n in FEATURE_NAMES))

    def test_vectors_finite_all_domains_and_overrides(self):
        f = KPFeatures()
        try:
            for b in BIRTHS:
                for date in ("1985-05-05", "2005-09-17", "2019-12-31"):
                    for dom in (*DOMAINS, None):
                        v = f.window_features(b, date, domain_id=dom)
                        self.assertEqual(len(v), len(FEATURE_NAMES))
                        self.assertTrue(all(math.isfinite(x) for x in v), (dom, date))
                    for et in ("divorce_separation", "spouse_loss", "child_birth", "marriage"):
                        v = f.window_features(b, date, domain_id="relationship_7h", event_type=et)
                        self.assertEqual(len(v), 26)
                        self.assertTrue(all(math.isfinite(x) for x in v))
                    rules = f.rule_activations(b, date)
                    self.assertEqual(tuple(rules), RULE_NAMES)
                    self.assertTrue(all(x in (0, 1) for x in rules.values()))
        finally:
            f.close()

    def test_override_swaps_groups(self):
        f = KPFeatures()
        try:
            b, date = BIRTHS[0], "2003-04-04"
            base = dict(zip(FEATURE_NAMES, f.window_features(b, date, domain_id="relationship_7h")))
            div = dict(zip(FEATURE_NAMES, f.window_features(
                b, date, domain_id="relationship_7h", event_type="divorce_separation")))
            self.assertEqual(base["kp_md_sig_pos_count"], div["kp_md_sig_neg_count"])
            self.assertEqual(base["kp_ad_sig_neg_weight"], div["kp_ad_sig_pos_weight"])
            self.assertEqual(base["kp_md_ad_net_score"], -div["kp_md_ad_net_score"])
        finally:
            f.close()

    def test_outside_dasha_range_is_zero_vector(self):
        f = KPFeatures()
        try:
            v = f.window_features(BIRTHS[0], "2400-01-01", domain_id="career_10h")
            self.assertEqual(v, [0.0] * 26)
            self.assertEqual(sum(f.rule_activations(BIRTHS[0], "2400-01-01").values()), 0)
        finally:
            f.close()

    def test_internal_consistency(self):
        f = KPFeatures()
        try:
            d = dict(zip(FEATURE_NAMES, f.window_features(
                BIRTHS[2], "2010-02-02", domain_id="career_10h")))
            for k in ("md", "ad"):
                self.assertLessEqual(d[f"kp_{k}_sig_pos_strong"], d[f"kp_{k}_sig_pos_count"])
                self.assertGreaterEqual(d[f"kp_{k}_sig_pos_weight"], d[f"kp_{k}_sig_pos_count"])
            self.assertLessEqual(d["kp_both_md_ad_pos_strong"], d["kp_both_md_ad_pos"])
        finally:
            f.close()

    def test_sqlite_cache_equals_uncached(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cache.sqlite")
            plain = KPFeatures()
            first = KPFeatures(path)
            for b in BIRTHS:
                first.window_features(b, "2000-01-01", domain_id="career_10h")
            first.close()
            cached = KPFeatures(path)
            try:
                for b in BIRTHS:
                    for dom in (*DOMAINS, None):
                        self.assertEqual(
                            plain.window_features(b, "2012-08-08", domain_id=dom),
                            cached.window_features(b, "2012-08-08", domain_id=dom))
                    self.assertEqual(plain.rule_activations(b, "2012-08-08"),
                                     cached.rule_activations(b, "2012-08-08"))
            finally:
                plain.close()
                cached.close()


if __name__ == "__main__":
    unittest.main()
