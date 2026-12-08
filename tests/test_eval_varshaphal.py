"""Tests for the Tajika / Varshaphal engine and its window features (LLD phase P2)."""

from __future__ import annotations

import math
import os
import tempfile
import unittest

from astrosoft_dataset.eval.astro_protocol import BirthRef, shifted_date
from astrosoft_dataset.eval.domains import DOMAINS
from astrosoft_dataset.eval.swe_utils import (
    completed_years,
    natal_positions,
    sun_position,
    whole_sign_lagna,
)
from astrosoft_dataset.eval.varshaphal import (
    cast_varsha_chart,
    compute_sahams,
    dignity_ord,
    pick_varshesha,
    saham_longitude,
    solar_return_jd,
    tajika_relation,
)
from astrosoft_dataset.probe.features_varshaphal import (
    FEATURE_NAMES,
    RULE_NAMES,
    VarshaphalFeatures,
)

BIRTHS = (
    BirthRef("a", "1985-03-14T04:30:00Z", 28.6, 77.2),
    BirthRef("b", "1962-11-02T21:10:00Z", 51.5, -0.12),
    BirthRef("c", "1999-07-30T12:00:00Z", -33.9, 151.2),
    BirthRef("d", "1940-01-05T02:20:00Z", 64.1, -21.9),
)


def chart_with(**lons: float) -> dict:
    return {"lon": dict(lons)}


class SolarReturnTests(unittest.TestCase):
    def test_sun_returns_to_natal_longitude(self):
        for b in BIRTHS:
            nat = natal_positions(b)
            for years in (0, 1, 40, 90):
                jd = solar_return_jd(nat["jd"], nat["lon"]["Sun"], years)
                lon, _ = sun_position(jd)
                diff = abs(((lon - nat["lon"]["Sun"] + 180.0) % 360.0) - 180.0)
                self.assertLess(diff, 1e-4, (b.person_id, years))

    def test_age_zero_is_birth(self):
        nat = natal_positions(BIRTHS[0])
        self.assertEqual(solar_return_jd(nat["jd"], nat["lon"]["Sun"], 0), nat["jd"])

    def test_muntha_advances_one_sign_per_year(self):
        b = BIRTHS[0]
        nat_lagna = natal_positions(b)["lagna_idx"]
        prev = None
        for y in range(0, 30):
            c = cast_varsha_chart(b, y)
            self.assertEqual(c["muntha_sign"], (nat_lagna + y) % 12)
            if prev is not None:
                self.assertEqual((c["muntha_sign"] - prev) % 12, 1)
            prev = c["muntha_sign"]
            self.assertEqual(c["muntha_house"], (c["muntha_sign"] - c["lagna_idx"]) % 12 + 1)

    def test_chart_shape_and_json(self):
        import json
        c = cast_varsha_chart(BIRTHS[1], 33)
        self.assertEqual(json.loads(json.dumps(c)), c)
        self.assertEqual(len(c["lon"]), 9)
        self.assertEqual(c["is_day"], c["house"]["Sun"] >= 7)


class TajikaTests(unittest.TestCase):
    def test_conjunction_applying_vs_separating(self):
        # Moon (faster) at 10 deg Cancer, Sun 15 deg Cancer: Moon behind -> applying.
        self.assertEqual(tajika_relation(chart_with(Moon=100.0, Sun=105.0), "Moon", "Sun"),
                         ("ithasala", 1))
        # argument order irrelevant
        self.assertEqual(tajika_relation(chart_with(Moon=100.0, Sun=105.0), "Sun", "Moon"),
                         ("ithasala", 1))
        self.assertEqual(tajika_relation(chart_with(Moon=110.0, Sun=105.0), "Moon", "Sun"),
                         ("easarapha", 1))

    def test_out_of_orb(self):
        # Moon-Sun orb is 13.5; separation 30 is 30 from conj and 30 from sextile.
        self.assertEqual(tajika_relation(chart_with(Moon=100.0, Sun=130.0), "Moon", "Sun"),
                         (None, 0))
        # Mars-Saturn orb 8.5: separation 70 is 10 from sextile.
        self.assertEqual(tajika_relation(chart_with(Mars=10.0, Saturn=80.0), "Mars", "Saturn"),
                         (None, 0))

    def test_inimical_polarity(self):
        # Mars 10 Aries, Saturn 12 Cancer: square, Mars behind -> applying, inimical.
        self.assertEqual(tajika_relation(chart_with(Mars=10.0, Saturn=102.0), "Mars", "Saturn"),
                         ("ithasala", -1))
        # Mars 14 Aries, Saturn 12 Cancer: square, Mars past -> separating.
        self.assertEqual(tajika_relation(chart_with(Mars=14.0, Saturn=102.0), "Mars", "Saturn"),
                         ("easarapha", -1))
        # opposition, Mercury 5 Aries, Jupiter 8 Libra (sep 183): Mercury behind.
        self.assertEqual(
            tajika_relation(chart_with(Mercury=5.0, Jupiter=188.0), "Mercury", "Jupiter"),
            ("ithasala", -1))

    def test_trine_separating_friendly(self):
        # Mercury 10 Aries, Jupiter 8 Leo -> faster past the slower's degree.
        self.assertEqual(
            tajika_relation(chart_with(Mercury=10.0, Jupiter=128.0), "Mercury", "Jupiter"),
            ("easarapha", 1))

    def test_sign_boundary_conjunction(self):
        # Moon 29 Pisces (359), Sun 1 Aries (1): Moon is still behind the Sun.
        self.assertEqual(tajika_relation(chart_with(Moon=359.0, Sun=1.0), "Moon", "Sun"),
                         ("ithasala", 1))

    def test_nodes_and_self_never_aspect(self):
        c = chart_with(Moon=100.0, Sun=100.0, Rahu=100.0)
        self.assertEqual(tajika_relation(c, "Moon", "Rahu"), (None, 0))
        self.assertEqual(tajika_relation(c, "Moon", "Moon"), (None, 0))


class SahamTests(unittest.TestCase):
    def test_plus_30_rule(self):
        # Moon 80, Sun 50, Lagna 100: 130, Lagna not on arc 50->80 -> +30.
        self.assertAlmostEqual(saham_longitude(80.0, 50.0, 100.0), 160.0)
        # night swap: 50-80+100 = 70, Lagna 100 on arc 80->50 (330 long) -> no adjust.
        self.assertAlmostEqual(saham_longitude(50.0, 80.0, 100.0), 70.0)

    def test_day_night_formulas(self):
        lon = {"Sun": 50.0, "Moon": 80.0, "Venus": 200.0, "Saturn": 250.0,
               "Mars": 10.0, "Mercury": 30.0}
        day = compute_sahams(lon, 100.0, True)   # Cancer lagna; 8th house starts at 300
        night = compute_sahams(lon, 100.0, False)
        self.assertAlmostEqual(day["Punya"], 160.0)
        self.assertAlmostEqual(night["Punya"], 70.0)
        self.assertAlmostEqual(day["Vivaha"], 50.0)    # 200-250+100
        self.assertAlmostEqual(day["Karma"], 80.0)     # 10-30+100
        self.assertAlmostEqual(night["Karma"], 150.0)  # 30-10+100 = 120, +30
        self.assertAlmostEqual(day["Mrityu"], 320.0)   # 300-80+100
        self.assertAlmostEqual(night["Mrityu"], 320.0)
        self.assertAlmostEqual(day["Roga"], 120.0)     # 100-80+100
        self.assertAlmostEqual(night["Roga"], 80.0)    # 80-100+100


class VarsheshaAndDignityTests(unittest.TestCase):
    def test_dignity(self):
        self.assertEqual(dignity_ord("Sun", 0), 3)
        self.assertEqual(dignity_ord("Sun", 6), -3)
        self.assertEqual(dignity_ord("Sun", 4), 2)
        self.assertEqual(dignity_ord("Sun", 3), 1)    # Cancer, Moon is a friend
        self.assertEqual(dignity_ord("Sun", 1), -1)   # Taurus, Venus is an enemy
        self.assertEqual(dignity_ord("Sun", 2), 0)    # Gemini, Mercury neutral
        self.assertEqual(dignity_ord("Rahu", 1), 3)
        self.assertEqual(dignity_ord("Ketu", 1), -3)
        self.assertEqual(dignity_ord("Rahu", 0), 0)

    def test_only_aspecting_candidate_wins(self):
        # Aries lagna, day. Mercury (natal lagna lord) in Gemini (house 3) aspects the lagna;
        # Venus (muntha lord) house 2, Mars (varsha lagna lord) house 12, Sun in Scorpio
        # (house 8; tri-rashi lord and din-ratri lord are Sun / Mars) do not.
        sign = {"Sun": 7, "Moon": 7, "Mars": 11, "Mercury": 2, "Jupiter": 0, "Venus": 1,
                "Saturn": 0, "Rahu": 0, "Ketu": 6}
        v = pick_varshesha(muntha_lord="Venus", natal_lagna_lord="Mercury", lagna_sign=0,
                           is_day=True, sign=sign)
        self.assertEqual(v, "Mercury")

    def test_fallback_is_lagna_lord(self):
        sign = {g: 1 for g in ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn",
                               "Rahu", "Ketu")}  # everything in house 2 of an Aries lagna
        v = pick_varshesha(muntha_lord="Venus", natal_lagna_lord="Mercury", lagna_sign=0,
                           is_day=True, sign=sign)
        self.assertEqual(v, "Mars")

    def test_tie_prefers_lower_graha_index(self):
        # Sun in Leo (house 5, own, 2+5=7) vs Mercury in Gemini (house 3, own 7): Sun wins.
        sign = {"Sun": 4, "Moon": 7, "Mars": 11, "Mercury": 2, "Jupiter": 0, "Venus": 1,
                "Saturn": 0, "Rahu": 0, "Ketu": 6}
        v = pick_varshesha(muntha_lord="Venus", natal_lagna_lord="Mercury", lagna_sign=0,
                           is_day=True, sign=sign)
        self.assertEqual(v, "Sun")

    def test_varshesha_is_candidate(self):
        for b in BIRTHS:
            c = cast_varsha_chart(b, 25)
            self.assertIn(c["varshesha"], ("Sun", "Moon", "Mars", "Mercury", "Jupiter",
                                           "Venus", "Saturn"))


class ShuffledAndCacheTests(unittest.TestCase):
    def test_shuffled_same_years_and_partner_location(self):
        person, partner = BIRTHS[0], BIRTHS[1]
        for mid in ("2001-06-15", "2020-02-29", "1999-12-31"):
            shifted = shifted_date(mid, person, partner)
            self.assertEqual(completed_years(person.birth_date, mid),
                             completed_years(partner.birth_date, shifted))
        mid = "2010-06-15"
        shifted = shifted_date(mid, person, partner)
        years = completed_years(partner.birth_date, shifted)
        f = VarshaphalFeatures()
        c = f._chart(partner, shifted)
        self.assertEqual(c["age"], years)
        self.assertAlmostEqual(c["lagna_deg"],
                               whole_sign_lagna(c["sr_jd"], partner.lat, partner.lon))
        self.assertEqual(c, cast_varsha_chart(partner, years))
        f.close()

    def test_sqlite_cache_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cache.sqlite")
            b = BIRTHS[2]
            f1 = VarshaphalFeatures(path)
            uncached = f1._chart(b, "2015-05-05")
            f1.close()
            f2 = VarshaphalFeatures(path)
            hit = f2._chart(b, "2015-05-05")
            self.assertEqual(hit, uncached)
            self.assertEqual(hit, cast_varsha_chart(b, uncached["age"]))
            vec1 = f2.window_features(b, "2015-05-05", domain_id="career_10h")
            f2.close()
            f3 = VarshaphalFeatures(path)
            self.assertEqual(f3.window_features(b, "2015-05-05", domain_id="career_10h"), vec1)
            f3.close()


class FeatureTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(len(FEATURE_NAMES), 26)
        self.assertEqual(len(set(FEATURE_NAMES)), 26)
        self.assertEqual(FEATURE_NAMES[0], "v_lagna_from_natal")
        self.assertEqual(FEATURE_NAMES[-1], "v_ithasala_lagna_saham")

    def test_vectors_finite_and_in_range(self):
        f = VarshaphalFeatures()
        for b in BIRTHS:
            for date in ("1990-01-01", "2005-08-20", "2023-11-11"):
                if date < b.birth_utc_iso[:10]:
                    continue
                for dom in (None, *DOMAINS):
                    v = f.window_features(b, date, domain_id=dom, event_type="marriage")
                    self.assertEqual(len(v), len(FEATURE_NAMES))
                    self.assertTrue(all(math.isfinite(x) for x in v))
                    d = dict(zip(FEATURE_NAMES, v))
                    for k in ("v_lagna_from_natal", "v_muntha_house", "v_target_lord_house",
                              "v_saham_house", "v_varshesha_house"):
                        self.assertTrue(1 <= d[k] <= 12, k)
                    for k in ("v_ithasala_lagna_target", "v_ithasala_muntha_target",
                              "v_ithasala_varshesha_target", "v_ithasala_lagna_saham"):
                        self.assertIn(d[k], (-1.0, 0.0, 1.0))
                rules = f.rule_activations(b, date)
                self.assertEqual(tuple(rules), RULE_NAMES)
                self.assertTrue(set(rules.values()) <= {0, 1})
        f.close()

    def test_features_match_chart(self):
        f = VarshaphalFeatures()
        b = BIRTHS[0]
        c = f._chart(b, "2012-04-01")
        d = dict(zip(FEATURE_NAMES, f.window_features(b, "2012-04-01", domain_id="career_10h")))
        self.assertEqual(d["v_muntha_house"], c["muntha_house"])
        self.assertEqual(d["v_muntha_in_dusthana"], float(c["muntha_house"] in (6, 8, 12)))
        self.assertEqual(d["v_muntha_in_target"], float(c["muntha_house"] == 10))
        self.assertEqual(f.rule_activations(b, "2012-04-01")["vr_muntha_dusthana"],
                         int(c["muntha_house"] in (6, 8, 12)))
        # default domain -> target house 1: Muntha in target iff Muntha in house 1
        d0 = dict(zip(FEATURE_NAMES, f.window_features(b, "2012-04-01", domain_id=None)))
        self.assertEqual(d0["v_muntha_in_target"], float(c["muntha_house"] == 1))
        f.close()


if __name__ == "__main__":
    unittest.main()
