"""Tests for the modern Western (tropical) timing engine and its window features (LLD W1)."""

from __future__ import annotations

import math
import unittest

import swisseph as swe

from astrosoft_dataset.eval.astro_protocol import BirthRef
from astrosoft_dataset.eval.domains import DOMAINS
from astrosoft_dataset.eval.swe_utils import (
    completed_years,
    date_to_jd,
    natal_positions,
    sidereal_positions,
)
from astrosoft_dataset.eval.tropical_utils import (
    HARD_ASPECTS,
    SOFT_ASPECTS,
    angdist,
    min_aspect_orb,
    tropical_angles,
    tropical_natal,
    tropical_positions,
    tropical_sky,
    tropical_solar_return_jd,
)
from astrosoft_dataset.eval.western_modern import (
    DEFAULT_TARGETS,
    DOMAIN_TARGETS,
    domain_targets,
    eval_context,
    natal_points,
    solar_return_chart,
)
from astrosoft_dataset.probe.features_western import (
    FEATURE_NAMES,
    RULE_NAMES,
    WesternFeatures,
)

BIRTHS = (
    BirthRef("a", "1985-03-14T04:30:00Z", 28.6, 77.2),
    BirthRef("b", "1962-11-02T21:10:00Z", 51.5, -0.12),
    BirthRef("c", "1999-07-30T12:00:00Z", -33.9, 151.2),
    BirthRef("d", "1940-01-05T02:20:00Z", 64.1, -21.9),
)
POLAR = BirthRef("p", "1971-08-22T09:00:00Z", 69.0, 18.9)
EVAL_DATES = ("1990-06-01", "2005-03-03", "2020-09-09", "2026-12-08")


def _circ_diff(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


class TropicalUtilsTests(unittest.TestCase):
    def test_positions_are_tropical(self):
        # Sun is at the vernal equinox near 2000-03-20 07:35 UT, so ~0 deg tropical at noon.
        sun = tropical_sky("2000-03-20")["Sun"]
        self.assertLess(min(sun, 360.0 - sun), 0.3)

    def test_tropical_unchanged_after_vedic_call(self):
        jd = date_to_jd("2000-03-20")
        before = tropical_positions(jd)
        natal_positions(BIRTHS[0])  # sets the process-global Lahiri sidereal mode
        after = tropical_positions(jd)
        for body, (lon, _) in before.items():
            self.assertLess(_circ_diff(lon, after[body][0]), 1e-9, body)
        # The sidereal Sun is the tropical Sun minus the Lahiri ayanamsha (~23.9 deg in 2000).
        sid = sidereal_positions(jd)["Sun"][0]
        self.assertTrue(23.5 < (before["Sun"][0] - sid) % 360.0 < 24.5)

    def test_vedic_output_unchanged_by_tropical_helpers(self):
        jd = date_to_jd("1985-03-14")
        vedic_before = sidereal_positions(jd)
        tropical_positions(jd)
        tropical_angles(jd, 28.6, 77.2)
        tropical_solar_return_jd(jd, 0.0, 30)
        tropical_natal(BIRTHS[1])
        self.assertEqual(sidereal_positions(jd), vedic_before)

    def test_min_aspect_orb_known_values(self):
        self.assertAlmostEqual(min_aspect_orb(0.0, 92.0, HARD_ASPECTS), 2.0)
        self.assertAlmostEqual(min_aspect_orb(350.0, 10.0, (0.0,)), 20.0)
        self.assertAlmostEqual(min_aspect_orb(0.0, 200.0, HARD_ASPECTS), 20.0)
        self.assertAlmostEqual(min_aspect_orb(10.0, 130.0, (60.0,)), 60.0)
        self.assertAlmostEqual(min_aspect_orb(0.0, 180.0, HARD_ASPECTS), 0.0)
        self.assertAlmostEqual(min_aspect_orb(0.0, 150.0, SOFT_ASPECTS), 30.0)

    def test_is_day(self):
        noon = BirthRef("n", "2000-06-21T12:00:00Z", 0.0, 0.0)
        midnight = BirthRef("m", "2000-06-21T00:00:00Z", 0.0, 0.0)
        self.assertTrue(tropical_natal(noon)["is_day"])
        self.assertFalse(tropical_natal(midnight)["is_day"])

    def test_solar_return_sun_error(self):
        for b in BIRTHS:
            nat = tropical_natal(b)
            for years in (1, 17, 40, 73):
                jd = tropical_solar_return_jd(nat["jd"], nat["lon"]["Sun"], years)
                lon = tropical_positions(jd, ("Sun",))["Sun"][0]
                self.assertLess(_circ_diff(lon, nat["lon"]["Sun"]), 1e-4, (b.person_id, years))


class SyntheticOrbTests(unittest.TestCase):
    def test_transit_orbs_from_synthetic_longitudes(self):
        saturn, natal_sun = 100.0, 190.0
        self.assertAlmostEqual(min_aspect_orb(saturn, natal_sun, HARD_ASPECTS), 0.0)
        self.assertAlmostEqual(min_aspect_orb(187.0, natal_sun, HARD_ASPECTS), 3.0)  # sep 3 from 190
        self.assertAlmostEqual(min_aspect_orb(saturn, 13.0, HARD_ASPECTS), 3.0)  # sep 87 -> 90
        self.assertAlmostEqual(min_aspect_orb(saturn, 40.0, SOFT_ASPECTS), 0.0)  # sep 60
        self.assertAlmostEqual(min_aspect_orb(saturn, 220.0, SOFT_ASPECTS), 0.0)  # sep 120
        self.assertAlmostEqual(angdist(350.0, 10.0), 20.0)


class ProgressionAndArcTests(unittest.TestCase):
    def test_prog_jd_and_age(self):
        for b in BIRTHS:
            for d in EVAL_DATES:
                c = eval_context(b, d)
                nat_jd = tropical_natal(b)["jd"]
                self.assertAlmostEqual(c["age_years"], (date_to_jd(d) - nat_jd) / 365.2425, places=9)
                self.assertAlmostEqual(c["prog_jd"], nat_jd + c["age_years"], places=9)

    def test_solar_arc_equals_prog_sun_minus_natal_sun(self):
        for b in BIRTHS:
            for d in EVAL_DATES:
                c = eval_context(b, d)
                nat_sun = c["natal"]["lon"]["Sun"]
                self.assertAlmostEqual(c["arc"], (c["prog"]["Sun"] - nat_sun) % 360.0, places=9)
                self.assertAlmostEqual(c["dir"]["Sun"], (nat_sun + c["arc"]) % 360.0, places=9)
                self.assertAlmostEqual(c["dir"]["MC"], (c["pts"]["MC"] + c["arc"]) % 360.0, places=9)

    def test_progressed_angles_use_tropical_angles(self):
        b = BIRTHS[0]
        c = eval_context(b, "2010-05-05")
        asc, mc = tropical_angles(c["prog_jd"], b.lat, b.lon)
        self.assertAlmostEqual(c["prog"]["Asc"], asc)
        self.assertAlmostEqual(c["prog"]["MC"], mc)


class SolarReturnChartTests(unittest.TestCase):
    def test_sr_sun_matches_natal_and_years(self):
        for b in BIRTHS:
            nat_sun = tropical_natal(b)["lon"]["Sun"]
            for d in EVAL_DATES:
                c = eval_context(b, d)
                self.assertEqual(c["sr_years"], completed_years(b.birth_date, d))
                self.assertLess(_circ_diff(c["sr"]["lon"]["Sun"], nat_sun), 1e-4,
                                (b.person_id, d))

    def test_sr_chart_memoised(self):
        b = BIRTHS[2]
        a = solar_return_chart(b.birth_utc_iso, b.lat, b.lon, 12)
        self.assertIs(a, solar_return_chart(b.birth_utc_iso, b.lat, b.lon, 12))


class TargetsTests(unittest.TestCase):
    def test_domain_targets(self):
        self.assertEqual(domain_targets(None), DEFAULT_TARGETS)
        self.assertEqual(DEFAULT_TARGETS, ("Sun", "Moon", "Asc", "MC"))
        self.assertEqual(domain_targets("career_10h"), ("MC", "Sun", "Saturn", "Jupiter"))
        self.assertEqual(set(DOMAIN_TARGETS), set(DOMAINS))

    def test_natal_points_keys(self):
        pts = natal_points(tropical_natal(BIRTHS[0]))
        expected = {"Sun", "Moon", "Mercury", "Venus", "Mars", "Jupiter", "Saturn",
                    "Uranus", "Neptune", "Pluto", "Asc", "MC", "Desc", "IC"}
        self.assertEqual(set(pts), expected)
        self.assertAlmostEqual(pts["Desc"], (pts["Asc"] + 180.0) % 360.0)
        self.assertAlmostEqual(pts["IC"], (pts["MC"] + 180.0) % 360.0)


class FeatureTests(unittest.TestCase):
    def test_feature_names(self):
        self.assertEqual(len(FEATURE_NAMES), 30)
        self.assertEqual(len(set(FEATURE_NAMES)), 30)
        self.assertTrue(all(n.startswith("w_") for n in FEATURE_NAMES))

    def test_vector_shape_and_finite_all_domains(self):
        f = WesternFeatures()
        for b in BIRTHS:
            for d in (None, *DOMAINS):
                v = f.window_features(b, "2019-04-15", domain_id=d)
                self.assertEqual(len(v), 30)
                self.assertTrue(all(math.isfinite(x) for x in v), (b.person_id, d))
        f.close()

    def test_min_orb_features_in_range(self):
        f = WesternFeatures()
        v = f.window_features(BIRTHS[1], "2015-10-10", domain_id="career_10h")
        d = dict(zip(FEATURE_NAMES, v))
        for k in FEATURE_NAMES:
            if k.endswith("_min_orb_target") or k.endswith("hard_orb_target"):
                self.assertTrue(0.0 <= d[k] <= 45.0, k)
        for k in ("w_sr_asc_from_natal", "w_sr_sun_house", "w_sr_moon_house"):
            self.assertTrue(1 <= d[k] <= 12, k)
        f.close()

    def test_features_vary_with_eval_date(self):
        f = WesternFeatures()
        a = f.window_features(BIRTHS[0], "2024-01-01", domain_id="career_10h")
        b = f.window_features(BIRTHS[0], "2024-02-15", domain_id="career_10h")
        self.assertNotEqual(a, b)
        f.close()

    def test_rule_activations_keys_and_values(self):
        f = WesternFeatures()
        self.assertEqual(len(RULE_NAMES), 4 + 2 * len(DOMAINS))
        for b in BIRTHS:
            for d in EVAL_DATES:
                rules = f.rule_activations(b, d)
                self.assertEqual(tuple(rules), RULE_NAMES)
                self.assertTrue(set(rules.values()) <= {0, 1})
        f.close()

    def test_polar_birth_does_not_crash(self):
        f = WesternFeatures()
        for d in EVAL_DATES:
            v = f.window_features(POLAR, d, domain_id=None)
            self.assertEqual(len(v), 30)
            self.assertTrue(all(math.isfinite(x) for x in v))
            self.assertEqual(set(f.rule_activations(POLAR, d)), set(RULE_NAMES))
        f.close()


if __name__ == "__main__":
    unittest.main()
