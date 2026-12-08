"""Tests for the Hellenistic time-lord engine and its window features (LLD W2)."""

from __future__ import annotations

import math
import unittest

from astrosoft_dataset.eval.astro_protocol import BirthRef
from astrosoft_dataset.eval.domains import DOMAINS
from astrosoft_dataset.eval.hellenistic import (
    MINOR_YEARS,
    dignity,
    is_peak,
    lord_of_year,
    lots,
    profection,
    releasing_state,
    sect_role,
    zr_table,
)
from astrosoft_dataset.probe.features_hellenistic import (
    FEATURE_NAMES,
    RULE_NAMES,
    HellenisticFeatures,
)

BIRTHS = (
    BirthRef("a", "1985-03-14T04:30:00Z", 28.6, 77.2),
    BirthRef("b", "1962-11-02T21:10:00Z", 51.5, -0.12),
    BirthRef("c", "1999-07-30T12:00:00Z", -33.9, 151.2),
    BirthRef("d", "1940-01-05T02:20:00Z", 64.1, -21.9),
)
POLAR = BirthRef("p", "1990-06-01T12:00:00Z", 69.0, 25.0)
EVAL_DATES = ("1995-01-01", "2003-06-15", "2010-10-10", "2021-04-01", "2030-12-31")


def natal(asc: float, sun: float, moon: float, is_day: bool, venus: float = 200.0,
          mercury: float = 0.0) -> dict:
    lon = {"Sun": sun, "Moon": moon, "Venus": venus, "Mercury": mercury}
    return {"asc": asc, "lon": lon, "is_day": is_day}


def l1_periods(lot_sign: int) -> list[tuple[int, int, int]]:
    """``(start, end, l1_sign)`` for each Level-1 period in the table."""
    _, segs = zr_table(lot_sign)
    out: list[tuple[int, int, int]] = []
    for start, end, l1, _, _ in segs:
        if out and out[-1][2] == l1:
            out[-1] = (out[-1][0], end, l1)
        else:
            out.append((start, end, l1))
    return out


class ProfectionTests(unittest.TestCase):
    def test_twelve_year_cycle(self):
        for asc in range(12):
            for years in range(0, 36):
                house, sign = profection(asc, years)
                self.assertEqual(house, years % 12 + 1)
                self.assertEqual(sign, (asc + years) % 12)
                self.assertEqual(profection(asc, years + 12), (house, sign))

    def test_lord_of_year(self):
        self.assertEqual(lord_of_year(profection(0, 0)[1]), "Mars")
        self.assertEqual(lord_of_year(profection(0, 1)[1]), "Venus")
        self.assertEqual(lord_of_year(profection(0, 2)[1]), "Mercury")
        # Virgo asc, 3 years -> Sagittarius (house 4, Jupiter)
        self.assertEqual(profection(5, 3), (4, 8))
        self.assertEqual(lord_of_year(8), "Jupiter")


class LotTests(unittest.TestCase):
    def test_day_and_night_reversal(self):
        # Asc 10, Sun 100, Moon 40, Venus 200, Mercury 0
        day = lots(natal(10.0, 100.0, 40.0, True))
        night = lots(natal(10.0, 100.0, 40.0, False))
        self.assertAlmostEqual(day["Fortune"], 310.0)   # 10 + 40 - 100
        self.assertAlmostEqual(day["Spirit"], 70.0)     # 10 + 100 - 40
        self.assertAlmostEqual(night["Fortune"], 70.0)  # 10 + 100 - 40
        self.assertAlmostEqual(night["Spirit"], 310.0)  # 10 + 40 - 100
        self.assertAlmostEqual(day["Fortune"], night["Spirit"])
        self.assertAlmostEqual(day["Spirit"], night["Fortune"])

    def test_eros_and_necessity_by_hand(self):
        day = lots(natal(10.0, 100.0, 40.0, True, venus=200.0, mercury=0.0))
        # LoS = 70 (day); Eros = 10 + 200 - 70 = 140; Necessity = 10 + 310 - 0 = 320
        self.assertAlmostEqual(day["Eros"], 140.0)
        self.assertAlmostEqual(day["Necessity"], 320.0)
        night = lots(natal(10.0, 100.0, 40.0, False, venus=200.0, mercury=0.0))
        # LoS = 310 (night); Eros = 10 + 310 - 200 = 120; LoF = 70; Necessity = 10 + 0 - 70 = -60
        self.assertAlmostEqual(night["Eros"], 120.0)
        self.assertAlmostEqual(night["Necessity"], 300.0)

    def test_lots_wrap_into_zero_360(self):
        out = lots(natal(350.0, 10.0, 300.0, True))
        for v in out.values():
            self.assertTrue(0.0 <= v < 360.0)


class SectAndDignityTests(unittest.TestCase):
    def test_sect_roles(self):
        self.assertEqual(sect_role("Jupiter", True), 1)
        self.assertEqual(sect_role("Mars", True), -1)
        self.assertEqual(sect_role("Venus", True), 0)
        self.assertEqual(sect_role("Venus", False), 1)
        self.assertEqual(sect_role("Saturn", False), -1)
        self.assertEqual(sect_role("Jupiter", False), 0)

    def test_dignity_range_and_examples(self):
        self.assertEqual(dignity("Sun", 0), 3)     # exalted in Aries
        self.assertEqual(dignity("Sun", 6), -3)    # fall in Libra
        self.assertEqual(dignity("Sun", 4), 2)     # domicile in Leo
        self.assertEqual(dignity("Sun", 10), -2)   # detriment in Aquarius
        self.assertEqual(dignity("Mercury", 5), 3)
        self.assertEqual(dignity("Mercury", 11), -3)
        self.assertEqual(dignity("Saturn", 6), 3)   # exalted in Libra
        self.assertEqual(dignity("Saturn", 0), -3)  # fall in Aries
        self.assertEqual(dignity("Saturn", 2), 0)   # neutral in Gemini
        for planet in ("Sun", "Moon", "Mercury", "Venus", "Mars", "Jupiter", "Saturn"):
            for s in range(12):
                self.assertTrue(-3 <= dignity(planet, s) <= 3)


class ZodiacalReleasingTests(unittest.TestCase):
    def test_minor_years_sum_to_211(self):
        self.assertEqual(sum(MINOR_YEARS), 211)
        self.assertEqual(len(MINOR_YEARS), 12)

    def test_l1_sequence_and_durations_from_aries(self):
        periods = l1_periods(0)
        self.assertEqual(periods[0], (0, 5400, 0))       # Aries 15 * 360
        self.assertEqual(periods[1], (5400, 8280, 1))    # Taurus 8 * 360
        self.assertEqual(periods[2], (8280, 15480, 2))   # Gemini 20 * 360
        self.assertEqual(periods[3], (15480, 24480, 3))  # Cancer 25 * 360
        for (s, e, sign) in periods:
            self.assertEqual(e - s, MINOR_YEARS[sign] * 360)

    def test_l2_truncated_at_l1_boundary(self):
        # Aries L1 ends at 5400. Capricorn L2 is 4260..5070, Aquarius 5070..5970 -> cut at 5400
        self.assertEqual(releasing_state(0, 5070), (0, 10, False))
        self.assertEqual(releasing_state(0, 5399), (0, 10, False))
        self.assertEqual(releasing_state(0, 5400), (1, 1, False))
        self.assertEqual(releasing_state(0, 0), (0, 0, False))
        self.assertEqual(releasing_state(0, 449), (0, 0, False))
        self.assertEqual(releasing_state(0, 450), (0, 1, False))

    def test_no_loosing_of_bond_in_short_l1(self):
        # Taurus L1 is 2880 days, shorter than the 6330-day L2 cycle
        for day in range(0, 2880, 17):
            self.assertFalse(releasing_state(1, day)[2])

    def test_loosing_of_bond_cancer(self):
        # Cancer L1 = 9000 days. L2 signs step from Cancer; 12th L2 starts at 6330
        self.assertEqual(releasing_state(3, 6329), (3, 2, False))  # Gemini, last normal L2
        self.assertEqual(releasing_state(3, 6330), (3, 9, True))   # Capricorn, opposite Cancer
        # After the jump: Capricorn 6330, Aquarius 7140, Pisces 8040, Aries 8400,
        # Taurus 8850 (truncated at the L1 end, day 9000)
        self.assertEqual(releasing_state(3, 8999), (3, 1, True))
        self.assertEqual(releasing_state(3, 9000)[0], 4)  # next L1 is Leo

    def test_loosing_of_bond_aquarius(self):
        # Aquarius L1 = 10800 days; jump at 6330 to Leo (opposite Aquarius)
        self.assertEqual(releasing_state(10, 6329), (10, 9, False))
        self.assertEqual(releasing_state(10, 6330), (10, 4, True))
        self.assertEqual(releasing_state(10, 10799)[2], True)

    def test_peak_periods(self):
        self.assertTrue(is_peak(0, 0))
        self.assertTrue(is_peak(0, 3))
        self.assertTrue(is_peak(0, 6))
        self.assertTrue(is_peak(0, 9))
        self.assertFalse(is_peak(0, 1))
        self.assertFalse(is_peak(0, 11))
        self.assertTrue(is_peak(5, 5))
        self.assertTrue(is_peak(5, 8))

    def test_contiguity_over_100_years(self):
        horizon = 100 * 360
        for lot in range(12):
            starts, segs = zr_table(lot)
            self.assertEqual(starts[0], 0)
            for a, b in zip(segs, segs[1:]):
                self.assertEqual(a[1], b[0])
            self.assertGreaterEqual(segs[-1][1], horizon)
            for day in range(0, horizon, 41):
                l1, l2, lb = releasing_state(lot, day)
                self.assertTrue(0 <= l1 < 12 and 0 <= l2 < 12)
                self.assertIsInstance(lb, bool)


class HellenisticFeatureTests(unittest.TestCase):
    def setUp(self):
        self.feats = HellenisticFeatures(None)

    def test_feature_names(self):
        self.assertEqual(len(FEATURE_NAMES), 26)
        self.assertEqual(len(set(FEATURE_NAMES)), 26)
        self.assertTrue(all(n.startswith("h_") for n in FEATURE_NAMES))

    def test_rule_names(self):
        self.assertEqual(len(RULE_NAMES), len(DOMAINS) + 3)
        self.assertEqual(RULE_NAMES[-3:], ("hl_zrs_peak_career", "hl_zrf_peak_health", "hl_zrf_lb"))

    def test_feature_vector_finite_and_ranged(self):
        domain_ids = list(DOMAINS) + [None]
        for b in BIRTHS:
            for d in ("1995-01-01", "2010-06-15", "2024-11-30"):
                for dom in domain_ids:
                    v = self.feats.window_features(b, d, domain_id=dom)
                    self.assertEqual(len(v), 26)
                    self.assertTrue(all(math.isfinite(x) for x in v))
                    named = dict(zip(FEATURE_NAMES, v))
                    self.assertTrue(1 <= named["h_prof_house"] <= 12)
                    self.assertTrue(-3 <= named["h_loy_dignity"] <= 3)
                    self.assertIn(named["h_loy_sect_role"], (-1.0, 0.0, 1.0))
                    for k in ("h_zrf_l1_from_lot", "h_zrf_l2_from_lot",
                              "h_zrs_l1_from_lot", "h_zrs_l2_from_lot"):
                        self.assertTrue(1 <= named[k] <= 12)
                    for k in ("h_zrf_l2_malefic_count", "h_zrf_l2_benefic_count",
                              "h_zrs_l2_malefic_count", "h_zrs_l2_benefic_count"):
                        self.assertTrue(0 <= named[k] <= 2)

    def test_domain_none_targets_house_one(self):
        v_none = dict(zip(FEATURE_NAMES, self.feats.window_features(
            BIRTHS[0], "2005-05-05", domain_id=None)))
        self.assertEqual(v_none["h_prof_is_target"], int(v_none["h_prof_house"] == 1))

    def test_features_vary_across_dates(self):
        seen = set()
        for d in EVAL_DATES:
            for b in BIRTHS:
                seen.add(tuple(self.feats.window_features(b, d, domain_id="career_10h")))
        self.assertGreater(len(seen), 10)

    def test_rule_activations(self):
        for b in BIRTHS:
            for d in EVAL_DATES:
                r = self.feats.rule_activations(b, d)
                self.assertEqual(set(r), set(RULE_NAMES))
                self.assertTrue(all(v in (0, 1) and isinstance(v, int) for v in r.values()))

    def test_polar_birth_does_not_crash(self):
        v = self.feats.window_features(POLAR, "2015-03-03", domain_id="health_mortality_6h_8h")
        self.assertTrue(all(math.isfinite(x) for x in v))
        r = self.feats.rule_activations(POLAR, "2015-03-03")
        self.assertEqual(set(r), set(RULE_NAMES))

    def test_close_is_noop(self):
        self.feats.close()


if __name__ == "__main__":
    unittest.main()
