import math
import time
import unittest

from astrosoft_dataset.eval.astro_protocol import BirthRef
from astrosoft_dataset.eval.domains import DOMAINS
from astrosoft_dataset.eval.jaimini import (
    RASHI_DRISHTI, CharaDasha, arudha_padas, build_natal, chara_karakas,
    chara_md_years, jaimini_lords, md_direction,
)
from astrosoft_dataset.eval.swe_utils import YEAR_DAYS, date_to_jd
from astrosoft_dataset.probe.features_jaimini import (
    FEATURE_NAMES, FEATURE_VERSION, RULE_NAMES, JaiminiFeatures,
)

# Hand-built chart (lagna Aries). Degrees in sign: Sun 25, Moon 5, Mars 20, Mercury 13,
# Jupiter 15, Venus 12, Saturn 10, Rahu 5 (Pisces), Ketu 5 (Virgo).
LONS = {
    "Sun": 25.0, "Moon": 95.0, "Mars": 200.0, "Mercury": 223.0, "Jupiter": 255.0,
    "Venus": 282.0, "Saturn": 310.0, "Rahu": 335.0, "Ketu": 155.0,
}
SIGNS = {"Sun": 0, "Moon": 3, "Mars": 6, "Mercury": 7, "Jupiter": 8,
         "Venus": 9, "Saturn": 10, "Rahu": 11, "Ketu": 5}
BIRTH_JD = 2450000.0


class KarakaLordTests(unittest.TestCase):
    def test_karakas(self):
        self.assertEqual(
            chara_karakas(LONS),
            {"AK": "Sun", "AmK": "Mars", "BK": "Jupiter", "MK": "Mercury",
             "PK": "Venus", "GK": "Saturn", "DK": "Moon"})

    def test_karaka_tie_breaks_by_graha_index(self):
        lons = dict(LONS, Moon=30.0 + 25.0)  # Moon 25 deg == Sun 25 deg; Sun first
        k = chara_karakas(lons)
        self.assertEqual((k["AK"], k["AmK"]), ("Sun", "Moon"))

    def test_dual_lord_step3_degree_and_nodes_inverted(self):
        lords = jaimini_lords(LONS)
        # Scorpio: Mars (Libra 20) vs Ketu (Virgo 5 -> 25): Ketu. Both alone.
        self.assertEqual(lords[7], "Ketu")
        # Aquarius: Saturn sits in Aquarius itself, Rahu does not -> Rahu.
        self.assertEqual(lords[10], "Rahu")
        self.assertEqual(lords[0], "Mars")
        self.assertEqual(lords[8], "Jupiter")

    def test_dual_lord_step3_mars_wins(self):
        lons = dict(LONS, Ketu=175.0)  # Virgo 25 deg -> strength 5 < Mars 20
        self.assertEqual(jaimini_lords(lons)[7], "Mars")

    def test_dual_lord_step1_own_sign(self):
        lons = dict(LONS, Mars=220.0)  # Mars in Scorpio itself -> choose Ketu
        self.assertEqual(jaimini_lords(lons)[7], "Ketu")
        lons = dict(LONS, Ketu=215.0)  # Ketu in Scorpio, Mars not -> Mars
        self.assertEqual(jaimini_lords(lons)[7], "Mars")

    def test_dual_lord_step2_conjunction(self):
        # Mars (Libra 20) joined by Venus+Sun; Ketu alone (Virgo 5 would win on degree).
        lons = dict(LONS, Venus=200.5, Sun=201.0)
        self.assertEqual(jaimini_lords(lons)[7], "Mars")

    def test_dual_lord_full_tie_fallback(self):
        lons = dict(LONS, Ketu=160.0)  # Ketu 10 -> 20 == Mars 20; no conjunctions
        self.assertEqual(jaimini_lords(lons)[7], "Mars")
        # Saturn and Rahu conjunct in Pisces 15 deg: equal conjunctions and equal degree.
        lons = dict(LONS, Saturn=345.0, Rahu=345.0)
        self.assertEqual(jaimini_lords(lons)[10], "Saturn")


class DrishtiTests(unittest.TestCase):
    def test_table(self):
        self.assertEqual(RASHI_DRISHTI[0], frozenset({4, 7, 10}))
        self.assertEqual(RASHI_DRISHTI[1], frozenset({3, 6, 9}))
        self.assertEqual(RASHI_DRISHTI[2], frozenset({5, 8, 11}))
        self.assertEqual(RASHI_DRISHTI[3], frozenset({1, 7, 10}))
        self.assertEqual(RASHI_DRISHTI[10], frozenset({0, 3, 6}))

    def test_three_targets_and_symmetry(self):
        for s in range(12):
            self.assertEqual(len(RASHI_DRISHTI[s]), 3)
            self.assertNotIn(s, RASHI_DRISHTI[s])
            for t in RASHI_DRISHTI[s]:
                self.assertIn(s, RASHI_DRISHTI[t])
        for s in (2, 5, 8, 11):
            self.assertEqual(RASHI_DRISHTI[s], frozenset({2, 5, 8, 11}) - {s})


class ArudhaTests(unittest.TestCase):
    def setUp(self):
        self.lords = jaimini_lords(LONS)

    def test_arudhas_hand_worked(self):
        a = arudha_padas(0, self.lords, SIGNS)
        # A1: lord Mars@6, p=0==s_h -> exception 1st case -> 9
        # A4: Moon in own sign 3 -> p=3==s_h -> 0
        # A7: Venus@9, p=0 == 7th from Libra -> exception 7th case -> 9
        # A12: Jupiter@8, p=5 == 7th from Pisces -> exception -> 2
        self.assertEqual(a, (9, 5, 0, 0, 8, 9, 9, 3, 5, 11, 0, 2))

    def test_exception_cases_explicit(self):
        self.assertEqual(a_first := arudha_padas(0, self.lords, SIGNS)[0], 9)
        self.assertEqual(arudha_padas(0, self.lords, SIGNS)[6], 9)
        self.assertEqual(a_first, 9)


class DashaTests(unittest.TestCase):
    def setUp(self):
        self.lords = jaimini_lords(LONS)
        self.d = CharaDasha(0, self.lords, SIGNS, BIRTH_JD)

    def test_direction(self):
        self.assertEqual(md_direction(0), 1)    # s9 = Sag
        self.assertEqual(md_direction(6), 1)    # s9 = Gemini
        self.assertEqual(md_direction(11), 1)   # s9 = Scorpio
        self.assertEqual(md_direction(3), -1)   # s9 = Pisces
        self.assertEqual(md_direction(1), -1)   # s9 = Capricorn

    def test_durations_hand_worked(self):
        self.assertEqual([self.d.md_years[s] for s in range(12)],
                         [6, 8, 5, 12, 4, 10, 3, 10, 12, 11, 11, 3])
        self.assertEqual(chara_md_years(4, 4), 12)
        self.assertEqual(chara_md_years(3, 0), 3)   # reverse: (3-0)%12
        self.assertEqual(chara_md_years(0, 11), 11)  # direct

    def test_durations_range_and_cycles(self):
        for lagna in range(12):
            d = CharaDasha(lagna, self.lords, SIGNS, BIRTH_JD)
            self.assertTrue(all(1 <= y <= 12 for y in d.md_years.values()))
            self.assertGreaterEqual(d.total_years, 120)

    def test_total_two_cycles(self):
        self.assertEqual(self.d.total_years, 190)
        self.assertEqual(len(self.d.md_intervals), 24)
        self.assertEqual([m[2] for m in self.d.md_intervals[:3]], [0, 1, 2])
        self.assertEqual([m[2] for m in self.d.md_intervals[12:15]], [0, 1, 2])

    def test_contiguous_half_open(self):
        iv = self.d.intervals
        self.assertEqual(iv[0][0], BIRTH_JD)
        for a, b in zip(iv, iv[1:]):
            self.assertEqual(a[1], b[0])
            self.assertLess(a[0], a[1])
        self.assertAlmostEqual(iv[-1][1] - BIRTH_JD, 190 * YEAR_DAYS, places=6)
        self.assertEqual(self.d.at_jd(iv[5][0]), (iv[5][2], iv[5][3]))
        self.assertEqual(self.d.at_jd(iv[5][1] - 1e-9), (iv[5][2], iv[5][3]))
        self.assertEqual(self.d.at_jd(iv[5][1]), (iv[6][2], iv[6][3]))
        self.assertIsNone(self.d.at_jd(BIRTH_JD - 1))
        self.assertIsNone(self.d.at_jd(iv[-1][1]))

    def test_antardasha_structure(self):
        # Aries MD (direct group): ADs Taurus..Pisces, Aries.
        aries = self.d.intervals[:12]
        self.assertEqual([x[3] for x in aries], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0])
        # Cancer MD (reverse group, 12 yrs): ADs Gemini, Taurus, ..., Cancer.
        cancer = [x for x in self.d.intervals if x[2] == 3][:12]
        self.assertEqual([x[3] for x in cancer], [2, 1, 0, 11, 10, 9, 8, 7, 6, 5, 4, 3])
        for x in cancer:
            self.assertAlmostEqual(x[1] - x[0], 12 * YEAR_DAYS / 12, places=6)
        self.assertAlmostEqual(aries[0][1] - aries[0][0], 6 * YEAR_DAYS / 12, places=6)

    def test_reverse_lagna_sequence(self):
        d = CharaDasha(3, self.lords, SIGNS, BIRTH_JD)  # s9 = Pisces -> reverse
        self.assertEqual([m[2] for m in d.md_intervals[:4]], [3, 2, 1, 0])

    def test_build_natal_bundle(self):
        n = build_natal(LONS, 0, BIRTH_JD)
        self.assertEqual(n.karaka_sign["AK"], 0)
        self.assertEqual(n.karaka_sign["DK"], 3)
        self.assertEqual(n.arudhas[0], 9)
        self.assertEqual(n.planet_signs, SIGNS)


BIRTHS = [
    BirthRef("p1", "1975-03-14T05:30", 28.61, 77.21),
    BirthRef("p2", "1988-11-02T22:10", 40.71, -74.0),
    BirthRef("p3", "1950-07-30T01:05", -33.87, 151.2),
    BirthRef("p4", "2001-01-01T12:00", 51.5, -0.12),
]
DATES = ["1930-01-01", "1960-06-15", "1976-01-01", "1999-12-31", "2010-05-05", "2100-01-01",
         "2300-01-01", "1988-12-25"]


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.f = JaiminiFeatures()

    def test_constants(self):
        self.assertEqual(len(FEATURE_NAMES), 28)
        self.assertEqual(len(set(FEATURE_NAMES)), 28)
        self.assertEqual(FEATURE_VERSION, "jaimini-v1")
        self.assertEqual(len(RULE_NAMES), 3)

    def test_vectors_finite_all_domains(self):
        for b in BIRTHS:
            for d in DATES:
                for dom in list(DOMAINS) + [None]:
                    v = self.f.window_features(b, d, domain_id=dom)
                    self.assertEqual(len(v), 28)
                    self.assertTrue(all(isinstance(x, float) and math.isfinite(x) for x in v))
                r = self.f.rule_activations(b, d)
                self.assertEqual(tuple(r), RULE_NAMES)
                self.assertTrue(set(r.values()) <= {0, 1})

    def test_ranges_in_window(self):
        b = BIRTHS[0]
        v = self.f.window_features(b, "1990-01-01", domain_id="career_10h")
        n = dict(zip(FEATURE_NAMES, v))
        for k in ("j_md_from_lagna", "j_ad_from_lagna", "j_md_from_al", "j_ad_from_al",
                  "j_md_from_ak", "j_ad_from_ak", "j_md_ad_dist"):
            self.assertTrue(1 <= n[k] <= 12, k)
        for k in FEATURE_NAMES:
            if k.endswith("_count"):
                self.assertTrue(0 <= n[k] <= 9)
            elif "from" not in k and "dist" not in k:
                self.assertIn(n[k], (0.0, 1.0))

    def test_out_of_range_is_zero(self):
        b = BIRTHS[0]
        self.assertEqual(self.f.window_features(b, "1900-01-01", domain_id=None), [0.0] * 28)
        self.assertEqual(self.f.window_features(b, "2900-01-01", domain_id=None), [0.0] * 28)
        self.assertEqual(set(self.f.rule_activations(b, "1900-01-01").values()), {0})

    def test_depends_only_on_subject_date_domain(self):
        a, b = JaiminiFeatures(), JaiminiFeatures()
        s = BIRTHS[1]
        clone = BirthRef("someone_else", s.birth_utc_iso, s.lat, s.lon)
        for d in DATES:
            for dom in DOMAINS:
                self.assertEqual(
                    a.window_features(s, d, domain_id=dom, event_type="marriage"),
                    b.window_features(clone, d, domain_id=dom))
        # call order / memo must not change results
        first = a.window_features(s, DATES[3], domain_id="career_10h")
        a.window_features(BIRTHS[2], DATES[3], domain_id="career_10h")
        self.assertEqual(first, a.window_features(s, DATES[3], domain_id="career_10h"))
        # returned list is a copy
        first[0] = -1.0
        self.assertNotEqual(a.window_features(s, DATES[3], domain_id="career_10h")[0], -1.0)

    def test_features_match_dasha_geometry(self):
        from astrosoft_dataset.eval.jaimini import natal_for_birth
        b = BIRTHS[0]
        n = natal_for_birth(b)
        md, ad = n.dasha.at_jd(date_to_jd("1990-01-01"))
        v = dict(zip(FEATURE_NAMES, self.f.window_features(b, "1990-01-01", domain_id=None)))
        self.assertEqual(v["j_md_from_lagna"], (md - n.lagna_idx) % 12 + 1)
        self.assertEqual(v["j_ad_from_ak"], (ad - n.karaka_sign["AK"]) % 12 + 1)
        self.assertEqual(v["j_md_ad_dist"], (ad - md) % 12 + 1)
        self.assertEqual(v["j_md_has_ak"], float(md == n.karaka_sign["AK"]))
        self.assertEqual(v["j_md_is_target"], float(md == n.lagna_idx))

    def test_speed(self):
        b = BIRTHS[0]
        self.f.window_features(b, "1990-01-01", domain_id="career_10h")
        t = time.perf_counter()
        for i in range(20000):
            self.f.window_features(b, DATES[2 + i % 3], domain_id="career_10h")
        us = (time.perf_counter() - t) / 20000 * 1e6
        print(f"window_features: {us:.2f} us/call")
        self.assertLess(us, 100)


if __name__ == "__main__":
    unittest.main()
