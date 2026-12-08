import unittest

from astrosoft_dataset.eval.astro_protocol import (
    GRAHAS, SIGN_IDX, SIGN_LORDS, SIGNS, UPAGRAHA_NAMES,
)
from astrosoft_dataset.eval.swisseph_common import DEBIL_SIGN, EXALT_SIGN
from astrosoft_dataset.eval.swisseph_yogas import YOGA_KEYS, detect_yogas

try:
    import swisseph  # noqa: F401
    HAVE_SWE = True
except Exception:  # pragma: no cover
    HAVE_SWE = False

_SPECIAL = {"Mars": (4, 7, 8), "Jupiter": (5, 7, 9), "Saturn": (3, 7, 10)}


def make_planets(placement, lagna=0):
    """Synthetic 9-graha dict. ``placement`` maps graha -> sign name (partial ok)."""
    # Neutral base for an Aries lagna: triggers none of the yogas.
    base = {"Sun": "Pisces", "Moon": "Cancer", "Mars": "Libra", "Mercury": "Gemini",
            "Jupiter": "Gemini", "Venus": "Leo", "Saturn": "Cancer",
            "Rahu": "Libra", "Ketu": "Aries"}
    base.update(placement)
    out = {}
    for g in GRAHAS:
        sign = base[g]
        house = (SIGN_IDX[sign] - lagna) % 12 + 1
        rules = [h for h in range(1, 13)
                 if g not in ("Rahu", "Ketu") and SIGN_LORDS[SIGNS[(lagna + h - 1) % 12]] == g]
        if g in EXALT_SIGN and g not in ("Rahu", "Ketu") and sign == EXALT_SIGN[g]:
            dig = "exalted"
        elif g in DEBIL_SIGN and g not in ("Rahu", "Ketu") and sign == DEBIL_SIGN[g]:
            dig = "debilitated"
        elif SIGN_LORDS[sign] == g:
            dig = "own"
        else:
            dig = "neutral"
        asp = sorted({(house + n - 2) % 12 + 1 for n in _SPECIAL.get(g, (7,))})
        out[g] = {"planet": g, "sign": sign, "house": house,
                  "longitude_deg": SIGN_IDX[sign] * 30 + 15.0, "dignity": dig,
                  "rules_houses": rules, "aspects_houses": asp}
    return out


def run(placement, lagna=0):
    return detect_yogas(make_planets(placement, lagna), lagna)


class YogaTests(unittest.TestCase):
    def test_base_chart_has_no_yoga(self):
        yogas, pv, nb = run({})
        self.assertEqual((pv, nb), ([], []))
        self.assertEqual(yogas, [])

    def test_keys_sorted_and_known(self):
        self.assertEqual(list(YOGA_KEYS), sorted(YOGA_KEYS))
        yogas, _, _ = run({"Jupiter": "Cancer", "Sun": "Gemini", "Mercury": "Gemini"})
        self.assertTrue(set(yogas) <= set(YOGA_KEYS))
        self.assertEqual(yogas, sorted(yogas))

    def test_gajakesari(self):
        self.assertIn("gajakesari", run({"Moon": "Taurus", "Jupiter": "Leo"})[0])
        self.assertNotIn("gajakesari", run({"Moon": "Taurus", "Jupiter": "Cancer"})[0])

    def test_budhaditya(self):
        self.assertIn("budhaditya", run({"Sun": "Leo", "Mercury": "Leo"})[0])
        self.assertNotIn("budhaditya", run({"Sun": "Leo", "Mercury": "Virgo"})[0])

    def test_chandra_mangala(self):
        self.assertIn("chandra_mangala", run({"Moon": "Leo", "Mars": "Leo"})[0])
        self.assertNotIn("chandra_mangala", run({"Moon": "Leo", "Mars": "Virgo"})[0])

    def test_pancha_mahapurusha(self):
        # Mars own sign Aries in house 1 (kendra)
        self.assertIn("pancha_mahapurusha", run({"Mars": "Aries"})[0])
        # Saturn exalted in Libra, house 7 (kendra)
        self.assertIn("pancha_mahapurusha", run({"Saturn": "Libra"})[0])
        # Mars own sign Scorpio is house 8: not a kendra
        self.assertNotIn("pancha_mahapurusha", run({"Mars": "Scorpio"})[0])
        # kendra but not own/exalt
        self.assertNotIn("pancha_mahapurusha", run({"Mars": "Cancer"})[0])
        # Sun/Moon never count
        self.assertNotIn("pancha_mahapurusha", run({"Sun": "Aries"})[0])

    def test_parivartana(self):
        y, pv, _ = run({"Mars": "Taurus", "Venus": "Aries"})
        self.assertIn("parivartana", y)
        self.assertEqual(pv, ["Mars", "Venus"])
        y, pv, _ = run({"Mars": "Taurus", "Venus": "Gemini"})
        self.assertNotIn("parivartana", y)
        self.assertEqual(pv, [])

    def test_neechabhanga_lord_of_debil_sign_in_kendra(self):
        # Sun debilitated in Libra (house 7); Libra lord Venus in Cancer (house 4)
        y, _, nb = run({"Sun": "Libra", "Venus": "Cancer"})
        self.assertIn("neechabhanga", y)
        self.assertEqual(nb, ["Sun"])

    def test_neechabhanga_exalted_planet_in_kendra_from_moon(self):
        # Jupiter debilitated in Capricorn; Mars exalted there. Moon in Pisces,
        # Mars in Gemini (kendra from Moon: Pisces->Gemini is 5th: no); use Virgo (8th: no)
        # Moon Aries, Mars Cancer (4th from Moon).  Saturn (lord of Capricorn) kept away.
        y, _, nb = run({"Jupiter": "Capricorn", "Moon": "Aries", "Mars": "Cancer",
                        "Saturn": "Gemini", "Venus": "Gemini", "Sun": "Gemini"}, lagna=2)
        self.assertIn("Jupiter", nb)

    def test_neechabhanga_parivartana_with_debil_lord(self):
        # Moon debilitated in Scorpio, exchanging with Mars in Cancer.
        _, pv, nb = run({"Moon": "Scorpio", "Mars": "Cancer"}, lagna=8)
        self.assertIn("Moon", nb)  # Mars is itself debilitated in Cancer
        self.assertEqual(pv, ["Moon", "Mars"])

    def test_neechabhanga_conjunct_debil_lord(self):
        # Mercury debilitated in Pisces, conjunct Jupiter (Pisces lord); lagna Gemini
        # puts Pisces in house 10... use lagna Taurus (house 12) so kendra rules fail.
        _, _, nb = run({"Mercury": "Pisces", "Jupiter": "Pisces", "Venus": "Leo",
                        "Moon": "Gemini"}, lagna=1)
        self.assertIn("Mercury", nb)

    def test_neechabhanga_negative(self):
        # Sun debilitated in Libra but no cancellation: lagna Aries -> Libra lord
        # Venus in Gemini (3rd), Moon Taurus; Sun's exalt-sign lord Mars in Gemini;
        # no exalted-in-Libra planet in a kendra (Saturn in Pisces 12th).
        y, _, nb = run({"Sun": "Libra", "Venus": "Gemini", "Saturn": "Pisces",
                        "Mars": "Gemini", "Moon": "Taurus"})
        # Saturn exalted in Libra, but is it in a kendra? No. Venus 3rd, Mars 3rd.
        self.assertEqual(nb, [])
        self.assertNotIn("neechabhanga", y)

    def test_raja_kendra_trikona_conjunction(self):
        # Aries lagna: Moon lords 4, Sun lords 5. Conjunct in Leo.
        self.assertIn("raja", run({"Moon": "Leo", "Sun": "Leo"})[0])

    def test_raja_mutual_aspect(self):
        # Moon (4th lord) in Aries, Sun (5th lord) in Libra: mutual 7th aspect
        self.assertIn("raja", run({"Moon": "Aries", "Sun": "Libra"})[0])

    def test_raja_parivartana(self):
        # Sun in Cancer, Moon in Leo
        self.assertIn("raja", run({"Sun": "Cancer", "Moon": "Leo"})[0])

    def test_raja_yogakaraka(self):
        # Taurus lagna: Saturn lords 9 and 10; place in house 5 (Virgo)
        y = run({"Saturn": "Virgo", "Sun": "Gemini", "Moon": "Capricorn", "Mars": "Pisces",
                 "Mercury": "Aries", "Jupiter": "Scorpio", "Venus": "Leo"}, lagna=1)[0]
        self.assertIn("raja", y)

    def test_raja_yogakaraka_in_dusthana_negative(self):
        # Saturn yogakaraka for Taurus but in the 12th, nothing associates with
        # the other kendra/trikona lords.
        y = run({"Saturn": "Aries", "Sun": "Gemini", "Moon": "Capricorn", "Mars": "Leo",
                 "Mercury": "Virgo", "Jupiter": "Pisces", "Venus": "Cancer"}, lagna=1)[0]
        self.assertNotIn("raja", y)

    def test_raja_trivial_lagna_lord_does_not_count(self):
        # Aries lagna: Mars owns 1 only through lagna (also 8, not a kendra/trikona
        # besides 1).  Keep all other kendra/trikona lords unassociated with Mars.
        y = run({}, lagna=0)[0]
        self.assertNotIn("raja", y)
        y = run({"Mars": "Aries", "Saturn": "Taurus"})[0]
        self.assertNotIn("raja", y)

    def test_dhana_conjunction(self):
        # Aries lagna: Venus lords 2, Sun lords 5. Conjunct in Gemini.
        self.assertIn("dhana", run({"Venus": "Gemini", "Sun": "Gemini"})[0])

    def test_dhana_second_lord_in_eleventh(self):
        # Venus (2nd lord) in Aquarius (11th)
        self.assertIn("dhana", run({"Venus": "Aquarius", "Saturn": "Aquarius"})[0])
        y = run({"Venus": "Aquarius", "Saturn": "Taurus"})[0]
        self.assertIn("dhana", y)

    def test_dhana_negative(self):
        self.assertNotIn("dhana", run({})[0])

    def test_viparita_raja(self):
        # Aries lagna: Mercury lords 6 (and 3); in the 8th (Scorpio)
        self.assertIn("viparita_raja", run({"Mercury": "Scorpio"})[0])
        self.assertNotIn("viparita_raja", run({"Mercury": "Leo"})[0])

    def test_nodes_never_lords_or_exchange(self):
        y, pv, nb = run({"Rahu": "Aries", "Ketu": "Libra"})
        self.assertNotIn("Rahu", pv + nb)
        self.assertNotIn("Ketu", pv + nb)

    def test_planet_lists_in_graha_order(self):
        _, pv, _ = run({"Mars": "Taurus", "Venus": "Aries", "Sun": "Cancer", "Moon": "Leo"})
        self.assertEqual(pv, [g for g in GRAHAS if g in pv])
        self.assertEqual(len(pv), len(set(pv)))


@unittest.skipUnless(HAVE_SWE, "swisseph not installed")
class UpagrahaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from astrosoft_dataset.eval import swisseph_common as sc
        from astrosoft_dataset.eval.swisseph_upagrahas import compute_upagrahas
        cls.sc = sc
        cls.compute = staticmethod(compute_upagrahas)
        cls.swe = sc.load_swe()

    def jd(self, y, m, d, h):
        return self.swe.julday(y, m, d, h, self.swe.GREG_CAL)

    def check_full(self, ups, ok):
        self.assertTrue(ok)
        self.assertEqual(tuple(ups), UPAGRAHA_NAMES)
        for u in ups.values():
            self.assertIsInstance(u["house"], int)
            self.assertTrue(1 <= u["house"] <= 12)
            self.assertTrue(0.0 <= u["longitude_deg"] < 360.0)
            self.assertIn(u["sign"], SIGNS)
        self.assertNotEqual(ups["Gulika"]["longitude_deg"], ups["Mandi"]["longitude_deg"])

    def test_sun_based_arithmetic(self):
        ups, _ = self.compute(self.jd(2024, 3, 20, 6.0), 28.6, 77.2, 100.0, 3)
        d = (100.0 + 133 + 20 / 60) % 360
        self.assertAlmostEqual(ups["Dhooma"]["longitude_deg"], d, places=9)
        self.assertAlmostEqual(ups["Vyatipata"]["longitude_deg"], 360 - d, places=9)
        self.assertEqual(ups["Dhooma"]["basis"], "sun_based")
        self.assertEqual(ups["Gulika"]["basis"], "time_based")

    def test_dhooma_wraps(self):
        ups, _ = self.compute(self.jd(2024, 3, 20, 6.0), 28.6, 77.2, 300.0, 0)
        self.assertAlmostEqual(ups["Dhooma"]["longitude_deg"], (300 + 133 + 1 / 3) % 360, places=9)

    def test_day_birth(self):
        # Delhi, 2024-03-20 ~ 07:30 UTC = 13:00 IST (day)
        jd = self.jd(2024, 3, 20, 7.5)
        asc = self.sc.sidereal_ascendant(jd, 28.6, 77.2)
        ups, ok = self.compute(jd, 28.6, 77.2, 5.0, self.sc.sign_index(asc))
        self.check_full(ups, ok)
        ups2, ok2 = self.compute(jd, 28.6, 77.2, 5.0, self.sc.sign_index(asc))
        self.assertEqual(ups, ups2)

    def test_night_birth(self):
        jd = self.jd(2024, 3, 20, 20.0)  # ~ 01:30 IST next day
        ups, ok = self.compute(jd, 28.6, 77.2, 5.0, 4)
        self.check_full(ups, ok)

    def test_known_weekday_kala_ordering(self):
        # 2024-03-20 is a Wednesday. Day parts: Mercury, Jupiter, Venus, Saturn, Sun,
        # Moon, Mars, lordless -> Kala (Sun) is part 5, Saturn part 4, Mercury part 1.
        # Ascendant advances with time, so within one day the longitudes (unwrapped)
        # increase with part index.
        jd = self.jd(2024, 3, 20, 7.5)
        ups, ok = self.compute(jd, 28.6, 77.2, 5.0, 0)
        self.assertTrue(ok)
        unwrap = lambda n: (ups[n]["longitude_deg"] - ups["Ardhaprahara"]["longitude_deg"]) % 360
        order = ["Ardhaprahara", "Yamaghantaka", "Gulika", "Kala", "Mrityu"]
        vals = [unwrap(n) for n in order]
        self.assertEqual(vals, sorted(vals))
        self.assertLess(unwrap("Gulika"), unwrap("Mandi"))
        self.assertLess(unwrap("Mandi"), unwrap("Kala"))

    def test_polar_midsummer_and_midwinter(self):
        for (y, m, d) in ((2024, 6, 21), (2024, 12, 21)):
            ups, ok = self.compute(self.jd(y, m, d, 12.0), 78.2, 15.6, 90.0, 5)
            self.assertFalse(ok)
            self.assertEqual(tuple(ups), ("Dhooma", "Vyatipata"))
            for u in ups.values():
                self.assertEqual(u["basis"], "sun_based")
                self.assertIsInstance(u["house"], int)
                self.assertTrue(1 <= u["house"] <= 12)

    def test_polar_equinox_has_time_based(self):
        ups, ok = self.compute(self.jd(2024, 3, 20, 12.0), 78.2, 15.6, 0.0, 0)
        self.assertTrue(ok)
        self.assertEqual(len(ups), 8)


if __name__ == "__main__":
    unittest.main()
