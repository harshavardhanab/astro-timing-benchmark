import copy
import datetime
import unittest

from astrosoft_dataset.eval.astro_protocol import (
    DARES_CATEGORIES, GRAHAS, SIGN_LORDS, SIGNS, UPAGRAHA_NAMES, VARGA_CODES,
    BirthRef, MockAstroEngine, ToolContext, assert_nine_grahas_chart,
    assert_nine_grahas_dashas, assert_nine_grahas_transits, chart_from_json,
    chart_to_json, shifted_date, window_astro_context,
)

A = ("1980-03-04T05:06:07Z", 12.97, 77.59)
B = ("1992-11-20T22:10:00Z", 28.61, 77.21)


class TestMock(unittest.TestCase):
    def setUp(self):
        self.e = MockAstroEngine()

    def test_invariant_and_consistency(self):
        for b in (A, B):
            c = self.e.get_natal_chart(*b)
            assert_nine_grahas_chart(c)
            assert_nine_grahas_dashas(self.e.get_dashas(*b, "2000-01-01", "2010-01-01"))
            assert_nine_grahas_transits(self.e.get_transits(*b, "2015-06-01"))
            self.assertEqual(sum(c["ashtakavarga_sarva"].values()), 337)
            self.assertEqual(set(c["upagrahas"]), set(UPAGRAHA_NAMES))
            self.assertEqual(set(c["dares_planets"]), set(DARES_CATEGORIES))
            self.assertEqual(set(c["dares_houses"]), set(DARES_CATEGORIES))
            self.assertEqual(set(c["vargas"]), set(VARGA_CODES))
            self.assertEqual(set(c["navamsha_signs"]), set(GRAHAS))
            li = SIGNS.index(c["lagna_sign"])
            for g, p in c["planets"].items():
                self.assertEqual(p["house"], (SIGNS.index(p["sign"]) - li) % 12 + 1)
                want = [h for h in range(1, 13) if g not in ("Rahu", "Ketu")
                        and SIGN_LORDS[SIGNS[(li + h - 1) % 12]] == g]
                self.assertEqual(p["rules_houses"], want)
            self.assertAlmostEqual((c["planets"]["Rahu"]["longitude_deg"] + 180) % 360,
                                   c["planets"]["Ketu"]["longitude_deg"], places=4)
            for g, row in c["ashtakavarga_bhinna"].items():
                self.assertTrue(all(0 <= v <= 8 for v in row.values()))

    def test_yoga_vocabulary_reachable(self):
        seen = set()
        for i in range(40):
            seen.update(self.e.get_natal_chart(f"19{50+i}-01-01T00:00:00Z", 10.0, 20.0)["yogas"])
        for key in ("raja", "dhana", "gajakesari", "viparita"):
            self.assertTrue(any(key in y for y in seen), key)

    def test_determinism_and_difference(self):
        self.assertEqual(self.e.get_natal_chart(*A), MockAstroEngine().get_natal_chart(*A))
        self.assertNotEqual(self.e.get_natal_chart(*A), self.e.get_natal_chart(*B))

    def test_json_round_trip(self):
        c = self.e.get_natal_chart(*A)
        c2 = chart_from_json(chart_to_json(c))
        self.assertEqual(c, c2)
        self.assertTrue(all(isinstance(k, int) for k in c2["house_hemming"]))

    def test_dashas_contiguous_and_cover(self):
        ivs = self.e.get_dashas(*A, "1990-01-01", "2020-12-31")
        self.assertTrue(ivs)
        for x, y in zip(ivs, ivs[1:]):
            self.assertEqual(x["end_date"], y["start_date"])
            self.assertLess(x["start_date"], x["end_date"])
        self.assertLessEqual(ivs[0]["start_date"], "1990-01-01")
        self.assertGreater(ivs[-1]["end_date"], "2020-12-31")
        self.assertTrue(all(iv["pd"] is None for iv in ivs))
        one = self.e.get_dashas(*A, "2005-05-05", "2005-05-05")
        self.assertEqual(len(one), 1)

    def test_transit_sky_person_independent(self):
        ta, tb = self.e.get_transits(*A, "2015-06-01"), self.e.get_transits(*B, "2015-06-01")
        for g in GRAHAS:
            for k in ("sign", "longitude_deg", "retrograde"):
                self.assertEqual(ta["planets"][g][k], tb["planets"][g][k])
        # slow planets move slowly
        t2 = self.e.get_transits(*A, "2015-06-02")
        self.assertLess(abs(t2["planets"]["Saturn"]["longitude_deg"] - ta["planets"]["Saturn"]["longitude_deg"]), 0.1)


class TestValidators(unittest.TestCase):
    def setUp(self):
        self.e = MockAstroEngine()

    def test_reject_uranus(self):
        c = copy.deepcopy(self.e.get_natal_chart(*A))
        c["planets"]["Uranus"] = c["planets"].pop("Ketu")
        with self.assertRaises((AssertionError, ValueError)):
            assert_nine_grahas_chart(c)
        c = copy.deepcopy(self.e.get_natal_chart(*A))
        c["navamsha_signs"]["Uranus"] = "Aries"
        with self.assertRaises((AssertionError, ValueError)):
            assert_nine_grahas_chart(c)
        c = copy.deepcopy(self.e.get_natal_chart(*A))
        c["planets"]["Sun"]["house"] = 13
        with self.assertRaises((AssertionError, ValueError)):
            assert_nine_grahas_chart(c)
        ivs = copy.deepcopy(self.e.get_dashas(*A, "2000-01-01", "2001-01-01"))
        ivs[0]["ad"] = "Uranus"
        with self.assertRaises((AssertionError, ValueError)):
            assert_nine_grahas_dashas(ivs)
        t = copy.deepcopy(self.e.get_transits(*A, "2015-06-01"))
        t["planets"]["Uranus"] = t["planets"].pop("Rahu")
        with self.assertRaises((AssertionError, ValueError)):
            assert_nine_grahas_transits(t)


class TestShuffle(unittest.TestCase):
    def setUp(self):
        self.e = MockAstroEngine()
        self.p = BirthRef("p", *A)
        self.q = BirthRef("q", *B)

    def test_alignment(self):
        mid = "2010-07-15"
        ev = shifted_date(mid, self.p, self.q)
        d = datetime.date.fromisoformat
        self.assertEqual(d(ev) - self.q.birth_date, d(mid) - self.p.birth_date)
        self.assertEqual(shifted_date(ev, self.q, self.p), mid)

    def test_real_vs_shuffled(self):
        mid = "2010-07-15"
        real = window_astro_context(self.e, self.p, mid)
        shuf = window_astro_context(self.e, self.p, mid, self.q)
        self.assertEqual((real["mode"], shuf["mode"]), ("real", "shuffled"))
        self.assertEqual(real["eval_date"], mid)
        self.assertEqual(shuf["eval_date"], shifted_date(mid, self.p, self.q))
        self.assertNotEqual(real["chart"], shuf["chart"])
        self.assertEqual(shuf["chart"], self.e.get_natal_chart(*B))
        self.assertIsNotNone(real["dasha"])
        self.assertLessEqual(real["dasha"]["start_date"], mid)
        self.assertGreater(real["dasha"]["end_date"], mid)

    def test_tool_context(self):
        tc = ToolContext(self.e, self.p, self.q)
        self.assertEqual(tc.natal_chart(), self.e.get_natal_chart(*B))
        ev = shifted_date("2010-07-15", self.p, self.q)
        self.assertEqual(tc.transits("2010-07-15")["date"], ev)
        self.assertEqual(tc.dashas("2010-07-15", "2010-07-15"), self.e.get_dashas(*B, ev, ev))
        real = ToolContext(self.e, self.p)
        self.assertEqual(real.natal_chart(), self.e.get_natal_chart(*A))


if __name__ == "__main__":
    unittest.main()
