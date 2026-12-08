import random
import unittest

from astrosoft_dataset.eval.astro_protocol import GRAHAS, SIGN_LORDS, SIGNS, VARGA_CODES
from astrosoft_dataset.eval.swisseph_ashtakavarga import BAV_TOTALS, compute_ashtakavarga
from astrosoft_dataset.eval.swisseph_common import CLASSICAL
from astrosoft_dataset.eval.swisseph_vargas import (
    SHODASHAVARGA_CODES, build_vargas, varga_sign_index, vimsopaka_shodashavarga,
)

# (code, sign index, degree in sign) -> expected varga sign index. Hand computed.
CASES = [
    # D1
    ("D1", 0, 0.0, 0), ("D1", 11, 29.9999, 11),
    # D2: odd Aries/Gemini: first half Leo(4), second Cancer(3); even: reverse
    ("D2", 0, 0.0, 4), ("D2", 0, 14.9999, 4), ("D2", 0, 15.0, 3), ("D2", 0, 29.9999, 3),
    ("D2", 1, 0.0, 3), ("D2", 1, 20.0, 4), ("D2", 2, 29.9999, 3),
    # D3
    ("D3", 0, 0.0, 0), ("D3", 0, 10.0, 4), ("D3", 0, 20.0, 8), ("D3", 0, 29.9999, 8),
    ("D3", 1, 5.0, 1), ("D3", 1, 15.0, 5),
    # D4
    ("D4", 0, 0.0, 0), ("D4", 0, 7.5, 3), ("D4", 0, 15.0, 6), ("D4", 0, 22.5, 9),
    ("D4", 11, 29.9999, 8),
    # D7: odd from sign, even from 7th
    ("D7", 0, 0.0, 0), ("D7", 0, 4.3, 1), ("D7", 0, 29.9999, 6),
    ("D7", 1, 0.0, 7), ("D7", 1, 29.9999, 1),
    # D9
    ("D9", 0, 0.0, 0), ("D9", 0, 1.0, 0), ("D9", 0, 3.34, 1), ("D9", 0, 29.9999, 8),
    ("D9", 1, 0.0, 9), ("D9", 2, 0.0, 6), ("D9", 3, 0.0, 3), ("D9", 3, 3.34, 4),
    ("D9", 4, 0.0, 0),
    # D10
    ("D10", 0, 0.0, 0), ("D10", 0, 3.0, 1), ("D10", 0, 29.9999, 9),
    ("D10", 1, 0.0, 9), ("D10", 1, 3.0, 10), ("D10", 1, 29.9999, 6),
    # D12
    ("D12", 0, 0.0, 0), ("D12", 0, 2.5, 1), ("D12", 4, 0.0, 4), ("D12", 4, 29.9999, 3),
    # D16 movable/fixed/dual -> Aries/Leo/Sagittarius
    ("D16", 0, 0.0, 0), ("D16", 0, 1.875, 1), ("D16", 0, 29.9999, 3 + 12),
    ("D16", 1, 0.0, 4), ("D16", 2, 0.0, 8), ("D16", 2, 29.9999, 11),
    # D20 movable/fixed/dual -> Aries/Sagittarius/Leo
    ("D20", 0, 0.0, 0), ("D20", 0, 1.5, 1), ("D20", 1, 0.0, 8), ("D20", 2, 0.0, 4),
    ("D20", 1, 29.9999, 3),
    # D24
    ("D24", 0, 0.0, 4), ("D24", 0, 1.25, 5), ("D24", 1, 0.0, 3), ("D24", 1, 29.9999, 2),
    # D27
    ("D27", 0, 0.0, 0), ("D27", 1, 0.0, 3), ("D27", 2, 0.0, 6), ("D27", 3, 0.0, 9),
    ("D27", 0, 29.9999, 2),
    # D30
    ("D30", 0, 0.0, 0), ("D30", 0, 4.9999, 0), ("D30", 0, 5.0, 10), ("D30", 0, 10.0, 8),
    ("D30", 0, 18.0, 2), ("D30", 0, 25.0, 6), ("D30", 0, 29.9999, 6),
    ("D30", 1, 0.0, 1), ("D30", 1, 5.0, 5), ("D30", 1, 12.0, 11), ("D30", 1, 20.0, 9),
    ("D30", 1, 25.0, 7), ("D30", 1, 29.9999, 7),
    # D40
    ("D40", 0, 0.0, 0), ("D40", 0, 0.75, 1), ("D40", 0, 29.9999, 3),
    ("D40", 1, 0.0, 6), ("D40", 1, 29.9999, 9),
    # D45
    ("D45", 0, 0.0, 0), ("D45", 1, 0.0, 4), ("D45", 2, 0.0, 8), ("D45", 0, 29.9999, 8),
    # D60
    ("D60", 0, 0.0, 0), ("D60", 0, 0.5, 1), ("D60", 0, 29.9999, 11),
    ("D60", 1, 0.0, 1), ("D60", 1, 0.5, 2),
]


class VargaTests(unittest.TestCase):
    def test_reference_cases(self):
        for code, s, deg, want in CASES:
            with self.subTest(code=code, sign=s, deg=deg):
                self.assertEqual(varga_sign_index(code, s * 30.0 + deg), want % 12)

    def test_every_code_covered(self):
        covered = {c for c, *_ in CASES}
        self.assertEqual(covered, set(SHODASHAVARGA_CODES))
        self.assertTrue(set(VARGA_CODES) <= covered)

    def test_unknown_code(self):
        with self.assertRaises(ValueError):
            varga_sign_index("D99", 10.0)

    def test_vargottama(self):
        self.assertEqual(varga_sign_index("D9", 1.0), 0)
        for lon in (90.0, 93.0, 93.3):
            self.assertEqual(varga_sign_index("D9", lon), 3)
        self.assertEqual(varga_sign_index("D9", 93.4), 4)

    def test_wraparound_and_range(self):
        self.assertEqual(varga_sign_index("D9", 360.0), varga_sign_index("D9", 0.0))
        self.assertEqual(varga_sign_index("D9", -0.0001), varga_sign_index("D9", 359.9999))
        rng = random.Random(1)
        for code in SHODASHAVARGA_CODES:
            for _ in range(300):
                self.assertIn(varga_sign_index(code, rng.uniform(0, 360)), range(12))

    def test_build_vargas_shape(self):
        rng = random.Random(2)
        lons = {g: rng.uniform(0, 360) for g in GRAHAS}
        v = build_vargas(123.4, lons)
        self.assertEqual(tuple(v), tuple(VARGA_CODES))
        for code, chart in v.items():
            self.assertIn(chart["lagna_sign"], SIGNS)
            self.assertEqual(tuple(chart["planet_signs"]), GRAHAS)
            for sign in chart["planet_signs"].values():
                self.assertIn(sign, SIGNS)
            self.assertEqual(chart["lagna_sign"], SIGNS[varga_sign_index(code, 123.4)])


class AshtakavargaTests(unittest.TestCase):
    def test_random_charts(self):
        rng = random.Random(42)
        for _ in range(500):
            psi = {g: rng.randrange(12) for g in GRAHAS}
            lag = rng.randrange(12)
            sarva, bhinna = compute_ashtakavarga(psi, lag)
            self.assertEqual(tuple(sarva), SIGNS)
            self.assertEqual(sum(sarva.values()), 337)
            self.assertEqual(tuple(bhinna), CLASSICAL)
            for p in CLASSICAL:
                self.assertEqual(tuple(bhinna[p]), SIGNS)
                self.assertEqual(sum(bhinna[p].values()), BAV_TOTALS[p])
                self.assertTrue(all(0 <= c <= 8 for c in bhinna[p].values()))
            for s in SIGNS:
                self.assertEqual(sarva[s], sum(bhinna[p][s] for p in CLASSICAL))
                self.assertTrue(0 <= sarva[s] <= 56)

    def test_known_sun_bav(self):
        # Everything in Aries: Sun's BAV in Aries gets bindus from references whose table has house 1.
        psi = {g: 0 for g in CLASSICAL}
        _s, b = compute_ashtakavarga(psi, 0)
        self.assertEqual(b["Sun"]["Aries"], 3)  # Sun, Mars, Saturn contribute house 1
        self.assertEqual(b["Sun"]["Leo"], 2)  # house 5: only Mercury and Jupiter


class VimsopakaTests(unittest.TestCase):
    def test_range_and_nodes(self):
        rng = random.Random(7)
        for _ in range(300):
            lons = {g: rng.uniform(0, 360) for g in GRAHAS}
            r = vimsopaka_shodashavarga(lons)
            self.assertEqual(tuple(r), GRAHAS)
            self.assertIsNone(r["Rahu"])
            self.assertIsNone(r["Ketu"])
            for p in CLASSICAL:
                self.assertGreaterEqual(r[p], 5.0)
                self.assertLessEqual(r[p], 20.0)

    def test_own_sign_component(self):
        # Sun at 10 Leo: D1 own. D12 (5th part -> Leo+... check): use D1 and verify total
        # monotonic: a planet whose lord-of-sign is itself in a varga must get 20 there.
        lons = {g: 0.0 for g in GRAHAS}
        lons["Mars"] = 5.0  # Aries 5deg: D1 Aries (Mars own)
        self.assertEqual(SIGN_LORDS[SIGNS[varga_sign_index("D1", 5.0)]], "Mars")
        score = vimsopaka_shodashavarga(lons)["Mars"]
        # Mars in D1 contributes 3.5*20 = 70 of 400 at least.
        self.assertGreaterEqual(score, 70 / 20.0 + 5.0 * 16.5 / 20.0)

    def test_all_vargas_own_scores_20(self):
        # Find a longitude where Moon (Cancer lord) is in Cancer in every varga: not generally
        # possible, so check the weaker invariant using Sun at 0 Leo-ish boundaries:
        # a planet exalted/own in D1 gets full D1 weight.
        lons = {g: 0.0 for g in GRAHAS}
        lons["Sun"] = 125.0  # 5 deg Leo, own sign
        s = vimsopaka_shodashavarga(lons)["Sun"]
        self.assertGreaterEqual(s, 3.5 + 5.0 * 16.5 / 20.0)
        # Exaltation counted as own in D1: Sun exalted in Aries.
        lons["Sun"] = 10.0
        s2 = vimsopaka_shodashavarga(lons)["Sun"]
        self.assertGreaterEqual(s2, 3.5 + 5.0 * 16.5 / 20.0)

    def test_perfect_when_every_varga_is_own(self):
        # Monkeypatch-free construction: Saturn at 0 Capricorn+ is not own everywhere,
        # so verify the formula directly via a synthetic all-own patch of varga_sign_index.
        from astrosoft_dataset.eval import swisseph_vargas as m
        orig = m.varga_sign_index
        try:
            m.varga_sign_index = lambda code, lon: 4  # Leo in every varga
            lons = {g: 130.0 for g in GRAHAS}
            self.assertEqual(m.vimsopaka_shodashavarga(lons)["Sun"], 20.0)
        finally:
            m.varga_sign_index = orig


if __name__ == "__main__":
    unittest.main()
