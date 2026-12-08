"""Tests for the open-source SwissEphEngine (no dependency on any private repo)."""

from __future__ import annotations

import datetime
import os
import random
import tempfile
import time
import unittest
from pathlib import Path

from astrosoft_dataset.eval.astro_core_adapter import CachedAstroEngine
from astrosoft_dataset.eval.astro_protocol import (
    DARES_CATEGORIES,
    GRAHAS,
    SIGN_IDX,
    SIGNS,
    VARGA_CODES,
    assert_nine_grahas_chart,
    assert_nine_grahas_dashas,
    assert_nine_grahas_transits,
    chart_from_json,
    chart_to_json,
)

try:
    import swisseph  # noqa: F401
    HAVE_SWE = True
except Exception:  # pragma: no cover
    HAVE_SWE = False

if HAVE_SWE:
    from astrosoft_dataset.eval.swisseph_engine import ENGINE_VERSION, SwissEphEngine

BIRTH = ("1968-10-06T16:35:00Z", 48.55, 3.3)
OTHER = ("1985-03-14T04:10:00Z", -33.87, 151.21)
MANY = [
    BIRTH,
    OTHER,
    ("1850-07-04T09:00:00Z", 51.5, -0.12),       # pre-1900
    ("2001-12-25T23:59:00Z", -22.9, -43.2),      # southern hemisphere
    ("1999-02-28T00:00:00Z", 28.6, 77.2),
    ("1975-09-01T12:30:00+05:30", 19.07, 72.88),  # offset form
]
CLASSICAL = ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn")
BAV_TOTALS = dict(zip(CLASSICAL, (48, 49, 39, 54, 56, 52, 39)))


@unittest.skipUnless(HAVE_SWE, "pyswisseph not installed")
class TestChart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = SwissEphEngine()

    def test_version(self):
        self.assertEqual(self.engine.engine_version, "swisseph-lahiri-ws-v1")
        self.assertEqual(ENGINE_VERSION, self.engine.engine_version)

    def test_validators_many_births(self):
        for b in MANY:
            chart, table = self.engine.compute_person(*b)
            assert_nine_grahas_chart(chart)
            assert_nine_grahas_dashas(table)
            assert_nine_grahas_transits(self.engine.get_transits(*b, "2024-05-01"))
            self.assertEqual(chart["ayanamsha"], "lahiri")
            self.assertEqual(chart["house_system"], "whole_sign")

    def test_ashtakavarga_totals(self):
        for b in MANY:
            chart = self.engine.get_natal_chart(*b)
            self.assertEqual(sum(chart["ashtakavarga_sarva"].values()), 337)
            self.assertEqual(set(chart["ashtakavarga_sarva"]), set(SIGNS))
            for g, want in BAV_TOTALS.items():
                self.assertEqual(sum(chart["ashtakavarga_bhinna"][g].values()), want, (b, g))

    def test_vargas_and_navamsha(self):
        chart = self.engine.get_natal_chart(*BIRTH)
        self.assertEqual(set(chart["vargas"]), set(VARGA_CODES))
        for code, v in chart["vargas"].items():
            self.assertEqual(set(v["planet_signs"]), set(GRAHAS), code)
            self.assertIn(v["lagna_sign"], SIGNS)
        self.assertEqual(chart["navamsha_signs"], chart["vargas"]["D9"]["planet_signs"])
        self.assertEqual(chart["navamsha_lagna"], chart["vargas"]["D9"]["lagna_sign"])

    def test_structural_consistency(self):
        for b in MANY:
            chart = self.engine.get_natal_chart(*b)
            p = chart["planets"]
            self.assertEqual(p["Ketu"]["retrograde"], p["Rahu"]["retrograde"])
            diff = (p["Ketu"]["longitude_deg"] - p["Rahu"]["longitude_deg"]) % 360.0
            self.assertAlmostEqual(diff, 180.0, places=5)
            lag = SIGN_IDX[chart["lagna_sign"]]
            for g in GRAHAS:
                self.assertEqual(p[g]["house"], (SIGN_IDX[p[g]["sign"]] - lag) % 12 + 1)
                self.assertEqual(SIGNS[int(p[g]["longitude_deg"] // 30) % 12], p[g]["sign"])
                self.assertIsNone(p[g]["shadbala_rupa"])
            ruled = sorted(h for g in CLASSICAL for h in p[g]["rules_houses"])
            self.assertEqual(ruled, list(range(1, 13)))
            self.assertEqual(p["Rahu"]["rules_houses"], [])
            self.assertEqual(p["Ketu"]["rules_houses"], [])
            self.assertEqual(set(chart["dares_planets"]), set(DARES_CATEGORIES))
            self.assertEqual(set(chart["dares_houses"]), set(DARES_CATEGORIES))
            self.assertTrue(all(v == [] for v in chart["dares_planets"].values()))
            self.assertTrue(all(v == [] for v in chart["dares_houses"].values()))
            self.assertEqual(sorted(chart["house_hemming"]), list(range(1, 13)))
            self.assertTrue(set(chart["house_hemming"].values()) <= {-1, 0, 1})
            self.assertEqual(chart["moon_sign"], p["Moon"]["sign"])
            self.assertEqual(chart["moon_nakshatra"], p["Moon"]["nakshatra"])
            self.assertTrue(set(chart["functional_benefics"]).isdisjoint(chart["functional_malefics"]))
            for g in p:
                self.assertEqual(p[g]["aspects_houses"], sorted(p[g]["aspects_houses"]))
                self.assertIn((p[g]["house"] + 5) % 12 + 1, p[g]["aspects_houses"])  # 7th

    def test_yogakaraka_and_functional(self):
        # Taurus/Libra lagna -> Saturn yogakaraka (Capricorn=9/4 or 10/5 houses)
        found = {}
        for y in range(1990, 2000):
            for hour in range(0, 24, 3):
                c = self.engine.get_natal_chart(f"{y}-03-10T{hour:02d}:00:00Z", 28.6, 77.2)
                found.setdefault(c["lagna_sign"], c)
        for lagna, planet in (("Taurus", "Saturn"), ("Libra", "Saturn"), ("Cancer", "Mars"),
                              ("Leo", "Mars"), ("Capricorn", "Venus"), ("Aquarius", "Venus")):
            if lagna in found:
                c = found[lagna]
                self.assertTrue(c["planets"][planet]["is_yogakaraka"], lagna)
                self.assertIn(planet, c["functional_benefics"])

    def test_known_sky(self):
        sky = self.engine.sky_positions("2000-01-01")
        self.assertAlmostEqual(sky["Sun"]["longitude_deg"], 256.5, delta=0.1)
        self.assertEqual(sky["Sun"]["sign"], "Sagittarius")
        # independent: tropical sun ~280.4 minus Lahiri ayanamsha ~23.85
        self.assertAlmostEqual(280.4 - 23.85, 256.55, delta=0.1)

    def test_json_roundtrip(self):
        chart = self.engine.get_natal_chart(*BIRTH)
        self.assertEqual(chart_from_json(chart_to_json(chart)), chart)

    def test_mutation_does_not_corrupt_memo(self):
        a = self.engine.get_natal_chart(*BIRTH)
        a["lagna_sign"] = "Nonsense"
        a["planets"]["Sun"]["sign"] = "Nonsense"
        t = self.engine.full_dasha_table(*BIRTH)
        t[0]["md"] = "Nonsense"
        b = self.engine.get_natal_chart(*BIRTH)
        self.assertNotEqual(b["lagna_sign"], "Nonsense")
        self.assertNotEqual(b["planets"]["Sun"]["sign"], "Nonsense")
        self.assertNotEqual(self.engine.full_dasha_table(*BIRTH)[0]["md"], "Nonsense")

    def test_polar(self):
        for iso in ("1990-06-21T12:00:00Z", "1990-12-21T12:00:00Z"):
            chart, table = self.engine.compute_person(iso, 78.2, 15.6)
            assert_nine_grahas_chart(chart)
            assert_nine_grahas_dashas(table)
            self.assertFalse(chart["upagrahas_time_available"], iso)
            self.assertEqual(sum(chart["ashtakavarga_sarva"].values()), 337)


@unittest.skipUnless(HAVE_SWE, "pyswisseph not installed")
class TestDashas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = SwissEphEngine()

    def test_table_shape(self):
        for b in MANY:
            t = self.engine.full_dasha_table(*b)
            self.assertEqual(len(t), 81)
            for a, nxt in zip(t, t[1:]):
                self.assertEqual(a["end_date"], nxt["start_date"])
                self.assertLessEqual(a["start_date"], a["end_date"])
            self.assertEqual([r["start_date"] for r in t], sorted(r["start_date"] for r in t))
            self.assertTrue(all(r["pd"] is None for r in t))
            d0 = datetime.date.fromisoformat(t[0]["start_date"])
            d1 = datetime.date.fromisoformat(t[-1]["end_date"])
            self.assertAlmostEqual((d1 - d0).days, 120 * 365.2425, delta=2)
            birth = b[0][:10] if b[0].endswith("Z") else None
            if birth:
                self.assertLessEqual(t[0]["start_date"], birth)
                hit = self.engine.get_dashas(*b, birth, birth)
                self.assertEqual(len(hit), 1)

    def test_sequence_and_lengths(self):
        order = ["Ketu", "Venus", "Sun", "Moon", "Mars", "Rahu", "Jupiter", "Saturn", "Mercury"]
        years = dict(zip(order, (7, 20, 6, 10, 7, 18, 16, 19, 17)))
        t = self.engine.full_dasha_table(*BIRTH)
        chart = self.engine.get_natal_chart(*BIRTH)
        moon = chart["planets"]["Moon"]["longitude_deg"]
        first = min(int(moon / (360 / 27)), 26) % 9
        for k in range(9):
            md = order[(first + k) % 9]
            block = t[k * 9:(k + 1) * 9]
            self.assertTrue(all(r["md"] == md for r in block))
            self.assertEqual([r["ad"] for r in block], [order[((first + k) % 9 + j) % 9] for j in range(9)])
            for r in block:
                days = (datetime.date.fromisoformat(r["end_date"])
                        - datetime.date.fromisoformat(r["start_date"])).days
                self.assertAlmostEqual(days, years[md] * years[r["ad"]] / 120 * 365.2425, delta=1.5)

    def test_timezone_independence(self):
        base = self.engine.full_dasha_table(*OTHER)
        old = os.environ.get("TZ")
        try:
            for tz in ("Pacific/Auckland", "America/Los_Angeles", "Asia/Kolkata"):
                os.environ["TZ"] = tz
                time.tzset()
                fresh = type(self.engine)()
                self.assertEqual(fresh.full_dasha_table(*OTHER), base)
                self.assertEqual(fresh.get_natal_chart(*OTHER), self.engine.get_natal_chart(*OTHER))
        finally:
            if old is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = old
            time.tzset()

    def test_get_dashas_slicing(self):
        t = self.engine.full_dasha_table(*BIRTH)
        mid = t[10]["start_date"]
        # boundary date: the interval that starts on it (previous one ends there, exclusive)
        one = self.engine.get_dashas(*BIRTH, mid, mid)
        self.assertEqual(len(one), 1)
        self.assertEqual(one[0]["start_date"], mid)
        # inside an interval
        inner = datetime.date.fromisoformat(t[10]["start_date"]) + datetime.timedelta(days=1)
        if inner.isoformat() < t[10]["end_date"]:
            r = self.engine.get_dashas(*BIRTH, inner.isoformat(), inner.isoformat())
            self.assertEqual(len(r), 1)
        rng = self.engine.get_dashas(*BIRTH, t[5]["start_date"], t[8]["start_date"])
        self.assertEqual([x["start_date"] for x in rng][0], t[5]["start_date"])
        self.assertEqual(rng[-1]["start_date"], t[8]["start_date"])
        # copies
        rng[0]["md"] = "X"
        self.assertNotEqual(self.engine.get_dashas(*BIRTH, t[5]["start_date"], t[5]["start_date"])[0]["md"], "X")
        # far outside
        self.assertEqual(self.engine.get_dashas(*BIRTH, "3000-01-01", "3000-02-01"), [])


@unittest.skipUnless(HAVE_SWE, "pyswisseph not installed")
class TestTransits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = SwissEphEngine()

    def test_sky_person_independent(self):
        date = "2023-08-15"
        sky = self.engine.sky_positions(date)
        self.assertEqual(list(sky), list(GRAHAS))
        for b in (BIRTH, OTHER):
            snap = self.engine.get_transits(*b, date)
            chart = self.engine.get_natal_chart(*b)
            lag, moon = SIGN_IDX[chart["lagna_sign"]], SIGN_IDX[chart["moon_sign"]]
            self.assertEqual(snap["date"], date)
            for g in GRAHAS:
                ps = snap["planets"][g]
                self.assertEqual(ps["sign"], sky[g]["sign"])
                self.assertEqual(ps["longitude_deg"], sky[g]["longitude_deg"])
                self.assertEqual(ps["retrograde"], sky[g]["retrograde"])
                si = SIGN_IDX[ps["sign"]]
                self.assertEqual(ps["house_from_lagna"], (si - lag) % 12 + 1)
                self.assertEqual(ps["house_from_moon"], (si - moon) % 12 + 1)
                self.assertEqual(ps["sav_bindus"], chart["ashtakavarga_sarva"][ps["sign"]])
                want = chart["ashtakavarga_bhinna"].get(g, {}).get(ps["sign"], 0)
                self.assertEqual(ps["bav_bindus"], want)
        self.assertEqual(sky["Ketu"]["retrograde"], sky["Rahu"]["retrograde"])
        self.assertTrue(sky["Rahu"]["retrograde"])


@unittest.skipUnless(HAVE_SWE, "pyswisseph not installed")
class TestCached(unittest.TestCase):
    def test_roundtrip(self):
        class Counting(SwissEphEngine):
            calls = 0

            def get_natal_chart(self, *a):
                Counting.calls += 1
                return super().get_natal_chart(*a)

        plain = SwissEphEngine()
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "c.sqlite")
            eng = Counting()
            with CachedAstroEngine(eng, path) as cached:
                self.assertEqual(cached.engine_version, plain.engine_version)
                self.assertEqual(cached.get_natal_chart(*BIRTH), plain.get_natal_chart(*BIRTH))
                self.assertEqual(
                    cached.get_dashas(*BIRTH, "2010-01-01", "2014-01-01"),
                    plain.get_dashas(*BIRTH, "2010-01-01", "2014-01-01"),
                )
                self.assertEqual(
                    cached.get_transits(*BIRTH, "2024-02-02"), plain.get_transits(*BIRTH, "2024-02-02")
                )
            self.assertGreaterEqual(Counting.calls, 1)
            Counting.calls = 0
            with CachedAstroEngine(Counting(), path) as again:
                self.assertEqual(again.get_natal_chart(*BIRTH), plain.get_natal_chart(*BIRTH))
                self.assertEqual(Counting.calls, 0)


# ---- parity vs AstroCoreAdapter (added by integrator) ----


def _core_dir() -> Path | None:
    """Private astro_core checkout for local parity runs, or None (tests skip)."""
    raw = os.environ.get("ASTROSOFT_CORE_PATH")
    p = Path(raw) if raw else Path(__file__).resolve().parents[2] / "astro_core"
    try:
        return p if (p / "packages" / "astro_core").is_dir() else None
    except OSError:
        return None


def _parity_births(n: int = 20) -> list[tuple[str, float, float]]:
    rng = random.Random(20261208)
    out = []
    for _ in range(n):
        dt = datetime.datetime(1900, 1, 1) + datetime.timedelta(
            minutes=rng.randrange(0, 100 * 365 * 24 * 60))
        out.append((dt.strftime("%Y-%m-%dT%H:%M:00Z"),
                    round(rng.uniform(-55.0, 62.0), 4), round(rng.uniform(-180.0, 180.0), 4)))
    return out


# The private backend post-processes longitudes slightly differently (residuals up to
# ~0.015 deg, largest for the Sun), so longitudes are compared within _LON_TOL and a
# discrete field is only compared when the longitude is not within _LON_TOL of the
# division boundary that decides it.
_LON_TOL = 0.02


def _near_boundary(lon: float, step: float) -> bool:
    r = lon % step
    return min(r, step - r) < _LON_TOL


@unittest.skipUnless(HAVE_SWE and _core_dir() is not None,
                     "private astro_core checkout not present (parity is a local-only check)")
class ParityWithAstroCoreTests(unittest.TestCase):
    """SwissEphEngine vs the private AstroCoreAdapter on classical Parashari fields.

    Local-only: skipped wherever ``../astro_core`` (or ASTROSOFT_CORE_PATH) is absent.
    """

    @classmethod
    def setUpClass(cls):
        from astrosoft_dataset.eval.astro_core_adapter import AstroCoreAdapter

        cls.swe = SwissEphEngine()
        cls.core = AstroCoreAdapter(str(_core_dir()))
        cls.births = _parity_births(20)

    def test_d1_positions(self):
        for b in self.births:
            a, c = self.swe.get_natal_chart(*b), self.core.get_natal_chart(*b)
            with self.subTest(birth=b):
                self.assertLess(abs(a["lagna_deg"] - c["lagna_deg"]), _LON_TOL)
                lagna_edge = _near_boundary(a["lagna_deg"], 30.0)
                if not lagna_edge:
                    self.assertEqual(a["lagna_sign"], c["lagna_sign"])
                moon_lon = a["planets"]["Moon"]["longitude_deg"]
                if not _near_boundary(moon_lon, 30.0):
                    self.assertEqual(a["moon_sign"], c["moon_sign"])
                if not _near_boundary(moon_lon, 360.0 / 27.0):
                    self.assertEqual(a["moon_nakshatra"], c["moon_nakshatra"])
                for g in GRAHAS:
                    pa, pc = a["planets"][g], c["planets"][g]
                    d = abs(pa["longitude_deg"] - pc["longitude_deg"]) % 360.0
                    self.assertLess(min(d, 360.0 - d), _LON_TOL, g)
                    if lagna_edge or _near_boundary(pa["longitude_deg"], 30.0):
                        continue
                    self.assertEqual(pa["sign"], pc["sign"], g)
                    self.assertEqual(pa["house"], pc["house"], g)

    def test_d9_d10_signs(self):
        for b in self.births:
            a, c = self.swe.get_natal_chart(*b), self.core.get_natal_chart(*b)
            for code, step in (("D9", 30.0 / 9.0), ("D10", 3.0)):
                with self.subTest(birth=b, varga=code):
                    for g in GRAHAS:
                        if not _near_boundary(a["planets"][g]["longitude_deg"], step):
                            self.assertEqual(a["vargas"][code]["planet_signs"][g],
                                             c["vargas"][code]["planet_signs"][g], g)
                    if not _near_boundary(a["lagna_deg"], step):
                        self.assertEqual(a["vargas"][code]["lagna_sign"],
                                         c["vargas"][code]["lagna_sign"])

    def test_ashtakavarga(self):
        for b in self.births:
            a, c = self.swe.get_natal_chart(*b), self.core.get_natal_chart(*b)
            with self.subTest(birth=b):
                self.assertEqual(a["ashtakavarga_sarva"], c["ashtakavarga_sarva"])
                self.assertEqual(a["ashtakavarga_bhinna"], c["ashtakavarga_bhinna"])

    def test_vimshottari_md_ad_on_sample_dates(self):
        one = datetime.timedelta(days=1)
        for b in self.births:
            born = datetime.date.fromisoformat(b[0][:10])
            for years in (1, 13, 29, 47, 71):
                d = born + datetime.timedelta(days=int(years * 365.25) + 17)
                mine = self.swe.get_dashas(*b, d.isoformat(), d.isoformat())
                self.assertEqual(len(mine), 1, (b, d))
                # Boundary tolerance: accept the period active within +-1 day.
                near = self.core.get_dashas(*b, (d - one).isoformat(), (d + one).isoformat())
                with self.subTest(birth=b, date=d.isoformat()):
                    self.assertIn((mine[0]["md"], mine[0]["ad"]),
                                  {(r["md"], r["ad"]) for r in near})

    def test_transits(self):
        for i, b in enumerate(self.births):
            born = datetime.date.fromisoformat(b[0][:10])
            for years in (20, 45):
                d = (born + datetime.timedelta(days=years * 365 + 31 * i)).isoformat()
                a, c = self.swe.get_transits(*b, d), self.core.get_transits(*b, d)
                for g in GRAHAS:
                    pa, pc = a["planets"][g], c["planets"][g]
                    with self.subTest(birth=b, date=d, graha=g):
                        dd = abs(pa["longitude_deg"] - pc["longitude_deg"]) % 360.0
                        self.assertLess(min(dd, 360.0 - dd), _LON_TOL)
                        self.assertEqual(pa["retrograde"], pc["retrograde"])
                        if _near_boundary(pa["longitude_deg"], 30.0):
                            continue
                        for k in ("sign", "house_from_lagna", "house_from_moon",
                                  "sav_bindus", "bav_bindus"):
                            self.assertEqual(pa[k], pc[k], k)


if __name__ == "__main__":
    unittest.main()
