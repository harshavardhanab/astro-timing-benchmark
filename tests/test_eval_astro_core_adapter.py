import datetime
import os
import tempfile
import time
import unittest
from pathlib import Path

from astrosoft_dataset.eval.astro_core_adapter import (
    ENGINE_VERSION,
    AstroCoreAdapter,
    CachedAstroEngine,
    warm_cache,
    warm_sky,
)
from astrosoft_dataset.eval.astro_protocol import (
    GRAHAS,
    SIGN_IDX,
    UPAGRAHA_NAMES,
    VARGA_CODES,
    BirthRef,
    MockAstroEngine,
    assert_nine_grahas_chart,
    assert_nine_grahas_dashas,
    assert_nine_grahas_transits,
    chart_from_json,
    chart_to_json,
    window_astro_context,
)

CORE_DIR = Path(__file__).resolve().parents[2] / "astro_core"
try:
    import swisseph  # noqa: F401

    HAVE_SWE = True
except Exception:
    HAVE_SWE = False
try:
    HAVE_CORE = (CORE_DIR / "packages" / "astro_core").is_dir() and HAVE_SWE
except OSError:
    HAVE_CORE = False

BIRTH = ("1968-10-06T16:35:00Z", 48.55, 3.3)
OTHER = ("1985-03-14T04:10:00Z", -33.87, 151.21)


@unittest.skipUnless(HAVE_CORE, "../astro_core or swisseph unavailable")
class RealEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = AstroCoreAdapter(str(CORE_DIR))

    def test_natal_chart_smoke(self):
        c = self.engine.get_natal_chart(*BIRTH)
        assert_nine_grahas_chart(c)
        self.assertEqual(set(c["planets"]), set(GRAHAS))
        self.assertEqual(len(c["planets"]), 9)
        for g in ("Saturn", "Jupiter", "Mars"):
            self.assertTrue(c["planets"][g]["aspects_houses"], g)
        self.assertEqual(set(c["vargas"]), set(VARGA_CODES))
        for v in c["vargas"].values():
            self.assertEqual(set(v["planet_signs"]), set(GRAHAS))
        self.assertEqual(c["navamsha_signs"], c["vargas"]["D9"]["planet_signs"])
        self.assertEqual(c["navamsha_lagna"], c["vargas"]["D9"]["lagna_sign"])
        self.assertEqual(sum(c["ashtakavarga_sarva"].values()), 337)
        bav = c["ashtakavarga_bhinna"]
        self.assertEqual(
            {g: sum(row.values()) for g, row in bav.items()},
            {"Sun": 48, "Moon": 49, "Mars": 39, "Mercury": 54,
             "Jupiter": 56, "Venus": 52, "Saturn": 39},
        )
        for sign, total in c["ashtakavarga_sarva"].items():
            self.assertEqual(sum(row[sign] for row in bav.values()), total, sign)
        tr = self.engine.get_transits(*BIRTH, "2000-06-15")
        for g in ("Saturn", "Jupiter"):
            self.assertEqual(tr["planets"][g]["bav_bindus"], bav[g][tr["planets"][g]["sign"]])
        self.assertEqual(sorted(c["house_hemming"]), list(range(1, 13)))
        self.assertTrue(c["upagrahas_time_available"])
        self.assertEqual(tuple(c["upagrahas"]), UPAGRAHA_NAMES)
        self.assertEqual(c["lagna_sign"], "Pisces")
        self.assertEqual(c["moon_sign"], "Pisces")
        self.assertEqual(c["planets"]["Moon"]["sign"], c["moon_sign"])
        self.assertTrue(c["yogas"])
        self.assertTrue(c["functional_benefics"] and c["functional_malefics"])
        self.assertEqual(chart_from_json(chart_to_json(c)), c)

    def test_mapped_fields_are_not_silently_constant(self):
        """Guards against schema mismatches that zero a field for every chart."""
        import random

        rng = random.Random(7)
        mks = raja = 0
        bav_values = set()
        n = 60
        for _ in range(n):
            iso = (f"{rng.randint(1900, 2000)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
                   f"T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:00Z")
            c = self.engine.get_natal_chart(iso, rng.uniform(-45, 60), rng.uniform(-120, 120))
            self.assertEqual(len(c["ashtakavarga_bhinna"]), 7)
            mks += any(p["mks"] for p in c["planets"].values())
            raja += any(y == "raja" for y in c["yogas"])
            bav_values.update(c["ashtakavarga_bhinna"]["Saturn"].values())
        self.assertTrue(0 < mks < n, mks)
        self.assertTrue(0 < raja < n, raja)
        self.assertGreater(len(bav_values), 3)

    def test_engine_version_in_constant_and_instance(self):
        self.assertIn("astro_core-cfg", ENGINE_VERSION)
        self.assertTrue(self.engine.engine_version.startswith("astro_core-cfg"))

    def test_dashas_contiguous_half_open_and_unique(self):
        full = self.engine.full_dasha_table(*BIRTH)
        assert_nine_grahas_dashas(full)
        self.assertEqual(len(full), 81)
        for a, b in zip(full, full[1:]):
            self.assertEqual(a["end_date"], b["start_date"])
            self.assertLess(a["start_date"], a["end_date"])
        self.assertTrue(all(r["pd"] is None for r in full))
        win = self.engine.get_dashas(*BIRTH, "1990-01-01", "2000-12-31")
        self.assertEqual(win, sorted(win, key=lambda r: r["start_date"]))
        self.assertTrue(all(r["start_date"] <= "2000-12-31" and r["end_date"] > "1990-01-01" for r in win))
        for a, b in zip(win, win[1:]):
            self.assertEqual(a["end_date"], b["start_date"])
        # Unique containing interval, including on boundary dates.
        boundaries = [r["start_date"] for r in full[30:35]]
        for d in ["1975-06-01", "1999-12-31", "2024-02-29", *boundaries]:
            hit = self.engine.get_dashas(*BIRTH, d, d)
            self.assertEqual(len(hit), 1, d)
            self.assertTrue(hit[0]["start_date"] <= d < hit[0]["end_date"])

    def test_dashas_independent_of_process_timezone(self):
        before = self.engine.full_dasha_table("2000-01-01T23:30:00Z", 28.6, 77.2)
        old = os.environ.get("TZ")
        try:
            os.environ["TZ"] = "Pacific/Auckland"
            time.tzset()
            fresh = AstroCoreAdapter(str(CORE_DIR))
            after = fresh.full_dasha_table("2000-01-01T23:30:00Z", 28.6, 77.2)
        finally:
            if old is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = old
            time.tzset()
        self.assertEqual(before, after)

    def test_transit_sky_is_person_independent(self):
        a = self.engine.get_transits(*BIRTH, "2020-05-17")
        b = self.engine.get_transits(*OTHER, "2020-05-17")
        assert_nine_grahas_transits(a)
        ca, cb = self.engine.get_natal_chart(*BIRTH), self.engine.get_natal_chart(*OTHER)
        self.assertNotEqual(ca["lagna_sign"], cb["lagna_sign"])
        shift = (SIGN_IDX[cb["lagna_sign"]] - SIGN_IDX[ca["lagna_sign"]]) % 12
        for g in GRAHAS:
            pa, pb = a["planets"][g], b["planets"][g]
            self.assertEqual((pa["sign"], pa["longitude_deg"], pa["retrograde"]),
                             (pb["sign"], pb["longitude_deg"], pb["retrograde"]))
            self.assertEqual((pa["house_from_lagna"] - pb["house_from_lagna"]) % 12, shift)
        sky = self.engine.sky_positions("2020-05-17")
        self.assertEqual({g: sky[g]["sign"] for g in GRAHAS}, {g: a["planets"][g]["sign"] for g in GRAHAS})
        self.assertTrue(sky["Rahu"]["retrograde"] and sky["Ketu"]["retrograde"])

    def test_shuffled_chart_date_shift_invariant(self):
        person = BirthRef("p", *BIRTH)
        partner = BirthRef("q", *OTHER)
        midpoint = "2010-07-01"
        real = window_astro_context(self.engine, person, midpoint)
        shuf = window_astro_context(self.engine, person, midpoint, partner)
        self.assertEqual(real["mode"], "real")
        self.assertEqual(shuf["mode"], "shuffled")
        self.assertEqual(real["eval_date"], midpoint)
        self.assertEqual(shuf["chart"], self.engine.get_natal_chart(*OTHER))
        age_real = (datetime.date.fromisoformat(real["eval_date"]) - person.birth_date).days
        age_shuf = (datetime.date.fromisoformat(shuf["eval_date"]) - partner.birth_date).days
        self.assertEqual(age_real, age_shuf)
        self.assertEqual(shuf["transits"]["date"], shuf["eval_date"])
        d = shuf["dasha"]
        self.assertIsNotNone(d)
        self.assertTrue(d["start_date"] <= shuf["eval_date"] < d["end_date"])
        # Partner substituted for itself reproduces the real context.
        self_shuf = window_astro_context(self.engine, partner, midpoint, partner)
        self_real = window_astro_context(self.engine, partner, midpoint)
        self.assertEqual({k: v for k, v in self_shuf.items() if k != "mode"},
                         {k: v for k, v in self_real.items() if k != "mode"})

    def test_cached_real_engine_matches_uncached(self):
        with tempfile.TemporaryDirectory() as tmp:
            with CachedAstroEngine(self.engine, Path(tmp) / "c.sqlite") as cached:
                self.assertEqual(cached.get_natal_chart(*BIRTH), self.engine.get_natal_chart(*BIRTH))
                self.assertEqual(cached.get_dashas(*BIRTH, "1995-01-01", "2005-01-01"),
                                 self.engine.get_dashas(*BIRTH, "1995-01-01", "2005-01-01"))
                self.assertEqual(cached.get_transits(*BIRTH, "2001-02-03"),
                                 self.engine.get_transits(*BIRTH, "2001-02-03"))

    def test_warm_cache_and_sky(self):
        births = [
            (f"{1950 + i}-{(i % 12) + 1:02d}-{(i % 27) + 1:02d}T{(i * 7) % 24:02d}:15:00Z",
             -50.0 + i * 5.0, -170.0 + i * 17.0)
            for i in range(20)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "warm.sqlite"
            stats = warm_cache(births, cache_path=path, astro_core_path=str(CORE_DIR), engine_kind="astro_core", workers=2)
            self.assertEqual(stats["computed"], 20)
            again = warm_cache(births, cache_path=path, astro_core_path=str(CORE_DIR), engine_kind="astro_core", workers=2)
            self.assertEqual(again["computed"], 0)
            self.assertEqual(again["skipped_cached"], 20)
            sk = warm_sky(["2020-01-01", "2020-01-02", "2020-01-01"], cache_path=path,
                          astro_core_path=str(CORE_DIR), engine_kind="astro_core", workers=2)
            self.assertEqual(sk["computed"], 2)
            # Serve from the warmed file with a raising engine: nothing may be recomputed.
            with CachedAstroEngine(_RaisingEngine(self.engine.engine_version), path) as cached:
                for b in births[:5]:
                    self.assertEqual(cached.get_natal_chart(*b), self.engine.get_natal_chart(*b))
                    self.assertEqual(cached.get_dashas(*b, "1990-01-01", "2000-01-01"),
                                     self.engine.get_dashas(*b, "1990-01-01", "2000-01-01"))
                self.assertEqual(cached.get_transits(*births[0], "2020-01-02"),
                                 self.engine.get_transits(*births[0], "2020-01-02"))


class _RaisingEngine:
    def __init__(self, engine_version=None):
        if engine_version:
            self.engine_version = engine_version

    def get_natal_chart(self, *a):
        raise AssertionError("wrapped engine must not be called")

    get_dashas = get_transits = sky_positions = full_dasha_table = get_natal_chart


class _CountingMock(MockAstroEngine):
    def __init__(self):
        self.calls = {"chart": 0, "dashas": 0, "transits": 0}

    def get_natal_chart(self, *a):
        self.calls["chart"] += 1
        return super().get_natal_chart(*a)

    def get_dashas(self, *a):
        self.calls["dashas"] += 1
        return super().get_dashas(*a)

    def get_transits(self, *a):
        self.calls["transits"] += 1
        return super().get_transits(*a)


class CachedEngineTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "nested" / "dir" / "cache.sqlite"
        self.mock = MockAstroEngine()

    def test_hits_equal_uncached(self):
        with CachedAstroEngine(self.mock, self.path) as c:
            for _ in range(2):  # miss, then memory hit
                self.assertEqual(c.get_natal_chart(*BIRTH), self.mock.get_natal_chart(*BIRTH))
                for lo, hi in [("1960-01-01", "1962-01-01"), ("2000-05-05", "2000-05-05"),
                               ("1900-01-01", "2200-01-01"), ("2150-01-01", "2160-01-01")]:
                    self.assertEqual(c.get_dashas(*BIRTH, lo, hi), self.mock.get_dashas(*BIRTH, lo, hi))
                for d in ("1999-12-31", "2024-02-29"):
                    self.assertEqual(c.get_transits(*BIRTH, d), self.mock.get_transits(*BIRTH, d))
                    assert_nine_grahas_transits(c.get_transits(*BIRTH, d))
            ch = c.get_natal_chart(*BIRTH)
            assert_nine_grahas_chart(ch)
            self.assertIsInstance(next(iter(ch["house_hemming"])), int)

    def test_dasha_boundaries_match_mock_exactly(self):
        full = self.mock.get_dashas(*BIRTH, "0001-01-01", "9999-12-31")
        with CachedAstroEngine(self.mock, self.path) as c:
            for iv in full[10:20]:
                for d in (iv["start_date"], iv["end_date"]):
                    self.assertEqual(c.get_dashas(*BIRTH, d, d), self.mock.get_dashas(*BIRTH, d, d))
                    self.assertEqual(c.get_dashas(*BIRTH, d, "2100-01-01"),
                                     self.mock.get_dashas(*BIRTH, d, "2100-01-01"))

    def test_returned_objects_are_independent_copies(self):
        with CachedAstroEngine(self.mock, self.path) as c:
            ch = c.get_natal_chart(*BIRTH)
            ch["planets"]["Sun"]["sign"] = "Nope"
            self.assertNotEqual(c.get_natal_chart(*BIRTH)["planets"]["Sun"]["sign"], "Nope")
            iv = c.get_dashas(*BIRTH, "2000-01-01", "2000-01-01")
            iv[0]["md"] = "Nope"
            self.assertNotEqual(c.get_dashas(*BIRTH, "2000-01-01", "2000-01-01")[0]["md"], "Nope")

    def test_persists_across_reopen_without_calling_engine(self):
        counting = _CountingMock()
        with CachedAstroEngine(counting, self.path) as c:
            ch = c.get_natal_chart(*BIRTH)
            dashas = c.get_dashas(*BIRTH, "1990-01-01", "2010-01-01")
            tr = c.get_transits(*BIRTH, "2005-05-05")
            tr2 = c.get_transits(*OTHER, "2005-05-05")  # same date, other person: sky cached
        self.assertEqual(counting.calls["dashas"], 1)  # one full-table computation
        self.assertEqual(counting.calls["transits"], 1)  # sky computed once per date
        self.assertTrue(self.path.exists())
        self.assertNotEqual(tr["planets"]["Sun"]["house_from_lagna"] is None, True)
        raising = _RaisingEngine()
        with CachedAstroEngine(raising, self.path) as c2:
            self.assertEqual(c2.get_natal_chart(*BIRTH), ch)
            self.assertEqual(c2.get_dashas(*BIRTH, "1990-01-01", "2010-01-01"), dashas)
            self.assertEqual(c2.get_dashas(*BIRTH, "1900-01-01", "1950-01-01"),
                             self.mock.get_dashas(*BIRTH, "1900-01-01", "1950-01-01"))
            self.assertEqual(c2.get_transits(*BIRTH, "2005-05-05"), tr)
        # The other person's chart was never cached, so only the sky was reused.
        self.assertEqual(tr2, self.mock.get_transits(*OTHER, "2005-05-05"))

    def test_many_dashas_queries_compute_table_once(self):
        counting = _CountingMock()
        with CachedAstroEngine(counting, self.path) as c:
            for y in range(1970, 2030):
                c.get_dashas(*BIRTH, f"{y}-01-01", f"{y}-12-31")
        self.assertEqual(counting.calls["dashas"], 1)

    def test_batched_commit_and_close(self):
        import sqlite3

        with CachedAstroEngine(self.mock, self.path, commit_every=1000) as c:
            for i in range(5):
                c.get_natal_chart(f"1970-01-0{i + 1}T00:00:00Z", 10.0, 20.0)
            # Not yet committed: a second connection sees nothing.
            other = sqlite3.connect(self.path)
            self.assertEqual(other.execute("SELECT COUNT(*) FROM natal_charts").fetchone()[0], 0)
            other.close()
        other = sqlite3.connect(self.path)
        self.assertEqual(other.execute("SELECT COUNT(*) FROM natal_charts").fetchone()[0], 5)
        self.assertEqual(other.execute("PRAGMA journal_mode").fetchone()[0], "wal")
        other.close()

    def test_engine_version_keys(self):
        a = _CountingMock()
        b = _CountingMock()
        b.engine_version = ENGINE_VERSION + "-other"
        with CachedAstroEngine(a, self.path) as c:
            c.get_natal_chart(*BIRTH)
        with CachedAstroEngine(b, self.path) as c:
            c.get_natal_chart(*BIRTH)
        self.assertEqual(b.calls["chart"], 1)  # different version -> different key


if __name__ == "__main__":
    unittest.main()
