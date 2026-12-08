import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from astrosoft_dataset.eval.astro_core_adapter import (
    CachedAstroEngine,
    make_engine,
    warm_cache,
    warm_sky,
)

try:
    import swisseph  # noqa: F401
    from astrosoft_dataset.eval.swisseph_engine import ENGINE_VERSION, SwissEphEngine
    HAVE_ENGINE = True
except Exception:  # pragma: no cover
    HAVE_ENGINE = False

BIRTHS = [
    (f"{1950 + i * 3}-{(i % 12) + 1:02d}-{(i % 27) + 1:02d}T{(i * 7) % 24:02d}:15:00Z",
     -50.0 + i * 8.0, -170.0 + i * 27.0)
    for i in range(12)
]
DATES = [f"2019-{(i % 12) + 1:02d}-{(i % 27) + 1:02d}" for i in range(30)]


class _Raising:
    def __init__(self, version):
        self.engine_version = version

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def boom(*a, **k):
            raise AssertionError(f"engine called: {name}")
        return boom


class MakeEngineTests(unittest.TestCase):
    def test_unknown_kind(self):
        with self.assertRaises(ValueError):
            make_engine("bogus")

    @unittest.skipUnless(HAVE_ENGINE, "swisseph engine unavailable")
    def test_swisseph_engine(self):
        e = make_engine("swisseph")
        self.assertIsInstance(e, SwissEphEngine)
        self.assertEqual(e.engine_version, ENGINE_VERSION)


@unittest.skipUnless(HAVE_ENGINE, "swisseph engine unavailable")
class WarmSwissEphTests(unittest.TestCase):
    def test_warm_cache_and_sky(self):
        direct = make_engine("swisseph")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "warm.sqlite"
            st = warm_cache(BIRTHS, cache_path=path, engine_kind="swisseph", workers=2)
            self.assertEqual(st["computed"], len(BIRTHS))
            self.assertEqual(st["engine_version"], ENGINE_VERSION)
            again = warm_cache(BIRTHS, cache_path=path, engine_kind="swisseph", workers=2)
            self.assertEqual(again["computed"], 0)
            self.assertEqual(again["skipped_cached"], len(BIRTHS))

            sk = warm_sky(DATES, cache_path=path, engine_kind="swisseph", workers=2)
            self.assertEqual(sk["computed"], len(set(DATES)))
            sk2 = warm_sky(DATES, cache_path=path, engine_kind="swisseph", workers=2)
            self.assertEqual(sk2["computed"], 0)
            self.assertEqual(sk2["skipped_cached"], len(set(DATES)))

            with CachedAstroEngine(_Raising(ENGINE_VERSION), path) as cached:
                for b in BIRTHS:
                    self.assertEqual(cached.get_natal_chart(*b), direct.get_natal_chart(*b))
                    self.assertEqual(cached.get_dashas(*b, "1990-01-01", "2010-01-01"),
                                     direct.get_dashas(*b, "1990-01-01", "2010-01-01"))
                for d in sorted(set(DATES)):
                    self.assertEqual(cached.get_transits(*BIRTHS[0], d),
                                     direct.get_transits(*BIRTHS[0], d))


class CliAndImportTests(unittest.TestCase):
    def test_parser_engine_choices(self):
        from astrosoft_dataset.probe.train_lgbm import _build_parser
        ap = _build_parser()
        args = ap.parse_args(["--timelines", "x"])
        self.assertEqual(args.engine, "swisseph")
        act = next(a for a in ap._actions if a.dest == "engine")
        self.assertEqual(set(act.choices), {"swisseph", "astro_core", "mock"})

    def test_imports_without_swisseph_or_astro_core(self):
        code = ("import sys; sys.modules['swisseph']=None; sys.modules['astro_core']=None; "
                "import astrosoft_dataset.eval.astro_core_adapter, astrosoft_dataset.probe.train_lgbm")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
