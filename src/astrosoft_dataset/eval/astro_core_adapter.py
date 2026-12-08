"""Engine factory, SQLite-backed cache and bulk warm-up for the ephemeris engines.

Two engines implement the ``AstroEngine`` interface:

  * ``SwissEphEngine`` (``eval/swisseph_engine.py``): the open-source, self-contained
    default (``engine_kind="swisseph"``), built on pyswisseph only.
  * ``AstroCoreAdapter`` (this module): an optional private backend wrapping
    ``../astro_core/packages/astro_core`` in-process, kept for local parity checks
    (``engine_kind="astro_core"``).

Importing this module never imports astro_core or swisseph; that happens lazily in
``make_engine`` / the adapter constructor, which raise ``RuntimeError`` if missing.

``CachedAstroEngine`` wraps any ``AstroEngine`` (either engine or the mock) with an
in-memory LRU in front of a SQLite file. ``warm_cache`` / ``warm_sky`` fill that
file in parallel before a big run, for either engine.

Conventions (match ``MockAstroEngine``):
  * Dasha intervals are half-open ``[start_date, end_date)`` with ``end_date``
    equal to the next interval's ``start_date``; a query returns the intervals
    with ``start <= query_end and end > query_start``, sorted by start.
  * Transits are evaluated at 12:00 UTC of the target date.
"""

from __future__ import annotations

import bisect
import collections
import hashlib
import json
import os
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .astro_protocol import (
    DARES_CATEGORIES,
    GRAHAS,
    SIGN_IDX,
    SIGNS,
    UPAGRAHA_NAMES,
    VARGA_CODES,
    DashaInterval,
    NatalChart,
    PlanetState,
    TransitSnapshot,
    assert_nine_grahas_chart,
    assert_nine_grahas_dashas,
    assert_nine_grahas_transits,
    chart_from_json,
    chart_to_json,
)

# Bump ADAPTER_REV whenever the mapping below changes the produced payloads.
ADAPTER_REV = 2
_EXPECTED_CFG_VERSION = "1.4"
# Static version string, used by the cache for engines that do not expose their
# own ``engine_version`` (e.g. the mock). ``AstroCoreAdapter.engine_version``
# additionally carries the live settings hash.
# Marana Karaka Sthana: the house in which each graha is classically powerless.
_MKS_HOUSE = {"Sun": 12, "Moon": 8, "Mars": 7, "Mercury": 7, "Jupiter": 3,
              "Venus": 6, "Saturn": 1, "Rahu": 9}

ENGINE_VERSION = f"astro_core-cfg{_EXPECTED_CFG_VERSION}-adapter{ADAPTER_REV}"

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CORE_DIR = "../astro_core"
_FULL_RANGE = ("0001-01-01", "9999-12-31")

_NATURAL_MALEFICS = {"Sun", "Mars", "Saturn", "Rahu", "Ketu"}
_NATURAL_BENEFICS = {"Moon", "Mercury", "Jupiter", "Venus"}


# --------------------------------------------------------------------------
# Person-independent -> person-dependent transit derivation (pure Python)
# --------------------------------------------------------------------------

def transit_from_sky(date: str, sky: dict, chart_view: dict) -> TransitSnapshot:
    """Derive a ``TransitSnapshot`` from sky positions and a natal chart view.

    ``sky`` maps graha -> {sign, longitude_deg, retrograde}. ``chart_view`` has
    ``lagna_idx``, ``moon_idx``, ``sarva`` and ``bhinna`` (see ``_chart_view``).
    """
    lagna_idx, moon_idx = chart_view["lagna_idx"], chart_view["moon_idx"]
    sarva, bhinna = chart_view["sarva"], chart_view["bhinna"]
    planets: dict[str, Any] = {}
    for g in GRAHAS:
        s = sky[g]
        sign = s["sign"]
        si = SIGN_IDX[sign]
        planets[g] = {
            "sign": sign,
            "longitude_deg": s["longitude_deg"],
            "house_from_lagna": (si - lagna_idx) % 12 + 1,
            "house_from_moon": (si - moon_idx) % 12 + 1,
            "retrograde": s["retrograde"],
            "sav_bindus": sarva[sign],
            "bav_bindus": bhinna.get(g, {}).get(sign, 0),
        }
    return {"date": date[:10], "planets": planets}  # type: ignore[return-value]


def _chart_view(chart: NatalChart) -> dict:
    return {
        "lagna_idx": SIGN_IDX[chart["lagna_sign"]],
        "moon_idx": SIGN_IDX[chart["moon_sign"]],
        "sarva": chart["ashtakavarga_sarva"],
        "bhinna": chart["ashtakavarga_bhinna"],
    }


# --------------------------------------------------------------------------
# AstroCoreAdapter
# --------------------------------------------------------------------------

def _resolve_core_base(astro_core_path: str | None) -> Path:
    """Directory that must be on sys.path so ``packages.astro_core`` imports work."""
    raw = astro_core_path or os.environ.get("ASTROSOFT_CORE_PATH") or _DEFAULT_CORE_DIR
    p = Path(raw)
    if not p.is_absolute():
        # Relative paths are resolved against the repo root first, then the cwd.
        cand = (_REPO_ROOT / p).resolve()
        p = cand if cand.exists() else p.resolve()
    # Accept the repo root, its packages/ dir, or packages/astro_core itself.
    for base in (p, p.parent, p.parent.parent):
        if (base / "packages" / "astro_core").is_dir():
            return base
    raise RuntimeError(
        f"astro_core not found under {p} (expected <root>/packages/astro_core); "
        "set --astro-core-path or ASTROSOFT_CORE_PATH"
    )


class AstroCoreAdapter:
    """``AstroEngine`` backed by astro_core. Not thread-safe (small per-instance memo)."""

    def __init__(self, astro_core_path: str | None = None) -> None:
        base = _resolve_core_base(astro_core_path)
        if str(base) not in sys.path:
            sys.path.insert(0, str(base))
        try:
            import swisseph  # noqa: F401
            from packages.astro_core.charts.d1_rasi import build as build_d1
            from packages.astro_core.charts.varga_builder import build_many_vargas
            from packages.astro_core.config.astro_config import DEFAULT_CONFIG
            from packages.astro_core.dares.dares_engine import compute_dares_bundle
            from packages.astro_core.dashas import vimshottari as vim
            from packages.astro_core.domain.models.birth import BirthDetails
            from packages.astro_core.strengths.ashtakavarga import compute_ashtakavarga_from_d1
            from packages.astro_core.transits import api as transit_api
            from packages.astro_core.yogas.yoga_engine import compute_yoga_bundle
        except Exception as exc:  # ImportError, or an astro_core import-time failure
            raise RuntimeError(
                f"Cannot load astro_core from {base} (needs pyswisseph and python-dateutil "
                f"in this interpreter): {type(exc).__name__}: {exc}"
            ) from exc

        self._build_d1 = build_d1
        self._build_many_vargas = build_many_vargas
        self._cfg = DEFAULT_CONFIG
        self._dares = compute_dares_bundle
        self._vim = vim
        self._BirthDetails = BirthDetails
        self._av = compute_ashtakavarga_from_d1
        self._tapi = transit_api
        self._yogas = compute_yoga_bundle
        self._rt = None  # lazily built SweRuntime for sky positions

        cfg_version = str(getattr(DEFAULT_CONFIG, "version", "?"))
        try:
            shash = str(DEFAULT_CONFIG.settings_hash())[:8]
        except Exception:
            shash = "nohash"
        self.engine_version = f"astro_core-cfg{cfg_version}-{shash}-adapter{ADAPTER_REV}"
        self.core_base = base

        self._year_days = (
            vim._extract_configured_year_days(DEFAULT_CONFIG) or vim.DEFAULT_YEAR_DAYS
        )
        self._memo: collections.OrderedDict[tuple, tuple] = collections.OrderedDict()
        self._memo_max = 8

    # -- shared per-person computation ----------------------------------

    def _birth(self, birth_utc_iso: str, lat: float, lon: float):
        # Cohort birth times are exact UTC; tzid="UTC" avoids historical tz ambiguity.
        return self._BirthDetails(
            iso_local=birth_utc_iso.replace("Z", "+00:00"), tzid="UTC", lat=lat, lon=lon
        )

    def compute_person(
        self, birth_utc_iso: str, lat: float, lon: float
    ) -> tuple[NatalChart, list[DashaInterval]]:
        """Natal chart and the full 120-year depth-2 dasha table, sharing one D1 build."""
        key = (birth_utc_iso, round(lat, 5), round(lon, 5))
        hit = self._memo.get(key)
        if hit is not None:
            self._memo.move_to_end(key)
            return hit
        birth = self._birth(birth_utc_iso, lat, lon)
        d1 = self._build_d1(birth, self._cfg)
        chart = self._chart_from_d1(birth, d1)
        moon = next(p for p in d1["planets"] if p["name"] == "Moon")
        table = self._dasha_table(birth, float(moon["placement"]["longitude"]))
        assert_nine_grahas_chart(chart)
        assert_nine_grahas_dashas(table)
        self._memo[key] = (chart, table)
        while len(self._memo) > self._memo_max:
            self._memo.popitem(last=False)
        return chart, table

    # -- AstroEngine ------------------------------------------------------

    def get_natal_chart(self, birth_utc_iso: str, lat: float, lon: float) -> NatalChart:
        return self.compute_person(birth_utc_iso, lat, lon)[0]

    def full_dasha_table(self, birth_utc_iso: str, lat: float, lon: float) -> list[DashaInterval]:
        """Every depth-2 interval of the 120-year cycle, sorted, contiguous, half-open."""
        return self.compute_person(birth_utc_iso, lat, lon)[1]

    def get_dashas(
        self, birth_utc_iso: str, lat: float, lon: float, start_date: str, end_date: str
    ) -> list[DashaInterval]:
        table = self.full_dasha_table(birth_utc_iso, lat, lon)
        return slice_dasha_table(table, start_date, end_date)

    def sky_positions(self, target_date: str) -> dict:
        """Sidereal sign/longitude/retrograde for the 9 grahas at 12:00 UTC of the date.

        Person-independent. Uses astro_core's own ``sample_positions_timeseries``
        (same config, Lahiri ayanamsha, mean nodes as ``compute_transit_snapshot``,
        which itself needs a natal chart and costs more).
        """
        y, m, d = (int(x) for x in target_date[:10].split("-"))
        dt = datetime(y, m, d, 12, 0, tzinfo=timezone.utc)
        if self._rt is None:
            self._rt = self._tapi._runtime(self._cfg)
        samples = self._tapi.sample_positions_timeseries(
            start_dt_utc=dt, end_dt_utc=dt, bodies=list(GRAHAS), rt=self._rt
        )
        per_body = samples[0].per_body
        sky: dict[str, dict] = {}
        for g in GRAHAS:
            b = per_body[g]
            sky[g] = {
                "sign": b["sign"],
                "longitude_deg": float(b["longitude"]),
                "retrograde": bool(b["speed_deg_per_day"] < 0.0),
            }
        # astro_core's transit helper derives Ketu's speed as -Rahu's, so Ketu comes out
        # direct while Rahu is retrograde. The nodes are always 180 degrees apart and move
        # together (and the natal chart marks both retrograde), so mirror Rahu's flag.
        sky["Ketu"]["retrograde"] = sky["Rahu"]["retrograde"]
        return sky

    def get_transits(
        self, birth_utc_iso: str, lat: float, lon: float, target_date: str
    ) -> TransitSnapshot:
        chart = self.get_natal_chart(birth_utc_iso, lat, lon)
        snap = transit_from_sky(target_date, self.sky_positions(target_date), _chart_view(chart))
        assert_nine_grahas_transits(snap)
        return snap

    # -- dashas -----------------------------------------------------------

    def _dasha_table(self, birth, moon_sidereal: float) -> list[DashaInterval]:
        res = self._vim.build_vimshottari_from_moon(
            moon_longitude_sidereal=moon_sidereal,
            birth_datetime=datetime.fromisoformat(birth.iso_local),
            depth=2,
            year_days=self._year_days,
        )
        out: list[DashaInterval] = []
        for row in res["flat"]:
            if row["level"] != "antardasha":
                continue
            md, ad = row["path"].split("/")
            out.append({
                "md": md, "ad": ad, "pd": None,  # type: ignore[typeddict-item]
                "start_date": row["start"][:10], "end_date": row["end"][:10],
            })
        # Rows are emitted MD-by-MD in time order; sort defensively.
        out.sort(key=lambda r: (r["start_date"], r["end_date"]))
        return out

    # -- natal chart mapping ----------------------------------------------

    def _chart_from_d1(self, birth, d1: dict) -> NatalChart:
        planets_raw = {p["name"]: p for p in d1["planets"] if p["name"] in GRAHAS}
        if set(planets_raw) != set(GRAHAS):
            raise RuntimeError(f"astro_core returned grahas {sorted(planets_raw)}")

        # aspects_houses: astro_core leaves aspects_view.casts_on.houses empty, so invert
        # d1["aspects_by_house"] (house -> [{planet, type}]) skipping occupants.
        aspect_houses: dict[str, set[int]] = {g: set() for g in GRAHAS}
        for h, entries in d1["aspects_by_house"].items():
            for e in entries:
                if e.get("type") == "occupant":
                    continue
                if e["planet"] in aspect_houses:
                    aspect_houses[e["planet"]].add(int(h))

        planets: dict[str, PlanetState] = {}
        for g in GRAHAS:
            p = planets_raw[g]
            pl, st, ro = p["placement"], p["state"], p["roles"]
            flags = (p.get("dignities") or {}).get("flags") or {}
            if flags.get("is_exalted"):
                dignity = "exalted"
            elif flags.get("is_moolatrikona"):
                dignity = "moolatrikona"
            elif flags.get("is_own_sign"):
                dignity = "own"
            elif flags.get("is_debilitated"):
                dignity = "debilitated"
            elif flags.get("in_friends_sign"):
                dignity = "friendly"
            elif flags.get("in_enemys_sign"):
                dignity = "enemy"
            else:
                dignity = "neutral"
            cinfo = st.get("combust") or {}
            combust = bool(st.get("is_combust"))
            prox = 0.0
            if combust:
                dist, thr = cinfo.get("distance_deg"), cinfo.get("threshold_deg")
                if dist is not None and thr:
                    prox = max(0.0, 1.0 - float(dist) / float(thr))
                else:
                    prox = 1.0
            ss = st.get("special_states") or {}
            strengths = p.get("strengths") or {}
            shadbala = (strengths.get("shadbala") or {}).get("total_rupa")
            vimso = (
                ((strengths.get("vimsopaka") or {}).get("scheme_totals") or {})
                .get("shodashavarga") or {}
            ).get("total")
            nak = p.get("nakshatra") or {}
            planets[g] = {
                "planet": g,
                "sign": pl["sign"],
                "house": int(pl["house"]),
                "longitude_deg": float(pl["longitude"]),
                "nakshatra": nak.get("name", ""),
                "pada": int(nak.get("pada", 0) or 0),
                "dignity": dignity,
                "retrograde": bool(pl.get("retrograde")),
                "combust": combust,
                "combustion_proximity": float(prox),
                "rules_houses": sorted(int(h) for h in p.get("lord_of_houses", [])),
                "aspects_houses": sorted(aspect_houses[g]),
                "shadbala_rupa": None if shadbala is None else float(shadbala),
                "vimsopaka_shodashavarga": None if vimso is None else float(vimso),
                # astro_core exposes both under roles.
                "is_yogakaraka": bool(ro.get("is_yogakaraka")),
                "is_maraka": bool(ro.get("is_maraka")),
                "is_in_planetary_war": bool(st.get("is_in_planetary_war")),
                # astro_core hard-codes special_states["mks"] = False, so apply
                # the classical Marana Karaka Sthana houses here.
                "mks": bool(ss.get("mks")) or _MKS_HOUSE.get(g) == int(pl["house"]),
                "mrityu_bhaga": bool(ss.get("mrityu_bhaga")),
                "is_gandanta": bool(ss.get("is_gandanta")),
                "pushkara": bool(ss.get("pushkara_bhaga") or ss.get("pushkara_amsha")),
            }  # type: ignore[assignment]

        bucket = {g: planets_raw[g]["roles"].get("functional_for_lagna") for g in GRAHAS}
        func_ben = [g for g in GRAHAS if bucket[g] == "benefic"]
        func_mal = [g for g in GRAHAS if bucket[g] == "malefic"]

        moon_lon, sun_lon = planets["Moon"]["longitude_deg"], planets["Sun"]["longitude_deg"]
        waxing = (moon_lon - sun_lon) % 360.0 < 180.0
        hemming = _compute_house_hemming(d1, planets_raw, bucket, moon_lon, sun_lon)

        vargas_raw = self._build_many_vargas(
            birth, varga_codes=list(VARGA_CODES), cfg=self._cfg, ephe_path="", include_nodes=True
        )
        vargas: dict[str, Any] = {}
        for code in VARGA_CODES:
            v = vargas_raw[code]
            vargas[code] = {
                "lagna_sign": v["ascendant"]["sign"],
                "planet_signs": {
                    pp["name"]: pp["placement"]["sign"] for pp in v["planets"] if pp["name"] in GRAHAS
                },
            }
        # Order planet_signs by GRAHAS for stable JSON.
        for code in vargas:
            vargas[code]["planet_signs"] = {g: vargas[code]["planet_signs"][g] for g in GRAHAS}

        av = self._av(d1, self._cfg)
        sarva = {s: int(av["sarvashtakavarga"][s]) for s in SIGNS}
        # astro_core keys BAV tables by lowercase graha name (plus "lagna").
        bav_raw = av["bhinna_ashtakavarga"]
        bhinna = {
            g: {s: int(row[s]) for s in SIGNS}
            for g in GRAHAS
            if (row := bav_raw.get(g.lower(), bav_raw.get(g))) is not None
        }
        if len(bhinna) < 7:
            raise RuntimeError(f"astro_core returned BAV for only {sorted(bhinna)}; schema changed?")
        yb = self._yogas(d1)
        # astro_core reports "raja" for every chart, because the lagna lord
        # always owns a kendra and a trikona (house 1 is both). Keep the key
        # only when a non-trivial raja yoga applies: two distinct lords
        # associated, or one planet owning a kendra and a trikona other than
        # the lagna (a true yogakaraka).
        found = set(yb["summary"]["found_keys"])
        if not any(
            e.get("applies")
            and (len(set(e.get("planets_involved") or ())) >= 2
                 or 1 not in (e.get("houses_involved") or ()))
            for e in (yb.get("raja") or ())
        ):
            found.discard("raja")
        yogas = sorted(found)
        dares = self._dares(d1, d9_chart=vargas_raw["D9"])
        dares_src = {
            "rajayoga": dares.get("rajayoga", []),
            "dhana": dares.get("dhana", []),
            "arishta_threats": (dares.get("arishta") or {}).get("threats", []),
            "arishta_protections": (dares.get("arishta") or {}).get("protections", []),
            "exchange": dares.get("exchange", []),
            "special": dares.get("special", []),
        }
        dares_planets: dict[str, list[str]] = {}
        dares_houses: dict[str, list[int]] = {}
        for cat in DARES_CATEGORIES:
            ps: set[str] = set()
            hs: set[int] = set()
            for item in dares_src[cat]:
                if not item.get("applies", True):
                    continue
                ps.update(x for x in item.get("planets_involved", []) if x in GRAHAS)
                hs.update(int(h) for h in item.get("houses_involved", []) if 1 <= int(h) <= 12)
            dares_planets[cat] = [g for g in GRAHAS if g in ps]
            dares_houses[cat] = sorted(hs)

        def involved(items) -> list[str]:
            s: set[str] = set()
            for it in items or []:
                if it.get("applies", True):
                    s.update(x for x in it.get("planets_involved", []) if x in GRAHAS)
            return [g for g in GRAHAS if g in s]

        ups_src = d1.get("upagrahas") or {}
        upagrahas: dict[str, Any] = {}
        for row in ups_src.get("rows", []):
            if row["name"] in UPAGRAHA_NAMES:
                upagrahas[row["name"]] = {
                    "sign": row["sign"], "house": int(row["house"]),
                    "longitude_deg": float(row["longitude"]), "basis": row["basis"],
                }
        upagrahas = {n: upagrahas[n] for n in UPAGRAHA_NAMES if n in upagrahas}

        eng = (d1.get("meta") or {}).get("engine") or {}
        moon = planets["Moon"]
        return {
            "ayanamsha": str(eng.get("ayanamsha", "")),
            "house_system": str(eng.get("house_system", "")),
            "lagna_sign": d1["ascendant"]["sign"],
            "lagna_deg": float(d1["ascendant"]["longitude_sidereal"]),
            "moon_sign": moon["sign"],
            "moon_nakshatra": moon["nakshatra"],
            "is_waxing_moon": waxing,
            "planets": planets,  # type: ignore[typeddict-item]
            "house_hemming": hemming,
            "navamsha_signs": dict(vargas["D9"]["planet_signs"]),
            "navamsha_lagna": vargas["D9"]["lagna_sign"],
            "vargas": vargas,
            "functional_benefics": func_ben,  # type: ignore[typeddict-item]
            "functional_malefics": func_mal,  # type: ignore[typeddict-item]
            "ashtakavarga_sarva": sarva,  # type: ignore[typeddict-item]
            "ashtakavarga_bhinna": bhinna,  # type: ignore[typeddict-item]
            "yogas": yogas,
            "dares_planets": dares_planets,  # type: ignore[typeddict-item]
            "dares_houses": dares_houses,
            "parivartana_planets": involved(yb.get("parivartana")),  # type: ignore[typeddict-item]
            "neechabhanga_planets": involved(yb.get("neechabhanga")),  # type: ignore[typeddict-item]
            "upagrahas": upagrahas,
            "upagrahas_time_available": bool(ups_src.get("time_based_available")),
        }


def _compute_house_hemming(
    d1: dict, planets_raw: dict, bucket: dict, moon_lon: float, sun_lon: float
) -> dict[int, int]:
    """Port of ``baseline_builder._compute_hemming`` (flanking-house rule).

    A house is hemmed (-1 Papakartari / +1 Shubhakartari) when both flanking
    houses are occupied and every occupant of both is a malefic / benefic.
    Natural benefics/malefics are adjusted exactly as in astro_core's baseline
    builder: Moon follows its functional bucket, else waxing; Mercury follows
    its functional bucket, else benefic unless conjunct a natural malefic.
    Functional "mixed"/"neutral" counts as no override.
    """
    occupancy = d1.get("house_occupancy") or {}
    ben, mal = set(_NATURAL_BENEFICS), set(_NATURAL_MALEFICS)

    def override(planet: str, fallback: bool) -> None:
        b = bucket.get(planet)
        good = {"benefic": True, "malefic": False}.get(b, fallback)
        if good:
            mal.discard(planet)
            ben.add(planet)
        else:
            ben.discard(planet)
            mal.add(planet)

    override("Moon", (moon_lon - sun_lon) % 360.0 <= 180.0)  # baseline uses <= here
    merc_house = planets_raw["Mercury"]["placement"].get("house")
    merc_afflicted = bool(merc_house) and any(
        planets_raw[n]["placement"].get("house") == merc_house for n in _NATURAL_MALEFICS
    )
    override("Mercury", not merc_afflicted)

    def occ(h: int) -> set[str]:
        return {str(x).split("(", 1)[0].strip() for x in occupancy.get(str(h), [])}

    out: dict[int, int] = {}
    for h in range(1, 13):
        prev_occ, next_occ = occ((h - 2) % 12 + 1), occ(h % 12 + 1)
        if not prev_occ or not next_occ:
            out[h] = 0
        elif prev_occ <= mal and next_occ <= mal:
            out[h] = -1
        elif prev_occ <= ben and next_occ <= ben:
            out[h] = 1
        else:
            out[h] = 0
    return out


def slice_dasha_table(table: list[DashaInterval], start_date: str, end_date: str) -> list[DashaInterval]:
    """Intervals with ``start <= end_date`` and ``end > start_date`` (copies)."""
    return _DashaIndex(table).query(start_date, end_date)


class _DashaIndex:
    """Parallel arrays over a sorted, contiguous dasha table for bisect slicing."""

    __slots__ = ("starts", "ends", "mdad")

    def __init__(self, table: list[DashaInterval]) -> None:
        self.starts = [r["start_date"] for r in table]
        self.ends = [r["end_date"] for r in table]
        self.mdad = [(r["md"], r["ad"], r.get("pd")) for r in table]

    def query(self, start_date: str, end_date: str) -> list[DashaInterval]:
        lo_d, hi_d = start_date[:10], end_date[:10]
        # Intervals are contiguous so ends are sorted too: first with end > lo_d ...
        i = bisect.bisect_right(self.ends, lo_d)
        # ... through the last with start <= hi_d.
        j = bisect.bisect_right(self.starts, hi_d)
        return [
            {"md": md, "ad": ad, "pd": pd, "start_date": self.starts[k], "end_date": self.ends[k]}
            for k, (md, ad, pd) in zip(range(i, j), self.mdad[i:j])
        ]  # type: ignore[misc]


# --------------------------------------------------------------------------
# SQLite store + CachedAstroEngine
# --------------------------------------------------------------------------

DEFAULT_CACHE_PATH = "data/eval/cache_astro.sqlite"
_TABLES = ("natal_charts", "transits", "dashas")


def person_key(engine_version: str, birth_utc_iso: str, lat: float, lon: float) -> str:
    return hashlib.sha256(f"{engine_version}:{birth_utc_iso}:{lat:.5f}:{lon:.5f}".encode()).hexdigest()


def sky_key(engine_version: str, date: str) -> str:
    return hashlib.sha256(f"{engine_version}:sky:{date[:10]}".encode()).hexdigest()


class _SqliteStore:
    """Tiny key/payload store with batched commits (WAL)."""

    def __init__(self, path: str | os.PathLike, commit_every: int = 500) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, timeout=60)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        for t in _TABLES:
            self.conn.execute(f"CREATE TABLE IF NOT EXISTS {t} (key TEXT PRIMARY KEY, payload TEXT)")
        self.conn.commit()
        self.commit_every = commit_every
        self._pending = 0

    def get(self, table: str, key: str) -> str | None:
        row = self.conn.execute(f"SELECT payload FROM {table} WHERE key=?", (key,)).fetchone()
        return None if row is None else row[0]

    def put(self, table: str, key: str, payload: str) -> None:
        self.conn.execute(f"INSERT OR REPLACE INTO {table} (key, payload) VALUES (?, ?)", (key, payload))
        self._pending += 1
        if self._pending >= self.commit_every:
            self.flush()

    def keys(self, table: str) -> set[str]:
        return {r[0] for r in self.conn.execute(f"SELECT key FROM {table}")}

    def flush(self) -> None:
        self.conn.commit()
        self._pending = 0

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.flush()
            finally:
                self.conn.close()
                self.conn = None  # type: ignore[assignment]


class _LRU:
    def __init__(self, maxsize: int) -> None:
        self.maxsize = maxsize
        self.d: collections.OrderedDict[str, Any] = collections.OrderedDict()

    def get(self, key: str) -> Any:
        v = self.d.get(key)
        if v is not None:
            self.d.move_to_end(key)
        return v

    def put(self, key: str, value: Any) -> None:
        self.d[key] = value
        self.d.move_to_end(key)
        while len(self.d) > self.maxsize:
            self.d.popitem(last=False)


class CachedAstroEngine:
    """Memory-LRU + SQLite cache in front of any ``AstroEngine``.

    * Natal charts and dasha tables are keyed per person; the LRUs hold the JSON
      text (compact, and every call returns a fresh, mutation-safe object).
    * The full 120-year depth-2 dasha table is computed once per person and every
      ``get_dashas`` query is answered by bisecting it.
    * Transit sky positions are person-independent and cached per calendar date;
      ``get_transits`` derives houses and bindus from the cached natal chart.
      If the wrapped engine lacks ``sky_positions`` (the mock), they are extracted
      from its ``get_transits`` output for the first person seen on that date.

    Not thread-safe. Default LRU sizes keep a 31k-person run in person order at roughly
    0.3 GB: chart JSON ~9 KB x 3000, dasha index ~15 KB x 3000, sky dict ~3.5 KB x 40000
    (all ~36k distinct dates of 1900-2026 fit).
    """

    def __init__(
        self,
        engine: Any,
        path: str | os.PathLike = DEFAULT_CACHE_PATH,
        *,
        commit_every: int = 500,
        chart_lru: int = 3000,
        dasha_lru: int = 3000,
        sky_lru: int = 40000,
    ) -> None:
        self.engine = engine
        self.engine_version: str = getattr(engine, "engine_version", ENGINE_VERSION)
        self.store = _SqliteStore(path, commit_every)
        self._charts = _LRU(chart_lru)      # key -> chart json text
        self._views = _LRU(chart_lru)       # key -> chart view (lagna/moon/sav/bav)
        self._dashas = _LRU(dasha_lru)      # key -> _DashaIndex
        self._sky = _LRU(sky_lru)           # key -> sky dict
        self.stats = collections.Counter()

    # context manager / lifecycle
    def __enter__(self) -> "CachedAstroEngine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def flush(self) -> None:
        self.store.flush()

    def close(self) -> None:
        self.store.close()

    # -- natal chart ------------------------------------------------------

    def _chart_json(self, birth_utc_iso: str, lat: float, lon: float) -> tuple[str, str]:
        key = person_key(self.engine_version, birth_utc_iso, lat, lon)
        text = self._charts.get(key)
        if text is not None:
            self.stats["chart_mem"] += 1
            return key, text
        text = self.store.get("natal_charts", key)
        if text is not None:
            self.stats["chart_sqlite"] += 1
        else:
            self.stats["chart_miss"] += 1
            text = chart_to_json(self.engine.get_natal_chart(birth_utc_iso, lat, lon))
            self.store.put("natal_charts", key, text)
        self._charts.put(key, text)
        return key, text

    def get_natal_chart(self, birth_utc_iso: str, lat: float, lon: float) -> NatalChart:
        return chart_from_json(self._chart_json(birth_utc_iso, lat, lon)[1])

    def _view(self, birth_utc_iso: str, lat: float, lon: float) -> dict:
        key = person_key(self.engine_version, birth_utc_iso, lat, lon)
        v = self._views.get(key)
        if v is None:
            _, text = self._chart_json(birth_utc_iso, lat, lon)
            v = _chart_view(chart_from_json(text))
            self._views.put(key, v)
        return v

    # -- dashas -----------------------------------------------------------

    def _dasha_index(self, birth_utc_iso: str, lat: float, lon: float) -> _DashaIndex:
        key = person_key(self.engine_version, birth_utc_iso, lat, lon)
        idx = self._dashas.get(key)
        if idx is not None:
            self.stats["dasha_mem"] += 1
            return idx
        text = self.store.get("dashas", key)
        if text is not None:
            self.stats["dasha_sqlite"] += 1
            table = json.loads(text)
        else:
            self.stats["dasha_miss"] += 1
            full = getattr(self.engine, "full_dasha_table", None)
            if full is not None:
                table = full(birth_utc_iso, lat, lon)
            else:
                table = self.engine.get_dashas(birth_utc_iso, lat, lon, *_FULL_RANGE)
            text = json.dumps(table)
            self.store.put("dashas", key, text)
        idx = _DashaIndex(table)
        self._dashas.put(key, idx)
        return idx

    def get_dashas(
        self, birth_utc_iso: str, lat: float, lon: float, start_date: str, end_date: str
    ) -> list[DashaInterval]:
        return self._dasha_index(birth_utc_iso, lat, lon).query(start_date, end_date)

    # -- transits ---------------------------------------------------------

    def _sky_for(self, date: str, birth_utc_iso: str, lat: float, lon: float) -> dict:
        key = sky_key(self.engine_version, date)
        sky = self._sky.get(key)
        if sky is not None:
            self.stats["sky_mem"] += 1
            return sky
        text = self.store.get("transits", key)
        if text is not None:
            self.stats["sky_sqlite"] += 1
            sky = json.loads(text)
        else:
            self.stats["sky_miss"] += 1
            if hasattr(self.engine, "sky_positions"):
                sky = self.engine.sky_positions(date)
            else:
                snap = self.engine.get_transits(birth_utc_iso, lat, lon, date)
                sky = {
                    g: {"sign": p["sign"], "longitude_deg": p["longitude_deg"], "retrograde": p["retrograde"]}
                    for g, p in snap["planets"].items()
                }
            self.store.put("transits", key, json.dumps(sky))
        self._sky.put(key, sky)
        return sky

    def get_transits(
        self, birth_utc_iso: str, lat: float, lon: float, target_date: str
    ) -> TransitSnapshot:
        date = target_date[:10]
        sky = self._sky_for(date, birth_utc_iso, lat, lon)
        snap = transit_from_sky(date, sky, self._view(birth_utc_iso, lat, lon))
        assert_nine_grahas_transits(snap)
        return snap


# --------------------------------------------------------------------------
# Bulk warm-up (ProcessPool; workers are module-level for the macOS spawn method)
# --------------------------------------------------------------------------

_WORKER_ENGINE: Any = None


def _init_worker(engine_kind: str, astro_core_path: str | None) -> None:
    global _WORKER_ENGINE
    _WORKER_ENGINE = make_engine(engine_kind, astro_core_path)


def _warm_person_chunk(chunk: list[tuple[str, float, float]]) -> list[tuple[str, float, float, str, str]]:
    eng = _WORKER_ENGINE
    assert eng is not None
    out = []
    for iso, lat, lon in chunk:
        if hasattr(eng, "compute_person"):
            chart, table = eng.compute_person(iso, lat, lon)
        else:
            chart = eng.get_natal_chart(iso, lat, lon)
            table = eng.full_dasha_table(iso, lat, lon)
        out.append((iso, lat, lon, chart_to_json(chart), json.dumps(table)))
    return out


def _warm_sky_chunk(dates: list[str]) -> list[tuple[str, str]]:
    eng = _WORKER_ENGINE
    assert eng is not None
    return [(d, json.dumps(eng.sky_positions(d))) for d in dates]


ENGINE_KINDS = ("swisseph", "astro_core")


def make_engine(engine_kind: str = "swisseph", astro_core_path: str | None = None):
    """Build a real ephemeris engine; ``astro_core_path`` is used only for ``astro_core``."""
    if engine_kind == "swisseph":
        from .swisseph_engine import SwissEphEngine

        return SwissEphEngine()
    if engine_kind == "astro_core":
        return AstroCoreAdapter(astro_core_path)
    raise ValueError(f"unknown engine_kind {engine_kind!r}; expected one of {ENGINE_KINDS}")


def _chunks(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def warm_cache(
    births: Iterable[tuple[str, float, float]],
    *,
    cache_path: str | os.PathLike = DEFAULT_CACHE_PATH,
    astro_core_path: str | None = None,
    engine_kind: str = "swisseph",
    workers: int = 8,
    chunk_size: int = 25,
) -> dict:
    """Compute natal charts and full dasha tables for many people in parallel.

    Only the parent writes to SQLite. Births whose chart and dasha table are both
    already cached are skipped. Call from a ``if __name__ == "__main__"`` block.
    """
    t0 = time.perf_counter()
    probe = make_engine(engine_kind, astro_core_path)  # fail fast; also gives engine_version
    version = probe.engine_version
    store = _SqliteStore(cache_path, commit_every=1000)
    try:
        have_c, have_d = store.keys("natal_charts"), store.keys("dashas")
        seen: set[str] = set()
        todo: list[tuple[str, float, float]] = []
        total = 0
        for iso, lat, lon in births:
            total += 1
            k = person_key(version, iso, lat, lon)
            if k in seen:
                continue
            seen.add(k)
            if k in have_c and k in have_d:
                continue
            todo.append((iso, float(lat), float(lon)))
        skipped = len(seen) - len(todo)
        t_compute = time.perf_counter()
        written = 0
        if todo:
            with ProcessPoolExecutor(
                max_workers=max(1, workers), initializer=_init_worker, initargs=(engine_kind, astro_core_path)
            ) as pool:
                for rows in pool.map(_warm_person_chunk, list(_chunks(todo, chunk_size))):
                    for iso, lat, lon, ctext, dtext in rows:
                        k = person_key(version, iso, lat, lon)
                        store.put("natal_charts", k, ctext)
                        store.put("dashas", k, dtext)
                        written += 1
        store.flush()
        dt = time.perf_counter() - t_compute
        return {
            "engine_version": version,
            "requested": total,
            "unique": len(seen),
            "skipped_cached": skipped,
            "computed": written,
            "seconds_total": round(time.perf_counter() - t0, 3),
            "seconds_compute": round(dt, 3),
            "people_per_second": round(written / dt, 1) if dt > 0 and written else 0.0,
        }
    finally:
        store.close()


def warm_sky(
    dates: Iterable[str],
    *,
    cache_path: str | os.PathLike = DEFAULT_CACHE_PATH,
    astro_core_path: str | None = None,
    engine_kind: str = "swisseph",
    workers: int = 8,
    chunk_size: int = 200,
) -> dict:
    """Compute person-independent transit sky positions for many dates in parallel."""
    t0 = time.perf_counter()
    probe = make_engine(engine_kind, astro_core_path)
    version = probe.engine_version
    store = _SqliteStore(cache_path, commit_every=5000)
    try:
        have = store.keys("transits")
        uniq = sorted({d[:10] for d in dates})
        todo = [d for d in uniq if sky_key(version, d) not in have]
        t_compute = time.perf_counter()
        written = 0
        if todo:
            with ProcessPoolExecutor(
                max_workers=max(1, workers), initializer=_init_worker, initargs=(engine_kind, astro_core_path)
            ) as pool:
                for rows in pool.map(_warm_sky_chunk, list(_chunks(todo, chunk_size))):
                    for d, text in rows:
                        store.put("transits", sky_key(version, d), text)
                        written += 1
        store.flush()
        dt = time.perf_counter() - t_compute
        return {
            "engine_version": version,
            "unique_dates": len(uniq),
            "skipped_cached": len(uniq) - len(todo),
            "computed": written,
            "seconds_total": round(time.perf_counter() - t0, 3),
            "seconds_compute": round(dt, 3),
            "dates_per_second": round(written / dt, 1) if dt > 0 and written else 0.0,
        }
    finally:
        store.close()
