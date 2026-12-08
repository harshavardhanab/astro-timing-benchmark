"""Shared, stateless pyswisseph helpers for the multi-tradition probes.

Used by ``eval/jaimini.py``, ``eval/varshaphal.py`` and ``eval/kp.py``. Depends only on
the standard library, ``swisseph`` and ``astro_protocol`` constants; never on
``astro_core``. All times are UTC. ``swe.set_sid_mode`` is process-global, so every
helper sets the ayanamsha immediately before its ephemeris call (Lahiri and
Krishnamurti callers can interleave freely).

Without an ephemeris path the Swiss Ephemeris falls back to its built-in Moshier
theory (arc-second accuracy), which is deterministic and needs no data files.
"""

from __future__ import annotations

import bisect
import datetime
import hashlib
import sqlite3
from functools import lru_cache

import swisseph as swe

from .astro_protocol import GRAHAS, SIGN_LORDS, SIGNS, BirthRef, Graha

SIDM_LAHIRI: int = swe.SIDM_LAHIRI
SIDM_KRISHNAMURTI: int = swe.SIDM_KRISHNAMURTI
FLG: int = swe.FLG_SWIEPH | swe.FLG_SIDEREAL | swe.FLG_SPEED
YEAR_DAYS = 365.2425
POLAR_LAT = 66.5
NAK_SPAN = 360.0 / 27.0

_BODIES: tuple[tuple[Graha, int], ...] = (
    ("Sun", swe.SUN), ("Moon", swe.MOON), ("Mars", swe.MARS), ("Mercury", swe.MERCURY),
    ("Jupiter", swe.JUPITER), ("Venus", swe.VENUS), ("Saturn", swe.SATURN),
    ("Rahu", swe.MEAN_NODE),
)

# Vimshottari sequence, shared by the KP sub-lord table and both dasha systems.
MD_ORDER: tuple[Graha, ...] = (
    "Ketu", "Venus", "Sun", "Moon", "Mars", "Rahu", "Jupiter", "Saturn", "Mercury",
)
MD_YEARS: dict[Graha, int] = {
    "Ketu": 7, "Venus": 20, "Sun": 6, "Moon": 10, "Mars": 7,
    "Rahu": 18, "Jupiter": 16, "Saturn": 19, "Mercury": 17,
}
SIGN_LORD_BY_IDX: tuple[Graha, ...] = tuple(SIGN_LORDS[s] for s in SIGNS)
NATURAL_BENEFICS: frozenset[str] = frozenset({"Moon", "Mercury", "Jupiter", "Venus"})
NATURAL_MALEFICS: frozenset[str] = frozenset({"Sun", "Mars", "Saturn", "Rahu", "Ketu"})


# --------------------------------------------------------------------------
# Small angle / sign helpers
# --------------------------------------------------------------------------
def sign_idx(longitude_deg: float) -> int:
    """Sign index 0..11 (Aries = 0)."""
    return int((longitude_deg % 360.0) // 30.0) % 12


def deg_in_sign(longitude_deg: float) -> float:
    return (longitude_deg % 360.0) % 30.0


def signed_angdiff(a: float, b: float) -> float:
    """a - b wrapped into [-180, 180)."""
    return ((a - b + 180.0) % 360.0) - 180.0


def house_from(sign: int, ref_sign: int) -> int:
    """Whole-sign house 1..12 of ``sign`` counted from ``ref_sign``."""
    return (sign - ref_sign) % 12 + 1


# --------------------------------------------------------------------------
# Julian day
# --------------------------------------------------------------------------
def utc_iso_to_jd(utc_iso: str) -> float:
    """``YYYY-MM-DDTHH:MM[:SS][Z]`` (or a bare date, taken as 00:00) -> JD (UT)."""
    text = utc_iso.strip().rstrip("Z")
    date_part, _, time_part = text.partition("T")
    y, m, d = (int(x) for x in date_part.split("-"))
    hour = 0.0
    if time_part:
        parts = time_part.split("+")[0].split(":")
        hh = int(parts[0])
        mm = int(parts[1]) if len(parts) > 1 else 0
        ss = float(parts[2]) if len(parts) > 2 else 0.0
        hour = hh + mm / 60.0 + ss / 3600.0
    return swe.julday(y, m, d, hour)


def date_to_jd(date_iso: str, hour_utc: float = 12.0) -> float:
    """Calendar date (``YYYY-MM-DD``, anything after is ignored) at ``hour_utc`` -> JD."""
    y, m, d = (int(x) for x in date_iso[:10].split("-"))
    return swe.julday(y, m, d, hour_utc)


def jd_to_date_iso(jd_ut: float) -> str:
    y, m, d, _ = swe.revjul(jd_ut)
    return f"{y:04d}-{m:02d}-{d:02d}"


# --------------------------------------------------------------------------
# Positions, ascendant, cusps
# --------------------------------------------------------------------------
def sidereal_positions(
    jd_ut: float, ayanamsha: int = SIDM_LAHIRI
) -> dict[Graha, tuple[float, float]]:
    """``{graha: (longitude_deg, speed_deg_per_day)}`` for the nine Grahas (mean Rahu)."""
    swe.set_sid_mode(ayanamsha)
    out: dict[Graha, tuple[float, float]] = {}
    for name, body in _BODIES:
        xx, _ = swe.calc_ut(jd_ut, body, FLG)
        out[name] = (xx[0] % 360.0, xx[3])
    rahu_lon, rahu_speed = out["Rahu"]
    out["Ketu"] = ((rahu_lon + 180.0) % 360.0, rahu_speed)
    return out


def sun_position(jd_ut: float, ayanamsha: int = SIDM_LAHIRI) -> tuple[float, float]:
    """(sidereal longitude, speed) of the Sun only; used by the Solar Return solver."""
    swe.set_sid_mode(ayanamsha)
    xx, _ = swe.calc_ut(jd_ut, swe.SUN, FLG)
    return xx[0] % 360.0, xx[3]


def whole_sign_lagna(
    jd_ut: float, lat: float, lon: float, ayanamsha: int = SIDM_LAHIRI
) -> float:
    """Sidereal Ascendant longitude 0..360 (house-system independent)."""
    swe.set_sid_mode(ayanamsha)
    _, ascmc = swe.houses_ex(jd_ut, lat, lon, b"W", swe.FLG_SIDEREAL)
    return ascmc[0] % 360.0


def placidus_cusps(
    jd_ut: float, lat: float, lon: float, ayanamsha: int = SIDM_KRISHNAMURTI
) -> tuple[list[float], float, bool]:
    """``(cusps_1_to_12, asc_deg, cusp_fallback)``; ``cusps[0]`` is cusp 1.

    Placidus, falling back deterministically to Porphyry when ``abs(lat) >= 66.5`` or
    when the Swiss Ephemeris cannot compute Placidus cusps (``cusp_fallback=True``).
    """
    swe.set_sid_mode(ayanamsha)
    fallback = abs(lat) >= POLAR_LAT
    cusps = ascmc = None
    if not fallback:
        try:
            cusps, ascmc = swe.houses_ex(jd_ut, lat, lon, b"P", swe.FLG_SIDEREAL)
        except swe.Error:
            fallback = True
    if fallback:
        cusps, ascmc = swe.houses_ex(jd_ut, lat, lon, b"O", swe.FLG_SIDEREAL)
    return [c % 360.0 for c in cusps[:12]], ascmc[0] % 360.0, fallback


def house_of_longitude(longitude_deg: float, cusps: list[float]) -> int:
    """House 1..12 whose arc ``[cusp_h, cusp_{h+1})`` (mod 360) holds the longitude."""
    lon = longitude_deg % 360.0
    for h in range(12):
        start = cusps[h]
        span = (cusps[(h + 1) % 12] - start) % 360.0
        if (lon - start) % 360.0 < span:
            return h + 1
    return 1  # unreachable for well-formed cusps (spans sum to 360)


@lru_cache(maxsize=200_000)
def _natal(utc_iso: str, lat: float, lon: float, ayanamsha: int) -> dict:
    jd = utc_iso_to_jd(utc_iso)
    pos = sidereal_positions(jd, ayanamsha)
    lagna = whole_sign_lagna(jd, lat, lon, ayanamsha)
    return {
        "jd": jd,
        "lon": {g: pos[g][0] for g in GRAHAS},
        "speed": {g: pos[g][1] for g in GRAHAS},
        "sign": {g: sign_idx(pos[g][0]) for g in GRAHAS},
        "lagna_deg": lagna,
        "lagna_idx": sign_idx(lagna),
    }


def natal_positions(birth: BirthRef, ayanamsha: int = SIDM_LAHIRI) -> dict:
    """Memoised natal snapshot (treat as read-only):
    ``{"jd", "lon": {graha: deg}, "speed": {graha: deg/day}, "sign": {graha: 0..11},
    "lagna_deg", "lagna_idx"}``."""
    return _natal(birth.birth_utc_iso, float(birth.lat), float(birth.lon), ayanamsha)


@lru_cache(maxsize=400_000)
def sky_longitudes(date_iso: str, ayanamsha: int = SIDM_LAHIRI) -> dict[Graha, float]:
    """Person-independent sidereal longitudes at 12:00 UTC of ``date_iso`` (read-only)."""
    pos = sidereal_positions(date_to_jd(date_iso), ayanamsha)
    return {g: pos[g][0] for g in GRAHAS}


# --------------------------------------------------------------------------
# Nakshatra lords and Vimshottari (120 years, MD/AD)
# --------------------------------------------------------------------------
def nakshatra_idx(longitude_deg: float) -> int:
    return min(int((longitude_deg % 360.0) / NAK_SPAN), 26)


def nakshatra_lord(longitude_deg: float) -> Graha:
    return MD_ORDER[nakshatra_idx(longitude_deg) % 9]


class VimshottariTable:
    """Contiguous half-open ``[start_jd, end_jd)`` MD/AD intervals from birth.

    Covers one full 120-year cycle from the start of the birth Mahadasha (81
    intervals), so it always spans at least 100 years after birth. ``intervals``
    is a list of ``(start_jd, end_jd, md, ad)``.
    """

    def __init__(self, moon_longitude_deg: float, birth_jd: float) -> None:
        lon = moon_longitude_deg % 360.0
        nak = nakshatra_idx(lon)
        frac = (lon - nak * NAK_SPAN) / NAK_SPAN
        first = nak % 9
        start = birth_jd - frac * MD_YEARS[MD_ORDER[first]] * YEAR_DAYS
        self.intervals: list[tuple[float, float, Graha, Graha]] = []
        for i in range(9):
            md = MD_ORDER[(first + i) % 9]
            md_days = MD_YEARS[md] * YEAR_DAYS
            for j in range(9):
                ad = MD_ORDER[(first + i + j) % 9]
                end = start + md_days * MD_YEARS[ad] / 120.0
                self.intervals.append((start, end, md, ad))
                start = end
        self._starts = [iv[0] for iv in self.intervals]

    def at_jd(self, jd_ut: float) -> tuple[Graha, Graha] | None:
        i = bisect.bisect_right(self._starts, jd_ut) - 1
        if i < 0 or jd_ut >= self.intervals[i][1]:
            return None
        return self.intervals[i][2], self.intervals[i][3]

    def at_date(self, date_iso: str) -> tuple[Graha, Graha] | None:
        """(md, ad) active at 12:00 UTC of ``date_iso``; None outside the table."""
        return self.at_jd(date_to_jd(date_iso))


def completed_years(birth_date: datetime.date, eval_date_iso: str) -> int:
    """Whole years of age at ``eval_date`` (LLD 4.1): floor(days / 365.2425), >= 0."""
    d = datetime.date.fromisoformat(eval_date_iso[:10])
    return max(0, int((d - birth_date).days // YEAR_DAYS))


# --------------------------------------------------------------------------
# SQLite cache (one table per tradition)
# --------------------------------------------------------------------------
DEFAULT_TRADITION_CACHE = "data/eval/cache_traditions.sqlite"
CACHE_TABLES = ("jaimini_natal", "varshaphal_charts", "kp_natal")


def cache_key(prefix: str, *parts: object) -> str:
    """sha256 of ``prefix:part:part...``; floats are formatted with 5 decimals."""
    text = ":".join([prefix] + [f"{p:.5f}" if isinstance(p, float) else str(p) for p in parts])
    return hashlib.sha256(text.encode()).hexdigest()


class TraditionCache:
    """Tiny WAL-mode key -> JSON-text store. ``path=None`` disables it (all misses)."""

    def __init__(self, path: str | None, commit_every: int = 2000) -> None:
        self._conn: sqlite3.Connection | None = None
        self._pending = 0
        self._commit_every = commit_every
        if path is not None:
            self._conn = sqlite3.connect(path, timeout=120.0)  # tolerate parallel writers
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            for table in CACHE_TABLES:
                self._conn.execute(
                    f"CREATE TABLE IF NOT EXISTS {table} (key TEXT PRIMARY KEY, payload TEXT)")
            self._conn.commit()

    def get(self, table: str, key: str) -> str | None:
        if self._conn is None:
            return None
        row = self._conn.execute(f"SELECT payload FROM {table} WHERE key = ?", (key,)).fetchone()
        return None if row is None else row[0]

    def put(self, table: str, key: str, payload: str) -> None:
        if self._conn is None:
            return
        self._conn.execute(
            f"INSERT OR REPLACE INTO {table} (key, payload) VALUES (?, ?)", (key, payload))
        self._pending += 1
        if self._pending >= self._commit_every:
            self.flush()

    def flush(self) -> None:
        if self._conn is not None:
            self._conn.commit()
            self._pending = 0

    def close(self) -> None:
        if self._conn is not None:
            self.flush()
            self._conn.close()
            self._conn = None
