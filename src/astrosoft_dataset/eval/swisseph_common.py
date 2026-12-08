"""Shared constants and ephemeris helpers for the open-source ``SwissEphEngine``.

Everything here is textbook Parashari (BPHS) data or a thin wrapper over
``pyswisseph``. ``swisseph`` is imported lazily so this module can be imported
(for its tables) on machines without the ephemeris installed.
"""

from __future__ import annotations

import datetime

from .astro_protocol import GRAHAS, SIGN_IDX, SIGNS

CLASSICAL: tuple[str, ...] = ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn")
NODES: tuple[str, ...] = ("Rahu", "Ketu")

EXALT_SIGN: dict[str, str] = {
    "Sun": "Aries", "Moon": "Taurus", "Mars": "Capricorn", "Mercury": "Virgo",
    "Jupiter": "Cancer", "Venus": "Pisces", "Saturn": "Libra",
    "Rahu": "Taurus", "Ketu": "Scorpio",
}
DEBIL_SIGN: dict[str, str] = {g: SIGNS[(SIGN_IDX[s] + 6) % 12] for g, s in EXALT_SIGN.items()}

# Moolatrikona: graha -> (sign, start_deg inclusive, end_deg exclusive).
MOOLATRIKONA: dict[str, tuple[str, float, float]] = {
    "Sun": ("Leo", 0.0, 20.0), "Moon": ("Taurus", 3.0, 30.0), "Mars": ("Aries", 0.0, 12.0),
    "Mercury": ("Virgo", 15.0, 20.0), "Jupiter": ("Sagittarius", 0.0, 10.0),
    "Venus": ("Libra", 0.0, 15.0), "Saturn": ("Aquarius", 0.0, 20.0),
}

# Parashara naisargika maitri (natural friendship); anything unlisted is neutral.
NATURAL_FRIENDS: dict[str, tuple[str, ...]] = {
    "Sun": ("Moon", "Mars", "Jupiter"), "Moon": ("Sun", "Mercury"),
    "Mars": ("Sun", "Moon", "Jupiter"), "Mercury": ("Sun", "Venus"),
    "Jupiter": ("Sun", "Moon", "Mars"), "Venus": ("Mercury", "Saturn"),
    "Saturn": ("Mercury", "Venus"),
}
NATURAL_ENEMIES: dict[str, tuple[str, ...]] = {
    "Sun": ("Venus", "Saturn"), "Moon": (), "Mars": ("Mercury",),
    "Mercury": ("Moon",), "Jupiter": ("Mercury", "Venus"),
    "Venus": ("Sun", "Moon"), "Saturn": ("Sun", "Moon", "Mars"),
}

NATURAL_BENEFICS: frozenset[str] = frozenset({"Moon", "Mercury", "Jupiter", "Venus"})
NATURAL_MALEFICS: frozenset[str] = frozenset({"Sun", "Mars", "Saturn", "Rahu", "Ketu"})

KENDRAS: tuple[int, ...] = (1, 4, 7, 10)
TRIKONAS: tuple[int, ...] = (1, 5, 9)
DUSTHANAS: tuple[int, ...] = (6, 8, 12)

NAK_SPAN = 360.0 / 27.0

__all__ = [
    "CLASSICAL", "NODES", "GRAHAS", "SIGNS", "SIGN_IDX", "EXALT_SIGN", "DEBIL_SIGN",
    "MOOLATRIKONA", "NATURAL_FRIENDS", "NATURAL_ENEMIES", "NATURAL_BENEFICS",
    "NATURAL_MALEFICS", "KENDRAS", "TRIKONAS", "DUSTHANAS", "NAK_SPAN",
    "sign_index", "house_of", "angdist", "parse_utc", "jd_from_utc_iso",
    "load_swe", "sidereal_ascendant",
]


def sign_index(lon: float) -> int:
    """0-based sidereal sign index (Aries = 0) of a longitude in degrees."""
    return int((lon % 360.0) // 30.0) % 12


def house_of(sign_idx: int, lagna_sign_idx: int) -> int:
    """Whole-sign house (1..12) of a sign counted from the lagna sign."""
    return (sign_idx - lagna_sign_idx) % 12 + 1


def angdist(a: float, b: float) -> float:
    """Shortest angular separation in degrees (0..180)."""
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def parse_utc(birth_utc_iso: str) -> datetime.datetime:
    """Parse an ISO-8601 instant into an aware UTC datetime (naive input is UTC)."""
    dt = datetime.datetime.fromisoformat(birth_utc_iso.strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(datetime.timezone.utc)


_SWE = None


def load_swe():
    """Import ``swisseph`` (once) and select the Lahiri ayanamsha (every call).

    Raises ``RuntimeError`` with an install hint when pyswisseph is missing.
    """
    global _SWE
    if _SWE is None:
        try:
            import swisseph as swe
        except Exception as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError(
                "pyswisseph is required for --engine swisseph: pip install 'astrosoft-dataset[probe]'"
            ) from exc
        _SWE = swe
    # The sidereal mode is process-global and other code (e.g. a KP ayanamsha
    # probe) may change it, so re-select Lahiri on every call; it is cheap.
    _SWE.set_sid_mode(_SWE.SIDM_LAHIRI)
    return _SWE


def jd_from_utc_iso(birth_utc_iso: str) -> float:
    """Julian day (UT) of an ISO-8601 instant, proleptic Gregorian calendar."""
    swe = load_swe()
    dt = parse_utc(birth_utc_iso)
    hour = dt.hour + dt.minute / 60.0 + (dt.second + dt.microsecond / 1e6) / 3600.0
    return swe.julday(dt.year, dt.month, dt.day, hour, swe.GREG_CAL)


def sidereal_ascendant(jd_ut: float, lat: float, lon: float) -> float:
    """Sidereal (Lahiri) ascendant longitude in degrees.

    Whole-sign houses are undefined inside the polar circles for most house
    systems but the ascendant itself always exists, so this never fails there.
    """
    swe = load_swe()
    _cusps, ascmc = swe.houses_ex(jd_ut, lat, lon, b"W", swe.FLG_SIDEREAL)
    return float(ascmc[0]) % 360.0
