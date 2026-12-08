"""Shared, stateless *tropical* pyswisseph helpers for the Western / Hellenistic probes.

Used by ``eval/western_modern.py`` and ``eval/hellenistic.py``. Standard library +
``swisseph`` only. Every ephemeris call passes ``FLG_TROPICAL`` (no ``FLG_SIDEREAL``) and
this module never calls ``swe.set_sid_mode``, so it neither depends on nor disturbs the
process-global sidereal mode used by the Vedic helpers in ``swe_utils``.

All times are UTC. Longitudes are tropical degrees in ``[0, 360)``.
"""

from __future__ import annotations

from functools import lru_cache

import swisseph as swe

from .astro_protocol import BirthRef
from .swe_utils import POLAR_LAT, date_to_jd, signed_angdiff, utc_iso_to_jd

FLG_TROPICAL: int = swe.FLG_SWIEPH | swe.FLG_SPEED
TROPICAL_YEAR_DAYS = 365.24219

PERSONAL: tuple[str, ...] = ("Sun", "Moon", "Mercury", "Venus", "Mars")
TRADITIONAL_7: tuple[str, ...] = PERSONAL + ("Jupiter", "Saturn")
OUTER_4: tuple[str, ...] = ("Saturn", "Uranus", "Neptune", "Pluto")
WESTERN_10: tuple[str, ...] = TRADITIONAL_7 + ("Uranus", "Neptune", "Pluto")
HARD_ASPECTS: tuple[float, ...] = (0.0, 90.0, 180.0)
SOFT_ASPECTS: tuple[float, ...] = (60.0, 120.0)

_BODY_ID: dict[str, int] = {
    "Sun": swe.SUN, "Moon": swe.MOON, "Mercury": swe.MERCURY, "Venus": swe.VENUS,
    "Mars": swe.MARS, "Jupiter": swe.JUPITER, "Saturn": swe.SATURN,
    "Uranus": swe.URANUS, "Neptune": swe.NEPTUNE, "Pluto": swe.PLUTO,
}


# --------------------------------------------------------------------------
# Angles / aspects
# --------------------------------------------------------------------------
def angdist(a: float, b: float) -> float:
    """Unsigned shortest arc between two longitudes, ``0..180``."""
    return abs(signed_angdiff(a, b))


def min_aspect_orb(lon_a: float, lon_b: float, angles: tuple[float, ...]) -> float:
    """Smallest orb (deg) between the separation of the two points and any of ``angles``."""
    sep = angdist(lon_a, lon_b)
    return min(abs(sep - ang) for ang in angles)


# --------------------------------------------------------------------------
# Positions and angles
# --------------------------------------------------------------------------
def tropical_positions(
    jd_ut: float, bodies: tuple[str, ...] = WESTERN_10
) -> dict[str, tuple[float, float]]:
    """``{body: (tropical_longitude_deg, speed_deg_per_day)}``."""
    out: dict[str, tuple[float, float]] = {}
    for name in bodies:
        xx, _ = swe.calc_ut(jd_ut, _BODY_ID[name], FLG_TROPICAL)
        out[name] = (xx[0] % 360.0, xx[3])
    return out


def tropical_angles(jd_ut: float, lat: float, lon: float) -> tuple[float, float]:
    """``(asc_deg, mc_deg)``, tropical. Asc/MC do not depend on the house system; Placidus
    is requested below the polar circle and whole-sign above it (or if Placidus fails)."""
    ascmc = None
    if abs(lat) < POLAR_LAT:
        try:
            _, ascmc = swe.houses_ex(jd_ut, lat, lon, b"P", 0)
        except swe.Error:
            ascmc = None
    if ascmc is None:
        _, ascmc = swe.houses_ex(jd_ut, lat, lon, b"W", 0)
    return ascmc[0] % 360.0, ascmc[1] % 360.0


@lru_cache(maxsize=200_000)
def _natal(utc_iso: str, lat: float, lon: float) -> dict:
    jd = utc_iso_to_jd(utc_iso)
    pos = tropical_positions(jd, WESTERN_10)
    asc, mc = tropical_angles(jd, lat, lon)
    return {
        "jd": jd,
        "lon": {b: pos[b][0] for b in WESTERN_10},
        "speed": {b: pos[b][1] for b in WESTERN_10},
        "asc": asc,
        "mc": mc,
        "is_day": ((asc - pos["Sun"][0]) % 360.0) < 180.0,
    }


def tropical_natal(birth: BirthRef) -> dict:
    """Memoised tropical natal snapshot (treat as read-only):
    ``{"jd", "lon": {body: deg}, "speed": {body: deg/day}, "asc", "mc", "is_day"}``.
    ``is_day`` is True when the Sun is above the horizon (whole-sign houses 7..12)."""
    return _natal(birth.birth_utc_iso, float(birth.lat), float(birth.lon))


@lru_cache(maxsize=400_000)
def _sky(date_iso: str) -> tuple[dict[str, float], dict[str, float]]:
    pos = tropical_positions(date_to_jd(date_iso), WESTERN_10)
    return ({b: pos[b][0] for b in WESTERN_10}, {b: pos[b][1] for b in WESTERN_10})


def tropical_sky(date_iso: str) -> dict[str, float]:
    """Person-independent tropical longitudes at 12:00 UTC of ``date_iso`` (read-only)."""
    return _sky(date_iso[:10])[0]


def tropical_sky_speed(date_iso: str) -> dict[str, float]:
    """Daily speeds (deg/day) matching ``tropical_sky`` (read-only)."""
    return _sky(date_iso[:10])[1]


# --------------------------------------------------------------------------
# Solar return
# --------------------------------------------------------------------------
def tropical_solar_return_jd(birth_jd: float, natal_sun_lon: float, completed_years: int) -> float:
    """JD (UT) at which the tropical Sun returns to ``natal_sun_lon`` for the
    ``completed_years``-th time after birth (Newton-Raphson, ``|err| < 1e-6`` deg)."""
    if completed_years <= 0:
        return birth_jd
    jd = birth_jd + completed_years * TROPICAL_YEAR_DAYS
    for _ in range(8):
        xx, _ = swe.calc_ut(jd, swe.SUN, FLG_TROPICAL)
        err = signed_angdiff(xx[0], natal_sun_lon)
        if abs(err) < 1e-6:
            break
        jd -= err / xx[3]
    return jd
