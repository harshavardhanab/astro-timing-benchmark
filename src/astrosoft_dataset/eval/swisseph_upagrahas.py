"""Upagrahas (sub-planets) from textbook BPHS definitions, using ``pyswisseph``.

Conventions (documented for reproducibility):

* Sun-based (always available): Dhooma = Sun + 133 deg 20 min; Vyatipata =
  360 deg - Dhooma.
* Time-based (Gulika, Mandi, Mrityu, Yamaghantaka, Kala, Ardhaprahara): the
  period from sunrise to sunset (day birth) or sunset to next sunrise (night
  birth) is split into 8 equal parts.  Sunrise/sunset use the Hindu convention:
  Sun's disc centre on the true horizon, no refraction
  (``BIT_DISC_CENTER | BIT_NO_REFRACTION``), observer at sea level.
* The first part of a day is ruled by the weekday lord (weekday of the local
  calendar date of the governing sunrise, local mean time = UT + lon/360 so no
  timezone database is needed); later parts follow weekday order Sun, Moon,
  Mars, Mercury, Jupiter, Venus, Saturn; the 8th part is lordless.  At night the
  first part is ruled by the 5th weekday lord counted from the day lord.  A
  birth before sunrise belongs to the previous day's night.
* Kala = Sun's part, Mrityu = Mars's, Ardhaprahara = Mercury's,
  Yamaghantaka = Jupiter's, Gulika = Saturn's.  Longitude = sidereal (Lahiri)
  ascendant at the START of the part; Mandi = ascendant at the MIDDLE of
  Saturn's part (a common convention separating Mandi from Gulika).
* If sunrise/sunset do not exist or bracket the birth implausibly (polar day or
  night), only Dhooma and Vyatipata are returned and the flag is False.
"""

from __future__ import annotations

import math

from .astro_protocol import SIGNS, UPAGRAHA_NAMES, UpagrahaState
from .swisseph_common import house_of, load_swe, sidereal_ascendant, sign_index

_WEEKDAY_LORDS = ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn")
_PART_PLANET = {
    "Kala": "Sun", "Mrityu": "Mars", "Ardhaprahara": "Mercury",
    "Yamaghantaka": "Jupiter", "Gulika": "Saturn",
}
_DHOOMA_OFFSET = 133.0 + 20.0 / 60.0
_MAX_GAP_DAYS = 1.5


def _state(lon: float, lagna_sign_idx: int, basis: str) -> UpagrahaState:
    lon = lon % 360.0
    si = sign_index(lon)
    return {"sign": SIGNS[si], "house": house_of(si, lagna_sign_idx),
            "longitude_deg": lon, "basis": basis}


def _event(swe, jd_start: float, kind: int, lat: float, lon: float) -> float | None:
    flags = kind | swe.BIT_DISC_CENTER | swe.BIT_NO_REFRACTION
    try:
        res, tret = swe.rise_trans(jd_start, swe.SUN, flags, (lon, lat, 0.0), 0.0, 0.0)
    except Exception:
        return None
    if res != 0 or not tret or tret[0] <= 0.0:
        return None
    return float(tret[0])


def _day_bounds(swe, jd_ut: float, lat: float, lon: float):
    """Return (start, end, is_day, weekday_index_of_governing_sunrise) or None."""
    rise = _event(swe, jd_ut - 1.2, swe.CALC_RISE, lat, lon)
    if rise is None:
        return None
    # advance to the last sunrise <= birth
    for _ in range(4):
        nxt = _event(swe, rise + 0.3, swe.CALC_RISE, lat, lon)
        if nxt is None:
            return None
        if nxt <= jd_ut:
            rise = nxt
        else:
            break
    next_rise = _event(swe, rise + 0.3, swe.CALC_RISE, lat, lon)
    sunset = _event(swe, rise, swe.CALC_SET, lat, lon)
    if next_rise is None or sunset is None:
        return None
    if not (rise <= jd_ut < next_rise) or next_rise - rise > _MAX_GAP_DAYS:
        return None
    if not (rise < sunset < next_rise):
        return None
    if jd_ut - rise > _MAX_GAP_DAYS or next_rise - jd_ut > _MAX_GAP_DAYS:
        return None
    jdn = math.floor(rise + lon / 360.0 + 0.5)
    weekday = (jdn + 1) % 7  # 0 = Sunday
    if jd_ut < sunset:
        return rise, sunset, True, weekday
    return sunset, next_rise, False, weekday


def compute_upagrahas(
    jd_ut: float, lat: float, lon: float, sun_lon: float, lagna_sign_idx: int
) -> tuple[dict[str, UpagrahaState], bool]:
    """Compute the eight upagrahas; returns ``(upagrahas, time_based_available)``.

    ``sun_lon`` is the sidereal Sun longitude at birth.  Never raises for polar
    births: the time-based six are then omitted and the flag is False.
    """
    out: dict[str, UpagrahaState] = {}
    dhooma = (sun_lon + _DHOOMA_OFFSET) % 360.0
    sun_based = {"Dhooma": dhooma, "Vyatipata": (360.0 - dhooma) % 360.0}

    time_based: dict[str, float] = {}
    try:
        swe = load_swe()
        bounds = _day_bounds(swe, jd_ut, lat, lon)
        if bounds is not None:
            start, end, is_day, weekday = bounds
            first = weekday if is_day else (weekday + 4) % 7
            dur = (end - start) / 8.0
            asc = lambda t: sidereal_ascendant(t, lat, lon)  # noqa: E731
            for name, planet in _PART_PLANET.items():
                k = (_WEEKDAY_LORDS.index(planet) - first) % 7
                time_based[name] = asc(start + k * dur)
                if name == "Gulika":
                    time_based["Mandi"] = asc(start + (k + 0.5) * dur)
    except Exception:
        time_based = {}

    available = len(time_based) == 6
    for name in UPAGRAHA_NAMES:
        if name in sun_based:
            out[name] = _state(sun_based[name], lagna_sign_idx, "sun_based")
        elif available:
            out[name] = _state(time_based[name], lagna_sign_idx, "time_based")
    return out, available
