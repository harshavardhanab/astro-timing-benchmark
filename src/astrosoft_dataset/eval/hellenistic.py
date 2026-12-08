"""Hellenistic time-lord primitives (LLD W2 section 4.1).

Annual profections, the Lots of Fortune / Spirit / Eros / Necessity with day-night
reversal, sect, a -3..+3 dignity score and Zodiacal Releasing (Vettius Valens,
*Anthology* IV). Tropical whole-sign houses and the seven traditional planets only.

Built on ``tropical_utils`` and ``swe_utils`` (via ``completed_years`` / ``date_to_jd``
in the caller). Never calls ``swe.set_sid_mode`` and never uses sidereal flags.
"""

from __future__ import annotations

import bisect
from functools import lru_cache

from .swe_utils import SIGN_LORD_BY_IDX, date_to_jd, house_from

PEAK_HOUSES: tuple[int, ...] = (1, 4, 7, 10)
# Aries..Pisces. The twelve values sum to 211.
MINOR_YEARS: tuple[int, ...] = (15, 8, 20, 25, 19, 20, 8, 15, 12, 27, 30, 12)
EGYPTIAN_YEAR_DAYS = 360
EGYPTIAN_MONTH_DAYS = 30
BOND_JUMP = 6  # Loosing of the Bond jumps to the opposite sign
ZR_HORIZON_DAYS = 200 * EGYPTIAN_YEAR_DAYS  # table coverage; eval dates stay well below

EXALTATION_SIGN: dict[str, int] = {
    "Sun": 0, "Moon": 1, "Mercury": 5, "Venus": 11, "Mars": 9, "Jupiter": 3, "Saturn": 6,
}
_SECT_BENEFIC: dict[bool, str] = {True: "Jupiter", False: "Venus"}
_SECT_MALEFIC: dict[bool, str] = {True: "Mars", False: "Saturn"}


# --------------------------------------------------------------------------
# Profections, sect, dignity
# --------------------------------------------------------------------------
def profection(asc_sign: int, years: int) -> tuple[int, int]:
    """``(profected_house 1..12, profected_sign 0..11)`` for ``years`` completed years."""
    return years % 12 + 1, (asc_sign + years) % 12


def lord_of_year(profected_sign: int) -> str:
    """Traditional (domicile) ruler of the profected sign."""
    return SIGN_LORD_BY_IDX[profected_sign]


def sect_role(planet: str, is_day: bool) -> int:
    """+1 benefic of sect, -1 out-of-sect malefic, 0 otherwise."""
    if planet == _SECT_BENEFIC[is_day]:
        return 1
    if planet == _SECT_MALEFIC[is_day]:
        return -1
    return 0


def out_of_sect_malefic(is_day: bool) -> str:
    """Mars in a day chart, Saturn in a night chart."""
    return _SECT_MALEFIC[is_day]


def dignity(planet: str, sign: int) -> int:
    """Local -3..+3 score: exalted 3, domicile 2, detriment -2, fall -3, else 0."""
    if sign == EXALTATION_SIGN[planet]:
        return 3
    if sign == (EXALTATION_SIGN[planet] + 6) % 12:
        return -3
    if SIGN_LORD_BY_IDX[sign] == planet:
        return 2
    if SIGN_LORD_BY_IDX[(sign + 6) % 12] == planet:
        return -2
    return 0


# --------------------------------------------------------------------------
# Lots
# --------------------------------------------------------------------------
def lots(natal: dict) -> dict[str, float]:
    """Tropical longitudes of Fortune, Spirit, Eros and Necessity (LLD 4.1.2).

    ``natal`` needs ``asc``, ``lon`` (with Sun, Moon, Mercury, Venus) and ``is_day``.
    """
    lon = natal["lon"]
    asc, sun, moon = natal["asc"], lon["Sun"], lon["Moon"]
    if natal["is_day"]:
        fortune = asc + moon - sun
        spirit = asc + sun - moon
        eros = asc + lon["Venus"] - spirit
        necessity = asc + fortune - lon["Mercury"]
    else:
        fortune = asc + sun - moon
        spirit = asc + moon - sun
        eros = asc + spirit - lon["Venus"]
        necessity = asc + lon["Mercury"] - fortune
    return {
        "Fortune": fortune % 360.0,
        "Spirit": spirit % 360.0,
        "Eros": eros % 360.0,
        "Necessity": necessity % 360.0,
    }


def is_peak(lot_sign: int, sign: int) -> bool:
    """Peak period: the sign is angular (houses 1, 4, 7, 10) from the lot's sign."""
    return house_from(sign, lot_sign) in PEAK_HOUSES


def elapsed_days(natal: dict, eval_date: str) -> float:
    """Days from the natal instant to 12:00 UT on ``eval_date``, clamped at 0."""
    return max(0.0, date_to_jd(eval_date) - natal["jd"])


# --------------------------------------------------------------------------
# Zodiacal Releasing
# --------------------------------------------------------------------------
@lru_cache(maxsize=16)
def zr_table(
    lot_sign: int,
) -> tuple[tuple[int, ...], tuple[tuple[int, int, int, int, bool], ...]]:
    """Flat Level-2 schedule for a lot in ``lot_sign``.

    Returns ``(starts, segments)``. Each segment is ``(start, end, l1_sign, l2_sign,
    lb_active)`` in days since birth, and the segments are contiguous from day 0 to
    ``ZR_HORIZON_DAYS``. Inside an L1 period the L2 steps run forward from the L1 sign;
    once 12 L2 periods (211 months = 6330 days) have elapsed, a long L1 period (more
    than 211 months) jumps to the opposite sign and keeps stepping, flagged ``lb``.
    """
    starts: list[int] = []
    segs: list[tuple[int, int, int, int, bool]] = []
    l1_start = 0
    l1 = lot_sign % 12
    while l1_start < ZR_HORIZON_DAYS:
        l1_end = l1_start + MINOR_YEARS[l1] * EGYPTIAN_YEAR_DAYS
        t, j = l1_start, 0
        while t < l1_end:
            if j < 12:
                sign, lb = (l1 + j) % 12, False
            else:
                sign, lb = (l1 + BOND_JUMP + j - 12) % 12, True
            end = min(t + MINOR_YEARS[sign] * EGYPTIAN_MONTH_DAYS, l1_end)
            starts.append(t)
            segs.append((t, end, l1, sign, lb))
            t, j = end, j + 1
        l1_start, l1 = l1_end, (l1 + 1) % 12
    return tuple(starts), tuple(segs)


def releasing_state(lot_sign: int, days: float) -> tuple[int, int, bool]:
    """``(l1_sign, l2_sign, lb_active)`` at ``days`` since birth for a lot in ``lot_sign``.

    Days past the table horizon return the last segment (never reached by eval dates).
    """
    starts, segs = zr_table(lot_sign % 12)
    i = max(0, bisect.bisect_right(starts, days) - 1)
    _, _, l1, l2, lb = segs[i]
    return l1, l2, lb
