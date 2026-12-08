"""Tajika / Varshaphal engine (LLD section 4.1): solar return, Muntha, Varshesha, Sahams.

Pure stdlib + swisseph (through ``swe_utils``). Everything is sidereal Lahiri, UTC, and
Whole-Sign houses counted from the Varsha Lagna. Choices where the LLD is ambiguous:

* **Ithasala / Easarapha direction.** The LLD compares degree-in-sign of the faster and
  slower planet. Tajika aspects are multiples of 30 deg, so "degree in sign" of the
  faster planet minus that of the slower one equals the signed offset of the pair from
  the exact aspect, wrapped to (-15, 15). We use that wrapped offset (identical to the
  degree-in-sign rule except across a sign boundary, where the raw rule is
  geometrically wrong). Faster planet at the lower degree (offset >= 0, exact included)
  = applying = Ithasala; otherwise Easarapha.
* "Faster" = larger *mean* daily motion (Moon > Mercury > Venus > Sun > Mars > Jupiter
  > Saturn), not the instantaneous speed (so retrograde planets keep a stable rank).
* Only the 7 classical planets form Tajika aspects. Orb = mean of the two deeptamshas.
  If a pair is inside the orb of more than one angle the nearest angle wins.
* **Varshesha.** Candidates: Muntha lord, natal Lagna lord, Varsha Lagna lord, Tri-rashi
  lord (Tajika table by Varsha Lagna sign, day / night column), Din-ratri lord (lord of
  the sign occupied by the Sun by day, by the Moon by night; we do NOT use the literal
  "Sun if day else Moon" planet itself, which would make the Sun/Moon the candidate
  regardless of the sign lord). Score = simplified Harsha Bala + sign dignity:
  Harsha Bala = 5 if the planet sits in its Harsha (happy) house from the Varsha Lagna
  (Sun 9, Moon 3, Mars 6, Mercury 1, Jupiter 11, Venus 5, Saturn 12) + 5 if it is in its
  own or exalted sign; dignity = ``dignity_ord`` (-3..+3). The highest scorer with a
  sign-based Tajika aspect (houses 1/7, 3/11, 5/9, 4/10) to the Varsha Lagna wins; ties
  and fallbacks are deterministic (lowest GRAHAS index; fallback = Varsha Lagna lord).
* **Sahams.** ``add - sub + Lagna`` with the +30 rule: if the Lagna is not on the arc
  running forward from ``sub`` to ``add`` (endpoints included), add 30 deg. Mrityu uses
  the start of the 8th whole-sign house as its first point.
"""

from __future__ import annotations

from .astro_protocol import GRAHAS, SIGN_LORDS, SIGNS, BirthRef
from .swe_utils import (
    SIGN_LORD_BY_IDX,
    house_from,
    natal_positions,
    sidereal_positions,
    sign_idx,
    signed_angdiff,
    sun_position,
    whole_sign_lagna,
)

SIDEREAL_YEAR_DAYS = 365.25636
CLASSICAL = ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn")

DEEPTAMSHA: dict[str, float] = {
    "Sun": 15.0, "Moon": 12.0, "Mars": 8.0, "Mercury": 7.0,
    "Jupiter": 9.0, "Venus": 7.0, "Saturn": 9.0,
}
# Mean daily motion (deg/day); only the ranking matters.
MEAN_SPEED: dict[str, float] = {
    "Moon": 13.176, "Mercury": 1.383, "Venus": 1.2, "Sun": 0.9856,
    "Mars": 0.524, "Jupiter": 0.0831, "Saturn": 0.0335,
}
# (angle, polarity): +1 friendly, -1 inimical.
TAJIKA_ANGLES: tuple[tuple[float, int], ...] = (
    (0.0, 1), (60.0, 1), (120.0, 1), (90.0, -1), (180.0, -1),
)
HARSHA_HOUSE = {"Sun": 9, "Moon": 3, "Mars": 6, "Mercury": 1, "Jupiter": 11, "Venus": 5, "Saturn": 12}
# Tajika tri-rashi lords per Varsha Lagna sign (Aries..Pisces), Tajika Neelakanthi table.
_TRI_RASHI_DAY = ("Sun", "Venus", "Saturn", "Venus", "Jupiter", "Moon",
                  "Mercury", "Mars", "Saturn", "Mars", "Jupiter", "Moon")
_TRI_RASHI_NIGHT = ("Jupiter", "Moon", "Mercury", "Mars", "Sun", "Venus",
                    "Saturn", "Venus", "Saturn", "Mars", "Jupiter", "Moon")
_ASPECT_HOUSES = frozenset({1, 7, 3, 11, 5, 9, 4, 10})
SAHAM_NAMES = ("Punya", "Vivaha", "Karma", "Mrityu", "Roga")

_EXALT = {"Sun": 0, "Moon": 1, "Mars": 9, "Mercury": 5, "Jupiter": 3, "Venus": 11,
          "Saturn": 6, "Rahu": 1, "Ketu": 7}
_FRIENDS = {
    "Sun": ("Moon", "Mars", "Jupiter"), "Moon": ("Sun", "Mercury"),
    "Mars": ("Sun", "Moon", "Jupiter"), "Mercury": ("Sun", "Venus"),
    "Jupiter": ("Sun", "Moon", "Mars"), "Venus": ("Mercury", "Saturn"),
    "Saturn": ("Mercury", "Venus"),
}
_ENEMIES = {
    "Sun": ("Venus", "Saturn"), "Moon": (), "Mars": ("Mercury",),
    "Mercury": ("Moon",), "Jupiter": ("Mercury", "Venus"),
    "Venus": ("Sun", "Moon"), "Saturn": ("Sun", "Moon", "Mars"),
}


def _build_dignity() -> dict[str, tuple[int, ...]]:
    table: dict[str, tuple[int, ...]] = {}
    for g in GRAHAS:
        row = []
        for s in range(12):
            if s == _EXALT[g]:
                v = 3
            elif s == (_EXALT[g] + 6) % 12:
                v = -3
            elif g in _FRIENDS:
                lord = SIGN_LORD_BY_IDX[s]
                if lord == g:
                    v = 2
                elif lord in _FRIENDS[g]:
                    v = 1
                elif lord in _ENEMIES[g]:
                    v = -1
                else:
                    v = 0
            else:
                v = 0  # Rahu / Ketu outside exaltation / debilitation
            row.append(v)
        table[g] = tuple(row)
    return table


_DIGNITY = _build_dignity()


def dignity_ord(planet: str, sign: int) -> int:
    """Sign dignity -3..+3: exalted 3, own 2, friendly 1, neutral 0, enemy -1, debilitated -3
    (Parashari naisargika friendship of the sign lord; Rahu/Ketu only exalt/debilitate)."""
    return _DIGNITY[planet][sign % 12]


# --------------------------------------------------------------------------
# Solar return
# --------------------------------------------------------------------------
def solar_return_jd(birth_jd: float, natal_sun_lon: float, completed_years: int) -> float:
    """JD (UT) of the ``completed_years``-th return of the Sun to its natal sidereal longitude.

    Newton-Raphson from ``birth_jd + years * 365.25636``; max 10 steps, stops at
    ``|err| < 1e-6`` deg. ``completed_years == 0`` returns ``birth_jd``.
    """
    if completed_years <= 0:
        return birth_jd
    jd = birth_jd + completed_years * SIDEREAL_YEAR_DAYS
    for _ in range(10):
        lon, speed = sun_position(jd)
        err = ((lon - natal_sun_lon + 180.0) % 360.0) - 180.0
        if abs(err) < 1e-6:
            break
        jd -= err / speed
    return jd


# --------------------------------------------------------------------------
# Tajika aspects
# --------------------------------------------------------------------------
def tajika_relation(chart: dict, planet_a: str, planet_b: str) -> tuple[str | None, int]:
    """``(kind, polarity)``; kind in {"ithasala", "easarapha", None}, polarity +1/-1 (0 if None).

    See the module docstring for the applying/separating rule. A planet with itself, or
    any pair involving Rahu/Ketu, yields ``(None, 0)``.
    """
    if planet_a == planet_b:
        return None, 0
    oa = DEEPTAMSHA.get(planet_a)
    ob = DEEPTAMSHA.get(planet_b)
    if oa is None or ob is None:
        return None, 0
    lon = chart["lon"]
    if MEAN_SPEED[planet_a] >= MEAN_SPEED[planet_b]:
        fast, slow = planet_a, planet_b
    else:
        fast, slow = planet_b, planet_a
    sep = signed_angdiff(lon[slow], lon[fast])  # slow ahead of fast -> positive
    orb = (oa + ob) / 2.0
    ad = abs(sep)
    best = None
    for angle, pol in TAJIKA_ANGLES:
        dev = abs(ad - angle)
        if dev <= orb and (best is None or dev < best[0]):
            best = (dev, pol)
    if best is None:
        return None, 0
    # offset of (slow - fast) in degrees-in-sign terms, wrapped to [-15, 15)
    off = ((sep + 15.0) % 30.0) - 15.0
    return ("ithasala" if off >= 0.0 else "easarapha"), best[1]


# --------------------------------------------------------------------------
# Sahams
# --------------------------------------------------------------------------
def saham_longitude(add: float, sub: float, lagna: float) -> float:
    """``add - sub + lagna`` (mod 360), +30 deg if the Lagna is not on the forward arc sub -> add."""
    arc = (add - sub) % 360.0
    val = (add - sub + lagna) % 360.0
    if (lagna - sub) % 360.0 > arc:
        val = (val + 30.0) % 360.0
    return val


def compute_sahams(lon: dict[str, float], lagna: float, is_day: bool) -> dict[str, float]:
    """Punya, Vivaha, Karma, Mrityu, Roga longitudes (day/night formulas of LLD 4.1)."""
    h8 = ((sign_idx(lagna) + 7) % 12) * 30.0
    moon, sun = lon["Moon"], lon["Sun"]
    pairs = {
        "Punya": (moon, sun) if is_day else (sun, moon),
        "Vivaha": (lon["Venus"], lon["Saturn"]) if is_day else (lon["Saturn"], lon["Venus"]),
        "Karma": (lon["Mars"], lon["Mercury"]) if is_day else (lon["Mercury"], lon["Mars"]),
        "Mrityu": (h8, moon),
        "Roga": (lagna, moon) if is_day else (moon, lagna),
    }
    return {k: saham_longitude(a, s, lagna) for k, (a, s) in pairs.items()}


# --------------------------------------------------------------------------
# Varshesha
# --------------------------------------------------------------------------
def _tri_rashi_lord(lagna_sign: int, is_day: bool) -> str:
    return (_TRI_RASHI_DAY if is_day else _TRI_RASHI_NIGHT)[lagna_sign % 12]


def _bala_score(planet: str, sign: int, house: int) -> int:
    score = dignity_ord(planet, sign)
    if HARSHA_HOUSE[planet] == house:
        score += 5
    if sign == _EXALT[planet] or SIGN_LORD_BY_IDX[sign] == planet:
        score += 5
    return score


def pick_varshesha(
    *, muntha_lord: str, natal_lagna_lord: str, lagna_sign: int, is_day: bool,
    sign: dict[str, int],
) -> str:
    lagna_lord = SIGN_LORD_BY_IDX[lagna_sign]
    din_ratri = SIGN_LORD_BY_IDX[sign["Sun"] if is_day else sign["Moon"]]
    cands = {muntha_lord, natal_lagna_lord, lagna_lord,
             _tri_rashi_lord(lagna_sign, is_day), din_ratri}
    best = None
    for g in sorted(cands, key=GRAHAS.index):
        h = house_from(sign[g], lagna_sign)
        if h not in _ASPECT_HOUSES:
            continue
        sc = _bala_score(g, sign[g], h)
        if best is None or sc > best[0]:
            best = (sc, g)
    return best[1] if best else lagna_lord


# --------------------------------------------------------------------------
# Chart
# --------------------------------------------------------------------------
def cast_varsha_chart(birth: BirthRef, completed_years: int) -> dict:
    """Varsha chart for ``completed_years`` (JSON-serialisable, string keys only).

    Keys: age, sr_jd, lon/speed/sign/house (per Graha; house = whole-sign from Varsha
    Lagna), lagna_deg, lagna_idx, natal_lagna_idx, is_day, muntha_sign, muntha_house,
    muntha_lord, varshesha, sahams ({Punya..Roga: longitude}).
    Cast at the subject's own birth latitude/longitude.
    """
    nat = natal_positions(birth)
    sr_jd = solar_return_jd(nat["jd"], nat["lon"]["Sun"], completed_years)
    pos = sidereal_positions(sr_jd)
    lagna_deg = whole_sign_lagna(sr_jd, float(birth.lat), float(birth.lon))
    lagna_idx = sign_idx(lagna_deg)
    lon = {g: pos[g][0] for g in GRAHAS}
    sign = {g: sign_idx(lon[g]) for g in GRAHAS}
    house = {g: (sign[g] - lagna_idx) % 12 + 1 for g in GRAHAS}
    is_day = house["Sun"] >= 7
    natal_lagna_idx = nat["lagna_idx"]
    muntha_sign = (natal_lagna_idx + completed_years) % 12
    muntha_lord = SIGN_LORD_BY_IDX[muntha_sign]
    varshesha = pick_varshesha(
        muntha_lord=muntha_lord, natal_lagna_lord=SIGN_LORD_BY_IDX[natal_lagna_idx],
        lagna_sign=lagna_idx, is_day=is_day, sign=sign)
    return {
        "age": completed_years,
        "sr_jd": sr_jd,
        "lon": lon,
        "speed": {g: pos[g][1] for g in GRAHAS},
        "sign": sign,
        "house": house,
        "lagna_deg": lagna_deg,
        "lagna_idx": lagna_idx,
        "natal_lagna_idx": natal_lagna_idx,
        "is_day": is_day,
        "muntha_sign": muntha_sign,
        "muntha_house": (muntha_sign - lagna_idx) % 12 + 1,
        "muntha_lord": muntha_lord,
        "varshesha": varshesha,
        "sahams": compute_sahams(lon, lagna_deg, is_day),
    }


__all__ = [
    "CLASSICAL", "DEEPTAMSHA", "SAHAM_NAMES", "SIGNS", "SIGN_LORDS", "cast_varsha_chart",
    "compute_sahams", "dignity_ord", "pick_varshesha", "saham_longitude",
    "solar_return_jd", "tajika_relation",
]
