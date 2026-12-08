"""Divisional (varga) charts and Shodashavarga Vimsopaka Bala, textbook BPHS.

Conventions (odd sign = Aries, Gemini, ... i.e. even 0-based index; part index is
``min(int(deg_in_sign / part), n - 1)``):

* D2 Hora: Sun's hora (Leo) first half of odd signs / second half of even signs, else Moon's (Cancer).
* D3 +0/+4/+8; D4 +0/+3/+6/+9; D7 from the sign (odd) or its 7th (even);
  D9 from Aries/Capricorn/Libra/Cancer for fire/earth/air/water;
  D10 from the sign (odd) or its 9th (even); D12 from the sign;
  D16 from Aries/Leo/Sagittarius (movable/fixed/dual); D20 from Aries/Sagittarius/Leo;
  D24 from Leo (odd) / Cancer (even); D27 from Aries/Cancer/Libra/Capricorn by element;
  D30 unequal Trimshamsha (Mars/Saturn/Jupiter/Mercury/Venus for odd signs);
  D40 from Aries (odd) / Libra (even); D45 from Aries/Leo/Sagittarius; D60 from the sign.

Vimsopaka (Shodashavarga weights, sum 20): in each varga the planet is scored by its
relationship with the lord of the varga sign it occupies: own sign (or the planet's
D1 exaltation / moolatrikona sign counted as own) 20, adhimitra 18, mitra 15, sama 10,
shatru 7, adhishatru 5. The relationship is panchadha: natural (naisargika) plus
temporary (tatkalika; the lord in the 2/3/4/10/11/12th sign from the planet in D1 is a
temporary friend, otherwise an enemy). Result = sum(weight * score) / 20, 4 decimals.
Rahu and Ketu get ``None``.
"""

from __future__ import annotations

from .astro_protocol import GRAHAS, SIGN_LORDS, SIGNS, VARGA_CODES, VargaChart
from .swisseph_common import (
    CLASSICAL, DEBIL_SIGN, EXALT_SIGN, MOOLATRIKONA, NATURAL_ENEMIES, NATURAL_FRIENDS,
)

SHODASHAVARGA_CODES = (
    "D1", "D2", "D3", "D4", "D7", "D9", "D10", "D12",
    "D16", "D20", "D24", "D27", "D30", "D40", "D45", "D60",
)

_N_PARTS = {
    "D1": 1, "D2": 2, "D3": 3, "D4": 4, "D7": 7, "D9": 9, "D10": 10, "D12": 12,
    "D16": 16, "D20": 20, "D24": 24, "D27": 27, "D30": 30, "D40": 40, "D45": 45, "D60": 60,
}
_MODAL_START = {
    "D16": (0, 4, 8), "D20": (0, 8, 4), "D45": (0, 4, 8),
}
_ELEMENT_START = {"D9": (0, 9, 6, 3), "D27": (0, 3, 6, 9)}

# D30 (Trimshamsha): (upper degree bound, resulting sign index)
_TRIM_ODD = ((5, 0), (10, 10), (18, 8), (25, 2), (30, 6))
_TRIM_EVEN = ((5, 1), (12, 5), (20, 11), (25, 9), (30, 7))


def varga_sign_index(code: str, lon: float) -> int:
    """0-based sign index (Aries = 0) of sidereal longitude ``lon`` in varga ``code``."""
    if code not in _N_PARTS:
        raise ValueError(f"unknown varga code: {code!r}")
    lon = lon % 360.0
    s = min(int(lon // 30.0), 11)
    deg = lon - 30.0 * s
    odd = s % 2 == 0
    if code == "D30":
        for bound, sign in (_TRIM_ODD if odd else _TRIM_EVEN):
            if deg < bound:
                return sign
        return (_TRIM_ODD if odd else _TRIM_EVEN)[-1][1]
    n = _N_PARTS[code]
    p = min(int(deg / (30.0 / n)), n - 1)
    if code == "D1":
        return s
    if code == "D2":
        first = p == 0
        return 4 if (first == odd) else 3
    if code == "D3":
        return (s + 4 * p) % 12
    if code == "D4":
        return (s + 3 * p) % 12
    if code == "D7":
        return ((s if odd else s + 6) + p) % 12
    if code in _ELEMENT_START:
        return (_ELEMENT_START[code][s % 4] + p) % 12
    if code == "D10":
        return ((s if odd else s + 8) + p) % 12
    if code in ("D12", "D60"):
        return (s + p) % 12
    if code in _MODAL_START:
        return (_MODAL_START[code][s % 3] + p) % 12
    if code == "D24":
        return ((4 if odd else 3) + p) % 12
    if code == "D40":
        return ((0 if odd else 6) + p) % 12
    raise ValueError(f"unknown varga code: {code!r}")  # pragma: no cover


def build_vargas(lagna_lon: float, lons: dict[str, float]) -> dict[str, VargaChart]:
    """Divisional charts for every code in ``astro_protocol.VARGA_CODES``."""
    out: dict[str, VargaChart] = {}
    for code in VARGA_CODES:
        out[code] = {
            "lagna_sign": SIGNS[varga_sign_index(code, lagna_lon)],
            "planet_signs": {g: SIGNS[varga_sign_index(code, lons[g])] for g in GRAHAS},
        }
    return out


VIMSOPAKA_WEIGHTS: dict[str, float] = {
    "D1": 3.5, "D2": 1, "D3": 1, "D4": 0.5, "D7": 0.5, "D9": 3, "D10": 0.5, "D12": 0.5,
    "D16": 2, "D20": 0.5, "D24": 0.5, "D27": 0.5, "D30": 1, "D40": 0.5, "D45": 0.5, "D60": 4,
}
assert abs(sum(VIMSOPAKA_WEIGHTS.values()) - 20.0) < 1e-9

_TEMP_FRIEND_HOUSES = frozenset({2, 3, 4, 10, 11, 12})
_SCORES = {"own": 20.0, "adhimitra": 18.0, "mitra": 15.0, "sama": 10.0, "shatru": 7.0, "adhishatru": 5.0}


def _natural(planet: str, other: str) -> int:
    if other in NATURAL_FRIENDS.get(planet, ()):
        return 1
    if other in NATURAL_ENEMIES.get(planet, ()):
        return -1
    return 0


def _relation(planet: str, lord: str, planet_d1: int, lord_d1: int) -> str:
    nat = _natural(planet, lord)
    temp = 1 if ((lord_d1 - planet_d1) % 12 + 1) in _TEMP_FRIEND_HOUSES else -1
    total = nat + temp
    return {2: "adhimitra", 1: "mitra", 0: "sama", -1: "shatru", -2: "adhishatru"}[total]


def _is_own_in_d1(planet: str, sign_idx: int) -> bool:
    sign = SIGNS[sign_idx]
    return sign == EXALT_SIGN[planet] or sign == MOOLATRIKONA[planet][0]


def vimsopaka_shodashavarga(lons: dict[str, float]) -> dict[str, float | None]:
    """Shodashavarga Vimsopaka Bala (0..20) for the seven classical planets."""
    d1 = {g: varga_sign_index("D1", lons[g]) for g in CLASSICAL}
    out: dict[str, float | None] = {g: None for g in GRAHAS}
    for planet in CLASSICAL:
        total = 0.0
        for code, w in VIMSOPAKA_WEIGHTS.items():
            sign_idx = varga_sign_index(code, lons[planet])
            lord = SIGN_LORDS[SIGNS[sign_idx]]
            if lord == planet or (code == "D1" and _is_own_in_d1(planet, sign_idx)):
                rel = "own"
            else:
                rel = _relation(planet, lord, d1[planet], d1[lord])
            total += w * _SCORES[rel]
        out[planet] = round(total / 20.0, 4)
    return out
