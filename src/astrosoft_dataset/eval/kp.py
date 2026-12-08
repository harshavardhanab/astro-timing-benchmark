"""Krishnamurti Paddhati (KP) engine: sub-lord table, KP natal chart, significators.

Stdlib + ``swisseph`` (through ``swe_utils``) only; never imports ``astro_core``.

Conventions / ambiguities resolved (canonical readings):

* Sub-lord arithmetic is exact. One nakshatra is 800' = 2400 units of 1/3 arc-minute
  and a planet's sub spans ``20 * vimshottari_years`` units, so every boundary is an
  integer number of units (360 deg = 64800 units). Floats appear only in the final
  degree view (``units / 180``).
* The 243 (nakshatra, sub) arcs become the classical 249 rows once each arc straddling a
  30-degree sign boundary is split (the sign lord changes there). ``SUB_TABLE`` is the
  sign-split 249-row form; ``SUB_TABLE_243`` the unsplit form.
* Planet house = cuspal (Placidus/Porphyry-fallback cusps, ``house_of_longitude``).
* Significators (4 levels, weights 4/3/2/1) are computed per planet as
  ``{house: max weight}``. A planet that is in its own star counts as "in the star of"
  itself (so an occupant of h signifies h at level 1 as well as level 2).
* Rahu/Ketu agent rule: a node additionally signifies, with the *same* weights as the
  represented planet's own base table (no recursion, not capped further), the houses of
  (a) its sign dispositor and (b) any non-node planet conjoined within 3 deg 20'.
  The "aspect" clause is NOT implemented (KP itself recognises no Parashari drishti
  for node agency in practice; the conjunction + dispositor rule is the common core).
* "Strong" = weight >= 3 (levels 1-2).
"""

from __future__ import annotations

import bisect
from typing import Any

from .astro_protocol import GRAHAS, BirthRef, Graha
from .swe_utils import (
    MD_ORDER,
    MD_YEARS,
    SIDM_KRISHNAMURTI,
    SIGN_LORD_BY_IDX,
    VimshottariTable,
    house_of_longitude,
    nakshatra_lord,
    placidus_cusps,
    sidereal_positions,
    sign_idx,
    utc_iso_to_jd,
)

UNITS_PER_DEG = 180  # 1 unit = 1/3 arc-minute
NAK_UNITS = 2400  # 800'
SIGN_UNITS = 5400  # 30 deg
FULL_UNITS = 64800
CONJUNCTION_ORB_DEG = 200.0 / 60.0  # 3 deg 20'
STRONG_WEIGHT = 3


def _build_243() -> list[tuple[int, int, Graha, Graha]]:
    """``(start_unit, end_unit, star_lord, sub_lord)`` for the 243 nakshatra-sub arcs."""
    arcs: list[tuple[int, int, Graha, Graha]] = []
    for nak in range(27):
        star = MD_ORDER[nak % 9]
        first = nak % 9
        start = nak * NAK_UNITS
        for j in range(9):
            sub = MD_ORDER[(first + j) % 9]
            end = start + 20 * MD_YEARS[sub]
            arcs.append((start, end, star, sub))
            start = end
        assert start == (nak + 1) * NAK_UNITS
    return arcs


def _split_by_sign(
    arcs: list[tuple[int, int, Graha, Graha]],
) -> list[tuple[int, int, Graha, Graha, Graha]]:
    rows: list[tuple[int, int, Graha, Graha, Graha]] = []
    for start, end, star, sub in arcs:
        cur = start
        while cur < end:
            nxt = min(end, (cur // SIGN_UNITS + 1) * SIGN_UNITS)
            rows.append((cur, nxt, SIGN_LORD_BY_IDX[cur // SIGN_UNITS], star, sub))
            cur = nxt
    return rows


_ARCS_243 = _build_243()
_ROWS_249 = _split_by_sign(_ARCS_243)
assert len(_ARCS_243) == 243 and len(_ROWS_249) == 249

# (start_deg, end_deg, sign_lord, star_lord, sub_lord), sorted, contiguous over [0, 360).
SUB_TABLE_243: list[tuple[float, float, Graha, Graha]] = [
    (s / UNITS_PER_DEG, e / UNITS_PER_DEG, star, sub) for s, e, star, sub in _ARCS_243
]
SUB_TABLE: list[tuple[float, float, Graha, Graha, Graha]] = [
    (s / UNITS_PER_DEG, e / UNITS_PER_DEG, sl, star, sub) for s, e, sl, star, sub in _ROWS_249
]
_SUB_STARTS = [row[0] for row in SUB_TABLE]


def sub_lord(longitude_deg: float) -> tuple[Graha, Graha, Graha]:
    """``(sign_lord, star_lord, sub_lord)`` for a sidereal longitude (KP ayanamsha)."""
    lon = longitude_deg % 360.0
    i = bisect.bisect_right(_SUB_STARTS, lon) - 1
    row = SUB_TABLE[i]
    return row[2], row[3], row[4]


# --------------------------------------------------------------------------
# Significators (pure: longitudes + cusps in, table out)
# --------------------------------------------------------------------------
def significators(
    planet_lons: dict[Graha, float], cusps: list[float]
) -> dict[Graha, dict[int, int]]:
    """4-level KP significators: ``{planet: {house: max weight}}`` (weights 4/3/2/1).

    L1 (4): planet in the star of an occupant of h.  L2 (3): occupant of h.
    L3 (2): planet in the star of the sign lord of cusp h.  L4 (1): sign lord of cusp h.
    Rahu/Ketu then inherit the base table of their dispositor and of any non-node
    planet within 3 deg 20' (see module docstring).
    """
    house_of = {g: house_of_longitude(planet_lons[g], cusps) for g in planet_lons}
    star_of = {g: nakshatra_lord(planet_lons[g]) for g in planet_lons}
    occupants: dict[int, list[Graha]] = {h: [] for h in range(1, 13)}
    for g, h in house_of.items():
        occupants[h].append(g)

    table: dict[Graha, dict[int, int]] = {g: {} for g in planet_lons}

    def bump(g: Graha, h: int, w: int) -> None:
        if table[g].get(h, 0) < w:
            table[g][h] = w

    for h in range(1, 13):
        cusp_lord = SIGN_LORD_BY_IDX[sign_idx(cusps[h - 1])]
        for g in planet_lons:
            if star_of[g] in occupants[h]:
                bump(g, h, 4)
            if house_of[g] == h:
                bump(g, h, 3)
            if star_of[g] == cusp_lord:
                bump(g, h, 2)
        if cusp_lord in table:
            bump(cusp_lord, h, 1)

    base = {g: dict(v) for g, v in table.items()}
    for node in ("Rahu", "Ketu"):
        if node not in planet_lons:
            continue
        agents: set[Graha] = set()
        dispositor = SIGN_LORD_BY_IDX[sign_idx(planet_lons[node])]
        if dispositor in base and dispositor != node:
            agents.add(dispositor)
        for g, lon in planet_lons.items():
            if g in ("Rahu", "Ketu"):
                continue
            d = abs((lon - planet_lons[node] + 180.0) % 360.0 - 180.0)
            if d <= CONJUNCTION_ORB_DEG:
                agents.add(g)
        for agent in agents:
            for h, w in base[agent].items():
                bump(node, h, w)
    return table


# --------------------------------------------------------------------------
# Natal bundle
# --------------------------------------------------------------------------
def kp_natal(birth: BirthRef) -> dict[str, Any]:
    """JSON-serialisable KP natal chart (KP ayanamsha, Placidus cusps)."""
    jd = utc_iso_to_jd(birth.birth_utc_iso)
    pos = sidereal_positions(jd, SIDM_KRISHNAMURTI)
    cusps, asc, fallback = placidus_cusps(jd, float(birth.lat), float(birth.lon))
    lons = {g: pos[g][0] for g in GRAHAS}
    sig = significators(lons, cusps)
    return {
        "jd": jd,
        "lons": lons,
        "cusps": cusps,
        "asc": asc,
        "cusp_fallback": fallback,
        "planet_house": {g: house_of_longitude(lons[g], cusps) for g in GRAHAS},
        "planet_lords": {g: list(sub_lord(lons[g])) for g in GRAHAS},
        "cusp_lords": [list(sub_lord(c)) for c in cusps],
        "significators": {g: {str(h): w for h, w in sig[g].items()} for g in GRAHAS},
    }


def kp_dasha_table(natal: dict[str, Any]) -> VimshottariTable:
    """Vimshottari table from the KP Moon longitude."""
    return VimshottariTable(natal["lons"]["Moon"], natal["jd"])
