"""Parashara Bhinna / Sarva Ashtakavarga (BPHS), pure arithmetic on sign indices.

For each of the seven classical planets the table lists, for each of the eight
references (Sun, Moon, Mars, Mercury, Jupiter, Venus, Saturn, Lagna), the houses
counted from that reference (1 = the reference's own sign) that receive a bindu.
Sarva = sum of the seven Bhinna charts per sign (the Lagna's own chart is excluded).

Published editions differ in a handful of cells while agreeing on every planet's
total. This module uses the reading followed by most current software: Moon from
Moon 1,3,6,7,9,10,11, from Mars 2,3,5,6,10,11, from Jupiter 1,2,4,7,8,10,11; Venus
from Mars 3,4,6,9,11,12, from Jupiter 5,8,9,10,11.
"""

from __future__ import annotations

from .astro_protocol import SIGNS
from .swisseph_common import CLASSICAL

BAV_TOTALS: dict[str, int] = {
    "Sun": 48, "Moon": 49, "Mars": 39, "Mercury": 54, "Jupiter": 56, "Venus": 52, "Saturn": 39,
}

REFERENCES: tuple[str, ...] = ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Lagna")

# planet -> reference -> benefic houses counted from the reference.
_TABLES: dict[str, dict[str, tuple[int, ...]]] = {
    "Sun": {
        "Sun": (1, 2, 4, 7, 8, 9, 10, 11), "Moon": (3, 6, 10, 11),
        "Mars": (1, 2, 4, 7, 8, 9, 10, 11), "Mercury": (3, 5, 6, 9, 10, 11, 12),
        "Jupiter": (5, 6, 9, 11), "Venus": (6, 7, 12),
        "Saturn": (1, 2, 4, 7, 8, 9, 10, 11), "Lagna": (3, 4, 6, 10, 11, 12),
    },
    "Moon": {
        "Sun": (3, 6, 7, 8, 10, 11), "Moon": (1, 3, 6, 7, 9, 10, 11),
        "Mars": (2, 3, 5, 6, 10, 11), "Mercury": (1, 3, 4, 5, 7, 8, 10, 11),
        "Jupiter": (1, 2, 4, 7, 8, 10, 11), "Venus": (3, 4, 5, 7, 9, 10, 11),
        "Saturn": (3, 5, 6, 11), "Lagna": (3, 6, 10, 11),
    },
    "Mars": {
        "Sun": (3, 5, 6, 10, 11), "Moon": (3, 6, 11),
        "Mars": (1, 2, 4, 7, 8, 10, 11), "Mercury": (3, 5, 6, 11),
        "Jupiter": (6, 10, 11, 12), "Venus": (6, 8, 11, 12),
        "Saturn": (1, 4, 7, 8, 9, 10, 11), "Lagna": (1, 3, 6, 10, 11),
    },
    "Mercury": {
        "Sun": (5, 6, 9, 11, 12), "Moon": (2, 4, 6, 8, 10, 11),
        "Mars": (1, 2, 4, 7, 8, 9, 10, 11), "Mercury": (1, 3, 5, 6, 9, 10, 11, 12),
        "Jupiter": (6, 8, 11, 12), "Venus": (1, 2, 3, 4, 5, 8, 9, 11),
        "Saturn": (1, 2, 4, 7, 8, 9, 10, 11), "Lagna": (1, 2, 4, 6, 8, 10, 11),
    },
    "Jupiter": {
        "Sun": (1, 2, 3, 4, 7, 8, 9, 10, 11), "Moon": (2, 5, 7, 9, 11),
        "Mars": (1, 2, 4, 7, 8, 10, 11), "Mercury": (1, 2, 4, 5, 6, 9, 10, 11),
        "Jupiter": (1, 2, 3, 4, 7, 8, 10, 11), "Venus": (2, 5, 6, 9, 10, 11),
        "Saturn": (3, 5, 6, 12), "Lagna": (1, 2, 4, 5, 6, 7, 9, 10, 11),
    },
    "Venus": {
        "Sun": (8, 11, 12), "Moon": (1, 2, 3, 4, 5, 8, 9, 11, 12),
        "Mars": (3, 4, 6, 9, 11, 12), "Mercury": (3, 5, 6, 9, 11),
        "Jupiter": (5, 8, 9, 10, 11), "Venus": (1, 2, 3, 4, 5, 8, 9, 10, 11),
        "Saturn": (3, 4, 5, 8, 9, 10, 11), "Lagna": (1, 2, 3, 4, 5, 8, 9, 11),
    },
    "Saturn": {
        "Sun": (1, 2, 4, 7, 8, 10, 11), "Moon": (3, 6, 11),
        "Mars": (3, 5, 6, 10, 11, 12), "Mercury": (6, 8, 9, 10, 11, 12),
        "Jupiter": (5, 6, 11, 12), "Venus": (6, 11, 12),
        "Saturn": (3, 5, 6, 11), "Lagna": (1, 3, 4, 6, 10, 11),
    },
}

for _p, _t in _TABLES.items():
    assert set(_t) == set(REFERENCES), _p
    assert sum(len(v) for v in _t.values()) == BAV_TOTALS[_p], f"ashtakavarga table total mismatch for {_p}"
assert sum(BAV_TOTALS.values()) == 337


def compute_ashtakavarga(
    planet_sign_idx: dict[str, int], lagna_sign_idx: int
) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    """Return ``(sarva, bhinna)`` keyed by sign name (see module docstring)."""
    ref_sign = {r: int(planet_sign_idx[r]) % 12 for r in CLASSICAL}
    ref_sign["Lagna"] = int(lagna_sign_idx) % 12
    bhinna: dict[str, dict[str, int]] = {}
    sarva = [0] * 12
    for planet in CLASSICAL:
        cells = [0] * 12
        for ref, houses in _TABLES[planet].items():
            base = ref_sign[ref]
            for h in houses:
                cells[(base + h - 1) % 12] += 1
        bhinna[planet] = {SIGNS[i]: cells[i] for i in range(12)}
        for i in range(12):
            sarva[i] += cells[i]
    return {SIGNS[i]: sarva[i] for i in range(12)}, bhinna
