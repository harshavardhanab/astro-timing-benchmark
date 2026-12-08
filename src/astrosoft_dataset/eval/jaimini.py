"""Jaimini engine: Chara Karakas, dual lordship, Rashi Drishti, Arudha Padas, Chara Dasha.

Pure functions over natal sidereal (Lahiri) longitudes plus the lagna sign index; no
ephemeris calls except through ``swe_utils.natal_positions`` in ``natal_for_birth``.
Never imports astro_core. Implements LLD section 3.1.

Canonical readings chosen where the LLD is open:
* Chara Karaka ties (equal degree-in-sign) break by GRAHAS index (earlier first).
* "Conjoined with more planets" counts the other eight grahas sharing the sign.
* Dual-lord final fallback (every step ties) is Mars for Scorpio and Saturn for Aquarius.
* Arudha p == s_h or p == 7th from s_h is moved to p + 9 signs (10th from p).
* Chara Dasha: the first Mahadasha is the lagna sign, full duration (no balance at birth);
  the sequence of 12 MDs repeats as a block until >= 120 years are covered.
* Antardashas: 12 equal parts of the MD, starting at the sign after the MD sign (in the MD
  sign's own direction: direct for signs 0,1,2,6,7,8; reverse otherwise), the 12th being the
  MD sign itself.
* Intervals are half-open [start_jd, end_jd) measured from birth JD with YEAR_DAYS.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

from .astro_protocol import GRAHAS, BirthRef
from .swe_utils import YEAR_DAYS, deg_in_sign, natal_positions, sign_idx

CLASSICAL_SEVEN: tuple[str, ...] = (
    "Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn",
)
KARAKA_NAMES: tuple[str, ...] = ("AK", "AmK", "BK", "MK", "PK", "GK", "DK")
_GRAHA_INDEX = {g: i for i, g in enumerate(GRAHAS)}

# Standard single lords by sign index (Scorpio/Aquarius handled by dual-lord rule).
_STD_LORD: tuple[str, ...] = (
    "Mars", "Venus", "Mercury", "Moon", "Sun", "Mercury",
    "Venus", "Mars", "Jupiter", "Saturn", "Saturn", "Jupiter",
)
DIRECT_SIGNS = frozenset({0, 1, 2, 6, 7, 8})
MIN_DASHA_YEARS = 120.0


def _build_drishti() -> dict[int, frozenset[int]]:
    out: dict[int, frozenset[int]] = {}
    for s in range(12):
        if s in (0, 3, 6, 9):  # movable -> fixed except adjacent
            out[s] = frozenset(f for f in (1, 4, 7, 10) if f != (s + 1) % 12)
        elif s in (1, 4, 7, 10):  # fixed -> movable except adjacent
            out[s] = frozenset(m for m in (0, 3, 6, 9) if m != (s - 1) % 12)
        else:  # dual -> other duals
            out[s] = frozenset(d for d in (2, 5, 8, 11) if d != s)
    return out


RASHI_DRISHTI: dict[int, frozenset[int]] = _build_drishti()


# --------------------------------------------------------------------------
def chara_karakas(longitudes: dict[str, float]) -> dict[str, str]:
    """``{"AK": graha, "AmK": ..., "BK", "MK", "PK", "GK", "DK"}`` (7-karaka scheme)."""
    order = sorted(
        CLASSICAL_SEVEN,
        key=lambda g: (-deg_in_sign(longitudes[g]), _GRAHA_INDEX[g]),
    )
    return dict(zip(KARAKA_NAMES, order))


def _dual_lord(
    sign: int, a: str, b: str, longitudes: dict[str, float], fallback: str,
) -> str:
    sa, sb = sign_idx(longitudes[a]), sign_idx(longitudes[b])
    a_own, b_own = sa == sign, sb == sign
    if a_own != b_own:  # exactly one sits in the sign itself -> choose the other
        return b if a_own else a
    conj_a = sum(1 for g in GRAHAS if g != a and sign_idx(longitudes[g]) == sa)
    conj_b = sum(1 for g in GRAHAS if g != b and sign_idx(longitudes[g]) == sb)
    if conj_a != conj_b:
        return a if conj_a > conj_b else b

    def strength(g: str) -> float:
        d = deg_in_sign(longitudes[g])
        return 30.0 - d if g in ("Rahu", "Ketu") else d

    sta, stb = strength(a), strength(b)
    if sta != stb:
        return a if sta > stb else b
    return fallback


def jaimini_lords(longitudes: dict[str, float]) -> tuple[str, ...]:
    """Jaimini lord of each of the 12 signs (Scorpio: Mars/Ketu, Aquarius: Saturn/Rahu)."""
    lords = list(_STD_LORD)
    lords[7] = _dual_lord(7, "Mars", "Ketu", longitudes, "Mars")
    lords[10] = _dual_lord(10, "Saturn", "Rahu", longitudes, "Saturn")
    return tuple(lords)


def arudha_padas(
    lagna_idx: int, lords: tuple[str, ...], planet_signs: dict[str, int],
) -> tuple[int, ...]:
    """Sign indices of A1..A12 (index 0 = A1/AL, index 11 = A12/UL)."""
    out = []
    for h in range(12):
        s_h = (lagna_idx + h) % 12
        s_l = planet_signs[lords[s_h]]
        p = (s_l + (s_l - s_h) % 12) % 12
        if p == s_h or p == (s_h + 6) % 12:
            p = (p + 9) % 12
        out.append(p)
    return tuple(out)


# --------------------------------------------------------------------------
def md_direction(lagna_idx: int) -> int:
    """+1 if the 9th sign from lagna is in {0,1,2,6,7,8}, else -1."""
    return 1 if (lagna_idx + 8) % 12 in DIRECT_SIGNS else -1


def chara_md_years(sign: int, lord_sign: int) -> int:
    """Mahadasha years 1..12 for ``sign`` whose Jaimini lord sits in ``lord_sign``."""
    if lord_sign == sign:
        return 12
    n = (lord_sign - sign) % 12 if sign in DIRECT_SIGNS else (sign - lord_sign) % 12
    return n


class CharaDasha:
    """Contiguous half-open ``[start, end)`` MD/AD intervals from birth JD.

    ``intervals`` is a list of ``(start_jd, end_jd, md_sign, ad_sign)``;
    ``md_intervals`` a list of ``(start_jd, end_jd, md_sign, years)``.
    """

    def __init__(
        self, lagna_idx: int, lords: tuple[str, ...], planet_signs: dict[str, int],
        birth_jd: float,
    ) -> None:
        direction = md_direction(lagna_idx)
        block = [(lagna_idx + direction * i) % 12 for i in range(12)]
        years = {s: chara_md_years(s, planet_signs[lords[s]]) for s in range(12)}
        block_years = sum(years.values())
        cycles = max(1, -(-int(MIN_DASHA_YEARS) // block_years))
        self.md_years = years
        self.direction = direction
        self.total_years = block_years * cycles
        self.intervals: list[tuple[float, float, int, int]] = []
        self.md_intervals: list[tuple[float, float, int, int]] = []
        starts: list[float] = []
        pairs: list[tuple[int, int]] = []
        md_start = birth_jd
        for _ in range(cycles):
            for s in block:
                d = years[s]
                md_days = d * YEAR_DAYS
                ad_days = md_days / 12.0
                step = 1 if s in DIRECT_SIGNS else -1
                for k in range(12):
                    starts.append(md_start + k * ad_days)
                    pairs.append((s, (s + step * (k + 1)) % 12))
                self.md_intervals.append((md_start, md_start + md_days, s, d))
                md_start += md_days
        self.end_jd = md_start
        ends = starts[1:] + [md_start]
        self.intervals = [(a, b, p[0], p[1]) for a, b, p in zip(starts, ends, pairs)]
        self._starts = starts
        self._pairs = pairs

    def index_at(self, jd: float) -> int:
        """Interval index containing ``jd``, or -1 if outside the table."""
        if jd >= self.end_jd:
            return -1
        i = bisect.bisect_right(self._starts, jd) - 1
        return i  # -1 when jd precedes birth

    def at_jd(self, jd: float) -> tuple[int, int] | None:
        i = self.index_at(jd)
        return None if i < 0 else self._pairs[i]


@dataclass
class JaiminiNatal:
    lagna_idx: int
    karaka_planet: dict[str, str]
    karaka_sign: dict[str, int]
    lords: tuple[str, ...]
    arudhas: tuple[int, ...]  # A1..A12 sign indices
    planet_signs: dict[str, int]
    dasha: CharaDasha


def build_natal(
    longitudes: dict[str, float], lagna_idx: int, birth_jd: float,
) -> JaiminiNatal:
    signs = {g: sign_idx(longitudes[g]) for g in GRAHAS}
    kp = chara_karakas(longitudes)
    lords = jaimini_lords(longitudes)
    return JaiminiNatal(
        lagna_idx=lagna_idx,
        karaka_planet=kp,
        karaka_sign={k: signs[g] for k, g in kp.items()},
        lords=lords,
        arudhas=arudha_padas(lagna_idx, lords, signs),
        planet_signs=signs,
        dasha=CharaDasha(lagna_idx, lords, signs, birth_jd),
    )


def natal_for_birth(birth: BirthRef) -> JaiminiNatal:
    nat = natal_positions(birth)
    return build_natal(nat["lon"], nat["lagna_idx"], nat["jd"])
