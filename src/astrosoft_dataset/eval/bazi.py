"""Chinese BaZi (Four Pillars of Destiny) core math (docs/chinese_bazi_lld.md, section 2).

Pure stdlib + ``swisseph`` (tropical Sun longitude only, for the exact Solar Terms).

Index conventions
-----------------
* Stems 0..9: Jia Yi Bing Ding Wu Ji Geng Xin Ren Gui; ``element = stem // 2``
  (0 Wood, 1 Fire, 2 Earth, 3 Metal, 4 Water); even stems are Yang.
* Branches 0..11: Zi Chou Yin Mao Chen Si Wu Wei Shen You Xu Hai. A branch's element and
  Ten God are those of its main hidden stem (Ben Qi).
* JiaZi 0..59: ``stem = jz % 10``, ``branch = jz % 12``.
* Ten Gods 0..9: ``2 * rel + (0 if same polarity else 1)`` with
  ``rel = (element(other) - element(day master)) % 5``.

Time conventions
----------------
* Year and month pillars switch at the exact Jie instants (tropical Sun at 315 + 30k
  degrees) compared against the birth's UTC Julian day; the year changes at LiChun.
* Day and hour pillars use Local Mean Solar Time ``lmt_jd = utc_jd + lon / 360`` with the
  23:00 (Zi hour) day boundary.
* Da Yun: direction forward for Yang-year males / Yin-year females; starting age =
  days to the next (forward) or previous (backward) Jie divided by 3.
* Eval dates are evaluated at noon UTC (``swe_utils.date_to_jd``).

Without an ephemeris path the Swiss Ephemeris falls back to its built-in Moshier theory
(arc-second accuracy, i.e. solar-term instants good to a few seconds of time).
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from functools import lru_cache

import swisseph as swe

from .astro_protocol import BirthRef
from .swe_utils import YEAR_DAYS, utc_iso_to_jd

FLG: int = swe.FLG_SWIEPH | swe.FLG_SPEED          # tropical: no FLG_SIDEREAL

STEMS: tuple[str, ...] = ("Jia", "Yi", "Bing", "Ding", "Wu", "Ji", "Geng", "Xin", "Ren", "Gui")
BRANCHES: tuple[str, ...] = (
    "Zi", "Chou", "Yin", "Mao", "Chen", "Si", "Wu", "Wei", "Shen", "You", "Xu", "Hai",
)
ELEMENTS: tuple[str, ...] = ("Wood", "Fire", "Earth", "Metal", "Water")
# Main hidden stem (Ben Qi) of each branch.
BRANCH_MAIN_STEM: tuple[int, ...] = (9, 5, 0, 1, 4, 2, 3, 5, 6, 7, 4, 8)
# The 12 Jie in month order: LiChun (Yin month) ... XiaoHan (Chou month).
JIE_LONGITUDES: tuple[float, ...] = (
    315.0, 345.0, 15.0, 45.0, 75.0, 105.0, 135.0, 165.0, 195.0, 225.0, 255.0, 285.0,
)
SAN_HE_FRAMES: tuple[frozenset[int], ...] = (
    frozenset({8, 0, 4}), frozenset({11, 3, 7}), frozenset({2, 6, 10}), frozenset({5, 9, 1}),
)
_YI_MA_OF_FRAME: tuple[int, ...] = (2, 5, 8, 11)

(BI_JIAN, JIE_CAI, SHI_SHEN, SHANG_GUAN, PIAN_CAI, ZHENG_CAI, QI_SHA, ZHENG_GUAN,
 PIAN_YIN, ZHENG_YIN) = range(10)
TEN_GODS: tuple[str, ...] = (
    "BiJian", "JieCai", "ShiShen", "ShangGuan", "PianCai", "ZhengCai", "QiSha",
    "ZhengGuan", "PianYin", "ZhengYin",
)

_COMBINES = frozenset({(0, 1), (2, 11), (3, 10), (4, 9), (5, 8), (6, 7)})
_HARMS = frozenset({(0, 7), (1, 6), (2, 5), (3, 4), (8, 11), (9, 10)})
_PUNISH_GROUPS = (frozenset({2, 5, 8}), frozenset({1, 10, 7}))
_SELF_PUNISH = frozenset({4, 6, 9, 11})
# Calendar-order Jie of one Gregorian year: (target longitude, approx month, approx day).
_JIE_CALENDAR = (
    (285.0, 1, 6), (315.0, 2, 4), (345.0, 3, 6), (15.0, 4, 5), (45.0, 5, 6), (75.0, 6, 6),
    (105.0, 7, 7), (135.0, 8, 8), (165.0, 9, 8), (195.0, 10, 8), (225.0, 11, 7),
    (255.0, 12, 7),
)


# --------------------------------------------------------------------------
# Stems, branches, JiaZi
# --------------------------------------------------------------------------
def stem_element(s: int) -> int:
    return s // 2


def stem_yang(s: int) -> bool:
    return s % 2 == 0


def branch_element(b: int) -> int:
    return BRANCH_MAIN_STEM[b] // 2


def jz_index(stem: int, branch: int) -> int:
    """JiaZi index 0..59 of a (stem, branch) pair of equal polarity."""
    if stem % 2 != branch % 2:
        raise ValueError(f"invalid stem/branch pair ({stem}, {branch}): polarity mismatch")
    return (6 * stem - 5 * branch) % 60


def is_male(gender: str | None) -> bool:
    """Same convention as ``probe.features.control_features``; ``None`` is an error."""
    if gender is None:
        raise ValueError("BaZi needs a gender (Da Yun direction / spouse star); got None")
    return str(gender).strip().lower() in ("m", "male")


# --------------------------------------------------------------------------
# Solar terms
# --------------------------------------------------------------------------
def tropical_sun_lon(jd_ut: float) -> float:
    xx, _ = swe.calc_ut(jd_ut, swe.SUN, FLG)
    return xx[0] % 360.0


def solar_term_jd(approx_jd: float, target_lon: float) -> float:
    """JD (UT) near ``approx_jd`` at which the tropical Sun longitude equals ``target_lon``."""
    jd = approx_jd
    for _ in range(8):
        xx, _ = swe.calc_ut(jd, swe.SUN, FLG)
        diff = ((target_lon - xx[0] + 180.0) % 360.0) - 180.0
        if abs(diff) < 1e-7:
            break
        jd += diff / xx[3]
    return jd


@lru_cache(maxsize=None)
def jie_jds(year: int) -> tuple[float, ...]:
    """The 12 Jie of Gregorian ``year`` in chronological order: XiaoHan (Jan), LiChun
    (Feb), JingZhe, QingMing, LiXia, MangZhong, XiaoShu, LiQiu, BaiLu, HanLu, LiDong,
    DaXue (Dec)."""
    return tuple(solar_term_jd(swe.julday(year, m, d, 0.0), lon) for lon, m, d in _JIE_CALENDAR)


def lichun_jd(year: int) -> float:
    return jie_jds(year)[1]


def _greg_year(jd_ut: float) -> int:
    return swe.revjul(jd_ut)[0]


def next_jie_jd(jd_ut: float) -> float:
    """First Jie strictly after ``jd_ut``."""
    y = _greg_year(jd_ut)
    js = jie_jds(y)
    i = bisect.bisect_right(js, jd_ut)
    return js[i] if i < 12 else jie_jds(y + 1)[0]


def prev_jie_jd(jd_ut: float) -> float:
    """Last Jie at or before ``jd_ut``."""
    y = _greg_year(jd_ut)
    js = jie_jds(y)
    i = bisect.bisect_right(js, jd_ut)
    return js[i - 1] if i > 0 else jie_jds(y - 1)[11]


def solar_year(jd_ut: float) -> int:
    """BaZi solar year: the Gregorian year, or the previous one before LiChun."""
    y = _greg_year(jd_ut)
    return y if jd_ut >= lichun_jd(y) else y - 1


def liu_nian_jz(eval_jd: float) -> int:
    """Annual pillar (Liu Nian) active at ``eval_jd``."""
    return (solar_year(eval_jd) - 4) % 60


# --------------------------------------------------------------------------
# Ten Gods and interactions
# --------------------------------------------------------------------------
def ten_god(day_stem: int, other_stem: int) -> int:
    rel = (other_stem // 2 - day_stem // 2) % 5
    return 2 * rel + (0 if day_stem % 2 == other_stem % 2 else 1)


def clashes(a: int, b: int) -> bool:
    return (a - b) % 12 == 6


def combines(a: int, b: int) -> bool:
    return ((a, b) if a < b else (b, a)) in _COMBINES


def harms(a: int, b: int) -> bool:
    return ((a, b) if a < b else (b, a)) in _HARMS


def punishes(a: int, b: int) -> bool:
    if a == b:
        return a in _SELF_PUNISH
    return any(a in g and b in g for g in _PUNISH_GROUPS) or {a, b} == {0, 3}


def stems_control(a: int, b: int) -> bool:
    """One stem's element controls the other's (either direction)."""
    return (a // 2 - b // 2) % 5 in (2, 3)


def fu_yin(jz_a: int, jz_b: int) -> bool:
    return jz_a == jz_b


def fan_yin(jz_a: int, jz_b: int) -> bool:
    """Tian Ke Di Chong: branches clash and the stems' elements control each other."""
    return clashes(jz_a % 12, jz_b % 12) and stems_control(jz_a % 10, jz_b % 10)


def yi_ma(branch: int) -> int:
    """Traveling Horse branch of the San He frame containing ``branch``."""
    for frame, horse in zip(SAN_HE_FRAMES, _YI_MA_OF_FRAME):
        if branch in frame:
            return horse
    raise ValueError(f"invalid branch {branch}")


# --------------------------------------------------------------------------
# Natal pillars
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class NatalPillars:
    utc_jd: float
    lmt_jd: float
    year_jz: int
    month_jz: int
    day_jz: int
    hour_jz: int

    @property
    def pillars(self) -> tuple[int, int, int, int]:
        return (self.year_jz, self.month_jz, self.day_jz, self.hour_jz)

    @property
    def stems(self) -> tuple[int, int, int, int]:
        return (self.year_jz % 10, self.month_jz % 10, self.day_jz % 10, self.hour_jz % 10)

    @property
    def branches(self) -> tuple[int, int, int, int]:
        return (self.year_jz % 12, self.month_jz % 12, self.day_jz % 12, self.hour_jz % 12)

    @property
    def day_master(self) -> int:
        return self.day_jz % 10

    @property
    def dm_score(self) -> int:
        """Support minus drain: the 3 non-day stems (weight 1) and the 4 branch main
        stems (weight 1, month branch 2); same / resource element adds, others subtract."""
        dm_el = self.day_master // 2
        ys, ms, _, hs = self.stems
        yb, mb, db, hb = (BRANCH_MAIN_STEM[b] for b in self.branches)
        score = 0
        for unit, w in ((ys, 1), (ms, 1), (hs, 1), (yb, 1), (mb, 2), (db, 1), (hb, 1)):
            score += w if (unit // 2 - dm_el) % 5 in (0, 4) else -w
        return score

    @property
    def dm_is_strong(self) -> bool:
        return self.dm_score >= 0


@lru_cache(maxsize=65536)
def _natal(utc_iso: str, lon: float) -> NatalPillars:
    utc_jd = utc_iso_to_jd(utc_iso)
    lmt_jd = utc_jd + lon / 360.0
    year_jz = (solar_year(utc_jd) - 4) % 60
    m_idx = int(((tropical_sun_lon(utc_jd) - 315.0) % 360.0) // 30.0) % 12
    month_branch = (2 + m_idx) % 12
    month_stem = ((year_jz % 10 % 5) * 2 + 2 + m_idx) % 10          # Five Tigers
    day_jz = (math.floor(lmt_jd + 0.5 + 1.0 / 24.0) + 49) % 60      # 23:00 day boundary
    h_lmt = ((lmt_jd + 0.5) % 1.0) * 24.0
    hour_branch = int(((h_lmt + 1.0) % 24.0) // 2.0) % 12
    hour_stem = ((day_jz % 10 % 5) * 2 + hour_branch) % 10          # Five Rats
    return NatalPillars(utc_jd, lmt_jd, year_jz, jz_index(month_stem, month_branch),
                        day_jz, jz_index(hour_stem, hour_branch))


def natal_pillars(birth: BirthRef) -> NatalPillars:
    return _natal(birth.birth_utc_iso, float(birth.lon))


# --------------------------------------------------------------------------
# Da Yun (10-year luck pillars)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class DaYun:
    jz: int                    # active luck pillar (the month pillar while pre-luck)
    pre_luck: bool
    forward: bool
    start_age_years: float     # Qi Yun
    step: int                  # 0 while pre-luck, else 1, 2, ...


def da_yun_forward(year_stem: int, gender: str | None) -> bool:
    return stem_yang(year_stem) == is_male(gender)


def qi_yun_start_age(utc_jd: float, forward: bool) -> float:
    """Starting age in years: 3 days to the governing Jie = 1 year."""
    target = next_jie_jd(utc_jd) if forward else prev_jie_jd(utc_jd)
    return abs(target - utc_jd) / 3.0


def da_yun(natal: NatalPillars, gender: str | None, eval_jd: float) -> DaYun:
    forward = da_yun_forward(natal.year_jz % 10, gender)
    start = qi_yun_start_age(natal.utc_jd, forward)
    age = (eval_jd - natal.utc_jd) / YEAR_DAYS
    if age < start:
        return DaYun(natal.month_jz, True, forward, start, 0)
    step = int((age - start) // 10.0) + 1
    return DaYun((natal.month_jz + (step if forward else -step)) % 60, False, forward,
                 start, step)
