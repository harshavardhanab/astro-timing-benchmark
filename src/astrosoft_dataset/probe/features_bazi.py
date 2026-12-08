"""Chinese BaZi (Four Pillars) window features (LLD 3): 28 numeric features, no controls.

Conventions (``eval/bazi.py``): stems 0..9, branches 0..11, JiaZi 0..59 with
``stem = jz % 10`` and ``branch = jz % 12``; natal pillars are ordered
(year, month, day, hour). LN is the Liu Nian (annual) pillar of the solar year holding
``eval_date`` (noon UTC); DY is the active Da Yun (luck) pillar, which is the natal
month pillar before the Qi Yun starting age (``bz_pre_luck`` = 1). "Branch is star X"
always means the Ten God of the branch's main hidden stem relative to the Day Master.

``gender`` is required: it sets the Da Yun direction and the gendered star routing
(spouse star, children star). Routing is by ``domain_id`` only (``event_type`` is
accepted and ignored); ``domain_id=None`` -> empty star set, day palace.

``domain_features`` is the whole feature computation as a pure function of
(natal pillars, DM strength, DY, LN, pre-luck, domain, sex); ``window_features`` only
resolves those inputs from a birth and a date. Every branch / stem predicate is a
tuple lookup built once at import from the ``eval/bazi.py`` predicates, and the natal
pillars, Qi Yun age and Liu Nian are memoised in memory (BaZi needs no sqlite cache).
"""

from __future__ import annotations

from ..eval.astro_protocol import BirthRef
from ..eval.bazi import (
    BRANCH_MAIN_STEM,
    JIE_CAI,
    PIAN_CAI,
    PIAN_YIN,
    QI_SHA,
    SAN_HE_FRAMES,
    SHANG_GUAN,
    SHI_SHEN,
    ZHENG_CAI,
    ZHENG_GUAN,
    ZHENG_YIN,
    clashes,
    combines,
    da_yun,
    fan_yin,
    harms,
    is_male,
    liu_nian_jz,
    natal_pillars,
    punishes,
    stem_element,
    ten_god,
    yi_ma,
)
from ..eval.swe_utils import YEAR_DAYS, date_to_jd

FEATURE_VERSION = "bazi-v1"
NEEDS_GENDER = True
FEATURE_NAMES: tuple[str, ...] = (
    "bz_ln_stem_is_domain_star", "bz_ln_branch_is_domain_star",
    "bz_dy_stem_is_domain_star", "bz_dy_branch_is_domain_star",
    "bz_ln_stem_is_favorable_elem", "bz_ln_branch_is_favorable_elem",
    "bz_dy_stem_is_favorable_elem", "bz_dy_branch_is_favorable_elem",
    "bz_ln_clashes_domain_palace", "bz_ln_combines_domain_palace",
    "bz_ln_punishes_domain_palace", "bz_ln_harms_domain_palace",
    "bz_dy_clashes_domain_palace", "bz_dy_combines_domain_palace",
    "bz_dy_punishes_domain_palace",
    "bz_ln_fuyin_domain_palace", "bz_ln_fanyin_domain_palace",
    "bz_sanhe_completed_with_palace",
    "bz_ln_clash_count_all", "bz_dy_clash_count_all",
    "bz_ln_combine_count_all", "bz_ln_punish_count_all",
    "bz_ln_clashes_day_branch", "bz_ln_combines_day_branch",
    "bz_ln_clashes_dy", "bz_ln_fuyin_dy",
    "bz_ln_is_yima", "bz_pre_luck",
)
RULE_NAMES = (
    "bzr_spouse_palace_trigger", "bzr_spouse_star_m", "bzr_spouse_star_f",
    "bzr_spouse_palace_clash", "bzr_officer_star", "bzr_day_clash_or_fanyin",
    "bzr_clash_or_punish_day_month",
)
_MEMO_MAX = 20_000
_YEAR, _MONTH, _DAY, _HOUR = range(4)  # natal pillar positions

_WEALTH = frozenset({PIAN_CAI, ZHENG_CAI})
_OFFICER = frozenset({QI_SHA, ZHENG_GUAN})
_RESOURCE = frozenset({PIAN_YIN, ZHENG_YIN})
# domain -> (male star set, female star set, palace positions)
_ROUTING: dict[str | None, tuple[frozenset[int], frozenset[int], tuple[int, ...]]] = {
    "relationship_7h": (_WEALTH, _OFFICER, (_DAY,)),
    "career_10h": (_OFFICER, _OFFICER, (_MONTH,)),
    "health_mortality_6h_8h": (frozenset({QI_SHA, SHANG_GUAN}),) * 2 + ((_DAY, _MONTH),),
    "finance_2h_11h": (_WEALTH, _WEALTH, (_MONTH, _HOUR)),
    "family_home_4h_5h": (_OFFICER | _RESOURCE, frozenset({SHI_SHEN, SHANG_GUAN}) | _RESOURCE,
                          (_HOUR, _YEAR, _MONTH)),
    "legal_crisis_6h_12h": (frozenset({QI_SHA, SHANG_GUAN, JIE_CAI}),) * 2 + ((_DAY, _YEAR),),
    "foreign_spiritual_9h_12h": (_RESOURCE, _RESOURCE, (_YEAR, _DAY)),
    None: (frozenset(), frozenset(), (_DAY,)),
}

# ---- lookup tables (index order: [day master][stem], [branch][branch], [jz][jz]) ----
_R10, _R12 = range(10), range(12)
_TEN_GOD = tuple(tuple(ten_god(dm, s) for s in _R10) for dm in _R10)
# (domain, male) -> [day master] -> [stem] -> 0/1
_STAR = {
    (dom, male): tuple(tuple(int(_TEN_GOD[dm][s] in (m_set if male else f_set)) for s in _R10)
                       for dm in _R10)
    for dom, (m_set, f_set, _) in _ROUTING.items() for male in (True, False)
}
_PALACES = {dom: pal for dom, (_, _, pal) in _ROUTING.items()}
# [dm_is_strong] -> [day master] -> [stem] -> 0/1: a strong DM wants output / wealth /
# officer (relations 1,2,3), a weak DM wants companions / resource (0,4).
_FAV = tuple(
    tuple(tuple(int((((stem_element(s) - stem_element(dm)) % 5) in (1, 2, 3)) == strong)
                for s in _R10) for dm in _R10)
    for strong in (False, True)
)


def _pair_table(pred) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(bool(pred(a, b))) for b in _R12) for a in _R12)


_CLASH, _COMBINE = _pair_table(clashes), _pair_table(combines)
_PUNISH, _HARM = _pair_table(punishes), _pair_table(harms)
_FAN_YIN = tuple(tuple(int(bool(fan_yin(a, b))) for b in range(60)) for a in range(60))
_YI_MA = tuple(yi_ma(b) for b in _R12)
_FRAME_OF = tuple(next(sum(1 << x for x in f) for f in SAN_HE_FRAMES if b in f) for b in _R12)


def domain_features(pillars: tuple[int, int, int, int], dm_strong: bool, dy_jz: int,
                    ln_jz: int, pre_luck: bool, domain_id: str | None,
                    male: bool) -> list[float]:
    """The 28 features from natal ``pillars`` (year, month, day, hour JiaZi), the
    Day-Master strength flag, the Da Yun and Liu Nian JiaZi, and the routing inputs."""
    try:
        star = _STAR[(domain_id, bool(male))]
    except KeyError:
        raise ValueError(f"unknown BaZi domain: {domain_id!r}") from None
    y_jz, m_jz, d_jz, h_jz = pillars
    yb, mb, db, hb = nb = (y_jz % 12, m_jz % 12, d_jz % 12, h_jz % 12)
    dm = d_jz % 10
    lb, dyb = ln_jz % 12, dy_jz % 12
    ls, ds = ln_jz % 10, dy_jz % 10
    lms, dms = BRANCH_MAIN_STEM[lb], BRANCH_MAIN_STEM[dyb]
    star = star[dm]
    fav = _FAV[1 if dm_strong else 0][dm]
    l_cl, l_co, l_pu, l_ha = _CLASH[lb], _COMBINE[lb], _PUNISH[lb], _HARM[lb]
    d_cl, d_co, d_pu = _CLASH[dyb], _COMBINE[dyb], _PUNISH[dyb]
    fan = _FAN_YIN[ln_jz]

    p_cl = p_co = p_pu = p_ha = q_cl = q_co = q_pu = fu = fa = 0
    pal_mask = 0
    for i in _PALACES[domain_id]:
        b = nb[i]
        pj = pillars[i]
        pal_mask |= 1 << b
        p_cl |= l_cl[b]
        p_co |= l_co[b]
        p_pu |= l_pu[b]
        p_ha |= l_ha[b]
        q_cl |= d_cl[b]
        q_co |= d_co[b]
        q_pu |= d_pu[b]
        fu |= pj == ln_jz
        fa |= fan[pj]

    # San He: a full frame over natal + DY + LN that holds a palace branch and is not
    # already complete in the natal chart. Frames partition the branches, so only the
    # frames of the DY / LN branches can be newly completed.
    nat_mask = (1 << yb) | (1 << mb) | (1 << db) | (1 << hb)
    all_mask = nat_mask | (1 << lb) | (1 << dyb)
    sanhe = 0
    for f in (_FRAME_OF[lb], _FRAME_OF[dyb]):
        if f & all_mask == f and f & pal_mask and f & nat_mask != f:
            sanhe = 1
            break

    return [
        float(star[ls]), float(star[lms]), float(star[ds]), float(star[dms]),
        float(fav[ls]), float(fav[lms]), float(fav[ds]), float(fav[dms]),
        float(p_cl), float(p_co), float(p_pu), float(p_ha),
        float(q_cl), float(q_co), float(q_pu),
        float(fu), float(fa), float(sanhe),
        float(l_cl[yb] + l_cl[mb] + l_cl[db] + l_cl[hb]),
        float(d_cl[yb] + d_cl[mb] + d_cl[db] + d_cl[hb]),
        float(l_co[yb] + l_co[mb] + l_co[db] + l_co[hb]),
        float(l_pu[yb] + l_pu[mb] + l_pu[db] + l_pu[hb]),
        float(l_cl[db]), float(l_co[db]),
        float(l_cl[dyb]), float(ln_jz == dy_jz),
        float(lb == _YI_MA[yb] or lb == _YI_MA[db]),
        1.0 if pre_luck else 0.0,
    ]


def rule_snapshot(pillars: tuple[int, int, int, int], ln_jz: int) -> dict[str, int]:
    """Gender-free 0/1 rule activations of the Liu Nian pillar against the natal chart."""
    m_jz, d_jz = pillars[_MONTH], pillars[_DAY]
    mb, db = m_jz % 12, d_jz % 12
    lb = ln_jz % 12
    gods = _TEN_GOD[d_jz % 10]
    ln_gods = (gods[ln_jz % 10], gods[BRANCH_MAIN_STEM[lb]])
    clash_day = _CLASH[lb][db]
    officer = int(any(g in _OFFICER for g in ln_gods))
    return {
        "bzr_spouse_palace_trigger": int(bool(clash_day or _COMBINE[lb][db])),
        "bzr_spouse_star_m": int(any(g in _WEALTH for g in ln_gods)),
        "bzr_spouse_star_f": officer,
        "bzr_spouse_palace_clash": clash_day,
        "bzr_officer_star": officer,
        "bzr_day_clash_or_fanyin": int(bool(
            clash_day or _FAN_YIN[ln_jz][d_jz] or _FAN_YIN[ln_jz][m_jz])),
        "bzr_clash_or_punish_day_month": int(bool(
            clash_day or _CLASH[lb][mb] or _PUNISH[lb][db] or _PUNISH[lb][mb])),
    }


class BaZiFeatures:
    def __init__(self, cache_path: str | None = None) -> None:
        # cache_path is accepted for provider symmetry; BaZi is cheap, memo only.
        self._natal: dict[tuple, list] = {}
        self._dates: dict[str, tuple[float, int]] = {}
        self._male: dict[object, bool] = {}

    # ------------------------------------------------------------------
    def _profile(self, subject: BirthRef) -> list:
        """[pillars, dm_is_strong, utc_jd, month_jz, luck_female, luck_male]; a luck
        entry is ``(direction, start_age_years)``, filled on first use per sex."""
        key = (subject.birth_utc_iso, subject.lon)
        prof = self._natal.get(key)
        if prof is None:
            n = natal_pillars(subject)
            prof = [tuple(int(p) for p in n.pillars), bool(n.dm_is_strong),
                    float(n.utc_jd), int(n.month_jz), None, None, n]
            if len(self._natal) >= _MEMO_MAX:
                self._natal.clear()
            self._natal[key] = prof
        return prof

    def _eval(self, eval_date: str) -> tuple[float, int]:
        ev = self._dates.get(eval_date)
        if ev is None:
            jd = date_to_jd(eval_date)
            ev = (jd, int(liu_nian_jz(jd)))
            if len(self._dates) >= _MEMO_MAX:
                self._dates.clear()
            self._dates[eval_date] = ev
        return ev

    def _is_male(self, gender: str | None) -> bool:
        male = self._male.get(gender)
        if male is None:
            if gender is None:
                raise ValueError("BaZi features need the item's gender (got None)")
            male = self._male[gender] = bool(is_male(gender))
        return male

    def _da_yun(self, prof: list, male: bool, gender: str, eval_jd: float) -> tuple[int, bool]:
        """(Da Yun JiaZi, pre_luck), LLD 2.4; direction and Qi Yun age come from
        ``eval.bazi.da_yun`` once per (birth, sex), the 10-year step is arithmetic."""
        luck = prof[5 if male else 4]
        if luck is None:
            d = da_yun(prof[6], gender, prof[2])
            luck = prof[5 if male else 4] = (1 if d.forward else -1, float(d.start_age_years))
        past = (eval_jd - prof[2]) / YEAR_DAYS - luck[1]
        if past < 0.0:
            return prof[3], True
        return (prof[3] + luck[0] * (int(past // 10) + 1)) % 60, False

    # ------------------------------------------------------------------
    def window_features(self, subject: BirthRef, eval_date: str, *,
                        domain_id: str | None, event_type: str | None = None,
                        gender: str | None = None) -> list[float]:
        male = self._is_male(gender)
        prof = self._profile(subject)
        eval_jd, ln_jz = self._eval(eval_date)
        dy_jz, pre = self._da_yun(prof, male, gender, eval_jd)
        return domain_features(prof[0], prof[1], dy_jz, ln_jz, pre, domain_id, male)

    def rule_activations(self, subject: BirthRef, eval_date: str) -> dict[str, int]:
        return rule_snapshot(self._profile(subject)[0], self._eval(eval_date)[1])

    def close(self) -> None:
        self._natal.clear()
        self._dates.clear()
