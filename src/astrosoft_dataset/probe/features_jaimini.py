"""Jaimini window features (LLD 3.2): 28 numeric timing features, no controls.

The vector depends only on (subject, eval_date, domain_id); per-birth ``JaiminiNatal``
and per-(MD sign, AD sign, domain) vectors are memoised so a call is a date parse, a
bisect and a dict lookup. Out-of-table dates (before birth / past the table) give a
deterministic all-zero vector.
"""

from __future__ import annotations

import swisseph as swe

from ..eval.astro_protocol import BirthRef
from ..eval.jaimini import RASHI_DRISHTI, JaiminiNatal, natal_for_birth
from ..eval.swe_utils import NATURAL_BENEFICS, NATURAL_MALEFICS, house_from

FEATURE_VERSION = "jaimini-v1"
FEATURE_NAMES: tuple[str, ...] = (
    "j_md_from_lagna", "j_ad_from_lagna", "j_md_from_al", "j_ad_from_al",
    "j_md_from_ak", "j_ad_from_ak", "j_md_ad_dist", "j_md_aspects_ad",
    "j_md_is_target", "j_ad_is_target", "j_md_aspects_target", "j_ad_aspects_target",
    "j_md_has_target_lord", "j_ad_has_target_lord",
    "j_md_is_target_arudha", "j_ad_is_target_arudha",
    "j_md_aspects_target_arudha", "j_ad_aspects_target_arudha",
    "j_md_has_domain_karaka", "j_ad_has_domain_karaka",
    "j_md_aspects_domain_karaka", "j_ad_aspects_domain_karaka",
    "j_md_has_ak", "j_ad_has_ak",
    "j_md_benefic_count", "j_md_malefic_count", "j_ad_benefic_count", "j_ad_malefic_count",
)
RULE_NAMES = ("jr_marriage_ul_dk", "jr_career_a10_amk", "jr_health_gk_8h")
_N = len(FEATURE_NAMES)
_ZERO = tuple([0.0] * _N)
_ZERO_RULES = {k: 0 for k in RULE_NAMES}

# domain -> (karakas, arudha numbers, houses)
_SPECS: dict[str, tuple[tuple[str, ...], tuple[int, ...], tuple[int, ...]]] = {
    "relationship_7h": (("DK",), (12, 7), (7, 2)),
    "career_10h": (("AmK", "AK"), (10, 1), (10, 11)),
    "health_mortality_6h_8h": (("GK", "AK"), (8, 6), (8, 6, 1)),
    "finance_2h_11h": (("AmK", "AK"), (2, 11), (2, 11)),
    "family_home_4h_5h": (("PK", "MK"), (4, 5), (4, 5)),
    "legal_crisis_6h_12h": (("GK",), (6, 12), (6, 12, 8)),
    "foreign_spiritual_9h_12h": (("AK", "BK"), (9, 12), (9, 12)),
}
_GENERAL = (("AK",), (1,), (1,))


class _BirthState:
    __slots__ = ("natal", "vec", "rules", "ctx")

    def __init__(self, natal: JaiminiNatal) -> None:
        self.natal = natal
        self.vec: dict[tuple[str | None, int], tuple[float, ...]] = {}
        self.rules: dict[int, dict[str, int]] = {}
        self.ctx: dict[str | None, tuple] = {}


def _hits(s: int, targets: frozenset[int]) -> tuple[int, int]:
    """(sign is a target, sign rashi-aspects a target) as 0/1."""
    return (1 if s in targets else 0), (1 if RASHI_DRISHTI[s] & targets else 0)


def _compute(st: _BirthState, domain_id: str | None, md: int, ad: int) -> tuple[float, ...]:
    n = st.natal
    ctx = st.ctx.get(domain_id)
    if ctx is None:
        kar, aru, hou = _SPECS[domain_id] if domain_id is not None else _GENERAL
        tsigns = frozenset((n.lagna_idx + h - 1) % 12 for h in hou)
        lord_signs = frozenset(n.planet_signs[n.lords[s]] for s in tsigns)
        tar = frozenset(n.arudhas[a - 1] for a in aru)
        ksigns = frozenset(n.karaka_sign[k] for k in kar)
        ctx = (tsigns, lord_signs, tar, ksigns)
        st.ctx[domain_id] = ctx
    tsigns, lord_signs, tar, ksigns = ctx
    al, ak = n.arudhas[0], n.karaka_sign["AK"]
    ps = n.planet_signs
    out: list[float] = [
        house_from(md, n.lagna_idx), house_from(ad, n.lagna_idx),
        house_from(md, al), house_from(ad, al),
        house_from(md, ak), house_from(ad, ak),
        (ad - md) % 12 + 1, 1 if ad in RASHI_DRISHTI[md] else 0,
    ]
    cols: list[list[float]] = [[], [], [], [], [], []]
    for s in (md, ad):
        is_t, asp_t = _hits(s, tsigns)
        cols[0].append(is_t)
        cols[1].append(asp_t)
        cols[2].append(1 if s in lord_signs else 0)
        a_is, a_asp = _hits(s, tar)
        cols[3].append(a_is)
        cols[4].append(a_asp)
    # interleave in the LLD order: md_is, ad_is, md_asp, ad_asp, md_lord, ad_lord
    out += [cols[0][0], cols[0][1], cols[1][0], cols[1][1], cols[2][0], cols[2][1]]
    out += [cols[3][0], cols[3][1], cols[4][0], cols[4][1]]
    k_is = [_hits(s, ksigns) for s in (md, ad)]
    out += [k_is[0][0], k_is[1][0], k_is[0][1], k_is[1][1],
            1 if md == ak else 0, 1 if ad == ak else 0]
    for s in (md, ad):
        d = RASHI_DRISHTI[s]
        ben = mal = 0
        for g, p in ps.items():
            if p == s or p in d:
                if g in NATURAL_BENEFICS:
                    ben += 1
                elif g in NATURAL_MALEFICS:
                    mal += 1
        out += [ben, mal]
    return tuple(float(x) for x in out)


def _rules(st: _BirthState, md: int, ad: int) -> dict[str, int]:
    n = st.natal
    pairs = (
        (n.arudhas[11], n.karaka_sign["DK"]),
        (n.arudhas[9], n.karaka_sign["AmK"]),
        (n.karaka_sign["GK"], (n.lagna_idx + 7) % 12),
    )
    res = {}
    for name, targets in zip(RULE_NAMES, pairs):
        tset = frozenset(targets)
        res[name] = int(any(s in tset or RASHI_DRISHTI[s] & tset for s in (md, ad)))
    return res


class JaiminiFeatures:
    def __init__(self, cache_path: str | None = None) -> None:
        self._births: dict[tuple[str, float, float], _BirthState] = {}

    def _state(self, subject: BirthRef) -> _BirthState:
        key = (subject.birth_utc_iso, float(subject.lat), float(subject.lon))
        st = self._births.get(key)
        if st is None:
            st = self._births[key] = _BirthState(natal_for_birth(subject))
        return st

    @staticmethod
    def _jd(eval_date: str) -> float:
        return swe.julday(int(eval_date[:4]), int(eval_date[5:7]), int(eval_date[8:10]), 12.0)

    def window_features(
        self, subject: BirthRef, eval_date: str, *,
        domain_id: str | None, event_type: str | None = None,
    ) -> list[float]:
        if domain_id is not None and domain_id not in _SPECS:
            raise ValueError(f"unknown domain_id: {domain_id!r}")
        st = self._state(subject)
        pair = st.natal.dasha.at_jd(self._jd(eval_date))
        if pair is None:
            return list(_ZERO)
        key = (domain_id, pair[0] * 12 + pair[1])
        vec = st.vec.get(key)
        if vec is None:
            vec = st.vec[key] = _compute(st, domain_id, pair[0], pair[1])
        return list(vec)

    def rule_activations(self, subject: BirthRef, eval_date: str) -> dict[str, int]:
        st = self._state(subject)
        pair = st.natal.dasha.at_jd(self._jd(eval_date))
        if pair is None:
            return dict(_ZERO_RULES)
        k = pair[0] * 12 + pair[1]
        res = st.rules.get(k)
        if res is None:
            res = st.rules[k] = _rules(st, *pair)
        return dict(res)

    def close(self) -> None:
        self._births.clear()
