"""KP window features (26, window-varying, no static categoricals, no controls).

Houses groups per LLD 5.2. Routing uses only inputs (``domain_id`` and, optionally,
``event_type``); never labels. MD/AD are KP Vimshottari at 12:00 UTC of ``eval_date``.
"""

from __future__ import annotations

import json

from ..eval.astro_protocol import BirthRef
from ..eval.kp import STRONG_WEIGHT, kp_dasha_table, kp_natal
from ..eval.swe_utils import (
    SIDM_KRISHNAMURTI,
    TraditionCache,
    cache_key,
    nakshatra_lord,
    sky_longitudes,
)

FEATURE_VERSION = "kp-v1"
RULE_NAMES = ("kpr_md_ad_2_7_11", "kpr_md_ad_2_6_10_11", "kpr_md_ad_6_8_12")

FEATURE_NAMES: tuple[str, ...] = (
    "kp_md_sig_pos_count", "kp_ad_sig_pos_count",
    "kp_md_sig_pos_strong", "kp_ad_sig_pos_strong",
    "kp_md_sig_pos_weight", "kp_ad_sig_pos_weight",
    "kp_md_star_sig_pos_count", "kp_ad_star_sig_pos_count",
    "kp_md_sub_sig_pos_count", "kp_ad_sub_sig_pos_count",
    "kp_md_sig_neg_count", "kp_ad_sig_neg_count",
    "kp_md_sig_neg_weight", "kp_ad_sig_neg_weight",
    "kp_md_sub_sig_neg_count", "kp_ad_sub_sig_neg_count",
    "kp_both_md_ad_pos", "kp_both_md_ad_pos_strong",
    "kp_md_ad_net_score", "kp_md_or_ad_is_cusp_sublord",
    "kp_cusp_sub_pos_count", "kp_cusp_sub_neg_count",
    "kp_cusp_sub_promises_and_md_pos", "kp_cusp_sub_promises_and_ad_pos",
    "kp_tr_sun_in_md_ad_star", "kp_tr_jupiter_in_pos_significator_star",
)
_N = len(FEATURE_NAMES)
assert _N == 26

# domain -> (pos houses, neg houses, primary cusp)
_GROUPS: dict[str, tuple[tuple[int, ...], tuple[int, ...], int]] = {
    "relationship_7h": ((2, 7, 11), (1, 6, 10), 7),
    "career_10h": ((2, 6, 10, 11), (5, 8, 12), 10),
    "health_mortality_6h_8h": ((6, 8, 12), (1, 5, 11), 8),
    "finance_2h_11h": ((2, 6, 11), (5, 8, 12), 2),
    "family_home_4h_5h": ((4, 5, 11), (3, 12), 4),
    "legal_crisis_6h_12h": ((6, 8, 12), (9, 11), 6),
    "foreign_spiritual_9h_12h": ((3, 9, 12), (4, 11), 12),
}
_DEFAULT_GROUP = ((1, 10, 11), (6, 8, 12), 1)
_EVENT_OVERRIDES: dict[str, tuple[tuple[int, ...], tuple[int, ...], int]] = {
    "divorce_separation": ((1, 6, 10), (2, 7, 11), 7),
    "spouse_loss": ((1, 6, 10), (2, 7, 11), 7),
    "child_birth": ((2, 5, 11), (1, 4, 10), 5),
}
_RULE_SETS = (
    ("kpr_md_ad_2_7_11", frozenset((2, 7, 11))),
    ("kpr_md_ad_2_6_10_11", frozenset((2, 6, 10, 11))),
    ("kpr_md_ad_6_8_12", frozenset((6, 8, 12))),
)
_ZERO = [0.0] * _N

_Group = tuple[tuple[int, ...], tuple[int, ...], int]


def _group(domain_id: str | None, event_type: str | None) -> _Group:
    if event_type is not None and event_type in _EVENT_OVERRIDES:
        return _EVENT_OVERRIDES[event_type]
    if domain_id is None:
        return _DEFAULT_GROUP
    return _GROUPS.get(domain_id, _DEFAULT_GROUP)


class _Bundle:
    """Per-birth precomputed KP data (cheap per-window lookups)."""

    __slots__ = ("dasha", "w", "star", "sub", "cusp_sub", "stats", "sig_sets")

    def __init__(self, natal: dict) -> None:
        self.dasha = kp_dasha_table(natal)
        self.w: dict[str, dict[int, int]] = {
            g: {int(h): v for h, v in d.items()} for g, d in natal["significators"].items()
        }
        self.star = {g: v[1] for g, v in natal["planet_lords"].items()}
        self.sub = {g: v[2] for g, v in natal["planet_lords"].items()}
        self.cusp_sub = [v[2] for v in natal["cusp_lords"]]  # index 0 = cusp 1
        self.stats: dict[tuple, tuple] = {}
        self.sig_sets = {g: frozenset(d) for g, d in self.w.items()}

    def stat(self, planet: str, group: _Group) -> tuple[int, int, int, int, int]:
        """(pos_count, pos_strong, pos_weight, neg_count, neg_weight) of ``planet``."""
        key = (planet, group)
        s = self.stats.get(key)
        if s is None:
            w = self.w[planet]
            pc = ps = pw = nc = nw = 0
            for h in group[0]:
                v = w.get(h, 0)
                if v:
                    pc += 1
                    pw += v
                    if v >= STRONG_WEIGHT:
                        ps += 1
            for h in group[1]:
                v = w.get(h, 0)
                if v:
                    nc += 1
                    nw += v
            s = self.stats[key] = (pc, ps, pw, nc, nw)
        return s


_SKY: dict[str, tuple[str, str]] = {}


def _sky(eval_date: str) -> tuple[str, str]:
    """(nakshatra lord of transit Sun, of transit Jupiter), KP ayanamsha."""
    r = _SKY.get(eval_date)
    if r is None:
        lons = sky_longitudes(eval_date, SIDM_KRISHNAMURTI)
        r = (nakshatra_lord(lons["Sun"]), nakshatra_lord(lons["Jupiter"]))
        if len(_SKY) > 500_000:
            _SKY.clear()
        _SKY[eval_date] = r
    return r


class KPFeatures:
    def __init__(self, cache_path: str | None = None) -> None:
        self._cache = TraditionCache(cache_path)
        self._bundles: dict[tuple, _Bundle] = {}

    def _bundle(self, subject: BirthRef) -> _Bundle:
        k = (subject.birth_utc_iso, subject.lat, subject.lon)
        b = self._bundles.get(k)
        if b is None:
            ck = cache_key(FEATURE_VERSION, subject.birth_utc_iso,
                           float(subject.lat), float(subject.lon))
            payload = self._cache.get("kp_natal", ck)
            if payload is None:
                natal = kp_natal(subject)
                self._cache.put("kp_natal", ck, json.dumps(natal))
            else:
                natal = json.loads(payload)
            if len(self._bundles) > 50_000:
                self._bundles.clear()
            b = self._bundles[k] = _Bundle(natal)
        return b

    def window_features(
        self, subject: BirthRef, eval_date: str, *,
        domain_id: str | None, event_type: str | None = None,
    ) -> list[float]:
        b = self._bundle(subject)
        mdad = b.dasha.at_date(eval_date)
        if mdad is None:
            return list(_ZERO)
        md, ad = mdad
        grp = _group(domain_id, event_type)
        mpc, mps, mpw, mnc, mnw = b.stat(md, grp)
        apc, aps, apw, anc, anw = b.stat(ad, grp)
        ms, as_ = b.star[md], b.star[ad]
        msub, asub = b.sub[md], b.sub[ad]
        cusp_sub = b.cusp_sub[grp[2] - 1]
        csp, _, _, csn, _ = b.stat(cusp_sub, grp)
        promises = 1.0 if (csp >= 1 and csp >= csn) else 0.0
        sun_star, jup_star = _sky(eval_date)
        return [
            mpc, apc, mps, aps, mpw, apw,
            b.stat(ms, grp)[0], b.stat(as_, grp)[0],
            b.stat(msub, grp)[0], b.stat(asub, grp)[0],
            mnc, anc, mnw, anw,
            b.stat(msub, grp)[3], b.stat(asub, grp)[3],
            1.0 if (mpc and apc) else 0.0,
            1.0 if (mps and aps) else 0.0,
            (mpw + apw) - (mnw + anw),
            1.0 if (md == cusp_sub or ad == cusp_sub) else 0.0,
            csp, csn,
            promises if mpc else 0.0,
            promises if apc else 0.0,
            1.0 if (sun_star == md or sun_star == ad) else 0.0,
            1.0 if b.stat(jup_star, grp)[1] else 0.0,
        ]

    def rule_activations(self, subject: BirthRef, eval_date: str) -> dict[str, int]:
        b = self._bundle(subject)
        mdad = b.dasha.at_date(eval_date)
        if mdad is None:
            return {name: 0 for name in RULE_NAMES}
        md, ad = mdad
        ms, as_ = b.sig_sets[md], b.sig_sets[ad]
        return {name: int(bool(ms & hs) and bool(as_ & hs)) for name, hs in _RULE_SETS}

    def close(self) -> None:
        self._cache.close()
