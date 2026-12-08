"""Tajika / Varshaphal window features (LLD 4.2): 26 numeric features, no controls.

Houses are whole-sign from the Varsha Lagna (1..12). The "target" house is
``DOMAIN_PRIMARY_BHAVA[domain]`` counted from the Varsha Lagna and the target lord is
the lord of that sign (``domain_id=None`` -> house 1 and the Punya saham). Saham by
domain: relationship -> Vivaha, career -> Karma, health_mortality -> Mrityu,
legal_crisis -> Roga, all others -> Punya.

Rule activation of a saham (``vr_vivaha_saham`` / ``vr_karma_saham``): the saham lord
forms an Ithasala (any polarity) with the Varsha Lagna lord or the Varshesha, or the
Muntha sign equals the saham sign.
"""

from __future__ import annotations

import json
import sqlite3

from ..eval.astro_protocol import GRAHAS, BirthRef
from ..eval.domains import DOMAIN_PRIMARY_BHAVA
from ..eval.swe_utils import (
    NATURAL_BENEFICS,
    NATURAL_MALEFICS,
    SIGN_LORD_BY_IDX,
    TraditionCache,
    cache_key,
    completed_years,
    house_from,
    sign_idx,
)
from ..eval.varshaphal import cast_varsha_chart, dignity_ord, tajika_relation

FEATURE_VERSION = "varshaphal-v1"
FEATURE_NAMES: tuple[str, ...] = (
    "v_lagna_from_natal", "v_lagna_lord_house", "v_lagna_lord_dignity", "v_muntha_house",
    "v_muntha_in_dusthana", "v_muntha_lord_house", "v_muntha_lord_dignity",
    "v_varshesha_house", "v_varshesha_dignity", "v_varshesha_in_dusthana",
    "v_target_lord_house", "v_target_lord_dignity", "v_target_lord_in_dusthana",
    "v_muntha_in_target", "v_target_benefic_count", "v_target_malefic_count",
    "v_ithasala_lagna_target", "v_easarapha_lagna_target",
    "v_ithasala_muntha_target", "v_ithasala_varshesha_target",
    "v_varshesha_rules_or_in_target", "v_muntha_lord_in_target",
    "v_saham_house", "v_saham_lord_house", "v_saham_lord_dignity", "v_ithasala_lagna_saham",
)
RULE_NAMES = (
    "vr_muntha_dusthana", "vr_ithasala_lagna_7l", "vr_ithasala_lagna_10l",
    "vr_vivaha_saham", "vr_karma_saham",
)
_DUSTHANA = (6, 8, 12)
_TABLE = "varshaphal_charts"
_MEMO_MAX = 20_000
_DOMAIN_SAHAM = {
    "relationship_7h": "Vivaha", "career_10h": "Karma",
    "health_mortality_6h_8h": "Mrityu", "legal_crisis_6h_12h": "Roga",
}


def _ith(chart: dict, a: str, b: str) -> int:
    kind, pol = tajika_relation(chart, a, b)
    return pol if kind == "ithasala" else 0


class VarshaphalFeatures:
    def __init__(self, cache_path: str | None = None) -> None:
        self._cache = TraditionCache(cache_path)
        self._memo: dict[tuple, dict] = {}

    # ------------------------------------------------------------------
    def _chart(self, subject: BirthRef, eval_date: str) -> dict:
        years = completed_years(subject.birth_date, eval_date)
        mk = (subject.birth_utc_iso, float(subject.lat), float(subject.lon), years)
        chart = self._memo.get(mk)
        if chart is not None:
            return chart
        key = cache_key(FEATURE_VERSION, subject.birth_utc_iso, float(subject.lat),
                        float(subject.lon), years)
        payload = None
        try:
            payload = self._cache.get(_TABLE, key)
        except sqlite3.Error:
            pass
        if payload is not None:
            chart = json.loads(payload)
        else:
            chart = cast_varsha_chart(subject, years)
            try:
                self._cache.put(_TABLE, key, json.dumps(chart))
            except sqlite3.Error:  # another process holds the key / lock; harmless
                pass
        if len(self._memo) >= _MEMO_MAX:
            self._memo.clear()
        self._memo[mk] = chart
        return chart

    # ------------------------------------------------------------------
    def window_features(self, subject: BirthRef, eval_date: str, *,
                        domain_id: str | None, event_type: str | None = None) -> list[float]:
        c = self._chart(subject, eval_date)
        house, sign = c["house"], c["sign"]
        lagna_idx = c["lagna_idx"]
        t_house = DOMAIN_PRIMARY_BHAVA[domain_id] if domain_id is not None else 1
        t_sign = (lagna_idx + t_house - 1) % 12
        t_lord = SIGN_LORD_BY_IDX[t_sign]
        l_lord = SIGN_LORD_BY_IDX[lagna_idx]
        m_lord, m_house = c["muntha_lord"], c["muntha_house"]
        vesh = c["varshesha"]
        saham_name = _DOMAIN_SAHAM.get(domain_id, "Punya")
        s_sign = sign_idx(c["sahams"][saham_name])
        s_lord = SIGN_LORD_BY_IDX[s_sign]
        ben = mal = 0
        for g in GRAHAS:
            if house[g] == t_house:
                if g in NATURAL_BENEFICS:
                    ben += 1
                elif g in NATURAL_MALEFICS:
                    mal += 1
        kind_lt, _ = tajika_relation(c, l_lord, t_lord)
        vals = (
            house_from(lagna_idx, c["natal_lagna_idx"]), house[l_lord],
            dignity_ord(l_lord, sign[l_lord]), m_house, m_house in _DUSTHANA,
            house[m_lord], dignity_ord(m_lord, sign[m_lord]),
            house[vesh], dignity_ord(vesh, sign[vesh]), house[vesh] in _DUSTHANA,
            house[t_lord], dignity_ord(t_lord, sign[t_lord]), house[t_lord] in _DUSTHANA,
            m_house == t_house, ben, mal,
            _ith(c, l_lord, t_lord), kind_lt == "easarapha",
            _ith(c, m_lord, t_lord), _ith(c, vesh, t_lord),
            vesh == t_lord or house[vesh] == t_house, house[m_lord] == t_house,
            house_from(s_sign, lagna_idx), house[s_lord], dignity_ord(s_lord, sign[s_lord]),
            _ith(c, l_lord, s_lord),
        )
        return [float(v) for v in vals]

    def rule_activations(self, subject: BirthRef, eval_date: str) -> dict[str, int]:
        c = self._chart(subject, eval_date)
        lagna_idx = c["lagna_idx"]
        l_lord = SIGN_LORD_BY_IDX[lagna_idx]
        out = {"vr_muntha_dusthana": int(c["muntha_house"] in _DUSTHANA)}
        for name, h in (("vr_ithasala_lagna_7l", 7), ("vr_ithasala_lagna_10l", 10)):
            lord = SIGN_LORD_BY_IDX[(lagna_idx + h - 1) % 12]
            out[name] = int(_ith(c, l_lord, lord) == 1)
        for name, saham in (("vr_vivaha_saham", "Vivaha"), ("vr_karma_saham", "Karma")):
            s_sign = sign_idx(c["sahams"][saham])
            s_lord = SIGN_LORD_BY_IDX[s_sign]
            active = (c["muntha_sign"] == s_sign
                      or tajika_relation(c, s_lord, l_lord)[0] == "ithasala"
                      or tajika_relation(c, s_lord, c["varshesha"])[0] == "ithasala")
            out[name] = int(active)
        return out

    def close(self) -> None:
        self._cache.close()
