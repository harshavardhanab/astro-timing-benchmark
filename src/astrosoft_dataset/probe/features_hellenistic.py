"""Hellenistic time-lord window features (LLD W2 section 4.2): 26 features, no controls.

Houses are tropical whole-sign from the natal Ascendant sign. The target houses are
``DOMAIN_BHAVAS[domain]`` (``domain_id=None`` -> house 1). Profections use the completed
years of age; Zodiacal Releasing uses the elapsed days from birth, with the Lots of
Fortune (``zrf``) and Spirit (``zrs``) as the releasing origin. Nothing is cached in
sqlite: natal and sky data are memoised upstream in ``tropical_utils``.
"""

from __future__ import annotations

from ..eval.astro_protocol import BirthRef
from ..eval.domains import DOMAIN_BHAVAS, DOMAIN_PRIMARY_BHAVA, DOMAINS
from ..eval.hellenistic import (
    dignity,
    elapsed_days,
    is_peak,
    lord_of_year,
    lots,
    out_of_sect_malefic,
    profection,
    releasing_state,
    sect_role,
)
from ..eval.swe_utils import SIGN_LORD_BY_IDX, completed_years, house_from, sign_idx
from ..eval.tropical_utils import tropical_natal, tropical_sky

FEATURE_VERSION = "hellenistic-v1"
FEATURE_NAMES: tuple[str, ...] = (
    "h_prof_house", "h_prof_is_target", "h_prof_in_dusthana",
    "h_loy_natal_house", "h_loy_rules_or_in_target", "h_loy_dignity", "h_loy_sect_role",
    "h_tr_loy_on_natal_loy_or_prof", "h_tr_saturn_on_prof_or_loy",
    "h_tr_jupiter_on_prof_or_loy",
    "h_zrf_l1_from_lot", "h_zrf_l2_from_lot", "h_zrf_l1_peak", "h_zrf_l2_peak",
    "h_zrf_lb_active", "h_zrf_l1_or_l2_target", "h_zrf_l2_malefic_count",
    "h_zrf_l2_benefic_count",
    "h_zrs_l1_from_lot", "h_zrs_l2_from_lot", "h_zrs_l1_peak", "h_zrs_l2_peak",
    "h_zrs_lb_active", "h_zrs_l1_or_l2_target", "h_zrs_l2_malefic_count",
    "h_zrs_l2_benefic_count",
)
RULE_NAMES: tuple[str, ...] = tuple(f"hl_prof_target_house__{d}" for d in DOMAINS) + (
    "hl_zrs_peak_career", "hl_zrf_peak_health", "hl_zrf_lb",
)
_DUSTHANA = (6, 8, 12)
_ASPECT_OFFSETS = frozenset({0, 3, 6, 9})  # whole-sign conjunction, square, opposition
_ZR_MALEFICS = ("Mars", "Saturn")
_ZR_BENEFICS = ("Venus", "Jupiter")


def _aspects(sign: int, ref_sign: int) -> bool:
    return (sign - ref_sign) % 12 in _ASPECT_OFFSETS


def _pair_count(lon: dict[str, float], planets: tuple[str, ...], sign: int) -> int:
    """Planets whose natal sign is ``sign`` or the sign opposite it."""
    pair = (sign, (sign + 6) % 12)
    return sum(1 for p in planets if sign_idx(lon[p]) in pair)


class HellenisticFeatures:
    def __init__(self, cache_path: str | None = None) -> None:
        """``cache_path`` is accepted for interface parity and ignored (no sqlite)."""

    def close(self) -> None:
        """No resources to release; kept for the probe runner's interface."""

    # ------------------------------------------------------------------
    def _core(self, subject: BirthRef, eval_date: str) -> dict:
        natal = tropical_natal(subject)
        lon, is_day = natal["lon"], natal["is_day"]
        asc = sign_idx(natal["asc"])
        prof_house, prof_sign = profection(asc, completed_years(subject.birth_date, eval_date))
        loy = lord_of_year(prof_sign)
        loy_sign = sign_idx(lon[loy])
        sky = tropical_sky(eval_date)
        tr = {p: sign_idx(sky[p]) for p in (loy, "Saturn", "Jupiter")}
        hits = {
            p: int(_aspects(tr[p], loy_sign) or _aspects(tr[p], prof_sign))
            for p in tr
        }
        days = elapsed_days(natal, eval_date)
        lot_lons = lots(natal)
        zr = {}
        for key, name in (("zrf", "Fortune"), ("zrs", "Spirit")):
            lot_sign = sign_idx(lot_lons[name])
            zr[key] = (lot_sign, *releasing_state(lot_sign, days))
        return {
            "lon": lon, "is_day": is_day, "asc": asc, "prof_house": prof_house,
            "prof_sign": prof_sign, "loy": loy, "loy_sign": loy_sign,
            "tr_loy": hits[loy], "tr_saturn": hits["Saturn"], "tr_jupiter": hits["Jupiter"],
            "zr": zr,
        }

    def _zr_features(self, prefix: str, zr: tuple, c: dict, t_signs: set[int]) -> dict:
        lot_sign, l1, l2, lb = zr
        lon = c["lon"]
        return {
            f"{prefix}_l1_from_lot": house_from(l1, lot_sign),
            f"{prefix}_l2_from_lot": house_from(l2, lot_sign),
            f"{prefix}_l1_peak": int(is_peak(lot_sign, l1)),
            f"{prefix}_l2_peak": int(is_peak(lot_sign, l2)),
            f"{prefix}_lb_active": int(lb),
            f"{prefix}_l1_or_l2_target": int(l1 in t_signs or l2 in t_signs),
            f"{prefix}_l2_malefic_count": _pair_count(lon, _ZR_MALEFICS, l2),
            f"{prefix}_l2_benefic_count": _pair_count(lon, _ZR_BENEFICS, l2),
        }

    # ------------------------------------------------------------------
    def window_features(self, subject: BirthRef, eval_date: str, *,
                        domain_id: str | None, event_type: str | None = None) -> list[float]:
        c = self._core(subject, eval_date)
        targets = DOMAIN_BHAVAS[domain_id] if domain_id is not None else (1,)
        t_signs = {(c["asc"] + h - 1) % 12 for h in targets}
        loy, loy_sign, prof_house = c["loy"], c["loy_sign"], c["prof_house"]
        rules_target = any(SIGN_LORD_BY_IDX[s] == loy and s in t_signs for s in range(12))
        out = {
            "h_prof_house": prof_house,
            "h_prof_is_target": int(prof_house in targets),
            "h_prof_in_dusthana": int(prof_house in _DUSTHANA),
            "h_loy_natal_house": house_from(loy_sign, c["asc"]),
            "h_loy_rules_or_in_target": int(rules_target or loy_sign in t_signs),
            "h_loy_dignity": dignity(loy, loy_sign),
            "h_loy_sect_role": sect_role(loy, c["is_day"]),
            "h_tr_loy_on_natal_loy_or_prof": c["tr_loy"],
            "h_tr_saturn_on_prof_or_loy": c["tr_saturn"],
            "h_tr_jupiter_on_prof_or_loy": c["tr_jupiter"],
        }
        out.update(self._zr_features("h_zrf", c["zr"]["zrf"], c, t_signs))
        out.update(self._zr_features("h_zrs", c["zr"]["zrs"], c, t_signs))
        return [float(out[n]) for n in FEATURE_NAMES]

    def rule_activations(self, subject: BirthRef, eval_date: str) -> dict[str, int]:
        c = self._core(subject, eval_date)
        out = {
            f"hl_prof_target_house__{d}": int(c["prof_house"] == DOMAIN_PRIMARY_BHAVA[d])
            for d in DOMAINS
        }
        f_lot, f_l1, f_l2, f_lb = c["zr"]["zrf"]
        s_lot, s_l1, s_l2, s_lb = c["zr"]["zrs"]
        out["hl_zrs_peak_career"] = int(is_peak(s_lot, s_l1) and is_peak(s_lot, s_l2))
        malefic_sign = sign_idx(c["lon"][out_of_sect_malefic(c["is_day"])])
        out["hl_zrf_peak_health"] = int(is_peak(f_lot, f_l2) and malefic_sign == f_l2)
        out["hl_zrf_lb"] = int(bool(f_lb) or bool(s_lb))
        return out
