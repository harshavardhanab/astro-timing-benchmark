"""Modern Western timing window features and rule activations (LLD 3.2 and 5).

Thirty window-varying ``w_`` features per (subject, eval date, domain). All values come
from the shared :func:`eval_context`, so the 7 domain calls for one row reuse one
computation. Conventions:

* Continuous "min orb" features are the smallest orb in degrees to the listed angles.
* Count features count (transit or directed point, target) pairs within the orb.
* Transit hits use ``<= 3`` deg, progressed-to-natal and solar-arc hits use ``<= 1.5`` deg.
  Solar-arc hits use hard aspects only; progressions use hard and soft.
* "Station" features test conjunction (0 deg) within 3 deg of a target.
* Solar-return houses are whole-sign from the SR Ascendant sign.
"""

from __future__ import annotations

import math

from ..eval.astro_protocol import BirthRef
from ..eval.domains import DOMAINS
from ..eval.swe_utils import house_from, sign_idx
from ..eval.tropical_utils import (
    HARD_ASPECTS,
    SOFT_ASPECTS,
    WESTERN_10,
    angdist,
    min_aspect_orb,
)
from ..eval.western_modern import domain_targets, eval_context

FEATURE_VERSION = "western-modern-v1"
FEATURE_NAMES: tuple[str, ...] = (
    "w_tr_saturn_hard_min_orb_target", "w_tr_uranus_hard_min_orb_target",
    "w_tr_neptune_hard_min_orb_target", "w_tr_pluto_hard_min_orb_target",
    "w_tr_outer_hard_hit_count_target", "w_tr_outer_hard_hit_angles",
    "w_tr_outer_soft_hit_count_target", "w_tr_jupiter_conj_or_trine_target",
    "w_tr_saturn_hard_sun_moon", "w_tr_outer_station_hit",
    "w_prog_sun_hard_orb_target", "w_prog_moon_hard_orb_target",
    "w_prog_sun_hit_target", "w_prog_moon_hit_target", "w_prog_angle_hit_natal",
    "w_prog_personal_hard_count", "w_prog_lunation_cos", "w_prog_lunation_sin",
    "w_sa_min_hard_orb_target", "w_sa_hard_hit_target_count", "w_sa_hard_hit_angles_count",
    "w_sa_malefic_hit_target", "w_sa_benefic_hit_target", "w_sa_target_hits_angle",
    "w_sr_asc_from_natal", "w_sr_sun_house", "w_sr_moon_house",
    "w_sr_angle_on_natal_angle", "w_sr_outer_angular_count", "w_sr_benefic_angular_count",
)
RULE_NAMES: tuple[str, ...] = (
    "wm_saturn_hard_target_health", "wm_outer_hard_7h_marriage",
    "wm_jupiter_soft_career", "wm_sr_angle_on_natal",
) + tuple(f"wm_prog_sun_moon_hit__{d}" for d in DOMAINS) \
  + tuple(f"wm_sa_hard_target__{d}" for d in DOMAINS)

OUTER: tuple[str, ...] = ("Saturn", "Uranus", "Neptune", "Pluto")
PROG_PERSONAL: tuple[str, ...] = ("Sun", "Moon", "Mercury", "Venus", "Mars")
SA_POINTS: tuple[str, ...] = ("Sun", "Moon", "Mars", "Saturn", "Uranus", "Pluto", "Asc", "MC")
SA_MALEFIC: tuple[str, ...] = ("Mars", "Saturn", "Uranus", "Pluto")
SA_BENEFIC: tuple[str, ...] = ("Venus", "Jupiter")
SR_ANGULAR: frozenset[int] = frozenset({1, 4, 7, 10})
ALL_ASPECTS: tuple[float, ...] = HARD_ASPECTS + SOFT_ASPECTS
JUPITER_ANGLES: tuple[float, ...] = (0.0, 60.0, 120.0)


def _hit(lon_a: float, lon_b: float, angles: tuple[float, ...], orb: float) -> bool:
    return min_aspect_orb(lon_a, lon_b, angles) <= orb


def _sr_angle_conj(c: dict) -> bool:
    """SR Asc or MC within 5 deg (conjunction) of natal Asc or MC."""
    pts, sr = c["pts"], c["sr"]
    return any(angdist(a, b) <= 5.0
               for a in (sr["asc"], sr["mc"]) for b in (pts["Asc"], pts["MC"]))


def _prog_hit(c: dict, targets: tuple[str, ...], body: str) -> bool:
    """Progressed ``body`` within 1.5 deg (hard or soft) of any target."""
    lon = c["prog"][body]
    return any(_hit(lon, c["pts"][t], ALL_ASPECTS, 1.5) for t in targets)


def _sa_hits(c: dict, targets: tuple[str, ...], directed: tuple[str, ...]) -> int:
    """Directed points within 1.5 deg (hard) of targets, counted over (point, target) pairs."""
    dr = c["dir"]
    return sum(1 for p in directed for t in targets
               if _hit(dr[p], c["pts"][t], HARD_ASPECTS, 1.5))


class WesternFeatures:
    """Stateless feature extractor. ``cache_path`` is accepted for interface parity and
    ignored: the western context is memoised in-process (``lru_cache``), no sqlite."""

    def __init__(self, cache_path: str | None = None) -> None:
        del cache_path

    def window_features(self, subject: BirthRef, eval_date: str, *,
                        domain_id: str | None, event_type: str | None = None) -> list[float]:
        """The 30 ``FEATURE_NAMES`` values (finite floats) for this window and domain."""
        c = eval_context(subject, eval_date)
        pts, tr, spd = c["pts"], c["tr_lon"], c["tr_spd"]
        prog, dr, sr = c["prog"], c["dir"], c["sr"]
        targets = domain_targets(domain_id)
        tl = [pts[t] for t in targets]
        asc, mc = pts["Asc"], pts["MC"]
        natal_planets = [pts[b] for b in WESTERN_10]
        sr_asc_sign = sign_idx(sr["asc"])

        def sr_house(body: str) -> int:
            return house_from(sign_idx(sr["lon"][body]), sr_asc_sign)

        v = {
            **{f"w_tr_{p.lower()}_hard_min_orb_target": min(
                min_aspect_orb(tr[p], x, HARD_ASPECTS) for x in tl) for p in OUTER},
            "w_tr_outer_hard_hit_count_target": sum(
                _hit(tr[p], x, HARD_ASPECTS, 3.0) for p in OUTER for x in tl),
            "w_tr_outer_hard_hit_angles": sum(
                _hit(tr[p], x, HARD_ASPECTS, 3.0) for p in OUTER for x in (asc, mc)),
            "w_tr_outer_soft_hit_count_target": sum(
                _hit(tr[p], x, SOFT_ASPECTS, 3.0) for p in OUTER for x in tl),
            "w_tr_jupiter_conj_or_trine_target": any(
                _hit(tr["Jupiter"], x, JUPITER_ANGLES, 3.0) for x in tl),
            "w_tr_saturn_hard_sun_moon": any(
                _hit(tr["Saturn"], pts[b], HARD_ASPECTS, 3.0) for b in ("Sun", "Moon")),
            "w_tr_outer_station_hit": any(
                _hit(tr[p], x, (0.0,), 3.0) and abs(spd[p]) < 0.02 for p in OUTER for x in tl),
            "w_prog_sun_hard_orb_target": min(
                min_aspect_orb(prog["Sun"], x, HARD_ASPECTS) for x in tl),
            "w_prog_moon_hard_orb_target": min(
                min_aspect_orb(prog["Moon"], x, HARD_ASPECTS) for x in tl),
            "w_prog_sun_hit_target": _prog_hit(c, targets, "Sun"),
            "w_prog_moon_hit_target": _prog_hit(c, targets, "Moon"),
            "w_prog_angle_hit_natal": any(
                _hit(prog[a], n, ALL_ASPECTS, 1.5) for a in ("Asc", "MC") for n in natal_planets),
            "w_prog_personal_hard_count": sum(
                _hit(prog[p], x, HARD_ASPECTS, 1.5) for p in PROG_PERSONAL for x in tl),
            "w_prog_lunation_cos": math.cos(math.radians((prog["Moon"] - prog["Sun"]) % 360.0)),
            "w_prog_lunation_sin": math.sin(math.radians((prog["Moon"] - prog["Sun"]) % 360.0)),
            "w_sa_min_hard_orb_target": min(
                min_aspect_orb(dr[p], x, HARD_ASPECTS) for p in SA_POINTS for x in tl),
            "w_sa_hard_hit_target_count": _sa_hits(c, targets, SA_POINTS),
            "w_sa_hard_hit_angles_count": sum(
                _hit(dr[p], x, HARD_ASPECTS, 1.5) for p in SA_POINTS for x in (asc, mc)),
            "w_sa_malefic_hit_target": _sa_hits(c, targets, SA_MALEFIC) > 0,
            "w_sa_benefic_hit_target": _sa_hits(c, targets, SA_BENEFIC) > 0,
            "w_sa_target_hits_angle": any(
                _hit(dr[t], x, HARD_ASPECTS, 1.5) for t in targets for x in (asc, mc)),
            "w_sr_asc_from_natal": house_from(sr_asc_sign, sign_idx(asc)),
            "w_sr_sun_house": sr_house("Sun"),
            "w_sr_moon_house": sr_house("Moon"),
            "w_sr_angle_on_natal_angle": _sr_angle_conj(c),
            "w_sr_outer_angular_count": sum(
                sr_house(p) in SR_ANGULAR for p in ("Saturn", "Uranus", "Pluto")),
            "w_sr_benefic_angular_count": sum(
                sr_house(p) in SR_ANGULAR for p in ("Venus", "Jupiter")),
        }
        return [float(v[name]) for name in FEATURE_NAMES]

    def rule_activations(self, subject: BirthRef, eval_date: str) -> dict[str, int]:
        """LLD section 5 rule flags, keys exactly ``RULE_NAMES`` with 0/1 values."""
        c = eval_context(subject, eval_date)
        pts, tr = c["pts"], c["tr_lon"]
        out: dict[str, int] = {
            "wm_saturn_hard_target_health": int(any(
                _hit(tr["Saturn"], pts[b], HARD_ASPECTS, 3.0) for b in ("Sun", "Moon", "Asc"))),
            "wm_outer_hard_7h_marriage": int(any(
                _hit(tr[p], pts[b], HARD_ASPECTS, 3.0) for p in OUTER for b in ("Venus", "Desc"))),
            "wm_jupiter_soft_career": int(any(
                _hit(tr["Jupiter"], pts[b], JUPITER_ANGLES, 3.0) for b in ("MC", "Sun"))),
            "wm_sr_angle_on_natal": int(_sr_angle_conj(c)),
        }
        for d in DOMAINS:
            targets = domain_targets(d)
            out[f"wm_prog_sun_moon_hit__{d}"] = int(
                _prog_hit(c, targets, "Sun") or _prog_hit(c, targets, "Moon"))
        for d in DOMAINS:
            out[f"wm_sa_hard_target__{d}"] = int(_sa_hits(c, domain_targets(d), SA_POINTS) > 0)
        return out

    def close(self) -> None:
        """No resources to release; kept for the probe runner interface."""
