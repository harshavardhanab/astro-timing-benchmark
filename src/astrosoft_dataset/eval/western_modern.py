"""Modern Western (tropical) timing math for Track W1 (LLD section 3.1).

Pure functions over ``tropical_utils`` and ``swe_utils``; no sidereal calls. Everything
that depends only on (birth, eval date) is computed once in :func:`eval_context` and
shared by every feature and rule. Choices where the LLD is open:

* The evaluation instant is 12:00 UTC of ``eval_date``; ``age_years = (eval_jd - birth_jd)
  / 365.2425`` and ``prog_jd = birth_jd + age_years`` (day-for-a-year).
* Progressed Asc/MC come from ``tropical_angles(prog_jd, lat, lon)`` (true progressed
  houses, not the Naibod approximation).
* Solar arc ``= (prog_sun - natal_sun) % 360``; every natal point (planets, Asc, MC, Desc,
  IC) is directed by that arc.
* Solar-return houses are whole-sign, counted from the SR Ascendant sign.
"""

from __future__ import annotations

from functools import lru_cache

from .astro_protocol import BirthRef
from .swe_utils import YEAR_DAYS, completed_years, date_to_jd
from .tropical_utils import (
    PERSONAL,
    WESTERN_10,
    angdist,
    tropical_angles,
    tropical_natal,
    tropical_positions,
    tropical_sky,
    tropical_sky_speed,
    tropical_solar_return_jd,
)

DEFAULT_TARGETS: tuple[str, ...] = ("Sun", "Moon", "Asc", "MC")
DOMAIN_TARGETS: dict[str, tuple[str, ...]] = {
    "relationship_7h": ("Venus", "Moon", "Desc", "Sun"),
    "career_10h": ("MC", "Sun", "Saturn", "Jupiter"),
    "health_mortality_6h_8h": ("Sun", "Moon", "Asc", "Mars"),
    "finance_2h_11h": ("Venus", "Jupiter", "Sun", "MC"),
    "family_home_4h_5h": ("Moon", "IC", "Venus", "Sun"),
    "legal_crisis_6h_12h": ("Mars", "Saturn", "Asc", "Sun"),
    "foreign_spiritual_9h_12h": ("Jupiter", "Moon", "Sun", "MC"),
}


def domain_targets(domain_id: str | None) -> tuple[str, ...]:
    """Natal target points for a domain; ``None`` gives the default Task A1 / C targets."""
    return DEFAULT_TARGETS if domain_id is None else DOMAIN_TARGETS[domain_id]


def natal_points(natal: dict) -> dict[str, float]:
    """10 natal bodies plus Asc, MC, Desc and IC (tropical longitudes, deg)."""
    pts = {b: natal["lon"][b] for b in WESTERN_10}
    asc, mc = natal["asc"], natal["mc"]
    pts.update(Asc=asc, MC=mc, Desc=(asc + 180.0) % 360.0, IC=(mc + 180.0) % 360.0)
    return pts


@lru_cache(maxsize=300_000)
def solar_return_chart(birth_utc_iso: str, lat: float, lon: float, years: int) -> dict:
    """Tropical solar return chart for the ``years``-th birthday at the birth location.

    Returns ``{"jd", "asc", "mc", "lon": {body: deg}}``. This is the expensive part of the
    western context, so it is memoised on ``(birth_utc_iso, lat, lon, completed_years)``.
    """
    natal = tropical_natal(BirthRef("", birth_utc_iso, lat, lon))
    sr_jd = tropical_solar_return_jd(natal["jd"], natal["lon"]["Sun"], years)
    pos = tropical_positions(sr_jd, WESTERN_10)
    asc, mc = tropical_angles(sr_jd, lat, lon)
    return {"jd": sr_jd, "asc": asc, "mc": mc, "lon": {b: pos[b][0] for b in WESTERN_10}}


@lru_cache(maxsize=20_000)
def _context(subject: BirthRef, eval_date: str) -> dict:
    natal = tropical_natal(subject)
    lat, lon = float(subject.lat), float(subject.lon)
    pts = natal_points(natal)
    age = (date_to_jd(eval_date) - natal["jd"]) / YEAR_DAYS
    prog_jd = natal["jd"] + age
    prog_pos = tropical_positions(prog_jd, PERSONAL)
    prog = {b: prog_pos[b][0] for b in PERSONAL}
    prog["Asc"], prog["MC"] = tropical_angles(prog_jd, lat, lon)
    arc = (prog["Sun"] - natal["lon"]["Sun"]) % 360.0
    years = completed_years(subject.birth_date, eval_date)
    tr = tropical_sky(eval_date)
    return {
        "natal": natal,
        "pts": pts,
        "age_years": age,
        "prog_jd": prog_jd,
        "prog": prog,
        "arc": arc,
        "dir": {k: (v + arc) % 360.0 for k, v in pts.items()},
        "tr_lon": tr,
        "tr_spd": tropical_sky_speed(eval_date),
        "sat_return": angdist(tr["Saturn"], pts["Saturn"]) <= 5.0,
        "uranus_opp": abs(angdist(tr["Uranus"], pts["Uranus"]) - 180.0) <= 5.0,
        "sr_years": years,
        "sr": solar_return_chart(subject.birth_utc_iso, lat, lon, years),
    }


def eval_context(subject: BirthRef, eval_date: str) -> dict:
    """Shared western intermediates for one (subject, ``YYYY-MM-DD`` eval date); memoised.

    Keys: ``natal`` (tropical_natal snapshot), ``pts`` (natal_points), ``age_years``,
    ``prog_jd``, ``prog`` (progressed PERSONAL + Asc/MC), ``arc`` (solar arc), ``dir``
    (directed natal_points), ``tr_lon`` / ``tr_spd`` (transits at 12:00 UTC),
    ``sat_return`` / ``uranus_opp`` (LLD 3.1 item 2 flags), ``sr_years`` and ``sr``
    (solar return chart from :func:`solar_return_chart`).
    """
    return _context(subject, eval_date[:10])
