"""Textbook (BPHS-style) yoga detection on a whole-sign chart; pure Python.

No ephemeris is needed: every rule is evaluated from the sign, house,
dignity, house-lordship and aspect data already present in each ``PlanetState``.
Only the seven classical planets (Sun..Saturn) are house lords, exchange
partners or debilitation-cancellers; Rahu and Ketu take part only as the
passive occupants they are and never trigger any rule below.

Rules
-----
gajakesari       Jupiter occupies a kendra (1st/4th/7th/10th sign) counted from the Moon.
budhaditya       Sun and Mercury occupy the same sign.
chandra_mangala  Moon and Mars occupy the same sign.
pancha_mahapurusha
                 Mars, Mercury, Jupiter, Venus or Saturn is in its own or exaltation
                 sign AND in a kendra (1/4/7/10) from the lagna.
parivartana      Two classical planets each occupy a sign owned by the other.
neechabhanga     For a debilitated classical planet P, any of: (a) the lord of P's
                 debilitation sign is in a kendra from the lagna or the Moon; (b) the
                 planet exalted in that debilitation sign is in a kendra from the lagna
                 or the Moon; (c) the lord of P's exaltation sign is in a kendra from
                 the lagna or the Moon; (d) P is in parivartana with the lord of its
                 debilitation sign; (e) P is conjunct, or aspected (whole-sign aspects
                 via ``aspects_houses``) by, the lord of its debilitation sign.
raja             (i) a lord of a kendra (1,4,7,10) and a lord of a trikona (1,5,9) that
                 are two DISTINCT planets and are associated (conjunction, mutual
                 whole-sign aspect, or parivartana); or (ii) a yogakaraka, a single
                 planet owning a kendra from (4,7,10) and a trikona from (5,9), placed
                 in a kendra or trikona.  The trivial case of the lagna lord owning
                 house 1 (both kendra and trikona) never counts by itself.
dhana            Two distinct planets, at least one lording the 2nd or 11th house and
                 the other lording 2, 11, 1, 5 or 9, are associated (conjunction,
                 mutual aspect or parivartana); or the 2nd lord sits in the 11th house,
                 or the 11th lord sits in the 2nd.
viparita_raja    The lord of the 6th, 8th or 12th house is placed in the 6th, 8th or
                 12th house (Harsha / Sarala / Vimala, kept simple).
"""

from __future__ import annotations

from .astro_protocol import GRAHAS, SIGN_IDX, SIGN_LORDS, PlanetState
from .swisseph_common import CLASSICAL, DEBIL_SIGN, DUSTHANAS, EXALT_SIGN, KENDRAS

YOGA_KEYS = ("budhaditya", "chandra_mangala", "dhana", "gajakesari", "neechabhanga",
             "pancha_mahapurusha", "parivartana", "raja", "viparita_raja")

_KENDRA_SET = frozenset(KENDRAS)
_NON_LAGNA_KENDRAS = (4, 7, 10)
_NON_LAGNA_TRIKONAS = (5, 9)


def _sign_idx(p: PlanetState) -> int:
    return SIGN_IDX[p["sign"]]


def _kendra_from(a_sign: int, b_sign: int) -> bool:
    """True if sign ``a_sign`` is in a kendra counted from sign ``b_sign``."""
    return ((a_sign - b_sign) % 12 + 1) in _KENDRA_SET


def _own_signs(planet: str) -> set[str]:
    return {s for s, lord in SIGN_LORDS.items() if lord == planet}


def _parivartana_pair(planets, a: str, b: str) -> bool:
    return (a != b and a in CLASSICAL and b in CLASSICAL
            and SIGN_LORDS[planets[a]["sign"]] == b
            and SIGN_LORDS[planets[b]["sign"]] == a)


def _associated(planets, a: str, b: str) -> bool:
    """Conjunction, mutual whole-sign aspect, or parivartana between a and b."""
    if a == b:
        return False
    pa, pb = planets[a], planets[b]
    if pa["sign"] == pb["sign"]:
        return True
    if pb["house"] in pa["aspects_houses"] and pa["house"] in pb["aspects_houses"]:
        return True
    return _parivartana_pair(planets, a, b)


def _lords_of(planets, house: int) -> set[str]:
    return {g for g in CLASSICAL if house in planets[g]["rules_houses"]}


def detect_yogas(
    planets: dict[str, PlanetState], lagna_sign_idx: int
) -> tuple[list[str], list[str], list[str]]:
    """Return ``(yogas, parivartana_planets, neechabhanga_planets)``.

    ``yogas`` is a sorted list of the applicable ``YOGA_KEYS``; the two planet
    lists follow ``GRAHAS`` order without duplicates.  See the module docstring
    for the rules.
    """
    yogas: set[str] = set()
    moon_sign = _sign_idx(planets["Moon"])

    if _kendra_from(_sign_idx(planets["Jupiter"]), moon_sign):
        yogas.add("gajakesari")
    if planets["Sun"]["sign"] == planets["Mercury"]["sign"]:
        yogas.add("budhaditya")
    if planets["Moon"]["sign"] == planets["Mars"]["sign"]:
        yogas.add("chandra_mangala")

    for g in ("Mars", "Mercury", "Jupiter", "Venus", "Saturn"):
        p = planets[g]
        if (p["sign"] in _own_signs(g) or p["sign"] == EXALT_SIGN[g]) and \
                _kendra_from(_sign_idx(p), lagna_sign_idx):
            yogas.add("pancha_mahapurusha")

    # Parivartana
    pariv: set[str] = set()
    for i, a in enumerate(CLASSICAL):
        for b in CLASSICAL[i + 1:]:
            if _parivartana_pair(planets, a, b):
                pariv.update((a, b))
    if pariv:
        yogas.add("parivartana")

    # Neechabhanga
    def kendra_lagna_or_moon(g: str) -> bool:
        s = _sign_idx(planets[g])
        return _kendra_from(s, lagna_sign_idx) or _kendra_from(s, moon_sign)

    nb: set[str] = set()
    for p_name in CLASSICAL:
        p = planets[p_name]
        if p["dignity"] != "debilitated":
            continue
        deb_sign = DEBIL_SIGN[p_name]
        deb_lord = SIGN_LORDS[deb_sign]  # type: ignore[index]
        exalted_here = [g for g in CLASSICAL if EXALT_SIGN[g] == deb_sign]
        exalt_lord = SIGN_LORDS[EXALT_SIGN[p_name]]  # type: ignore[index]
        ok = (
            kendra_lagna_or_moon(deb_lord)
            or any(kendra_lagna_or_moon(g) for g in exalted_here)
            or kendra_lagna_or_moon(exalt_lord)
            or _parivartana_pair(planets, p_name, deb_lord)
            or (deb_lord != p_name and (
                planets[deb_lord]["sign"] == p["sign"]
                or p["house"] in planets[deb_lord]["aspects_houses"]))
        )
        if ok:
            nb.add(p_name)
    if nb:
        yogas.add("neechabhanga")

    # Raja
    kendra_lords = set().union(*(_lords_of(planets, h) for h in KENDRAS))
    trikona_lords = set().union(*(_lords_of(planets, h) for h in (1, 5, 9)))
    raja = any(_associated(planets, a, b) for a in kendra_lords for b in trikona_lords if a != b)
    if not raja:
        for g in CLASSICAL:
            rules = planets[g]["rules_houses"]
            if any(h in rules for h in _NON_LAGNA_KENDRAS) and \
                    any(h in rules for h in _NON_LAGNA_TRIKONAS):
                h = planets[g]["house"]
                if h in _KENDRA_SET or h in (5, 9):
                    raja = True
                    break
    if raja:
        yogas.add("raja")

    # Dhana
    wealth = _lords_of(planets, 2) | _lords_of(planets, 11)
    support = wealth | _lords_of(planets, 1) | _lords_of(planets, 5) | _lords_of(planets, 9)
    dhana = any(_associated(planets, a, b) for a in wealth for b in support if a != b)
    if not dhana:
        dhana = (any(planets[g]["house"] == 11 for g in _lords_of(planets, 2))
                 or any(planets[g]["house"] == 2 for g in _lords_of(planets, 11)))
    if dhana:
        yogas.add("dhana")

    # Viparita raja
    for h in DUSTHANAS:
        if any(planets[g]["house"] in DUSTHANAS for g in _lords_of(planets, h)):
            yogas.add("viparita_raja")
            break

    return (
        sorted(yogas),
        [g for g in GRAHAS if g in pariv],
        [g for g in GRAHAS if g in nb],
    )
