"""Open-source, textbook-BPHS ``SwissEphEngine`` (standard library + ``pyswisseph``).

Conventions: Lahiri (Chitrapaksha) sidereal zodiac, whole-sign houses from the
sidereal ascendant, mean lunar node (Ketu = Rahu + 180 degrees), Vimshottari
dasha to depth 2 (MD/AD) with a 365.2425-day year. Strengths: Vimsopaka
Shodashavarga is included; Shadbala is NOT implemented (``shadbala_rupa`` is
always ``None``). There is deliberately no proprietary scoring layer: the
``dares_planets`` / ``dares_houses`` structures carry all six categories, all
empty. Divisional charts, ashtakavarga, yogas and upagrahas live in the sibling
``swisseph_*`` modules.

``swisseph`` is imported lazily in the constructor, so importing this module
never needs the ephemeris.
"""

from __future__ import annotations

import collections
import copy
import datetime
from typing import Any

from .astro_core_adapter import _chart_view, slice_dasha_table, transit_from_sky
from .astro_protocol import (
    DARES_CATEGORIES,
    GRAHAS,
    NAKSHATRAS,
    SIGN_IDX,
    SIGN_LORDS,
    SIGNS,
    DashaInterval,
    NatalChart,
    PlanetState,
    TransitSnapshot,
    assert_nine_grahas_chart,
    assert_nine_grahas_dashas,
    assert_nine_grahas_transits,
)
from .swisseph_common import (
    CLASSICAL,
    DEBIL_SIGN,
    EXALT_SIGN,
    KENDRAS,
    MOOLATRIKONA,
    NAK_SPAN,
    NATURAL_ENEMIES,
    NATURAL_FRIENDS,
    NATURAL_MALEFICS,
    angdist,
    house_of,
    jd_from_utc_iso,
    load_swe,
    parse_utc,
    sidereal_ascendant,
    sign_index,
)
from .swisseph_ashtakavarga import compute_ashtakavarga
from .swisseph_upagrahas import compute_upagrahas
from .swisseph_vargas import build_vargas, vimsopaka_shodashavarga
from .swisseph_yogas import detect_yogas

ENGINE_VERSION = "swisseph-lahiri-ws-v1"

_YEAR_DAYS = 365.2425
_MD_ORDER = ("Ketu", "Venus", "Sun", "Moon", "Mars", "Rahu", "Jupiter", "Saturn", "Mercury")
_MD_YEARS = {"Ketu": 7, "Venus": 20, "Sun": 6, "Moon": 10, "Mars": 7,
             "Rahu": 18, "Jupiter": 16, "Saturn": 19, "Mercury": 17}

# Classical combustion orbs in degrees from the Sun (retrograde variants below).
_COMBUST_ORB = {"Moon": 12.0, "Mars": 17.0, "Mercury": 14.0, "Jupiter": 11.0, "Venus": 10.0, "Saturn": 15.0}
_COMBUST_ORB_RETRO = {"Mercury": 12.0, "Venus": 8.0}

# Graha aspects, counted inclusively from the planet's own house.
_ASPECTS = {"Mars": (4, 7, 8), "Jupiter": (5, 7, 9), "Saturn": (3, 7, 10)}

# Marana Karaka Sthana (house of "death-like" weakness) per BPHS.
_MKS = {"Sun": 12, "Moon": 8, "Mars": 7, "Mercury": 7, "Jupiter": 3,
        "Venus": 6, "Saturn": 1, "Rahu": 9, "Ketu": 12}

_WAR_PLANETS = ("Mars", "Mercury", "Jupiter", "Venus", "Saturn")

# Mrityu Bhaga degrees (degree within the sign, per sign Aries..Pisces) for
# Sun, Moon, Mars, Mercury, Jupiter, Venus, Saturn, Rahu. This is the table
# commonly published from Saravali / BPHS commentaries (Ketu has its own column
# below). A graha is flagged when within 1 degree of its tabulated degree.
_MRITYU_COLS = ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu")
_MRITYU_ROWS = (
    (20, 26, 19, 15, 19, 28, 10, 14),  # Aries
    (9, 12, 28, 14, 29, 15, 4, 13),    # Taurus
    (12, 13, 25, 13, 12, 11, 7, 12),   # Gemini
    (6, 25, 23, 12, 27, 17, 9, 11),    # Cancer
    (8, 24, 29, 8, 6, 10, 12, 24),     # Leo
    (24, 11, 28, 18, 4, 13, 16, 23),   # Virgo
    (16, 26, 14, 20, 13, 4, 3, 22),    # Libra
    (17, 14, 21, 10, 10, 6, 18, 21),   # Scorpio
    (22, 13, 2, 21, 17, 27, 28, 10),   # Sagittarius
    (2, 25, 15, 22, 11, 12, 14, 20),   # Capricorn
    (3, 5, 11, 7, 15, 29, 13, 18),    # Aquarius
    (23, 12, 6, 5, 28, 19, 15, 8),     # Pisces
)
_MRITYU: dict[str, tuple[int, ...]] = {
    g: tuple(row[i] for row in _MRITYU_ROWS) for i, g in enumerate(_MRITYU_COLS)
}
_MRITYU["Ketu"] = (8, 18, 20, 10, 21, 22, 23, 24, 11, 12, 13, 14)

# Pushkara navamsha (0-based navamsha index within the sign) by element, and
# the single Pushkara bhaga degree per sign.
_PUSHKARA_NAVAMSHA = {0: (6, 8), 1: (2, 4), 2: (5, 7), 3: (0, 2)}  # sign % 4: fire, earth, air, water
_PUSHKARA_BHAGA = (21, 14, 18, 8, 19, 9, 24, 11, 23, 14, 19, 9)


def _nakshatra(lon: float) -> tuple[int, int]:
    idx = min(int(lon / NAK_SPAN), 26)
    pada = min(int((lon - idx * NAK_SPAN) / (NAK_SPAN / 4.0)), 3) + 1
    return idx, pada


def _dignity(g: str, lon: float) -> str:
    sign = SIGNS[sign_index(lon)]
    deg = lon % 30.0
    if EXALT_SIGN[g] == sign:
        return "exalted"
    if g in CLASSICAL:
        mt = MOOLATRIKONA[g]
        if mt[0] == sign and mt[1] <= deg < mt[2]:
            return "moolatrikona"
        if SIGN_LORDS[sign] == g:  # type: ignore[index]
            return "own"
    if DEBIL_SIGN[g] == sign:
        return "debilitated"
    if g not in CLASSICAL:
        return "neutral"
    lord = SIGN_LORDS[sign]  # type: ignore[index]
    if lord in NATURAL_FRIENDS[g]:
        return "friendly"
    if lord in NATURAL_ENEMIES[g]:
        return "enemy"
    return "neutral"


def _is_gandanta(lon: float) -> bool:
    r = lon % 120.0
    return r < 10.0 / 3.0 or r > 120.0 - 10.0 / 3.0


def _is_mrityu_bhaga(g: str, lon: float) -> bool:
    return abs(lon % 30.0 - _MRITYU[g][sign_index(lon)]) < 1.0


def _is_pushkara(lon: float) -> bool:
    s = sign_index(lon)
    deg = lon % 30.0
    nav = min(int(deg / (30.0 / 9.0)), 8)
    return nav in _PUSHKARA_NAVAMSHA[s % 4] or abs(deg - _PUSHKARA_BHAGA[s]) < 1.0


def _dasha_date(instant: datetime.datetime) -> str:
    return instant.astimezone(datetime.timezone.utc).date().isoformat()


class SwissEphEngine:
    """Textbook Parashari engine satisfying the ``AstroEngine`` protocol.

    Charts and dasha tables returned from this class are fresh copies: mutating
    them cannot corrupt the internal memo.
    """

    ENGINE_VERSION = ENGINE_VERSION

    def __init__(self, ephe_path: str | None = None) -> None:
        self._swe = load_swe()
        if ephe_path:
            self._swe.set_ephe_path(ephe_path)
        self.engine_version: str = ENGINE_VERSION
        self._flags = self._swe.FLG_SWIEPH | self._swe.FLG_SIDEREAL | self._swe.FLG_SPEED
        self._bodies = {
            "Sun": self._swe.SUN, "Moon": self._swe.MOON, "Mars": self._swe.MARS,
            "Mercury": self._swe.MERCURY, "Jupiter": self._swe.JUPITER,
            "Venus": self._swe.VENUS, "Saturn": self._swe.SATURN, "Rahu": self._swe.MEAN_NODE,
        }
        self._memo: collections.OrderedDict[tuple, tuple[NatalChart, list[DashaInterval]]] = (
            collections.OrderedDict()
        )
        self._memo_max = 8

    # -- ephemeris --------------------------------------------------------

    def _positions(self, jd_ut: float) -> dict[str, tuple[float, bool]]:
        """Sidereal longitude (unrounded) and retrograde flag for the nine grahas."""
        load_swe()  # re-select Lahiri: the sidereal mode is process-global
        out: dict[str, tuple[float, bool]] = {}
        for g, body in self._bodies.items():
            xx, _ = self._swe.calc_ut(jd_ut, body, self._flags)
            out[g] = (float(xx[0]) % 360.0, float(xx[3]) < 0.0)
        rahu_lon, rahu_retro = out["Rahu"]
        out["Ketu"] = ((rahu_lon + 180.0) % 360.0, rahu_retro)
        return out

    # -- person-level computation ----------------------------------------

    def compute_person(
        self, birth_utc_iso: str, lat: float, lon: float
    ) -> tuple[NatalChart, list[DashaInterval]]:
        """Natal chart and full 120-year dasha table (deep copies of the memo)."""
        key = (birth_utc_iso, round(lat, 5), round(lon, 5))
        hit = self._memo.get(key)
        if hit is None:
            hit = self._compute(birth_utc_iso, lat, lon)
            self._memo[key] = hit
            while len(self._memo) > self._memo_max:
                self._memo.popitem(last=False)
        else:
            self._memo.move_to_end(key)
        return copy.deepcopy(hit[0]), [dict(r) for r in hit[1]]  # type: ignore[misc]

    def _compute(
        self, birth_utc_iso: str, lat: float, lon: float
    ) -> tuple[NatalChart, list[DashaInterval]]:
        jd = jd_from_utc_iso(birth_utc_iso)
        pos = self._positions(jd)
        lons = {g: pos[g][0] for g in GRAHAS}
        retro = {g: pos[g][1] for g in GRAHAS}
        lagna_lon = sidereal_ascendant(jd, lat, lon)
        lagna_idx = sign_index(lagna_lon)
        sidx = {g: sign_index(lons[g]) for g in GRAHAS}
        house = {g: house_of(sidx[g], lagna_idx) for g in GRAHAS}

        rules: dict[str, list[int]] = {g: [] for g in GRAHAS}
        for h in range(1, 13):
            lord = SIGN_LORDS[SIGNS[(lagna_idx + h - 1) % 12]]
            rules[lord].append(h)

        vims = vimsopaka_shodashavarga(lons)
        sun_lon = lons["Sun"]

        war: set[str] = set()
        for i, a in enumerate(_WAR_PLANETS):
            for b in _WAR_PLANETS[i + 1:]:
                if angdist(lons[a], lons[b]) < 1.0:
                    war.update((a, b))

        planets: dict[str, PlanetState] = {}
        for g in GRAHAS:
            lg = lons[g]
            nak_idx, pada = _nakshatra(lg)
            thr = _COMBUST_ORB.get(g)
            if thr is not None and retro[g]:
                thr = _COMBUST_ORB_RETRO.get(g, thr)
            dist = angdist(lg, sun_lon)
            combust = thr is not None and dist < thr
            prox = max(0.0, 1.0 - dist / thr) if combust and thr else 0.0
            asp = _ASPECTS.get(g, (7,))
            rl = sorted(rules[g])
            planets[g] = {
                "planet": g,  # type: ignore[typeddict-item]
                "sign": SIGNS[sidx[g]],
                "house": house[g],
                "longitude_deg": round(lg, 6),
                "nakshatra": NAKSHATRAS[nak_idx],
                "pada": pada,
                "dignity": _dignity(g, lg),  # type: ignore[typeddict-item]
                "retrograde": retro[g],
                "combust": combust,
                "combustion_proximity": prox,
                "rules_houses": rl,
                "aspects_houses": sorted({(house[g] + n - 2) % 12 + 1 for n in asp}),
                "shadbala_rupa": None,  # Shadbala is not implemented in the open engine.
                "vimsopaka_shodashavarga": vims.get(g),
                "is_yogakaraka": any(h in KENDRAS for h in rl) and any(h in (5, 9) for h in rl),
                "is_maraka": bool({2, 7} & set(rl)),
                "is_in_planetary_war": g in war,
                "mks": house[g] == _MKS[g],
                "mrityu_bhaga": _is_mrityu_bhaga(g, lg),
                "is_gandanta": _is_gandanta(lg),
                "pushkara": _is_pushkara(lg),
            }

        waxing = (lons["Moon"] - sun_lon) % 360.0 < 180.0

        # Functional nature by lagna (BPHS): lords of 1/5/9 benefic, of 3/6/11 malefic.
        # Tie rule: a planet qualifying for both is benefic (trine lordship wins).
        fben: list[str] = []
        fmal: list[str] = []
        for g in CLASSICAL:
            rl = set(rules[g])
            if rl & {1, 5, 9}:
                fben.append(g)
            elif rl & {3, 6, 11}:
                fmal.append(g)

        # Natural benefic/malefic for hemming: Moon benefic iff waxing; Mercury
        # benefic unless it shares a house with a natural malefic.
        malefic_houses = {house[g] for g in NATURAL_MALEFICS}

        def is_benefic(g: str) -> bool:
            if g == "Moon":
                return waxing
            if g == "Mercury":
                return house["Mercury"] not in malefic_houses
            return g in ("Jupiter", "Venus")

        occ: dict[int, list[str]] = {h: [] for h in range(1, 13)}
        for g in GRAHAS:
            occ[house[g]].append(g)
        hemming: dict[int, int] = {}
        for h in range(1, 13):
            flank = (occ[(h - 2) % 12 + 1], occ[h % 12 + 1])
            val = 0
            if flank[0] and flank[1]:
                every = [g for side in flank for g in side]
                if all(is_benefic(g) for g in every):
                    val = 1
                elif not any(is_benefic(g) for g in every):
                    val = -1
            hemming[h] = val

        vargas = build_vargas(lagna_lon, lons)
        sarva, bhinna = compute_ashtakavarga({g: sidx[g] for g in CLASSICAL}, lagna_idx)
        yogas, pariv, neech = detect_yogas(planets, lagna_idx)  # type: ignore[arg-type]
        upa, upa_ok = compute_upagrahas(jd, lat, lon, sun_lon, lagna_idx)

        chart: NatalChart = {
            "ayanamsha": "lahiri",
            "house_system": "whole_sign",
            "lagna_sign": SIGNS[lagna_idx],
            "lagna_deg": round(lagna_lon, 6),
            "moon_sign": planets["Moon"]["sign"],
            "moon_nakshatra": planets["Moon"]["nakshatra"],
            "is_waxing_moon": waxing,
            "planets": planets,  # type: ignore[typeddict-item]
            "house_hemming": hemming,
            "navamsha_signs": dict(vargas["D9"]["planet_signs"]),
            "navamsha_lagna": vargas["D9"]["lagna_sign"],
            "vargas": vargas,
            "functional_benefics": fben,  # type: ignore[typeddict-item]
            "functional_malefics": fmal,  # type: ignore[typeddict-item]
            "ashtakavarga_sarva": sarva,
            "ashtakavarga_bhinna": bhinna,
            "yogas": yogas,
            "dares_planets": {c: [] for c in DARES_CATEGORIES},
            "dares_houses": {c: [] for c in DARES_CATEGORIES},
            "parivartana_planets": pariv,
            "neechabhanga_planets": neech,
            "upagrahas": upa,
            "upagrahas_time_available": bool(upa_ok),
        }
        assert_nine_grahas_chart(chart)
        table = self._dasha_table(birth_utc_iso, lons["Moon"])
        assert_nine_grahas_dashas(table)
        return chart, table

    # -- Vimshottari ------------------------------------------------------

    @staticmethod
    def _dasha_table(birth_utc_iso: str, moon_lon: float) -> list[DashaInterval]:
        """One full 120-year cycle of 81 contiguous half-open MD/AD intervals.

        The cycle starts before birth by the elapsed fraction of the first MD.
        Boundaries are computed from exact integer sums (no cumulative float
        drift) and shared between neighbours, so end == next start always.
        """
        birth = parse_utc(birth_utc_iso)
        nak_idx = min(int(moon_lon / NAK_SPAN), 26)
        elapsed = (moon_lon - nak_idx * NAK_SPAN) / NAK_SPAN
        first = nak_idx % 9
        cycle_start = birth - datetime.timedelta(days=elapsed * _MD_YEARS[_MD_ORDER[first]] * _YEAR_DAYS)

        def instant(numer: int) -> str:
            # numer is in units of 1/120 year
            return _dasha_date(cycle_start + datetime.timedelta(days=numer * _YEAR_DAYS / 120.0))

        out: list[DashaInterval] = []
        md_numer = 0
        for k in range(9):
            md = _MD_ORDER[(first + k) % 9]
            my = _MD_YEARS[md]
            ad_prior = 0
            for j in range(9):
                ad = _MD_ORDER[((first + k) % 9 + j) % 9]
                ay = _MD_YEARS[ad]
                s = md_numer + my * ad_prior
                e = md_numer + my * (ad_prior + ay)
                out.append({"md": md, "ad": ad, "pd": None,  # type: ignore[typeddict-item]
                            "start_date": instant(s), "end_date": instant(e)})
                ad_prior += ay
            md_numer += my * 120
        return out

    # -- AstroEngine ------------------------------------------------------

    def get_natal_chart(self, birth_utc_iso: str, lat: float, lon: float) -> NatalChart:
        return self.compute_person(birth_utc_iso, lat, lon)[0]

    def full_dasha_table(self, birth_utc_iso: str, lat: float, lon: float) -> list[DashaInterval]:
        return self.compute_person(birth_utc_iso, lat, lon)[1]

    def get_dashas(
        self, birth_utc_iso: str, lat: float, lon: float, start_date: str, end_date: str
    ) -> list[DashaInterval]:
        return slice_dasha_table(self.full_dasha_table(birth_utc_iso, lat, lon), start_date, end_date)

    def sky_positions(self, target_date: str) -> dict[str, Any]:
        """Nine-graha sign / longitude / retrograde at 12:00 UTC (person-independent)."""
        y, m, d = (int(x) for x in target_date[:10].split("-"))
        jd = self._swe.julday(y, m, d, 12.0, self._swe.GREG_CAL)
        sky: dict[str, Any] = {}
        for g, (lg, rt) in self._positions(jd).items():
            sky[g] = {"sign": SIGNS[sign_index(lg)], "longitude_deg": round(lg, 6), "retrograde": rt}
        return {g: sky[g] for g in GRAHAS}

    def get_transits(
        self, birth_utc_iso: str, lat: float, lon: float, target_date: str
    ) -> TransitSnapshot:
        chart = self.get_natal_chart(birth_utc_iso, lat, lon)
        snap = transit_from_sky(target_date, self.sky_positions(target_date), _chart_view(chart))
        assert_nine_grahas_transits(snap)
        return snap
