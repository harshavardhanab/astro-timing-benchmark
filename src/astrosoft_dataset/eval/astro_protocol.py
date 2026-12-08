"""Ephemeris engine protocol, chart types, validators and a deterministic mock.

Standard library only: this module is imported everywhere, including CI runs
that have no ephemeris installed. Only the nine Vedic Grahas may ever appear
in any chart, dasha or transit structure (never Uranus, Neptune or Pluto).

JSON note: every structure here is JSON round-trippable except that JSON turns
the int keys of ``NatalChart["house_hemming"]`` into strings. Use
``chart_to_json`` / ``chart_from_json`` (which restore the int keys) when
storing charts, for example in the SQLite cache. ``DashaInterval`` and
``TransitSnapshot`` need no special handling.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict

Graha = Literal["Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"]
Sign = Literal[
    "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
    "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces",
]
Dignity = Literal["exalted", "moolatrikona", "own", "friendly", "neutral", "enemy", "debilitated"]

GRAHAS: tuple[Graha, ...] = (
    "Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu",
)
SIGNS: tuple[Sign, ...] = (
    "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
    "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces",
)
SIGN_IDX: dict[str, int] = {s: i for i, s in enumerate(SIGNS)}
NAKSHATRAS: tuple[str, ...] = (
    "Ashwini", "Bharani", "Krittika", "Rohini", "Mrigashira", "Ardra", "Punarvasu",
    "Pushya", "Ashlesha", "Magha", "Purva Phalguni", "Uttara Phalguni", "Hasta",
    "Chitra", "Swati", "Vishakha", "Anuradha", "Jyeshtha", "Mula", "Purva Ashadha",
    "Uttara Ashadha", "Shravana", "Dhanishta", "Shatabhisha", "Purva Bhadrapada",
    "Uttara Bhadrapada", "Revati",
)
VARGA_CODES = ("D2", "D3", "D4", "D7", "D9", "D10", "D12", "D24", "D30")
UPAGRAHA_NAMES = ("Gulika", "Mandi", "Mrityu", "Yamaghantaka", "Kala", "Ardhaprahara", "Dhooma", "Vyatipata")
DARES_CATEGORIES = ("rajayoga", "dhana", "arishta_threats", "arishta_protections", "exchange", "special")

SIGN_LORDS: dict[Sign, Graha] = {
    "Aries": "Mars", "Taurus": "Venus", "Gemini": "Mercury", "Cancer": "Moon",
    "Leo": "Sun", "Virgo": "Mercury", "Libra": "Venus", "Scorpio": "Mars",
    "Sagittarius": "Jupiter", "Capricorn": "Saturn", "Aquarius": "Saturn", "Pisces": "Jupiter",
}
# moolatrikona and own deliberately share +2; range is -3..+3.
DIGNITY_ORD: dict[Dignity, int] = {
    "exalted": 3, "moolatrikona": 2, "own": 2, "friendly": 1,
    "neutral": 0, "enemy": -1, "debilitated": -3,
}


# --------------------------------------------------------------------------
# Types
# --------------------------------------------------------------------------

class PlanetState(TypedDict):
    planet: Graha
    sign: Sign
    house: int
    longitude_deg: float
    nakshatra: str
    pada: int
    dignity: Dignity
    retrograde: bool
    combust: bool
    combustion_proximity: float
    rules_houses: list[int]
    aspects_houses: list[int]
    shadbala_rupa: float | None
    vimsopaka_shodashavarga: float | None
    is_yogakaraka: bool
    is_maraka: bool
    is_in_planetary_war: bool
    mks: bool
    mrityu_bhaga: bool
    is_gandanta: bool
    pushkara: bool


class VargaChart(TypedDict):
    lagna_sign: Sign
    planet_signs: dict[Graha, Sign]


class UpagrahaState(TypedDict):
    sign: Sign
    house: int
    longitude_deg: float
    basis: str


class NatalChart(TypedDict):
    ayanamsha: str
    house_system: str
    lagna_sign: Sign
    lagna_deg: float
    moon_sign: Sign
    moon_nakshatra: str
    is_waxing_moon: bool
    planets: dict[Graha, PlanetState]
    house_hemming: dict[int, int]
    navamsha_signs: dict[Graha, Sign]
    navamsha_lagna: Sign
    vargas: dict[str, VargaChart]
    functional_benefics: list[Graha]
    functional_malefics: list[Graha]
    ashtakavarga_sarva: dict[Sign, int]
    ashtakavarga_bhinna: dict[Graha, dict[Sign, int]]
    yogas: list[str]
    dares_planets: dict[str, list[Graha]]
    dares_houses: dict[str, list[int]]
    parivartana_planets: list[Graha]
    neechabhanga_planets: list[Graha]
    upagrahas: dict[str, UpagrahaState]
    upagrahas_time_available: bool


class DashaInterval(TypedDict):
    md: Graha
    ad: Graha
    pd: Graha | None
    start_date: str  # YYYY-MM-DD, inclusive
    end_date: str    # YYYY-MM-DD, exclusive (== next interval's start_date)


class TransitPlanetState(TypedDict):
    sign: Sign
    longitude_deg: float
    house_from_lagna: int
    house_from_moon: int
    retrograde: bool
    sav_bindus: int
    bav_bindus: int


class TransitSnapshot(TypedDict):
    date: str
    planets: dict[Graha, TransitPlanetState]


class AstroEngine(Protocol):
    def get_natal_chart(self, birth_utc_iso: str, lat: float, lon: float) -> NatalChart: ...

    def get_dashas(
        self, birth_utc_iso: str, lat: float, lon: float, start_date: str, end_date: str
    ) -> list[DashaInterval]:
        """Intervals overlapping [start_date, end_date], sorted by start."""
        ...

    def get_transits(
        self, birth_utc_iso: str, lat: float, lon: float, target_date: str
    ) -> TransitSnapshot: ...


# --------------------------------------------------------------------------
# JSON helpers
# --------------------------------------------------------------------------

def chart_to_json(chart: NatalChart) -> str:
    """Serialize a chart. ``house_hemming`` int keys become strings in JSON."""
    return json.dumps(chart, sort_keys=True)


def chart_from_json(text: str) -> NatalChart:
    """Inverse of ``chart_to_json``; restores ``house_hemming`` int keys."""
    data = json.loads(text)
    data["house_hemming"] = {int(k): v for k, v in data["house_hemming"].items()}
    return data  # type: ignore[return-value]


# --------------------------------------------------------------------------
# Validators (hard invariant: only the nine Grahas)
# --------------------------------------------------------------------------

_GRAHA_SET = frozenset(GRAHAS)


def _check_grahas(names, where: str) -> None:
    bad = [n for n in names if n not in _GRAHA_SET]
    if bad:
        raise ValueError(f"{where}: non-Graha bodies present: {sorted(map(str, bad))}")


def _check_houses(houses, where: str) -> None:
    for h in houses:
        if not isinstance(h, int) or not 1 <= h <= 12:
            raise ValueError(f"{where}: house {h!r} outside 1..12")


def assert_nine_grahas_chart(chart: NatalChart) -> None:
    """Raise ValueError unless the chart holds exactly the 9 Grahas, houses in 1..12."""
    planets = chart["planets"]
    if set(planets) != _GRAHA_SET:
        _check_grahas(planets, "chart.planets")
        raise ValueError(f"chart.planets must have exactly the 9 Grahas, got {sorted(planets)}")
    for key, ps in planets.items():
        if ps["planet"] != key:
            raise ValueError(f"chart.planets[{key}].planet is {ps['planet']!r}")
        _check_houses([ps["house"]], f"planets[{key}].house")
        _check_houses(ps["rules_houses"], f"planets[{key}].rules_houses")
        _check_houses(ps["aspects_houses"], f"planets[{key}].aspects_houses")
    _check_grahas(chart["navamsha_signs"], "navamsha_signs")
    for code, v in chart["vargas"].items():
        _check_grahas(v["planet_signs"], f"vargas[{code}]")
    _check_grahas(chart["ashtakavarga_bhinna"], "ashtakavarga_bhinna")
    _check_grahas(chart["functional_benefics"], "functional_benefics")
    _check_grahas(chart["functional_malefics"], "functional_malefics")
    _check_grahas(chart["parivartana_planets"], "parivartana_planets")
    _check_grahas(chart["neechabhanga_planets"], "neechabhanga_planets")
    for cat, gs in chart["dares_planets"].items():
        _check_grahas(gs, f"dares_planets[{cat}]")
    for cat, hs in chart["dares_houses"].items():
        _check_houses(hs, f"dares_houses[{cat}]")
    _check_houses(chart["house_hemming"], "house_hemming")
    for name, u in chart["upagrahas"].items():
        _check_houses([u["house"]], f"upagrahas[{name}].house")


def assert_nine_grahas_dashas(intervals: list[DashaInterval]) -> None:
    for i, iv in enumerate(intervals):
        _check_grahas([iv["md"], iv["ad"]], f"dashas[{i}]")
        if iv.get("pd") is not None:
            _check_grahas([iv["pd"]], f"dashas[{i}].pd")


def assert_nine_grahas_transits(snapshot: TransitSnapshot) -> None:
    planets = snapshot["planets"]
    if set(planets) != _GRAHA_SET:
        _check_grahas(planets, "transits.planets")
        raise ValueError(f"transits.planets must have exactly the 9 Grahas, got {sorted(planets)}")
    for key, ps in planets.items():
        _check_houses([ps["house_from_lagna"], ps["house_from_moon"]], f"transits[{key}]")


# --------------------------------------------------------------------------
# Deterministic mock engine
# --------------------------------------------------------------------------

class _Stream:
    """Deterministic byte stream from sha256(seed || counter); no global state."""

    def __init__(self, seed: str) -> None:
        self._seed = seed
        self._n = 0
        self._buf = b""

    def _byte(self) -> int:
        if not self._buf:
            self._buf = hashlib.sha256(f"{self._seed}|{self._n}".encode()).digest()
            self._n += 1
        b, self._buf = self._buf[0], self._buf[1:]
        return b

    def u32(self) -> int:
        return (self._byte() << 24) | (self._byte() << 16) | (self._byte() << 8) | self._byte()

    def below(self, n: int) -> int:
        return self.u32() % n

    def unit(self) -> float:
        return self.u32() / 2**32


_CLASSICAL = ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn")
_EXALT = {"Sun": "Aries", "Moon": "Taurus", "Mars": "Capricorn", "Mercury": "Virgo",
          "Jupiter": "Cancer", "Venus": "Pisces", "Saturn": "Libra"}
_DEBIL = {"Sun": "Libra", "Moon": "Scorpio", "Mars": "Cancer", "Mercury": "Pisces",
          "Jupiter": "Capricorn", "Venus": "Virgo", "Saturn": "Aries"}
_COMBUST_DEG = {"Moon": 12.0, "Mars": 17.0, "Mercury": 14.0, "Jupiter": 11.0, "Venus": 10.0, "Saturn": 15.0}
_SPECIAL_ASPECTS = {"Mars": (4, 7, 8), "Jupiter": (5, 7, 9), "Saturn": (3, 7, 10)}
_BENEFIC = {"Moon", "Mercury", "Jupiter", "Venus"}
_MALEFIC = {"Sun", "Mars", "Saturn", "Rahu", "Ketu"}
_YOGA_VOCAB = (
    "gajakesari", "raja_yoga", "dhana_yoga", "viparita_raja_yoga", "budhaditya",
    "chandra_mangala", "ruchaka", "hamsa", "kemadruma", "shasha",
)
_NAK_SPAN = 360.0 / 27
_MD_ORDER: tuple[Graha, ...] = ("Ketu", "Venus", "Sun", "Moon", "Mars", "Rahu", "Jupiter", "Saturn", "Mercury")
_MD_YEARS = {"Ketu": 7, "Venus": 20, "Sun": 6, "Moon": 10, "Mars": 7,
             "Rahu": 18, "Jupiter": 16, "Saturn": 19, "Mercury": 17}
_YEAR_DAYS = 365.25
# Mean sidereal speeds, degrees per day (Mercury/Venus approximated by the Sun's).
_SPEED = {"Sun": 0.9856, "Moon": 13.1764, "Mars": 0.5240, "Mercury": 0.9856, "Jupiter": 0.0831,
          "Venus": 0.9856, "Saturn": 0.0335, "Rahu": -0.0529, "Ketu": -0.0529}
_SYNODIC_DAYS = {"Mars": 780.0, "Mercury": 116.0, "Jupiter": 399.0, "Venus": 584.0, "Saturn": 378.0}
_RETRO_FRAC = {"Mars": 0.09, "Mercury": 0.19, "Jupiter": 0.30, "Venus": 0.07, "Saturn": 0.36}
_SKY_EPOCH = datetime.date(2000, 1, 1)


def _sign_of(lon: float) -> Sign:
    return SIGNS[int(lon // 30) % 12]


def _nak(lon: float) -> tuple[str, int]:
    idx = min(int(lon / _NAK_SPAN), 26)
    pada = min(int((lon - idx * _NAK_SPAN) / (_NAK_SPAN / 4)), 3) + 1
    return NAKSHATRAS[idx], pada


def _angdist(a: float, b: float) -> float:
    d = abs(a - b) % 360
    return min(d, 360 - d)


def _subset(s: _Stream, items, max_n: int) -> list:
    return sorted({items[s.below(len(items))] for _ in range(s.below(max_n + 1))},
                  key=lambda x: items.index(x))


class MockAstroEngine:
    """Deterministic, dependency-free engine for CI. Not astronomically accurate.

    Everything derives from sha256 of the inputs; no wall clock, no ``random``.
    Dasha intervals are [start_date, end_date) with end == next start.
    """

    def get_natal_chart(self, birth_utc_iso: str, lat: float, lon: float) -> NatalChart:
        s = _Stream(f"natal|{birth_utc_iso}|{lat!r}|{lon!r}")
        lagna_deg = s.unit() * 360.0
        lagna_idx = int(lagna_deg // 30)
        lons: dict[str, float] = {}
        for g in ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu"):
            lons[g] = s.unit() * 360.0
        lons["Ketu"] = (lons["Rahu"] + 180.0) % 360.0
        # Keep Mercury and Venus plausibly near the Sun.
        lons["Mercury"] = (lons["Sun"] + (s.unit() * 56 - 28)) % 360.0
        lons["Venus"] = (lons["Sun"] + (s.unit() * 92 - 46)) % 360.0

        planets: dict[Graha, PlanetState] = {}
        for g in GRAHAS:
            lg = lons[g]
            sign = _sign_of(lg)
            house = (SIGN_IDX[sign] - lagna_idx) % 12 + 1
            if g in _EXALT and _EXALT[g] == sign:
                dignity: Dignity = "exalted"
            elif g in _DEBIL and _DEBIL[g] == sign:
                dignity = "debilitated"
            elif SIGN_LORDS[sign] == g:
                dignity = "moolatrikona" if s.below(3) == 0 else "own"
            else:
                dignity = ("friendly", "neutral", "enemy")[s.below(3)]
            thr = _COMBUST_DEG.get(g)
            dist = _angdist(lg, lons["Sun"])
            combust = thr is not None and dist < thr
            prox = round(1.0 - dist / thr, 6) if combust and thr else 0.0
            if g in ("Rahu", "Ketu"):
                retro = True
            elif g in ("Sun", "Moon"):
                retro = False
            else:
                retro = s.below(5) == 0
            rules = [h for h in range(1, 13)
                     if g not in ("Rahu", "Ketu") and SIGN_LORDS[SIGNS[(lagna_idx + h - 1) % 12]] == g]
            asp_n = _SPECIAL_ASPECTS.get(g, (7,))
            aspects = sorted({(house + n - 2) % 12 + 1 for n in asp_n})
            nak, pada = _nak(lg)
            planets[g] = {
                "planet": g, "sign": sign, "house": house, "longitude_deg": round(lg, 6),
                "nakshatra": nak, "pada": pada, "dignity": dignity, "retrograde": retro,
                "combust": combust, "combustion_proximity": prox,
                "rules_houses": rules, "aspects_houses": aspects,
                "shadbala_rupa": round(3.0 + s.unit() * 6.0, 3),
                "vimsopaka_shodashavarga": round(5.0 + s.unit() * 15.0, 3),
                "is_yogakaraka": s.below(9) == 0,
                "is_maraka": bool(set(rules) & {2, 7}),
                "is_in_planetary_war": s.below(12) == 0,
                "mks": s.below(10) == 0,
                "mrityu_bhaga": s.below(15) == 0,
                "is_gandanta": (lg % 120.0) < 1.0 or (lg % 120.0) > 119.0,
                "pushkara": s.below(8) == 0,
            }

        by_house: dict[int, list[str]] = {h: [] for h in range(1, 13)}
        for g in GRAHAS:
            by_house[planets[g]["house"]].append(g)
        hemming: dict[int, int] = {}
        for h in range(1, 13):
            a, b = by_house[(h - 2) % 12 + 1], by_house[h % 12 + 1]
            mal = [bool(set(x) & _MALEFIC) for x in (a, b)]
            ben = [bool(set(x) & _BENEFIC) for x in (a, b)]
            if all(mal) and not any(ben):
                hemming[h] = -1
            elif all(ben) and not any(mal):
                hemming[h] = 1
            else:
                hemming[h] = 0

        def varga_n(code: str) -> int:
            return int(code[1:])

        vargas: dict[str, VargaChart] = {}
        for code in VARGA_CODES:
            n = varga_n(code)
            vargas[code] = {
                "lagna_sign": SIGNS[int(lagna_deg * n // 30) % 12],
                "planet_signs": {g: SIGNS[int(lons[g] * n // 30) % 12] for g in GRAHAS},
            }

        sav = [28] * 12
        sav[0] += 1
        for _ in range(120):
            i, j = s.below(12), s.below(12)
            if i != j and sav[i] < 40 and sav[j] > 18:
                sav[i] += 1
                sav[j] -= 1
        bhinna = {g: {sg: s.below(9) for sg in SIGNS} for g in _CLASSICAL}

        fb: list[Graha] = []
        fm: list[Graha] = []
        for g in _CLASSICAL:
            (fb if s.below(2) else fm).append(g)  # type: ignore[arg-type]

        upagrahas: dict[str, UpagrahaState] = {}
        for name in UPAGRAHA_NAMES:
            ul = s.unit() * 360.0
            usign = _sign_of(ul)
            upagrahas[name] = {
                "sign": usign, "house": (SIGN_IDX[usign] - lagna_idx) % 12 + 1,
                "longitude_deg": round(ul, 6),
                "basis": "mock_sun_based" if name in ("Dhooma", "Vyatipata") else "mock_time_based",
            }

        yogas = [y for y in _YOGA_VOCAB if s.below(2)]
        dares_planets = {c: _subset(s, GRAHAS, 3) for c in DARES_CATEGORIES}
        dares_houses = {c: sorted({1 + s.below(12) for _ in range(s.below(4))}) for c in DARES_CATEGORIES}

        moon_lon = lons["Moon"]
        return {
            "ayanamsha": "mock_lahiri",
            "house_system": "whole_sign",
            "lagna_sign": SIGNS[lagna_idx],
            "lagna_deg": round(lagna_deg, 6),
            "moon_sign": planets["Moon"]["sign"],
            "moon_nakshatra": planets["Moon"]["nakshatra"],
            "is_waxing_moon": (moon_lon - lons["Sun"]) % 360 < 180,
            "planets": planets,
            "house_hemming": hemming,
            "navamsha_signs": dict(vargas["D9"]["planet_signs"]),
            "navamsha_lagna": vargas["D9"]["lagna_sign"],
            "vargas": vargas,
            "functional_benefics": fb,
            "functional_malefics": fm,
            "ashtakavarga_sarva": dict(zip(SIGNS, sav)),
            "ashtakavarga_bhinna": bhinna,
            "yogas": sorted(yogas),
            "dares_planets": dares_planets,
            "dares_houses": dares_houses,
            "parivartana_planets": _subset(s, GRAHAS, 2),
            "neechabhanga_planets": _subset(s, GRAHAS, 2),
            "upagrahas": upagrahas,
            "upagrahas_time_available": True,
        }

    def get_dashas(
        self, birth_utc_iso: str, lat: float, lon: float, start_date: str, end_date: str
    ) -> list[DashaInterval]:
        chart = self.get_natal_chart(birth_utc_iso, lat, lon)
        moon_lon = chart["planets"]["Moon"]["longitude_deg"]
        nak_idx = min(int(moon_lon / _NAK_SPAN), 26)
        elapsed = (moon_lon - nak_idx * _NAK_SPAN) / _NAK_SPAN
        first = nak_idx % 9
        birth = datetime.date.fromisoformat(birth_utc_iso[:10])
        t = -elapsed * _MD_YEARS[_MD_ORDER[first]] * _YEAR_DAYS  # days from birth
        horizon = 120 * _YEAR_DAYS
        out: list[DashaInterval] = []
        lo, hi = start_date[:10], end_date[:10]
        k = 0
        while t < horizon:
            md = _MD_ORDER[(first + k) % 9]
            md_days = _MD_YEARS[md] * _YEAR_DAYS
            at = t
            for j in range(9):
                ad = _MD_ORDER[((first + k) % 9 + j) % 9]
                ad_days = md_days * _MD_YEARS[ad] / 120.0
                s_day, e_day = round(at), round(at + ad_days)
                s_iso = (birth + datetime.timedelta(days=s_day)).isoformat()
                e_iso = (birth + datetime.timedelta(days=e_day)).isoformat()
                if s_iso <= hi and e_iso > lo:
                    out.append({"md": md, "ad": ad, "pd": None, "start_date": s_iso, "end_date": e_iso})
                at += ad_days
            t += md_days
            k += 1
        return out

    @staticmethod
    def _sky(target_date: str) -> dict[str, tuple[float, bool]]:
        days = (datetime.date.fromisoformat(target_date[:10]) - _SKY_EPOCH).days
        sky: dict[str, tuple[float, bool]] = {}
        for g in GRAHAS:
            off = _Stream(f"sky|{g}").unit() * 360.0
            lon = (off + _SPEED[g] * days) % 360.0
            if g in ("Rahu", "Ketu"):
                retro = True
            elif g in _SYNODIC_DAYS:
                phase = (days / _SYNODIC_DAYS[g] + _Stream(f"retro|{g}").unit()) % 1.0
                retro = phase < _RETRO_FRAC[g]
            else:
                retro = False
            sky[g] = (round(lon, 6), retro)
        return sky

    def get_transits(
        self, birth_utc_iso: str, lat: float, lon: float, target_date: str
    ) -> TransitSnapshot:
        chart = self.get_natal_chart(birth_utc_iso, lat, lon)
        lagna_idx = SIGN_IDX[chart["lagna_sign"]]
        moon_idx = SIGN_IDX[chart["moon_sign"]]
        planets: dict[Graha, TransitPlanetState] = {}
        for g, (lg, retro) in self._sky(target_date).items():
            sign = _sign_of(lg)
            si = SIGN_IDX[sign]
            planets[g] = {  # type: ignore[index]
                "sign": sign, "longitude_deg": lg,
                "house_from_lagna": (si - lagna_idx) % 12 + 1,
                "house_from_moon": (si - moon_idx) % 12 + 1,
                "retrograde": retro,
                "sav_bindus": chart["ashtakavarga_sarva"][sign],
                "bav_bindus": chart["ashtakavarga_bhinna"].get(g, {}).get(sign, 0),
            }
        return {"date": target_date[:10], "planets": planets}


# --------------------------------------------------------------------------
# Shuffled-chart alignment (LLD 5.1)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class BirthRef:
    person_id: str
    birth_utc_iso: str
    lat: float
    lon: float

    @property
    def birth_date(self) -> datetime.date:
        return datetime.date.fromisoformat(self.birth_utc_iso[:10])


class WindowAstroContext(TypedDict):
    mode: Literal["real", "shuffled"]
    chart: NatalChart
    dasha: DashaInterval | None
    transits: TransitSnapshot
    eval_date: str


def shifted_date(midpoint: str, person: BirthRef, partner: BirthRef) -> str:
    """midpoint + (partner.birth_date - person.birth_date): same age in days."""
    d = datetime.date.fromisoformat(midpoint[:10])
    return (d + (partner.birth_date - person.birth_date)).isoformat()


def window_astro_context(
    engine: AstroEngine, person: BirthRef, midpoint: str, partner: BirthRef | None = None
) -> WindowAstroContext:
    """Real mode uses ``person`` at ``midpoint``; shuffled mode evaluates ``partner``
    (chart, dashas, transits) at the date giving the same age in days."""
    subject = person if partner is None else partner
    eval_date = midpoint[:10] if partner is None else shifted_date(midpoint, person, partner)
    args = (subject.birth_utc_iso, subject.lat, subject.lon)
    chart = engine.get_natal_chart(*args)
    ivs = engine.get_dashas(*args, eval_date, eval_date)
    return {
        "mode": "real" if partner is None else "shuffled",
        "chart": chart,
        "dasha": ivs[0] if ivs else None,
        "transits": engine.get_transits(*args, eval_date),
        "eval_date": eval_date,
    }


@dataclass
class ToolContext:
    """Engine tools for an LLM-agent runner, with the same partner substitution
    and date shift as ``window_astro_context``. Dates passed in are in the
    person's frame; the returned data is in the evaluated subject's frame."""

    engine: AstroEngine
    person: BirthRef
    partner: BirthRef | None = None

    def _subject(self) -> BirthRef:
        return self.person if self.partner is None else self.partner

    def _date(self, d: str) -> str:
        if self.partner is None:
            return d[:10]
        return shifted_date(d, self.person, self.partner)

    def natal_chart(self) -> NatalChart:
        b = self._subject()
        return self.engine.get_natal_chart(b.birth_utc_iso, b.lat, b.lon)

    def dashas(self, start_date: str, end_date: str) -> list[DashaInterval]:
        b = self._subject()
        return self.engine.get_dashas(
            b.birth_utc_iso, b.lat, b.lon, self._date(start_date), self._date(end_date)
        )

    def transits(self, target_date: str) -> TransitSnapshot:
        b = self._subject()
        return self.engine.get_transits(b.birth_utc_iso, b.lat, b.lon, self._date(target_date))
