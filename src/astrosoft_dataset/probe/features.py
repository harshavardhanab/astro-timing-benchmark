"""Deterministic feature extractor (LLD 5.2).

One fixed-order numeric vector per (person, candidate window, target), built
purely from a ``WindowAstroContext`` plus four control covariates that come from
function arguments (the real person), never from the chart.

Plain Python on purpose: it is called about a million times and feeds LightGBM.
No NaN/inf/None is ever emitted. Conventions for missing values:

* ``None`` strengths (shadbala, vimsopaka, SAV/BAV bindus) -> ``-1.0``.
* ``ctx["dasha"] is None``: every dasha-dependent categorical or 1..12-range
  feature is ``-1``; every flag, hemming value, dignity ordinal and dignity delta
  is ``0``; dasha shadbala is ``-1.0``.
* Time-based upagraha houses are ``-1`` (and their interaction flags ``0``) when
  ``upagrahas_time_available`` is False.
"""

from __future__ import annotations

from ..eval.astro_protocol import (
    DIGNITY_ORD,
    GRAHAS,
    NAKSHATRAS,
    SIGN_IDX,
    SIGN_LORDS,
    SIGNS,
    UPAGRAHA_NAMES,
    NatalChart,
    WindowAstroContext,
)
from ..eval.domains import DOMAIN_KARAKAS, STABLE_LAGNA_VARGAS

# --------------------------------------------------------------------------
# Static tables
# --------------------------------------------------------------------------

_NAK_IDX = {n: i for i, n in enumerate(NAKSHATRAS)}
_G = tuple(g.lower() for g in GRAHAS)
_UP = tuple(u.lower() for u in UPAGRAHA_NAMES)
_TIME_BASED_UP = frozenset(UPAGRAHA_NAMES[:6])  # Gulika..Ardhaprahara
_DUSTHANA = (6, 8, 12)
_KENDRA = (1, 4, 7, 10)

_EXALT = {"Sun": "Aries", "Moon": "Taurus", "Mars": "Capricorn", "Mercury": "Virgo",
          "Jupiter": "Cancer", "Venus": "Pisces", "Saturn": "Libra",
          "Rahu": "Taurus", "Ketu": "Scorpio"}
_DEBIL = {g: SIGNS[(SIGN_IDX[s] + 6) % 12] for g, s in _EXALT.items()}

# Parashara naisargika maitri: graha -> (friends, enemies); everything else neutral.
_FRIENDS = {
    "Sun": ("Moon", "Mars", "Jupiter"), "Moon": ("Sun", "Mercury"),
    "Mars": ("Sun", "Moon", "Jupiter"), "Mercury": ("Sun", "Venus"),
    "Jupiter": ("Sun", "Moon", "Mars"), "Venus": ("Mercury", "Saturn"),
    "Saturn": ("Mercury", "Venus"),
}
_ENEMIES = {
    "Sun": ("Venus", "Saturn"), "Moon": (), "Mars": ("Mercury",),
    "Mercury": ("Moon",), "Jupiter": ("Mercury", "Venus"),
    "Venus": ("Sun", "Moon"), "Saturn": ("Sun", "Moon", "Mars"),
}


def _build_dignity_table() -> dict[str, tuple[int, ...]]:
    table: dict[str, tuple[int, ...]] = {}
    for g in GRAHAS:
        row = []
        for sign in SIGNS:
            if _EXALT[g] == sign:
                v = DIGNITY_ORD["exalted"]
            elif _DEBIL[g] == sign:
                v = DIGNITY_ORD["debilitated"]
            elif g in _FRIENDS or g in _ENEMIES:
                lord = SIGN_LORDS[sign]
                if lord == g:
                    v = DIGNITY_ORD["own"]
                elif lord in _FRIENDS.get(g, ()):
                    v = DIGNITY_ORD["friendly"]
                elif lord in _ENEMIES.get(g, ()):
                    v = DIGNITY_ORD["enemy"]
                else:
                    v = DIGNITY_ORD["neutral"]
            else:  # Rahu / Ketu
                v = DIGNITY_ORD["neutral"]
            row.append(v)
        table[g] = tuple(row)
    return table


# Sign-based dignity ordinal: _SIGN_DIGNITY[graha][sign_index].
_SIGN_DIGNITY = _build_dignity_table()

# Whole-sign transit aspect offsets (house distance - 1) from a planet's house.
_JUP_OFFSETS = frozenset({0, 4, 6, 8})   # occupy, 5th, 7th, 9th
_SAT_OFFSETS = frozenset({0, 2, 6, 9})   # occupy, 3rd, 7th, 10th
_NAV_START = (0, 9, 6, 3)                # Aries/Capricorn/Libra/Cancer by element


def _angdist(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return d if d <= 180.0 else 360.0 - d


def navamsha_sign_index(longitude_deg: float) -> int:
    """Standard navamsha sign (0..11) of a sidereal longitude."""
    lon = longitude_deg % 360.0
    s = int(lon // 30.0)
    k = int((lon - s * 30.0) * 3.0 // 10.0)
    if k > 8:
        k = 8
    return (_NAV_START[s % 4] + k) % 12


def lord_64th_navamsha(chart: NatalChart) -> str:
    """Lord of the navamsha sign at Moon longitude + 210 degrees (63 navamshas)."""
    point = (chart["planets"]["Moon"]["longitude_deg"] + 210.0) % 360.0
    return SIGN_LORDS[SIGNS[navamsha_sign_index(point)]]


# --------------------------------------------------------------------------
# Feature names
# --------------------------------------------------------------------------

CONTROL_FEATURES: tuple[str, ...] = ("age_mid", "age_mid_sq", "gender_is_male", "birth_year")

_N_LAGNA_MOON = ("lagna_sign", "moon_sign", "moon_nakshatra", "navamsha_lagna", "is_waxing_moon")
# NOTE: the per-graha ``moon_sign`` would collide with the natal ``moon_sign``
# (same value), so it is emitted once, in the Lagna & Moon group.
_N_GRAHAS = tuple(
    f"{g}_{s}" for g in _G for s in (
        "house", "sign", "dignity_ord", "retro", "combustion_proximity",
        "d9_sign", "is_func_benefic", "shadbala_rupa", "vimsopaka")
    if f"{g}_{s}" != "moon_sign"
)
_N_LORDS = tuple(f"lord_of_{h}_{s}" for h in range(1, 13) for s in ("placed_house", "dignity_ord"))
_N_UP_NATAL = ("upagrahas_time_available",) + tuple(f"{u}_house" for u in _UP)
_N_YOGAS = ("yoga_count", "has_raja_yoga", "has_dhana_yoga", "has_gajakesari",
            "has_viparita_raja", "dares_total_signals", "dares_arishta_threat_count",
            "dares_arishta_protection_count")

_W_DASHA = (
    "md_planet", "ad_planet", "md_natal_house", "ad_natal_house", "md_dignity_ord",
    "ad_dignity_ord", "md_shadbala", "ad_shadbala", "md_is_func_benefic",
    "ad_is_func_benefic", "md_ad_house_dist", "md_in_kendra", "md_in_dusthana",
    "ad_in_dusthana", "md_or_ad_is_maraka",
    "md_ad_conjunct_or_mutual_aspect", "md_dispositor_dignity_ord",
    "ad_dispositor_dignity_ord", "md_is_yogakaraka", "ad_is_yogakaraka", "md_or_ad_mks",
    "md_or_ad_mrityu_bhaga", "md_or_ad_gandanta", "md_or_ad_pushkara",
    "md_or_ad_planetary_war", "md_or_ad_neechabhanga", "md_or_ad_parivartana",
    "md_is_64th_navamsha_lord", "ad_is_64th_navamsha_lord", "md_conjunct_domain_karaka",
    "ad_conjunct_domain_karaka",
    "md_house_hemming", "ad_house_hemming", "md_or_ad_in_dares_rajayoga",
    "md_or_ad_in_dares_dhana", "md_or_ad_in_dares_arishta_threat",
    "md_or_ad_in_dares_arishta_protection",
)
_W_D9 = ("d9_md_dignity_ord", "d9_ad_dignity_ord", "d9_md_dignity_delta",
         "d9_ad_dignity_delta", "d9_md_vargottama", "d9_ad_vargottama",
         "d9_md_in_dusthana", "d9_ad_in_dusthana")
_SLOW = ("saturn", "jupiter", "rahu", "ketu")
_W_TRANSIT = tuple(
    f"tr_{t}_{s}" for t in _SLOW for s in ("from_lagna", "from_moon", "sav_bindus", "retro")
) + (
    "tr_saturn_bav_bindus", "tr_jupiter_bav_bindus", "sade_sati_flag", "kantaka_shani_flag",
    "ashtama_shani_flag", "jupiter_benefic_from_moon", "rahu_ketu_1_7_axis",
    "tr_md_or_ad_over_target_or_lord", "tr_saturn_orb_to_moon_deg",
    "tr_saturn_orb_to_lagna_deg", "tr_jupiter_orb_to_lagna_deg", "tr_slow_exact_hit_md_or_ad",
)
_W_TARGET = (
    "md_rules_target", "ad_rules_target", "md_in_target", "ad_in_target", "md_aspects_target",
    "ad_aspects_target", "target_sav_bindus", "target_lord_dignity_ord",
    "target_lord_in_dusthana", "target_bhava_hemming", "target_in_dares_rajayoga",
    "target_in_dares_dhana", "target_in_dares_arishta_threat", "tr_jupiter_on_target_or_lord",
    "tr_saturn_on_target_or_lord", "double_transit_target_house",
    "double_transit_target_or_lord", "tr_rahu_on_target_or_lord",
)
_W_TV = ("tv_md_dignity_ord", "tv_ad_dignity_ord", "tv_md_vargottama", "tv_ad_vargottama",
         "tv_target_lord_dignity_ord", "tv_md_ad_sign_dist", "tv_md_house", "tv_ad_house")
_UP4 = ("gulika", "mandi", "mrityu", "yamaghantaka")
_UP4B = ("kala", "ardhaprahara", "dhooma", "vyatipata")
_W_UP = (
    tuple(f"md_conjunct_{u}" for u in _UP4) + tuple(f"ad_conjunct_{u}" for u in _UP4)
    + tuple(f"md_or_ad_conjunct_{u}" for u in _UP4B)
    + ("tr_saturn_on_gulika_or_mandi", "tr_jupiter_on_gulika_or_mandi",
       "tr_rahu_on_gulika_or_mandi", "tr_saturn_on_mrityu",
       "gulika_in_target_bhava", "mandi_in_target_bhava", "mrityu_in_target_bhava")
)

STATIC_FEATURES: tuple[str, ...] = _N_LAGNA_MOON + _N_GRAHAS + _N_LORDS + _N_UP_NATAL + _N_YOGAS
WINDOW_FEATURES: tuple[str, ...] = _W_DASHA + _W_D9 + _W_TRANSIT + _W_TARGET + _W_TV + _W_UP
FEATURE_NAMES: tuple[str, ...] = CONTROL_FEATURES + STATIC_FEATURES + WINDOW_FEATURES

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "Control covariates": CONTROL_FEATURES,
    "Natal Lagna & Moon": _N_LAGNA_MOON,
    "Natal 9 Grahas": _N_GRAHAS,
    "House Lordships": _N_LORDS,
    "Active Dasha": _W_DASHA,
    "Universal D9 Validation": _W_D9,
    "Gochara Transits + BAV + Orbs": _W_TRANSIT,
    "Target-Bhava Activation, Hemming & Double Transit": _W_TARGET,
    "Target-Varga Activation": _W_TV,
    "Upagrahas": _N_UP_NATAL + _W_UP,
    "Natal Yogas & D.A.R.E.S. Summary": _N_YOGAS,
}

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "lagna_sign", "moon_sign", "moon_nakshatra", "navamsha_lagna",
    *(f"{g}_sign" for g in _G if g != "moon"), *(f"{g}_d9_sign" for g in _G),
    "md_planet", "ad_planet",
)

_GI = {g: i for i, g in enumerate(GRAHAS)}

# Dasha-None defaults (see module docstring).
_DASHA_M1 = frozenset({"md_planet", "ad_planet", "md_natal_house", "ad_natal_house",
                       "md_ad_house_dist"})
_DASHA_NONE = [
    -1 if n in _DASHA_M1 else (-1.0 if n in ("md_shadbala", "ad_shadbala") else 0)
    for n in _W_DASHA
]
_TV_NONE_M1 = frozenset({"tv_md_ad_sign_dist", "tv_md_house", "tv_ad_house"})


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _strength(v) -> float:
    return -1.0 if v is None else float(v)


def _upagraha_houses(chart: NatalChart) -> list[int]:
    """Natal upagraha houses in UPAGRAHA_NAMES order; -1 when unavailable."""
    avail = chart["upagrahas_time_available"]
    ups = chart["upagrahas"]
    out = []
    for name in UPAGRAHA_NAMES:
        u = ups.get(name)
        if u is None or (not avail and name in _TIME_BASED_UP):
            out.append(-1)
        else:
            out.append(u["house"])
    return out


def _hits(h: int, j: int, offsets) -> bool:
    return (h - j) % 12 in offsets


# --------------------------------------------------------------------------
# Public extractors
# --------------------------------------------------------------------------

def control_features(*, age_mid: float, gender: str, birth_year: int) -> list[float]:
    male = 1 if str(gender).strip().lower() in ("m", "male") else 0
    return [float(age_mid), float(age_mid) * float(age_mid), male, float(birth_year)]


def static_features(chart: NatalChart) -> list[float]:
    """Features that depend only on the natal chart (caller may memoise)."""
    planets = chart["planets"]
    nav = chart["navamsha_signs"]
    fben = chart["functional_benefics"]
    fmal = chart["functional_malefics"]
    lagna_idx = SIGN_IDX[chart["lagna_sign"]]

    out: list[float] = [
        lagna_idx,
        SIGN_IDX[chart["moon_sign"]],
        _NAK_IDX.get(chart["moon_nakshatra"], -1),
        SIGN_IDX[chart["navamsha_lagna"]],
        1 if chart["is_waxing_moon"] else 0,
    ]
    ap = out.append
    for g in GRAHAS:
        p = planets[g]
        ap(p["house"])
        if g != "Moon":
            ap(SIGN_IDX[p["sign"]])
        ap(DIGNITY_ORD[p["dignity"]])
        ap(1 if p["retrograde"] else 0)
        ap(float(p["combustion_proximity"]))
        ap(SIGN_IDX[nav[g]])
        ap(1 if g in fben else (-1 if g in fmal else 0))
        ap(_strength(p["shadbala_rupa"]))
        ap(_strength(p["vimsopaka_shodashavarga"]))
    for h in range(1, 13):
        lp = planets[SIGN_LORDS[SIGNS[(lagna_idx + h - 1) % 12]]]
        ap(lp["house"])
        ap(DIGNITY_ORD[lp["dignity"]])
    ap(1 if chart["upagrahas_time_available"] else 0)
    out.extend(_upagraha_houses(chart))

    ys = [y.lower() for y in chart["yogas"]]
    dp = chart["dares_planets"]
    dh = chart["dares_houses"]
    total = 0
    for v in dp.values():
        total += len(v)
    for v in dh.values():
        total += len(v)
    threat = len(dp.get("arishta_threats", ())) + len(dh.get("arishta_threats", ()))
    protect = len(dp.get("arishta_protections", ())) + len(dh.get("arishta_protections", ()))
    ap(len(ys))
    ap(1 if any("raja" in y and "viparita" not in y for y in ys) else 0)
    ap(1 if any("dhana" in y for y in ys) else 0)
    ap(1 if any("gajakesari" in y or "gaja_kesari" in y for y in ys) else 0)
    ap(1 if any("viparita" in y for y in ys) else 0)
    ap(total)
    ap(threat)
    ap(protect)
    return out


def window_features(
    ctx: WindowAstroContext,
    *,
    target_bhavas: tuple[int, ...],
    target_varga: str,
    domain_id: str | None,
) -> list[float]:
    """Features depending on the window and/or target (see module docstring)."""
    chart = ctx["chart"]
    planets = chart["planets"]
    tr = ctx["transits"]["planets"]
    dasha = ctx["dasha"]
    lagna_idx = SIGN_IDX[chart["lagna_sign"]]
    nav = chart["navamsha_signs"]
    hem = chart["house_hemming"]
    dares_p = chart["dares_planets"]
    dares_h = chart["dares_houses"]
    uph = _upagraha_houses(chart)

    tb = target_bhavas
    hp = tb[0]  # primary target house
    hp_sign = SIGNS[(lagna_idx + hp - 1) % 12]
    lord_t = SIGN_LORDS[hp_sign]
    lord_p = planets[lord_t]
    lord_house = lord_p["house"]

    t_sat, t_jup = tr["Saturn"], tr["Jupiter"]
    t_rahu, t_ketu = tr["Rahu"], tr["Ketu"]
    sat_h, jup_h = t_sat["house_from_lagna"], t_jup["house_from_lagna"]
    rahu_h, ketu_h = t_rahu["house_from_lagna"], t_ketu["house_from_lagna"]

    def on_target_or_lord(h: int) -> bool:
        return h == hp or h == lord_house

    out: list[float] = []
    ap = out.append

    if dasha is None:
        md = ad = None
        out.extend(_DASHA_NONE)
    else:
        md, ad = dasha["md"], dasha["ad"]
        pm, pa = planets[md], planets[ad]
        mh, ah = pm["house"], pa["house"]
        fben, fmal = chart["functional_benefics"], chart["functional_malefics"]
        ks = DOMAIN_KARAKAS.get(domain_id, ()) if domain_id is not None else ()
        lord64 = lord_64th_navamsha(chart)

        def karaka_conj(g: str, h: int) -> int:
            if g in ks:
                return 1
            for k in ks:
                if planets[k]["house"] == h:
                    return 1
            return 0

        ap(_GI[md])
        ap(_GI[ad])
        ap(mh)
        ap(ah)
        ap(DIGNITY_ORD[pm["dignity"]])
        ap(DIGNITY_ORD[pa["dignity"]])
        ap(_strength(pm["shadbala_rupa"]))
        ap(_strength(pa["shadbala_rupa"]))
        ap(1 if md in fben else (-1 if md in fmal else 0))
        ap(1 if ad in fben else (-1 if ad in fmal else 0))
        ap((ah - mh) % 12 + 1)
        ap(1 if mh in _KENDRA else 0)
        ap(1 if mh in _DUSTHANA else 0)
        ap(1 if ah in _DUSTHANA else 0)
        ap(1 if (pm["is_maraka"] or pa["is_maraka"]) else 0)
        ap(1 if (mh == ah or ah in pm["aspects_houses"] and mh in pa["aspects_houses"]) else 0)
        ap(DIGNITY_ORD[planets[SIGN_LORDS[pm["sign"]]]["dignity"]])
        ap(DIGNITY_ORD[planets[SIGN_LORDS[pa["sign"]]]["dignity"]])
        ap(1 if pm["is_yogakaraka"] else 0)
        ap(1 if pa["is_yogakaraka"] else 0)
        ap(1 if (pm["mks"] or pa["mks"]) else 0)
        ap(1 if (pm["mrityu_bhaga"] or pa["mrityu_bhaga"]) else 0)
        ap(1 if (pm["is_gandanta"] or pa["is_gandanta"]) else 0)
        ap(1 if (pm["pushkara"] or pa["pushkara"]) else 0)
        ap(1 if (pm["is_in_planetary_war"] or pa["is_in_planetary_war"]) else 0)
        nb = chart["neechabhanga_planets"]
        ap(1 if (md in nb or ad in nb) else 0)
        pv = chart["parivartana_planets"]
        ap(1 if (md in pv or ad in pv) else 0)
        ap(1 if md == lord64 else 0)
        ap(1 if ad == lord64 else 0)
        ap(karaka_conj(md, mh))
        ap(karaka_conj(ad, ah))
        ap(hem.get(mh, 0))
        ap(hem.get(ah, 0))
        ap(1 if (md in dares_p.get("rajayoga", ()) or ad in dares_p.get("rajayoga", ())) else 0)
        ap(1 if (md in dares_p.get("dhana", ()) or ad in dares_p.get("dhana", ())) else 0)
        th = dares_p.get("arishta_threats", ())
        ap(1 if (md in th or ad in th) else 0)
        pr = dares_p.get("arishta_protections", ())
        ap(1 if (md in pr or ad in pr) else 0)

    # ---- Universal D9 validation ---------------------------------------
    if dasha is None:
        out.extend((0, 0, 0, 0, 0, 0, 0, 0))
    else:
        pm, pa = planets[md], planets[ad]
        ms, as_ = SIGN_IDX[nav[md]], SIGN_IDX[nav[ad]]
        dm = _SIGN_DIGNITY[md][ms]
        da = _SIGN_DIGNITY[ad][as_]
        ap(dm)
        ap(da)
        ap(dm - DIGNITY_ORD[pm["dignity"]])
        ap(da - DIGNITY_ORD[pa["dignity"]])
        ap(1 if ms == SIGN_IDX[pm["sign"]] else 0)
        ap(1 if as_ == SIGN_IDX[pa["sign"]] else 0)
        # D9 house of the dasha lords counted from the D9 lagna.
        nl = SIGN_IDX[chart["navamsha_lagna"]]
        ap(1 if (ms - nl) % 12 + 1 in _DUSTHANA else 0)
        ap(1 if (as_ - nl) % 12 + 1 in _DUSTHANA else 0)

    # ---- Gochara transits ----------------------------------------------
    for t in (t_sat, t_jup, t_rahu, t_ketu):
        ap(t["house_from_lagna"])
        ap(t["house_from_moon"])
        ap(_strength(t["sav_bindus"]))
        ap(1 if t["retrograde"] else 0)
    ap(_strength(t_sat["bav_bindus"]))
    ap(_strength(t_jup["bav_bindus"]))
    sat_m = t_sat["house_from_moon"]
    ap(1 if sat_m in (12, 1, 2) else 0)
    ap(1 if sat_m == 4 else 0)
    ap(1 if sat_m == 8 else 0)
    ap(1 if t_jup["house_from_moon"] in (2, 5, 7, 9, 11) else 0)
    ap(1 if (rahu_h in (1, 7) or ketu_h in (1, 7)) else 0)
    moon_lon = planets["Moon"]["longitude_deg"]
    lagna_lon = chart["lagna_deg"]
    sat_lon, jup_lon = t_sat["longitude_deg"], t_jup["longitude_deg"]
    if dasha is None:
        ap(0)
    else:
        ap(1 if (on_target_or_lord(tr[md]["house_from_lagna"])
                 or on_target_or_lord(tr[ad]["house_from_lagna"])) else 0)
    ap(_angdist(sat_lon, moon_lon))
    ap(_angdist(sat_lon, lagna_lon))
    ap(_angdist(jup_lon, lagna_lon))
    if dasha is None:
        ap(0)
    else:
        mlon, alon = planets[md]["longitude_deg"], planets[ad]["longitude_deg"]
        hit = 0
        for t in (t_sat, t_jup, t_rahu, t_ketu):
            tl = t["longitude_deg"]
            if _angdist(tl, mlon) <= 5.0 or _angdist(tl, alon) <= 5.0:
                hit = 1
                break
        ap(hit)

    # ---- Target-bhava activation, hemming, double transit --------------
    if dasha is None:
        out.extend((0, 0, 0, 0, 0, 0))
    else:
        pm, pa = planets[md], planets[ad]
        mr, ar = pm["rules_houses"], pa["rules_houses"]
        ma, aa = pm["aspects_houses"], pa["aspects_houses"]
        ap(1 if any(h in tb for h in mr) else 0)
        ap(1 if any(h in tb for h in ar) else 0)
        ap(1 if pm["house"] in tb else 0)
        ap(1 if pa["house"] in tb else 0)
        ap(1 if any(h in tb for h in ma) else 0)
        ap(1 if any(h in tb for h in aa) else 0)
    ap(_strength(chart["ashtakavarga_sarva"].get(hp_sign)))
    ap(DIGNITY_ORD[lord_p["dignity"]])
    ap(1 if lord_house in _DUSTHANA else 0)
    ap(hem.get(hp, 0))
    ap(1 if hp in dares_h.get("rajayoga", ()) else 0)
    ap(1 if hp in dares_h.get("dhana", ()) else 0)
    ap(1 if hp in dares_h.get("arishta_threats", ()) else 0)
    ap(1 if on_target_or_lord(jup_h) else 0)
    ap(1 if on_target_or_lord(sat_h) else 0)
    j_hp = _hits(hp, jup_h, _JUP_OFFSETS)
    s_hp = _hits(hp, sat_h, _SAT_OFFSETS)
    ap(1 if (j_hp and s_hp) else 0)
    j_any = j_hp or _hits(lord_house, jup_h, _JUP_OFFSETS)
    s_any = s_hp or _hits(lord_house, sat_h, _SAT_OFFSETS)
    ap(1 if (j_any and s_any) else 0)
    ap(1 if on_target_or_lord(rahu_h) else 0)

    # ---- Target-varga activation ---------------------------------------
    vg = chart["vargas"].get(target_varga)
    if vg is None:
        out.extend(-1 if n in _TV_NONE_M1 else 0 for n in _W_TV)
    else:
        ps = vg["planet_signs"]
        tl_dig = _SIGN_DIGNITY[lord_t][SIGN_IDX[ps[lord_t]]]
        stable = target_varga in STABLE_LAGNA_VARGAS
        vl = SIGN_IDX[vg["lagna_sign"]] if stable else 0
        if dasha is None:
            out.extend((0, 0, 0, 0, tl_dig, -1, -1, -1))
        else:
            ms, as_ = SIGN_IDX[ps[md]], SIGN_IDX[ps[ad]]
            ap(_SIGN_DIGNITY[md][ms])
            ap(_SIGN_DIGNITY[ad][as_])
            ap(1 if ms == SIGN_IDX[planets[md]["sign"]] else 0)
            ap(1 if as_ == SIGN_IDX[planets[ad]["sign"]] else 0)
            ap(tl_dig)
            ap((as_ - ms) % 12 + 1)
            ap((ms - vl) % 12 + 1 if stable else -1)
            ap((as_ - vl) % 12 + 1 if stable else -1)

    # ---- Upagraha window interactions ----------------------------------
    uh = dict(zip(_UP, uph))
    if dasha is None:
        out.extend((0,) * 12)
    else:
        mh, ah = planets[md]["house"], planets[ad]["house"]
        for u in _UP4:
            ap(1 if uh[u] == mh else 0)
        for u in _UP4:
            ap(1 if uh[u] == ah else 0)
        for u in _UP4B:
            x = uh[u]
            ap(1 if (x == mh or x == ah) else 0)
    gh, mah, mrh = uh["gulika"], uh["mandi"], uh["mrityu"]

    def on_gm(h: int) -> int:
        return 1 if (h == gh or h == mah) and h != -1 else 0

    ap(on_gm(sat_h))
    ap(on_gm(jup_h))
    ap(on_gm(rahu_h))
    ap(1 if sat_h == mrh and mrh != -1 else 0)
    ap(1 if gh != -1 and gh in tb else 0)
    ap(1 if mah != -1 and mah in tb else 0)
    ap(1 if mrh != -1 and mrh in tb else 0)
    return out


def extract_features(
    ctx: WindowAstroContext,
    *,
    age_mid: float,
    gender: str,
    birth_year: int,
    target_bhavas: tuple[int, ...],
    target_varga: str,
    domain_id: str | None,
) -> list[float]:
    """Full vector in ``FEATURE_NAMES`` order (static part recomputed each call, ~7 us)."""
    out = control_features(age_mid=age_mid, gender=gender, birth_year=birth_year)
    out.extend(static_features(ctx["chart"]))
    out.extend(window_features(
        ctx, target_bhavas=target_bhavas, target_varga=target_varga, domain_id=domain_id))
    return out
