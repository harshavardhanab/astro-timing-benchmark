import copy
import datetime
import hashlib
import math
import unittest

from astrosoft_dataset.eval.astro_protocol import (
    GRAHAS, SIGN_LORDS, SIGNS, BirthRef, MockAstroEngine, window_astro_context,
)
from astrosoft_dataset.eval.domains import DOMAIN_BHAVAS, EVENT_TYPE_TO_VARGA
from astrosoft_dataset.probe import features as F
from astrosoft_dataset.probe.features import (
    CATEGORICAL_FEATURES, CONTROL_FEATURES, FEATURE_GROUPS, FEATURE_NAMES,
    STATIC_FEATURES, WINDOW_FEATURES, control_features, extract_features,
    lord_64th_navamsha, static_features, window_features,
)

ENGINE = MockAstroEngine()
NAME_SHA256 = "8d914419361f81cb755faeb3ae852b7483901c0b7abad8ba42b3d213941352ac"
KW = dict(age_mid=33.5, gender="male", birth_year=1980)
TGT = dict(target_bhavas=(10, 11, 6), target_varga="D10", domain_id="career_10h")


def person(i: int) -> BirthRef:
    d = datetime.date(1950, 1, 1) + datetime.timedelta(days=397 * i + 11)
    return BirthRef(f"p{i}", f"{d.isoformat()}T{(i * 7) % 24:02d}:{(i * 13) % 60:02d}:00Z",
                    10.0 + i % 40, 70.0 + i % 30)


def ctx_for(i: int, years: float = 30.0, partner: BirthRef | None = None):
    p = person(i)
    mid = (p.birth_date + datetime.timedelta(days=int(years * 365.25))).isoformat()
    return window_astro_context(ENGINE, p, mid, partner)


def fx(ctx, **over):
    d = {**KW, **TGT, **over}
    return dict(zip(FEATURE_NAMES, extract_features(ctx, **d)))


def hand_ctx(md="Jupiter", ad="Saturn", lagna="Aries", planet_over=None, transit_over=None):
    """Mock-derived context with fields overridden for exact checks."""
    ctx = copy.deepcopy(ctx_for(3))
    ch = ctx["chart"]
    ch["lagna_sign"] = lagna
    ch["lagna_deg"] = SIGNS.index(lagna) * 30 + 5.0
    ctx["dasha"] = {"md": md, "ad": ad, "pd": None, "start_date": "2000-01-01",
                    "end_date": "2001-01-01"}
    for g, over in (planet_over or {}).items():
        ch["planets"][g].update(over)
    for g, over in (transit_over or {}).items():
        ctx["transits"]["planets"][g].update(over)
    return ctx


class TestNames(unittest.TestCase):
    def test_unique_and_lengths(self):
        self.assertEqual(len(FEATURE_NAMES), len(set(FEATURE_NAMES)))
        self.assertEqual(FEATURE_NAMES, CONTROL_FEATURES + STATIC_FEATURES + WINDOW_FEATURES)
        ctx = ctx_for(1)
        self.assertEqual(len(control_features(**KW)), len(CONTROL_FEATURES))
        self.assertEqual(len(static_features(ctx["chart"])), len(STATIC_FEATURES))
        self.assertEqual(len(window_features(ctx, **TGT)), len(WINDOW_FEATURES))
        self.assertEqual(len(extract_features(ctx, **KW, **TGT)), len(FEATURE_NAMES))

    def test_stable_names(self):
        self.assertEqual(len(FEATURE_NAMES), 248)
        digest = hashlib.sha256("\n".join(FEATURE_NAMES).encode()).hexdigest()
        self.assertEqual(digest, NAME_SHA256)

    def test_groups(self):
        counts = {k: len(v) for k, v in FEATURE_GROUPS.items()}
        self.assertEqual(counts["Control covariates"], 4)
        self.assertEqual(counts["Natal Lagna & Moon"], 5)
        self.assertEqual(counts["House Lordships"], 24)
        self.assertEqual(counts["Active Dasha"], 37)
        self.assertEqual(counts["Universal D9 Validation"], 8)
        self.assertEqual(counts["Gochara Transits + BAV + Orbs"], 28)
        self.assertEqual(counts["Target-Varga Activation"], 8)
        self.assertEqual(counts["Upagrahas"], 28)
        flat = [n for v in FEATURE_GROUPS.values() for n in v]
        self.assertEqual(sorted(flat), sorted(FEATURE_NAMES))
        self.assertTrue(set(CATEGORICAL_FEATURES) <= set(FEATURE_NAMES))

    def test_llm_named_features_exist(self):
        names = set(FEATURE_NAMES)
        must = [
            "lagna_sign", "moon_nakshatra", "navamsha_lagna", "is_waxing_moon",
            "sun_house", "rahu_d9_sign", "ketu_vimsopaka", "saturn_combustion_proximity",
            "lord_of_1_placed_house", "lord_of_12_dignity_ord", "md_planet", "ad_planet",
            "md_or_ad_in_dares_arishta_protection", "md_is_64th_navamsha_lord",
            "d9_ad_in_dusthana", "tr_ketu_sav_bindus", "tr_slow_exact_hit_md_or_ad",
            "double_transit_target_or_lord", "tv_ad_house", "upagrahas_time_available",
            "vyatipata_house", "md_conjunct_yamaghantaka", "ad_conjunct_gulika",
            "md_or_ad_conjunct_ardhaprahara", "tr_saturn_on_mrityu", "mrityu_in_target_bhava",
            "dares_arishta_protection_count", "age_mid_sq", "birth_year", "gender_is_male",
        ]
        for n in must:
            self.assertIn(n, names)


class TestValues(unittest.TestCase):
    def test_determinism(self):
        ctx = ctx_for(5)
        a = extract_features(ctx, **KW, **TGT)
        b = extract_features(copy.deepcopy(ctx), **KW, **TGT)
        self.assertEqual(a, b)

    def test_no_nan_and_ranges(self):
        n = 0
        for i in range(60):
            for k, (domain, bh) in enumerate(DOMAIN_BHAVAS.items()):
                for varga in {"D9", "D10", "D30", "D7", "D2"}:
                    ctx = ctx_for(i, years=15.0 + (i * 3 + k) % 60)
                    if (i + k) % 5 == 0:
                        ctx["dasha"] = None
                    if (i + k) % 7 == 0:
                        ctx = copy.deepcopy(ctx)
                        ctx["chart"]["upagrahas_time_available"] = False
                    vec = extract_features(ctx, **KW, target_bhavas=bh, target_varga=varga,
                                           domain_id=domain if k % 2 else None)
                    d = dict(zip(FEATURE_NAMES, vec))
                    for name, v in d.items():
                        self.assertIsInstance(v, (int, float), name)
                        self.assertNotIsInstance(v, bool, name)
                        self.assertTrue(math.isfinite(v), name)
                        if (name.endswith("_house") and not name.startswith("double")) \
                                or name.endswith("_natal_house") \
                                or name in ("md_ad_house_dist", "tv_md_house", "tv_ad_house") \
                                or name.endswith("_from_lagna") \
                                or (name.startswith("tr_") and name.endswith("_from_moon")):
                            self.assertTrue(v == -1 or 1 <= v <= 12, (name, v))
                        if name.endswith("_sign") or name.endswith("_lagna") and "tr_" not in name:
                            if name != "tv_md_ad_sign_dist":
                                self.assertTrue(0 <= v <= 11, (name, v))
                        if name.endswith("dignity_ord") or name.endswith("dignity_delta"):
                            self.assertTrue(-6 <= v <= 6, (name, v))
                            if name.endswith("dignity_ord"):
                                self.assertTrue(-3 <= v <= 3, (name, v))
                        if name.endswith("hemming") or name.endswith("_is_func_benefic"):
                            self.assertIn(v, (-1, 0, 1), name)
                        if (name.startswith(("md_or_ad_", "has_"))
                                or name.endswith(("_flag", "_target", "_retro", "_vargottama",
                                                  "_in_kendra", "_in_dusthana"))):
                            if "dignity" not in name and "conjunct_domain" not in name:
                                self.assertIn(v, (0, 1), name)
                        if name.startswith("tr_") and name.endswith("_deg"):
                            self.assertTrue(0.0 <= v <= 180.0, name)
                        if name.endswith("combustion_proximity"):
                            self.assertTrue(0.0 <= v <= 1.0, name)
                    n += 1
        self.assertGreater(n, 300)

    def test_dasha_none_defaults(self):
        ctx = ctx_for(2)
        ctx["dasha"] = None
        d = fx(ctx)
        self.assertEqual(d["md_planet"], -1)
        self.assertEqual(d["md_natal_house"], -1)
        self.assertEqual(d["md_dignity_ord"], 0)
        self.assertEqual(d["md_in_kendra"], 0)
        self.assertEqual(d["tv_md_house"], -1)
        self.assertEqual(d["tr_slow_exact_hit_md_or_ad"], 0)
        self.assertEqual(d["md_conjunct_gulika"], 0)

    def test_upagraha_unavailable(self):
        ctx = hand_ctx()
        ctx["chart"]["upagrahas_time_available"] = False
        d = fx(ctx)
        for u in ("gulika", "mandi", "mrityu", "yamaghantaka", "kala", "ardhaprahara"):
            self.assertEqual(d[f"{u}_house"], -1)
        self.assertGreaterEqual(d["dhooma_house"], 1)
        self.assertEqual(d["gulika_in_target_bhava"], 0)
        self.assertEqual(d["tr_saturn_on_gulika_or_mandi"], 0)
        self.assertEqual(d["md_conjunct_gulika"], 0)
        self.assertEqual(d["upagrahas_time_available"], 0)

    def test_real_vs_shuffled(self):
        p, q = person(1), person(2)
        mid = "2010-05-05"
        real = window_astro_context(ENGINE, p, mid)
        shuf = window_astro_context(ENGINE, p, mid, partner=q)
        a = extract_features(real, **KW, **TGT)
        b = extract_features(shuf, **KW, **TGT)
        n = len(CONTROL_FEATURES)
        self.assertEqual(a[:n], b[:n])
        self.assertNotEqual(a[n:], b[n:])
        self.assertEqual(a[:n], control_features(**KW))
        self.assertEqual(a[:n][2], 1)
        self.assertEqual(control_features(age_mid=2, gender="F", birth_year=1)[2], 0)

    def test_static_follows_chart(self):
        c1, c2 = ctx_for(1), ctx_for(2)
        a1 = extract_features(c1, **KW, **TGT)
        a2 = extract_features(c2, **KW, **TGT)
        self.assertEqual(a1, extract_features(c1, **KW, **TGT))
        self.assertNotEqual(a1, a2)


class TestDignityTable(unittest.TestCase):
    def test_sign_dignity(self):
        t = F._SIGN_DIGNITY
        self.assertEqual(t["Sun"][0], 3)       # Aries exalted
        self.assertEqual(t["Sun"][6], -3)      # Libra debilitated
        self.assertEqual(t["Sun"][4], 2)       # Leo own
        self.assertEqual(t["Sun"][3], 1)       # Cancer: Moon friend
        self.assertEqual(t["Sun"][1], -1)      # Taurus: Venus enemy
        self.assertEqual(t["Sun"][2], 0)       # Gemini: Mercury neutral
        self.assertEqual(t["Rahu"][1], 3)
        self.assertEqual(t["Rahu"][7], -3)
        self.assertEqual(t["Ketu"][7], 3)
        self.assertEqual(t["Ketu"][1], -3)
        self.assertEqual(t["Rahu"][0], 0)
        self.assertEqual(t["Moon"][8], 0)

    def test_64th_navamsha(self):
        ctx = hand_ctx(planet_over={"Moon": {"longitude_deg": 0.0}})
        self.assertEqual(lord_64th_navamsha(ctx["chart"]), "Moon")    # 210 deg -> Scorpio -> Cancer navamsha
        ctx = hand_ctx(planet_over={"Moon": {"longitude_deg": 100.0}})
        self.assertEqual(lord_64th_navamsha(ctx["chart"]), "Saturn")  # 310 deg -> Capricorn
        self.assertEqual(F.navamsha_sign_index(0.0), 0)
        self.assertEqual(F.navamsha_sign_index(31.0), 9)   # Taurus starts at Capricorn
        ctx = hand_ctx(md="Saturn", ad="Venus",
                       planet_over={"Moon": {"longitude_deg": 100.0}})
        d = fx(ctx)
        self.assertEqual(d["md_is_64th_navamsha_lord"], 1)
        self.assertEqual(d["ad_is_64th_navamsha_lord"], 0)


class TestHandBuilt(unittest.TestCase):
    def test_sade_sati_and_shani_flags(self):
        for h, sade, kant, asht in ((12, 1, 0, 0), (1, 1, 0, 0), (2, 1, 0, 0), (3, 0, 0, 0),
                                    (4, 0, 1, 0), (8, 0, 0, 1)):
            d = fx(hand_ctx(transit_over={"Saturn": {"house_from_moon": h}}))
            self.assertEqual((d["sade_sati_flag"], d["kantaka_shani_flag"],
                              d["ashtama_shani_flag"]), (sade, kant, asht), h)

    def test_jupiter_moon_and_axis(self):
        for h in range(1, 13):
            d = fx(hand_ctx(transit_over={"Jupiter": {"house_from_moon": h}}))
            self.assertEqual(d["jupiter_benefic_from_moon"], 1 if h in (2, 5, 7, 9, 11) else 0)
        d = fx(hand_ctx(transit_over={"Rahu": {"house_from_lagna": 4},
                                      "Ketu": {"house_from_lagna": 7}}))
        self.assertEqual(d["rahu_ketu_1_7_axis"], 1)
        d = fx(hand_ctx(transit_over={"Rahu": {"house_from_lagna": 4},
                                      "Ketu": {"house_from_lagna": 10}}))
        self.assertEqual(d["rahu_ketu_1_7_axis"], 0)

    def test_double_transit(self):
        tgt = dict(target_bhavas=(10,))
        # Jupiter aspects 10 from houses 10, 6 (5th), 4 (7th), 2 (9th); Saturn from 10, 8, 4, 1.
        for jh, sh, want in ((6, 8, 1), (2, 1, 1), (4, 4, 1), (10, 10, 1),
                             (3, 8, 0), (6, 3, 0), (7, 12, 0)):
            d = fx(hand_ctx(transit_over={"Jupiter": {"house_from_lagna": jh},
                                          "Saturn": {"house_from_lagna": sh}}), **tgt)
            self.assertEqual(d["double_transit_target_house"], want, (jh, sh))
            self.assertLessEqual(d["double_transit_target_house"], d["double_transit_target_or_lord"])

    def test_double_transit_via_lord(self):
        # Aries lagna: house 10 is Capricorn, lord Saturn; put Saturn natally in house 5.
        ctx = hand_ctx(planet_over={"Saturn": {"house": 5}},
                       transit_over={"Jupiter": {"house_from_lagna": 6},   # 5th aspect to 10
                                     "Saturn": {"house_from_lagna": 5}})   # occupies lord house
        d = fx(ctx, target_bhavas=(10,))
        self.assertEqual(d["double_transit_target_house"], 0)
        self.assertEqual(d["double_transit_target_or_lord"], 1)
        self.assertEqual(d["tr_saturn_on_target_or_lord"], 1)
        self.assertEqual(d["tr_jupiter_on_target_or_lord"], 0)

    def test_vargottama_and_d9(self):
        ctx = hand_ctx(planet_over={"Jupiter": {"sign": "Aries"}})
        ctx["chart"]["navamsha_signs"]["Jupiter"] = "Aries"
        ctx["chart"]["navamsha_signs"]["Saturn"] = "Cancer"
        ctx["chart"]["planets"]["Saturn"]["sign"] = "Leo"
        d = fx(ctx)
        self.assertEqual(d["d9_md_vargottama"], 1)
        self.assertEqual(d["d9_ad_vargottama"], 0)
        self.assertEqual(d["jupiter_d9_sign"], 0)
        # Jupiter in Cancer (D9) is exalted; Saturn in Cancer (Moon-ruled) is an enemy sign.
        ctx["chart"]["navamsha_signs"]["Jupiter"] = "Cancer"
        d = fx(ctx)
        self.assertEqual(d["d9_md_dignity_ord"], 3)
        self.assertEqual(d["d9_ad_dignity_ord"], -1)
        self.assertEqual(d["d9_md_vargottama"], 0)
        # target varga vargottama on D10
        ctx["chart"]["vargas"]["D10"]["planet_signs"]["Jupiter"] = "Aries"
        self.assertEqual(fx(ctx)["tv_md_vargottama"], 1)

    def test_md_ad_house_dist_and_conjunction(self):
        ctx = hand_ctx(planet_over={"Jupiter": {"house": 10, "aspects_houses": [2]},
                                    "Saturn": {"house": 3, "aspects_houses": [5]}})
        d = fx(ctx)
        self.assertEqual(d["md_ad_house_dist"], 6)
        self.assertEqual(d["md_ad_conjunct_or_mutual_aspect"], 0)
        ctx["chart"]["planets"]["Jupiter"]["aspects_houses"] = [3]
        ctx["chart"]["planets"]["Saturn"]["aspects_houses"] = [10]
        self.assertEqual(fx(ctx)["md_ad_conjunct_or_mutual_aspect"], 1)
        ctx["chart"]["planets"]["Saturn"]["house"] = 10
        d = fx(ctx)
        self.assertEqual(d["md_ad_house_dist"], 1)
        self.assertEqual(d["md_ad_conjunct_or_mutual_aspect"], 1)
        self.assertEqual(d["md_in_kendra"], 1)
        self.assertEqual(d["md_in_dusthana"], 0)

    def test_tv_house_unstable_lagna(self):
        ctx = hand_ctx()
        d30 = fx(ctx, target_varga="D30")
        self.assertEqual(d30["tv_md_house"], -1)
        self.assertEqual(d30["tv_ad_house"], -1)
        self.assertGreaterEqual(d30["tv_md_ad_sign_dist"], 1)
        vg = ctx["chart"]["vargas"]["D10"]
        vg["lagna_sign"] = "Aries"
        vg["planet_signs"]["Jupiter"] = "Libra"
        vg["planet_signs"]["Saturn"] = "Aries"
        d10 = fx(ctx, target_varga="D10")
        self.assertEqual(d10["tv_md_house"], 7)
        self.assertEqual(d10["tv_ad_house"], 1)
        self.assertEqual(d10["tv_md_ad_sign_dist"], (0 - 6) % 12 + 1)

    def test_orb_boundary(self):
        ctx = hand_ctx(planet_over={"Moon": {"longitude_deg": 2.0}},
                       transit_over={"Saturn": {"longitude_deg": 359.0},
                                     "Jupiter": {"longitude_deg": 5.0}})
        ctx["chart"]["lagna_deg"] = 181.0
        d = fx(ctx)
        self.assertAlmostEqual(d["tr_saturn_orb_to_moon_deg"], 3.0)
        self.assertAlmostEqual(d["tr_saturn_orb_to_lagna_deg"], 178.0)
        self.assertAlmostEqual(d["tr_jupiter_orb_to_lagna_deg"], 176.0)
        ctx["chart"]["lagna_deg"] = 1.0
        ctx["transits"]["planets"]["Saturn"]["longitude_deg"] = 181.0
        self.assertAlmostEqual(fx(ctx)["tr_saturn_orb_to_lagna_deg"], 180.0)

    def test_slow_exact_hit(self):
        ctx = hand_ctx(planet_over={"Jupiter": {"longitude_deg": 358.0},
                                    "Saturn": {"longitude_deg": 100.0}},
                       transit_over={"Rahu": {"longitude_deg": 2.5},
                                     "Saturn": {"longitude_deg": 150.0},
                                     "Jupiter": {"longitude_deg": 200.0},
                                     "Ketu": {"longitude_deg": 250.0}})
        self.assertEqual(fx(ctx)["tr_slow_exact_hit_md_or_ad"], 1)   # Rahu 4.5 deg from MD lord
        ctx["transits"]["planets"]["Rahu"]["longitude_deg"] = 4.5
        self.assertEqual(fx(ctx)["tr_slow_exact_hit_md_or_ad"], 0)   # 6.5 deg

    def test_target_features_any_vs_primary(self):
        ctx = hand_ctx(planet_over={"Jupiter": {"house": 11, "rules_houses": [11],
                                                "aspects_houses": [5]},
                                    "Saturn": {"house": 2, "rules_houses": [], "aspects_houses": [8]}})
        d = fx(ctx, target_bhavas=(10, 11, 6))
        self.assertEqual(d["md_in_target"], 1)
        self.assertEqual(d["md_rules_target"], 1)
        self.assertEqual(d["ad_in_target"], 0)
        d = fx(ctx, target_bhavas=(10,))
        self.assertEqual(d["md_in_target"], 0)
        ctx["chart"]["dares_houses"]["rajayoga"] = [10]
        ctx["chart"]["house_hemming"][10] = -1
        d = fx(ctx, target_bhavas=(10, 11))
        self.assertEqual(d["target_in_dares_rajayoga"], 1)
        self.assertEqual(d["target_bhava_hemming"], -1)

    def test_domain_karaka_and_dares(self):
        ctx = hand_ctx(md="Venus", ad="Sun")
        d = fx(ctx, domain_id="relationship_7h")
        self.assertEqual(d["md_conjunct_domain_karaka"], 1)   # Venus is a karaka itself
        d = fx(ctx, domain_id=None)
        self.assertEqual(d["md_conjunct_domain_karaka"], 0)
        ctx["chart"]["dares_planets"]["dhana"] = ["Sun"]
        self.assertEqual(fx(ctx)["md_or_ad_in_dares_dhana"], 1)

    def test_yogas_and_dares_summary(self):
        ctx = hand_ctx()
        ch = ctx["chart"]
        ch["yogas"] = ["Viparita_Raja_Yoga", "gaja_kesari"]
        ch["dares_planets"] = {"rajayoga": ["Sun"], "arishta_threats": ["Mars", "Saturn"]}
        ch["dares_houses"] = {"arishta_threats": [6], "arishta_protections": [1, 2]}
        d = fx(ctx)
        self.assertEqual(d["has_raja_yoga"], 0)
        self.assertEqual(d["has_viparita_raja"], 1)
        self.assertEqual(d["has_gajakesari"], 1)
        self.assertEqual(d["has_dhana_yoga"], 0)
        self.assertEqual(d["yoga_count"], 2)
        self.assertEqual(d["dares_total_signals"], 6)
        self.assertEqual(d["dares_arishta_threat_count"], 3)
        self.assertEqual(d["dares_arishta_protection_count"], 2)
        ch["yogas"] = ["Raja Yoga", "Dhana"]
        d = fx(ctx)
        self.assertEqual((d["has_raja_yoga"], d["has_dhana_yoga"]), (1, 1))

    def test_none_strengths(self):
        ctx = hand_ctx()
        ctx["chart"]["planets"]["Sun"]["shadbala_rupa"] = None
        ctx["chart"]["planets"]["Jupiter"]["shadbala_rupa"] = None
        ctx["transits"]["planets"]["Saturn"]["sav_bindus"] = None
        d = fx(ctx)
        self.assertEqual(d["sun_shadbala_rupa"], -1.0)
        self.assertEqual(d["md_shadbala"], -1.0)
        self.assertEqual(d["tr_saturn_sav_bindus"], -1.0)

    def test_lordships(self):
        ctx = hand_ctx(lagna="Taurus", planet_over={"Venus": {"house": 9}})
        d = fx(ctx)
        self.assertEqual(d["lord_of_1_placed_house"], 9)   # Venus rules Taurus
        self.assertEqual(d["lord_of_12_placed_house"], ctx["chart"]["planets"]["Mars"]["house"])
        self.assertEqual(SIGN_LORDS["Aries"], "Mars")

    def test_upagraha_interactions(self):
        ctx = hand_ctx(planet_over={"Jupiter": {"house": 4}, "Saturn": {"house": 9}},
                       transit_over={"Saturn": {"house_from_lagna": 5}})
        ups = ctx["chart"]["upagrahas"]
        ups["Gulika"]["house"] = 4
        ups["Mandi"]["house"] = 5
        ups["Mrityu"]["house"] = 5
        ups["Kala"]["house"] = 9
        ctx["chart"]["upagrahas_time_available"] = True
        d = fx(ctx, target_bhavas=(5, 1))
        self.assertEqual(d["md_conjunct_gulika"], 1)
        self.assertEqual(d["ad_conjunct_gulika"], 0)
        self.assertEqual(d["md_or_ad_conjunct_kala"], 1)
        self.assertEqual(d["tr_saturn_on_gulika_or_mandi"], 1)
        self.assertEqual(d["tr_saturn_on_mrityu"], 1)
        self.assertEqual(d["mandi_in_target_bhava"], 1)
        self.assertEqual(d["gulika_in_target_bhava"], 0)


class TestSpeed(unittest.TestCase):
    def test_smoke_speed(self):
        ctx = ctx_for(4)
        import time
        t = time.perf_counter()
        for _ in range(300):
            extract_features(ctx, **KW, **TGT)
        per = (time.perf_counter() - t) / 300 * 1e6
        self.assertLess(per, 5000)  # generous; real number is reported by the developer


if __name__ == "__main__":
    unittest.main()
