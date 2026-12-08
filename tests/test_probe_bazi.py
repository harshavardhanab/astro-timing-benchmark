"""Tests for the BaZi window features and rule snapshot (LLD 3 / contract section B).

The hand-computed cases build charts from explicit pillars and write the expected 0/1
values straight from the classical tables (Ten Gods, Liu Chong / Liu He / San Xing /
Liu Hai, San He, Yi Ma); they call ``domain_features`` / ``rule_snapshot`` directly so
nothing in the expectation is recomputed with the implementation's helpers.
"""

from __future__ import annotations

import datetime
import math
import random
import time
import unittest
from unittest import mock

from astrosoft_dataset.eval.astro_protocol import BirthRef, shifted_date
from astrosoft_dataset.eval.bazi import da_yun, is_male, liu_nian_jz, natal_pillars
from astrosoft_dataset.eval.domains import DOMAINS
from astrosoft_dataset.eval.swe_utils import date_to_jd
from astrosoft_dataset.probe import features_bazi
from astrosoft_dataset.probe.features_bazi import (
    FEATURE_NAMES,
    FEATURE_VERSION,
    NEEDS_GENDER,
    RULE_NAMES,
    BaZiFeatures,
    domain_features,
    rule_snapshot,
)

STEM_NAMES = ("Jia", "Yi", "Bing", "Ding", "Wu", "Ji", "Geng", "Xin", "Ren", "Gui")
BRANCH_NAMES = ("Zi", "Chou", "Yin", "Mao", "Chen", "Si", "Wu", "Wei", "Shen", "You",
                "Xu", "Hai")


def jz(name: str) -> int:
    """'Jia-Zi' -> sexagenary index, by brute force (independent of eval.bazi)."""
    stem, branch = name.split("-")
    s, b = STEM_NAMES.index(stem), BRANCH_NAMES.index(branch)
    for i in range(60):
        if i % 10 == s and i % 12 == b:
            return i
    raise ValueError(name)


def chart(year: str, month: str, day: str, hour: str) -> tuple[int, int, int, int]:
    return (jz(year), jz(month), jz(day), jz(hour))


# Day Master Geng (Yang Metal). Ten Gods: Jia PianCai, Yi ZhengCai, Bing QiSha,
# Ding ZhengGuan, Wu PianYin, Ji ZhengYin, Geng BiJian, Xin JieCai, Ren ShiShen,
# Gui ShangGuan. Yi Ma: year Zi -> Yin, day Wu -> Shen.
CHART_A = chart("Jia-Zi", "Bing-Yin", "Geng-Wu", "Ding-Hai")
# Day Master Jia (Yang Wood). Ten Gods: Bing ShiShen, Ding ShangGuan, Wu PianCai,
# Ji ZhengCai, Geng QiSha, Xin ZhengGuan, Ren PianYin, Gui ZhengYin.
CHART_B = chart("Ren-Shen", "Xin-Hai", "Jia-Chen", "Ji-Si")

BIRTHS = (
    BirthRef("a", "1985-03-14T04:30:00Z", 28.6, 77.2),
    BirthRef("b", "1962-11-02T21:10:00Z", 51.5, -0.12),
    BirthRef("c", "1999-07-30T12:00:00Z", -33.9, 151.2),
    BirthRef("d", "1940-01-05T02:20:00Z", 64.1, -21.9),
)


def random_births(n: int, seed: int) -> list[BirthRef]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        d = datetime.date(1880, 1, 1) + datetime.timedelta(days=rng.randrange(0, 45000))
        iso = f"{d.isoformat()}T{rng.randrange(24):02d}:{rng.randrange(60):02d}:00Z"
        out.append(BirthRef(f"r{i}", iso, rng.uniform(-60, 65), rng.uniform(-180, 180)))
    return out


def eval_date_for(birth: BirthRef, rng: random.Random) -> str:
    return (birth.birth_date + datetime.timedelta(days=rng.randrange(1, 32000))).isoformat()


class ContractTests(unittest.TestCase):
    def test_module_contract(self):
        self.assertEqual(FEATURE_VERSION, "bazi-v1")
        self.assertIs(NEEDS_GENDER, True)
        self.assertEqual(len(FEATURE_NAMES), 28)
        self.assertEqual(len(set(FEATURE_NAMES)), 28)
        self.assertTrue(all(n.startswith("bz_") for n in FEATURE_NAMES))
        self.assertEqual(RULE_NAMES, (
            "bzr_spouse_palace_trigger", "bzr_spouse_star_m", "bzr_spouse_star_f",
            "bzr_spouse_palace_clash", "bzr_officer_star", "bzr_day_clash_or_fanyin",
            "bzr_clash_or_punish_day_month"))

    def test_feature_order_is_the_lld_order(self):
        self.assertEqual(FEATURE_NAMES[:8], (
            "bz_ln_stem_is_domain_star", "bz_ln_branch_is_domain_star",
            "bz_dy_stem_is_domain_star", "bz_dy_branch_is_domain_star",
            "bz_ln_stem_is_favorable_elem", "bz_ln_branch_is_favorable_elem",
            "bz_dy_stem_is_favorable_elem", "bz_dy_branch_is_favorable_elem"))
        self.assertEqual(FEATURE_NAMES[8:18], (
            "bz_ln_clashes_domain_palace", "bz_ln_combines_domain_palace",
            "bz_ln_punishes_domain_palace", "bz_ln_harms_domain_palace",
            "bz_dy_clashes_domain_palace", "bz_dy_combines_domain_palace",
            "bz_dy_punishes_domain_palace", "bz_ln_fuyin_domain_palace",
            "bz_ln_fanyin_domain_palace", "bz_sanhe_completed_with_palace"))
        self.assertEqual(FEATURE_NAMES[18:], (
            "bz_ln_clash_count_all", "bz_dy_clash_count_all", "bz_ln_combine_count_all",
            "bz_ln_punish_count_all", "bz_ln_clashes_day_branch",
            "bz_ln_combines_day_branch", "bz_ln_clashes_dy", "bz_ln_fuyin_dy",
            "bz_ln_is_yima", "bz_pre_luck"))

    def test_gender_none_raises(self):
        bz = BaZiFeatures()
        with self.assertRaises(ValueError):
            bz.window_features(BIRTHS[0], "2010-06-01", domain_id="career_10h")
        with self.assertRaises(ValueError):
            bz.window_features(BIRTHS[0], "2010-06-01", domain_id="career_10h", gender=None)

    def test_unknown_domain_raises(self):
        with self.assertRaises(ValueError):
            domain_features(CHART_A, True, jz("Ding-Mao"), jz("Jia-Zi"), False, "nope", True)

    def test_cache_path_accepted_and_close(self):
        bz = BaZiFeatures(cache_path="/nonexistent/dir/never_created.sqlite")
        v = bz.window_features(BIRTHS[0], "2010-06-01", domain_id=None, gender="M")
        self.assertEqual(len(v), 28)
        bz.close()
        self.assertEqual(
            bz.window_features(BIRTHS[0], "2010-06-01", domain_id=None, gender="M"), v)


class HandComputedFeatureTests(unittest.TestCase):
    def check(self, got: list[float], expected: list[int]) -> None:
        self.assertEqual(len(got), 28)
        self.assertTrue(all(isinstance(x, float) for x in got))
        self.assertEqual(dict(zip(FEATURE_NAMES, got)),
                         dict(zip(FEATURE_NAMES, (float(x) for x in expected))))

    def test_relationship_male_and_female(self):
        # LN Jia-Zi: Jia = PianCai (male spouse star), Zi main Gui = ShangGuan.
        # DY Ding-Mao: Ding = ZhengGuan (female spouse star), Mao main Yi = ZhengCai.
        # Strong Metal DM likes Water / Wood / Fire: Jia, Zi, Ding, Mao all favourable.
        # Palace = day branch Wu: Zi clashes Wu; Jia-Zi vs Geng-Wu is Fan Yin
        # (Zi-Wu clash, Metal controls Wood). Mao does nothing to Wu.
        tail = [1, 1, 1, 1,
                1, 0, 0, 0, 0, 0, 0, 0, 1, 0,
                1, 0, 0, 0, 1, 0, 0, 0, 0, 0]
        args = (CHART_A, True, jz("Ding-Mao"), jz("Jia-Zi"), False, "relationship_7h")
        self.check(domain_features(*args, True), [1, 0, 0, 1] + tail)
        self.check(domain_features(*args, False), [0, 0, 1, 0] + tail)

    def test_weak_day_master_flips_favourable(self):
        got = domain_features(CHART_A, False, jz("Ding-Mao"), jz("Jia-Zi"), False,
                              "relationship_7h", True)
        self.assertEqual(got[4:8], [0.0, 0.0, 0.0, 0.0])

    def test_career_pre_luck(self):
        # LN Bing-Shen: Bing = QiSha, Shen main Geng = BiJian. DY Ji-Hai: Ji = ZhengYin,
        # Hai main Ren = ShiShen. Weak Metal DM likes Metal / Earth: Shen, Ji.
        # Palace = month branch Yin: Shen clashes and punishes Yin (Yin-Si-Shen), no
        # combine / harm; Hai combines Yin. Bing-Shen vs Bing-Yin: clash but same stem
        # element, so no Fan Yin. Shen is the Yi Ma of day branch Wu.
        self.check(
            domain_features(CHART_A, False, jz("Ji-Hai"), jz("Bing-Shen"), True,
                            "career_10h", True),
            [1, 0, 0, 0, 0, 1, 1, 0,
             1, 0, 1, 0, 0, 1, 0, 0, 0, 0,
             1, 0, 0, 1, 0, 0, 0, 0, 1, 1])

    def test_health_san_he_completed_by_liu_nian(self):
        # DM Jia. LN Geng-Zi: Geng = QiSha, Zi main Gui = ZhengYin. DY Ding-Hai:
        # Ding = ShangGuan, Hai main Ren = PianYin. Strong Wood likes Fire / Earth /
        # Metal: Geng, Ding. Palaces day Chen + month Hai: Zi touches neither; DY Hai
        # self-punishes natal Hai. Natal Shen + Chen with LN Zi complete the Water
        # frame, which holds the day palace Chen. DY Hai clashes hour Si.
        self.check(
            domain_features(CHART_B, True, jz("Ding-Hai"), jz("Geng-Zi"), False,
                            "health_mortality_6h_8h", True),
            [1, 0, 1, 0, 1, 0, 1, 0,
             0, 0, 0, 0, 0, 0, 1, 0, 0, 1,
             0, 1, 0, 0, 0, 0, 0, 0, 0, 0])

    def test_san_he_needs_palace_and_a_non_natal_member(self):
        i = FEATURE_NAMES.index("bz_sanhe_completed_with_palace")
        dy, ln = jz("Ding-Hai"), jz("Geng-Zi")
        # Same completed Water frame, but the career palace (month Hai) is not in it.
        self.assertEqual(domain_features(CHART_B, True, dy, ln, False, "career_10h", True)[i], 0.0)
        # Frame {Shen, Zi, Chen} already complete in the natal chart: not "completed by".
        natal_full = chart("Ren-Shen", "Ren-Zi", "Jia-Chen", "Ji-Si")
        self.assertEqual(
            domain_features(natal_full, True, dy, ln, False, "relationship_7h", True)[i], 0.0)
        # Completed by the Da Yun alone (LN Yi-Mao is outside the frame).
        self.assertEqual(
            domain_features(CHART_B, True, jz("Geng-Zi"), jz("Yi-Mao"), False,
                            "relationship_7h", True)[i], 1.0)

    def test_legal_fu_yin_with_year_pillar(self):
        # LN Jia-Zi: Jia = PianCai, Zi main Gui = ShangGuan. DY Xin-You: Xin = JieCai
        # (stem and branch). Weak Metal likes Metal / Earth: Xin, You.
        # Palaces day Wu + year Zi: Zi clashes Wu; LN equals the year pillar (Fu Yin)
        # and is Fan Yin to the day pillar. You does nothing to Wu / Zi.
        self.check(
            domain_features(CHART_A, False, jz("Xin-You"), jz("Jia-Zi"), False,
                            "legal_crisis_6h_12h", False),
            [0, 1, 1, 1, 0, 0, 1, 1,
             1, 0, 0, 0, 0, 0, 0, 1, 1, 0,
             1, 0, 0, 0, 1, 0, 0, 0, 0, 0])

    def test_finance_liu_nian_equals_da_yun(self):
        # LN = DY = Yi-Si: Yi = ZhengCai, Si main Bing = QiSha. Strong Metal likes
        # Wood / Fire. Palaces month Yin + hour Hai: Si clashes Hai, punishes and harms
        # Yin, combines neither. Yi-Si vs Ding-Hai clashes on the branch only (Wood
        # produces Fire), so no Fan Yin. Si-Si is not a clash.
        self.check(
            domain_features(CHART_A, True, jz("Yi-Si"), jz("Yi-Si"), False,
                            "finance_2h_11h", False),
            [1, 0, 1, 0, 1, 1, 1, 1,
             1, 0, 1, 1, 1, 0, 1, 0, 0, 0,
             1, 1, 0, 1, 0, 0, 0, 1, 0, 0])

    def test_family_gendered_children_star(self):
        # LN Ren-Wu: Ren = ShiShen (female children star), Wu main Ding = ZhengGuan
        # (male children star). DY Wu-Xu: PianYin on stem and branch (parents star).
        # Weak Metal likes Earth: DY stem and branch. Palaces hour Hai, year Zi, month
        # Yin: Wu clashes Zi. Natal Yin + Wu with DY Xu complete the Fire frame, which
        # holds the month palace. LN Wu self-punishes the natal day branch Wu.
        tail = [0, 0, 1, 1,
                1, 0, 0, 0, 0, 0, 0, 0, 0, 1,
                1, 0, 0, 1, 0, 0, 0, 0, 0, 0]
        args = (CHART_A, False, jz("Wu-Xu"), jz("Ren-Wu"), False, "family_home_4h_5h")
        self.check(domain_features(*args, True), [0, 1, 1, 1] + tail)
        self.check(domain_features(*args, False), [1, 0, 1, 1] + tail)

    def test_foreign_traveling_horse(self):
        # LN Wu-Yin: Wu = PianYin, Yin main Jia = PianCai. DY Ren-Chen: Ren = ShiShen,
        # Chen main Wu = PianYin. Strong Metal likes Wood / Water: Yin, Ren.
        # Palaces year Zi + day Wu: nothing. Yin combines natal Hai (count) and is the
        # Yi Ma of year branch Zi.
        self.check(
            domain_features(CHART_A, True, jz("Ren-Chen"), jz("Wu-Yin"), False,
                            "foreign_spiritual_9h_12h", True),
            [1, 0, 0, 1, 0, 1, 1, 0,
             0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
             0, 0, 1, 0, 0, 0, 0, 0, 1, 0])

    def test_no_domain_has_empty_star_set_and_day_palace(self):
        self.check(
            domain_features(CHART_A, True, jz("Ding-Mao"), jz("Jia-Zi"), False, None, True),
            [0, 0, 0, 0, 1, 1, 1, 1,
             1, 0, 0, 0, 0, 0, 0, 0, 1, 0,
             1, 0, 0, 0, 1, 0, 0, 0, 0, 0])

    def test_combine_harm_and_annual_luck_clash(self):
        # LN Xin-Wei: Wei combines day Wu, harms year Zi; DY Ji-Chou clashes LN (Chou-Wei)
        # and combines year Zi.
        got = dict(zip(FEATURE_NAMES, domain_features(
            CHART_A, True, jz("Ji-Chou"), jz("Xin-Wei"), False, "legal_crisis_6h_12h", True)))
        expected = {
            "bz_ln_clashes_domain_palace": 0, "bz_ln_combines_domain_palace": 1,
            "bz_ln_punishes_domain_palace": 0, "bz_ln_harms_domain_palace": 1,
            "bz_dy_clashes_domain_palace": 0, "bz_dy_combines_domain_palace": 1,
            "bz_dy_punishes_domain_palace": 0,
            "bz_ln_clash_count_all": 0, "bz_dy_clash_count_all": 0,
            "bz_ln_combine_count_all": 1, "bz_ln_punish_count_all": 0,
            "bz_ln_clashes_day_branch": 0, "bz_ln_combines_day_branch": 1,
            "bz_ln_clashes_dy": 1, "bz_ln_fuyin_dy": 0, "bz_ln_is_yima": 0,
        }
        self.assertEqual({k: got[k] for k in expected}, {k: float(v) for k, v in expected.items()})

    def test_counts_use_multiplicity(self):
        # Three natal Wu branches all clashed by LN Zi; the fourth (Zi) is not.
        natal = chart("Jia-Wu", "Geng-Wu", "Bing-Wu", "Wu-Zi")
        got = dict(zip(FEATURE_NAMES, domain_features(
            natal, True, jz("Xin-Wei"), jz("Jia-Zi"), False, None, True)))
        self.assertEqual(got["bz_ln_clash_count_all"], 3.0)
        self.assertEqual(got["bz_ln_combine_count_all"], 0.0)
        # DY Wei combines each of the three Wu (and harms Zi).
        self.assertEqual(got["bz_dy_combines_domain_palace"], 1.0)
        # LN Wu self-punishes each natal Wu and clashes the hour Zi.
        got = dict(zip(FEATURE_NAMES, domain_features(
            natal, True, jz("Xin-Wei"), jz("Jia-Wu"), False, None, True)))
        self.assertEqual(got["bz_ln_punish_count_all"], 3.0)
        self.assertEqual(got["bz_ln_clash_count_all"], 1.0)


class HandComputedRuleTests(unittest.TestCase):
    def rules(self, ln: str) -> list[int]:
        out = rule_snapshot(CHART_A, jz(ln))
        self.assertEqual(tuple(out), RULE_NAMES)
        return [out[k] for k in RULE_NAMES]

    def test_clash_year(self):
        # Jia-Zi: Zi clashes day Wu; Jia = PianCai (male star); Gui = ShangGuan.
        self.assertEqual(self.rules("Jia-Zi"), [1, 1, 0, 1, 0, 1, 1])

    def test_combine_year(self):
        # Xin-Wei: Wei combines day Wu; Xin = JieCai, Wei main Ji = ZhengYin.
        self.assertEqual(self.rules("Xin-Wei"), [1, 0, 0, 0, 0, 0, 0])

    def test_officer_year_clashing_month(self):
        # Bing-Shen: Bing = QiSha; Shen clashes / punishes month Yin; no Fan Yin
        # with Bing-Yin (same stem element).
        self.assertEqual(self.rules("Bing-Shen"), [0, 0, 1, 0, 1, 0, 1])

    def test_fan_yin_with_month_pillar(self):
        # Ren-Shen vs Bing-Yin: Shen-Yin clash and Water controls Fire.
        self.assertEqual(self.rules("Ren-Shen"), [0, 0, 0, 0, 0, 1, 1])

    def test_branch_main_stem_star(self):
        # Gui-Mao: Gui = ShangGuan, Mao main Yi = ZhengCai (male star); Mao is inert
        # against Wu and Yin.
        self.assertEqual(self.rules("Gui-Mao"), [0, 1, 0, 0, 0, 0, 0])
        # Gui-Si: Si main Bing = QiSha; Si punishes month Yin.
        self.assertEqual(self.rules("Gui-Si"), [0, 0, 1, 0, 1, 0, 1])


class WindowFeatureTests(unittest.TestCase):
    def reference(self, birth: BirthRef, eval_date: str, domain_id, gender: str) -> list[float]:
        natal = natal_pillars(birth)
        jd = date_to_jd(eval_date)
        dy = da_yun(natal, gender, jd)
        return domain_features(natal.pillars, natal.dm_is_strong, dy.jz, liu_nian_jz(jd),
                               dy.pre_luck, domain_id, is_male(gender))

    def test_wrapper_matches_core_math_and_is_finite(self):
        rng = random.Random(20261208)
        bz = BaZiFeatures()
        domains = DOMAINS + (None,)
        n = 0
        for birth in random_births(300, seed=11):
            for _ in range(3):
                date = eval_date_for(birth, rng)
                dom = rng.choice(domains)
                gender = rng.choice(("M", "F", "male", " Female "))
                got = bz.window_features(birth, date, domain_id=dom,
                                         event_type="marriage", gender=gender)
                self.assertEqual(len(got), 28)
                self.assertTrue(all(isinstance(x, float) and math.isfinite(x) for x in got))
                self.assertEqual(got, self.reference(birth, date, dom, gender),
                                 (birth, date, dom, gender))
                for name, x in zip(FEATURE_NAMES, got):
                    hi = 4.0 if name.endswith("_count_all") else 1.0
                    self.assertTrue(0.0 <= x <= hi and x == int(x), (name, x))
                n += 1
        self.assertEqual(n, 900)

    def test_da_yun_step_boundaries_match_core(self):
        # Dates straddling the Qi Yun age and each 10-year step, both sexes.
        bz = BaZiFeatures()
        for birth in BIRTHS + tuple(random_births(40, seed=5)):
            natal = natal_pillars(birth)
            for gender in ("M", "F"):
                start = da_yun(natal, gender, natal.utc_jd).start_age_years
                for k in range(0, 9):
                    for off in (-2, -1, 0, 1, 2):
                        days = int(round((start + 10 * k) * 365.2425)) + off
                        if days < 0:
                            continue
                        date = (birth.birth_date + datetime.timedelta(days=days)).isoformat()
                        self.assertEqual(
                            bz.window_features(birth, date, domain_id="career_10h", gender=gender),
                            self.reference(birth, date, "career_10h", gender),
                            (birth, date, gender))

    def test_pre_luck_flag(self):
        bz = BaZiFeatures()
        pre_i = FEATURE_NAMES.index("bz_pre_luck")
        fuyin_i = FEATURE_NAMES.index("bz_ln_fuyin_dy")
        seen_pre = 0
        for birth in BIRTHS + tuple(random_births(40, seed=7)):
            natal = natal_pillars(birth)
            for gender in ("M", "F"):
                start = da_yun(natal, gender, natal.utc_jd).start_age_years
                self.assertTrue(0.0 <= start <= 10.6)
                after = (birth.birth_date
                         + datetime.timedelta(days=int((start + 1.0) * 365.2425) + 2)).isoformat()
                self.assertEqual(
                    bz.window_features(birth, after, domain_id=None, gender=gender)[pre_i], 0.0)
                if start < 0.5:
                    continue
                before = (birth.birth_date
                          + datetime.timedelta(days=int(start * 365.2425 / 2))).isoformat()
                got = bz.window_features(birth, before, domain_id=None, gender=gender)
                self.assertEqual(got[pre_i], 1.0)
                # Pre-luck Da Yun is the natal month pillar.
                ln = liu_nian_jz(date_to_jd(before))
                self.assertEqual(got[fuyin_i], float(ln == natal.month_jz))
                seen_pre += 1
        self.assertGreater(seen_pre, 40)

    def test_gender_changes_da_yun_and_star_routing(self):
        bz = BaZiFeatures()
        differ_dy = differ_star = 0
        births = random_births(60, seed=3)
        rng = random.Random(9)
        dy_slice = slice(FEATURE_NAMES.index("bz_dy_clashes_domain_palace"),
                         FEATURE_NAMES.index("bz_dy_punishes_domain_palace") + 1)
        for birth in births:
            date = (birth.birth_date
                    + datetime.timedelta(days=rng.randrange(12000, 25000))).isoformat()
            m = bz.window_features(birth, date, domain_id="relationship_7h", gender="M")
            f = bz.window_features(birth, date, domain_id="relationship_7h", gender="F")
            # Liu Nian palace interactions are sex-independent.
            self.assertEqual(m[8:12], f[8:12])
            self.assertEqual(m[22:24], f[22:24])
            differ_star += m[:2] != f[:2]
            differ_dy += (m[dy_slice] != f[dy_slice]) or (m[19] != f[19])
            # career_10h has no gendered star: only the Da Yun may differ.
            cm = bz.window_features(birth, date, domain_id="career_10h", gender="M")
            cf = bz.window_features(birth, date, domain_id="career_10h", gender="F")
            self.assertEqual(cm[:2], cf[:2])
        self.assertGreater(differ_star, 5)
        self.assertGreater(differ_dy, 5)

    def test_event_type_is_ignored(self):
        bz = BaZiFeatures()
        a = bz.window_features(BIRTHS[1], "2001-09-09", domain_id="relationship_7h",
                               event_type="marriage", gender="F")
        b = bz.window_features(BIRTHS[1], "2001-09-09", domain_id="relationship_7h",
                               event_type="divorce_separation", gender="F")
        self.assertEqual(a, b)

    def test_shuffled_partner_same_age_is_well_formed(self):
        bz = BaZiFeatures()
        person, partner = BIRTHS[0], BIRTHS[1]
        date = shifted_date("2015-05-05", person, partner)
        got = bz.window_features(partner, date, domain_id="career_10h", gender="M")
        self.assertEqual(got, self.reference(partner, date, "career_10h", "M"))

    def test_returns_fresh_lists(self):
        bz = BaZiFeatures()
        a = bz.window_features(BIRTHS[0], "2010-06-01", domain_id="career_10h", gender="M")
        a[0] = 99.0
        b = bz.window_features(BIRTHS[0], "2010-06-01", domain_id="career_10h", gender="M")
        self.assertNotEqual(b[0], 99.0)

    def test_memoisation_does_not_change_results(self):
        rng = random.Random(4)
        calls = []
        for birth in random_births(50, seed=21):
            for _ in range(4):
                calls.append((birth, eval_date_for(birth, rng), rng.choice(DOMAINS),
                              rng.choice(("M", "F"))))
        warm = BaZiFeatures()
        first = [warm.window_features(b, d, domain_id=dom, gender=g) for b, d, dom, g in calls]
        again = [warm.window_features(b, d, domain_id=dom, gender=g)
                 for b, d, dom, g in reversed(calls)][::-1]
        cold = [BaZiFeatures().window_features(b, d, domain_id=dom, gender=g)
                for b, d, dom, g in calls]
        self.assertEqual(first, again)
        self.assertEqual(first, cold)
        with mock.patch.object(features_bazi, "_MEMO_MAX", 3):  # constant memo eviction
            tiny = BaZiFeatures()
            evicted = [tiny.window_features(b, d, domain_id=dom, gender=g)
                       for b, d, dom, g in calls]
            self.assertLessEqual(len(tiny._natal), 3)
            self.assertLessEqual(len(tiny._dates), 3)
            rules = [tiny.rule_activations(b, d) for b, d, _, _ in calls]
        self.assertEqual(first, evicted)
        self.assertEqual(rules, [warm.rule_activations(b, d) for b, d, _, _ in calls])


class RuleActivationTests(unittest.TestCase):
    def test_keys_values_and_agreement_with_snapshot(self):
        bz = BaZiFeatures()
        rng = random.Random(8)
        fired = dict.fromkeys(RULE_NAMES, 0)
        for birth in random_births(200, seed=13):
            date = eval_date_for(birth, rng)
            out = bz.rule_activations(birth, date)
            self.assertEqual(tuple(out), RULE_NAMES)
            self.assertTrue(all(type(v) is int and v in (0, 1) for v in out.values()))
            self.assertEqual(out, rule_snapshot(natal_pillars(birth).pillars,
                                                liu_nian_jz(date_to_jd(date))))
            self.assertEqual(out["bzr_spouse_star_f"], out["bzr_officer_star"])
            self.assertLessEqual(out["bzr_spouse_palace_clash"], out["bzr_spouse_palace_trigger"])
            self.assertLessEqual(out["bzr_spouse_palace_clash"], out["bzr_day_clash_or_fanyin"])
            for k, v in out.items():
                fired[k] += v
        for k, v in fired.items():  # every rule fires sometimes, none always
            self.assertTrue(0 < v < 200, (k, v))

    def test_rules_agree_with_window_features(self):
        bz = BaZiFeatures()
        rng = random.Random(2)
        idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
        for birth in random_births(100, seed=17):
            date = eval_date_for(birth, rng)
            r = bz.rule_activations(birth, date)
            rel_m = bz.window_features(birth, date, domain_id="relationship_7h", gender="M")
            rel_f = bz.window_features(birth, date, domain_id="relationship_7h", gender="F")
            car = bz.window_features(birth, date, domain_id="career_10h", gender="M")
            self.assertEqual(r["bzr_spouse_palace_clash"], rel_m[idx["bz_ln_clashes_day_branch"]])
            self.assertEqual(r["bzr_spouse_palace_trigger"],
                             max(rel_m[idx["bz_ln_clashes_day_branch"]],
                                 rel_m[idx["bz_ln_combines_day_branch"]]))
            self.assertEqual(r["bzr_spouse_star_m"], max(rel_m[0], rel_m[1]))
            self.assertEqual(r["bzr_spouse_star_f"], max(rel_f[0], rel_f[1]))
            self.assertEqual(r["bzr_officer_star"], max(car[0], car[1]))


class ThroughputTests(unittest.TestCase):
    def test_window_features_throughput(self):
        rng = random.Random(1)
        births = random_births(500, seed=99)
        calls = []
        for i in range(20_000):
            b = births[i % len(births)]
            calls.append((b, eval_date_for(b, rng), DOMAINS[i % len(DOMAINS)],
                          "M" if (i // 7) % 2 else "F"))
        bz = BaZiFeatures()
        wf = bz.window_features
        for b, d, dom, g in calls:  # warm-up: natal pillars, Qi Yun, Liu Nian memos
            wf(b, d, domain_id=dom, gender=g)
        t0 = time.perf_counter()
        for b, d, dom, g in calls:
            wf(b, d, domain_id=dom, gender=g)
        dt = time.perf_counter() - t0
        print(f"\nBaZi window_features: {len(calls) / dt:,.0f} calls/s "
              f"({dt / len(calls) * 1e6:.2f} us/call, warm)")
        self.assertLess(dt, 2.0)


if __name__ == "__main__":
    unittest.main()
