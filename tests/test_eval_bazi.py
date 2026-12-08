"""BaZi core math (docs/chinese_bazi_lld.md section 2): reference pillars, solar terms,
Da Yun, Ten Gods and branch interactions. Expected values are written out from the
classical tables / published almanac data, not recomputed with the module's helpers."""

from __future__ import annotations

import itertools
import unittest

import swisseph as swe

from astrosoft_dataset.eval import bazi as B
from astrosoft_dataset.eval.astro_protocol import BirthRef
from astrosoft_dataset.eval.swe_utils import date_to_jd, utc_iso_to_jd

MINUTE = 1.0 / 1440.0


def iso(jd: float) -> str:
    y, m, d, h = swe.revjul(jd)
    secs = round(h * 3600.0)
    if secs >= 86400:
        return iso(swe.julday(y, m, d, 0.0) + 1.0)
    return f"{y:04d}-{m:02d}-{d:02d}T{secs // 3600:02d}:{secs % 3600 // 60:02d}:{secs % 60:02d}Z"


def birth(utc_iso: str, lon: float = 0.0) -> BirthRef:
    return BirthRef("p", utc_iso, 30.0, lon)


def names(jz: int) -> str:
    return f"{B.STEMS[jz % 10]}-{B.BRANCHES[jz % 12]}"


class TestSexagenary(unittest.TestCase):
    def test_tables(self):
        self.assertEqual(len(B.STEMS), 10)
        self.assertEqual(len(B.BRANCHES), 12)
        self.assertEqual([B.stem_element(s) for s in range(10)], [0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
        self.assertEqual([B.stem_yang(s) for s in range(4)], [True, False, True, False])
        # Zi Water, Chou Earth, Yin Wood, Mao Wood, Chen Earth, Si Fire, Wu Fire, Wei Earth,
        # Shen Metal, You Metal, Xu Earth, Hai Water
        self.assertEqual([B.branch_element(b) for b in range(12)],
                         [4, 2, 0, 0, 2, 1, 1, 2, 3, 3, 2, 4])
        self.assertEqual(B.BRANCH_MAIN_STEM, (9, 5, 0, 1, 4, 2, 3, 5, 6, 7, 4, 8))

    def test_jz_index_roundtrip(self):
        for jz in range(60):
            self.assertEqual(B.jz_index(jz % 10, jz % 12), jz)
        self.assertEqual(B.jz_index(0, 0), 0)      # Jia-Zi
        self.assertEqual(B.jz_index(4, 6), 54)     # Wu-Wu
        self.assertEqual(B.jz_index(9, 11), 59)    # Gui-Hai
        with self.assertRaises(ValueError):
            B.jz_index(0, 1)

    def test_is_male(self):
        self.assertTrue(B.is_male("M") and B.is_male(" male "))
        self.assertFalse(B.is_male("F") or B.is_male("female"))
        with self.assertRaises(ValueError):
            B.is_male(None)


class TestSolarTerms(unittest.TestCase):
    def test_jie_sorted_and_exact(self):
        for year in (1850, 1900, 1955, 2000, 2030):
            js = B.jie_jds(year)
            self.assertEqual(len(js), 12)
            self.assertEqual(sorted(js), list(js))
            self.assertEqual(swe.revjul(js[0])[:2], (year, 1))
            self.assertEqual(swe.revjul(js[11])[:2], (year, 12))
            lons = (285.0, 315.0, 345.0, 15.0, 45.0, 75.0, 105.0, 135.0, 165.0, 195.0, 225.0,
                    255.0)
            for jd, lon in zip(js, lons):
                d = (B.tropical_sun_lon(jd) - lon + 180.0) % 360.0 - 180.0
                self.assertLess(abs(d), 1e-6)
            for a, b in zip(js, js[1:]):
                self.assertTrue(29.0 < b - a < 32.0)
        self.assertIs(B.jie_jds(2000), B.jie_jds(2000))      # cached

    def test_published_lichun_instants(self):
        # Almanac values (Beijing time 20:40 on 2000-02-04, 16:27 on 2024-02-04).
        for year, hour_utc in ((2000, 12 + 40 / 60), (2024, 8 + 27 / 60)):
            self.assertLess(abs(B.lichun_jd(year) - swe.julday(year, 2, 4, hour_utc)),
                            3 * MINUTE)

    def test_next_prev_jie(self):
        js = B.jie_jds(1990)
        mid = (js[4] + js[5]) / 2
        self.assertEqual(B.next_jie_jd(mid), js[5])
        self.assertEqual(B.prev_jie_jd(mid), js[4])
        self.assertEqual(B.prev_jie_jd(js[4]), js[4])       # inclusive
        self.assertEqual(B.next_jie_jd(js[4]), js[5])       # strict
        jan1 = swe.julday(1990, 1, 1, 0.0)
        self.assertEqual(B.prev_jie_jd(jan1), B.jie_jds(1989)[11])
        self.assertEqual(B.next_jie_jd(jan1), js[0])
        dec31 = swe.julday(1990, 12, 31, 0.0)
        self.assertEqual(B.next_jie_jd(dec31), B.jie_jds(1991)[0])
        self.assertEqual(B.prev_jie_jd(dec31), js[11])

    def test_solar_year_and_liu_nian(self):
        self.assertEqual(B.solar_year(date_to_jd("2024-01-15")), 2023)
        self.assertEqual(B.solar_year(date_to_jd("2024-02-03")), 2023)
        self.assertEqual(B.solar_year(date_to_jd("2024-02-05")), 2024)
        self.assertEqual(names(B.liu_nian_jz(date_to_jd("2024-06-01"))), "Jia-Chen")
        self.assertEqual(names(B.liu_nian_jz(date_to_jd("2024-01-20"))), "Gui-Mao")
        self.assertEqual(B.liu_nian_jz(date_to_jd("1984-06-01")), 0)        # Jia-Zi year


class TestNatalPillars(unittest.TestCase):
    def test_day_pillar_anchors(self):
        # 2000-01-01 Wu-Wu, 1949-10-01 Jia-Zi, 2024-01-01 Jia-Zi (almanac day pillars).
        for date, want in (("2000-01-01", 54), ("1949-10-01", 0), ("2024-01-01", 0)):
            self.assertEqual(B.natal_pillars(birth(f"{date}T12:00:00Z")).day_jz, want)
        self.assertEqual(names(54), "Wu-Wu")

    def test_reference_charts(self):
        # 1949-10-01 15:30 Beijing civil time = 15:15 local mean time at 116.4 E (Shen
        # hour): Ji-Chou / Gui-You / Jia-Zi / Ren-Shen.
        p = B.natal_pillars(birth("1949-10-01T07:30:00Z", 116.4))
        self.assertEqual([names(j) for j in p.pillars],
                         ["Ji-Chou", "Gui-You", "Jia-Zi", "Ren-Shen"])
        self.assertEqual(p.day_master, 0)
        # 2000-01-01 noon UT, Greenwich: before LiChun 2000 -> Ji-Mao year, Zi month
        # (after DaXue 1999) Bing-Zi, Wu-Wu day, Wu-Wu hour.
        p = B.natal_pillars(birth("2000-01-01T12:00:00Z", 0.0))
        self.assertEqual([names(j) for j in p.pillars],
                         ["Ji-Mao", "Bing-Zi", "Wu-Wu", "Wu-Wu"])
        self.assertEqual(p.stems, (5, 2, 4, 4))
        self.assertEqual(p.branches, (3, 0, 6, 6))

    def test_lichun_boundary_flips_year_and_month(self):
        lc = B.lichun_jd(1990)
        before = B.natal_pillars(birth(iso(lc - 1 / 24)))
        after = B.natal_pillars(birth(iso(lc + 1 / 24)))
        self.assertEqual(names(before.year_jz), "Ji-Si")
        self.assertEqual(names(before.month_jz), "Ding-Chou")
        self.assertEqual(names(after.year_jz), "Geng-Wu")
        self.assertEqual(names(after.month_jz), "Wu-Yin")

    def test_five_tigers(self):
        # First (Yin) month stem by year stem: Jia/Ji Bing, Yi/Geng Wu, Bing/Xin Geng,
        # Ding/Ren Ren, Wu/Gui Jia.
        first = {0: 2, 5: 2, 1: 4, 6: 4, 2: 6, 7: 6, 3: 8, 8: 8, 4: 0, 9: 0}
        for year in range(1984, 1994):
            p = B.natal_pillars(birth(f"{year}-02-20T12:00:00Z"))
            self.assertEqual(p.month_jz % 12, 2)
            self.assertEqual(p.month_jz % 10, first[p.year_jz % 10], year)
            self.assertEqual(p.year_jz, (year - 4) % 60)
        # months advance one JiaZi per Jie through the year
        seq = [B.natal_pillars(birth(f"1990-{m:02d}-20T12:00:00Z")).month_jz
               for m in range(2, 13)]
        self.assertEqual(seq, [(seq[0] + i) % 60 for i in range(11)])

    def test_five_rats_and_hour_boundaries(self):
        # Zi-hour stem by day stem: Jia/Ji Jia, Yi/Geng Bing, Bing/Xin Wu, Ding/Ren Geng,
        # Wu/Gui Ren.
        zi = {0: 0, 5: 0, 1: 2, 6: 2, 2: 4, 7: 4, 3: 6, 8: 6, 4: 8, 9: 8}
        for day in range(1, 11):
            p = B.natal_pillars(birth(f"1990-06-{day:02d}T00:30:00Z"))
            self.assertEqual(p.hour_jz % 12, 0)
            self.assertEqual(p.hour_jz % 10, zi[p.day_jz % 10])
        want = {"00:59:59": 0, "01:00:01": 1, "02:59:59": 1, "03:00:01": 2, "11:00:01": 6,
                "12:59:59": 6, "13:00:01": 7, "21:00:01": 11, "22:59:59": 11, "23:00:01": 0}
        for t, br in want.items():
            self.assertEqual(B.natal_pillars(birth(f"1990-06-15T{t}Z")).hour_jz % 12, br, t)

    def test_day_rolls_at_23_local_mean_time(self):
        a = B.natal_pillars(birth("1990-06-15T22:59:59Z"))
        b = B.natal_pillars(birth("1990-06-15T23:00:01Z"))
        c = B.natal_pillars(birth("1990-06-16T12:00:00Z"))
        self.assertEqual(b.day_jz, (a.day_jz + 1) % 60)
        self.assertEqual(b.day_jz, c.day_jz)
        # 120 E is 8h ahead in mean solar time: 15:00 UTC is 23:00 LMT.
        e1 = B.natal_pillars(birth("1990-06-15T14:59:00Z", 120.0))
        e2 = B.natal_pillars(birth("1990-06-15T15:01:00Z", 120.0))
        self.assertEqual((e1.hour_jz % 12, e2.hour_jz % 12), (11, 0))
        self.assertEqual(e2.day_jz, (e1.day_jz + 1) % 60)
        self.assertEqual(e1.day_jz, a.day_jz)
        # year / month ignore longitude
        self.assertEqual((e1.year_jz, e1.month_jz), (a.year_jz, a.month_jz))

    def test_memoised_and_valid(self):
        b = birth("1975-03-09T04:17:00Z", -73.9)
        self.assertIs(B.natal_pillars(b), B.natal_pillars(b))
        for j in B.natal_pillars(b).pillars:
            self.assertTrue(0 <= j < 60)

    def test_dm_score(self):
        # Jia day master; supporters are Wood (same) and Water (resource).
        strong = B.NatalPillars(0.0, 0.0, B.jz_index(8, 0), B.jz_index(0, 2),
                                B.jz_index(0, 0), B.jz_index(1, 11))
        # stems Ren +1, Jia +1, Yi +1; branches Zi +1, Yin(month) +2, Zi +1, Hai +1
        self.assertEqual(strong.dm_score, 8)
        self.assertTrue(strong.dm_is_strong)
        weak = B.NatalPillars(0.0, 0.0, B.jz_index(6, 8), B.jz_index(7, 9),
                              B.jz_index(0, 6), B.jz_index(2, 2))
        # stems Geng -1, Xin -1, Bing -1; branches Shen -1, You(month) -2, Wu -1, Yin +1
        self.assertEqual(weak.dm_score, -6)
        self.assertFalse(weak.dm_is_strong)
        even = B.NatalPillars(0.0, 0.0, B.jz_index(8, 8), B.jz_index(0, 2),
                              B.jz_index(0, 6), B.jz_index(6, 6))
        # Ren +1, Jia +1, Geng -1; Shen -1, Yin(month) +2, Wu -1, Wu -1 -> 0 (strong at 0)
        self.assertEqual(even.dm_score, 0)
        self.assertTrue(even.dm_is_strong)


class TestDaYun(unittest.TestCase):
    def setUp(self):
        self.b = birth("1990-06-15T12:00:00Z")      # Geng-Wu (Yang) year, Ren-Wu month
        self.n = B.natal_pillars(self.b)

    def test_direction(self):
        self.assertEqual(names(self.n.year_jz), "Geng-Wu")
        self.assertEqual(names(self.n.month_jz), "Ren-Wu")
        self.assertTrue(B.da_yun_forward(6, "M"))       # Yang male
        self.assertFalse(B.da_yun_forward(6, "F"))      # Yang female
        self.assertFalse(B.da_yun_forward(5, "M"))      # Yin male
        self.assertTrue(B.da_yun_forward(5, "F"))       # Yin female

    def test_qi_yun_is_days_over_three(self):
        js = B.jie_jds(1990)
        mangzhong, xiaoshu = js[5], js[6]
        self.assertTrue(mangzhong < self.n.utc_jd < xiaoshu)
        m = B.da_yun(self.n, "M", date_to_jd("2020-06-15"))
        f = B.da_yun(self.n, "F", date_to_jd("2020-06-15"))
        self.assertAlmostEqual(m.start_age_years, (xiaoshu - self.n.utc_jd) / 3.0, places=9)
        self.assertAlmostEqual(f.start_age_years, (self.n.utc_jd - mangzhong) / 3.0, places=9)
        self.assertAlmostEqual(m.start_age_years + f.start_age_years,
                               (xiaoshu - mangzhong) / 3.0, places=9)
        self.assertTrue(0.0 <= m.start_age_years <= 10.6 and 0.0 <= f.start_age_years <= 10.6)

    def test_gender_reverses_sequence(self):
        mj = self.n.month_jz
        for age in (15, 25, 35, 45, 55):
            jd = self.n.utc_jd + age * 365.2425
            m, f = B.da_yun(self.n, "M", jd), B.da_yun(self.n, "F", jd)
            self.assertTrue(m.forward and not f.forward)
            self.assertFalse(m.pre_luck or f.pre_luck)
            self.assertEqual(m.jz, (mj + m.step) % 60)
            self.assertEqual(f.jz, (mj - f.step) % 60)
            self.assertNotEqual(m.jz, f.jz)
        # male starts at ~7.4y (22.3 days to XiaoShu), female at ~3.1y (9.2 days since
        # MangZhong): at age 30 both are in their 3rd pillar.
        jd = self.n.utc_jd + 30 * 365.2425
        self.assertEqual(names(B.da_yun(self.n, "M", jd).jz), "Yi-You")
        self.assertEqual(names(B.da_yun(self.n, "F", jd).jz), "Ji-Mao")

    def test_steps_and_pre_luck(self):
        m = B.da_yun(self.n, "M", self.n.utc_jd + 365.2425)
        self.assertTrue(m.pre_luck)
        self.assertEqual((m.jz, m.step), (self.n.month_jz, 0))
        start = m.start_age_years
        eps = 0.01
        for k in range(1, 8):
            lo = self.n.utc_jd + (start + 10 * (k - 1) + eps) * 365.2425
            hi = self.n.utc_jd + (start + 10 * k - eps) * 365.2425
            self.assertEqual(B.da_yun(self.n, "M", lo).step, k)
            self.assertEqual(B.da_yun(self.n, "M", hi).step, k)
        with self.assertRaises(ValueError):
            B.da_yun(self.n, None, self.n.utc_jd)

    def test_same_age_same_step_for_shifted_partner(self):
        # Shuffled-chart invariant: a partner evaluated at the same age gets a step from
        # their own Qi Yun, and it never depends on anything but (chart, gender, age).
        other = B.natal_pillars(birth("1962-11-03T05:00:00Z", 77.0))
        d = B.da_yun(other, "M", other.utc_jd + 30 * 365.2425)
        self.assertEqual(d, B.da_yun(other, "male", other.utc_jd + 30 * 365.2425))


class TestTenGods(unittest.TestCase):
    def test_jia_row_is_identity(self):
        self.assertEqual([B.ten_god(0, s) for s in range(10)], list(range(10)))
        self.assertEqual((B.BI_JIAN, B.QI_SHA, B.ZHENG_GUAN, B.ZHENG_YIN), (0, 6, 7, 9))
        self.assertEqual(len(B.TEN_GODS), 10)

    def test_known_cells(self):
        cases = [
            (3, 8, B.ZHENG_GUAN),   # Ding sees Ren: Water controls Fire, opposite polarity
            (3, 9, B.QI_SHA),       # Ding sees Gui
            (6, 0, B.PIAN_CAI),     # Geng sees Jia
            (6, 1, B.ZHENG_CAI),    # Geng sees Yi
            (6, 3, B.ZHENG_GUAN),   # Geng sees Ding
            (6, 4, B.PIAN_YIN),     # Geng sees Wu
            (9, 9, B.BI_JIAN), (9, 8, B.JIE_CAI),
            (9, 0, B.SHANG_GUAN),   # Gui sees Jia
            (9, 1, B.SHI_SHEN),     # Gui sees Yi
            (4, 2, B.PIAN_YIN),     # Wu sees Bing
            (4, 3, B.ZHENG_YIN),    # Wu sees Ding
            (1, 6, B.ZHENG_GUAN),   # Yi sees Geng
            (1, 7, B.QI_SHA),       # Yi sees Xin
        ]
        for dm, other, want in cases:
            self.assertEqual(B.ten_god(dm, other), want, (dm, other))

    def test_each_row_is_a_permutation(self):
        for dm in range(10):
            self.assertEqual(sorted(B.ten_god(dm, s) for s in range(10)), list(range(10)))


class TestInteractions(unittest.TestCase):
    def _pairs(self, fn):
        return {(a, b) for a, b in itertools.combinations_with_replacement(range(12), 2)
                if fn(a, b)}

    def test_tables(self):
        self.assertEqual(self._pairs(B.clashes),
                         {(0, 6), (1, 7), (2, 8), (3, 9), (4, 10), (5, 11)})
        self.assertEqual(self._pairs(B.combines),
                         {(0, 1), (2, 11), (3, 10), (4, 9), (5, 8), (6, 7)})
        self.assertEqual(self._pairs(B.harms),
                         {(0, 7), (1, 6), (2, 5), (3, 4), (8, 11), (9, 10)})
        self.assertEqual(self._pairs(B.punishes),
                         {(2, 5), (2, 8), (5, 8), (1, 10), (1, 7), (7, 10), (0, 3),
                          (4, 4), (6, 6), (9, 9), (11, 11)})

    def test_symmetry(self):
        for fn in (B.clashes, B.combines, B.harms, B.punishes):
            for a in range(12):
                for b in range(12):
                    self.assertEqual(fn(a, b), fn(b, a))

    def test_fu_yin_fan_yin(self):
        self.assertTrue(B.fu_yin(17, 17))
        self.assertFalse(B.fu_yin(17, 18))
        jia_zi, geng_wu, wu_wu, bing_wu = 0, B.jz_index(6, 6), 54, B.jz_index(2, 6)
        self.assertTrue(B.fan_yin(jia_zi, geng_wu))     # Metal controls Wood, Zi-Wu clash
        self.assertTrue(B.fan_yin(geng_wu, jia_zi))
        self.assertTrue(B.fan_yin(jia_zi, wu_wu))       # Wood controls Earth, Zi-Wu clash
        self.assertFalse(B.fan_yin(jia_zi, bing_wu))    # Wood produces Fire: no stem clash
        self.assertFalse(B.fan_yin(jia_zi, B.jz_index(6, 8)))   # Geng-Shen: no branch clash
        self.assertTrue(B.stems_control(0, 6) and B.stems_control(6, 0))
        self.assertFalse(B.stems_control(0, 2) or B.stems_control(0, 1) or B.stems_control(0, 8))

    def test_yi_ma_and_frames(self):
        want = {8: 2, 0: 2, 4: 2, 11: 5, 3: 5, 7: 5, 2: 8, 6: 8, 10: 8, 5: 11, 9: 11, 1: 11}
        self.assertEqual({b: B.yi_ma(b) for b in range(12)}, want)
        self.assertEqual(sorted(b for f in B.SAN_HE_FRAMES for b in f), list(range(12)))
        self.assertEqual(B.JIE_LONGITUDES[0], 315.0)
        self.assertEqual(len(B.JIE_LONGITUDES), 12)


if __name__ == "__main__":
    unittest.main()
