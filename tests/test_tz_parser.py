import unittest

from astrosoft_dataset.enrichment.tz_parser import (
    BirthMoment,
    parse_latitude,
    parse_longitude,
    parse_timezone,
    to_utc,
)


class ParseTimezoneTests(unittest.TestCase):
    def test_hour_tokens(self):
        cases = [
            ("MET h1e (is standard time)", 3600),
            ("EDT h4w (is daylight saving time)", -14400),
            ("EWT h4w (is war time)", -14400),
            ("IST h5e30 (is standard time)", 19800),
            ("GMT h0e (is standard time)", 0),
            ("GMT h0w", 0),
            ("NST h3w30 (is standard time)", -12600),
        ]
        for text, offset in cases:
            with self.subTest(text=text):
                result = parse_timezone(text)
                self.assertEqual(result.family, "h")
                self.assertEqual(result.utc_offset_seconds, offset)
                self.assertIsNone(result.meridian_deg)
                self.assertEqual(result.tz_raw, text)

    def test_meridian_tokens(self):
        cases = [
            ("LMT m12e35", 12 + 35 / 60, 12 * 240 + 35 * 4),
            ("PMT m2e2015", 2.3375, 561),
            ("LMT m21e", 21.0, 5040),
            ("LMT m2e5", 2 + 5 / 60, 500),
            ("LMT m74w00 (is standard time)", -74.0, -17760),
            ("LMT m74W00", -74.0, -17760),
            ("LMT m0e0000", 0.0, 0),
        ]
        for text, deg, offset in cases:
            with self.subTest(text=text):
                result = parse_timezone(text)
                self.assertEqual(result.family, "m")
                self.assertAlmostEqual(result.meridian_deg, deg)
                self.assertEqual(result.utc_offset_seconds, offset)

    def test_data_source_truncation_and_whitespace(self):
        result = parse_timezone("EDT h4w (is daylight saving time)\xa0 Data source BC/BR in hand h9e")
        self.assertEqual(result.tz_raw, "EDT h4w (is daylight saving time)")
        self.assertEqual(result.utc_offset_seconds, -14400)
        result = parse_timezone("  MET   h1e\n(is standard time) DATA SOURCE x")
        self.assertEqual(result.tz_raw, "MET h1e (is standard time)")

    def test_abbreviation_is_not_a_token(self):
        self.assertIsNone(parse_timezone("MET (is standard time)"))
        self.assertIsNone(parse_timezone("H1E (is standard time)"))
        self.assertIsNone(parse_timezone("LMT"))

    def test_first_token_wins(self):
        self.assertEqual(parse_timezone("XXX h1e m5e").family, "h")
        self.assertEqual(parse_timezone("XXX m5e h1e").family, "m")

    def test_direction_case_insensitive(self):
        self.assertEqual(parse_timezone("MET h1E").utc_offset_seconds, 3600)

    def test_rejections(self):
        cases = [
            None,
            123,
            "",
            "no token here",
            "XXX h17e",
            "XXX h16e01",
            "XXX h5e60",
            "XXX m181e",
            "XXX m10e6000",
            "XXX m10e0060",
            "XXX m181e00",
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assertIsNone(parse_timezone(text))

    def test_boundaries_accepted(self):
        self.assertEqual(parse_timezone("XXX h16e").utc_offset_seconds, 57600)
        self.assertEqual(parse_timezone("XXX m180w").utc_offset_seconds, -43200)


class CoordinateTests(unittest.TestCase):
    def test_latitude(self):
        for token, expected in [("59n55", 59.91667), ("33s52", -33.86667), (" 00N00 ", 0.0), ("90n00", 90.0)]:
            with self.subTest(token=token):
                self.assertEqual(parse_latitude(token), expected)

    def test_longitude(self):
        for token, expected in [("10e45", 10.75), ("74w00", -74.0), ("180w00", -180.0), ("5E30", 5.5)]:
            with self.subTest(token=token):
                self.assertEqual(parse_longitude(token), expected)

    def test_latitude_rejections(self):
        for token in [None, 5, "", "91n00", "90n01", "45n60", "45e30", "45n5", "abc"]:
            with self.subTest(token=token):
                self.assertIsNone(parse_latitude(token))

    def test_longitude_rejections(self):
        for token in [None, 5, "", "181e00", "180e01", "10e60", "10n30", "10e5", "abc"]:
            with self.subTest(token=token):
                self.assertIsNone(parse_longitude(token))


class ToUtcTests(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(
            to_utc("21 February 1911", "03:00", 3600),
            BirthMoment("1911-02-21", "03:00", "1911-02-21T02:00:00Z"),
        )

    def test_meridian_offset_leaves_seconds(self):
        result = to_utc("1 May 1900", "12:00", 561)
        self.assertEqual(result.utc_iso, "1900-05-01T11:50:39Z")

    def test_boundary_crossings(self):
        cases = [
            ("1 March 1950", "00:30", 3600, "1950-02-28T23:30:00Z"),
            ("1 January 1950", "00:30", 3600, "1949-12-31T23:30:00Z"),
            ("31 December 1950", "23:30", -3600, "1951-01-01T00:30:00Z"),
            ("28 February 1952", "23:00", -7200, "1952-02-29T01:00:00Z"),
            ("30 June 1950", "22:00", -14400, "1950-07-01T02:00:00Z"),
        ]
        for birth_date, time, offset, expected in cases:
            with self.subTest(birth_date=birth_date, time=time):
                self.assertEqual(to_utc(birth_date, time, offset).utc_iso, expected)

    def test_formatting_and_tolerance(self):
        result = to_utc("  5   MARCH  0999 ", "9:05", 0)
        self.assertEqual(result, BirthMoment("0999-03-05", "09:05", "0999-03-05T09:05:00Z"))

    def test_rejections(self):
        cases = [
            (None, "03:00"),
            ("21 February 1911", None),
            (5, "03:00"),
            ("31 February 1911", "03:00"),
            ("21 Febtober 1911", "03:00"),
            ("February 1911", "03:00"),
            ("21 February 1911", "24:00"),
            ("21 February 1911", "12:60"),
            ("21 February 1911", "noon"),
            ("21 February 0000", "03:00"),
            ("1 January 0001", "00:00"),
            ("31 December 9999", "23:59"),
        ]
        for birth_date, time in cases:
            with self.subTest(birth_date=birth_date, time=time):
                offset = -3600 if birth_date == "31 December 9999" else (3600 if birth_date == "1 January 0001" else 0)
                self.assertIsNone(to_utc(birth_date, time, offset))


if __name__ == "__main__":
    unittest.main()
