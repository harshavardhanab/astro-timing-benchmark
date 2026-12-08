import unittest

from astrosoft_dataset.enrichment.schema import is_foreign_residence


class AdbResidenceTests(unittest.TestCase):
    def test_countries_in_birth_place_and_residence(self):
        cases = [
            ("Moved to London, England", "New York, USA", True),
            ("Moved to Toronto, Canada", "London, UK", True),
            ("Moved to Los Angeles, California, USA", "New York, United States", False),
            ("Moved from Boston to New York", "Chicago, USA", False),
            ("Moved to Georgia", "Atlanta, USA", False),
            ("Moved to Tbilisi, Georgia", "Atlanta, Georgia, USA", True),
            ("Moved to France with us", "London, UK", True),
            ("Moved to Paris", "New York, USA", False),
            ("Moved to Paris, France", "Paris, France", False),
            ("Moved to Paris, France and London, UK", "New York, USA", False),
            ("Moved abroad", "New York, USA", False),
            ("Moved to London, England", "", False),
            ("", "New York, USA", False),
            ("Moved to Türkiye", "Bristol, England", True),
            ("Moved to Niger State", "Abuja, Nigeria", False),
            ("Moved to São Tomé and Príncipe", "Abuja, Nigeria", True),
            ("Moved to New Mexico", "Austin, Texas, USA", False),
            ("Moved to New Mexico, USA", "Austin, Texas, USA", False),
            ("Moved to New Mexico, USA", "Sydney, Australia", True),
            ("Moved to New South Wales", "Melbourne, Australia", False),
            ("Moved to Paris, France", "Albuquerque, New Mexico, USA", True),
            ("Moved to Paris, France", "Sydney, New South Wales, Australia", True),
            ("Moved to New South Wales, Australia", "Santa Fe, New Mexico, USA", True),
            ("Moved to New Mexico, then Mexico", "Sydney, Australia", True),
            ("Moved to New South Wales and later Wales", "New York, USA", True),
            ("Moved to Mexico", "New York, USA", True),
            ("Moved to Wales", "New York, USA", True),
        ]
        for detail, birth_place, expected in cases:
            with self.subTest(detail=detail, birth_place=birth_place):
                self.assertIs(is_foreign_residence(detail, birth_place), expected)
