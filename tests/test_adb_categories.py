import unittest

from astrosoft_dataset.enrichment.adb_categories import (
    NATAL_CATEGORY_BUCKETS,
    normalize_categories,
)


class NormalizeCategoriesTests(unittest.TestCase):
    def test_returns_all_eight_buckets_in_schema_order(self):
        result = normalize_categories([])

        self.assertEqual(
            list(result),
            [
                "vocation",
                "personal",
                "family",
                "traits",
                "diagnoses",
                "notable",
                "lifestyle",
                "passions",
            ],
        )
        self.assertEqual(result, {bucket: [] for bucket in NATAL_CATEGORY_BUCKETS})

    def test_groups_case_insensitively_and_preserves_detail_after_first_colon(self):
        result = normalize_categories(
            [
                "Vocation:  Entertainment : Actor/ Actress ",
                "pErSoNaL: Death : Illness/ Disease (Throat infection)",
                "Family: Adopted: child",
            ]
        )

        self.assertEqual(
            result["vocation"], ["Entertainment : Actor/ Actress"]
        )
        self.assertEqual(
            result["personal"],
            ["Death : Illness/ Disease (Throat infection)"],
        )
        self.assertEqual(result["family"], ["Adopted: child"])

    def test_preserves_input_order_and_stably_deduplicates_normalized_details(self):
        result = normalize_categories(
            [
                "Traits:  Calm   demeanor",
                "TRAITS: Calm demeanor",
                "Traits: Curious",
                "Traits: Calm\u00a0demeanor",
            ]
        )

        self.assertEqual(result["traits"], ["Calm demeanor", "Curious"])

    def test_skips_unknown_buckets_missing_colons_and_empty_details(self):
        result = normalize_categories(
            [
                "Unknown: ignored",
                "Entertainment: Actor",
                "Vocation:",
                "Personal:   ",
            ]
        )

        self.assertTrue(all(values == [] for values in result.values()))


if __name__ == "__main__":
    unittest.main()
