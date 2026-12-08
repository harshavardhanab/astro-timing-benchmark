import sqlite3
import tempfile
import unittest
from pathlib import Path

from astrosoft_dataset.enrichment.wikidata_cache import WikidataCache


class WikidataCacheTests(unittest.TestCase):
    def test_title_roundtrip_and_negative_entries(self):
        connection = sqlite3.connect(":memory:")
        cache = WikidataCache(connection)

        cache.put_titles("en", {"Ada Lovelace": "Q7259", "Unknown": None})

        self.assertEqual(
            cache.get_titles("en", ["Ada Lovelace", "Unknown", "Unqueried"]),
            {"Ada Lovelace": "Q7259", "Unknown": None},
        )
        self.assertEqual(cache.get_titles("fr", ["Ada Lovelace"]), {})

    def test_entity_roundtrip_and_negative_entries(self):
        connection = sqlite3.connect(":memory:")
        cache = WikidataCache(connection)
        entity = {"id": "Q7259", "labels": {"en": {"value": "Ada"}}}

        cache.put_entities("dump-v1", {"Q7259": entity, "Q0": None})

        self.assertEqual(
            cache.get_entities("dump-v1", ["Q7259", "Q0", "Q1"]),
            {"Q7259": entity, "Q0": None},
        )
        self.assertEqual(cache.get_entities("dump-v2", ["Q7259"]), {})

    def test_seed_entries_win_when_replace_is_false(self):
        connection = sqlite3.connect(":memory:")
        cache = WikidataCache(connection)
        cache.put_titles("en", {"Seeded": "Q1", "Keep miss": None})

        cache.put_titles(
            "en",
            {"Seeded": "Q2", "Keep miss": "Q3", "New": "Q4"},
            replace=False,
        )

        self.assertEqual(
            cache.get_titles("en", ["Seeded", "Keep miss", "New"]),
            {"Seeded": "Q1", "Keep miss": None, "New": "Q4"},
        )

    def test_entries_persist_after_reopening_database(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.sqlite"
            with sqlite3.connect(path) as connection:
                cache = WikidataCache(connection)
                cache.put_titles("en", {"Ada": "Q7259"})
                cache.put_entities("snapshot", {"Q7259": {"id": "Q7259"}})

            with sqlite3.connect(path) as connection:
                cache = WikidataCache(connection)
                self.assertEqual(cache.get_titles("en", ["Ada"]), {"Ada": "Q7259"})
                self.assertEqual(
                    cache.get_entities("snapshot", ["Q7259"]),
                    {"Q7259": {"id": "Q7259"}},
                )

    def test_large_queries_are_split_into_bounded_batches(self):
        connection = sqlite3.connect(":memory:")
        cache = WikidataCache(connection)
        titles = {f"Title {index}": f"Q{index}" for index in range(1200)}
        cache.put_titles("en", titles)

        self.assertEqual(cache.get_titles("en", list(titles)), titles)


if __name__ == "__main__":
    unittest.main()
