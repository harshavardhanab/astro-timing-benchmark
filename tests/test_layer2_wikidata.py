import json
import sqlite3
import tempfile
import unittest
import urllib.parse
from pathlib import Path
from unittest.mock import patch

from astrosoft_dataset import wikidata_verify
from astrosoft_dataset.enrichment.layer2_wikidata import enrich_wikidata
from astrosoft_dataset.enrichment.wikidata_cache import WikidataCache


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _item(qid):
    return {"snaktype": "value", "datavalue": {"value": {"id": qid}}}


def _time(year):
    return {"snaktype": "value", "datavalue": {"value": {
        "time": f"+{year}-00-00T00:00:00Z", "precision": 9,
    }}}


def _person(qid, birth, kind="Q5"):
    return {
        "id": qid,
        "sitelinks": {"enwiki": {"title": "Adèle Example"}},
        "claims": {
            "P31": [{"mainsnak": _item(kind)}],
            "P569": [{"mainsnak": _time(birth)}],
            "P166": [{"mainsnak": _item("Q100"), "qualifiers": {"P585": [_time(1976)]}}],
            "P40": [{"mainsnak": _item("Q200")}],
        },
    }


class Layer2Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.cohort, self.cache, self.output = [root / name for name in ("c.jsonl", "cache.db", "o.jsonl")]
        self.seeds = root / "verified_shard_1.jsonl"
        self.urls = {
            "verified": "https://fr.wikipedia.org/wiki/Adèle_Example",
            "mismatch": "https://en.wikipedia.org/wiki/Namesake",
            "missing": "https://en.wikipedia.org/wiki/Unlinked",
            "nonhuman": "https://en.wikipedia.org/wiki/Institution",
            "no_link": None,
        }
        _write(self.cohort, [
            {"person_id": name, "external_ids": {"wikipedia_url": url},
             "birth": {"local_date": "1950-01-05"}}
            for name, url in self.urls.items()
        ])
        _write(self.seeds, [{"verified_wikipedia_url": self.urls["verified"], "wikidata_qid": "Q1"}])
        self.calls = []

    def fetch(self, url):
        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        self.calls.append(query)
        if query["action"] == ["query"]:
            self.assertEqual(query["titles"], ["Namesake|Unlinked|Institution"])
            return {"query": {"pages": {
                "1": {"title": "Namesake", "pageprops": {"wikibase_item": "Q2"}},
                "2": {"title": "Unlinked"},
                "3": {"title": "Institution", "pageprops": {"wikibase_item": "Q3"}},
            }}}
        entities = {
            "Q1": _person("Q1", 1951),
            "Q2": _person("Q2", 1952),
            "Q3": _person("Q3", 1950, "Q43229"),
            "Q100": {"id": "Q100", "labels": {"en": {"value": "Grand Prize"}}},
            "Q200": {"id": "Q200", "claims": {"P569": [{"mainsnak": _time(1970)}]},
                     "labels": {"en": {"value": "Child Example"}}},
        }
        return {"entities": {qid: entities[qid] for qid in query["ids"][0].split("|")}}

    def run_pipeline(self, **kwargs):
        with patch.object(wikidata_verify.time, "sleep"):
            return enrich_wikidata(self.cohort, self.cache, self.output,
                                   verified_shards=[self.seeds], **kwargs)

    def rows(self):
        return [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]

    def test_seed_identity_labels_sitelink_and_warm_cache(self):
        with patch.object(wikidata_verify, "http_get_json", self.fetch):
            counts = self.run_pipeline()
        rows = self.rows()
        self.assertEqual(counts, {"people": 5, "ok": 1, "events": 1, "identity_mismatch": 2,
                                  "unresolved_qid": 1, "no_wikipedia_url": 1})
        self.assertEqual([r["person_id"] for r in rows], list(self.urls))
        self.assertEqual(rows[0]["wikidata_qid"], "Q1")
        self.assertEqual(rows[0]["wikipedia_en_url"], "https://en.wikipedia.org/wiki/Ad%C3%A8le_Example")
        self.assertEqual(rows[0]["events"][0]["entity_key"], "grand prize")
        self.assertTrue(all(r["wikidata_qid"] is None and not r["events"] for r in rows[1:]))
        self.assertEqual([q.get("props") for q in self.calls], [None, ["claims|sitelinks|labels"], ["labels"]])

        with patch.object(wikidata_verify, "http_get_json", side_effect=AssertionError("network on cache hit")):
            self.assertEqual(self.run_pipeline(), counts)
            self.assertEqual(self.rows(), rows)

    def test_optional_family_and_limit(self):
        with patch.object(wikidata_verify, "http_get_json", self.fetch):
            counts = self.run_pipeline(limit=1, include_related=True)
        self.assertEqual(counts, {"people": 1, "ok": 1, "events": 2})
        events = self.rows()[0]["events"]
        self.assertEqual(events[1]["event_type"], "child_birth")
        self.assertEqual(events[1]["evidence"][0]["date_entity_id"], "Q200")

    def test_failed_api_batch_is_retriable_and_output_is_preserved(self):
        self.output.write_text("previous output\n", encoding="utf-8")
        with patch.object(wikidata_verify, "http_get_json", return_value={"error": {"code": "maxlag"}}):
            with self.assertRaisesRegex(RuntimeError, "MediaWiki batch failed"):
                self.run_pipeline()
        self.assertEqual(self.output.read_text(encoding="utf-8"), "previous output\n")
        with sqlite3.connect(self.cache) as connection:
            cache = WikidataCache(connection)
            self.assertEqual(cache.get_titles("en", ["Namesake", "Unlinked"]), {})
        with patch.object(wikidata_verify, "http_get_json", self.fetch):
            self.assertEqual(self.run_pipeline()["ok"], 1)

    def test_label_lookup_reuses_full_entity_cache(self):
        with sqlite3.connect(self.cache) as connection:
            cache = WikidataCache(connection)
            cache.put_titles("fr", {"Adèle Example": "Q1"})
            cache.put_entities(
                "claims|sitelinks|labels",
                {
                    "Q1": _person("Q1", 1951),
                    "Q100": {"id": "Q100", "labels": {"en": {"value": "Grand Prize"}}},
                },
            )
        with patch.object(wikidata_verify, "http_get_json", side_effect=AssertionError("unexpected network")):
            counts = self.run_pipeline(limit=1)
        self.assertEqual(counts, {"people": 1, "ok": 1, "events": 1})
        self.assertEqual(self.rows()[0]["events"][0]["entity_key"], "grand prize")
