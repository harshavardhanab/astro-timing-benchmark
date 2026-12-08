from __future__ import annotations

import unittest
import urllib.parse
from unittest.mock import patch

from astrosoft_dataset import wikidata_verify as verifier


class WikidataVerifyTests(unittest.TestCase):
    def patch_get(self, fake_get):
        patcher = patch.object(verifier, "http_get_json", fake_get)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_resolve_titles_normalization_redirect_and_missing(self):
        seen = []

        def fake_get(url):
            seen.append(url)
            return {
                "query": {
                    "normalized": [{"from": "new york", "to": "New york"}],
                    "redirects": [{"from": "New york", "to": "New York City"}],
                    "pages": {
                        "1": {"title": "New York City", "pageprops": {"wikibase_item": "Q60"}},
                        "2": {"title": "Missing"},
                    },
                }
            }

        self.patch_get(fake_get)
        assert verifier.resolve_titles_to_qids("en", ["new york", "Missing"], delay=0) == {"new york": "Q60"}
        params = urllib.parse.parse_qs(urllib.parse.urlparse(seen[0]).query)
        assert params["titles"] == ["new york|Missing"]


    def test_resolve_batches_of_50(self):
        calls = []

        def fake_get(url):
            titles = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["titles"][0].split("|")
            calls.append(titles)
            return {"query": {"pages": {}}}

        self.patch_get(fake_get)
        assert verifier.resolve_titles_to_qids("en", [f"T{i}" for i in range(101)], delay=0) == {}
        assert list(map(len, calls)) == [50, 50, 1]


    def test_fetch_entities_configurable_props_and_languages(self):
        seen = []

        def fake_get(url):
            seen.append(url)
            return {"entities": {"Q1": {"claims": {}, "labels": {"fr": {"value": "Un"}}}}}

        self.patch_get(fake_get)
        assert verifier.fetch_wikidata_entities(["Q1"], delay=0, props="labels", languages="fr") == {
            "Q1": {"is_human": False, "birth_dates": [], "label_en": None}
        }
        params = urllib.parse.parse_qs(urllib.parse.urlparse(seen[0]).query)
        assert params["props"] == ["labels"]
        assert params["languages"] == ["fr"]


    def test_fetch_missing_entity_is_valid(self):
        self.patch_get(lambda _url: {"entities": {"Q1": {"missing": ""}}})
        assert verifier.fetch_wikidata_entities(["Q1"], delay=0, strict=True) == {}

    def test_raw_payload_preserves_sitelinks_and_resolves_redirects(self):
        entity = {"id": "Q2", "sitelinks": {"enwiki": {"title": "Example"}}}
        self.patch_get(lambda _url: {
            "entities": {"Q2": entity}, "redirects": [{"from": "Q1", "to": "Q2"}],
        })
        self.assertEqual(
            verifier.fetch_raw_wikidata_entities(["Q1"], delay=0, strict=True),
            {"Q1": entity},
        )

    def test_retry_after_supports_dates_and_delays(self):
        with patch.object(verifier.time, "time", return_value=0):
            self.assertEqual(verifier._retry_delay("Thu, 01 Jan 1970 00:01:00 GMT", 0), 60)
        self.assertEqual(verifier._retry_delay("45", 0), 45)

    def test_strict_title_resolution_rejects_missing_page_entries(self):
        self.patch_get(lambda _url: {"query": {"pages": {}}})
        with self.assertRaisesRegex(RuntimeError, "missing page entry"):
            verifier.resolve_titles_to_qids("en", ["Example"], delay=0, strict=True)


    def test_strict_wikidata_rejects_api_error_and_incomplete_envelope(self):
        for payload in ({"error": {"code": "bad"}}, {"entities": {}}):
            self.patch_get(lambda _url, payload=payload: payload)
            with self.assertRaises(RuntimeError):
                verifier.fetch_wikidata_entities(["Q1"], delay=0, strict=True)


    def test_strict_title_resolution_rejects_api_error_and_malformed_envelope(self):
        for payload in ({"error": {"code": "bad"}}, {"query": {"pages": []}}):
            self.patch_get(lambda _url, payload=payload: payload)
            with self.assertRaises(RuntimeError):
                verifier.resolve_titles_to_qids("en", ["Title"], delay=0, strict=True)


    def test_strict_network_failure_is_propagated(self):
        def fail(_url):
            raise OSError("offline")

        self.patch_get(fail)
        with self.assertRaisesRegex(RuntimeError, "Wikidata batch failed"):
            verifier.fetch_wikidata_entities(["Q1"], delay=0, strict=True)
        with self.assertRaisesRegex(RuntimeError, "MediaWiki batch failed"):
            verifier.resolve_titles_to_qids("en", ["Title"], delay=0, strict=True)


class HttpGetJsonTests(unittest.TestCase):
    def test_requests_and_decodes_gzip(self):
        import gzip
        from email.message import Message
        from unittest.mock import MagicMock

        for encoding, body in (("gzip", gzip.compress(b'{"ok": 1}')), (None, b'{"ok": 1}')):
            headers = Message()
            if encoding:
                headers["Content-Encoding"] = encoding
            response = MagicMock()
            response.__enter__.return_value = response
            response.read.return_value = body
            response.headers = headers
            with self.subTest(encoding=encoding), patch.object(
                verifier.urllib.request, "urlopen", return_value=response
            ) as urlopen:
                self.assertEqual(verifier.http_get_json("https://example.org"), {"ok": 1})
                self.assertEqual(urlopen.call_args.args[0].get_header("Accept-encoding"), "gzip")
