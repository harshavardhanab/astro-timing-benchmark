from html.parser import HTMLParser
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

from astrosoft_dataset.merge_pages import collect_records, merge_pages


class _MiniTag:
    def __init__(self, name: str, attrs: dict[str, str]):
        self.name = name
        self.attrs: dict[str, object] = {}
        for key, value in attrs.items():
            if key == "class":
                self.attrs[key] = value.split() if value else []
            else:
                self.attrs[key] = value
        self.children: list[_MiniTag] = []
        self._text_parts: list[str] = []

    def get(self, key: str, default=None):
        return self.attrs.get(key, default)

    def get_text(self, strip: bool = False) -> str:
        parts = list(self._text_parts) + [child.get_text(strip=False) for child in self.children]
        text = "".join(parts)
        return text.strip() if strip else text

    def _walk(self):
        for child in self.children:
            yield child
            yield from child._walk()

    def select(self, selector: str) -> list["_MiniTag"]:
        parts = selector.split()
        matches: list[_MiniTag] = [self]
        for part in parts:
            next_matches: list[_MiniTag] = []
            for node in matches:
                for desc in node._walk():
                    if _matches_simple(desc, part):
                        next_matches.append(desc)
            matches = next_matches
        return matches

    def select_one(self, selector: str) -> "_MiniTag | None":
        found = self.select(selector)
        return found[0] if found else None


def _matches_simple(node: _MiniTag, selector: str) -> bool:
    if selector.startswith("#"):
        return node.attrs.get("id") == selector[1:]
    if selector.startswith("."):
        return selector[1:] in (node.attrs.get("class") or [])
    return node.name == selector


class _MiniSoupParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.root = _MiniTag("document", {})
        self.stack = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        node = _MiniTag(tag, attr_map)
        self.stack[-1].children.append(node)
        self.stack.append(node)

    def handle_endtag(self, tag: str) -> None:
        for idx in range(len(self.stack) - 1, 0, -1):
            if self.stack[idx].name == tag:
                del self.stack[idx:]
                break

    def handle_data(self, data: str) -> None:
        self.stack[-1]._text_parts.append(data)


class _MiniBeautifulSoup(_MiniTag):
    def __init__(self, html: str, parser: str = "html.parser"):
        super().__init__("document", {})
        dom = _MiniSoupParser()
        dom.feed(html)
        dom.close()
        self.children = dom.root.children


def _import_scraper_with_fallback():
    try:
        from bs4 import BeautifulSoup as real_bs4
        from astrosoft_dataset.scraper import list_entry_urls_from_allpages as fn

        return real_bs4, fn
    except ModuleNotFoundError:
        if "requests" not in sys.modules:
            req_mod = types.ModuleType("requests")
            req_mod.Session = object
            adapters_mod = types.ModuleType("requests.adapters")
            adapters_mod.HTTPAdapter = object
            adapters_mod.Retry = object
            sys.modules["requests"] = req_mod
            sys.modules["requests.adapters"] = adapters_mod
        if "bs4" not in sys.modules:
            bs4_mod = types.ModuleType("bs4")
            bs4_mod.BeautifulSoup = _MiniBeautifulSoup
            sys.modules["bs4"] = bs4_mod
        if "tqdm" not in sys.modules:
            tqdm_mod = types.ModuleType("tqdm")
            tqdm_mod.tqdm = lambda iterable=None, **kwargs: iterable
            sys.modules["tqdm"] = tqdm_mod

        from bs4 import BeautifulSoup as soup_cls
        from astrosoft_dataset.scraper import list_entry_urls_from_allpages as fn

        return soup_cls, fn


BeautifulSoup, list_entry_urls_from_allpages = _import_scraper_with_fallback()


def _valid_record(
    url: str,
    title: str = "Duerk, Alene",
    *,
    wikipedia_url: str | None = None,
    wikipedia_candidates: list[str] | None = None,
    biography: str = "Sample biography.",
    **overrides,
) -> dict:
    record = {
        "title": title,
        "url": url,
        "wikipedia_url": wikipedia_url,
        "wikipedia_candidates": wikipedia_candidates,
        "name": title,
        "gender": "F",
        "rodden_rating": "AA",
        "biography": biography,
        "birth": {
            "date": "29 March 1920",
            "time_24h": "12:00",
            "place_text": "Defiance, Ohio",
            "lat_token": "41n17",
            "lon_token": "84w21",
            "timezone_text": "CST h6w",
        },
        "events": [],
        "categories_textual": ["Vocation : Military : Military service"],
        "catlinks": ["People"],
    }
    record.update(overrides)
    return record


def _write_jsonl(path: Path, rows: list[dict], *, mtime_ns: int | None = None) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    if mtime_ns is not None:
        os.utime(path, ns=(mtime_ns, mtime_ns))


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class AllPagesRedirectFilterTests(unittest.TestCase):
    def test_skips_redirect_list_items_and_anchors(self):
        html = """
        <html><body>
          <div id="mw-content-text">
            <ul class="mw-allpages-chunk">
              <li><a href="/astro-databank/Dietzel,_Paul" title="Dietzel, Paul">Dietzel, Paul</a></li>
              <li class="allpagesredirect"><a href="/astro-databank/Dietzel,_Pau" class="mw-redirect" title="Dietzel, Pau">Dietzel, Pau</a></li>
              <li class="allpagesredirect"><a href="/astro-databank/Duerk,_Alene_Bertha" title="Duerk, Alene Bertha">Duerk, Alene Bertha</a></li>
              <li><a href="/astro-databank/Duerk,_Alene_Alias" class="mw-redirect" title="Duerk, Alene Alias">Duerk, Alene Alias</a></li>
              <li><a href="/astro-databank/Duerk,_Alene" title="Duerk, Alene">Duerk, Alene</a></li>
              <li><a href="/astro-databank/Special:AllPages" title="Special:AllPages">Special</a></li>
              <li><a href="/astro-databank/Help:Contents" title="Help:Contents">Help</a></li>
              <li><a href="/wiki/Not_ADB">Other</a></li>
              <li><span>No link</span></li>
            </ul>
          </div>
        </body></html>
        """
        soup = BeautifulSoup(html, "html.parser")
        urls = list_entry_urls_from_allpages(
            soup,
            "https://www.astro.com/wiki/astro-databank/index.php?title=Special:AllPages&from=D",
        )
        self.assertEqual(
            urls,
            [
                "https://www.astro.com/astro-databank/Dietzel,_Paul",
                "https://www.astro.com/astro-databank/Duerk,_Alene",
            ],
        )

    def test_returns_empty_when_content_root_missing(self):
        soup = BeautifulSoup("<html><body><div>empty</div></body></html>", "html.parser")
        self.assertEqual(
            list_entry_urls_from_allpages(soup, "https://www.astro.com/wiki/astro-databank/index.php"),
            [],
        )


class MergePagesTitleDedupeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.input_dir = self.root / "adb_pages"
        self.input_dir.mkdir()
        self.output_path = self.root / "astro_databank.jsonl"

    def test_prefers_canonical_slug_regardless_of_order_and_score(self):
        redirect_url = "https://www.astro.com/astro-databank/Duerk,_Alene_Bertha"
        canonical_url = "https://www.astro.com/astro-databank/Duerk,_Alene"

        # Redirect appears first and is newer + has a higher validation score (extra source_notes),
        # but canonical URL must still win because its decoded slug matches title.
        redirect_rec = _valid_record(
            redirect_url,
            title="Duerk, Alene",
            source_notes="Extra notes",
            collector="Collector A",
        )
        canonical_rec = _valid_record(canonical_url, title="Duerk, Alene")

        _write_jsonl(self.input_dir / "01_a.jsonl", [redirect_rec], mtime_ns=2_000_000_000)
        _write_jsonl(self.input_dir / "02_b.jsonl", [canonical_rec], mtime_ns=1_000_000_000)

        stats = merge_pages(self.input_dir, self.output_path)
        rows = _read_jsonl(self.output_path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["url"], canonical_url)
        self.assertEqual(stats.written, 1)
        self.assertEqual(stats.skipped_duplicates, 1)
        self.assertEqual(stats.skipped_title_duplicates, 1)

        # Canonical appearing first produces the exact same canonical winner.
        _write_jsonl(self.input_dir / "01_a.jsonl", [canonical_rec], mtime_ns=1_000_000_000)
        _write_jsonl(self.input_dir / "02_b.jsonl", [redirect_rec], mtime_ns=2_000_000_000)
        stats2 = merge_pages(self.input_dir, self.output_path)
        rows2 = _read_jsonl(self.output_path)
        self.assertEqual(len(rows2), 1)
        self.assertEqual(rows2[0]["url"], canonical_url)
        self.assertEqual(stats2.skipped_duplicates, 1)

    def test_coalesces_wikipedia_metadata_onto_shallow_copy_of_winner(self):
        ascii_redirect = "https://www.astro.com/astro-databank/Bastide,_Francois_Regis"
        canonical_accented = "https://www.astro.com/astro-databank/Bastide,_Fran%C3%A7ois_R%C3%A9gis"
        wiki_url = "http://fr.wikipedia.org/wiki/Fran%C3%A7ois-R%C3%A9gis_Bastide"

        redirect_rec = _valid_record(
            ascii_redirect,
            title="Bastide, François Régis",
            wikipedia_url=wiki_url,
            wikipedia_candidates=[wiki_url],
        )
        canonical_rec = _valid_record(
            canonical_accented,
            title="Bastide, François Régis",
            wikipedia_url=None,
            wikipedia_candidates=None,
        )

        _write_jsonl(self.input_dir / "b.jsonl", [redirect_rec, canonical_rec])

        selected, stats = collect_records(self.input_dir)
        self.assertEqual(stats.written, 1)
        self.assertEqual(stats.skipped_duplicates, 1)
        self.assertEqual(selected[0].record["url"], canonical_accented)
        self.assertEqual(selected[0].record["wikipedia_url"], wiki_url)
        self.assertEqual(selected[0].record["wikipedia_candidates"], [wiki_url])
        self.assertIsNone(canonical_rec["wikipedia_url"])

    def test_coalesce_preserves_existing_winner_wikipedia_and_candidates(self):
        redirect_url = "https://www.astro.com/astro-databank/Foo,_Bar_Alias"
        canonical_url = "https://www.astro.com/astro-databank/Foo,_Bar"

        # Case 1: Winner has existing candidates and empty wikipedia_url -> keep existing candidates.
        redirect_rec = _valid_record(
            redirect_url,
            title="Foo, Bar",
            wikipedia_url="https://en.wikipedia.org/wiki/Donor",
            wikipedia_candidates=["https://en.wikipedia.org/wiki/Donor"],
        )
        canonical_rec = _valid_record(
            canonical_url,
            title="Foo, Bar",
            wikipedia_url="",
            wikipedia_candidates=["https://en.wikipedia.org/wiki/Existing"],
        )
        _write_jsonl(self.input_dir / "p.jsonl", [redirect_rec, canonical_rec])
        selected, _ = collect_records(self.input_dir)
        self.assertEqual(selected[0].record["wikipedia_url"], "https://en.wikipedia.org/wiki/Donor")
        self.assertEqual(selected[0].record["wikipedia_candidates"], ["https://en.wikipedia.org/wiki/Existing"])

        # Case 2: Winner already has non-empty wikipedia_url -> do not overwrite.
        canonical_with_wiki = _valid_record(
            canonical_url,
            title="Foo, Bar",
            wikipedia_url="https://en.wikipedia.org/wiki/Winner",
            wikipedia_candidates=["https://en.wikipedia.org/wiki/Winner"],
        )
        _write_jsonl(self.input_dir / "p.jsonl", [redirect_rec, canonical_with_wiki])
        selected2, _ = collect_records(self.input_dir)
        self.assertEqual(selected2[0].record["wikipedia_url"], "https://en.wikipedia.org/wiki/Winner")

    def test_tie_breaks_with_should_replace_when_neither_slug_matches(self):
        alias1 = "https://www.astro.com/astro-databank/Alias_One"
        alias2 = "https://www.astro.com/astro-databank/Alias_Two"

        older = _valid_record(alias1, title="Canonical Name", source_notes="Lots of notes")
        newer = _valid_record(alias2, title="Canonical Name")

        # Newer mtime wins when neither URL slug matches title.
        _write_jsonl(self.input_dir / "01.jsonl", [older], mtime_ns=1_000_000_000)
        _write_jsonl(self.input_dir / "02.jsonl", [newer], mtime_ns=2_000_000_000)
        selected, stats = collect_records(self.input_dir)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].record["url"], alias2)
        self.assertEqual(stats.skipped_duplicates, 1)

        # Equal mtime -> higher validation score wins.
        _write_jsonl(self.input_dir / "01.jsonl", [older], mtime_ns=2_000_000_000)
        _write_jsonl(self.input_dir / "02.jsonl", [newer], mtime_ns=2_000_000_000)
        selected2, _ = collect_records(self.input_dir)
        self.assertEqual(len(selected2), 1)
        self.assertEqual(selected2[0].record["url"], alias1)

    def test_skips_generic_error_titles_empty_titles_and_invalid_records(self):
        login1 = _valid_record("https://www.astro.com/astro-databank/Page_One", title="Login required")
        login2 = _valid_record("https://www.astro.com/astro-databank/Page_Two", title="login required")
        empty1 = _valid_record("https://www.astro.com/astro-databank/Empty_One", title="   ", name="Empty One")
        empty2 = _valid_record("https://www.astro.com/astro-databank/Empty_Two", title="", name="Empty Two")
        invalid_dup = {
            "url": "https://www.astro.com/astro-databank/Invalid_Dup",
            "title": "Duerk, Alene",
        }
        canonical = _valid_record("https://www.astro.com/astro-databank/Duerk,_Alene", title="Duerk, Alene")

        _write_jsonl(
            self.input_dir / "mixed.jsonl",
            [login1, login2, empty1, empty2, invalid_dup, canonical],
        )

        selected, stats = collect_records(self.input_dir, invalid_only_urls_mode="keep")
        self.assertEqual(len(selected), 6)
        self.assertEqual(stats.skipped_duplicates, 0)
        self.assertEqual(stats.skipped_title_duplicates, 0)
        self.assertEqual(stats.invalid_records, 1)

    def test_no_dedupe_preserves_all_rows_and_counts_combine_url_and_title_dups(self):
        canonical_url = "https://www.astro.com/astro-databank/Duerk,_Alene"
        redirect_url = "https://www.astro.com/astro-databank/Duerk,_Alene_Bertha"

        rec1 = _valid_record(canonical_url, title="Duerk, Alene")
        rec2 = _valid_record(canonical_url, title="Duerk, Alene")
        rec3 = _valid_record(redirect_url, title="Duerk, Alene")

        _write_jsonl(self.input_dir / "dups.jsonl", [rec1, rec2, rec3])

        # With --no-dedupe (dedupe_by_url=False), no URL or title deduplication occurs.
        no_dedupe_selected, no_dedupe_stats = collect_records(self.input_dir, dedupe_by_url=False)
        self.assertEqual(len(no_dedupe_selected), 3)
        self.assertEqual(no_dedupe_stats.written, 3)
        self.assertEqual(no_dedupe_stats.skipped_duplicates, 0)
        self.assertEqual(no_dedupe_stats.skipped_title_duplicates, 0)

        # With dedupe enabled, 1 URL duplicate + 1 title duplicate = 2 skipped_duplicates.
        dedupe_selected, dedupe_stats = collect_records(self.input_dir, dedupe_by_url=True)
        self.assertEqual(len(dedupe_selected), 1)
        self.assertEqual(dedupe_selected[0].record["url"], canonical_url)
        self.assertEqual(dedupe_stats.written, 1)
        self.assertEqual(dedupe_stats.skipped_duplicates, 2)
        self.assertEqual(dedupe_stats.skipped_title_duplicates, 1)


if __name__ == "__main__":
    unittest.main()
