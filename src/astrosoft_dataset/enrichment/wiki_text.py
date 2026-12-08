"""Fetch, cache and trim Wikipedia plain text for Layer 3."""

from __future__ import annotations

import re
import sqlite3
import time
import unicodedata
import urllib.parse
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor

from ..wikidata_verify import http_get_json
from .progress import Bar, Silent

_Link = tuple[str, str]

# Sections with no dated events of the subject; their subsections go with them.
# Lists of works (filmography, discography, bibliography) are kept.
_TAIL_SECTIONS = {
    "references", "external links", "see also", "notes", "further reading",
    "sources", "citations", "footnotes",
    # The same sections in the other cohort languages.
    "notes et références", "références", "liens externes", "voir aussi", "articles connexes",
    "einzelnachweise", "weblinks", "siehe auch", "anmerkungen",
    "note", "collegamenti esterni", "voci correlate", "altri progetti",
    "referencias", "enlaces externos", "véase también", "notas",
    "referências", "ligações externas", "ver também",
    "referenties", "externe links", "zie ook", "voetnoten",
    "referanser", "eksterne lenker", "se også", "kilder",
    "referenser", "externa länkar", "se även", "källor", "noter",
    "przypisy", "linki zewnętrzne", "zobacz też",
    "примечания", "ссылки", "см. также",
}
_HEADING = re.compile(r"^(={2,6})\s*(.*?)\s*\1$")


def normalize_text(text: str) -> str:
    """NFKC with whitespace runs collapsed; line breaks between blocks are kept."""
    text = unicodedata.normalize("NFKC", text)
    lines = (re.sub(r"\s+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def trim_article(text: str) -> str:
    """Normalize an extract and drop the reference sections at its tail."""
    kept = []
    skip_level = None
    for line in normalize_text(text).splitlines():
        heading = _HEADING.match(line)
        if heading:
            level = len(heading.group(1))
            if skip_level is not None and level > skip_level:
                continue
            skip_level = level if heading.group(2).casefold() in _TAIL_SECTIONS else None
            if skip_level is None:
                # Canonical form, whatever spacing the extract used.
                line = f"{heading.group(1)} {heading.group(2)} {heading.group(1)}"
        if skip_level is None:
            kept.append(line)
    return "\n".join(kept)


def fetch_extract(lang: str, title: str) -> str | None:
    """Return the article's plain text, or ``None`` when the page does not exist."""
    query = urllib.parse.urlencode({
        "action": "query", "format": "json", "formatversion": "2", "prop": "extracts",
        "explaintext": "1", "exsectionformat": "wiki", "redirects": "1", "titles": title,
    })
    data = http_get_json(f"https://{lang}.wikipedia.org/w/api.php?{query}")
    pages = (data.get("query") or {}).get("pages") or []
    if "error" in data or not pages:
        raise RuntimeError(f"unexpected MediaWiki response for {lang}:{title}")
    return pages[0].get("extract") or None


class WikiTextCache:
    """Store fetched extracts in SQLite, including ``NULL`` for missing pages."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        self._connection.execute(
            """CREATE TABLE IF NOT EXISTS wiki_text_cache (
                lang TEXT NOT NULL,
                title TEXT NOT NULL,
                extract TEXT,
                PRIMARY KEY (lang, title)
            )"""
        )

    def get(self, link: _Link) -> tuple[bool, str | None]:
        row = self._connection.execute(
            "SELECT extract FROM wiki_text_cache WHERE lang = ? AND title = ?", link
        ).fetchone()
        return (row is not None, row[0] if row else None)

    def put(self, link: _Link, extract: str | None) -> None:
        with self._connection:
            self._connection.execute(
                "INSERT OR REPLACE INTO wiki_text_cache (lang, title, extract) VALUES (?, ?, ?)",
                (*link, extract),
            )

    def fetch_missing(
        self,
        links: Iterable[_Link],
        *,
        workers: int = 4,
        delay: float = 0.25,
        fetch: Callable[[str, str], str | None] = fetch_extract,
        progress: Callable[..., Bar] = Silent,
    ) -> tuple[int, dict[_Link, str]]:
        """Fetch every uncached link, one title per request.

        Each worker waits ``delay`` seconds after a request. Returns how many pages
        were fetched and the error for each link that could not be; those stay
        uncached so that a later run retries them.
        """
        missing = [link for link in dict.fromkeys(links) if not self.get(link)[0]]

        def attempt(link: _Link) -> tuple[bool, str | None]:
            try:
                return True, fetch(*link)
            except Exception as exc:  # one bad page must not end a run of thousands
                return False, str(exc)
            finally:
                time.sleep(delay)

        failed: dict[_Link, str] = {}
        if not missing:
            return 0, failed
        with progress("pages", len(missing)) as bar, ThreadPoolExecutor(max_workers=workers) as pool:
            # SQLite writes stay on this thread; only the HTTP calls are concurrent.
            for link, (fetched, result) in zip(missing, pool.map(attempt, missing)):
                if fetched:
                    self.put(link, result)
                else:
                    failed[link] = result or "fetch failed"
                bar.advance(f"failed {len(failed)}" if failed else "")
        return len(missing) - len(failed), failed
