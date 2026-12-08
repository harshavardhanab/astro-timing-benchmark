"""Persistent SQLite cache for Wikidata title and entity lookups."""

from __future__ import annotations

import json
import sqlite3
from .batching import batches


# Keep comfortably below SQLite builds with the traditional 999-variable limit.
_BATCH_SIZE = 400


class WikidataCache:
    """Store positive and negative Wikidata lookup results in SQLite."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        self._connection.execute(
            """CREATE TABLE IF NOT EXISTS wikidata_title_cache (
                lang TEXT NOT NULL,
                title TEXT NOT NULL,
                qid TEXT,
                PRIMARY KEY (lang, title)
            )"""
        )
        self._connection.execute(
            """CREATE TABLE IF NOT EXISTS wikidata_entity_cache (
                scope TEXT NOT NULL,
                qid TEXT NOT NULL,
                entity_json TEXT,
                PRIMARY KEY (scope, qid)
            )"""
        )

    def get_titles(self, lang: str, titles: list[str]) -> dict[str, str | None]:
        """Return cached title results, including ``None`` for known misses."""
        found: dict[str, str | None] = {}
        # Deduplication avoids redundant bind variables without changing output.
        unique_titles = dict.fromkeys(titles)
        for batch in batches(unique_titles, _BATCH_SIZE):
            placeholders = ",".join("?" for _ in batch)
            rows = self._connection.execute(
                f"SELECT title, qid FROM wikidata_title_cache "
                f"WHERE lang = ? AND title IN ({placeholders})",
                (lang, *batch),
            )
            found.update(rows.fetchall())
        return found

    def put_titles(
        self,
        lang: str,
        titles: dict[str, str | None],
        *,
        replace: bool = True,
    ) -> None:
        """Persist title results; with ``replace=False``, existing seeds win."""
        if not titles:
            return
        conflict = "OR REPLACE" if replace else "OR IGNORE"
        with self._connection:
            self._connection.executemany(
                f"INSERT {conflict} INTO wikidata_title_cache "
                "(lang, title, qid) VALUES (?, ?, ?)",
                ((lang, title, qid) for title, qid in titles.items()),
            )

    def get_entities(self, scope: str, qids: list[str]) -> dict[str, dict | None]:
        """Return cached entity payloads, including ``None`` for known misses."""
        found: dict[str, dict | None] = {}
        for batch in batches(dict.fromkeys(qids), _BATCH_SIZE):
            placeholders = ",".join("?" for _ in batch)
            rows = self._connection.execute(
                f"SELECT qid, entity_json FROM wikidata_entity_cache "
                f"WHERE scope = ? AND qid IN ({placeholders})",
                (scope, *batch),
            )
            for qid, payload in rows.fetchall():
                found[qid] = None if payload is None else json.loads(payload)
        return found

    def put_entities(self, scope: str, entities: dict[str, dict | None]) -> None:
        """Persist entity payloads as raw JSON, or ``NULL`` for known misses."""
        if not entities:
            return
        with self._connection:
            self._connection.executemany(
                "INSERT OR REPLACE INTO wikidata_entity_cache "
                "(scope, qid, entity_json) VALUES (?, ?, ?)",
                (
                    (scope, qid, None if entity is None else json.dumps(entity))
                    for qid, entity in entities.items()
                ),
            )
