"""Enrich the birth-chart cohort with verified Wikidata life events."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from datetime import date
from itertools import islice
from pathlib import Path
from typing import NamedTuple
from urllib.parse import quote

from ..wikidata_verify import (
    MEDIAWIKI_BATCH_SIZE,
    WIKIDATA_BATCH_SIZE,
    WIKIDATA_QID,
    extract_wiki_lang_and_title,
    fetch_raw_wikidata_entities,
    resolve_titles_to_qids,
)
from .batching import batches
from .jsonl import read_jsonl, required_string, write_jsonl
from .wikidata_cache import WikidataCache
from .wikidata_claims import extract_events, related_qids, referenced_qids, verify_identity

_FULL = "claims|sitelinks|labels"
_LABELS = "labels"
_COHORT_BATCH = 500
_Link = tuple[str, str]


class _CohortRow(NamedTuple):
    person_id: str
    link: _Link | None
    url: str | None
    birth_year: int | None


def _cohort_rows(path: Path) -> Iterator[_CohortRow]:
    seen: set[str] = set()
    for location, row in read_jsonl(path):
        person_id = required_string(row, "person_id", location)
        if person_id in seen:
            raise ValueError(f"{location}: duplicate cohort person_id {person_id}")
        seen.add(person_id)
        external = row.get("external_ids") or {}
        if not isinstance(external, dict):
            raise ValueError(f"{location}: expected an object in external_ids")
        url = external.get("wikipedia_url") or row.get("wikipedia_url")
        link = extract_wiki_lang_and_title(url) if isinstance(url, str) else None
        year = None
        if link:
            try:
                year = date.fromisoformat(row["birth"]["local_date"]).year
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{location}: expected an ISO date in birth.local_date") from exc
        yield _CohortRow(person_id, link, url if isinstance(url, str) else None, year)


def _seed_titles(cache: WikidataCache, paths: list[Path]) -> None:
    seeds: dict[str, dict[str, str | None]] = defaultdict(dict)
    for path in paths:
        for _, row in read_jsonl(path):
            url = row.get("verified_wikipedia_url")
            qid = row.get("wikidata_qid")
            link = extract_wiki_lang_and_title(url) if isinstance(url, str) else None
            if link and isinstance(qid, str) and WIKIDATA_QID.fullmatch(qid):
                lang, title = link
                seeds[lang].setdefault(title, qid)
    for lang, titles in seeds.items():
        cache.put_titles(lang, titles, replace=False)


def _resolve_titles(cache: WikidataCache, links: Iterable[_Link], delay: float) -> dict[_Link, str]:
    by_lang: dict[str, list[str]] = defaultdict(list)
    for lang, title in dict.fromkeys(links):
        by_lang[lang].append(title)
    result = {}
    for lang, titles in by_lang.items():
        known = cache.get_titles(lang, titles)
        for batch in batches((title for title in titles if title not in known), MEDIAWIKI_BATCH_SIZE):
            resolved = resolve_titles_to_qids(lang, batch, delay=delay, strict=True)
            entries = {title: resolved.get(title) for title in batch}
            cache.put_titles(lang, entries)
            known.update(entries)
        result.update({(lang, title): qid for title, qid in known.items() if qid})
    return result


def _entities(cache: WikidataCache, qids: Iterable[str], props: str, delay: float) -> dict[str, dict]:
    ids = sorted(set(qids))
    found = cache.get_entities(props, ids)
    for batch in batches((qid for qid in ids if qid not in found), WIKIDATA_BATCH_SIZE):
        raw = fetch_raw_wikidata_entities(batch, delay=delay, props=props, strict=True)
        entries = {qid: raw[qid] if "missing" not in raw[qid] else None for qid in batch}
        cache.put_entities(props, entries)
        found.update(entries)
    return {qid: entity for qid, entity in found.items() if entity is not None}


def _enrich_batch(
    cache: WikidataCache, rows: list[_CohortRow], delay: float, include_related: bool
) -> Iterator[dict]:
    qids = _resolve_titles(cache, (row.link for row in rows if row.link), delay)
    subjects = _entities(cache, qids.values(), _FULL, delay)
    accepted = {}
    related_ids: set[str] = set()
    for row in rows:
        if row.link is None or row.birth_year is None:
            continue
        entity = subjects.get(qids.get(row.link))
        if entity is None or not verify_identity(entity, row.birth_year):
            continue
        accepted[row.person_id] = entity
        related_ids.update(related_qids(entity, include_family=include_related))

    related = _entities(cache, related_ids, _FULL, delay)
    label_ids: set[str] = set()
    for entity in accepted.values():
        label_ids.update(referenced_qids(entity, include_family=include_related))
    known_entities = subjects | related
    missing_label_ids = sorted(label_ids - known_entities.keys())
    cached_full_labels = {
        qid: entity
        for qid, entity in cache.get_entities(_FULL, missing_label_ids).items()
        if entity is not None
    }
    label_entities = _entities(cache, set(missing_label_ids) - cached_full_labels.keys(), _LABELS, delay)
    labels = {}
    for qid, entity in (known_entities | cached_full_labels | label_entities).items():
        value = entity.get("labels", {}).get("en", {}).get("value")
        if value:
            labels[qid] = value

    for row in rows:
        qid = qids.get(row.link)
        entity = accepted.get(row.person_id)
        if entity is not None:
            status = "ok"
        elif row.link is None:
            status = "invalid_wikipedia_url" if row.url else "no_wikipedia_url"
        elif qid is None:
            status = "unresolved_qid"
        elif qid not in subjects:
            status = "missing_entity"
        else:
            status = "identity_mismatch"
        en_title = None
        events = []
        if entity is not None and row.birth_year is not None:
            en_title = entity.get("sitelinks", {}).get("enwiki", {}).get("title")
            events = extract_events(
                entity, labels, birth_year=row.birth_year,
                related_entities=related, include_family=include_related,
            )
        yield {
            "person_id": row.person_id,
            "status": status,
            "wikidata_qid": entity.get("id", qid) if entity is not None else None,
            "wikipedia_url": row.url,
            "wikipedia_lang": row.link[0] if row.link else None,
            "wikipedia_en_url": (
                "https://en.wikipedia.org/wiki/" + quote(en_title.replace(" ", "_"), safe="/:")
                if en_title else None
            ),
            "events": events,
        }


def enrich_wikidata(
    cohort_path: Path,
    cache_path: Path,
    output_path: Path,
    *,
    verified_shards: Iterable[Path] = (),
    limit: int | None = None,
    delay: float = 0.25,
    include_related: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> Counter[str]:
    """Write one Layer 2 row per cohort member and return coverage counts.

    ``progress`` is called with (people done, people in total) after each batch.
    """
    shards = sorted(verified_shards)
    inputs = {cohort_path.resolve(), *(path.resolve() for path in shards)}
    output_paths = {cache_path.resolve(), output_path.resolve()}
    if len(output_paths) != 2 or inputs & output_paths:
        raise ValueError("cohort, verified shards, cache, and output must use separate paths")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if not 0.25 <= delay < float("inf"):
        raise ValueError("delay must be a finite value of at least 0.25 seconds")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()

    total = 0
    if progress:
        with cohort_path.open(encoding="utf-8") as cohort:
            total = sum(1 for line in cohort if line.strip())
        total = min(total, limit) if limit else total

    def output_rows(cache: WikidataCache) -> Iterator[dict]:
        rows = islice(_cohort_rows(cohort_path), limit)
        for batch in batches(rows, _COHORT_BATCH):
            for row in _enrich_batch(cache, batch, delay, include_related):
                counts["people"] += 1
                counts[row["status"]] += 1
                counts["events"] += len(row["events"])
                yield row
            if progress:
                progress(counts["people"], total)

    with closing(sqlite3.connect(cache_path)) as connection:
        cache = WikidataCache(connection)
        _seed_titles(cache, shards)
        write_jsonl(output_path, output_rows(cache))
    return counts


def _duration(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}"


def _progress_reporter() -> Callable[[int, int], None]:
    """Report progress on stderr: a live bar on a terminal, one line per batch in a log."""
    started = time.monotonic()
    live = sys.stderr.isatty()

    def report(done: int, total: int) -> None:
        elapsed = time.monotonic() - started
        share = done / total if total else 1.0
        # Cached batches replay instantly, so this estimate starts optimistic.
        remaining = _duration(elapsed / done * (total - done)) if done else "?"
        filled = int(share * 30)
        line = (
            f"[{'#' * filled}{'-' * (30 - filled)}] {done}/{total} ({share:.1%}) "
            f"elapsed {_duration(elapsed)} remaining ~{remaining}"
        )
        if live:
            sys.stderr.write(f"\r{line}" + ("\n" if done >= total else ""))
        else:
            sys.stderr.write(line + "\n")
        sys.stderr.flush()

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True, help="Step 1 cohort JSONL")
    parser.add_argument("--cache", type=Path, required=True, help="Persistent SQLite response cache")
    parser.add_argument("--output", type=Path, required=True, help="Layer 2 output JSONL")
    parser.add_argument("--verified-dir", type=Path, default=Path("build/wiki_verify"),
                        help="Optional directory with verified_shard_*.jsonl")
    parser.add_argument("--limit", type=int, help="Process only the first N cohort rows")
    parser.add_argument("--delay", type=float, default=0.25, help="Seconds between API requests")
    parser.add_argument("--include-related", action="store_true",
                        help="Fetch relatives and notable works to extract additional events")
    parser.add_argument("--quiet", action="store_true", help="Do not report progress on stderr")
    args = parser.parse_args()

    try:
        counts = enrich_wikidata(
            args.cohort, args.cache, args.output, limit=args.limit, delay=args.delay,
            verified_shards=args.verified_dir.glob("verified_shard_*.jsonl"),
            include_related=args.include_related,
            progress=None if args.quiet else _progress_reporter(),
        )
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(1, f"[error] {exc}\n")
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
