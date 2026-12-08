#!/usr/bin/env python3
"""
Verify ambiguous Wikipedia candidates against Wikidata using P31 (human) and P569 (date of birth).

Uses only the Python standard library so it can run in any Python 3.10+ environment.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from astrosoft_dataset.wikipedia import normalize_subject_text, wikipedia_title_from_url

USER_AGENT = (
    "AstrosoftDatasetVerifier/0.1 "
    "(https://github.com/harshavardhanab/astrosoft_dataset; research dataset QA)"
)
MEDIAWIKI_BATCH_SIZE = 50
WIKIDATA_BATCH_SIZE = 50
WIKIDATA_QID = re.compile(r"Q[1-9][0-9]*")


def parse_adb_birth_date(text: str | None) -> date | None:
    if not text:
        return None
    cleaned = re.sub(r"\s+", " ", text.strip())
    for fmt in ("%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def parse_wikidata_time(raw_time: str, precision: int) -> tuple[date | None, int | None]:
    """Return (exact_date_if_day_precision, year)."""
    match = re.match(r"^[+](\d{4})-(\d{2})-(\d{2})T", raw_time or "")
    if not match:
        return None, None
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if precision >= 11 and month >= 1 and day >= 1:
        try:
            return date(year, month, day), year
        except ValueError:
            return None, year
    return None, year


def extract_wiki_lang_and_title(url: str) -> tuple[str, str] | None:
    title = wikipedia_title_from_url(url)
    if not title:
        return None
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or ""
    match = re.fullmatch(r"([a-z0-9-]+)(?:\.m)?\.wikipedia\.org", host)
    if parsed.scheme not in {"http", "https"} or not match:
        return None
    lang = match.group(1)
    if lang in {"www", "m"}:
        return None
    return lang, title


def http_get_json(url: str, retries: int = 4) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        # Entity batches are several megabytes of JSON; gzip cuts the transfer about sixfold.
        req = urllib.request.Request(
            url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                body = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                    body = gzip.decompress(body)
                return json.loads(body.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in {429, 500, 502, 503, 504}:
                if attempt + 1 < retries:
                    time.sleep(_retry_delay(exc.headers.get("Retry-After"), attempt))
                continue
            raise
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET failed after {retries} retries: {url} ({last_err})")


def _retry_delay(header: str | None, attempt: int) -> float:
    backoff = 1.5 * (attempt + 1)
    if not header:
        return backoff
    if header.isascii() and header.isdecimal():
        return max(backoff, int(header))
    try:
        return max(backoff, parsedate_to_datetime(header).timestamp() - time.time())
    except (ValueError, OverflowError, OSError):
        return backoff


def _require_envelope(data: dict, key: str) -> dict:
    if not isinstance(data, dict) or "error" in data or not isinstance(data.get(key), dict):
        raise ValueError(f"invalid {key} envelope")
    return data[key]


def _title_mapping(query: dict, key: str) -> dict[str, str]:
    items = query.get(key, [])
    if not isinstance(items, list) or any(
        not isinstance(item, dict)
        or not isinstance(item.get("from"), str)
        or not isinstance(item.get("to"), str)
        for item in items
    ):
        raise ValueError(f"invalid {key} title mappings")
    return {item["from"]: item["to"] for item in items}


def _canonical_title(title: str, mappings: dict[str, str]) -> str:
    seen = set()
    while title in mappings and title not in seen:
        seen.add(title)
        title = mappings[title]
    return title


def resolve_titles_to_qids(
    lang: str, titles: list[str], delay: float = 0.25, *, strict: bool = False
) -> dict[str, str]:
    """Map input Wikipedia title (spaces) -> Wikidata QID."""
    result: dict[str, str] = {}
    unique_titles = list(dict.fromkeys(titles))

    for i in range(0, len(unique_titles), MEDIAWIKI_BATCH_SIZE):
        batch = unique_titles[i : i + MEDIAWIKI_BATCH_SIZE]
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "prop": "pageprops",
                "ppprop": "wikibase_item",
                "redirects": "1",
                "format": "json",
                "titles": "|".join(batch),
            }
        )
        url = f"https://{lang}.wikipedia.org/w/api.php?{params}"
        try:
            query = _require_envelope(http_get_json(url), "query")
            pages = _require_envelope(query, "pages")
            mappings = (_title_mapping(query, "normalized") | _title_mapping(query, "converted")
                        | _title_mapping(query, "redirects"))
            title_to_qid = {}
            for page in pages.values():
                if not isinstance(page, dict) or not isinstance(page.get("title"), str):
                    raise ValueError("invalid page entry")
                qid = (page.get("pageprops") or {}).get("wikibase_item")
                if qid is not None and (not isinstance(qid, str) or not WIKIDATA_QID.fullmatch(qid)):
                    raise ValueError("invalid wikibase_item QID")
                title_to_qid[page["title"]] = qid
            for title in batch:
                canonical = _canonical_title(title, mappings)
                if strict and canonical not in title_to_qid:
                    # Redirect loops can appear with redirects but no destination page.
                    if canonical not in mappings:
                        raise ValueError(f"missing page entry for {title!r}")
                if qid := title_to_qid.get(canonical):
                    result[title] = qid
        except Exception as exc:
            message = f"MediaWiki batch failed ({lang}, size={len(batch)}): {exc}"
            if strict:
                raise RuntimeError(message) from exc
            print(f"[warn] {message}", file=sys.stderr)
        finally:
            if delay > 0:
                time.sleep(delay)

    return result


def fetch_raw_wikidata_entities(
    qids: list[str], delay: float = 0.25, *, props: str = "claims|labels",
    languages: str = "en", strict: bool = False,
) -> dict[str, dict[str, Any]]:
    """Fetch Wikidata entity payloads keyed by requested QID, including explicit misses."""
    entities: dict[str, dict[str, Any]] = {}
    unique_qids = list(dict.fromkeys(qids))

    for i in range(0, len(unique_qids), WIKIDATA_BATCH_SIZE):
        batch = unique_qids[i : i + WIKIDATA_BATCH_SIZE]
        params = urllib.parse.urlencode(
            {
                "action": "wbgetentities",
                "ids": "|".join(batch),
                "props": props,
                "languages": languages,
                "format": "json",
            }
        )
        url = f"https://www.wikidata.org/w/api.php?{params}"
        try:
            data = http_get_json(url)
            response_entities = _require_envelope(data, "entities")
            redirects = _title_mapping(data, "redirects")
            entries = {
                qid: response_entities.get(qid, response_entities.get(_canonical_title(qid, redirects)))
                for qid in batch
            }
            if strict and any(not isinstance(entity, dict) for entity in entries.values()):
                raise ValueError("incomplete or invalid entities response")
        except Exception as exc:
            message = f"Wikidata batch failed (size={len(batch)}): {exc}"
            if strict:
                raise RuntimeError(message) from exc
            print(f"[warn] {message}", file=sys.stderr)
            continue
        finally:
            if delay > 0:
                time.sleep(delay)
        entities.update({qid: entity for qid, entity in entries.items() if isinstance(entity, dict)})
    return entities


def fetch_wikidata_entities(
    qids: list[str], delay: float = 0.25, *, props: str = "claims|labels",
    languages: str = "en", strict: bool = False,
) -> dict[str, dict[str, Any]]:
    """Fetch the verifier's human, birth-date, and English-label fields."""
    raw_entities = fetch_raw_wikidata_entities(
        qids, delay=delay, props=props, languages=languages, strict=strict
    )
    entities = {}
    for qid, ent in raw_entities.items():
        if strict and "missing" in ent:
            continue
        claims = ent.get("claims") or {}
        is_human = False
        for stmt in claims.get("P31", []):
            val = ((stmt.get("mainsnak") or {}).get("datavalue") or {}).get("value")
            if isinstance(val, dict) and val.get("id") == "Q5":
                is_human = True
                break

        birth_dates: list[tuple[date | None, int | None]] = []
        for stmt in claims.get("P569", []):
            val = ((stmt.get("mainsnak") or {}).get("datavalue") or {}).get("value")
            if isinstance(val, dict) and val.get("time"):
                birth_dates.append(parse_wikidata_time(val["time"], int(val.get("precision", 0))))

        label_en = ((ent.get("labels") or {}).get("en") or {}).get("value")
        entities[qid] = {
            "is_human": is_human,
            "birth_dates": birth_dates,
            "label_en": label_en,
        }
    return entities


def check_twin_mismatch(adb_title: str, wiki_title: str) -> bool:
    """
    Detect likely twin-sibling mismatch: same surname, different first name,
    e.g., 'Golec, Pawel' vs 'Łukasz Golec'.
    """
    if "," not in adb_title:
        return False
    surname_part, given_part = adb_title.split(",", 1)
    surname_toks = set(normalize_subject_text(surname_part).split())
    given_toks = [t for t in normalize_subject_text(given_part).split() if len(t) > 1]
    wiki_toks = set(normalize_subject_text(wiki_title).split())

    if not surname_toks or not given_toks or not wiki_toks:
        return False
    # Surname matches, but ZERO given-name tokens share even a 3-char prefix with any wiki token
    if surname_toks & wiki_toks:
        wiki_non_surname = wiki_toks - surname_toks
        if not wiki_non_surname:
            return False
        for g in given_toks:
            prefix = g[:3]
            if any(w.startswith(prefix) or g.startswith(w[:3]) for w in wiki_non_surname if len(w) >= 2):
                return False
        return True
    return False


def verify_shard(input_path: Path, output_path: Path, delay: float = 0.25) -> dict[str, int]:
    rows = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    by_lang: dict[str, list[str]] = {}
    for row in rows:
        for cand in row.get("wikipedia_candidates") or []:
            parsed = extract_wiki_lang_and_title(cand)
            if parsed:
                lang, title = parsed
                by_lang.setdefault(lang, []).append(title)

    lang_title_to_qid: dict[tuple[str, str], str] = {}
    for lang, titles in sorted(by_lang.items()):
        mapping = resolve_titles_to_qids(lang, titles, delay=delay)
        for title, qid in mapping.items():
            lang_title_to_qid[(lang, title)] = qid

    all_qids = list(dict.fromkeys(lang_title_to_qid.values()))
    entities = fetch_wikidata_entities(all_qids, delay=delay)

    counts = {
        "total": len(rows),
        "matched_exact_day": 0,
        "matched_plus_minus_1d": 0,
        "rejected_twin_suspect": 0,
        "rejected_no_match": 0,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out:
        for row in rows:
            adb_date = parse_adb_birth_date(row.get("birth_date"))
            adb_title = row.get("title") or ""
            best_match: dict[str, Any] | None = None
            twin_flagged = False

            if adb_date:
                for cand in row.get("wikipedia_candidates") or []:
                    parsed = extract_wiki_lang_and_title(cand)
                    if not parsed:
                        continue
                    lang, wtitle = parsed
                    qid = lang_title_to_qid.get((lang, wtitle))
                    if not qid:
                        continue
                    ent = entities.get(qid)
                    if not ent or not ent["is_human"]:
                        continue

                    min_delta: int | None = None
                    matched_wd_date: str | None = None
                    for wd_date, _wd_year in ent["birth_dates"]:
                        if wd_date is None:
                            continue
                        delta = abs((wd_date - adb_date).days)
                        if min_delta is None or delta < min_delta:
                            min_delta = delta
                            matched_wd_date = wd_date.isoformat()

                    if min_delta is not None and min_delta <= 1:
                        if check_twin_mismatch(adb_title, wtitle):
                            twin_flagged = True
                            continue
                        match_obj = {
                            "url": row["url"],
                            "title": adb_title,
                            "birth_date": adb_date.isoformat(),
                            "verified_wikipedia_url": cand,
                            "wikidata_qid": qid,
                            "wikidata_label": ent["label_en"],
                            "wikidata_birth_date": matched_wd_date,
                            "date_delta_days": min_delta,
                        }
                        if best_match is None or min_delta < best_match["date_delta_days"]:
                            best_match = match_obj
                        if min_delta == 0:
                            break

            if best_match:
                if best_match["date_delta_days"] == 0:
                    counts["matched_exact_day"] += 1
                else:
                    counts["matched_plus_minus_1d"] += 1
                out.write(json.dumps(best_match, ensure_ascii=False) + "\n")
            else:
                if twin_flagged:
                    counts["rejected_twin_suspect"] += 1
                else:
                    counts["rejected_no_match"] += 1

    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input shard JSONL")
    parser.add_argument("--output", required=True, help="Output verified matches JSONL")
    parser.add_argument("--delay", type=float, default=0.25, help="Delay between API batches in seconds")
    args = parser.parse_args()

    counts = verify_shard(Path(args.input), Path(args.output), delay=args.delay)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
