"""Extract dated life events from Wikipedia and Astro-Databank text with an LLM.

The model step runs outside this command. ``prepare`` fetches the text and writes
one request file per person (or per chunk of a long article) into a work
directory. ``run`` answers them through an OpenAI-compatible API: a first pass
writes ``responses/<id>.json`` following ``system_prompt.md``, and a second
reader writes the events the first answer missed to ``reviews/<id>.json``
following ``review_prompt.md``. Subagent workers can write the same files from
the batch lists instead. ``ingest`` checks every answer against the source text
and writes the Layer 3 rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from datetime import date
from importlib import resources
from pathlib import Path

from ..wikidata_verify import extract_wiki_lang_and_title
from .jsonl import read_jsonl, required_string, write_jsonl
from .layer3_guardrails import SOURCE_BLOCKS, check_events
from .progress import Bar
from .schema import EVENT_TYPE_COVERS
from .wiki_text import WikiTextCache, normalize_text, trim_article

PROMPT_VERSION = "l3-v2"
MIN_TEXT_CHARS = 200
# No tokenizer is available offline; four characters per token is the estimate.
_CHARS_PER_TOKEN = 4


def _prompt(name: str) -> str:
    return resources.files(__package__).joinpath(f"prompts/{name}").read_text("utf-8")


def system_prompt() -> str:
    table = "\n".join(f"- {kind}: {covers}" for kind, covers in EVENT_TYPE_COVERS.items())
    return _prompt("layer3_extract_v2.md").replace("{event_type_table}", "EVENT TYPES\n\n" + table)


def _digest(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:24]


def _write_batches(folder: Path, prefix: str, pending: list[tuple[object, int]], limit: int) -> int:
    """Replace the ``prefix`` batch files with the pending items, ``limit`` characters each."""
    for stale in folder.glob(f"{prefix}_*.json"):
        stale.unlink()
    batches: list[list[object]] = []
    size = 0
    for request_id, length in pending:
        if not batches or size + length > limit:
            batches.append([])
            size = 0
        batches[-1].append(request_id)
        size += length
    for number, batch in enumerate(batches, start=1):
        (folder / f"{prefix}_{number:04d}.json").write_text(json.dumps(batch, indent=1), encoding="utf-8")
    return len(batches)


def split_article(text: str, limit: int) -> list[str]:
    """Split at section headings, then lines, then words, into pieces of at most ``limit`` characters."""
    sections: list[str] = []
    for line in text.splitlines():
        if line.startswith("==") or not sections:
            sections.append(line)
        else:
            sections[-1] += "\n" + line
    units: list[str] = []
    for section in sections:
        for line in [section] if len(section) <= limit else section.splitlines():
            while len(line) > limit:
                # Break at a space when there is one; a quote spanning the break is lost.
                cut = line.rfind(" ", 1, limit + 1)
                cut = cut if cut > 0 else limit
                units.append(line[:cut])
                line = line[cut:].lstrip()
            units.append(line)
    chunks: list[str] = []
    for unit in units:
        if chunks and len(chunks[-1]) + 1 + len(unit) <= limit:
            chunks[-1] += "\n" + unit
        else:
            chunks.append(unit)
    return chunks or [""]


def build_requests(subject: dict, biography: str, article: str, *, max_chars: int, chunk_chars: int) -> list[str]:
    """Return the user message for each chunk; the same inputs always give the same bytes."""
    parts = [article] if len(biography) + len(article) <= max_chars else split_article(article, chunk_chars)
    header = (
        "<subject>\n"
        f"Name: {subject['name']}\n"
        f"Also known as: {subject['birthname'] or 'none'}\n"
        f"Gender: {subject['gender'] or 'not recorded'}\n"
        f"Born: {subject['birth_date']}, {subject['birth_place'] or 'place not recorded'}\n"
        f"Died: {subject['death_date'] or 'not recorded'}\n"
        "</subject>"
    )
    return [
        f"{header}\n\n<adb_biography>\n{biography if number == 1 else ''}\n</adb_biography>\n\n"
        f'<wikipedia_article lang="{subject["wikipedia_lang"] or ""}" title="{subject["wikipedia_title"] or ""}" '
        f'part="{number} of {len(parts)}">\n{part}\n</wikipedia_article>\n\n'
        f"Extract the dated life events of {subject['name']} from the text above."
        for number, part in enumerate(parts, start=1)
    ]


def _deaths(*rows: dict | None) -> list[str]:
    """Every death date the given layer rows record, most precise first."""
    dates = {
        event["date"] for row in rows for event in (row or {}).get("events") or []
        if isinstance(event, dict) and event.get("event_type") == "death_self" and isinstance(event.get("date"), str)
    }
    return sorted(dates, key=lambda text: (-len(text), text))


def _by_person(path: Path | None) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for location, row in read_jsonl(path) if path else ():
        person_id = required_string(row, "person_id", location)
        if person_id in rows:
            raise ValueError(f"{location}: duplicate person_id {person_id}")
        rows[person_id] = row
    return rows


def _distinct(**paths: Path | None) -> None:
    """Refuse to run when two of the named files are the same file."""
    seen: dict[Path, str] = {}
    for name, path in paths.items():
        if path is None:
            continue
        other = seen.setdefault(path.resolve(), name)
        if other != name:
            raise ValueError(f"{other} and {name} must be different files")


def _selected(cohort_path: Path, layer2: dict[str, dict], args: argparse.Namespace) -> list[dict]:
    people = []
    seen: set[str] = set()
    for location, row in read_jsonl(cohort_path):
        person_id = required_string(row, "person_id", location)
        if person_id in seen:
            raise ValueError(f"{location}: duplicate cohort person_id {person_id}")
        seen.add(person_id)
        birth = row.get("birth")
        try:
            birth_date = date.fromisoformat(birth["local_date"]).isoformat()
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{location}: expected an ISO date in birth.local_date") from exc
        wiki = layer2.get(person_id, {})
        url = wiki.get("wikipedia_en_url") or wiki.get("wikipedia_url")
        # Only a page whose identity Layer 2 verified is safe to read as this person.
        link = extract_wiki_lang_and_title(url) if wiki.get("status") == "ok" and isinstance(url, str) else None
        if (
            row.get("rodden_rating") in args.ratings
            and args.birth_years[0] <= int(birth_date[:4]) <= args.birth_years[1]
            and (link or not args.require_wikipedia)
        ):
            people.append({
                "person_id": person_id,
                "adb_url": required_string(row, "adb_url", location),
                "name": required_string(row, "name", location),
                "gender": row.get("gender"),
                "birth_date": birth_date,
                "birth_place": birth.get("place_text"),
                "link": link,
            })
    if args.seed is not None:
        people.sort(key=lambda row: hashlib.sha1(f"{args.seed}:{row['person_id']}".encode()).hexdigest())
    return people[:args.limit]


def prepare(args: argparse.Namespace) -> Counter[str]:
    """Fetch text, write request files and batches, and return counts."""
    work: Path = args.workdir
    _distinct(
        cohort=args.cohort, raw=args.raw, wikidata=args.wikidata, layer1=args.layer1,
        cache=args.cache, manifest=work / "manifest.jsonl",
    )
    for name in ("limit", "max_input_tokens", "chunk_tokens", "batch_tokens", "workers"):
        value = getattr(args, name)
        if value is not None and value < 1:
            raise ValueError(f"{name.replace('_', '-')} must be positive")
    if not 0 <= args.delay < float("inf"):
        raise ValueError("delay must be a finite number of seconds, zero or more")

    layer1, layer2 = _by_person(args.layer1), _by_person(args.wikidata)
    people = _selected(args.cohort, layer2, args)
    wanted = {row["adb_url"]: row["person_id"] for row in people}
    raw = {
        wanted[row["url"]]: row for _, row in read_jsonl(args.raw) if row.get("url") in wanted
    }
    prompt, review_prompt = system_prompt(), _prompt("layer3_review_v2.md")
    max_chars, chunk_chars = (
        args.max_input_tokens * _CHARS_PER_TOKEN, args.chunk_tokens * _CHARS_PER_TOKEN
    )
    counts: Counter[str] = Counter(selected=len(people))
    for name in ("requests", "responses", "reviews", "batches"):
        (work / name).mkdir(parents=True, exist_ok=True)
    (work / "system_prompt.md").write_text(prompt, encoding="utf-8")
    (work / "review_prompt.md").write_text(review_prompt, encoding="utf-8")

    args.cache.parent.mkdir(parents=True, exist_ok=True)
    manifest, pending, unreviewed = [], [], []
    with closing(sqlite3.connect(args.cache)) as connection:
        cache = WikiTextCache(connection)
        counts["pages_fetched"], fetch_errors = cache.fetch_missing(
            (row["link"] for row in people if row["link"]), workers=args.workers, delay=args.delay,
            progress=Bar,
        )
        for row in people:
            person_id, link = row["person_id"], row["link"]
            source = raw.get(person_id, {})
            biography = source.get("biography")
            biography = normalize_text(biography if isinstance(biography, str) else "")
            article = trim_article((cache.get(link)[1] or "") if link else "")
            deaths = _deaths(layer1.get(person_id), layer2.get(person_id))
            entry = {
                "person_id": person_id,
                "name": row["name"],
                "status": "pending",
                "model": args.model,
                "prompt_version": PROMPT_VERSION,
                "wikipedia_lang": link[0] if link and article else None,
                "wikipedia_title": link[1] if link and article else None,
                "birth_date": row["birth_date"],
                "death_date": deaths[0] if deaths else None,
                "death_years": sorted({int(text[:4]) for text in deaths}),
                "adb_biography": biography,
                "wikipedia_article": article,
                "requests": [],
                "reviews": [],
            }
            manifest.append(entry)
            if link in fetch_errors:
                # Without the article the request would differ; a later run retries the fetch.
                entry["status"], entry["error"] = "fetch_failed", fetch_errors[link]
                counts["fetch_failed"] += 1
                continue
            if len(biography) < MIN_TEXT_CHARS and len(article) < MIN_TEXT_CHARS:
                entry["status"] = "skipped_no_text"
                counts["skipped_no_text"] += 1
                continue
            birthname = source.get("birthname")
            subject = {
                **entry, "gender": row["gender"], "birth_place": row["birth_place"],
                "birthname": birthname if isinstance(birthname, str) else None,
            }
            for message in build_requests(subject, biography, article, max_chars=max_chars, chunk_chars=chunk_chars):
                request_id = _digest(args.model, PROMPT_VERSION, prompt, message)
                # The review prompt is not an input of the first answer, so editing it
                # invalidates the reviews only.
                review_id = _digest(request_id, review_prompt)
                entry["requests"].append(request_id)
                entry["reviews"].append(review_id)
                (work / "requests" / f"{request_id}.txt").write_text(message, encoding="utf-8")
                counts["requests"] += 1
                # An existing response is the cache hit: the id covers model, prompt and input.
                if not (work / "responses" / f"{request_id}.json").exists():
                    pending.append((request_id, len(message)))
                elif not (work / "reviews" / f"{review_id}.json").exists():
                    unreviewed.append(({"request": request_id, "review": review_id}, len(message)))

    write_jsonl(work / "manifest.jsonl", manifest)
    limit = args.batch_tokens * _CHARS_PER_TOKEN
    counts["pending_requests"] = len(pending)
    counts["batches"] = _write_batches(work / "batches", "batch", pending, limit)
    counts["pending_reviews"] = len(unreviewed)
    counts["review_batches"] = _write_batches(work / "batches", "review", unreviewed, limit)
    return counts


def _response_events(path: Path, usage: Counter[str]) -> tuple[list | None, str]:
    """Return (events, "") or (None, why the response is unusable); add its token usage to ``usage``."""
    if not path.exists():
        return None, "missing_response"
    try:
        text = path.read_text(encoding="utf-8").strip()
        if text.startswith("```"):
            text = text.strip("`").removeprefix("json").strip()
        data = json.loads(text)
    except ValueError:  # includes undecodable bytes
        return None, "invalid_json"
    if isinstance(data, dict) and isinstance(data.get("usage"), dict):
        # Only API workers report this; subagent answers carry no usage.
        for name in ("input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens"):
            value = data["usage"].get(name)
            if (
                isinstance(value, int)
                and not isinstance(value, bool)
                and ((name in ("input_tokens", "output_tokens") and value >= 0) or value > 0)
            ):
                usage[name] += value
    if isinstance(data, dict) and data.get("blocked") is True:
        return None, "blocked"
    if not isinstance(data, dict) or not isinstance(data.get("events"), list):
        return None, "invalid_json"
    return data["events"], ""


def ingest(args: argparse.Namespace) -> Counter[str]:
    """Check every response and write one Layer 3 row per cohort member, in cohort order."""
    work: Path = args.workdir
    rejected_path = args.rejected or args.output.with_name("layer3_rejected.jsonl")
    _distinct(cohort=args.cohort, manifest=work / "manifest.jsonl", output=args.output, rejected=rejected_path)
    manifest = _by_person(work / "manifest.jsonl")
    counts: Counter[str] = Counter()
    rejected_rows: list[dict] = []
    seen: set[str] = set()

    def rows() -> Iterator[dict]:
        for location, cohort in read_jsonl(args.cohort):
            person_id = required_string(cohort, "person_id", location)
            if person_id in seen:
                raise ValueError(f"{location}: duplicate cohort person_id {person_id}")
            seen.add(person_id)
            entry = manifest.get(person_id)
            row = {
                "person_id": person_id,
                "status": entry["status"] if entry else "not_selected",
                # As recorded when the requests were written, not as passed to this command.
                "model": entry["model"] if entry else None,
                "prompt_version": entry["prompt_version"] if entry else None,
                "wikipedia_lang": entry["wikipedia_lang"] if entry else None,
                "chunks": len(entry["requests"]) if entry else 0,
                "reviewed": False,
                "rejected": {},
                "events": [],
            }
            if entry and entry["status"] == "fetch_failed":
                row["status"], row["error"] = "failed", "wikipedia_fetch"
            elif entry and entry["status"] == "pending":
                raw_events: list = []
                errors, reviews = [], 0
                usage: Counter[str] = Counter()
                for request_id, review_id in zip(entry["requests"], entry["reviews"]):
                    events, error = _response_events(work / "responses" / f"{request_id}.json", usage)
                    raw_events += events or []
                    errors += [error] if error else []
                    # The second reader's additions; a missing or unusable review adds nothing.
                    added, error = _response_events(work / "reviews" / f"{review_id}.json", usage)
                    raw_events += added or []
                    reviews += not error
                row["reviewed"] = reviews == len(entry["requests"])
                if usage:
                    row["usage"] = dict(usage)
                    counts.update(usage)
                if errors:
                    row["status"] = "blocked" if set(errors) == {"blocked"} else "failed"
                    row["error"] = ",".join(sorted(set(errors)))
                else:
                    blocks = {name: entry[name] for name in SOURCE_BLOCKS}
                    last_year = max(entry["death_years"], default=date.today().year)
                    row["events"], rejected, reasons = check_events(
                        raw_events, blocks, (int(entry["birth_date"][:4]), last_year), entry["death_years"]
                    )
                    row["status"], row["rejected"] = "ok", dict(sorted(reasons.items()))
                    rejected_rows.extend({"person_id": person_id, **item} for item in rejected)
                    counts["events"] += len(row["events"])
                    counts["extracted"] += len(raw_events)
                    counts["reviewed"] += row["reviewed"]
                    counts.update({f"rejected_{reason}": n for reason, n in reasons.items()})
            counts[row["status"]] += 1
            yield row

    write_jsonl(args.output, rows())
    write_jsonl(rejected_path, rejected_rows)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--cohort", type=Path, required=True, help="Step 1 cohort JSONL")
    shared.add_argument("--workdir", type=Path, required=True, help="Directory for requests, responses and batches")

    prep = commands.add_parser("prepare", parents=[shared], help="Fetch text and write request batches")
    prep.add_argument("--model", default="claude-haiku-5-5", help="Model that will answer the requests")
    prep.add_argument("--raw", type=Path, required=True, help="Merged Astro-Databank JSONL (biographies)")
    prep.add_argument("--wikidata", type=Path, required=True, help="Layer 2 output JSONL")
    prep.add_argument("--layer1", type=Path, help="Layer 1 output JSONL (known death dates)")
    prep.add_argument("--cache", type=Path, required=True, help="SQLite cache of Wikipedia text")
    prep.add_argument("--ratings", nargs="+", default=["AA", "A"], help="Rodden ratings to include")
    prep.add_argument("--birth-years", nargs=2, type=int, default=[0, 9999], metavar=("FIRST", "LAST"))
    prep.add_argument("--require-wikipedia", action="store_true", help="Skip people without a verified page")
    prep.add_argument("--limit", type=int, help="Process only the first N selected people")
    prep.add_argument("--seed", help="Take a repeatable random sample instead of cohort order")
    prep.add_argument("--max-input-tokens", type=int, default=12000)
    prep.add_argument("--chunk-tokens", type=int, default=8000)
    prep.add_argument("--batch-tokens", type=int, default=40000, help="Request text per worker batch")
    prep.add_argument("--workers", type=int, default=4, help="Concurrent Wikipedia fetches")
    prep.add_argument("--delay", type=float, default=0.25, help="Seconds each fetch worker waits between requests")
    prep.set_defaults(run=prepare)

    done = commands.add_parser("ingest", parents=[shared], help="Check responses and write Layer 3 rows")
    done.add_argument("--output", type=Path, required=True, help="Layer 3 output JSONL")
    done.add_argument("--rejected", type=Path, help="Rejected events JSONL (default: beside --output)")
    done.set_defaults(run=ingest)

    from . import layer3_api

    layer3_api.add_arguments(commands.add_parser(
        "run", help="Answer the requests through an OpenAI-compatible API", description=layer3_api.__doc__,
    ))

    args = parser.parse_args()
    try:
        counts = args.run(args)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        # Code 2 marks what running again cannot fix: bad input, or an API key that is missing or refused.
        fatal = isinstance(exc, ValueError) or getattr(exc, "status", None) in {401, 403}
        parser.exit(2 if fatal else 1, f"[error] {exc}\n")
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
