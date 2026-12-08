#!/usr/bin/env python3
"""
Merge per-page Astro-Databank JSONL batches into a single JSONL file.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

from astrosoft_dataset.validation import ValidationResult, validate_record


INVALID_ONLY_URL_MODES = ("keep", "drop", "fail")
GENERIC_ERROR_TITLES = frozenset(
    {
        "login required",
        "403 forbidden",
        "404 not found",
        "access denied",
        "attention required",
        "error",
    }
)


@dataclass(frozen=True)
class RecordCandidate:
    path: Path
    line_number: int
    mtime_ns: int
    record: dict
    validation: ValidationResult


@dataclass(frozen=True)
class MergeStats:
    written: int
    skipped_duplicates: int
    replaced_by_newer: int
    rejected_newer_invalid: int
    invalid_records: int
    urls_with_only_invalid_records: int
    dropped_invalid_only_urls: int
    sample_invalid_only_urls: tuple[str, ...]
    sample_invalid_records: tuple[str, ...]
    skipped_title_duplicates: int = 0


def iter_records(input_dir: Path):
    for path in sorted(input_dir.glob("*.jsonl")):
        mtime_ns = path.stat().st_mtime_ns
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                text = line.strip()
                if not text:
                    continue
                try:
                    yield path, line_number, mtime_ns, json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc


def collect_records(
    input_dir: Path,
    dedupe_by_url: bool = True,
    invalid_only_urls_mode: str = "keep",
) -> tuple[list[RecordCandidate], MergeStats]:
    if invalid_only_urls_mode not in INVALID_ONLY_URL_MODES:
        raise ValueError(f"invalid_only_urls_mode must be one of {INVALID_ONLY_URL_MODES}")

    chosen_by_url: dict[str, RecordCandidate] = {}
    ordered_urls: list[str] = []
    selected: list[RecordCandidate] = []

    skipped_duplicates = 0
    replaced_by_newer = 0
    rejected_newer_invalid = 0
    invalid_records = 0
    invalid_samples: list[str] = []
    invalid_urls: set[str] = set()
    valid_urls: set[str] = set()

    for path, line_number, mtime_ns, record in iter_records(input_dir):
        validation = validate_record(record)
        candidate = RecordCandidate(
            path=path,
            line_number=line_number,
            mtime_ns=mtime_ns,
            record=record,
            validation=validation,
        )
        if not validation.is_valid:
            invalid_records += 1
            if len(invalid_samples) < 10:
                details = "; ".join(validation.errors[:2])
                invalid_samples.append(f"{path.name}:{line_number} ({record.get('url') or '<missing url>'}) -> {details}")

        url = str(record.get("url") or "")
        if validation.is_valid and url:
            valid_urls.add(url)
        elif url:
            invalid_urls.add(url)

        if not dedupe_by_url or not url:
            selected.append(candidate)
            continue

        current = chosen_by_url.get(url)
        if current is None:
            chosen_by_url[url] = candidate
            ordered_urls.append(url)
            continue

        skipped_duplicates += 1
        if _should_replace(current, candidate):
            if (
                candidate.validation.is_valid
                and current.validation.is_valid
                and candidate.mtime_ns > current.mtime_ns
            ):
                replaced_by_newer += 1
            chosen_by_url[url] = candidate
            continue

        if candidate.mtime_ns > current.mtime_ns and not candidate.validation.is_valid:
            rejected_newer_invalid += 1

    invalid_only_urls = sorted(invalid_urls - valid_urls)

    skipped_title_duplicates = 0
    if dedupe_by_url:
        selected_urls = ordered_urls
        if invalid_only_urls_mode == "drop":
            invalid_only_lookup = set(invalid_only_urls)
            selected_urls = [url for url in ordered_urls if url not in invalid_only_lookup]
        selected = [chosen_by_url[url] for url in selected_urls]
        selected, skipped_title_duplicates = _collapse_title_duplicates(selected)
        skipped_duplicates += skipped_title_duplicates

    return selected, MergeStats(
        written=len(selected),
        skipped_duplicates=skipped_duplicates,
        replaced_by_newer=replaced_by_newer,
        rejected_newer_invalid=rejected_newer_invalid,
        invalid_records=invalid_records,
        urls_with_only_invalid_records=len(invalid_only_urls),
        dropped_invalid_only_urls=len(invalid_only_urls) if invalid_only_urls_mode == "drop" else 0,
        sample_invalid_only_urls=tuple(invalid_only_urls[:10]),
        sample_invalid_records=tuple(invalid_samples),
        skipped_title_duplicates=skipped_title_duplicates,
    )


def merge_pages(
    input_dir: Path,
    output_path: Path,
    dedupe_by_url: bool = True,
    validate_only: bool = False,
    invalid_only_urls_mode: str = "keep",
) -> MergeStats:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected, stats = collect_records(
        input_dir=input_dir,
        dedupe_by_url=dedupe_by_url,
        invalid_only_urls_mode=invalid_only_urls_mode,
    )

    if invalid_only_urls_mode == "fail" and stats.urls_with_only_invalid_records:
        samples = ", ".join(stats.sample_invalid_only_urls[:5])
        raise ValueError(
            "Sanity checks found URLs where every candidate was invalid "
            f"({stats.urls_with_only_invalid_records} total). Sample URLs: {samples}"
        )

    if validate_only:
        return stats

    with output_path.open("w", encoding="utf-8") as out:
        for candidate in selected:
            out.write(json.dumps(candidate.record, ensure_ascii=False) + "\n")

    return stats


def _should_replace(current: RecordCandidate, candidate: RecordCandidate) -> bool:
    if candidate.validation.is_valid != current.validation.is_valid:
        return candidate.validation.is_valid

    if candidate.validation.is_valid:
        if candidate.mtime_ns != current.mtime_ns:
            return candidate.mtime_ns > current.mtime_ns
        if candidate.validation.score != current.validation.score:
            return candidate.validation.score > current.validation.score
    else:
        if candidate.validation.score != current.validation.score:
            return candidate.validation.score > current.validation.score
        if candidate.mtime_ns != current.mtime_ns:
            return candidate.mtime_ns > current.mtime_ns

    if candidate.path != current.path:
        return str(candidate.path) > str(current.path)
    return candidate.line_number > current.line_number


def _nonempty_str(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


def _normalized_dedupe_title(record: dict) -> str | None:
    title = record.get("title")
    if not isinstance(title, str):
        return None
    stripped = title.strip()
    if not stripped or stripped.casefold() in GENERIC_ERROR_TITLES:
        return None
    return stripped


def _url_matches_title(url: str, title: str) -> bool:
    if "/astro-databank/" not in url:
        return False
    slug = unquote(url.split("/astro-databank/")[-1]).replace("_", " ").strip()
    return slug == title.strip()


def _should_replace_title_winner(
    current: RecordCandidate,
    candidate: RecordCandidate,
    title: str,
) -> bool:
    current_matches = _url_matches_title(str(current.record.get("url") or ""), title)
    candidate_matches = _url_matches_title(str(candidate.record.get("url") or ""), title)
    if candidate_matches != current_matches:
        return candidate_matches
    return _should_replace(current, candidate)


def _coalesce_wikipedia_metadata(
    winner: RecordCandidate,
    duplicates: list[RecordCandidate],
) -> RecordCandidate:
    if _nonempty_str(winner.record.get("wikipedia_url")) is not None:
        return winner

    donor: RecordCandidate | None = None
    for candidate in duplicates:
        if _nonempty_str(candidate.record.get("wikipedia_url")) is None:
            continue
        if donor is None or _should_replace(donor, candidate):
            donor = candidate

    if donor is None:
        return winner

    updated = dict(winner.record)
    updated["wikipedia_url"] = donor.record["wikipedia_url"]
    if not updated.get("wikipedia_candidates"):
        donor_candidates = donor.record.get("wikipedia_candidates")
        if isinstance(donor_candidates, list) and donor_candidates:
            updated["wikipedia_candidates"] = list(donor_candidates)

    return RecordCandidate(
        path=winner.path,
        line_number=winner.line_number,
        mtime_ns=winner.mtime_ns,
        record=updated,
        validation=validate_record(updated),
    )


def _collapse_title_duplicates(
    selected: list[RecordCandidate],
) -> tuple[list[RecordCandidate], int]:
    title_groups: dict[str, list[RecordCandidate]] = {}
    slot_keys: list[RecordCandidate | str] = []

    for candidate in selected:
        title = _normalized_dedupe_title(candidate.record) if candidate.validation.is_valid else None
        if title is None:
            slot_keys.append(candidate)
            continue
        group = title_groups.get(title)
        if group is None:
            title_groups[title] = [candidate]
            slot_keys.append(title)
        else:
            group.append(candidate)

    winners_by_title: dict[str, RecordCandidate] = {}
    collapsed_count = 0
    for title, group in title_groups.items():
        if len(group) == 1:
            winners_by_title[title] = group[0]
            continue
        winner = group[0]
        for candidate in group[1:]:
            if _should_replace_title_winner(winner, candidate, title):
                winner = candidate
        discarded = [candidate for candidate in group if candidate is not winner]
        winners_by_title[title] = _coalesce_wikipedia_metadata(winner, discarded)
        collapsed_count += len(discarded)

    deduped = [
        winners_by_title[slot] if isinstance(slot, str) else slot
        for slot in slot_keys
    ]
    return deduped, collapsed_count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        default="data/adb_pages",
        help="Directory containing per-page JSONL files",
    )
    parser.add_argument(
        "--output",
        default="data/astro_databank.jsonl",
        help="Aggregate JSONL output file",
    )
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Do not deduplicate rows by article URL",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Run sanity checks and reconciliation selection without writing the aggregate output",
    )
    parser.add_argument(
        "--invalid-only-urls",
        choices=INVALID_ONLY_URL_MODES,
        default="keep",
        help="How to handle URLs where every candidate row is invalid: keep, drop, or fail",
    )
    args = parser.parse_args()

    if args.no_dedupe and args.invalid_only_urls != "keep":
        raise SystemExit("[error] --invalid-only-urls requires deduplication; remove --no-dedupe or use keep")

    input_dir = Path(args.input_dir)
    output_path = Path(args.output)
    try:
        stats = merge_pages(
            input_dir=input_dir,
            output_path=output_path,
            dedupe_by_url=not args.no_dedupe,
            validate_only=args.validate_only,
            invalid_only_urls_mode=args.invalid_only_urls,
        )
    except ValueError as exc:
        raise SystemExit(f"[error] {exc}") from exc
    if args.validate_only:
        print("[done] validation pass completed; aggregate output not written")
    else:
        print(f"[done] wrote {stats.written} rows to {output_path}")
    print(f"[done] found {stats.invalid_records} invalid rows during sanity checks")
    if stats.sample_invalid_records:
        print("[done] sample invalid rows:")
        for sample in stats.sample_invalid_records:
            print(f"  - {sample}")
    if stats.urls_with_only_invalid_records:
        print(f"[done] {stats.urls_with_only_invalid_records} URLs only had invalid candidates")
        if stats.sample_invalid_only_urls:
            print("[done] sample invalid-only URLs:")
            for sample in stats.sample_invalid_only_urls:
                print(f"  - {sample}")
    if stats.dropped_invalid_only_urls:
        print(f"[done] dropped {stats.dropped_invalid_only_urls} invalid-only URLs")
    if not args.no_dedupe:
        print(
            f"[done] skipped {stats.skipped_duplicates} duplicate rows "
            f"({stats.skipped_title_duplicates} by canonical title)"
        )
        print(f"[done] accepted {stats.replaced_by_newer} newer valid rows over older copies")
        print(f"[done] rejected {stats.rejected_newer_invalid} newer invalid rows during reconciliation")


if __name__ == "__main__":
    main()
