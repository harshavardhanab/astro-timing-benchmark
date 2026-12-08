"""Deterministic benchmark task generators (Tasks A, B and C).

Implements docs/stage1_stage2_lld.md sections 2 and 4.3 on top of the window
construction in docs/eval_and_rlvr_design.md (the LLD wins where they differ).
Outputs ``data/eval/tasks/{train,dev,test}/task_{a,b,c}.jsonl``.

All randomness is derived from sha256 of stable strings (seed, person_id,
event_id, attempt number); there is no global RNG state and no clock, so
reruns are byte-identical and independent of input line order (rows are
sorted by ``item_id``).

Decisions beyond the design documents:

* Decoy and quiet midpoints are whole-calendar-year shifts of the true
  midpoint (same month/day, Feb 29 -> Feb 28), so seasonality cannot leak.
* Window shape never leaks the answer: decoy and quiet windows copy the
  date precision of the true window they accompany (calendar year with
  midpoint Jul 2 for "year"; midpoint on the 15th for "month"; any day for
  "day"). True windows that would be clamped to ``[birth, observed_until]``
  are dropped from Tasks B and C, because a clamped (shortened) window would
  be distinguishable from unclamped decoys.
* ``death_self`` is clamped at ``snapshot_date`` rather than
  ``observed_until`` (which equals the death date) so that post-death decoy
  windows allowed by the LLD can exist and look identical to the true one.
  Its upper search bound is also reduced by 183 days so decoys are never
  clamped.
* Ages are ``days / 365.2425`` from ``birth.utc_iso[:10]``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from ..enrichment.jsonl import read_jsonl, write_jsonl
from .domains import EVENT_TYPE_TO_DOMAIN, TASK_B_TARGET_TYPES
from .splits import SPLIT_SEED, SPLITS, eligible_events

YEAR_DAYS = 365.2425
MIN_SPACING_DAYS = 2.0 * YEAR_DAYS
MAX_B_PER_PERSON = 3
MAX_A_PER_SUBTYPE = 2
MAX_C_POSITIVES = 2
QUIET_SEARCH_YEARS = 15.0
DEFAULT_OUTDIR = Path("data/eval/tasks")
_PRECISION_RANK = {"day": 0, "month": 1, "year": 2}
_FORBIDDEN_NEIGHBOUR_DAYS = 1.0 * YEAR_DAYS

QUESTION_A1 = "Which 1-year window was more favorable (positive) overall for this subject?"
QUESTION_C = "Does this 1-year window contain a major life event for this subject?"


# --------------------------------------------------------------------------- #
# Hashing and date helpers
# --------------------------------------------------------------------------- #


def _h(*parts: object) -> int:
    text = ":".join([SPLIT_SEED, "tasks", *map(str, parts)])
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def _as_date(value: date | str) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(value[:10])


def _parse_event(event: dict) -> tuple[date, str] | None:
    """Nominal midpoint and normalised precision of an event, or None."""
    raw = event.get("date")
    if not isinstance(raw, str) or not raw:
        return None
    precision = event.get("date_precision")
    if precision is None:
        precision = {4: "year", 7: "month", 10: "day"}.get(len(raw))
    try:
        if precision == "year":
            return date(int(raw[:4]), 7, 2), "year"
        if precision == "month":
            return date(int(raw[:4]), int(raw[5:7]), 15), "month"
        if precision == "day":
            return date.fromisoformat(raw[:10]), "day"
    except ValueError:
        return None
    return None


def _shift_years(day: date, years: int) -> date | None:
    """Same month and day ``years`` later (Feb 29 maps to Feb 28)."""
    year = day.year + years
    if not 1 <= year <= 9999:
        return None
    try:
        return day.replace(year=year)
    except ValueError:
        return date(year, 2, 28)


def _make_window(
    mid: date, precision: str, birth: date, limit: date
) -> tuple[dict | None, bool]:
    """Build a window around ``mid``; returns (window, was_clamped)."""
    if mid < birth or mid > limit:
        return None, False
    try:
        if precision == "year":
            start, end = date(mid.year, 1, 1), date(mid.year, 12, 31)
        else:
            start, end = mid - timedelta(days=182), mid + timedelta(days=182)
    except OverflowError:
        return None, False
    clamped = start < birth or end > limit
    start, end = max(start, birth), min(end, limit)
    window = {
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "midpoint": mid.isoformat(),
        "age_mid": round((mid - birth).days / YEAR_DAYS, 4),
    }
    return window, clamped


def event_window(
    event: dict, birth_date: date | str, observed_until: date | str
) -> dict | None:
    """One-year window for an event, clamped to ``[birth_date, observed_until]``.

    year -> calendar year (midpoint Jul 2); month -> +-182 days around the
    15th; day -> +-182 days around the day. Returns None when the date is
    unparseable or its midpoint lies outside the observed life span.
    """
    parsed = _parse_event(event)
    if parsed is None:
        return None
    mid, precision = parsed
    window, _ = _make_window(mid, precision, _as_date(birth_date), _as_date(observed_until))
    return window


# --------------------------------------------------------------------------- #
# Per-person context
# --------------------------------------------------------------------------- #


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class _Ctx:
    __slots__ = ("record", "split_row", "pid", "birth", "obs", "snapshot", "events")


def _context(
    record: dict, split_row: dict, include_julian: bool, exclude_computed_dates: bool
) -> _Ctx | None:
    if not split_row or split_row.get("shuffled_partner_id") is None:
        return None
    try:
        birth = date.fromisoformat(record["birth"]["utc_iso"][:10])
        meta = record.get("timeline_meta") or {}
        obs = date.fromisoformat(meta["observed_until"][:10])
        snapshot = date.fromisoformat((meta.get("snapshot_date") or meta["observed_until"])[:10])
    except (KeyError, TypeError, ValueError):
        return None
    ctx = _Ctx()
    ctx.record, ctx.split_row, ctx.pid = record, split_row, record["person_id"]
    ctx.birth, ctx.obs, ctx.snapshot = birth, obs, snapshot
    events = []
    for event in eligible_events(
        record, include_julian=include_julian, exclude_computed_dates=exclude_computed_dates
    ):
        parsed = _parse_event(event)
        event_id = event.get("event_id")
        domain = EVENT_TYPE_TO_DOMAIN.get(event.get("event_type"))
        if parsed is None or not isinstance(event_id, str) or domain is None:
            continue
        mid, precision = parsed
        events.append(
            {
                "event": event,
                "id": event_id,
                "type": event["event_type"],
                "domain": domain,
                "polarity": event.get("polarity"),
                "precision": precision,
                "mid": mid,
                "ord": mid.toordinal(),
                "age": (mid - birth).days / YEAR_DAYS,
            }
        )
    events.sort(key=lambda e: e["id"])
    ctx.events = events
    return ctx


def _limit(ctx: _Ctx, ev: dict) -> date:
    return ctx.snapshot if ev["type"] == "death_self" else ctx.obs


def _event_window(ctx: _Ctx, ev: dict) -> tuple[dict | None, bool]:
    return _make_window(ev["mid"], ev["precision"], ctx.birth, _limit(ctx, ev))


def _common(task: str, item_id: str, ctx: _Ctx) -> dict:
    row = ctx.split_row
    return {
        "item_id": item_id,
        "task": task,
        "person_id": ctx.pid,
        "shuffled_partner_id": row["shuffled_partner_id"],
        "split": row["split"],
        "rodden_rating": row["rodden_rating"],
        "is_low_fame": row["is_low_fame"],
        "has_layer3": row["has_layer3"],
        "gender": row["gender"],
    }


def _event_ref(ev: dict) -> dict:
    return {
        "event_id": ev["id"],
        "event_type": ev["type"],
        "domain_id": ev["domain"],
        "polarity": ev["polarity"],
        "date_precision": ev["precision"],
    }


# --------------------------------------------------------------------------- #
# Task A
# --------------------------------------------------------------------------- #


def _windows_disjoint(w1: dict, w2: dict) -> bool:
    return w1["end_date"] < w2["start_date"] or w2["end_date"] < w1["start_date"]


def _pick_pairs(pairs: list[tuple], pid: str, tag: str) -> list[tuple]:
    """Up to MAX_A_PER_SUBTYPE pairs by hash, preferring event-disjoint pairs."""
    ranked = sorted(pairs, key=lambda p: _h(tag, "pick", pid, p[0]["id"], p[1]["id"]))
    chosen: list[tuple] = []
    used: set[str] = set()
    for pair in ranked:
        if len(chosen) == MAX_A_PER_SUBTYPE:
            break
        if pair[0]["id"] not in used and pair[1]["id"] not in used:
            chosen.append(pair)
            used.update((pair[0]["id"], pair[1]["id"]))
    for pair in ranked:
        if len(chosen) == MAX_A_PER_SUBTYPE:
            break
        if pair not in chosen:
            chosen.append(pair)
    return chosen


def build_task_a(
    record: dict,
    split_row: dict,
    *,
    include_julian: bool = False,
    exclude_computed_dates: bool = False,
) -> list[dict]:
    ctx = _context(record, split_row, include_julian, exclude_computed_dates)
    if ctx is None or len(ctx.events) < 2:
        return []
    evs = ctx.events
    windows = {ev["id"]: _event_window(ctx, ev)[0] for ev in evs}
    near_days = _FORBIDDEN_NEIGHBOUR_DAYS

    def near(ev: dict) -> list[dict]:
        return [o for o in evs if o is not ev and abs(o["ord"] - ev["ord"]) <= near_days]

    neighbours = {ev["id"]: near(ev) for ev in evs}

    def gap_ok(x: dict, y: dict) -> bool:
        return 2.0 <= abs(x["age"] - y["age"]) <= 8.0

    def disjoint(x: dict, y: dict) -> bool:
        wx, wy = windows[x["id"]], windows[y["id"]]
        return wx is not None and wy is not None and _windows_disjoint(wx, wy)

    items: list[dict] = []

    # A1: positive vs negative.
    a1_pairs = []
    for pos in evs:
        if pos["polarity"] != "positive" or pos["type"] == "death_self":
            continue
        if any(o["polarity"] == "negative" for o in neighbours[pos["id"]]):
            continue
        for neg in evs:
            if neg["polarity"] != "negative" or neg["type"] == "death_self":
                continue
            if not gap_ok(pos, neg) or not disjoint(pos, neg):
                continue
            if any(o["polarity"] == "positive" for o in neighbours[neg["id"]]):
                continue
            a1_pairs.append((pos, neg))
    for index, (pos, neg) in enumerate(_pick_pairs(a1_pairs, ctx.pid, "a1"), start=1):
        pos_is_a = _h("a1", "slot", ctx.pid, pos["id"], neg["id"]) % 2 == 0
        first, second = (pos, neg) if pos_is_a else (neg, pos)
        row = _common("task_a", f"task_a1_{ctx.pid}_{index:02d}", ctx)
        row.update(
            subtype="A1_polarity",
            target_domain_id=None,
            question=QUESTION_A1,
            windows={"A": windows[first["id"]], "B": windows[second["id"]]},
            ground_truth={
                "choice": "A" if pos_is_a else "B",
                "event_A": _event_ref(first),
                "event_B": _event_ref(second),
            },
        )
        items.append(row)

    # A2: which window had an event of the asked domain.
    a2_pairs = []
    for i, x in enumerate(evs):
        for y in evs[i + 1 :]:
            if x["domain"] == y["domain"] or not gap_ok(x, y) or not disjoint(x, y):
                continue
            if any(o["domain"] == y["domain"] for o in neighbours[x["id"]]):
                continue
            if any(o["domain"] == x["domain"] for o in neighbours[y["id"]]):
                continue
            a2_pairs.append((x, y))
    for index, (x, y) in enumerate(_pick_pairs(a2_pairs, ctx.pid, "a2"), start=1):
        e1, e2 = (x, y) if _h("a2", "role", ctx.pid, x["id"], y["id"]) % 2 == 0 else (y, x)
        e1_is_a = _h("a2", "slot", ctx.pid, x["id"], y["id"]) % 2 == 0
        first, second = (e1, e2) if e1_is_a else (e2, e1)
        row = _common("task_a", f"task_a2_{ctx.pid}_{index:02d}", ctx)
        row.update(
            subtype="A2_domain",
            target_domain_id=e1["domain"],
            question=f"Which 1-year window experienced a major {e1['domain']} event?",
            windows={"A": windows[first["id"]], "B": windows[second["id"]]},
            ground_truth={
                "choice": "A" if e1_is_a else "B",
                "event_A": _event_ref(first),
                "event_B": _event_ref(second),
            },
        )
        items.append(row)
    return items


# --------------------------------------------------------------------------- #
# Task B
# --------------------------------------------------------------------------- #


def _build_b_item(ctx: _Ctx, ev: dict, stats: Counter | None) -> dict | None:
    def count(key: str) -> None:
        if stats is not None:
            stats[key] += 1

    is_death = ev["type"] == "death_self"
    limit = _limit(ctx, ev)
    true_window, clamped = _make_window(ev["mid"], ev["precision"], ctx.birth, limit)
    if true_window is None:
        count("skipped_no_window")
        return None
    if clamped:
        count("skipped_clamped")
        return None

    def age_of(day: date) -> float:
        return (day - ctx.birth).days / YEAR_DAYS

    age = ev["age"]
    lower = max(16.0 if ev["type"] == "marriage" else 15.0, age - 12.0)
    if is_death:
        upper = min(90.0, age_of(ctx.snapshot - timedelta(days=183)), age + 12.0)
    else:
        upper = min(age_of(ctx.obs - timedelta(days=183)), age + 12.0)
    base = ctx.birth.toordinal()
    lo_ord = math.ceil(base + lower * YEAR_DAYS)
    hi_ord = math.floor(base + upper * YEAR_DAYS)
    if hi_ord < lo_ord:
        count("skipped_no_decoys")
        return None

    blockers = [o["ord"] for o in ctx.events if o["domain"] == ev["domain"]]
    # Decoys are the true midpoint shifted by whole calendar years (same month
    # and day), which keeps the time of year identical to the true window.
    # A hash-driven plan of how many decoys fall before the true window
    # (0..4, uniform) keeps the true window's chronological rank flat; when a
    # side has no valid candidate left, the other side is used.
    n_before = _h("b-side", ctx.pid, ev["id"]) % 5
    sides = [-1] * n_before + [1] * (4 - n_before)
    pool = []
    for k in range(-12, 13):
        if k == 0:
            continue
        cand = _shift_years(ev["mid"], k)
        if cand is None or not lo_ord <= cand.toordinal() <= hi_ord:
            continue
        if any(abs(cand.toordinal() - o) < MIN_SPACING_DAYS for o in blockers):
            continue
        window, was_clamped = _make_window(cand, ev["precision"], ctx.birth, limit)
        if window is None or was_clamped:
            continue
        pool.append((_h("b-decoy", ctx.pid, ev["id"], k), k, cand.toordinal(), window))
    pool.sort(key=lambda c: c[0])
    taken = [ev["ord"]]
    decoys: list[dict] = []
    for side in sides:
        for preferred in (True, False):
            pick = next(
                (
                    c
                    for c in pool
                    if (not preferred or (c[1] > 0) == (side > 0))
                    and all(abs(c[2] - o) >= MIN_SPACING_DAYS for o in taken)
                ),
                None,
            )
            if pick is not None:
                break
        if pick is None:
            break
        pool.remove(pick)
        taken.append(pick[2])
        decoys.append(pick[3])
    if len(decoys) < 4:
        count("skipped_no_decoys")
        return None

    candidates = [true_window, *decoys]
    order = sorted(range(5), key=lambda i: _h("b-shuffle", ctx.pid, ev["id"], i))
    windows = {f"W{pos + 1}": candidates[idx] for pos, idx in enumerate(order)}
    true_label = f"W{order.index(0) + 1}"
    polarity = ev["polarity"]
    descriptor = f"{polarity} {ev['domain']}" if polarity else ev["domain"]
    row = _common("task_b", f"task_b_{ctx.pid}_{ev['id']}", ctx)
    row.update(
        target_event_type=ev["type"],
        target_domain_id=ev["domain"],
        target_polarity=polarity,
        target_date_precision=ev["precision"],
        question=(
            f"This subject experienced a major {ev['type']} ({descriptor} event) in one of "
            "the five 1-year windows below. Rank them by assigning probabilities summing to 1.0."
        ),
        windows=windows,
        ground_truth={"true_window": true_label, "event_id": ev["id"]},
    )
    return row


def build_task_b(
    record: dict,
    split_row: dict,
    *,
    include_julian: bool = False,
    exclude_computed_dates: bool = False,
    stats: Counter | None = None,
) -> list[dict]:
    ctx = _context(record, split_row, include_julian, exclude_computed_dates)
    if ctx is None:
        return []
    built: list[tuple[dict, dict]] = []
    for ev in ctx.events:
        if ev["type"] not in TASK_B_TARGET_TYPES:
            continue
        before = None if stats is None else Counter(stats)
        if stats is not None:
            stats["candidates"] += 1
            stats[f"candidates:{ev['type']}"] += 1
        item = _build_b_item(ctx, ev, stats)
        if item is None:
            if stats is not None and stats["skipped_no_decoys"] > before["skipped_no_decoys"]:
                stats[f"skipped_no_decoys:{ev['type']}"] += 1
            continue
        built.append((ev, item))
    remaining = sorted(
        built,
        key=lambda pair: (
            _PRECISION_RANK[pair[0]["precision"]],
            _h("b-cap", ctx.pid, pair[0]["id"]),
        ),
    )
    chosen: list[dict] = []
    seen_types: set[str] = set()
    while remaining and len(chosen) < MAX_B_PER_PERSON:
        pick = next((p for p in remaining if p[0]["type"] not in seen_types), remaining[0])
        remaining.remove(pick)
        seen_types.add(pick[0]["type"])
        chosen.append(pick[1])
    return chosen


# --------------------------------------------------------------------------- #
# Task C
# --------------------------------------------------------------------------- #


def _event_span(event: dict, birth: date) -> tuple[int, int] | None:
    """Day-ordinal span an event occupies; any recorded event counts."""
    points: list[float] = []
    parsed = _parse_event(event)
    if parsed is not None:
        points.append(parsed[0].toordinal())
    base = birth.toordinal()
    age = event.get("age_at_event")
    if _is_number(age):
        points.append(base + age * YEAR_DAYS)
    rng = event.get("age_range")
    if isinstance(rng, (list, tuple)) and len(rng) == 2 and all(_is_number(v) for v in rng):
        points.extend(base + v * YEAR_DAYS for v in rng)
    if not points:
        return None
    return math.floor(min(points)), math.ceil(max(points))


def _quiet_window(
    ctx: _Ctx, anchor: dict, positive_mid: date, blockers: list[tuple[int, int]]
) -> dict | None:
    precision = anchor["precision"]
    birth, obs = ctx.birth, ctx.obs
    base = birth.toordinal()
    lo_ord = math.ceil(base + 15.0 * YEAR_DAYS)
    hi_ord = math.floor(obs.toordinal() - 1.0 * YEAR_DAYS)
    key = (ctx.pid, anchor["id"])

    def try_mid(mid: date) -> dict | None:
        mid_ord = mid.toordinal()
        if not lo_ord <= mid_ord <= hi_ord:
            return None
        for b_lo, b_hi in blockers:
            if max(b_lo - mid_ord, mid_ord - b_hi, 0) < MIN_SPACING_DAYS:
                return None
        window, clamped = _make_window(mid, precision, birth, obs)
        return None if window is None or clamped else window

    for k in range(1, int(QUIET_SEARCH_YEARS) + 1):
        first_sign = 1 if _h("c-sign", *key, k) % 2 == 0 else -1
        for sign in (first_sign, -first_sign):
            mid = _shift_years(positive_mid, sign * k)
            if mid is None:
                continue
            window = try_mid(mid)
            if window is not None:
                return window
    return None


def build_task_c(
    record: dict,
    split_row: dict,
    *,
    include_julian: bool = False,
    exclude_computed_dates: bool = False,
    stats: Counter | None = None,
) -> list[dict]:
    ctx = _context(record, split_row, include_julian, exclude_computed_dates)
    if ctx is None:
        return []
    candidates = [ev for ev in ctx.events if ev["type"] != "death_self"]
    candidates.sort(key=lambda ev: _h("c-pick", ctx.pid, ev["id"]))
    candidates = candidates[:MAX_C_POSITIVES]

    blockers: list[tuple[int, int]] = []
    for event in ctx.record.get("events") or []:
        span = _event_span(event, ctx.birth)
        if span is not None:
            blockers.append(span)

    items: list[dict] = []
    for ev in candidates:
        if stats is not None:
            stats["positive_candidates"] += 1
        positive, clamped = _event_window(ctx, ev)
        if positive is None or clamped:
            if stats is not None:
                stats["dropped_no_window"] += 1
            continue
        quiet = _quiet_window(ctx, ev, ev["mid"], blockers)
        if quiet is None:
            if stats is not None:
                stats["dropped_no_quiet"] += 1
            continue
        quiet_mid = date.fromisoformat(quiet["midpoint"]).toordinal()
        blockers.append((quiet_mid, quiet_mid))
        inside = [
            o
            for o in ctx.events
            if positive["start_date"] <= o["mid"].isoformat() <= positive["end_date"]
        ] or [ev]
        pair_id = f"{ctx.pid}_{ev['id']}"
        common = dict(pair_id=pair_id, window_date_precision=ev["precision"], question=QUESTION_C)
        pos_row = _common("task_c", f"task_c_{ctx.pid}_{ev['id']}_event", ctx)
        pos_row.update(
            common,
            windows={"W": positive},
            ground_truth={
                "label": "event",
                "event_id": ev["id"],
                "true_event_types": sorted({o["type"] for o in inside}),
                "true_domains": sorted({o["domain"] for o in inside}),
                "true_polarities": sorted({o["polarity"] for o in inside if o["polarity"]}),
            },
        )
        quiet_row = _common("task_c", f"task_c_{ctx.pid}_{ev['id']}_quiet", ctx)
        quiet_row.update(
            common,
            windows={"W": quiet},
            ground_truth={
                "label": "quiet",
                "event_id": None,
                "true_event_types": [],
                "true_domains": [],
                "true_polarities": [],
            },
        )
        items.extend((pos_row, quiet_row))
    return items


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def _chronological_rank(row: dict) -> int:
    mids = {label: w["midpoint"] for label, w in row["windows"].items()}
    true_mid = mids[row["ground_truth"]["true_window"]]
    return sorted(mids.values()).index(true_mid) + 1


def build_all(
    timelines_path: Path,
    splits_path: Path,
    outdir: Path,
    *,
    include_julian: bool = False,
    exclude_computed_dates: bool = False,
) -> dict:
    timelines_path, splits_path, outdir = Path(timelines_path), Path(splits_path), Path(outdir)
    splits: dict[str, dict] = {}
    skipped_unpaired = 0
    for _, row in read_jsonl(splits_path):
        if row.get("shuffled_partner_id") is None:
            skipped_unpaired += 1
            continue
        splits[row["person_id"]] = row

    flags = dict(include_julian=include_julian, exclude_computed_dates=exclude_computed_dates)
    rows: dict[tuple[str, str], list[dict]] = {
        (split, task): [] for split in SPLITS for task in ("task_a", "task_b", "task_c")
    }
    b_stats: Counter = Counter()
    c_stats: Counter = Counter()
    people_seen = 0
    covered: dict[str, set[str]] = {"task_a": set(), "task_b": set(), "task_c": set()}
    processed: set[str] = set()
    for _, record in read_jsonl(timelines_path):
        person_id = record.get("person_id")
        split_row = splits.get(person_id)
        if split_row is None or person_id in processed:
            continue
        processed.add(person_id)
        people_seen += 1
        split = split_row["split"]
        for task, items in (
            ("task_a", build_task_a(record, split_row, **flags)),
            ("task_b", build_task_b(record, split_row, stats=b_stats, **flags)),
            ("task_c", build_task_c(record, split_row, stats=c_stats, **flags)),
        ):
            if items:
                covered[task].add(person_id)
            rows[(split, task)].extend(items)

    summary: dict = {
        "people_in_splits": len(splits),
        "people_skipped_unpaired": skipped_unpaired,
        "people_processed": people_seen,
        "people_covered": {task: len(ids) for task, ids in sorted(covered.items())},
        "items": {},
        "task_a_subtypes": {},
        "task_b_per_target_event_type": {},
        "task_b_per_true_window": {},
        "task_b_true_chronological_rank": {},
        "task_c_labels": {},
    }
    for (split, task), items in sorted(rows.items()):
        items.sort(key=lambda r: r["item_id"])
        write_jsonl(outdir / split / f"{task}.jsonl", items)
        summary["items"].setdefault(split, {})[task] = len(items)
        if task == "task_a":
            summary["task_a_subtypes"][split] = dict(Counter(r["subtype"] for r in items))
        elif task == "task_b":
            summary["task_b_per_target_event_type"][split] = dict(
                sorted(Counter(r["target_event_type"] for r in items).items())
            )
            summary["task_b_per_true_window"][split] = dict(
                sorted(Counter(r["ground_truth"]["true_window"] for r in items).items())
            )
            summary["task_b_true_chronological_rank"][split] = dict(
                sorted(Counter(_chronological_rank(r) for r in items).items())
            )
        else:
            summary["task_c_labels"][split] = dict(
                sorted(Counter(r["ground_truth"]["label"] for r in items).items())
            )
    candidates = b_stats["candidates"]
    skipped = b_stats["skipped_no_decoys"]
    death = b_stats["candidates:death_self"]
    summary["task_b_build_stats"] = {
        "candidate_events": candidates,
        "skipped_no_decoys": skipped,
        "skipped_no_decoys_fraction": round(skipped / candidates, 4) if candidates else None,
        "skipped_clamped_true_window": b_stats["skipped_clamped"],
        "skipped_no_window": b_stats["skipped_no_window"],
        "death_self_candidates": death,
        "death_self_skipped_no_decoys": b_stats["skipped_no_decoys:death_self"],
        "death_self_skipped_fraction": (
            round(b_stats["skipped_no_decoys:death_self"] / death, 4) if death else None
        ),
        "skipped_no_decoys_per_type": {
            key.split(":", 1)[1]: value
            for key, value in sorted(b_stats.items())
            if key.startswith("skipped_no_decoys:")
        },
    }
    summary["task_c_build_stats"] = dict(sorted(c_stats.items()))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Tasks A, B and C benchmark JSONL files.")
    parser.add_argument("--timelines", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=Path("data/eval/splits.jsonl"))
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--include-julian", action="store_true")
    parser.add_argument("--exclude-computed-dates", action="store_true")
    args = parser.parse_args(argv)
    summary = build_all(
        args.timelines,
        args.splits,
        args.outdir,
        include_julian=args.include_julian,
        exclude_computed_dates=args.exclude_computed_dates,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Wrote task files under {args.outdir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
