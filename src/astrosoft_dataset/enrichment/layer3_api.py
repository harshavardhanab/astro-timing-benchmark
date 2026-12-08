"""Answer Layer 3 requests through an OpenAI-compatible chat completions API.

Reads the work directory ``prepare`` wrote and fills ``responses/`` (first
pass) and ``reviews/`` (second reader) with the same files a subagent worker
would write, plus the token usage and finish reason of each call.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from .jsonl import read_jsonl
from .progress import Bar, Silent, compact

_ARTICLE = re.compile(r"(?s)\A(.*<wikipedia_article [^>]*>\n)(.*)(\n</wikipedia_article>.*)\Z")
_BIOGRAPHY = re.compile(r"(?s)<adb_biography>\n.*?\n</adb_biography>")
_REVIEW_FIELDS = ("event_type", "date", "entity_key", "summary", "quote")
# A request is halved at most this many times when its answer keeps running out of room.
_MAX_SPLITS = 3
_MAX_CONSECUTIVE_RATE_LIMITS = 5
_USER_AGENT = "astrosoft-dataset-layer3/0.1"
# Receives (the user message sent, the API's response) for every response received.
_Record = Callable[[str, dict], None]


def _usage_int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


class ApiError(RuntimeError):
    """An HTTP error from the API; ``retry_after`` is the server's hint in seconds."""

    def __init__(self, status: int, detail: str, retry_after: float | None = None) -> None:
        super().__init__(f"HTTP {status}: {detail}")
        self.status, self.retry_after = status, retry_after


class Unusable(RuntimeError):
    """The model answered, but not with something that can be stored."""


def post_json(url: str, key: str, body: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": _USER_AGENT},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        header = exc.headers.get("Retry-After")
        retry_after = None
        if header:
            try:
                retry_after = float(header) if header.isascii() and header.isdecimal() else (
                    parsedate_to_datetime(header).timestamp() - time.time()
                )
            except (ValueError, OverflowError, TypeError):
                pass
        raise ApiError(exc.code, exc.read().decode("utf-8", "replace")[:300], retry_after) from exc


def _halves(message: str) -> list[str] | None:
    """Split a request's Wikipedia text in two; the biography stays with the first half."""
    from .layer3_wiki_llm import split_article

    match = _ARTICLE.match(message)
    if not match:
        return None
    head, article, tail = match.groups()
    parts = split_article(article, len(article) // 2 + 1)
    if len(parts) < 2:
        return None
    later = _BIOGRAPHY.sub("<adb_biography>\n\n</adb_biography>", head)
    return [(head if number == 0 else later) + part + tail for number, part in enumerate(parts)]


class Worker:
    """One model behind one endpoint, with the retry and truncation rules."""

    def __init__(self, args: argparse.Namespace, model: str, key: str) -> None:
        self._url = args.base_url.rstrip("/") + "/chat/completions"
        self._key, self._model, self._args = key, model, args

    def _call(self, system: str, user: str, record: _Record | None = None) -> tuple[str, str, Counter[str]]:
        """Return (text, finish reason, usage), retrying rate limits and server errors.

        ``record`` is given every response the API returns, exactly as it came.
        """
        body = {
            "model": self._model, "temperature": self._args.temperature,
            "max_tokens": self._args.max_output_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self._args.json_mode:
            body["response_format"] = {"type": "json_object"}
        if self._args.reasoning_effort:
            # Reasoning is billed as output and counts against max_tokens.
            body["reasoning_effort"] = self._args.reasoning_effort
        for attempt in range(self._args.retries + 1):
            try:
                data = post_json(self._url, self._key, body, self._args.timeout)
                if record:
                    record(user, data)
                choice = data["choices"][0]
                usage = data.get("usage") or {}
                counts = Counter(
                    input_tokens=_usage_int(usage.get("prompt_tokens")),
                    output_tokens=_usage_int(usage.get("completion_tokens")),
                    calls=1,
                )
                cached_tokens = _usage_int((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
                if not cached_tokens:
                    cached_tokens = _usage_int(usage.get("prompt_cache_hit_tokens"))
                if cached_tokens:
                    counts["cached_tokens"] = cached_tokens
                reasoning_tokens = _usage_int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens"))
                if reasoning_tokens:
                    counts["reasoning_tokens"] = reasoning_tokens
                return choice["message"].get("content") or "", choice.get("finish_reason") or "", counts
            except ApiError as exc:
                if exc.status not in {408, 409, 429} and exc.status < 500 or attempt == self._args.retries:
                    raise
                wait = max(exc.retry_after or 0, 2.0 * 2 ** attempt)
            except (OSError, KeyError, IndexError, TypeError, ValueError) as exc:
                # Timeouts, dropped connections and malformed envelopes.
                if attempt == self._args.retries:
                    raise ApiError(0, str(exc)) from exc
                wait = 2.0 * 2 ** attempt
            time.sleep(min(wait, 120))
        raise AssertionError("unreachable")

    def answer(self, system: str, user: str, *, splits: int = 0, record: _Record | None = None) -> dict:
        """Return the document to store for one request."""
        usage: Counter[str] = Counter()
        for _ in range(2):  # one more try when the text is not the JSON asked for
            text, finish, used = self._call(system, user, record)
            usage += used
            if finish == "content_filter":
                return {"blocked": True, "finish_reason": finish, "usage": dict(usage)}
            if finish == "length":
                # A cut-off list is never accepted: answer the two halves of the text instead.
                halves = _halves(user) if splits < _MAX_SPLITS else None
                if not halves:
                    raise Unusable("answer truncated and the request cannot be split further")
                merged: dict = {"events": [], "finish_reason": "stop", "usage": usage, "splits": 0}
                for half in halves:
                    part = self.answer(system, half, splits=splits + 1, record=record)
                    merged["usage"] += Counter(part["usage"])
                    merged["splits"] += 1 + part.get("splits", 0)
                    if part.get("blocked"):
                        return {
                            "blocked": True,
                            "finish_reason": part.get("finish_reason", "content_filter"),
                            "usage": dict(merged["usage"]),
                            "splits": merged["splits"],
                        }
                    merged["events"] += part["events"]
                merged["usage"] = dict(merged["usage"])
                return merged
            try:
                cleaned = text.strip()
                if cleaned.startswith("```"):
                    cleaned = cleaned.strip("`").removeprefix("json").strip()
                data = json.loads(cleaned)
                if isinstance(data, dict) and isinstance(data.get("events"), list):
                    return {"events": data["events"], "finish_reason": finish, "usage": dict(usage)}
            except ValueError:
                pass
        raise Unusable("answer is not a JSON object with an events list")


def _store(path: Path, document: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _raw_log(work: Path, path: Path) -> _Record:
    """Return a recorder that appends each API response for ``path`` to ``raw/<kind>/<id>.jsonl``.

    The file keeps every attempt: answers that were cut off or unusable, the pieces of
    a split request, and the model's reasoning text when the endpoint returns it.
    """
    log = work / "raw" / path.parent.name / f"{path.stem}.jsonl"

    def record(user: str, response: dict) -> None:
        line = {
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "request_chars": len(user),  # shorter than the request file for a piece of a split request
            "response": response,
        }
        with log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")

    return record


def _events(path: Path) -> list | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data["events"] if isinstance(data, dict) and isinstance(data.get("events"), list) else None


def _detail(counts: Counter[str]) -> str:
    """Token and failure totals of this run, shown beside the progress bar."""
    line = f"tokens in {compact(counts['input_tokens'])} out {compact(counts['output_tokens'])}"
    if counts["cached_tokens"]:
        line += f" cached {compact(counts['cached_tokens'])}"
    if counts["reasoning_tokens"]:
        line += f" reasoning {compact(counts['reasoning_tokens'])}"
    if counts["failed"]:
        line += f" failed {counts['failed']}"
    return line


def run(args: argparse.Namespace, *, progress: Callable[..., Bar] | None = None) -> Counter[str]:
    """Answer every request that has no response, then review every answer that has no review.

    ``progress`` makes the bar for each pass from its label and total, as ``Bar`` does.
    """
    for name in ("concurrency", "max_output_tokens", "timeout"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name.replace('_', '-')} must be positive")
    if args.retries < 0:
        raise ValueError("retries must be zero or more")
    key = os.environ.get(args.api_key_env)
    if not key:
        raise ValueError(f"environment variable {args.api_key_env} holds no API key")
    work: Path = args.workdir
    entries = [row for _, row in read_jsonl(work / "manifest.jsonl") if row["status"] == "pending"]
    models = {row["model"] for row in entries}
    if len(models) > 1:
        raise ValueError(f"manifest names more than one model: {sorted(models)}")
    counts: Counter[str] = Counter()
    if not entries:
        return counts
    worker = Worker(args, models.pop(), key)
    system = (work / "system_prompt.md").read_text(encoding="utf-8")
    review_system = system + "\n\n" + (work / "review_prompt.md").read_text(encoding="utf-8")
    make_bar = progress or Silent
    report: Callable[[str], None] = lambda line: None
    if args.keep_raw:
        for name in ("responses", "reviews"):
            (work / "raw" / name).mkdir(parents=True, exist_ok=True)

    def first(entry: dict, request_id: str, _review_id: str) -> tuple[Path, str, str] | None:
        path = work / "responses" / f"{request_id}.json"
        if path.exists():
            return None
        return path, system, (work / "requests" / f"{request_id}.txt").read_text(encoding="utf-8")

    def review(entry: dict, request_id: str, review_id: str) -> tuple[Path, str, str] | None:
        path = work / "reviews" / f"{review_id}.json"
        answered = _events(work / "responses" / f"{request_id}.json")
        if path.exists() or answered is None:
            return None
        found = [
            {field: event.get(field) for field in _REVIEW_FIELDS} for event in answered if isinstance(event, dict)
        ]
        message = (work / "requests" / f"{request_id}.txt").read_text(encoding="utf-8")
        return path, review_system, (
            f"{message}\n\n<first_answer>\n{json.dumps(found, ensure_ascii=False)}\n</first_answer>\n\n"
            f"List the dated events of {entry['name']} that the first answer does not contain."
        )

    def do(task: tuple[Path, str, str]) -> Counter[str]:
        path, task_system, user = task
        try:
            document = worker.answer(task_system, user, record=_raw_log(work, path) if args.keep_raw else None)
        except ApiError as exc:
            if exc.status in {401, 403}:
                raise  # every other request would fail the same way
            return Counter({"failed": 1, f"failed_http_{exc.status}": 1})
        except Unusable as exc:
            report(f"[skip] {path.name}: {exc}")
            return Counter(failed=1, failed_unusable=1)
        _store(path, document)
        return Counter(document["usage"]) + Counter(
            blocked=bool(document.get("blocked")), split_requests=bool(document.get("splits"))
        )

    passes = {"first": [("answered", first)], "review": [("reviewed", review)]}
    consecutive_quota_errors = 0
    stopped_rate_limit = False
    for label, plan in (passes[args.passes] if args.passes != "both" else passes["first"] + passes["review"]):
        if stopped_rate_limit:
            break
        tasks = [
            task for entry in entries for ids in zip(entry["requests"], entry["reviews"])
            if (task := plan(entry, *ids)) is not None
        ]
        if not tasks:
            continue
        # Work answered by an earlier run counts as done, so the bar shows the whole job.
        total = sum(len(entry["requests"]) for entry in entries)
        with make_bar(label, total, initial=total - len(tasks)) as bar, \
                ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            report = bar.write
            pending_tasks = iter(tasks)
            in_flight: set[Future[Counter[str]]] = set()

            def submit_more() -> None:
                while len(in_flight) < args.concurrency:
                    try:
                        task = next(pending_tasks)
                    except StopIteration:
                        break
                    in_flight.add(pool.submit(do, task))

            submit_more()
            completed = 0
            while in_flight:
                done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for future in done:
                    try:
                        result = future.result()
                    except BaseException:
                        for other in in_flight:
                            other.cancel()
                        raise
                    completed += 1
                    counts += result
                    if not result["failed"]:
                        counts[label] += 1
                    if result.get("failed_http_429") or result.get("failed_http_402"):
                        consecutive_quota_errors += 1
                    else:
                        consecutive_quota_errors = 0
                    if consecutive_quota_errors >= _MAX_CONSECUTIVE_RATE_LIMITS:
                        for other in in_flight:
                            other.cancel()
                        counts["stopped_rate_limit"] = 1
                        stopped_rate_limit = True
                        report(
                            f"[{label}] stopped early at {completed}/{len(tasks)} after {consecutive_quota_errors} "
                            "consecutive rate-limit/quota errors; re-run to resume"
                        )
                        break
                    bar.advance(_detail(counts))
                if stopped_rate_limit:
                    break
                submit_more()
    return counts


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workdir", type=Path, required=True, help="Work directory written by prepare")
    parser.add_argument("--base-url", required=True, help="API root, such as https://host/v1")
    parser.add_argument("--api-key-env", default="CMD_API_KEY", help="Environment variable holding the API key")
    parser.add_argument("--passes", choices=("first", "review", "both"), default="both")
    parser.add_argument("--concurrency", type=int, default=4, help="Requests in flight at once")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-output-tokens", type=int, default=32000, help="Includes any reasoning tokens")
    parser.add_argument("--reasoning-effort", help="Passed through as reasoning_effort, such as off or low; "
                        "left out by default, which leaves the model's own setting")
    parser.add_argument("--no-json-mode", dest="json_mode", action="store_false",
                        help="Do not send response_format, for endpoints without JSON mode")
    parser.add_argument("--no-raw", dest="keep_raw", action="store_false",
                        help="Do not keep each raw API response (with any reasoning text) under raw/")
    parser.add_argument("--retries", type=int, default=3, help="Retries after a rate limit or server error")
    parser.add_argument("--timeout", type=int, default=600, help="Seconds to wait for one answer")
    parser.set_defaults(run=lambda args: run(args, progress=Bar))
