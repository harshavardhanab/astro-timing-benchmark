"""Run a command and start it again whenever it dies or leaves work unfinished.

    python -m astrosoft_dataset.enrichment.keep_running --retry-on failed -- COMMAND ...

The command is run again after a crash, a kill or a non-zero exit, and also
when the JSON counts it prints last name unfinished work (``--retry-on``).
Each restart waits longer than the one before. The supervisor gives up after
``--max-attempts`` attempts in a row that ended early, and at once on an exit
code that means a restart cannot help (``--fatal-codes``, by default 2: bad
arguments, a missing or refused API key).
"""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence

from .progress import duration

# Exit code when the command exits cleanly but its counts still name unfinished work.
UNFINISHED = 3


def _unfinished(line: str, keys: Sequence[str]) -> list[str]:
    """Return the ``keys`` that the command's last line of JSON counts above zero."""
    try:
        counts = json.loads(line)
    except ValueError:
        return []
    if not isinstance(counts, dict):
        return []
    return [f"{key}={counts[key]}" for key in keys if isinstance(counts.get(key), (int, float)) and counts[key] > 0]


def _run_once(command: Sequence[str]) -> tuple[int, str]:
    """Run the command, passing its output through, and return (exit code, last line of stdout)."""
    last = ""
    # Only stdout is read; stderr stays attached to the terminal so a progress bar still redraws.
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, errors="replace") as process:
        try:
            assert process.stdout is not None
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                if line.strip():
                    last = line.strip()
        except KeyboardInterrupt:
            raise  # Ctrl+C reached the command too; leaving the block waits for it to wind down
        except BaseException:
            if process.poll() is None:
                process.terminate()  # never leave the command running without its supervisor
            raise
        return process.wait(), last


def supervise(
    command: Sequence[str],
    *,
    retry_on: Sequence[str] = (),
    max_attempts: int = 6,
    backoff: float = 60.0,
    max_backoff: float = 1800.0,
    healthy_seconds: float = 600.0,
    fatal_codes: Sequence[int] = (2,),
    run_once: Callable[[Sequence[str]], tuple[int, str]] = _run_once,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = lambda line: print(line, file=sys.stderr, flush=True),
) -> int:
    """Run ``command`` until it finishes its work; return the exit code to report."""
    streak = 0  # attempts in a row that ended early without finishing
    while True:
        started = clock()
        code, last = run_once(command)
        ran = clock() - started
        if code == 0:
            left = _unfinished(last, retry_on)
            if not left:
                return 0
            code, why = UNFINISHED, f"left work unfinished ({', '.join(left)})"
        elif code < 0:
            why = f"was killed by signal {-code}"
        else:
            why = f"exited with code {code}"
        if code in fatal_codes:
            log(f"[keep-running] command {why}; a restart cannot fix that, so not retrying")
            return code
        # A long attempt made progress before it stopped, so it does not count against the limit.
        streak = 1 if ran >= healthy_seconds else streak + 1
        if streak >= max_attempts:
            log(f"[keep-running] command {why}; giving up after {streak} attempts in a row that ended early")
            return code
        pause = min(backoff * 2 ** (streak - 1), max_backoff)
        log(f"[keep-running] command {why} after {duration(ran)}; restarting in {duration(pause)} "
            f"(attempt {streak + 1} of {max_attempts})")
        sleep(pause)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--retry-on", nargs="*", default=[], metavar="KEY",
                        help="Restart when the command's final JSON counts have any of these keys above zero")
    parser.add_argument("--max-attempts", type=int, default=6, help="Attempts in a row that may end early")
    parser.add_argument("--backoff", type=float, default=60.0, help="Seconds before the first restart; doubles")
    parser.add_argument("--max-backoff", type=float, default=1800.0, help="Longest wait between restarts")
    parser.add_argument("--healthy-seconds", type=float, default=600.0,
                        help="An attempt that ran this long resets the count of early endings")
    parser.add_argument("--fatal-codes", nargs="*", type=int, default=[2], help="Exit codes never retried")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- followed by the command to run")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("no command given; put it after --")
    if args.max_attempts < 1 or args.backoff < 0 or args.max_backoff < 0:
        parser.error("max-attempts must be positive and the waits zero or more")
    # A plain kill should stop the command too, not orphan it.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        code = supervise(
            command, retry_on=args.retry_on, max_attempts=args.max_attempts, backoff=args.backoff,
            max_backoff=args.max_backoff, healthy_seconds=args.healthy_seconds, fatal_codes=args.fatal_codes,
        )
    except KeyboardInterrupt:
        sys.exit(130)
    # A signal death is reported the way a shell would.
    sys.exit(128 - code if code < 0 else code)


if __name__ == "__main__":
    main()
