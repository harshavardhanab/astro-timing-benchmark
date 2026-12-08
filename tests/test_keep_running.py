import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from astrosoft_dataset.enrichment import keep_running
from astrosoft_dataset.enrichment.progress import Bar, Silent, compact, duration


class Terminal(io.StringIO):
    def isatty(self):
        return True


class SuperviseTests(unittest.TestCase):
    def supervise(self, results, *, durations=None, **options):
        """Run the supervisor over scripted (exit code, last line) results; return (code, waits, log)."""
        results, waits, log, now = list(results), [], [], [0.0]
        durations = list(durations or [1.0] * len(results))

        def run_once(command):
            now[0] += durations.pop(0)
            return results.pop(0)

        code = keep_running.supervise(
            ["job"], run_once=run_once, sleep=waits.append, clock=lambda: now[0], log=log.append, **options,
        )
        self.assertEqual(results, [], "the supervisor stopped before the scripted runs were used up")
        return code, waits, log

    def test_a_clean_run_is_not_repeated(self):
        self.assertEqual(self.supervise([(0, '{"answered": 5}')], retry_on=["failed"]), (0, [], []))

    def test_crashes_and_kills_are_restarted_with_growing_waits(self):
        code, waits, log = self.supervise([(1, ""), (-9, ""), (0, "{}")], backoff=10)
        self.assertEqual((code, waits), (0, [10, 20]))
        self.assertIn("exited with code 1", log[0])
        self.assertIn("killed by signal 9", log[1])

    def test_unfinished_counts_restart_a_run_that_exited_cleanly(self):
        code, waits, _ = self.supervise(
            [(0, '{"failed": 2, "stopped_rate_limit": 1}'), (0, '{"failed": 0, "answered": 2}')],
            retry_on=["failed", "stopped_rate_limit"], backoff=5,
        )
        self.assertEqual((code, waits), (0, [5]))
        # Counts are only read when asked for, and output that is not JSON counts as finished.
        self.assertEqual(self.supervise([(0, '{"failed": 2}')])[0], 0)
        self.assertEqual(self.supervise([(0, "done")], retry_on=["failed"])[0], 0)

    def test_gives_up_after_repeated_early_endings(self):
        code, waits, log = self.supervise([(0, '{"failed": 1}')] * 3, retry_on=["failed"], max_attempts=3, backoff=1)
        self.assertEqual((code, waits), (keep_running.UNFINISHED, [1, 2]))
        self.assertIn("giving up", log[-1])
        code, waits, _ = self.supervise([(1, "")] * 4, max_attempts=4, backoff=100, max_backoff=150)
        self.assertEqual((code, waits), (1, [100, 150, 150]))

    def test_a_long_attempt_resets_the_limit(self):
        code, waits, _ = self.supervise(
            [(1, "")] * 4 + [(0, "")], durations=[1, 1, 900, 1, 1], max_attempts=3, backoff=10, healthy_seconds=600,
        )
        self.assertEqual((code, waits), (0, [10, 20, 10, 20]))

    def test_fatal_codes_are_not_retried(self):
        code, waits, log = self.supervise([(2, "")])
        self.assertEqual((code, waits), (2, []))
        self.assertIn("not retrying", log[0])

    def test_restarts_a_real_process_and_passes_its_output_through(self):
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder) / "ran"
            script = (
                "import os, pathlib, signal, sys\n"
                f"marker = pathlib.Path({str(marker)!r})\n"
                "runs = len(marker.read_text()) if marker.exists() else 0\n"
                "marker.write_text('x' * (runs + 1))\n"
                "if runs == 0: os.kill(os.getpid(), signal.SIGKILL)\n"
                "if runs == 1: print('{\"failed\": 1}'); sys.exit(0)\n"
                "print('{\"failed\": 0}')\n"
            )
            done = subprocess.run(
                [sys.executable, "-m", "astrosoft_dataset.enrichment.keep_running", "--retry-on", "failed",
                 "--backoff", "0", "--", sys.executable, "-c", script],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(marker.read_text(), "xxx")
            self.assertEqual(done.stdout.splitlines(), ['{"failed": 1}', '{"failed": 0}'])
            self.assertIn("killed by signal 9", done.stderr)
            self.assertIn("left work unfinished (failed=1)", done.stderr)


class ProgressTests(unittest.TestCase):
    def test_formats(self):
        self.assertEqual([duration(5), duration(125), duration(3725)], ["5s", "2m", "1h02m"])
        self.assertEqual([compact(999), compact(1500), compact(21_400_000)], ["999", "1.5k", "21.4M"])

    def test_a_log_gets_plain_lines_at_intervals(self):
        stream = io.StringIO()
        with Bar("answered", 12, initial=2, stream=stream, log_every=4) as bar:
            for _ in range(10):
                bar.advance("failed 1")
            bar.write("[skip] one")
        lines = stream.getvalue().splitlines()
        self.assertEqual([line.split()[1] for line in lines[:3]], ["6/12", "10/12", "12/12"])
        self.assertTrue(lines[0].startswith("[answered 6/12  50%"))
        self.assertIn("failed 1", lines[0])
        self.assertEqual(lines[3], "[skip] one")
        self.assertNotIn("\r", stream.getvalue())

    def test_a_terminal_gets_a_bar_redrawn_in_place(self):
        stream = Terminal()
        with Bar("answered", 4, stream=stream) as bar:
            bar.advance()
            bar.advance()
            bar.write("note")
        text = stream.getvalue()
        self.assertIn("\r", text)
        self.assertIn("█" * 12 + "░" * 12 + " 2/4", text)
        self.assertIn("left", text)
        self.assertIn("note\n", text)
        self.assertTrue(text.endswith("\n"))

    def test_silent_bar_prints_nothing(self):
        with Silent("x", 3) as bar:
            bar.advance("detail")
            bar.write("line")


if __name__ == "__main__":
    unittest.main()
