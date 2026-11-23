from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
import unittest

from exposurelab.pilot import remaining_seconds, run_bounded


class PilotRunnerTests(unittest.TestCase):
    def test_deadline_uses_existing_allocation_not_script_start(self):
        now = datetime(2026, 10, 26, 12, tzinfo=timezone.utc)
        self.assertEqual(remaining_seconds("2026-10-26T13:00:00Z", now), 3600)
        self.assertEqual(remaining_seconds("2026-10-26T11:00:00Z", now), -3600)
        with self.assertRaises(ValueError):
            remaining_seconds("2026-10-26T13:00:00", now)

    def test_failed_or_overdue_child_is_not_success(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "child.log"
            with self.assertRaises(RuntimeError):
                run_bounded([sys.executable, "-c", "raise SystemExit(4)"], log, 10)
            with self.assertRaises(RuntimeError):
                run_bounded([sys.executable, "-c", "import time; time.sleep(10)"], log, .05)
            with self.assertRaises(ValueError):
                run_bounded([sys.executable, "-c", "pass"], log, 0)


if __name__ == "__main__":
    unittest.main()
