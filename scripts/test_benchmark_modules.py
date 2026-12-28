"""Module benchmarks must distinguish changed results from unstable runs."""

import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).with_name("benchmark-modules.py")


class ModuleBenchmarkTests(unittest.TestCase):
    def test_records_changes_and_rejects_both_kinds_of_mismatch(self):
        main = runpy.run_path(str(SCRIPT))["main"]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "report.json"
            args = [str(SCRIPT), "--before", str(SCRIPT), "--after", str(SCRIPT),
                    "--modules", "pot", "--samples", "2", "--output", str(output)]
            sample = {"ms": 1, "cpu_ms": 2, "count": 3}
            # The order reverses in round two.
            before = {"pot.bin": "old", "removed": "file"}
            after = {"pot.bin": "new"}
            runs = iter([before, after, {**after, "extra": "file"}, before])
            with (patch.object(sys, "argv", args),
                  patch.dict(main.__globals__, measure=lambda *_: (sample, next(runs))),
                  contextlib.redirect_stdout(io.StringIO()),
                  self.assertRaisesRegex(SystemExit, "Output mismatch")):
                main()
            record = json.loads(output.read_text())["modules"]["pot"]
            self.assertEqual(record["workspace_sha256"], before)
            self.assertEqual(record["after_changes_sha256"], {"pot.bin": "new", "removed": None})
            self.assertEqual(record["non_repeatable"], {"after": ["extra"]})
            self.assertEqual(record["differences"], ["extra", "pot.bin", "removed"])
