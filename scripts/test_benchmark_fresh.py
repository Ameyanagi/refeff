"""Numerical and workspace contracts for the fresh FEFF benchmark."""

import hashlib
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("benchmark-fresh.py")
BENCH = runpy.run_path(str(SCRIPT))


class FreshCalculationTests(unittest.TestCase):
    def test_modified_inputs_keep_the_absorber_and_the_requested_shells(self):
        prepare = runpy.run_path(str(SCRIPT.with_name("prepare-fresh-examples.py")))
        with tempfile.TemporaryDirectory() as tmp:
            examples = Path(tmp)
            absorber = "    0.00000    0.00000    0.00000  0    A1            0.00000     0\n"
            sites = "".join(f"{r:11.5f}    0.00000    0.00000  2    N1        {r:10.5f}     1\n"
                            for r in (3, 4, 5, 6, 7))
            for name, radius in (("BN", 5), ("Cu", 4)):
                folder = examples / "XANES" / name
                folder.mkdir(parents=True)
                (folder / "feff.inp").write_text(
                    f" FMS {radius}.0\n ATOMS\n{absorber}{sites} END\n"
                )
            inputs = dict(prepare["inputs"](examples))
            self.assertEqual(inputs, dict(prepare["inputs"](examples)))
            self.assertEqual(len(inputs), 14)
            self.assertTrue(inputs["BN8.5"].startswith(" FMS 8.5\n"))
            self.assertEqual(inputs["displaced"].count("   -0.00500"), 1)
            self.assertEqual(inputs["optical"].count("   -0.00500"), 5)
            for name, radii in (("BN", (5, 6, 7)), ("Cu", (4, 6))):
                for radius in radii:
                    text = inputs[f"disordered-{name}{radius}"]
                    self.assertIn(f" FMS {radius}.0\n ATOMS\n{absorber}", text)
                    rows = text.splitlines()[3:-1]
                    distances = [math.hypot(*map(float, row.split()[:3])) for row in rows]
                    self.assertEqual([r <= radius for r in distances],
                                     [r <= radius for r in (3, 4, 5, 6, 7)])

    def test_checks_every_column_and_the_absolute_floor(self):
        reference = {"ldos00.dat": [(1., 2.), (0., 0.), (1., 1.)]}
        actual = {"ldos00.dat": [(1., 2.1), (1e-9, 0.), (1., 1.00001)]}
        columns = BENCH["compare"](reference, actual)["ldos00.dat"]["columns"]
        self.assertEqual([col["passed"] for col in columns], [False, True, True])
        self.assertAlmostEqual(columns[0]["rel_L2"], 0.1 / (5 ** 0.5))
        self.assertEqual(columns[1]["rel_L2"], 1.)
        for invalid in [{}, {"ldos00.dat": [(1.,)]}, {"ldos00.dat": [(1., 2.)]}]:
            with self.assertRaises(ValueError):
                BENCH["compare"](reference, invalid)

    def test_eels_rejects_a_lost_signal_and_allows_cancellation_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "eels.dat"
            path.write_text("# loss, total, background, fine structure, tensor\n"
                            "4000 2e-12 2e-12 0 2e-12 0 0 0 2e-12 0 0 0 2e-12\n")
            reference, _ = BENCH["read_spectra"](root)
            path.write_text("4000.1 1e-12 1e-12 0 2e-12 1e-19 1e-17 0 2e-12 0 0 0 2e-12\n")
            actual, _ = BENCH["read_spectra"](root)
            columns = BENCH["compare"](reference, actual)["eels.dat"]["columns"]
            self.assertEqual([col["column"] for col in columns if not col["passed"]], [1, 2, 3, 7])
            for invalid in ("0 1 1", "0 1 0 1", "0 1 1 1"):
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    BENCH["read_spectra"](root)

    def test_reads_fortran_exponents_and_rejects_invalid_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "xmu.dat"
            path.write_text("# header\n1D-2 3d2 # comment\n0 1\n")
            data, hashes = BENCH["read_spectra"](root)
            self.assertEqual(data["xmu.dat"], [(0.01, 0.), (300., 1.)])
            self.assertIn("xmu.dat", hashes)
            for contents in ("", "1 2\n3\n", "0 inf\n", "0 nan\n", "0 bad\n"):
                path.write_text(contents)
                with self.assertRaises(ValueError):
                    BENCH["read_spectra"](root)

    def test_rotates_clean_runs_and_records_gpu_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "feff.inp").write_text("TITLE benchmark\n")
            (root / "feff.dym").write_bytes(b"source")
            (root / "feff").write_text("$FeffPath/rdinp\n$FeffPath/ff2x\n")
            (root / "Seq").mkdir()
            for name in ["Seq/rdinp", "Seq/ff2x", "rust"]:
                tool = root / name
                tool.write_text(f"#!{sys.executable}\n" + r'''
import json, os, pathlib, sys
Path = pathlib.Path
assert os.environ["REFEFF_CACHE"] == "audit"
assert Path("feff.inp").exists()
assert Path("feff.dym").read_bytes() == b"source"
if Path(sys.argv[0]).name == "rdinp":
    assert set(Path().iterdir()) == {Path("feff.inp"), Path("feff.dym")}
    Path("rdinp.done").touch()
elif Path(sys.argv[0]).name == "ff2x":
    assert Path("rdinp.done").exists()
    Path("feff.dym").unlink()
    Path("xmu.dat").write_text("1 2\n")
else:
    out = Path(sys.argv[sys.argv.index("-o") + 1])
    assert not list(out.iterdir()) and not Path("rdinp.done").exists()
    assert ("--in-memory" in sys.argv) == ("--fms-backend" in sys.argv)
    (out / "xmu.dat").write_text("1 2\n")
    gpu = {"code": "fms_gpu", "message": "accepted 3 GPU systems and retried 1 on the CPU. "
           "Verified 5 symmetry solves with GPU products and rechecked 2 on the CPU"}
    symmetry = {"code": "fms_symmetry", "message": "accepted 7 reduced systems and retried 2 with full CPU LU"}
    blocked = {"code": "fms_blocked_lu", "message": "FMS accepted 19 full-size blocked LU systems and retried 4 with ordinary CPU LU"}
    schur = {"code": "fms_schur", "message": "FMS accepted 63 Schur complement systems and retried 1 with full-size LU"}
    print(json.dumps({"data": {"stages": [], "diagnostics": [gpu, symmetry, blocked, schur] if "gpu" in sys.argv else []}}))
''')
                tool.chmod(0o755)
            output = root / "report.json"
            subprocess.run([
                sys.executable, SCRIPT, "--fortran-bin", root, "--case", f"test={root / 'feff.inp'}",
                "--companion", f"test={root / 'feff.dym'}",
                "--binary", root / "rust", "--baseline", root / "rust", "--backend", "gpu",
                "--rounds", "2", "--output", output,
            ], check=True, stdout=subprocess.PIPE)
            report = json.loads(output.read_text())
            self.assertTrue(report["complete"])
            self.assertEqual(report["inputs"]["test"]["companions"]["feff.dym"]["sha256"],
                             hashlib.sha256(b"source").hexdigest())
            self.assertEqual([row["variant"] for row in report["samples"]],
                             ["fortran", "baseline", "gpu", "baseline", "gpu", "fortran"])
            self.assertEqual(report["samples"][2]["gpu_accepted"], 3)
            self.assertEqual(report["samples"][2]["cpu_retries"], 1)
            self.assertEqual(report["samples"][2]["gpu_products"], 5)
            self.assertEqual(report["samples"][2]["cpu_rechecks"], 2)
            self.assertEqual(report["samples"][2]["symmetry_accepted"], 7)
            self.assertEqual(report["samples"][2]["symmetry_retries"], 2)
            self.assertEqual(report["samples"][2]["blocked_accepted"], 19)
            self.assertEqual(report["samples"][2]["blocked_retries"], 4)
            self.assertEqual(report["samples"][2]["schur_accepted"], 63)
            self.assertEqual(report["samples"][2]["schur_retries"], 1)
            gpu = report["summary"][2]
            self.assertAlmostEqual(gpu["speedup_vs_fortran"],
                                   report["summary"][0]["median_seconds"] / gpu["median_seconds"])

    def test_rejects_saved_spectra_after_incomplete_mkgtr(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "xmu.dat").write_text("1 2 3 4 4 0\n")
            (root / ".feff.error").touch()
            with self.assertRaisesRegex(ValueError, "incomplete calculation"):
                BENCH["read_spectra"](root)
            (root / ".feff.error").unlink()
            (root / "log3.dat").write_text("Done with module: MKGTR.\nMKGTR: Tracing over Green's function ...\n")
            with self.assertRaisesRegex(ValueError, "incomplete MKGTR"):
                BENCH["read_spectra"](root)

    def test_checks_sentinel_before_next_stage_and_restarts_only_known_gg_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "feff.inp").write_text("TITLE gg\n")
            (root / "feff").write_text("$FeffPath/mkgtr\n$FeffPath/ff2x\n")
            (root / "Seq").mkdir()
            for name in ["Seq/mkgtr", "Seq/ff2x", "rust"]:
                tool = root / name
                tool.write_text(f"#!{sys.executable}\n" + r'''
import pathlib, sys
Path = pathlib.Path
tool = Path(sys.argv[0])
if tool.name == "mkgtr":
    assert list(Path().iterdir()) == [Path("feff.inp")]
    failure = tool.with_name("fail")
    if failure.exists():
        Path(".feff.error").touch()
        print(failure.read_text())
        failure.unlink()
elif tool.name == "ff2x":
    Path(".feff.error").unlink(missing_ok=True)
    Path("xmu.dat").write_text("1 2\n")
else:
    out = Path(sys.argv[sys.argv.index("-o") + 1])
    (out / "xmu.dat").write_text("1 2\n")
    print('{"data":{"stages":[]}}')
''')
                tool.chmod(0o755)
            output = root / "report.json"
            cmd = [sys.executable, SCRIPT, "--fortran-bin", root, "--case", f"test={root / 'feff.inp'}",
                   "--binary", root / "rust", "--backend", "auto", "--rounds", "1", "--output", output]
            for reason, retries, ok in [
                ("Unexpected end of record while reading from gg.bin.", 0, False),
                ("Unexpected end of record while reading from gg.bin.", 1, True),
                ("Other failure", 1, False),
            ]:
                (root / "Seq/fail").write_text(reason)
                result = subprocess.run([*cmd, "--gg-retries", str(retries)], capture_output=True)
                report = json.loads(output.read_text())
                self.assertEqual(result.returncode == 0, ok)
                self.assertEqual(report["complete"], ok)
                self.assertEqual(len(report["discarded"]), int("gg.bin" in reason))
                self.assertEqual(len(report["samples"]), 2 if ok else 0)


if __name__ == "__main__":
    unittest.main()
