#!/usr/bin/env python3
"""Compare fresh Rust and serial FEFF runs on identical input files.

Each run starts with feff.inp and any explicitly named companion inputs. Rust
writes into an empty output directory so --in-memory can stage the calculation.
Use --reference-root instead of --fortran-bin to skip timing native FEFF.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import statistics
import subprocess
import tempfile
import time


REL_L2 = 5e-5
RMS = 5e-8
# EELS uses separate energy, intensity and tensor criteria in xtask/src/parity.rs.
EELS_ENERGY_EV = 0.011
EELS_RMS = 1e-20
EELS_TOTAL_IDENTITY = 5e-6
EELS_TENSOR_EPS = 2.0 ** -23
SOLVER_COUNTS = {
    "fms_gpu": ("GPU systems", "gpu_accepted", "cpu_retries"),
    "fms_symmetry": ("reduced systems", "symmetry_accepted", "symmetry_retries"),
    "fms_blocked_lu": ("full-size blocked LU systems", "blocked_accepted", "blocked_retries"),
    "fms_schur": ("Schur complement systems", "schur_accepted", "schur_retries"),
}


class BrokenGgHeader(RuntimeError):
    """FEFF's optional file type can inject a newline into a gg.bin comment."""


def named_input(value):
    name, _, path = value.partition("=")
    if not name or Path(name).name != name or name == ".." or not Path(path).is_file():
        raise argparse.ArgumentTypeError("expected NAME=path/to/file")
    # Keep the input's own filename, even when it links to a shared dataset.
    return name, Path(path).absolute()


def descriptor(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def native_stages(directory):
    # Ignore the installation-specific FeffPath in the launcher.
    stages = []
    for line in (directory / "feff").read_text().splitlines():
        if line.strip().startswith("$FeffPath/"):
            match = re.fullmatch(r"\$FeffPath/([\w.-]+)", line.strip())
            if not match:
                raise ValueError(f"unsupported FEFF launcher command {line!r}")
            stages.append(directory / "Seq" / match[1])
    if not stages:
        raise ValueError(f"no serial FEFF stages found in {directory / 'feff'}")
    return stages


def read_spectra(directory):
    # A later FEFF module can remove an earlier error sentinel. In a saved
    # reference, an interrupted MKGTR can leave a plausible mu = mu0 spectrum.
    if (directory / ".feff.error").exists():
        raise ValueError(f"{directory}: incomplete calculation (.feff.error)")
    log = directory / "log3.dat"
    if log.is_file():
        data = log.read_bytes()
        if data.rfind(b"MKGTR: Tracing") > data.rfind(b"Done with module: MKGTR."):
            raise ValueError(f"{directory}: incomplete MKGTR in log3.dat")
    spectra = {}
    hashes = {}
    for pattern in ("xmu.dat", "chi.dat", "ldos??.dat", "eels.dat"):
        for path in sorted(directory.glob(pattern)):
            raw = path.read_bytes()
            hashes[path.name] = hashlib.sha256(raw).hexdigest()
            rows = []
            for number, line in enumerate(raw.splitlines(), 1):
                line = line.partition(b"#")[0].strip()
                if not line:
                    continue
                try:
                    row = [float(x.replace(b"D", b"E").replace(b"d", b"e")) for x in line.split()]
                except ValueError as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
                if not all(map(math.isfinite, row)) or (rows and len(row) != len(rows[0])):
                    raise ValueError(f"{path}:{number}: nonfinite or ragged data")
                if path.name == "eels.dat":
                    if len(row) not in (4, 13) or row[2] <= 0:
                        raise ValueError(f"{path}:{number}: invalid EELS row or background")
                    magnitude = max(map(abs, row[1:4]))
                    total, background, fine = (x / magnitude for x in row[1:4])
                    scale = max(abs(total), abs(background) + abs(fine))
                    if abs(total - background - fine) > EELS_TOTAL_IDENTITY * scale:
                        raise ValueError(f"{path}:{number}: EELS total differs from background + fine structure")
                rows.append(row)
            if not rows:
                raise ValueError(f"{path}: no data rows")
            spectra[path.name] = list(zip(*rows))
    if not spectra:
        raise ValueError(f"{directory}: no xmu.dat, chi.dat, ldos??.dat or eels.dat")
    return spectra, hashes


def compare(reference, actual):
    if reference.keys() != actual.keys():
        raise ValueError(f"file set mismatch: expected {sorted(reference)}, got {sorted(actual)}")
    errors = {}
    for name, expected in reference.items():
        observed = actual[name]
        shape = (len(expected[0]), len(expected))
        if shape != (len(observed[0]), len(observed)):
            raise ValueError(f"{name}: expected {shape}, got {(len(observed[0]), len(observed))}")
        columns = []
        eels = name == "eels.dat"
        for i, (a, b) in enumerate(zip(expected, observed), 1):
            delta = [abs(x - y) for x, y in zip(a, b)]
            error = math.hypot(*delta)
            # EELS normalizes to the larger norm. Other spectra use FEFF's
            # norm, with a nonzero prediction on a zero column charged 100%.
            scale = max(math.hypot(*a), math.hypot(*b)) if eels else math.hypot(*a) or math.hypot(*b)
            relative = error / scale if scale else 0.0
            rms = error / math.sqrt(len(a))
            maximum = max(delta)
            passed = relative <= REL_L2 or rms <= RMS
            if eels and i == 1:
                passed = maximum <= EELS_ENERGY_EV
            elif eels:
                floor = EELS_RMS * math.sqrt(len(a))
                # Columns 5–13 contain xx, xy, xz, yx, yy, yz, zx, zy, zz.
                # An off-diagonal component can vanish by cancellation.
                if i >= 5:
                    u, v = divmod(i - 5, 3)
                    if u != v:
                        diagonal = zip(expected[4 + 4 * u], expected[4 + 4 * v])
                        roundoff = EELS_TENSOR_EPS * math.sqrt(sum(abs(x * y) for x, y in diagonal))
                        floor = max(floor, roundoff)
                passed = error <= max(floor, REL_L2 * scale)
            columns.append({"column": i, "max_abs": maximum, "rel_L2": relative, "rms": rms,
                            "passed": passed})
        errors[name] = {"rows": shape[0], "columns": columns}
    return errors


def cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def measure(args, inputs, variant, stages):
    with tempfile.TemporaryDirectory(prefix="refeff-fresh-") as tmp:
        root = Path(tmp)
        for name, contents in inputs.items():
            with (root / name).open("xb") as target:
                target.write(contents)
        native = variant == "fortran"
        if native:
            out = root
            commands = [[stage] for stage in stages]
        else:
            out = root / "results"
            out.mkdir()
            binary = args.baseline if variant == "baseline" else args.binary
            cmd = [binary, "run", "-i", root / "feff.inp", "-o", out,
                   "--threads", str(args.threads), "--json"]
            if variant != "baseline":
                cmd.extend(["--in-memory", "--fms-backend", variant])
            commands = [cmd]

        env = dict(os.environ, REFEFF_CACHE="audit")
        env.pop("REFEFF_FMS_BACKEND", None)
        row = {"variant": variant, "load_before": os.getloadavg(), "stages": []}
        cpu = cpu_seconds()
        start = time.perf_counter()
        for cmd in commands:
            launch = time.perf_counter()
            result = subprocess.run(cmd, cwd=root, env=env, capture_output=True)
            end = time.perf_counter()
            # FEFF's STOP can exit with status zero. Each subsequent stage
            # overwrites the sentinel, so check before running the next one.
            if result.returncode or (out / ".feff.error").exists():
                detail = (result.stdout + result.stderr)[-2000:].decode(errors="replace")
                if (native and cmd[0].name == "mkgtr" and not result.returncode
                        and "Unexpected end of record while reading from gg.bin" in detail):
                    raise BrokenGgHeader(detail.strip())
                failure = f"exited {result.returncode}" if result.returncode else "left .feff.error"
                raise RuntimeError(f"{cmd[0]} {failure}: {detail}")
            if native:
                row["stages"].append({"name": cmd[0].name, "duration_ms": (end - launch) * 1000})
        row.update(seconds=end - start, cpu_seconds=cpu_seconds() - cpu)
        if not native:
            data = json.loads(result.stdout)["data"]
            row.update(stages=data["stages"], diagnostics=data.get("diagnostics", []))
            for diagnostic in row["diagnostics"]:
                code = diagnostic["code"]
                if code not in SOLVER_COUNTS:
                    continue
                label, accepted, retried = SOLVER_COUNTS[code]
                match = re.search(rf"accepted (\d+) {label} and retried (\d+)", diagnostic["message"])
                if match:
                    row[accepted], row[retried] = map(int, match.groups())
                if code == "fms_gpu":
                    products = re.search(
                        r"Verified (\d+) symmetry solves with GPU products and rechecked (\d+)",
                        diagnostic["message"],
                    )
                    if products:
                        row.update(gpu_products=int(products[1]), cpu_rechecks=int(products[2]))
        spectra, row["scientific_sha256"] = read_spectra(out)
        return row, spectra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=named_input, action="append", required=True)
    parser.add_argument("--companion", type=named_input, action="append", default=[],
                        help="CASE=path to another input such as a CIF or dynamical matrix")
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="previous Rust CLI using file-backed execution")
    parser.add_argument("--backend", choices=["auto", "dense", "gpu"], nargs="+", action="extend",
                        help="new in-memory backends to measure (default: auto dense)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fortran-bin", type=Path, help="FEFF bin containing feff and Seq (default: feff10/bin)")
    mode.add_argument("--reference-root", type=Path, help="compare against ROOT/NAME without timing FEFF")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--gg-retries", type=int, default=0,
                        help="fresh retries per native run only for MKGTR's gg.bin record error")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1 or args.threads < 1:
        parser.error("rounds and threads must be positive")
    if args.gg_retries < 0:
        parser.error("gg-retries must be nonnegative")
    variants = args.backend or ["auto", "dense"]
    if len(dict(args.case)) != len(args.case) or len(set(variants)) != len(variants):
        parser.error("case and backend names must be unique")
    sources = {case: {"feff.inp": path} for case, path in args.case}
    for case, path in args.companion:
        if case not in sources:
            parser.error(f"unknown companion case {case}")
        if path.name in sources[case]:
            parser.error(f"duplicate input name for {case}: {path.name}")
        sources[case][path.name] = path
    args.binary = args.binary.resolve()
    binaries = {"current": descriptor(args.binary)}
    if args.baseline:
        args.baseline = args.baseline.resolve()
        binaries["baseline"] = descriptor(args.baseline)
        variants.insert(0, "baseline")
    stages = []
    if args.reference_root:
        args.reference_root = args.reference_root.resolve()
    else:
        directory = (args.fortran_bin or Path("feff10/bin")).resolve()
        stages = native_stages(directory)
        binaries["fortran"] = [descriptor(path) for path in stages]
        variants.insert(0, "fortran")

    report = {
        "schema_version": 1, "complete": False, "platform": platform.platform(),
        "method": "Fresh directories, audit cache, rotating order. Wall time includes launch and publication.",
        "rust_mode": "File-backed baseline, --in-memory --fms-backend VARIANT for current builds.",
        "binaries": binaries, "threads": args.threads, "rounds": args.rounds, "variants": variants,
        "tolerance": {"rel_L2": REL_L2, "rms": RMS,
                      "rule": "relative L2 or absolute RMS per column, separate EELS criteria",
                      "eels": {"energy_max_abs_ev": EELS_ENERGY_EV, "rms": EELS_RMS,
                               "total_identity": EELS_TOTAL_IDENTITY, "tensor_roundoff": EELS_TENSOR_EPS}},
        "inputs": {}, "references": {}, "samples": [], "discarded": [], "summary": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    for case, paths in sources.items():
        inputs = {name: path.read_bytes() for name, path in paths.items()}
        files = {name: {"path": str(paths[name]), "sha256": hashlib.sha256(contents).hexdigest()}
                 for name, contents in inputs.items()}
        report["inputs"][case] = files.pop("feff.inp")
        if files:
            report["inputs"][case]["companions"] = files
        reference = None
        context = case
        try:
            if args.reference_root:
                folder = args.reference_root / case
                for name, contents in inputs.items():
                    if (folder / name).exists() and (folder / name).read_bytes() != contents:
                        raise ValueError(f"{folder / name} differs from {paths[name]}")
                reference, hashes = read_spectra(folder)
                report["references"][case] = {"directory": str(folder), "scientific_sha256": hashes}
            for index in range(args.rounds):
                offset = index % len(variants)
                for variant in variants[offset:] + variants[:offset]:
                    context = f"{case}/{variant} round {index + 1}"
                    for attempt in range(args.gg_retries + 1):
                        start = time.perf_counter()
                        try:
                            row, spectra = measure(args, inputs, variant, stages)
                            break
                        except BrokenGgHeader as error:
                            report["discarded"].append({
                                "case": case, "variant": variant, "round": index + 1,
                                "attempt": attempt + 1, "error": str(error),
                                "seconds": time.perf_counter() - start,
                            })
                            if attempt == args.gg_retries:
                                raise
                            print(f"{context}: incomplete native gg.bin, restarting from input", flush=True)
                            save()
                    row.update(case=case, round=index + 1)
                    report["samples"].append(row)
                    # Round one starts with FEFF. Check subsequent native runs too.
                    if reference is None:
                        reference = spectra
                        report["references"][case] = {"round": 1, "scientific_sha256": row["scientific_sha256"]}
                    row["errors"] = compare(reference, spectra)
                    for name, result in row["errors"].items():
                        for col in result["columns"]:
                            if not col["passed"]:
                                raise ValueError(
                                    f"{name} column {col['column']}: "
                                    f"rel_L2={col['rel_L2']:.6g}, RMS={col['rms']:.6g}"
                                )
                    print(f"{context}: {row['seconds']:.3f}s", flush=True)
                    save()
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            report["error"] = f"{context}: {error}"
            save()
            raise SystemExit(report["error"]) from error
        samples = {v: [row for row in report["samples"]
                       if row["case"] == case and row["variant"] == v] for v in variants}
        medians = {v: statistics.median(row["seconds"] for row in rows)
                   for v, rows in samples.items()}
        for variant, rows in samples.items():
            times = [row["seconds"] for row in rows]
            summary = {
                "case": case, "variant": variant, "median_seconds": medians[variant],
                "median_cpu_seconds": statistics.median(row["cpu_seconds"] for row in rows),
                "min_seconds": min(times), "max_seconds": max(times),
                "max_rel_L2": max(col["rel_L2"] for row in rows
                                  for data in row["errors"].values() for col in data["columns"]),
            }
            for base in ("fortran", "baseline"):
                if base in medians and base != variant:
                    summary[f"speedup_vs_{base}"] = medians[base] / medians[variant]
            report["summary"].append(summary)
    report["complete"] = True
    save()


if __name__ == "__main__":
    main()
