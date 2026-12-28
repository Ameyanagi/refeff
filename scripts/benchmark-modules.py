#!/usr/bin/env python3
"""Profile individual FEFF modules on disposable copies of native handoffs.

Build each variant with cargo build --release -p refeff-engine --example time_module
and keep a copy of target/release/examples/time_module before rebuilding.
Use --before PATH --after PATH to compare two variants. The driver reports
wall time inside execute_module. CPU time includes launching the process.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile

# Unlisted files in each fixture are retained as upstream handoffs. RIXS
# exercises recovery of missing maps. FULLSPECTRUM uses an eps.dat restart.
FIXTURES = {
    "rdinp": ("XANES/BN", ["*"]),
    "atomic": ("XANES/BN", ["apot.bin", "atom??.dat"]),
    "pot": ("XANES/BN", ["pot.bin", "pot??.dat"]),
    "wpot": ("XANES/BN", []),
    "xsph": ("EXAFS/Cu", ["phase.bin", "xsect.dat"]),
    "fms": ("XANES/BN", ["fms.bin", "gg.bin", "gtr.dat"]),
    "mkgtr": ("XANES/BN", ["gtr.dat"]),
    "ldos": ("XANES/BN", ["ldos??.dat", "rhoc??.dat", "gtr??.bin"]),
    "path": ("EXAFS/Cu", ["paths.dat"]),
    "genfmt": ("EXAFS/Cu", ["feff.bin", "list.dat"]),
    "ff2x": ("EXAFS/Cu", ["chi.dat", "xmu.dat"]),
    "band": ("KSPACE/Cr2GeC", []),
    "compton": ("COMPTON/Cu", []),
    "rhorrp": ("XANES/Cu/rhorrp-density", ["density.bin", "density.dat"]),
    "crpa": ("CRPA", ["crpa.dat"]),
    "screen": ("XANES/Cu", ["wscrn.dat"]),
    "eels": ("ELNES/Cu", ["eels.dat"]),
    "eelsmdff": ("ELNES/Cu", []),
    "dmdw": ("DEBYE/DM/EXAFS/Cu", ["dmdw.out"]),
    "rixs": ("RIXS", []),
    "sfconv": ("MPSE/Cu_OPCONS", []),
    "self": ("MPSE/Cu_OPCONS", ["exc.dat"]),
    "opconsat": ("MPSE/Cu_OPCONS", []),
    "fullspectrum": ("synthetic", []),
}


def replace_control(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"unexpected control format in {path}")
    path.write_text(text.replace(old, new))


def prepare(root, name, directory):
    case, exclude = FIXTURES[name]
    if name == "fullspectrum":
        (directory / "fullspectrum.inp").write_text(" mFullSpectrum\n           1\n")
        (directory / "eps.dat").write_text("".join(
            f"{i / 100} 1.2 {i / 5000} 1.1 0.1 0.001\n" for i in range(1, 2001)
        ))
        return
    for source in (root / case).iterdir():
        if not source.is_file() or source.suffix in {".zip", ".stdout", ".stderr", ".json"}:
            continue
        if source.name != "feff.inp" and any(source.match(p) for p in exclude):
            continue
        shutil.copyfile(source, directory / source.name)
    if name == "sfconv":
        # The OPCONS reference spectrum already carries the convolution.
        shutil.copyfile(root / "MPSE/Cu/xmu.dat", directory / "xmu.dat")
    elif name == "compton":
        replace_control(directory / "compton.inp", "  32  32  32 120", "   4   4   5   8")
    elif name == "band":
        (directory / "band.inp").write_text(
            "mband\n1\nenergy\n-1 1 1\nnkp\n2\nikpath\n1\nfreeprop\n T\n"
        )
    elif name == "eelsmdff":
        replace_control(directory / "global.inp", "0           0 T F", "0           3 T F")
        (directory / "mdff.inp").write_text("task and q-input mode for MDFF\n 1 1\n")
    elif name == "self":
        replace_control(directory / "sfconv.inp", "   1   0   0", "   0   1   0")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def measure(args, name, binary):
    with tempfile.TemporaryDirectory(prefix="refeff-module-") as tmp:
        directory = Path(tmp)
        prepare(args.golden, name, directory)
        command = [binary, name, args.backend]
        if args.instructions:
            command = ["/usr/bin/time", "-l", *command]
        cpu = cpu_seconds()
        result = subprocess.run(
            command, cwd=directory, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if args.instructions else None,
            env=dict(os.environ, RAYON_NUM_THREADS=str(args.threads), REFEFF_CACHE="audit"),
            check=True,
        )
        cpu = cpu_seconds() - cpu
        count, nanos = map(int, result.stdout.split())
        if not count:
            raise RuntimeError(f"{name} did no work")
        # Compare the entire workspace, including regenerated files that
        # have the same content as their reference input.
        files = {str(p.relative_to(directory)): digest(p)
                 for p in sorted(directory.rglob("*")) if p.is_file()}
        sample = {"ms": nanos / 1e6, "cpu_ms": cpu * 1000, "count": count}
        if args.instructions:
            match = re.search(r"(\d+)\s+instructions retired", result.stderr)
            if not match:
                raise RuntimeError(f"Missing instruction count for {name}: {result.stderr}")
            sample["instructions"] = int(match[1])
        return sample, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--golden", type=Path, default=Path("reference-work/golden"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--backend", choices=["auto", "dense", "gpu"], default="auto",
                        help="use dense for byte comparisons with the original Rust LU solver")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--instructions", action="store_true",
                        help="also measure retired instructions using macOS time -l")
    parser.add_argument("--modules", nargs="+", choices=FIXTURES, default=list(FIXTURES))
    args = parser.parse_args()
    if args.samples < 1 or args.threads < 1:
        parser.error("samples and threads must be positive")
    if args.instructions and sys.platform != "darwin":
        parser.error("--instructions requires macOS")
    binaries = {"before": args.before.resolve(), "after": args.after.resolve()}
    report = {"threads": args.threads, "backend": args.backend,
              "binary_sha256": {k: digest(v) for k, v in binaries.items()},
              "modules": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in args.modules:
        row = {"case": FIXTURES[name][0], "before": [], "after": []}
        report["modules"][name] = row
        digests = {}
        unstable = {variant: set() for variant in binaries}
        for i in range(args.samples):
            for variant in (binaries if i % 2 == 0 else reversed(binaries)):
                sample, files = measure(args, name, binaries[variant])
                first = digests.setdefault(variant, files)
                unstable[variant].update(k for k in first.keys() | files.keys() if first.get(k) != files.get(k))
                row[variant].append(sample)
        # A change between builds and non-repeatable results from a single
        # executable both fail the check. Keep enough evidence to tell them apart.
        before, after = digests["before"], digests["after"]
        changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
        row["workspace_sha256"] = before
        row["after_changes_sha256"] = {k: after.get(k) for k in sorted(changed)}
        row["non_repeatable"] = {k: sorted(v) for k, v in unstable.items() if v}
        changed.update(*unstable.values())
        row["differences"] = sorted(changed)
        if changed or len({s["count"] for k in binaries for s in row[k]}) != 1:
            failed.append(name)
        metrics = ["ms", "cpu_ms"]
        if args.instructions:
            metrics.append("instructions")
        for metric in metrics:
            row[metric] = {v: statistics.median(s[metric] for s in row[v]) for v in binaries}
        print(name, {key: row[key] for key in metrics}, sorted(changed), flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if failed:
        raise SystemExit(f"Output mismatch in {failed}")


if __name__ == "__main__":
    main()
