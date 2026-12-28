#!/usr/bin/env python3
"""Reproduce the modified BN and Cu inputs in the fresh calculation report."""

import argparse
import hashlib
import math
from pathlib import Path
import random
import re


def radius(text, value):
    updated, count = re.subn(r"(?im)^([ \t]*FMS[ \t]+)[0-9.]+",
                             lambda match: f"{match[1]}{value:.1f}", text)
    if count != 1:
        raise ValueError("expected one FMS card")
    return updated


def inputs(examples):
    for name, seed, cutoffs in (("BN", 20261229, (3, 5, 6, 7)), ("Cu", 20261228, (4, 6))):
        text = (examples / "XANES" / name / "feff.inp").read_text()
        if name == "BN":
            for r in (6, 7, 8, 8.5, 9):
                yield f"BN{r}", radius(text, r)
        else:
            yield "Cu10", radius(text, 10)

        lines = text.splitlines(keepends=True)
        disordered = lines.copy()
        if name == "BN":
            shifted, strained = lines.copy(), lines.copy()
            first_nitrogen = None
        rng = random.Random(seed)
        in_atoms = False
        for i, line in enumerate(lines):
            fields = line.split()
            if not fields or fields[0].startswith("*"):
                continue
            if fields[0].upper() == "ATOMS":
                in_atoms = True
                continue
            if not in_atoms:
                continue
            if fields[0].upper() == "END":
                break
            p = tuple(map(float, fields[:3]))
            potential = int(fields[3])
            if name == "BN":
                # The strain trial intentionally kept the old distance comments.
                strained[i] = f"{p[0] * 1.02:11.6f}" + line[11:]
                if potential == 2:
                    q = tuple(x + dx for x, dx in zip(p, (0.014, -0.005, 0.008)))
                    shifted[i] = ("".join(f"{x:11.5f}" for x in q) + line[33:51]
                                  + f"{math.hypot(*q):10.5f}" + line[61:])
                    if first_nitrogen is None:
                        first_nitrogen = i
            if potential == 0:
                continue
            # Break symmetry without moving a site across an absorber-centered
            # cluster cutoff. The same displaced coordinates serve every radius.
            while True:
                q = tuple(round(x + rng.uniform(-0.02, 0.02), 5) for x in p)
                if all((math.hypot(*p) <= r) == (math.hypot(*q) <= r) for r in cutoffs):
                    break
            disordered[i] = ("".join(f"{x:11.5f}" for x in q)
                             + f" {potential:2d}    {fields[4]:<10s} {math.hypot(*q):10.5f}"
                             + "".join(" " + field for field in fields[6:]) + "\n")
        if not in_atoms:
            raise ValueError(f"missing ATOMS card in {name}")
        if name == "BN":
            if first_nitrogen is None:
                raise ValueError("missing BN nitrogen site")
            yield "optical", "".join(shifted)
            lines[first_nitrogen] = shifted[first_nitrogen]
            yield "displaced", "".join(lines)
            yield "bnstrain", "".join(strained)
        for r in cutoffs:
            if r >= 4:
                yield f"disordered-{name}{r}", radius("".join(disordered), r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, default=Path("feff10/examples"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name, text in inputs(args.examples):
        path = args.output / name / "feff.inp"
        path.parent.mkdir(parents=True, exist_ok=True)
        data = text.encode()
        if path.exists():
            if path.read_bytes() != data:
                parser.error(f"refusing to overwrite a different input at {path}")
        else:
            path.write_bytes(data)
        print(hashlib.sha256(data).hexdigest(), path)


if __name__ == "__main__":
    main()
