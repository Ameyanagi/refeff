<p align="center">
  <img src="https://raw.githubusercontent.com/Ameyanagi/refeff/main/assets/refeff-icon.png" width="180" alt="ReFEFF XAS icon">
</p>

# refeff

`refeff` is a pure-Rust port of [FEFF10](https://feff.phys.washington.edu/),
the ab initio X-ray spectroscopy code used to simulate EXAFS, XANES, RIXS,
EELS, Compton profiles, and related core-level spectra from a structure file.
It is derived from FEFF10 by translating and adapting its implementation to
safe Rust; it is not an independent or clean-room reimplementation. It reads
the same `feff.inp` input FEFF10 does and reproduces FEFF10's module pipeline
and file formats (`pot.bin`, `phase.bin`, `xmu.dat`, `chi.dat`, ...), using
`ndarray` for numerical arrays and `faer` for linear algebra. The Rust
implementation forbids unsafe code and runs without a Fortran toolchain.
Apple Silicon builds use the system Accelerate framework for large matrix
products. Native builds can also enable GPU scattering with `--features gpu`.

The port tracks the FEFF10 source repository and revision recorded in
[`compatibility/feff10.json`](compatibility/feff10.json). The local `feff10/`
directory, when present, is an ignored upstream checkout used for porting and
compatibility testing; FEFF10 source and generated output are not vendored in
this Git repository.

## Build & install

Requires Rust 1.95 (see `rust-toolchain.toml`; edition 2024).

```sh
git clone <this repository>
cd refeff
cargo build --release -p refeff-cli --bin refeff --bin feff
```

This produces two equivalent binaries in `target/release/`:

- `refeff`, with an explicit `--input`/`--output` CLI (`refeff run`, `refeff
  module <name>`, ...).
- `feff`, a drop-in FEFF10-style entry point that reads `feff.inp` from the
  current directory.

The workspace also provides FEFF-compatible standalone executables, including
`dym2feffinp`, `mkgtr`, and `opconsat`; build the complete executable set with
`cargo build --release -p refeff-cli --bins`.

## Quickstart

```sh
cargo build --release -p refeff-cli --bin refeff
target/release/refeff run --input path/to/feff.inp --output run/refeff
```

`refeff run` executes the full supported workflow (RDINP through FF2X) and
writes every generated FEFF-format file under `--output` instead of the input
directory. The final spectra land at:

- `run/refeff/xmu.dat` — normalized absorption spectrum (XANES/EXAFS/DANES).
- `run/refeff/chi.dat` — EXAFS fine-structure `chi(k)`.

Other module outputs (`pot.bin`, `phase.bin`, `paths.dat`, `feff.bin`, ...)
land alongside them in the same `--output` directory. For FEFF10-style usage
from a calculation directory, copy or create `feff.inp` there and run
`feff run` with no arguments; outputs are written next to the input.

Run a single module directly (e.g. to inspect `xsph`'s `phase.bin`/`xsect.dat`
handoff) with:

```sh
target/release/refeff module xsph --input path/to/feff.inp
```

See `crates/refeff-engine/examples/full_run.rs` for a scripted end-to-end example
and `crates/refeff-io/examples/` for reading `feff.inp` and `xmu.dat`
programmatically.

## Fresh XANES and LDOS runs

Use a new output directory and the default `auto` solver for a fresh run.
The GPU feature enables both automatic selection and explicit GPU mode.

```sh
cargo build --release --locked -p refeff-cli --bin refeff --features gpu
target/release/refeff run -i feff.inp -o run/fresh --existing error \
  --threads 8 --in-memory --fms-backend auto --verbose
```

`--in-memory` stages the FEFF handoffs in RAM and writes the complete file
set after the calculation succeeds. The input and external files it refers
to must remain accessible. Existing nonempty trees under `--existing reuse`
and runs with `REFEFF_CACHE=provenance` use disk-backed execution. Use a
fresh directory for each solver comparison to exclude prior stage outputs.

All modes keep FEFF10's energy grid, angular cutoffs and SCF criteria.
FEFF10's real-space `gglu` uses single-precision complex numbers. The
accelerated solvers use the same precision. Double-precision stages retain
their precision. Factorization order can change low digits.

| `--fms-backend` | Real-space LU policy |
| --- | --- |
| `auto` | Use symmetry, angular elimination and blocked LU where applicable. GPU builds can also verify large reduced systems on the device. |
| `dense` | Use the original full CPU LU factorization to isolate the effect of the solver. |
| `gpu` | Batch eligible single-spin systems on the GPU. Use symmetry when available and verify the reduced solutions. Other solves follow `auto`. |

All three modes reuse identical directions and radial shells within the
calculation. The radial table keeps up to four distinct shells per atom
on average. If pair-specific damping exceeds this limit, uniform angular
shells can still share the magnetic sums. Each pair keeps its original
Debye–Waller factor. Disordered clusters with complete s, p and d shells
can share up to 128 MiB of packed rotations across energies. The solver
deducts that storage once from the sweep's memory budget. A general pair
calculation covers the other cases.

When a few sites break crystal symmetry, `auto` can solve a symmetric
reference system and restore the actual potentials and couplings with a
matrix correction. At a clipped boundary it can either solve for the
exterior sites separately or complete a nearly full orbit with auxiliary
states. These states have zero final scattering. The residual check uses
only the original cluster, including every physical row.

For asymmetric systems with at least 720 states, at most 16 requested
columns and weak scattering in the outer d or f shell, `auto` can factor
the lower angular channels once per energy. It solves the remaining
equations using up to 12 generalized conjugate residual steps on the
Schur complement. The solution includes all channels. A failed check
triggers full-size LU for that energy.

For large clusters the solver can assemble only the rows needed for the
reduced systems and verify the solution in panels. With `--features gpu`,
both `auto` and `gpu` can offload verification products for eligible
uniform systems with at least 3,072 states. With nine angular states per
site and nine requested columns, the GPU checks every third energy while
the CPU checks the others. With 16 states per site and 16 columns,
memory-limited sweeps can use the GPU for every energy. Omit the build
feature for CPU-only use. The SCF step for DANES, FPRIME and COMPTON
always uses full CPU LU because these spectra are sensitive to SCF rounding.

Explicit `gpu` mode batches eligible systems with 288–2,048 states.
For compact, uniform d or f shells with a usable symmetry reduction and
one requested site, the CPU solves smaller blocks. The GPU checks every
third energy in batches while the CPU solves and checks the others. The
checks cover the full original cluster. Other eligible systems use
block-pivoted LU on the GPU.

Metal can also batch asymmetric compact systems with 2,049–3,072 states,
or 192–287 states with one CPU worker. These additional cases require at
most 16 requested columns, a maximum angular momentum of ℓ ≤ 3 and at
least nine states per atom on average. The sweep must fit the memory
budget and the device's buffer limit. With multiple CPU workers, small
SCF centers can run concurrently on the CPU.

On Apple Silicon, CPU LU can use Accelerate to update the trailing matrix
after each pivoted panel. Eligible reduced blocks start at order 192.
Full-size compact systems without a symmetry reduction use this approach
at order 384 and above. Both paths retain single-complex arithmetic.

Symmetry, angular, blocked LU and GPU solves check **every requested column** against
the original scattering equations. For each column the residual norm must
be at most 32 single-precision epsilons times the combined norm of the
right-hand side and solution. A second limit of 128 epsilons times the
right-hand side norm guards against large solutions near resonances.
A failed GPU product check is repeated on the CPU. For symmetry solves
and GPU LU with up to 16 requested columns, a residual within twice
both limits can trigger up to two minimum-residual corrections on the
CPU when there are at least 384 states. Full-size blocked LU can reuse
its factors for one refinement when a residual is within eight times
both limits. After either correction, a fresh product must pass both
original limits for every column. If verification fails, the original CPU
LU solver recomputes that energy.

The GPU path requires a native Metal or Vulkan adapter with subgroup and
mappable primary buffer support. An explicit GPU request reports missing
features or hardware at startup. A device error during a sweep redirects the
remaining work to the CPU. Use `--verbose` or `--json` to see accepted
systems and retries for symmetry reduction (`fms_symmetry`), angular
elimination (`fms_schur`), full-size blocked LU (`fms_blocked_lu`) and GPU
solves (`fms_gpu`). GPU diagnostics include the device name and separate
counts for full LU solves and verification products. A GPU-verified
symmetry solve also appears in the symmetry count. A GPU LU solution
that passes after correction counts as accepted. A CPU retry means the
full system had to be solved again.

```sh
target/release/refeff run -i feff.inp -o run/gpu --existing error \
  --threads 8 --in-memory --fms-backend gpu --verbose
```

The best backend depends on the cluster and worker count. See the
[Metal and CPU timings](docs/METAL_PERFORMANCE.md) for fresh calculations
and the corresponding FEFF10 accuracy checks.

For reciprocal-space calculations, the KKR solver keeps all sites in the
lattice operator. It solves only the columns of the Green function needed
by POT or the absorber and accumulates them in the original k-point order.
A sweep over three or more energies can reuse the direct phases and
reciprocal harmonics at each k-point. The geometry cache has a 128 MiB
budget per mesh. Each energy keeps its own cutoff and Ewald factors.
The direct sum skips a tail only when every remaining addition would
round to the current double-precision value. The real-space backend
setting does not affect this calculation.

## Embedding architecture

The workspace separates computation from command-line concerns:

- `refeff-engine` owns the FEFF stages and scheduler and has no Clap
  dependency.
- `refeff` provides the typed embedding facade used by applications such as
  XrayTsubaki and depends directly on `refeff-engine`.
- `refeff-cli` contains argument parsing, completion generation, and the
  FEFF-compatible executable wrappers.

This keeps Clap and other frontend-only code out of embedded applications
while preserving the same computational pipeline for library and CLI callers.
CI checks this dependency boundary with `cargo tree`.

Embedded EXAFS consumers can also exclude the full/XANES scheduler:

```toml
refeff = { version = "0.6.0", default-features = false, features = ["exafs"] }
```

The `full` feature remains the default for compatibility. `sfconv` is additive
and optional in a reduced build. Known modules outside the selected feature
set return a typed feature-disabled error. For the current typed outputs,
cancellation support and remaining embedding work, see
[`docs/EMBEDDING_ROADMAP.md`](docs/EMBEDDING_ROADMAP.md).

### Fitting atomic positions

`refeff::exafs_gradient` proposes coordinates from unpolarized, single-scattering
EXAFS tables. One gradient step can move every unfixed atom. The search keeps
each atom within its displacement limit and stops early on a target loss or a
stalled fit. The file-based FEFF calculation is unchanged.

Run the [two-atom example](crates/refeff/examples/exafs_gradient.rs) with
`cargo run -p refeff --example exafs_gradient`. Its signal is synthetic.
For experimental data, use the same units, absorber weights and electronic
inputs for the tables and the full calculation. Always check the proposed
geometry with all required path orders and structural constraints before
keeping it. See [gradient fitting](docs/EXAFS_GRADIENT.md) for the equations,
assumptions and validation procedure.

For repeated calculations at fixed electronic inputs,
[`GenfmtOrdinaryPathEvaluator`](crates/refeff-core/src/genfmt/evaluator.rs)
prepares the spin-resolved scattering factors once. Each geometry still uses
its own leg lengths, rotations and transition matrices.

## WebAssembly

The CLI and Rust embedding facade support `wasm32-wasip1` with single-threaded
execution. The same binary runs in browsers through the included Web Worker
adapter, which supplies an in-memory filesystem and returns generated FEFF
files. Browser calculations can be cancelled with an `AbortSignal`.

```sh
rustup target add wasm32-wasip1
cargo build --release -p refeff-cli --bin refeff --bin feff --target wasm32-wasip1 --locked
node wasm/run-wasi.mjs target/wasm32-wasip1/release/refeff.wasm \
  run --input crates/refeff/tests/data/znse.inp --output target/wasm-znse
```

See [`wasm/README.md`](wasm/README.md) for browser integration, WASI runtime
setup, limitations, and the native/WASM spectrum parity checks.

## Module support

FEFF10's module pipeline is fully source-backed in the current inventory. The
scope audit tracks 22 production executables, 3 Rust extensions, 110 input-card
tokens, 44 stock workflows, and the 138-case HIGHZ range. Separately, the
module-status inventory has 22 entries: 21 workflow stages with source
handoffs plus `dym2feffinp`, a standalone converter that consumes a `.dym`
file directly rather than a pipeline handoff.

| Module | Role | Key outputs | Status |
|---|---|---|---|
| `pot` | Self-consistent muffin-tin potentials | `pot.bin`, `potNN.dat` | Supported |
| `atomic` | Free-atom potentials/wavefunctions | `apot.bin` | Supported |
| `xsph` | Phase shifts and cross sections | `phase.bin`, `xsect.dat` | Supported |
| `fms` | Full multiple scattering / Green's function | `gg.bin`, `fms.bin` | Supported |
| `paths` | Scattering path finder | `paths.dat` | Supported |
| `genfmt` | Path scattering-amplitude tables | `feff.bin`, `list.dat` | Supported |
| `ff2x` | Final spectrum assembly (EXAFS/XANES/DANES/FPRIME) | `xmu.dat`, `chi.dat` | Supported |
| `ldos` | Local density of states | `ldosNN.dat`, `rhocNN.dat` | Supported |
| `band` | Band structure / KKR | `bandstructure.dat`, `kmesh.dat` | Supported |
| `screen` | Core-hole screening / Hubbard-U response | `wscrn.dat` | Supported |
| `crpa` | Constrained-RPA Hubbard parameters | `crpa.dat` | Supported |
| `rhorrp` | Charge-density grid | `density.inp` outputs | Supported |
| `compton` | Compton profiles | `compton.dat` | Supported |
| `fullspectrum` | Optical constants across the full spectral range | `xmu.dat`, `opcons.dat`, `sumrules.dat` | Supported |
| `opcons` | Optical constants from elemental dielectric data | `opcons*.dat`, `loss.dat` | Supported |
| `dmdw` | Dynamical-matrix Debye-Waller factors | path/atom Debye-Waller tables | Supported |
| `dym2feffinp` | Dynamical-matrix to centered FEFF input conversion | `feff.inp`, centered `.dym` | Supported standalone executable |
| `eels` | Electron energy-loss spectroscopy | `eels.dat` | Supported |
| `eelsmdff` | EELS mixed dynamic form factor | `mdff.dat` | Supported |
| `rixs` | Resonant inelastic X-ray scattering | `rixsET.dat`, `herfd.dat` | Supported |
| `sfconv` | Many-body spectral-function convolution | `xmu.dat`, `chi.dat` (convolved) | Supported |
| `wpot` | Potential-file rendering | `potXX.dat` | Supported |

`rdinp` (input parsing, CIF/lattice expansion, and module `.inp` handoff
generation) sits ahead of this table and is always available; it is the
foundation every module above builds on.

The current compatibility inventory closes all 98 tracked rows. On the
standard `XANES/BN` example, a fresh eight-worker `auto` run on an Apple M4
had a worst column relative L2 error of **1.58 × 10⁻⁵ for XANES** and
**2.66 × 10⁻⁶ for LDOS** against FEFF10. The LDOS check covers all 101
energies at all three centers. Some individual values still differ by more
than one part per million. See the [per-file results and precision
criteria](docs/FRESH_PERFORMANCE.md#bn-accuracy-against-feff10).

The calculation preserves independent-center FMS indexing, the SCMT retry
state, the frozen `sqrt(rhoint)` plasmon value, the XSPH exchange selectors
and the original vectors for reversed-axis rotations. POT follows FEFF10's
contour rounding and retains its normalized radial solution through the
Norman sphere. LDOS applies its own continuation beyond the matching index.

Other closure work includes bundled OPCONS `epsdb` generation for Z=1 through
Z=99, external `bphl.dat` support for broadened Hedin-Lundqvist exchange, XSPH
`MULTIPOLES=3` and nonlocal/two-spin TDLDA paths, and FULLSPECTRUM final
`xmu.dat` and `CONTROL(6)` behavior. HIGHZ scope remains precise: data and
configuration cover Z=1 through Z=138, representative successful binding
energies have reference parity, and the upstream Z=119 failure remains typed.
The release gate does not claim production completion for the pinned report's
Z=118 failure or for Z=138.
Additional fixtures can still broaden numerical evidence without representing
an unported production branch.

For the live, generated version of this table (and the branch-level
compatibility backlog beneath it), run:

```sh
cargo run -p xtask -- port-status --detail
cargo run -p xtask -- compatibility-matrix --detail
```

Full details, including the module inventory, follow-up parity backlog, and
test cadence, are tracked in
[`docs/FEFF_RUST_PORT_PLAN.md`](docs/FEFF_RUST_PORT_PLAN.md). The porting
acceptance criteria are in [`docs/PORTING.md`](docs/PORTING.md). The historical
"Current Status" bullet log that used to live in this README is now in
[`docs/CHANGELOG.md`](docs/CHANGELOG.md).

## Reference outputs & release gates

The Rust implementation does not vendor FEFF10 outputs. When a golden test is
missing, generate it from the local Fortran reference (`--no-build` if
`feff10/bin/.../feff` is already built):

```sh
cargo run -p xtask -- generate-golden --ref-dir feff10 --example EXAFS/Cu --force
```

Audit which module gates and branch-level FEFF10 workflows still need work:

```sh
cargo run -p xtask -- port-status --detail                       # module inventory
cargo run -p xtask -- compatibility-matrix --open-only --detail  # branch-level backlog
```

Add `--fail-on-unported`, `--fail-on-guarded-branches`, or
`--fail-on-ignored-parity` (port-status) and `--fail-on-open` /
`--fail-on-missing-fixtures` (compatibility-matrix) to use either as a strict
CI gate; both accept `--json-out <path>` for machine-readable reports.

The composed release gate runs both, strictly:

```sh
cargo run --profile release -p xtask -- release-readiness --detail --open-only
```

This is the definitive release audit: it passes only when the module and
compatibility inventories are closed and every required local fixture is
present with valid provenance. Generate the pinned reference fixtures first;
missing fixture groups intentionally make the command fail.

CI builds the native parity reference and WASM binaries in parallel. A dependent
job downloads those binaries by immutable artifact ID from the same workflow run
and compares the native, WASI, and browser filesystem spectra. WASI facade and
Chromium worker tests remain part of the WASM job.

Native CI dev/test builds use `line-tables-only` debug information to reduce
compilation work while retaining file and line numbers in backtraces. Debug
assertions, overflow checks, local development defaults, and release profiles
are unchanged. Publishing uses matching dev/test settings to reuse dependencies.

CI caches Cargo dependencies and compiled dependency artifacts separately for
the native checks, native release build, WASM checks, and each feature
configuration. Successful `main` runs populate caches; pull requests restore
them. Cargo still checks and builds changed source, and every existing test runs
on a cache hit.

The crates.io publish workflow reuses the latest CI run for the **exact release
commit** on `main`, instead of repeating CI. That run must come from this
repository's `ci.yml`, triggered by a push or manual dispatch, and must have a
complete successful attempt containing every required job. If CI is pending or
failed, finish it or rerun all jobs before publishing. PR runs and results from
other commits do not qualify. To check eligibility without publishing:

```sh
python3 scripts/require-ci.py --repository Ameyanagi/refeff --commit "$(git rev-parse HEAD)"
```

Publishing still requires the exact-commit parity evidence, strict source audits,
package metadata checks, and Cargo's package verification. Native dependencies
are restored from the CI cache; the scientific reference outputs and parity
results are not part of that cache.

## Commit hooks

```sh
git config core.hooksPath .githooks
```

The pre-commit hook runs `cargo fmt --all --check`, `git diff --check
--cached`, `cargo check --workspace --all-targets --locked`, `cargo doc
--workspace --no-deps --locked`, and `cargo clippy --workspace --all-targets
--all-features --locked -- -D warnings`. Full numerical, reference-generation,
and parity test suites are run explicitly on local release hardware rather
than in commit hooks or GitHub Actions.

## Benchmarks

```sh
cargo bench -p refeff-io --bench rdinp        # parser, CIF import, rdinp, potXX.dat
cargo bench -p refeff-core --bench core_tables # core numerical tables
cargo bench -p refeff-linalg --bench linalg    # linear-algebra bridge/solvers
cargo run -p xtask -- bench-e2e --example EXAFS/Cu --iterations 5 [--reference]
```

`bench-e2e --reference` additionally times the FEFF10 `rdinp` reference binary
when it has been built. The `refeff-io` benchmark uses
`feff10/examples/EXAFS/Cu/feff.inp` when the reference tree is present and
falls back to a small embedded Cu input otherwise.

### Comparing individual modules

Build the timing driver on both revisions. Save the first executable before
building the second. The benchmark reads native handoffs in
`reference-work/golden` and runs every module in a fresh temporary directory.
If the older tree predates the driver, copy
[`time_module.rs`](crates/refeff-engine/examples/time_module.rs) into its
`crates/refeff-engine/examples` directory. For a tree with only the original
CPU solver, remove the `FmsBackend` import and replace the backend selection
and options construction with `let options = ExecutionOptions::default();`.
That driver will ignore the second command-line argument.

```sh
cargo build --release --locked -p refeff-engine --example time_module
cp target/release/examples/time_module target/time_module_before
# Switch to the updated sources and rebuild the example.
cargo build --release --locked -p refeff-engine --example time_module
python3 scripts/benchmark-modules.py --before target/time_module_before \
  --after target/release/examples/time_module --threads 4 --samples 3 \
  --backend dense --output target/module-comparison.json
```

Use `--modules pot fms ldos` to profile a subset. The driver alternates build
order, records module wall time and process CPU time, and fails on changed
output bytes or item counts. The report separates changes between builds
(`after_changes_sha256`) from variation within a build (`non_repeatable`).
The default `auto` can change low digits in a reduced solve. Even `dense`
includes the POT integration fixes, so comparing against an older release
can report changes in the potential. Check those against FEFF10.
On macOS, add `--instructions` to collect retired
CPU instructions with `/usr/bin/time -l`, including process startup. This
also adds the timing utility's overhead to process CPU time.
The benchmark covers the 24 registered engine modules,
including MKGTR and SELF. The standalone converter has its own CLI tests.
BAND and COMPTON use reduced grids. FULLSPECTRUM starts from a synthetic
2,000-point dielectric table. RIXS exercises map recovery and EELS-MDFF
uses the Cu polarization spectra. These comparisons detect changes from the
baseline build. Run the native parity checks separately to quantify agreement
with FEFF10.

### Comparing fresh calculations with FEFF10

See the [fresh calculation measurements and reproduction instructions](docs/FRESH_PERFORMANCE.md)
for per-input timings, numerical error and GPU usage. The report distinguishes
speedup over the previous Rust CLI from speedup over serial FEFF10.
To generate the modified BN and Cu examples, run
`python3 scripts/prepare-fresh-examples.py --output target/fresh-inputs`.

With the original sequential executables in `feff10/bin/Seq` and the GPU
build above, run the following command from the repository root.

```sh
python3 scripts/benchmark-fresh.py --binary target/release/refeff \
  --case BN=feff10/examples/XANES/BN/feff.inp \
  --case Cu=feff10/examples/XANES/Cu/feff.inp \
  --fortran-bin feff10/bin --backend auto dense gpu --threads 4 --rounds 3 \
  --output target/fresh.json
```

Omit `gpu` for a CPU-only build. Include `--baseline PATH` to time an earlier
Rust executable. For inputs that refer to a CIF or dynamical matrix, add
`--companion CASE=path/to/file` for each additional input. Use the case name
from `--case` and the filename referenced by the input. Each variant starts
with the same files in a new directory. Timing includes startup and publication.
The script rotates the order, records individual runs and stage timings,
and compares every numeric column of `xmu.dat`, `chi.dat`, `ldos??.dat` and
`eels.dat` against FEFF10. Data must be finite, have the same shape and meet
either relative L2 error ≤ 5 × 10⁻⁵ or absolute RMS error ≤ 5 × 10⁻⁸ per
column. EELS follows the repository's separate criteria. Energy loss must
agree to 0.011 eV. Intensities use the larger column norm for relative L2
and an absolute RMS floor of 10⁻²⁰. Off-diagonal entries also allow for
single-precision roundoff at the scale of the corresponding diagonal entries.
The benchmark checks `.feff.error` after each native executable. Some FEFF10
builds can write a newline into a `gg.bin` header, causing MKGTR to stop with
status zero. Use `--gg-retries 3` to allow up to three fresh restarts for
that specific read error. The report lists discarded attempts separately.
Numerical mismatches always stop the comparison.

### Repeating an unchanged calculation

Enable provenance validation on the first run and use the same command for
subsequent runs. Keep the build, input, output directory and thread count fixed.

```sh
REFEFF_CACHE=provenance refeff run -i feff.inp -o out --existing reuse --threads 4
```

A matching fingerprint lets the engine reuse completed stages after RDINP.
The default remains semantic validation. Measure cache hits separately from
fresh calculations. The POT SCF cache uses version 2 because the contour
constant and radial matching now follow FEFF10. The engine rechecks older
potentials against the current sources before reusing them. The record
includes the SCF solver policy, `reciprocal.inp` and the presence of a
`klist.in` override. If a managed potential cannot be refreshed, execution
stops before downstream stages can use the old potential. Imported FEFF
handoffs without a ReFEFF cache record can still be used on their own.

When validating an existing independent-center Hubbard calculation, the
engine rebuilds both magnetic LDOS passes from the current potential before
refreshing the spectrum. This covers a change in Hubbard parameters or an
interruption after POT. The engine recognizes its generated bundle by the
managed SCF record, the shared `gtr_m00.bin` and `gtr_off00.bin` traces
and a Hubbard potential or transformation. Ordinary and center-specific
trace imports keep their original precedence.

## License

Copyright interests held by ReFEFF contributors in the Rust port and other
original ReFEFF contributions are dual-licensed under
[`MIT OR Apache-2.0`](LICENSE), at your option. Because ReFEFF is a source-derived
port and modified form of FEFF10, FEFF10-derived material and redistribution of
the combined port must also comply with the FEFF10 notices, conditions,
disclaimer, and modified-distribution marking reproduced in `LICENSE`.
Additional provenance is recorded in [`NOTICE.md`](NOTICE.md).

## Running and embedding

```sh
refeff init -o feff.inp
refeff check -i feff.inp
refeff plan -i feff.inp -o out
refeff run -i feff.inp -o out --existing reuse --threads 2
refeff inspect out/xmu.dat
```

`check --syntax-only` accepts partial editor inputs. `--json` produces one
versioned success/error envelope; live progress goes to stderr. `refeff` and
`feff` share exit codes. `--threads 0` selects automatic sizing; malformed
`REFEFF_THREADS` is diagnosed. `--existing recompute` computes in staging and
**replaces the entire output tree**, including unrelated files. `--existing error`
rejects a non-empty destination.

`-C DIR module NAME` uses DIR for handoffs even when the input is elsewhere.
Without `-C` or module `--output`, handoffs live beside the input.

For applications, start with `refeff::prelude` and
[`examples/spectrum.rs`](crates/refeff/examples/spectrum.rs). `Runner` accepts a
progress sink, cancellation token and monotonic deadline. Cancellation is
cooperative. Each active native run has its own Rayon pool and passes the
worker count directly to faer. A runner keeps one idle pool for later calls
and clears the per-run state between calculations. Independent runs can overlap.
Choose thread counts that fit the available cores and give concurrent file
runs separate output directories.

`Runner::run_in_memory` keeps FEFF-format files and comparison scratch in a
private RAM workspace. Supply the root input and relative includes through
`MemoryRunRequest`. Select returned files with `ArtifactSelection`.
`MemoryRunResult::spectra` and `paths` expose typed results. Ordinary EXAFS
with `ArtifactSelection::None` can return typed final spectra without
formatting chi/xmu text. File callers can opt into RAM staging with
`Runner::with_memory_staging`. Both APIs support `Runner::with_fms_backend`.

To time five independent RAM workspaces on one eight-thread runner, use
the example below. Pass `typed` in place of `memory` to omit returned files.
The output argument is unused in both modes.

```sh
cargo run --release --locked -p refeff --example benchmark -- \
  feff10/examples/XANES/BN/feff.inp unused memory 8 5
```

For ordinary EXAFS fitting with fixed electronic and polarization inputs,
build a `refeff_io::GenfmtOrdinaryPathPlan` once. Call `path_setup` and
`transition_matrices` for each new geometry. The
[ordinary paths example](crates/refeff-io/examples/ordinary_paths.rs) runs
the path loop against the supplied Cu reference data.

```sh
cargo run --release --locked -p refeff-io --example ordinary_paths -- \
  reference-work/golden/EXAFS/Cu main 40
```

Use `main` for the main energy grid or `full` for every row in `phase.bin`.
The single-path and sequence prefix functions require full-size input arrays
and a prefix covering at least the active rows used to rank paths. They keep
FEFF's path order and normalization. They skip numerical evaluation of the
omitted rows, so errors confined to those rows may go undetected. The CLI
continues to evaluate the full grid when writing ordinary EXAFS files.

See [the improvement record](docs/IMPROVEMENTS_2026-09.md) for cache policy,
compatibility evidence, measurement commands and validation scope.
