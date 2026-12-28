# Embedding roadmap

This roadmap turns the XrayTsubaki integration feedback into incremental work
that preserves FEFF numerical parity at each step.

## Completed foundation

- `refeff-engine` owns the numerical modules and pipeline scheduler.
- `refeff-cli` is a thin Clap frontend and FEFF-compatible executable layer.
- The typed `refeff` facade depends directly on `refeff-engine`.
- CI rejects any normal `refeff` dependency on `refeff-cli` or Clap.
- `default = ["full"]` preserves the complete scheduler, while
  `default-features = false, features = ["exafs"]` selects the RDINP,
  ATOMIC/POT, XSPH, PATH, GENFMT, and FF2X path pipeline. `sfconv` is
  additive, and unavailable modules return typed errors.

Moving the stages and scheduler together is important: private POT/atomic/FMS
handoff types stay inside one crate, so the extraction does not require a broad
new public API or a dependency cycle.

## Recommended implementation order

### 1. Typed EXAFS outputs and early artifact selection

The facade returns typed `MemoryRunResult::spectra` and optional `paths`.
It retains generated FF2X results where possible and decodes validated
files on cache hits or after SFCONV. `Runner::with_artifacts` selects
the files returned to the caller. With `ArtifactSelection::None`, ordinary
EXAFS can skip formatting the final spectra when no later stage needs them.

Future per-path results should distinguish the raw `feffNNNN.dat` scattering
table from the damped per-path chi contribution. Retain the numerical path
identity, geometry, criterion and whether the path was included in the sum.
Filename parsing is not a safe identity mechanism because FEFF's four-digit
suffix truncates larger indices.

Apply selection earlier to other products when no consumer needs the
formatted bytes. Keep generated and validated outputs distinct from
unrelated artifacts supplied in the request.

### 2. Extend feature gating beyond EXAFS

The real EXAFS-only scheduler and module gates are complete. Keep
`default = ["full"]` for compatibility and add a future XANES feature only
after deriving its complete FMS/MKGTR/LDOS prerequisites. Measure both clean
compile time and a minimal embedding binary for every feature combination.

Feature validation must cover:

- EXAFS with and without SFCONV (implemented);
- XANES/FMS as an additive pipeline, not only the `fms` and `mkgtr` stages;
- unsupported module requests returning a typed error (implemented);
- `--all-features`, `--no-default-features`, and default builds (EXAFS
  coverage implemented);
- unchanged default/full numerical output (ZnSe path parity covered).

The exact dependency graph should be derived from scheduler prerequisites.
The initially suggested feature list is directionally correct but incomplete
if interpreted as independently runnable stages.

### 3. Cancellation, deadlines, and scoped execution

`Runner` accepts a cancellation token and an absolute deadline. The scheduler
and numerical loops check for interruption, including at POT SCF iterations
and FMS energies. Future checkpoints should cover long uninterrupted work
such as outer RIXS rows.

Cancellation must be a typed facade error and must never be converted into an
"unsupported source" cache miss. Recompute mode must keep its current atomic
publication property when cancelled.

Runner workers pass explicit parallelism to faer's matrix multiplication,
LU and eigenvalue kernels. Concurrent calls can use different worker counts.
The legacy process-wide settings still apply to unscoped library callers.

### 4. Memory-native execution

`Runner::run_in_memory` uses a private RAM workspace shared with the
calculation's Rayon workers. Fresh file runs can opt into the same transport
with `Runner::with_memory_staging`. APOT, POT, PHASE and GG readers reuse
decoded models while their formatted bytes match. Keeping these bytes
preserves FEFF round trips. The remaining work is to pass more typed data
directly between stages while retaining the file-backed compatibility tests.

### 5. Prepared calculations and instrumentation

Add a typed `PreparedCalculation` only after stage inputs have stable typed
identities. Cache keys must include every physics-affecting input, engine
version, enabled features, and numerical policy. Report cache-hit reasons,
thread counts, cancellation/deadline state, and optional tracing spans.

## Release discipline

Every phase keeps the current public wrapper as a compatibility path. A change
is ready only after:

- default/full workspace checks, tests, docs, and Clippy pass;
- dependency and feature-combination checks pass;
- representative EXAFS and XANES outputs remain within registered FEFF parity
  tolerances;
- release-build performance is measured separately for cold generation and
  warm/cache-reuse paths.
