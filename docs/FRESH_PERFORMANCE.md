# Fresh XANES, LDOS and EXAFS calculations

The measurements below predate the batched symmetry checks and larger
Metal solves. See [Metal performance](METAL_PERFORMANCE.md) for a separate
comparison of the original and updated GPU paths on the same inputs.

The standard BN example took **0.479 s** from a fresh start. This was **11.14× faster** than the previous optimized Rust CLI and **64.03× faster** than serial FEFF10 on the same Apple M4. A 100× speedup over that Rust baseline would require 53.4 ms. The standard BN run fell short of that speedup.

## Five-round measurements

All times are medians of complete runs in new workspaces. Lower times are better. The last two columns divide the respective baseline by the current `auto` time.

| Input | FEFF10 (s) | Previous Rust (s) | Auto (s) | vs. Rust | vs. FEFF10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BN XANES | 30.679 | 5.339 | 0.479 | 11.14× | 64.03× |
| Cu XANES | 5.280 | 1.990 | 0.411 | 4.84× | 12.85× |
| GeCl₄ XANES | 1.430 | 0.504 | 0.226 | 2.23× | 6.32× |
| Cu EXAFS | 0.788 | 0.262 | 0.123 | 2.14× | 6.43× |
| ZnSe EXAFS | 1.031 | 0.254 | 0.177 | 1.44× | 5.83× |

The previous Rust CLI was an optimized working build that already included an earlier BN fix. It passed the numerical checks with a worst BN LDOS column error of 9.74 ppm. Its executable SHA-256 was `b87aed35999cd2dc302a1acbb4a1d65fe4496a42ef844953e158684697cfe94a`. The build came from an uncommitted working tree. The reproducible PR base at `b34fc71` failed the LDOS checks and appears only in the accuracy comparison below.

| Input | Dense (s) | Auto (s) | GPU (s) | Worst auto column (ppm) |
| --- | ---: | ---: | ---: | ---: |
| BN XANES | 3.487 | 0.479 | 1.417 | 15.82 |
| Cu XANES | 0.810 | 0.411 | 0.613 | 5.69 |
| GeCl₄ XANES | 0.237 | 0.226 | 0.246 | 1.35 |
| Cu EXAFS | 0.128 | 0.123 | 0.144 | 2.68 |
| ZnSe EXAFS | 0.185 | 0.177 | 0.199 | 6.23 |

In this build `dense` uses full CPU LU. The default `auto` uses symmetry or angular reduction where applicable, with a full CPU fallback if verification fails. `gpu` also batches eligible solves on Metal. These columns include initialization, verification, transfers and fallback. The [README](../README.md#fresh-xanes-and-ldos-runs) describes solver selection and residual limits. Vulkan was not tested.

| BN stage | Previous (ms) | Auto (ms) |
| --- | ---: | ---: |
| ATOMIC | 58 | 17 |
| POT | 1860 | 272 |
| LDOS | 2803 | 113 |
| XSPH | 6 | 19 |
| FMS | 686 | 30 |

The stage medians use millisecond-resolution timers and exclude some setup and publication. They need not sum to the end-to-end median. The previous and current implementations divide some work differently between stages.

## BN accuracy against FEFF10

A fresh run of the standard BN example reduced the worst LDOS column error from **221.67 to 2.66 ppm** (0.000266%). The largest absolute difference in any LDOS value was 1.5e-06. Each case below kept the native 101 energies and all three angular channels at each of the three centers.

The table reports the largest relative L2 error among the columns of each file, in parts per million. The reference is a separate serial FEFF10 calculation for the same input. The first two rows use identical, unmodified inputs. The other rows vary the radius or geometry. All runs used eight Rust workers. The current build used `auto` in a fresh in-memory workspace.

| Fresh run | LDOS 00 (ppm) | LDOS 01 (ppm) | LDOS 02 (ppm) | XANES (ppm) |
| --- | ---: | ---: | ---: | ---: |
| Git base `b34fc71` | 195.21 | 221.67 | 142.61 | 19.48 |
| BN 5 Å | 2.66 | 2.18 | 1.41 | 15.82 |
| BN 7 Å | 4.50 | 3.32 | 3.61 | 14.77 |
| BN 8 Å | 4.50 | 6.63 | 5.30 | 14.97 |
| BN 8.5 Å | 6.62 | 7.63 | 3.62 | 14.96 |
| BN 9 Å | 5.96 | 7.40 | 6.19 | 15.21 |
| BN 5 Å, one N displaced | 2.80 | 2.68 | 1.62 | 16.72 |
| BN 5 Å, 2% strain along x | 3.59 | 3.24 | 2.91 | 14.37 |
| Disordered BN 6 Å | 2.55 | 3.21 | 2.01 | 13.94 |
| Disordered BN 7 Å | 3.87 | 3.49 | 3.53 | 14.23 |

Each spectral file must exist, match the reference shape and contain only finite numbers. Each column must have relative L2 error ≤ 5 × 10⁻⁵ or absolute RMS error ≤ 5 × 10⁻⁸. All three LDOS files from the Git base failed. All current rows passed. These are the spectral checks used by `scripts/benchmark-fresh.py`. The repository's standard BN gate requires `xmu.dat`. Its separate generic per-number comparison still flags all three LDOS files. For standard BN the worst individual relative difference was 9.85 ppm against a 1 ppm diagnostic with an absolute floor of 10⁻¹². The spectra agree within the column tolerances and differ in some low digits.

A separate WASI build passed the fresh standard BN XANES and LDOS checks. Its worst LDOS column error was 2.88 ppm.

### Where the difference came from

The LDOS calculation now uses the radial and scattering momenta in their respective parts of the calculation and preserves FEFF's independent centers. In POT, the imaginary offset in `POT/grids.f90` uses a default-real literal before promotion. The new code matches that conversion. `POT/rholie.f90` keeps the normalized radial solution through the Norman sphere, while `LDOS/rhol.f90` uses an analytic continuation beyond the matching index. Applying the latter rule in POT changed the potential itself.

To isolate the remaining rounding error, each program recomputed LDOS using the other program’s `pot.bin`. Against native LDOS with a native potential, native LDOS with the Rust potential differed by 2.50 ppm. Rust LDOS with the native potential differed by 2.75 ppm. The two effects interact, so these figures do not add up to the fresh result.

FEFF10's real-space LU uses `cgetrf` and `cgetrs` in `FMS/gglu.f90`. Both the CPU and GPU implementations retain single-complex arithmetic there. Double-precision stages retain their existing precision. Reordering operations can change the last digits. No energy point or angular channel was removed.

## Workflow checks

The CPU build passed all 44 stock workflows. The HIGHZ workflow checked
136 binding energies and the two expected native convergence failures at
Z = 118 and 119. The largest relative error among those 136 energies was
1.27 × 10⁻⁷.

The Metal-enabled build also ran each of the other 43 workflows in a fresh
in-memory workspace. Both `auto` and `gpu` passed all 51 required file
comparisons against the pinned reference fixtures. Automatic mode accepted
58,460 symmetry-reduced systems and retried four with full CPU LU. Explicit
GPU mode accepted 9,692 GPU solves across 21 workflows and retried 40
systems on the CPU. These counts include calculations at multiple energies
and SCF iterations. They are separate from the five-round timings above.

## Measurement conditions

* Apple M4, four performance and six efficiency cores, 32 GB RAM, macOS 27.0.1, Rust 1.95.0, release profile and eight Rust workers.
* The timed executable used the implementation in `1862bbd`, before the release version bump. Its SHA-256 was `b8908091819aff06abdedcc1847004daaf70eb29935d1973bc0bd8917728b679`. The machine also ran ordinary desktop applications. The medians describe this machine and workload.
* The baseline used disk and the current build used `--in-memory`. The harness rotated execution order, disabled fast cache hits with `REFEFF_CACHE=audit` and included process startup plus final publication. It checked the output after each run. Input copying and numerical comparisons were outside the timer.
* The original FEFF10 serial executables at source revision `0a4fbd7` provided independent reference spectra. All 125 complete runs of the five stock cases passed the spectral comparison. In two GeCl₄ runs, serial FEFF10 stopped on an unreadable `gg.bin` header in MKGTR. The harness excluded both incomplete attempts and restarted each in a fresh directory.
* All 4,027 GPU-enabled release tests passed. The WASI library and execution tests passed all 20 cases. The additional BN geometry checks above used archived FEFF10 output for each input and are excluded from the five-round timing table.

All 1,431 WASI core tests passed. Two synthetic Dirac tests previously failed on WASI, including on `b34fc71`. A one-unit change in the last place of a source value changed the matching trajectory. Replaying identical input arrays produced identical orbitals on macOS and WASI. The test fixture now uses the same sine and cosine implementation on both platforms. The solver, reference values and tolerances are unchanged.

## Reproduce the comparison

Place the FEFF10 reference tree at `feff10/` with its launcher at `feff10/bin/feff` and its serial programs in `feff10/bin/Seq/`. To time a saved older Rust executable as well, add `--baseline /path/to/previous/refeff`. Omit the GPU backend and GPU build feature on CPU-only machines.

```sh
cargo build --release --locked -p refeff-cli --bin refeff --features gpu
python3 scripts/benchmark-fresh.py --binary target/release/refeff \
  --fortran-bin feff10/bin --threads 8 --rounds 5 --gg-retries 3 \
  --case BN=feff10/examples/XANES/BN/feff.inp \
  --case XCu=feff10/examples/XANES/Cu/feff.inp \
  --case GeCl4=feff10/examples/XANES/GeCl_4/feff.inp \
  --case Cu=feff10/examples/EXAFS/Cu/feff.inp \
  --case ZnSe=crates/refeff/tests/data/znse.inp \
  --backend auto dense gpu --output target/fresh.json
```

The input generator reproduces the extended BN and Cu examples. Each enlarged calculation can take a long time in the serial reference.

```sh
python3 scripts/prepare-fresh-examples.py --output target/fresh-inputs
python3 scripts/benchmark-fresh.py --binary target/release/refeff \
  --fortran-bin feff10/bin --threads 8 --rounds 1 --gg-retries 3 \
  --case BN7=target/fresh-inputs/BN7/feff.inp \
  --case disordered-BN6=target/fresh-inputs/disordered-BN6/feff.inp \
  --backend auto --output target/fresh-extended.json
```
