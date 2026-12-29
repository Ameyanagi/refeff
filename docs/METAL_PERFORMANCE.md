# Metal performance on an Apple M4

On disordered BN at 7 Å, Metal reduced the median time for XANES and LDOS
from **29.30 s to 25.06 s** with eight CPU workers. It won all six pairs.
For the five smaller examples, `--fms-backend auto` with eight workers had
the lowest median in the initial comparison. The best choice depends on
the geometry, worker count and load on the machine.

## Five file-backed calculations

Times are median elapsed seconds in a fresh process. Each cell represents
12 runs. The CPU columns use the updated executable in automatic mode.
Diagnostics showed no GPU solves or GPU checks in those controls.
The Metal columns request `--fms-backend gpu`. The number in each heading
is the number of CPU workers, including in runs that used Metal.

| Calculation | CPU 1 | Old Metal 1 | Metal 1 | CPU 8 | Old Metal 8 | Metal 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cu EXAFS with SCF | 0.938 | 1.463 | 0.856 | 0.485 | 1.160 | 0.524 |
| Cu XANES | 0.626 | 0.782 | 0.639 | 0.357 | 0.602 | 0.409 |
| BN XANES | 0.680 | 0.871 | 0.678 | 0.303 | 0.568 | 0.328 |
| BN XANES with LDOS | 1.213 | 1.712 | 1.089 | 0.505 | 1.433 | 0.536 |
| Disordered BN XANES at 5 Å | 2.362 | 2.015 | 1.487 | 1.014 | 1.016 | 1.089 |

For ordered BN with LDOS at eight workers, the 2.68× speedup compares
the two Metal implementations. CPU alone finished in 0.505 s. The middle
half of CPU timings spanned 0.448–0.584 s and the corresponding Metal
range was 0.455–0.727 s. Metal won eight of the twelve individual pairs
despite its higher median. Small differences are sensitive to desktop
activity and scheduling. Disordered BN at 5 Å took longer with the
update at eight workers, and the two Metal timing ranges overlapped.

The largest change for ordered crystals is algorithmic. The CPU solves
smaller systems using symmetry, then Metal checks one energy per triplet
while the CPU solves and checks the others. These checks use the full
original equations. For ordered BN with LDOS, Metal checked 130 systems.
The median time inside the FMS stage fell from 242.5 to 38 ms and the LDOS
stage fell from 833 to 155 ms. Starting the device and submitting work
still have a cost.

For disordered BN at 5 Å the GPU directly solved 84 full systems with
eight CPU workers. With one worker, the GPU also handled smaller systems
in the potential calculation, bringing the total to 1,122. At one worker
CPU alone took 1.59 times as long as the updated Metal backend.

A follow-up under heavier desktop load tested two of the BN inputs in
24 more rounds at eight workers. All three settings ran in each round,
with each possible order used four times. The rankings changed.

| Calculation | Previous Metal (s) | Metal (s) | CPU (s) | Metal wins vs. CPU |
| --- | ---: | ---: | ---: | ---: |
| BN XANES with LDOS | 2.783 | 1.228 | 1.317 | 12/24 |
| Disordered BN XANES at 5 Å | 1.744 | 1.769 | 2.009 | 22/24 |

On ordered BN with LDOS the update beat the previous Metal build in
all 24 rounds. On disordered BN the two Metal versions had similar
medians. Neither example shows a consistent Metal advantage over CPU
alone across both measurement windows.

## Larger disordered clusters with LDOS

Each radius used six fresh in-memory runs per setting. With eight workers,
the previous GPU mode, updated GPU mode and updated CPU control ran in
all six possible orders. The one-worker pairs alternated order in a
separate series. The table compares settings with the same worker count.
The speedup is the CPU median divided by the updated Metal median.

| Radius | States | CPU workers | CPU (s) | Metal (s) | Speedup | Metal wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 Å | 1,431 | 1 | 10.883 | 7.091 | 1.53× | 6/6 |
| 6 Å | 1,431 | 8 | 6.803 | 6.673 | 1.02× | 4/6 |
| 7 Å | 2,475 | 1 | 37.791 | 28.338 | 1.33× | 6/6 |
| 7 Å | 2,475 | 8 | 29.301 | 25.057 | 1.17× | 6/6 |

For 7 Å, the previous explicit GPU mode took 29.13 s and ran zero GPU
solves. Its limit was 2,048 states. With eight workers the update
solved 387 systems on the GPU at each radius. Metal finished ahead of CPU
alone in all six 7 Å pairs. The interquartile ranges were 24.71–25.60 s
with Metal and 28.77–30.03 s on CPU alone. Omitting any one round gave
CPU-to-Metal ratios between 1.15× and 1.19×. The 6 Å difference was much
smaller and the ranges overlapped. With one worker, Metal also handled
1,038 smaller solves during the potential calculation.

At 7 Å with eight workers, cumulative user and system CPU time dropped
from 106.79 to 21.56 CPU-seconds. These totals add time across threads
and exclude device execution. The elapsed time saving was about 4.24 s
per run. The experiment did not measure power consumption.

Background file activity overlapped the last two one-worker rounds.
The fifth 7 Å pair took 160.77 s on the CPU and 49.45 s with Metal.
The sixth 6 Å pair took 43.57 s and 17.90 s, respectively. All timings
are included. As a check, using only the first four one-worker pairs
gives CPU-to-Metal ratios of 1.50× at 6 Å and 1.42× at 7 Å. The separate
measurement windows make comparisons between worker counts less reliable.

These calculations include LDOS and use in-memory staging, with final
files published on disk. The disordered 5 Å input above omits LDOS and
uses file-backed staging. The numbers do not define a general radius at
which Metal becomes faster.

## Accuracy against FEFF10

All 43 stock scattering workflows passed the repository's required
comparisons against the pinned FEFF10 results in three settings. These
were Metal with one and eight workers, and automatic mode with eight
workers. All 51 required files were byte-identical between the two Metal
worker counts **on those stock inputs**. The separate HIGHZ atomic test
was outside this study.

The disordered BN examples take different paths at one and eight CPU
workers. Their printed spectra differ slightly. Across the 5, 6 and 7 Å
cases, the largest relative L² difference between the two updated Metal
settings was 0.873 ppm or less, using the eight-worker columns as the
reference.

In the eight-worker stock suite, Metal ran on 21 workflows. It accepted
3,286 full solves and 2,157 verification products. The CPU repeated 16
full solves. A product for a reduced solve also counts as a symmetry
solve. An accepted GPU solve can include CPU residual correction.

The timed cases also passed full-grid numerical checks on all emitted
spectral columns, including all three BN LDOS files. Finite values and
matching shapes are required. Each column must have relative L² error
at most 5 × 10⁻⁵ or absolute RMS error at most 5 × 10⁻⁸. On stock BN, the
largest LDOS column error was 2.6602 ppm with the update and 2.8184 ppm
with the previous Metal build. A separate set of 14 inputs passed all
192 columns in 41 files. The largest relative L² difference was 16.716 ppm
in column 6 of `xmu.dat` for BN with a displaced nitrogen atom.

FEFF10's `gglu` and the Metal solve both use single-complex arithmetic.
The update keeps the existing precision of the other stages. Factorization
order can change low digits. Each accepted solution must satisfy both
[residual limits](../README.md) for every requested column, including
after any correction. A full CPU solve handles a failed check.

## Measurement conditions

- Apple M4 with four performance cores, six efficiency cores, 32 GiB of
  memory and macOS 27.0.1, 29 December 2026 in Japan. These are local
  measurements on a shared desktop. Other GPUs were not benchmarked.
- Both ReFEFF executables used Rust 1.95.0, the locked release profile
  and the `gpu` feature. The base was `6b553e8` and the update was
  `ce259c4`. The five file-backed examples used a serial FEFF10
  reference from `0a4fbd7`. A separate serial build supplied the saved
  spectra for larger BN clusters.
- Each timed process started with a fresh output directory and
  `REFEFF_CACHE=audit`. Launch, device setup, internal verification and
  file publication were timed. The comparisons to saved FEFF10 results
  happened after exit. OS and shader caches could be warm. OpenMP, BLAS
  and Accelerate were limited to one thread.
- The smaller inputs had a separate warm-up per setting. The six
  settings changed order between rounds so that each occupied every
  position twice. All completed timings were retained.
- Inputs were `feff10/examples/EXAFS/Cu_SCF`, `feff10/examples/XANES/Cu`
  and `feff10/examples/XANES/BN`. The two 5 Å XANES-only controls omit
  the `LDOS` card from the stock and disordered BN inputs. Both have
  87 atoms in the final scattering cluster. Displacement changes some
  SCF neighborhoods. The [input generator](../scripts/prepare-fresh-examples.py)
  keeps the displaced positions fixed across the radius sweep.

## Trying the backends

Build with the GPU feature and generate the larger inputs from a local
FEFF10 tree. Run both modes with the same worker count and inspect the
`fms_gpu` messages for device use, checks and retries. Use fresh output
paths for each repetition.

```sh
cargo build --release --locked -p refeff-cli --features gpu
python3 scripts/prepare-fresh-examples.py --output target/fresh-inputs
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for mode in auto gpu
do
  REFEFF_CACHE=audit target/release/refeff run \
    -i target/fresh-inputs/disordered-BN7/feff.inp \
    -o "target/metal-BN7-$mode" --existing error --threads 8 \
    --in-memory --fms-backend "$mode" --verbose
done
```

Omit `--in-memory` for file-backed execution. The
[fresh benchmark harness](../scripts/benchmark-fresh.py) can compare the
current `auto` and `gpu` backends in memory against serial FEFF10. Its
`--baseline` option runs an older CLI with file-backed defaults. To
compare two Metal builds, explicitly select `gpu` on both executables
and give both the same file mode, input and worker count.
