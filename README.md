# Cache-capacity model vs. empirically optimal tile size (blocked matmul)

This project tests how accurately `b_pred = floor(sqrt(C / (3*8)))`, computed
from a measured cache capacity `C`, predicts the empirically best square tile
size for single-threaded, double-precision blocked matrix multiplication on one
CPU. It also measures the GFLOPS penalty of using `b_pred` instead of the
measured optimum across several matrix sizes. All code is hand-written C (no
BLAS); `analysis/analyze.py` turns the measured CSVs into tables and figures.

Course: Architecture of Computers, Student Research Challenge 2026/27.
Rules: `REQUIREMENTS.md` (binding) and the course handbook (wins on conflicts).

Measured data from the reported run are in `data/`, with generated tables and
figures in `tables/` and `figures/`. The environment used for the reported run is recorded below.

## Hardware requirements

- CPU model: Intel(R) Core(TM) 5 210H
- Memory: 7.6Gi total (`free -h` output below; at least 1 GB free is needed: N=2048 needs about 100 MB, the cache benchmark up to 256 MiB)
  ```
                 total        used        free      shared  buff/cache   available
  Mem:           7.6Gi       538Mi       7.0Gi       4.1Mi       295Mi       7.1Gi
  ```
- OS: Linux 6.18.58.1-microsoft-standard-WSL2 (WSL2, x86_64)
- Linux (or WSL2) strongly recommended: core pinning uses `sched_setaffinity`,
  and the CPU model is read from `/proc/cpuinfo`. On other systems the programs
  still build with a POSIX toolchain but print a warning that the run is NOT
  pinned; record that as a limitation. Run on an otherwise idle machine, on
  mains power, with a fixed CPU frequency policy if you can.

## Dependencies (record the versions you actually used)

- C compiler (gcc or clang): gcc 15.2.0
- Python 3: 3.14.4
- matplotlib (analysis only): 3.10.7+dfsg1
- Everything else in the analysis uses the Python standard library.

## Build (copy-pasteable)

`run_benchmarks.sh` builds with the same flags for both programs. To build by
hand with the default flags:

```bash
mkdir -p build
gcc -O2 -march=native -DBUILD_FLAGS='"-O2 -march=native"' -o build/cache_bench src/cache_bench.c
gcc -O2 -march=native -DBUILD_FLAGS='"-O2 -march=native"' -o build/matmul_blocked src/matmul_blocked.c -lm
```

The flags `-O2 -march=native` are the project default (variable `CFLAGS` in
`src/run_benchmarks.sh`). The flags actually used are written into every row of
`data/matmul_results.csv` (column `compiler_flags`); report those.

## Run order

1. Check the cache line size and pick a core:
   64 bytes (the default, so no `LINE` override was needed)
   core 0 (the script default for `CORE`)
2. Optionally set the frequency governor (Linux, needs root) and note it:
   not available (WSL2)
3. Run the whole pipeline (`cache_bench` -> `matmul_blocked`):
   ```bash
   CORE=<index> bash src/run_benchmarks.sh
   ```
   It refuses to append to non-empty CSVs (set `FORCE=1` only if you accept
   duplicates; `analyze.py` rejects duplicate configurations).
4. Record the environment. `data/environment_snapshot.txt` (written by the
   script) contains `lscpu`, governor and hugepage output for the run.
5. Analyse:
   ```bash
   python3 analysis/analyze.py
   # optional: also compute b_pred from documented cache sizes (user-supplied)
   python3 analysis/analyze.py --spec L1=<bytes> L2=<bytes> L3=<bytes>
   ```
   If a CSV is empty or contains unresolved placeholder text, the script exits
   with status 2 and writes nothing.

Manual single run (example syntax only):
`build/matmul_blocked --n <N> --tile <B> --reps <R> --core <K> --raw data/matmul_raw.csv --no-header >> data/matmul_results.csv`
(`--tile 0` runs the naive kernel).

## Fixed random seed and matrix generation

- Seed: 42 (`SEED` in `run_benchmarks.sh`, `--seed` in the programs).
- Generator: SplitMix64, implemented in the source (platform independent).
- Distribution: uniform in [0, 1), `(x >> 11) * 2^-53`.
- One stream per run: matrix A is filled first (row-major), then B. C starts at zero.
- Correctness check: before timing, blocked vs naive on N = 100 (max abs
  difference and checksum, relative tolerance 1e-9); the run aborts on failure.

## Design summary

- Tiles: 8, 16, 32, 48, 64, 96, 128, 192, 256. Matrix sizes N: 256, 512, 1024, 2048.
- 1 untimed warm-up + 5 timed repetitions per configuration (`REPS_MATMUL`); median reported,
  every repetition kept in `data/matmul_raw.csv`.
- Cache latency: pointer chasing over a random single cycle of cache-line-sized
  nodes, working sets from 4 KiB to 256 MiB (steps of 1.5x and 2x).
- Controls: one pinned core, warm-up, identical flags, fixed seed, fixed run order
  (N ascending, tile ascending).

## Expected output files

- `data/cache_results.csv`, `data/matmul_results.csv`, `data/matmul_raw.csv` (raw, by the C programs)
- `data/environment_snapshot.txt` (by `run_benchmarks.sh`)
- `tables/cache_levels.md`, `matmul_all.md`, `matmul_best.md`, `prediction_error.md`, `summary.md`
- `figures/cache_latency.png`, `gflops_vs_tile.png`, `penalty.png`

## Limitations

- One CPU, one OS, one compiler configuration; results do not transfer.
- `b_pred` is usually not a tested tile; the penalty uses the nearest tested tile.
- Cache capacities are lower-bound estimates from a coarse latency curve and a
  heuristic; the random chase also mixes in TLB, prefetch and hugepage effects.
- Fixed run order does not randomise thermal drift or frequency scaling effects.
- `b_best` is the maximum of noisy medians (selection bias); near-ties are listed, not tested.
- Kernel has no packing, explicit SIMD, or register blocking; results describe this kernel only.

## Reproducibility package

https://github.com/TimGirilovich/cache-capacity-tile-prediction.git
