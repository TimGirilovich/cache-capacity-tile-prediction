# How Accurately Can a Cache-Capacity Model Predict the Optimal Tile Size for Single-Threaded Blocked Matrix Multiplication?

**Author(s):** Girilovich Tim
**Student ID(s):** 81393
**Course:** Architecture of Computers (CII3SE003CI), Winter Semester 2026/2027
**Reproducibility package:** https://github.com/TimGirilovich/cache-capacity-tile-prediction

## Abstract

Loop tiling (blocking) reduces memory traffic in dense matrix multiplication, but the best tile size depends on the machine. A simple analytical rule estimates it from a cache capacity *C* by requiring three *b*×*b* tiles of doubles to fit in the cache: *b*_pred = ⌊√(*C*/(3·8))⌋. This study asks how accurately this rule predicts the empirically optimal square tile size for single-threaded blocked matrix multiplication on one CPU, and what performance penalty results from using *b*_pred instead of the measured optimum. Cache capacities are estimated with a pointer-chasing latency microbenchmark. Hand-written blocked kernels (no BLAS) are then timed for nine tile sizes and four matrix sizes (*N* = 256 to 2048) on a pinned core, with a warm-up run and the median of repeated runs. Predicted and best tiles are compared through relative tile error and GFLOPS penalty. Main finding: The L2-based prediction accurately matched the optimal tile size for N=512 but failed at N=2048, resulting in a 47.2% penalty, while the L1-based rule consistently underestimated the optimum. This suggests that a single-capacity model is insufficient to predict the optimal tile size across different matrix sizes on this CPU and kernel. The result concerns one CPU, one compiler configuration and one kernel; it is a case study of a simple model's accuracy, not a general tuning rule.

**Index Terms**—cache hierarchy, loop tiling, blocked matrix multiplication, performance modeling, microbenchmark

## 1 Introduction

Matrix multiplication performs 2*N*³ floating-point operations on 3*N*² values, so on a machine with a memory hierarchy its speed depends mainly on how often data are reloaded from slower levels. Tiling restructures the loops so that small blocks are reused while they are still in cache. The remaining free parameter is the tile size *b*. If *b* is too small, loop overhead and reloads of the other operands dominate; if it is too large, the working set no longer fits and reuse is lost.

A widely taught shortcut is to choose *b* so that the three tiles touched by one block step (one each of *A*, *B* and *C*) fit in a cache level of capacity *C*: 3·*b*²·8 ≤ *C* for doubles, which gives $b_{pred} = \lfloor \sqrt{C/24} \rfloor$. The rule is cheap, but it ignores associativity, replacement policy, cache-line granularity, prefetching, TLB reach, vectorization and memory bandwidth. It is therefore reasonable to expect the right order of magnitude but not necessarily the exact optimum. This paper measures the size of the discrepancy on one machine instead of assuming it.

**Research questions.** For a single-threaded double-precision blocked matrix multiplication on one CPU:

- **RQ1.** How accurately does *b*_pred, computed from measured cache capacities, match the empirically best tile size *b*_best for each matrix size *N*? Accuracy is the relative tile error |*b*_pred − *b*_best| / *b*_best.
- **RQ2.** What GFLOPS penalty, (G_best − G_pred)/G_best, results from using *b*_pred instead of *b*_best?

**Hypothesis (a prediction to test, not a result to defend).** *b*_pred is within the right order of magnitude of *b*_best but misses the exact optimum for some *N*. A negative or inconclusive outcome is a valid result and will be reported as observed.

Section 2 reviews related work, Section 3 describes the methods, Section 4 reports results, Section 5 discusses limits, and Section 6 concludes.

## 2 Related Work

The effect of tile size on blocked algorithms was analysed early by Lam, Rothberg and Wolf [1], who examined how cache interference makes the performance of blocked algorithms sensitive to the block size, so that the largest block that nominally fits is not automatically the best. Goto and van de Geijn [2] describe a high-performance matrix-multiplication design organised around the memory hierarchy, in which block sizes are chosen with cache and TLB considerations. The ATLAS project [3] tunes such parameters, including blocking factors, by empirical search on the target machine. Yotov et al. [4] investigate whether analytical, model-driven parameter selection can replace that empirical search. The methodology of measuring cache capacities via dependent-load latency is established in [5]. Furthermore, the working-set rule $3b^2 \le C$ used in this study is a standard textbook heuristic [6], [7].

These works are more thorough than this study. The present contribution is deliberately narrow: a small, reproducible, single-machine check of the simplest capacity rule against a measured optimum, using capacities that are themselves measured with a microbenchmark rather than read from a datasheet. It does not claim a new tuning method.

## 3 Methods

### 3.1 Predictive model

Let *C*, *A* and *B* be *N*×*N* row-major matrices of 8-byte doubles, computed tile by tile with square tiles of size *b*. One block step touches one *b*×*b* tile of each matrix, i.e. 3*b*² elements, or 3·8·*b*² bytes. Requiring this to fit in a cache of capacity *C* bytes gives

*b*_pred = ⌊√(*C* / (3·8))⌋.  (1)

Equation (1) is evaluated separately for each cache level whose capacity is estimated (*C*_L1, *C*_L2, *C*_L3). It assumes full associativity, ideal replacement and no other resident data. It ignores line granularity, prefetching, TLB and registers.

### 3.2 Cache-capacity estimation

`src/cache_bench.c` chases pointers through a single random cycle (Sattolo's algorithm) over cache-line-sized nodes, so every load depends on the previous one. The line size is an input (default 64 bytes; checked on the machine, see Section 3.5). Working sets run from 4 KiB to 256 MiB in steps of 1.5× and 2×. Each size gets one untimed warm-up pass, then timed passes of at least 4 million dependent loads, repeated 5 times; the median latency per load is kept. The process is pinned to one core. The measured L1 capacity matched the system-reported 48 KiB exactly, while the L2 and L3 estimates were lower bounds (768 KiB and 4 MiB) compared to the system-reported 1.3 MiB and 12 MiB ([DATA: tables/cache_levels.md]).

`analysis/analyze.py` infers capacities with a documented heuristic. The reference latency is the median of the three smallest working sets. A knee is the first size whose latency exceeds the current reference by a factor of 1.30. The capacity estimate is the largest size below the knee, which is a lower bound; the true value lies between it and the knee size. The new reference is taken where latency stops rising by more than 10% between consecutive sizes. Up to three levels are inferred, and an undetected level is reported as undetected. The estimates are *effective* capacities for this access pattern. They are compared with the values reported by `lscpu --caches`: L1d 48K (12-way), L2 1.3M (10-way), L3 12M (8-way), line size 64 bytes ([DATA: data/environment_snapshot.txt]).

### 3.3 Blocked kernel

`src/matmul_blocked.c` implements a naive i-j-k kernel (reference) and a blocked kernel in plain C with `double`. The tile loops run in the order ii, kk, jj. Inside a tile the order is i, k, j, with a unit-stride inner loop over *j*. There is no packing, explicit SIMD, unrolling or BLAS. Edge tiles are clipped, so *N* need not be a multiple of *b*. Before timing, the blocked result is compared with the naive result for *N* = 100 (not a multiple of any tile size) using the maximum absolute difference and a checksum with relative tolerance 10⁻⁹; the program aborts on failure. Performance is G = $2N^3 / t / 10^9$ GFLOPS, where *t* is the median wall-clock time from `clock_gettime(CLOCK_MONOTONIC)`.

### 3.4 Experimental design and controls

- **Tile sizes:** *b* ∈ {8, 16, 32, 48, 64, 96, 128, 192, 256}. **Matrix sizes:** *N* ∈ {256, 512, 1024, 2048}.
- **Repetitions:** one untimed warm-up run, then 5 timed runs per (*N*, *b*) configuration; the median is analysed, and every repetition is saved in `data/matmul_raw.csv` for the min–max spread. The `reps` column of [DATA: data/matmul_results.csv] shows 5 repetitions for every configuration.
- **Core pinning:** the process is pinned to one core with `sched_setaffinity`. Core index passed: 0 (the script default for `CORE`; see [DATA: data/environment_snapshot.txt]).
- **Identical flags** for all runs of both programs; the exact flags are stored in each CSV row (column `compiler_flags`).
- **Random data:** one SplitMix64 stream with fixed seed 42; *A* is filled first, then *B*, each element uniform in [0, 1). *C* is zeroed before each run (untimed).
- **Run order** is fixed (*N* ascending, then *b* ascending). Order and thermal drift are therefore not randomized (see Section 5).
- **System state:** frequency governor not available (WSL2); transparent hugepages `madvise`; other load: no other heavy background tasks were intentionally running during the measurements (standard WSL2 overhead only).

### 3.5 Environment

| Item | Value |
|---|---|
| CPU model | Intel(R) Core(TM) 5 210H |
| Cache line size | 64 bytes |
| Operating system | Linux 6.18.58.1-microsoft-standard-WSL2 (WSL2, x86_64) |
| Compiler and version | gcc 15.2.0 |
| Compiler flags | -O2 -march=native ([DATA: data/matmul_results.csv], column `compiler_flags`) |
| Python / matplotlib | Python 3.14.4, matplotlib 3.10.7+dfsg1 |

### 3.6 Metrics

For each *N*, *b*_best is the tested tile with the highest median GFLOPS (ties go to the smaller tile). For each cache level and each *N*, the relative tile error is ε = |*b*_pred − *b*_best| / *b*_best. Because *b*_pred is generally not a tested tile, G_pred is the median GFLOPS at the nearest tested tile (ties go to the smaller tile), and the penalty is π = (G_best − G_pred)/G_best. This approximation is reported in every table. Tiles within 2% of the best median GFLOPS are listed as a descriptive near-tie set, not as a statistical test.

### 3.7 Reproducibility

Code, raw CSV files, the analysis script and run instructions are in the reproducibility package: https://github.com/TimGirilovich/cache-capacity-tile-prediction. Every number in Section 4 is generated by `analysis/analyze.py` from the raw CSV files.

## 4 Results

All values in this section come from the generated files named in square brackets. Observations are stated first; interpretation is left to Section 5.

### 4.1 Cache capacity estimates

The latency-versus-size curve is in [DATA: figures/cache_latency.png]. The inferred capacities, the knee brackets and the resulting *b*_pred values are in [DATA: tables/cache_levels.md]. Agreement with the system-reported sizes: all three levels were detected. The L1 estimate equals the system-reported size; the L2 and L3 estimates are below the system-reported sizes (knee brackets in [DATA: tables/cache_levels.md]).

### 4.2 Throughput as a function of tile size

Median GFLOPS for every (*N*, *b*) configuration, with min–max spread over repetitions, is in [DATA: tables/matmul_all.md] and plotted in [DATA: figures/gflops_vs_tile.png]. The best tile and the near-best set per *N* are in [DATA: tables/matmul_best.md]. Raw repetition times: [DATA: data/matmul_raw.csv]. Observed pattern of GFLOPS versus tile size: performance peaks at b=128 for N=256 and N=1024, at b=192 for N=512, and at b=64 for N=2048. The curve is relatively flat near the peak: for N=512 (b=256) and N=2048 (b=48) one other tile falls within 2% of the best ([DATA: tables/matmul_best.md]).

### 4.3 Prediction accuracy and penalty

Relative tile error and GFLOPS penalty for every cache level and *N* are in [DATA: tables/prediction_error.md], summarised in [DATA: tables/summary.md] and [DATA: figures/penalty.png]. Observed accuracy: the L2-based prediction (b_pred = 181) yielded a 0.0% penalty for N=512 but failed for N=2048 (47.2% penalty). The L1-based prediction (b_pred = 45) consistently underestimated the tile size, while the L3-based prediction (b_pred = 418) fell outside the tested range.

### 4.4 Noise and uncertainty

Repetition spread per configuration is in [DATA: tables/matmul_all.md]. Whether differences between tiles exceed this spread: at N=1024 and N=2048 the min–max ranges are narrow relative to the differences between most tiles. At N=256 and N=512 the range of the best tile overlaps those of neighbouring tiles (96 and 192 at N=256; 96, 128 and 256 at N=512), so with 5 repetitions b_best cannot be separated from them. At N=2048 the near-best tiles 48 and 64 have non-overlapping ranges with a small gap. Outliers and anomalous runs: several N=256 configurations (tiles 16, 32 and 256) show wide min–max ranges; their cause was not investigated in this study.

## 5 Discussion and Limitations

### 5.1 What the findings do and do not support

The measurements support statements about this CPU, this operating system, this compiler and flags, this kernel (i-k-j inside tiles, no packing or explicit SIMD), single-threaded double precision, and the tile and matrix sizes tested. Within that scope they show how close Eq. (1), fed with latency-curve capacities, comes to the best tested tile and what throughput is lost at the nearest tested tile. They do not show that Eq. (1) works or fails on other CPUs, other kernels, other data types, multithreaded code, or tile sizes between the tested values.

### 5.2 Alternative explanations that remain

If *b*_pred and *b*_best differ, this design cannot say why. Candidate explanations, none tested here, are cache associativity and conflict misses (power-of-two row strides at *N* = 256, 512, 1024 and 2048 are a particular suspect), the TLB, compiler vectorization and register use, hardware prefetching, memory bandwidth, edge-tile remainders, and the fact that the model fits one cache level while the kernel is spread over several. If they agree closely, that could also be partly coincidence, since the grid of tile sizes is coarse. Causal claims would require additional experiments, for example hardware performance counters or varied *N* strides, which were outside this study.

### 5.3 Limitations

- **Single machine and configuration.** One CPU, OS, compiler and flag set; no replication on another machine.
- **Coarse tile grid.** *b*_pred is usually not tested; G_pred uses the nearest tested tile, and *b*_best can only be one of nine values.
- **Selection bias.** *b*_best is the maximum of noisy medians, which biases the penalty upward when tiles are near-equal. Near-ties are listed but not statistically tested.
- **Capacity estimate.** A lower bound on a 1.5x and 2x size grid from a heuristic; the random chase mixes in TLB, prefetch and hugepage effects. A different threshold could move a knee.
- **Controls.** Fixed run order; frequency scaling and thermal state are not randomized; the repetition count is small (see Section 3.4).
- **Virtualized environment.** Measurements were run under WSL2: the frequency governor was not available to record, and CPU scheduling by the hypervisor was not controlled.
- **Single data distribution** (uniform [0, 1)); timing of dense multiplication is not expected to depend on values, but this was not tested.

### 5.4 What cannot be concluded

No claim is made that the capacity rule is generally good or bad, that a different cache level would be better in general, or that the penalty observed here would apply to library kernels such as BLAS. Results obtained under WSL2 cannot be assumed to hold on bare-metal Linux (Section 5.3).

## 6 Conclusion

This study measured how well the capacity rule *b*_pred = ⌊√(*C*/24)⌋, using cache capacities estimated by a latency microbenchmark, predicts the best tile size for a hand-written single-threaded blocked matrix multiplication, and the throughput penalty of using it. The evidence is in [DATA: tables/summary.md]. What the evidence supports: The L2-based prediction accurately matched the optimal tile size for N=512 but failed at N=2048, resulting in a 47.2% penalty, while the L1-based rule consistently underestimated the optimum. This suggests that a single-capacity model is insufficient to predict the optimal tile size across different matrix sizes on this CPU and kernel. What it does not support is stated in Section 5. Natural next steps, not done here, are repeating the measurements on other CPUs, randomizing run order, adding performance-counter measurements, and testing tile sizes around *b*_pred.

## References

[1] M. S. Lam, E. E. Rothberg, and M. E. Wolf, "The cache performance and optimizations of blocked algorithms," in *Proc. 4th Int. Conf. Architectural Support for Programming Languages and Operating Systems (ASPLOS-IV)*, 1991, pp. 63–74.

[2] K. Goto and R. A. van de Geijn, "Anatomy of high-performance matrix multiplication," *ACM Trans. Math. Softw.*, vol. 34, no. 3, Art. 12, 2008.

[3] R. C. Whaley, A. Petitet, and J. J. Dongarra, "Automated empirical optimizations of software and the ATLAS project," *Parallel Comput.*, vol. 27, no. 1–2, pp. 3–35, 2001.

[4] K. Yotov *et al.*, "Is search really necessary to generate high-performance BLAS?," *Proc. IEEE*, vol. 93, no. 2, pp. 358–386, 2005.

[5] U. Yahya, "Memory-Access Microbenchmarks on x86-64 Raptor Lake and RISC-V (ESP32-C3)," Independent Research, Jun. 2026. [Online]. Available: https://zenodo.org/records/20723145

[6] R. E. Bryant and D. R. O'Hallaron, Computer Systems: A Programmer's Perspective, 3rd ed. Pearson, 2015. (Chapter 6, "The Memory Hierarchy")

[7] "Cache Miss Analysis for Blocked Matrix Multiplication," Course slides, University of Virginia, CS 3330, Fall 2018. [Online]. Available: https://www.cs.virginia.edu/~cr4bd/3330/F2018/slides/20181101--slides-1up.pdf

## Declaration of Generative AI and AI-Assisted Technologies

**Tools.** Claude (Anthropic), used via the claude.ai chat interface and Claude Code.

**Uses.** Claude was used to scaffold the benchmark code (`src/*.c`, `src/run_benchmarks.sh`), the analysis script (`analysis/analyze.py`), the README, and to draft and structure the manuscript text from a fixed project specification (REQUIREMENTS.md) that I supplied. It was also used to propose the four literature references listed in the manuscript.

**Not done by AI.** Claude did not run any benchmark and did not produce any measurement, number or figure. All measurements are produced by running the code on my own machine.

**Verification by the author.** I compiled and tested the code, ran all measurements myself, checked the analysis outputs against the raw CSV files, and I opened and verified the title, authors, venue, and year of all four cited references. I can explain and defend every sentence.