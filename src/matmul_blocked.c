/*
 * matmul_blocked.c -- single-threaded, double-precision C = A*B with square
 * tiling. No BLAS, no external libraries, no explicit SIMD or unrolling.
 *
 * CLI:   matmul_blocked --n N --tile B [--reps R] [--seed S] [--core K]
 *                       [--raw FILE] [--no-header]
 *        --tile 0 runs the naive i-j-k kernel (reference, no blocking).
 *
 * Output (stdout): CSV with header
 *     n,tile,reps,median_time_s,gflops,cpu_model,os,compiler,compiler_flags
 * gflops = 2*N^3 / median_time_s / 1e9. All values are measured at run time.
 * With --raw FILE, one line "n,tile,rep,time_s" per timed repetition is
 * appended to FILE (used for min/max spread; file header is created by
 * run_benchmarks.sh).
 *
 * Matrix generation (documented in README): one SplitMix64 stream seeded with
 * --seed (default 42); A is filled first (row-major), then B; each element is
 * uniform in [0,1) as (x >> 11) * 2^-53. C is zeroed before every run.
 *
 * Correctness: before timing, the blocked kernel is compared with the naive
 * kernel on a small N = 100 problem (not a multiple of any tile size, so tile
 * remainders are exercised). The program aborts (exit 3) if they disagree.
 *
 * Build:  gcc -O2 -march=native -DBUILD_FLAGS='"-O2 -march=native"' \
 *             -o build/matmul_blocked src/matmul_blocked.c
 */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/utsname.h>
#include <time.h>
#ifdef __linux__
#include <sched.h>
#endif

#ifndef BUILD_FLAGS
#define BUILD_FLAGS "UNSPECIFIED (compile with -DBUILD_FLAGS)"
#endif

#define N_CHECK 100
#define MIN(a, b) ((a) < (b) ? (a) : (b))

static uint64_t rng_state;

static uint64_t splitmix64(void) {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void fill_uniform01(double *x, size_t count) {
    for (size_t i = 0; i < count; i++)
        x[i] = (double)(splitmix64() >> 11) * (1.0 / 9007199254740992.0);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Reference kernel: C = A*B, i-j-k order. Overwrites C. */
static void matmul_naive(size_t n, const double *restrict A,
                         const double *restrict B, double *restrict C) {
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            double s = 0.0;
            for (size_t k = 0; k < n; k++) s += A[i * n + k] * B[k * n + j];
            C[i * n + j] = s;
        }
}

/*
 * Blocked kernel: C += A*B with square b x b tiles. Tile loops ii,kk,jj;
 * inside a tile the order is i,k,j (unit-stride inner loop over j).
 * C must be zeroed by the caller. Edge tiles are clipped (remainders).
 */
static void matmul_blocked(size_t n, size_t b, const double *restrict A,
                           const double *restrict B, double *restrict C) {
    for (size_t ii = 0; ii < n; ii += b) {
        size_t imax = MIN(ii + b, n);
        for (size_t kk = 0; kk < n; kk += b) {
            size_t kmax = MIN(kk + b, n);
            for (size_t jj = 0; jj < n; jj += b) {
                size_t jmax = MIN(jj + b, n);
                for (size_t i = ii; i < imax; i++)
                    for (size_t k = kk; k < kmax; k++) {
                        const double a = A[i * n + k];
                        for (size_t j = jj; j < jmax; j++)
                            C[i * n + j] += a * B[k * n + j];
                    }
            }
        }
    }
}

static void *alloc_matrix(size_t count) {
    void *p = NULL;
    if (posix_memalign(&p, 64, count * sizeof(double)) != 0) return NULL;
    return p;
}

/* Returns 0 if blocked == naive within tolerance. Messages go to stderr. */
static int correctness_check(size_t tile, uint64_t seed) {
    size_t n = N_CHECK, cnt = n * n;
    double *A = alloc_matrix(cnt), *B = alloc_matrix(cnt);
    double *Cn = alloc_matrix(cnt), *Cb = alloc_matrix(cnt);
    if (!A || !B || !Cn || !Cb) return -1;
    rng_state = seed;
    fill_uniform01(A, cnt);
    fill_uniform01(B, cnt);
    matmul_naive(n, A, B, Cn);
    memset(Cb, 0, cnt * sizeof(double));
    matmul_blocked(n, tile, A, B, Cb);
    double maxdiff = 0.0, maxabs = 0.0, sum_n = 0.0, sum_b = 0.0;
    for (size_t i = 0; i < cnt; i++) {
        double d = fabs(Cn[i] - Cb[i]);
        if (d > maxdiff) maxdiff = d;
        if (fabs(Cn[i]) > maxabs) maxabs = fabs(Cn[i]);
        sum_n += Cn[i];
        sum_b += Cb[i];
    }
    int ok = (maxdiff <= 1e-9 * maxabs) && (fabs(sum_n - sum_b) <= 1e-9 * fabs(sum_n));
    fprintf(stderr,
            "matmul_blocked: correctness check N=%d tile=%zu max_abs_diff=%.3e "
            "checksum_naive=%.12e checksum_blocked=%.12e -> %s\n",
            N_CHECK, tile, maxdiff, sum_n, sum_b, ok ? "PASS" : "FAIL");
    free(A); free(B); free(Cn); free(Cb);
    return ok ? 0 : 1;
}

static void cpu_model(char *out, size_t cap) {
    snprintf(out, cap, "UNKNOWN");
#ifdef __linux__
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (f) {
        char line[512];
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "model name", 10) == 0) {
                char *c = strchr(line, ':');
                if (c) {
                    c++;
                    while (*c == ' ' || *c == '\t') c++;
                    snprintf(out, cap, "%s", c);
                    out[strcspn(out, "\r\n")] = '\0';
                    break;
                }
            }
        }
        fclose(f);
    }
#elif defined(__APPLE__)
    FILE *p = popen("sysctl -n machdep.cpu.brand_string", "r");
    if (p) {
        if (fgets(out, (int)cap, p)) out[strcspn(out, "\r\n")] = '\0';
        pclose(p);
    }
#endif
}

static const char *compiler_string(void) {
#if defined(__clang__)
    return "clang " __clang_version__;
#elif defined(__GNUC__)
    return "gcc " __VERSION__;
#else
    return "UNKNOWN";
#endif
}

static void print_quoted(const char *s) {
    putchar('"');
    for (; *s; s++) {
        if (*s == '"') putchar('"');
        putchar(*s);
    }
    putchar('"');
}

static int pin_to_core(int core) {
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    return sched_setaffinity(0, sizeof(set), &set);
#else
    (void)core;
    return -1;
#endif
}

static long parse_long(const char *s, const char *name) {
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end != '\0') {
        fprintf(stderr, "matmul_blocked: bad value for %s: '%s'\n", name, s);
        exit(1);
    }
    return v;
}

int main(int argc, char **argv) {
    long n_l = -1, tile_l = -1;
    int reps = 5, core = -1, header = 1;
    uint64_t seed = 42;
    const char *raw_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--no-header")) {
            header = 0;
        } else if (i + 1 < argc && !strcmp(argv[i], "--n")) {
            n_l = parse_long(argv[++i], "--n");
        } else if (i + 1 < argc && !strcmp(argv[i], "--tile")) {
            tile_l = parse_long(argv[++i], "--tile");
        } else if (i + 1 < argc && !strcmp(argv[i], "--reps")) {
            reps = (int)parse_long(argv[++i], "--reps");
        } else if (i + 1 < argc && !strcmp(argv[i], "--seed")) {
            seed = (uint64_t)parse_long(argv[++i], "--seed");
        } else if (i + 1 < argc && !strcmp(argv[i], "--core")) {
            core = (int)parse_long(argv[++i], "--core");
        } else if (i + 1 < argc && !strcmp(argv[i], "--raw")) {
            raw_path = argv[++i];
        } else {
            fprintf(stderr,
                    "usage: %s --n N --tile B [--reps R] [--seed S] [--core K] "
                    "[--raw FILE] [--no-header]\n",
                    argv[0]);
            return 1;
        }
    }
    if (n_l < 2 || tile_l < 0 || reps < 1) {
        fprintf(stderr, "matmul_blocked: need --n >= 2, --tile >= 0 (0 = naive), --reps >= 1\n");
        return 1;
    }
    size_t n = (size_t)n_l, tile = (size_t)tile_l;

    if (core >= 0) {
        if (pin_to_core(core) != 0)
            fprintf(stderr,
                    "matmul_blocked: WARNING could not pin to core %d; run is NOT pinned\n",
                    core);
    } else {
        fprintf(stderr, "matmul_blocked: WARNING no --core given; run is NOT pinned\n");
    }

    if (tile > 0 && correctness_check(tile, seed) != 0) {
        fprintf(stderr, "matmul_blocked: correctness check failed; aborting\n");
        return 3;
    }

    size_t cnt = n * n;
    double *A = alloc_matrix(cnt), *B = alloc_matrix(cnt), *C = alloc_matrix(cnt);
    double *t = (double *)malloc((size_t)reps * sizeof(double));
    if (!A || !B || !C || !t) {
        fprintf(stderr, "matmul_blocked: out of memory\n");
        return 2;
    }
    rng_state = seed;
    fill_uniform01(A, cnt);
    fill_uniform01(B, cnt);

    FILE *raw = NULL;
    if (raw_path) {
        raw = fopen(raw_path, "a");
        if (!raw) {
            fprintf(stderr, "matmul_blocked: cannot open %s\n", raw_path);
            return 2;
        }
    }

    /* One untimed warm-up run, then `reps` timed runs. C is zeroed (untimed)
     * before each run. */
    for (int r = -1; r < reps; r++) {
        memset(C, 0, cnt * sizeof(double));
        double t0 = now_s();
        if (tile == 0) matmul_naive(n, A, B, C);
        else matmul_blocked(n, tile, A, B, C);
        double t1 = now_s();
        if (r >= 0) {
            t[r] = t1 - t0;
            if (raw) fprintf(raw, "%zu,%zu,%d,%.9f\n", n, tile, r + 1, t[r]);
        }
    }
    if (raw) fclose(raw);

    double checksum = 0.0; /* also prevents the computation being elided */
    for (size_t i = 0; i < cnt; i++) checksum += C[i];
    fprintf(stderr, "matmul_blocked: n=%zu tile=%zu result checksum=%.12e\n", n, tile, checksum);

    qsort(t, (size_t)reps, sizeof(double), cmp_double);
    double med = (reps % 2) ? t[reps / 2] : 0.5 * (t[reps / 2 - 1] + t[reps / 2]);
    double gflops = 2.0 * (double)n * (double)n * (double)n / med / 1e9;

    char cpu[256], os[256];
    cpu_model(cpu, sizeof(cpu));
    struct utsname u;
    if (uname(&u) == 0) snprintf(os, sizeof(os), "%s %s", u.sysname, u.release);
    else snprintf(os, sizeof(os), "UNKNOWN");

    if (header)
        printf("n,tile,reps,median_time_s,gflops,cpu_model,os,compiler,compiler_flags\n");
    printf("%zu,%zu,%d,%.9f,%.6f,", n, tile, reps, med, gflops);
    print_quoted(cpu); putchar(',');
    print_quoted(os); putchar(',');
    print_quoted(compiler_string()); putchar(',');
    print_quoted(BUILD_FLAGS); putchar('\n');

    free(A); free(B); free(C); free(t);
    return 0;
}
