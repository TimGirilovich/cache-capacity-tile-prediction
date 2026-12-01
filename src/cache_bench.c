/*
 * cache_bench.c -- effective memory access latency vs working-set size.
 *
 * Method: pointer chasing through one random cyclic permutation of
 * cache-line-sized nodes (Sattolo's algorithm). Every load depends on the
 * previous one, so the time per step approximates load-to-use latency for the
 * level of the memory hierarchy that holds the working set.
 *
 * Output (stdout): CSV with header
 *     working_set_bytes,median_latency_ns,notes
 * No numbers are hard-coded; every value printed is measured at run time.
 *
 * Build:  gcc -O2 -march=native -o build/cache_bench src/cache_bench.c
 * Usage:  cache_bench [--reps R] [--min-bytes B] [--max-bytes B] [--line L]
 *                     [--seed S] [--core K] [--no-header]
 *
 * Assumption: the cache line size (--line, default 64) is an input, not a
 * measurement. Check it on your machine (see README) and pass the real value.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __linux__
#include <sched.h>
#endif

#if defined(__GNUC__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

#define MIN_STEPS 4000000UL /* minimum dependent loads per timed pass */

static uint64_t rng_state;

static uint64_t splitmix64(void) {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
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

static volatile size_t sink; /* keeps the chase from being optimised away */

static NOINLINE size_t chase(const size_t *arr, size_t steps) {
    size_t p = 0;
    for (size_t i = 0; i < steps; i++) p = arr[p];
    return p;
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

/* Returns 0 on success. */
static int measure(size_t ws, size_t line, int reps, uint64_t seed, double *med,
                   double *mn, double *mx, size_t *steps_out) {
    size_t stride = line / sizeof(size_t);
    size_t n = ws / line;
    if (n < 2) return -1;

    size_t *arr = NULL;
    if (posix_memalign((void **)&arr, 4096, n * line) != 0) return -1;
    size_t *perm = (size_t *)malloc(n * sizeof(size_t));
    double *t = (double *)malloc((size_t)reps * sizeof(double));
    if (!perm || !t) {
        free(arr);
        free(perm);
        free(t);
        return -1;
    }
    memset(arr, 0, n * line);

    for (size_t i = 0; i < n; i++) perm[i] = i;
    rng_state = seed ^ (uint64_t)ws; /* deterministic, differs per size */
    for (size_t i = n - 1; i > 0; i--) { /* Sattolo: one single cycle */
        size_t j = (size_t)(splitmix64() % i);
        size_t tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
    for (size_t i = 0; i < n; i++) arr[i * stride] = perm[i] * stride;
    free(perm);

    size_t steps = 2 * n;
    if (steps < MIN_STEPS) steps = MIN_STEPS;

    sink = chase(arr, steps); /* warm-up pass, not timed */
    for (int r = 0; r < reps; r++) {
        double t0 = now_s();
        sink = chase(arr, steps);
        double t1 = now_s();
        t[r] = (t1 - t0) / (double)steps * 1e9;
    }
    qsort(t, (size_t)reps, sizeof(double), cmp_double);
    *med = (reps % 2) ? t[reps / 2] : 0.5 * (t[reps / 2 - 1] + t[reps / 2]);
    *mn = t[0];
    *mx = t[reps - 1];
    *steps_out = steps;

    free(arr);
    free(t);
    return 0;
}

static long parse_long(const char *s, const char *name) {
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end != '\0') {
        fprintf(stderr, "cache_bench: bad value for %s: '%s'\n", name, s);
        exit(1);
    }
    return v;
}

int main(int argc, char **argv) {
    int reps = 5, core = -1, header = 1;
    size_t min_bytes = 4096, max_bytes = 268435456UL, line = 64;
    uint64_t seed = 42;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--no-header")) {
            header = 0;
        } else if (i + 1 < argc && !strcmp(argv[i], "--reps")) {
            reps = (int)parse_long(argv[++i], "--reps");
        } else if (i + 1 < argc && !strcmp(argv[i], "--min-bytes")) {
            min_bytes = (size_t)parse_long(argv[++i], "--min-bytes");
        } else if (i + 1 < argc && !strcmp(argv[i], "--max-bytes")) {
            max_bytes = (size_t)parse_long(argv[++i], "--max-bytes");
        } else if (i + 1 < argc && !strcmp(argv[i], "--line")) {
            line = (size_t)parse_long(argv[++i], "--line");
        } else if (i + 1 < argc && !strcmp(argv[i], "--seed")) {
            seed = (uint64_t)parse_long(argv[++i], "--seed");
        } else if (i + 1 < argc && !strcmp(argv[i], "--core")) {
            core = (int)parse_long(argv[++i], "--core");
        } else {
            fprintf(stderr,
                    "usage: %s [--reps R] [--min-bytes B] [--max-bytes B] "
                    "[--line L] [--seed S] [--core K] [--no-header]\n",
                    argv[0]);
            return 1;
        }
    }
    if (reps < 1 || line < sizeof(size_t) || (line % sizeof(size_t)) != 0 ||
        min_bytes < 2 * line || max_bytes < min_bytes) {
        fprintf(stderr, "cache_bench: invalid parameters\n");
        return 1;
    }

    char core_note[32] = "none";
    if (core >= 0) {
        if (pin_to_core(core) == 0) {
            snprintf(core_note, sizeof(core_note), "%d", core);
        } else {
            fprintf(stderr,
                    "cache_bench: WARNING could not pin to core %d; "
                    "run is NOT pinned (record this as a limitation)\n",
                    core);
        }
    } else {
        fprintf(stderr, "cache_bench: WARNING no --core given; run is NOT pinned\n");
    }

    if (header) printf("working_set_bytes,median_latency_ns,notes\n");

    /* Grid: s, 1.5*s, 2*s, 3*s, 4*s, ... between min_bytes and max_bytes. */
    for (size_t s = min_bytes; s <= max_bytes; s *= 2) {
        size_t cand[2] = {s, s + s / 2};
        for (int c = 0; c < 2; c++) {
            size_t ws = (cand[c] / line) * line;
            if (ws > max_bytes || ws < 2 * line) continue;
            double med, mn, mx;
            size_t steps;
            if (measure(ws, line, reps, seed, &med, &mn, &mx, &steps) != 0) {
                fprintf(stderr, "cache_bench: failed for working set %zu\n", ws);
                return 2;
            }
            printf("%zu,%.4f,steps=%zu;reps=%d;min_ns=%.4f;max_ns=%.4f;line=%zu;"
                   "pinned_core=%s\n",
                   ws, med, steps, reps, mn, mx, line, core_note);
            fflush(stdout);
        }
    }
    return 0;
}
