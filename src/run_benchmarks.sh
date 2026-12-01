#!/usr/bin/env bash
# run_benchmarks.sh -- builds both programs with ONE set of flags, then runs
#   1) cache_bench          -> appends rows to data/cache_results.csv
#   2) matmul_blocked       -> appends rows to data/matmul_results.csv
#                              (+ per-repetition times to data/matmul_raw.csv)
# Nothing is pre-filled: every number in the CSVs is produced by the programs.
#
# Environment overrides (all optional):
#   CC, CFLAGS, CORE, REPS_CACHE, REPS_MATMUL, SEED, SIZES, TILES, LINE, FORCE
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CC="${CC:-gcc}"
CFLAGS="${CFLAGS:--O2 -march=native}"
CORE="${CORE:-0}"
REPS_CACHE="${REPS_CACHE:-5}"
REPS_MATMUL="${REPS_MATMUL:-5}"
SEED="${SEED:-42}"
SIZES="${SIZES:-256 512 1024 2048}"
TILES="${TILES:-8 16 32 48 64 96 128 192 256}"
LINE="${LINE:-64}"
FORCE="${FORCE:-0}"

BIN="$ROOT/build"
CACHE_CSV="$ROOT/data/cache_results.csv"
MM_CSV="$ROOT/data/matmul_results.csv"
RAW_CSV="$ROOT/data/matmul_raw.csv"
CACHE_HDR="working_set_bytes,median_latency_ns,notes"
MM_HDR="n,tile,reps,median_time_s,gflops,cpu_model,os,compiler,compiler_flags"
RAW_HDR="n,tile,rep,time_s"

# --- refuse to append to non-empty result files unless FORCE=1 -------------
check_file() { # path header
  if [ ! -f "$1" ]; then printf '%s\n' "$2" > "$1"; fi
  if [ "$(head -n 1 "$1")" != "$2" ]; then
    echo "ERROR: unexpected header in $1" >&2; exit 1
  fi
  if [ "$(wc -l < "$1")" -gt 1 ] && [ "$FORCE" != "1" ]; then
    echo "ERROR: $1 already contains rows. Archive it and restore the header-only file, or rerun with FORCE=1 (creates duplicates)." >&2
    exit 1
  fi
}
check_file "$CACHE_CSV" "$CACHE_HDR"
check_file "$MM_CSV" "$MM_HDR"
check_file "$RAW_CSV" "$RAW_HDR"

# --- build (identical flags for both programs) ------------------------------
mkdir -p "$BIN"
echo "Building with: $CC $CFLAGS" >&2
"$CC" $CFLAGS -DBUILD_FLAGS="\"$CFLAGS\"" -o "$BIN/cache_bench" "$ROOT/src/cache_bench.c"
"$CC" $CFLAGS -DBUILD_FLAGS="\"$CFLAGS\"" -o "$BIN/matmul_blocked" "$ROOT/src/matmul_blocked.c" -lm

# --- environment snapshot (helper for filling MANUAL TEST REQUIRED items) ---
SNAP="$ROOT/data/environment_snapshot.txt"
{
  echo "# Collected by run_benchmarks.sh at run time"
  echo "## date";            date -u +"%Y-%m-%dT%H:%M:%SZ" || true
  echo "## uname -a";        uname -a || true
  echo "## compiler";        "$CC" --version | head -n 1 || true
  echo "## CFLAGS";          echo "$CFLAGS"
  echo "## lscpu";           lscpu 2>/dev/null || echo "lscpu not available"
  echo "## lscpu --caches";  lscpu --caches 2>/dev/null || echo "not available"
  echo "## governor (core $CORE)"
  cat "/sys/devices/system/cpu/cpu${CORE}/cpufreq/scaling_governor" 2>/dev/null || echo "not available"
  echo "## transparent hugepages"
  cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo "not available"
  echo "## line size (getconf LEVEL1_DCACHE_LINESIZE)"
  getconf LEVEL1_DCACHE_LINESIZE 2>/dev/null || echo "not available"
} > "$SNAP" 2>&1 || true
echo "Environment snapshot written to $SNAP" >&2

# --- 1) cache latency benchmark ---------------------------------------------
echo "Running cache_bench (core $CORE, reps $REPS_CACHE) ..." >&2
"$BIN/cache_bench" --core "$CORE" --reps "$REPS_CACHE" --seed "$SEED" \
  --line "$LINE" --no-header >> "$CACHE_CSV"

# --- 2) blocked matmul over all N x tile combinations ------------------------
for n in $SIZES; do
  for b in $TILES; do
    echo "matmul n=$n tile=$b reps=$REPS_MATMUL" >&2
    "$BIN/matmul_blocked" --n "$n" --tile "$b" --reps "$REPS_MATMUL" \
      --seed "$SEED" --core "$CORE" --raw "$RAW_CSV" --no-header >> "$MM_CSV"
  done
done

echo "NOW FILL MANUAL VALUES, THEN RUN analysis/analyze.py"
