#!/usr/bin/env python3
"""
analyze.py -- turns measured CSVs into tables/*.md and figures/*.png.

Reads   data/cache_results.csv   (working_set_bytes,median_latency_ns,notes)
        data/matmul_results.csv  (n,tile,reps,median_time_s,gflops,cpu_model,os,compiler,compiler_flags)
        data/matmul_raw.csv      (optional: n,tile,rep,time_s -> min/max spread)

SAFETY RULE: if a required CSV is missing, has no data rows, has a wrong
header, contains the text "[MANUAL TEST REQUIRED", or is otherwise invalid,
this script prints a clear message and exits with status 2 WITHOUT writing any
table or figure. It never invents or defaults a number.

Model:   b_pred = floor( sqrt( C / (3 * 8) ) )        (C in bytes, 8 = sizeof(double))
Metrics: relative tile error  = |b_pred - b_best| / b_best
         GFLOPS penalty       = (GFLOPS_best - GFLOPS_pred) / GFLOPS_best
         b_pred is generally not one of the tested tile sizes, so GFLOPS_pred is
         taken at the NEAREST TESTED TILE (ties -> smaller). This is reported
         explicitly in every table (column "tile_used").

Cache-capacity heuristic (documented, see infer_levels):
  reference latency = median of the 3 smallest working sets; a "knee" is the
  first size whose latency exceeds the current reference by factor --jump
  (default 1.30). The capacity estimate is the LARGEST size still below the
  knee (a lower bound; the true capacity lies between it and the knee size).
  After a knee, the new reference is taken where latency stops rising by more
  than factor --settle (default 1.10) between consecutive sizes.
  Up to three levels (L1, L2, L3) are inferred; undetected levels are reported
  as "not detected", never guessed.
"""
import argparse
import csv
import io
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TABLES = ROOT / "tables"
FIGS = ROOT / "figures"

MARK = "[MANUAL TEST REQUIRED"
CACHE_HEADER = ["working_set_bytes", "median_latency_ns", "notes"]
MM_HEADER = ["n", "tile", "reps", "median_time_s", "gflops", "cpu_model", "os",
             "compiler", "compiler_flags"]
RAW_HEADER = ["n", "tile", "rep", "time_s"]
ELEMENT_BYTES = 8
TILES_PER_MODEL = 3


def refuse(problems):
    print("analyze.py: REFUSING TO PRODUCE NUMERIC OUTPUT.", file=sys.stderr)
    for p in problems:
        print(f"  - {p}", file=sys.stderr)
    print("Fill data/*.csv by running src/run_benchmarks.sh and replace every "
          "[MANUAL TEST REQUIRED] item, then rerun. No tables or figures were "
          "written.", file=sys.stderr)
    sys.exit(2)


def read_checked(path, header, label, required=True):
    """Return list of dict rows, or None if an optional file has no rows."""
    if not path.exists():
        if required:
            refuse([f"{path} does not exist"])
        return None
    text = path.read_text(encoding="utf-8")
    if MARK in text:
        refuse([f"{path.name} contains {MARK}...] placeholders"])
    rows = [r for r in csv.reader(io.StringIO(text)) if r]
    if not rows or rows[0] != header:
        refuse([f"{path.name}: header must be exactly {','.join(header)}"])
    body = rows[1:]
    if not body:
        if required:
            refuse([f"{path.name} has a header but no data rows ({label} not measured yet)"])
        return None
    out = []
    for i, r in enumerate(body, start=2):
        if len(r) != len(header):
            refuse([f"{path.name} line {i}: expected {len(header)} fields, got {len(r)}"])
        out.append(dict(zip(header, r)))
    return out


def num(row, key, path, positive=True):
    try:
        v = float(row[key])
    except ValueError:
        refuse([f"{path}: non-numeric {key}={row[key]!r}"])
    if not math.isfinite(v) or (positive and v <= 0):
        refuse([f"{path}: invalid {key}={row[key]!r}"])
    return v


def infer_levels(ws, lat, jump, settle, max_levels=3):
    """Return list of dicts {lo, hi, ref_latency_ns}; lo = capacity estimate."""
    levels = []
    n = len(ws)
    ref = statistics.median(lat[:3])
    i = 3
    while i < n and len(levels) < max_levels:
        if lat[i] > ref * jump:
            levels.append({"lo": ws[i - 1], "hi": ws[i], "ref_latency_ns": ref})
            j = i
            while j + 1 < n and lat[j + 1] > lat[j] * settle:
                j += 1
            ref = lat[j]
            i = j + 1
        else:
            i += 1
    return levels


def b_pred(capacity_bytes):
    return int(math.floor(math.sqrt(capacity_bytes / (TILES_PER_MODEL * ELEMENT_BYTES))))


def nearest_tile(tiles, b):
    return min(tiles, key=lambda t: (abs(t - b), t))


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jump", type=float, default=1.30, help="knee factor (default 1.30)")
    ap.add_argument("--settle", type=float, default=1.10, help="plateau factor (default 1.10)")
    ap.add_argument("--tol", type=float, default=0.02,
                    help="descriptive near-best tolerance on GFLOPS (default 0.02)")
    ap.add_argument("--spec", nargs="*", default=[], metavar="LEVEL=BYTES",
                    help="optional documented cache sizes, e.g. L1=<bytes> L2=<bytes>; "
                         "used as an additional capacity source, not a measurement")
    ap.add_argument("--allow-mixed-env", action="store_true",
                    help="do not refuse when rows come from different cpu/os/compiler/flags")
    args = ap.parse_args()

    # ------------------------------------------------------------ validate
    cache_rows = read_checked(DATA / "cache_results.csv", CACHE_HEADER, "cache benchmark")
    mm_rows = read_checked(DATA / "matmul_results.csv", MM_HEADER, "matmul benchmark")
    raw_rows = read_checked(DATA / "matmul_raw.csv", RAW_HEADER, "raw repetitions", required=False)

    cache = sorted((num(r, "working_set_bytes", "cache_results.csv"),
                    num(r, "median_latency_ns", "cache_results.csv")) for r in cache_rows)
    ws = [int(c[0]) for c in cache]
    lat = [c[1] for c in cache]
    if len(set(ws)) != len(ws):
        refuse(["cache_results.csv has duplicate working_set_bytes rows"])
    if len(ws) < 6:
        refuse(["cache_results.csv has fewer than 6 working-set sizes; cannot infer levels"])

    mm = {}
    envs = set()
    for r in mm_rows:
        n = int(num(r, "n", "matmul_results.csv"))
        tile = int(num(r, "tile", "matmul_results.csv"))
        key = (n, tile)
        if key in mm:
            refuse([f"matmul_results.csv has duplicate rows for n={n}, tile={tile}"])
        mm[key] = {"gflops": num(r, "gflops", "matmul_results.csv"),
                   "time": num(r, "median_time_s", "matmul_results.csv"),
                   "reps": int(num(r, "reps", "matmul_results.csv"))}
        envs.add((r["cpu_model"], r["os"], r["compiler"], r["compiler_flags"]))
    if len(envs) > 1 and not args.allow_mixed_env:
        refuse(["matmul_results.csv mixes different cpu/os/compiler/flags: "
                + "; ".join(" | ".join(e) for e in sorted(envs))])
    if any(t == 0 for (_, t) in mm):
        refuse(["matmul_results.csv contains tile=0 (naive) rows; remove them or analyse separately"])

    spec = {}
    for item in args.spec:
        try:
            lvl, val = item.split("=")
            spec[lvl.upper()] = int(val)
        except ValueError:
            refuse([f"bad --spec item {item!r}; use LEVEL=BYTES"])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("analyze.py: matplotlib is required (pip install matplotlib). Nothing written.",
              file=sys.stderr)
        sys.exit(4)

    # ------------------------------------------------------ raw spread (opt)
    spread = {}
    if raw_rows:
        times = defaultdict(list)
        for r in raw_rows:
            times[(int(num(r, "n", "matmul_raw.csv")),
                   int(num(r, "tile", "matmul_raw.csv")))].append(num(r, "time_s", "matmul_raw.csv"))
        for (n, tile), ts in times.items():
            if (n, tile) in mm:
                g = [2.0 * n ** 3 / t / 1e9 for t in ts]
                spread[(n, tile)] = (min(g), max(g), len(ts))

    # ------------------------------------------------------------ capacities
    levels = infer_levels(ws, lat, args.jump, args.settle)
    capacities = []  # (name, bytes, source, note)
    for idx, lv in enumerate(levels, start=1):
        capacities.append((f"L{idx}", lv["lo"], "latency-curve",
                           f"knee between {lv['lo']} and {lv['hi']} bytes"))
    for name in ("L1", "L2", "L3"):
        if name not in [c[0] for c in capacities]:
            capacities.append((name, None, "latency-curve", "not detected"))
    for name, val in sorted(spec.items()):
        capacities.append((name, val, "spec (user-supplied)", "documented size, not measured here"))

    sizes = sorted({n for (n, _) in mm})
    tiles_by_n = {n: sorted(t for (m, t) in mm if m == n) for n in sizes}

    best = {}
    for n in sizes:
        cands = [(mm[(n, t)]["gflops"], -t, t) for t in tiles_by_n[n]]
        g, _, t = max(cands)
        near = [x for x in tiles_by_n[n] if mm[(n, x)]["gflops"] >= (1 - args.tol) * g]
        best[n] = {"tile": t, "gflops": g, "near": near}

    pred_rows = []
    for name, cap, source, note in capacities:
        if cap is None:
            continue
        bp = b_pred(cap)
        for n in sizes:
            tl = tiles_by_n[n]
            used = nearest_tile(tl, bp)
            err = abs(bp - best[n]["tile"]) / best[n]["tile"]
            g_used = mm[(n, used)]["gflops"]
            pen = (best[n]["gflops"] - g_used) / best[n]["gflops"]
            pred_rows.append({"level": name, "source": source, "cap": cap, "bp": bp,
                              "n": n, "bbest": best[n]["tile"], "err": err,
                              "used": used, "exact": bp in tl,
                              "outside": bp < tl[0] or bp > tl[-1],
                              "g_best": best[n]["gflops"], "g_used": g_used, "pen": pen})

    env = sorted(envs)[0] if len(envs) == 1 else None

    # ---------------------------------------------------------------- tables
    TABLES.mkdir(exist_ok=True)
    FIGS.mkdir(exist_ok=True)

    t_levels = md_table(
        ["level", "capacity_bytes", "source", "b_pred", "note"],
        [(n, c if c is not None else "n/a", s, b_pred(c) if c is not None else "n/a", note)
         for n, c, s, note in capacities])
    (TABLES / "cache_levels.md").write_text(
        "# Cache capacity estimates\n\n" + t_levels +
        f"\nHeuristic parameters: jump={args.jump}, settle={args.settle}. "
        "capacity_bytes is the largest tested working set before the knee (lower bound).\n",
        encoding="utf-8")

    all_rows = []
    for n in sizes:
        for t in tiles_by_n[n]:
            m = mm[(n, t)]
            sp = spread.get((n, t))
            all_rows.append((n, t, m["reps"], f"{m['time']:.6f}", f"{m['gflops']:.3f}",
                             f"{sp[0]:.3f}" if sp else "n/a",
                             f"{sp[1]:.3f}" if sp else "n/a"))
    (TABLES / "matmul_all.md").write_text(
        "# Median GFLOPS per configuration\n\n" +
        md_table(["N", "tile", "reps", "median_time_s", "median_GFLOPS",
                  "min_GFLOPS", "max_GFLOPS"], all_rows) +
        ("\nmin/max from data/matmul_raw.csv.\n" if spread else
         "\nNo raw repetition data available: spread (uncertainty) NOT reported.\n"),
        encoding="utf-8")

    best_rows = [(n, best[n]["tile"], f"{best[n]['gflops']:.3f}",
                  ", ".join(map(str, best[n]["near"]))) for n in sizes]
    (TABLES / "matmul_best.md").write_text(
        "# Empirically best tile per N\n\n" +
        md_table(["N", "b_best", "GFLOPS_best", f"tiles within {args.tol:.0%} of best (descriptive)"],
                 best_rows), encoding="utf-8")

    pr = [(p["level"], p["source"], p["cap"], p["bp"], p["n"], p["bbest"],
           f"{p['err']:.3f}", p["used"] if not p["exact"] else f"{p['used']} (exact)",
           f"{p['g_best']:.3f}", f"{p['g_used']:.3f}", f"{p['pen']:.3f}",
           "outside tested range" if p["outside"] else "")
          for p in pred_rows]
    (TABLES / "prediction_error.md").write_text(
        "# Prediction error and GFLOPS penalty\n\n" +
        md_table(["level", "capacity source", "C_bytes", "b_pred", "N", "b_best",
                  "rel_tile_error", "tile_used_for_GFLOPS_pred", "GFLOPS_best",
                  "GFLOPS_pred", "penalty", "note"], pr), encoding="utf-8")

    summary = ["# Summary (generated by analysis/analyze.py)\n"]
    if env:
        summary.append(f"- CPU: {env[0]}\n- OS: {env[1]}\n- Compiler: {env[2]}\n- Flags: {env[3]}\n")
    else:
        summary.append("- WARNING: mixed environments were analysed (--allow-mixed-env).\n")
    summary.append(f"- Matrix sizes: {sizes}\n- Tile sizes tested: {sorted({t for (_, t) in mm})}\n")
    summary.append("\n## Capacities and predictions\n\n" + t_levels)
    summary.append("\n## Best tile per N\n\n" + md_table(
        ["N", "b_best", "GFLOPS_best", f"tiles within {args.tol:.0%} of best"], best_rows))
    summary.append("\n## Prediction error and penalty\n\n" + md_table(
        ["level", "C_bytes", "b_pred", "N", "b_best", "rel_tile_error",
         "tile_used", "penalty", "note"],
        [(p["level"], p["cap"], p["bp"], p["n"], p["bbest"], f"{p['err']:.3f}",
          p["used"], f"{p['pen']:.3f}", "outside tested range" if p["outside"] else "")
         for p in pred_rows]))
    summary.append("\n## Caveats of this analysis\n\n"
                   "- b_pred is not generally a tested tile; GFLOPS_pred uses the nearest tested tile.\n"
                   "- b_best is the maximum of noisy medians, so the penalty is biased upward "
                   "when several tiles are near-equal.\n"
                   "- Capacities are lower-bound estimates on a coarse size grid (steps of 1.5x/2x).\n"
                   + ("- Spread available from data/matmul_raw.csv.\n" if spread else
                      "- No raw repetition data: uncertainty not reported.\n"))
    (TABLES / "summary.md").write_text("\n".join(summary), encoding="utf-8")

    # --------------------------------------------------------------- figures
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ws, lat, marker="o", ms=3)
    for name, cap, source, _ in capacities:
        if cap is not None and source == "latency-curve":
            ax.axvline(cap, ls="--", lw=0.8, color="gray")
            ax.text(cap, ax.get_ylim()[1], f" {name}", va="top", fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("working set (bytes)")
    ax.set_ylabel("median latency per load (ns)")
    ax.set_title("Pointer-chasing latency vs working-set size")
    fig.tight_layout()
    fig.savefig(FIGS / "cache_latency.png", dpi=150)
    plt.close(fig)

    cols = 2 if len(sizes) > 1 else 1
    rows_ = math.ceil(len(sizes) / cols)
    fig, axes = plt.subplots(rows_, cols, figsize=(5.5 * cols, 3.6 * rows_), squeeze=False)
    for ax, n in zip(axes.flat, sizes):
        ts = tiles_by_n[n]
        ax.plot(ts, [mm[(n, t)]["gflops"] for t in ts], marker="o")
        lo = [spread[(n, t)][0] if (n, t) in spread else None for t in ts]
        hi = [spread[(n, t)][1] if (n, t) in spread else None for t in ts]
        if all(v is not None for v in lo):
            ax.fill_between(ts, lo, hi, alpha=0.2, label="min-max over reps")
        ax.axvline(best[n]["tile"], color="green", ls=":", label="b_best")
        for name, cap, source, _ in capacities:
            if cap is not None and source == "latency-curve":
                ax.axvline(b_pred(cap), ls="--", lw=0.8, label=f"b_pred ({name})")
        ax.set_xscale("log", base=2)
        ax.set_title(f"N = {n}")
        ax.set_xlabel("tile size b")
        ax.set_ylabel("GFLOPS (median)")
        ax.legend(fontsize=7)
    for ax in list(axes.flat)[len(sizes):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGS / "gflops_vs_tile.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    names = [c[0] for c in capacities if c[1] is not None and c[2] == "latency-curve"]
    width = 0.8 / max(1, len(names))
    for k, name in enumerate(names):
        vals = [next(p["pen"] for p in pred_rows
                     if p["level"] == name and p["source"] == "latency-curve" and p["n"] == n) * 100
                for n in sizes]
        ax.bar([i + k * width for i in range(len(sizes))], vals, width, label=name)
    ax.set_xticks([i + 0.4 - width / 2 for i in range(len(sizes))])
    ax.set_xticklabels([str(n) for n in sizes])
    ax.set_xlabel("matrix size N")
    ax.set_ylabel("GFLOPS penalty vs best tile (%)")
    ax.set_title("Penalty of using b_pred (nearest tested tile)")
    if names:
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "penalty.png", dpi=150)
    plt.close(fig)

    print("analyze.py: wrote tables/*.md and figures/*.png")


if __name__ == "__main__":
    main()
