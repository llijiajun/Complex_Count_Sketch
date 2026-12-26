r"""Ganguly 2x2 -- allocation x aggregation decomposition at equal space.

At EQUAL stored space (65,500 complex counters) and p=3, the root-of-unity
multiplier and the power-sum estimator are the same, so any accuracy gap must
come from (a) the bucket/row ALLOCATION and (b) the AGGREGATION across
copies/rows.  This is a full 2x2 factorial design.

  allocation  : G-pre   100 buckets x 655 copies   vs   CCS-split 1310 x 50
  aggregation : mean  vs  median

Both allocations multiply to exactly 65,500 complex counters, so the four
cells are byte-identical.  Four cells x four distributions (uniform, zipf1.1,
zipf1.5, MovieLens).  Each cell reports the MEDIAN relative error and a 95%
interval over trials (both a bootstrap CI of the median and the trial-error
2.5/97.5 percentiles, so either reading of "95% interval" is covered).

The brief deleted the "2.9-19.4x" claim because its source could not be
located.  This run writes the four cells directly, so every ratio is checkable
from ganguly2x2_cells.csv.  No .tex file is modified by this script.
"""
import csv, hashlib, json, os, platform, sys, time

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(OUT, "..", ".."))
DS = os.environ.get("CCS_DATASETS", os.path.join(ROOT, "experiment",
                    "Distributed JoinSize", "datasets"))
ML_MOVIE = os.path.join(DS, "ML", "ratings", "movieId")
BYTES_PER_COUNTER = 16  # complex counter = two doubles
COUNTERS = 65_500
P = 3
TRIALS = 10            # brief: "F_p 表用 10 个种子"
BOOT = 2000            # bootstrap resamples for the median CI
BOOT_SEED = 20261218
SYN_SEED = 1234

# Two allocations, equal stored counters, opposite shape.
ALLOC = {
    "G-pre":    (100, 655),   # Ganguly preset: narrow buckets, many copies
    "CCS-split": (1310, 50),  # paper split: wide buckets, few rows
}
for _b, _d in ALLOC.values():
    assert _b * _d == COUNTERS
AGGS = ("mean", "median")

ROOTS = np.exp(2j * np.pi * np.arange(P) / P)  # p-th roots of unity, p=3


def sha256(path, cap=None):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            if cap is not None:
                cap -= len(chunk)
                if cap <= 0:
                    break
    return h.hexdigest()


def gen_stream(dist, D, N, seed):
    rng = np.random.default_rng(seed)
    if dist == "uniform":
        a = rng.integers(0, D, size=N)
    else:
        alpha = float(dist[4:])
        wts = np.arange(1, D + 1) ** (-alpha)
        a = rng.choice(D, size=N, p=wts / wts.sum())
    k, c = np.unique(a, return_counts=True)
    return k.astype(np.int64), c.astype(np.float64)


def load_movieid(max_lines=2_000_000):
    a = np.fromfile(ML_MOVIE, dtype=np.int64, sep=" ", count=max_lines)
    a = a[np.isfinite(a) & (a >= 0)].astype(np.int64)
    k, c = np.unique(a, return_counts=True)
    return k, c.astype(np.float64)


def trial_err(k, c, truth, B, d, agg, seed):
    """One independent sketch: d rows of B buckets, aggregate, relative error."""
    rng = np.random.default_rng(seed)
    U = len(k)
    rows = np.empty(d, dtype=np.float64)
    for j in range(d):
        e = rng.integers(0, P, size=U)
        g = ROOTS[e]                       # complex multiplier, shape U
        h = rng.integers(0, B, size=U)
        zr = np.bincount(h, weights=c * g.real, minlength=B)
        zi = np.bincount(h, weights=c * g.imag, minlength=B)
        pr, pi = zr.copy(), zi.copy()
        for _ in range(P - 1):             # (zr+i*zi)^p, real part
            pr, pi = pr * zr - pi * zi, pr * zi + pi * zr
        rows[j] = pr.sum()
    est = rows.mean() if agg == "mean" else float(np.median(rows))
    return abs(est - truth) / truth


def summarize(errs):
    errs = np.asarray(errs, dtype=np.float64)
    med = float(np.median(errs))
    brng = np.random.default_rng(BOOT_SEED)
    idx = brng.integers(0, len(errs), size=(BOOT, len(errs)))
    boot = np.median(errs[idx], axis=1)
    ci_lo, ci_hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
    p_lo, p_hi = (float(x) for x in np.percentile(errs, [2.5, 97.5]))
    return med, ci_lo, ci_hi, p_lo, p_hi, float(errs.mean()), float(errs.std(ddof=1))


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)

    datasets = {}
    for dist in ("uniform", "zipf1.1", "zipf1.5"):
        datasets[dist] = gen_stream(dist, 10_000, 2_000_000, SYN_SEED)
    datasets["MovieLens-movieId"] = load_movieid()
    print("datasets ready", flush=True)

    cell = {}   # (dataset, alloc, agg) -> median error
    rows = []
    for name, (k, c) in datasets.items():
        truth = float((c ** P).sum())
        seed0 = 7000 + 1000 * list(datasets).index(name)
        for aloc, (B, d) in ALLOC.items():
            for agg in AGGS:
                errs = [trial_err(k, c, truth, B, d, agg, seed0 + t)
                        for t in range(TRIALS)]
                med, ci_lo, ci_hi, p_lo, p_hi, mean_e, std_e = summarize(errs)
                cell[(name, aloc, agg)] = med
                rows.append([
                    name, aloc, agg, B, d, B * d, TRIALS,
                    f"{med:.6g}", f"{ci_lo:.6g}", f"{ci_hi:.6g}",
                    f"{p_lo:.6g}", f"{p_hi:.6g}",
                    f"{mean_e:.6g}", f"{std_e:.6g}",
                ])
                print(f"[{name:16s}] {aloc:10s}/{agg:6s} "
                      f"median={med:.4g} CI95=[{ci_lo:.3g},{ci_hi:.3g}]", flush=True)

    hdr = ["dataset", "allocation", "aggregation", "buckets_or_width",
           "copies_or_rows", "counters", "trials", "median_rel_err",
           "ci95_med_lo", "ci95_med_hi", "err_p2_5", "err_p97_5",
           "mean_rel_err", "std_rel_err"]
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "ganguly2x2_cells.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        w.writerows(rows)

    # Attribution ratios, all derived from the four cells above.
    ratio_rows = []
    for name in datasets:
        gm = cell[(name, "G-pre", "mean")]
        gmed = cell[(name, "G-pre", "median")]
        cm = cell[(name, "CCS-split", "mean")]
        cmed = cell[(name, "CCS-split", "median")]
        ratio_rows.extend([
            [name, "total_Gmean_over_CCSmedian",
             "G-pre/mean / CCS-split/median", f"{gm / cmed:.4g}"],
            [name, "alloc_at_mean",
             "G-pre/mean / CCS-split/mean", f"{gm / cm:.4g}"],
            [name, "alloc_at_median",
             "G-pre/median / CCS-split/median", f"{gmed / cmed:.4g}"],
            [name, "agg_at_G",
             "G-pre/mean / G-pre/median", f"{gm / gmed:.4g}"],
            [name, "agg_at_CCS",
             "CCS-split/mean / CCS-split/median", f"{cm / cmed:.4g}"],
        ])
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "ganguly2x2_ratios.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "comparison", "definition", "ratio"])
        w.writerows(ratio_rows)

    print("ratios (median-based):", flush=True)
    for r in ratio_rows:
        print("  ", r[0], r[1], r[3], flush=True)
    print(f"E3B_DONE runtime={round(time.time() - t0, 1)}s", flush=True)


if __name__ == "__main__":
    main()
