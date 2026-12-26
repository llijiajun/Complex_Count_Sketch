r"""E2b -- high-order same-key stars (p=5,6), large-budget extension 1-256 MB.

Same 4 stars, truths, columns and seed
convention (seed0 = 4000 + 100*kb + p) as the first-round E2 run; only the
budgets are extended (1, 4, 16, 64, 256 MB) and p95/mean/std columns are
registered.  The 1 MB rows reproduce the E2 registered values exactly.

Selection rule (brief, "query selection" steps 3-4): all 6 TPC-DS fact tables
that share the customer and item dimensions are used; no query is dropped for
being unfavorable.  The two 6-stars use all 6 tables (p=6), the two 5-stars
drop web_returns (p=5).  Keys are the official dsdgen SF=1 columns:

  customer: ss[3] sr[3] cs[3](bill) cr[3](refund) ws[4](bill) wr[3](refund)
  item:     ss[2] sr[2] cs[15]      cr[2]         ws[3]       wr[2]

Estimators (all medians over T=24 hash families, d=64 rows, equal bytes):
  CCS      : p-th roots of unity, complex counter (16 B), width w=B/(16 d)
  real-p   : exact odd-moment real multiplier of thm:impossible(2) at odd p,
             real counter (8 B), width w=B/(8 d); N/A at even p (thm:impossible(1))
  per-edge : Rademacher per star edge, unbiased real, width w=B/(8 d)
Truth by exact enumeration over the shared dimension domain.

Floor (rem:real-floor, generalised to order p): a real multiplier carries the
diagonal floor (mu_{2p}-1) Q with Q=sum_a (prod_i f_i(a))^2; sizing needs
eps^2 J^2/4, so no width exists once (mu_{2p}-1) Q > eps^2 J^2/4 (eps=0.05).
At even p=6 no admissible real multiplier exists, so no real floor applies.
"""
import csv, hashlib, os, sys

import numpy as np

TPCDS = os.environ.get("TPCDS_DIR", "/tmp/tpcds_data")
OUT = os.path.dirname(os.path.abspath(__file__))
W_COMPLEX, W_REAL = 16, 8
D_ROWS, T = 64, 24
BUDGETS_KB = (1024, 4096, 16384, 65536, 262144)
EPS = 0.05

# fact table -> (file, customer col, item col)
FACTS = [
    ("store_sales",     "store_sales.dat",     3,  2),
    ("store_returns",   "store_returns.dat",   3,  2),
    ("catalog_sales",   "catalog_sales.dat",   3,  15),
    ("catalog_returns", "catalog_returns.dat", 3,  2),
    ("web_sales",       "web_sales.dat",       4,  3),
    ("web_returns",     "web_returns.dat",     3,  2),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_col(path, idx):
    import pandas as pd
    df = pd.read_csv(path, sep="|", header=None, usecols=[idx], engine="c")
    return pd.to_numeric(df[idx], errors="coerce").dropna().astype(np.int64).values


def reindex(keys, counts, domain):
    f = np.zeros(len(domain), dtype=np.float64)
    f[keys - domain[0]] = counts
    return f


def exact_solve(p, sup):
    """Exact real multiplier at odd p: mu_odd<p = 0, mu_p = 1."""
    eqs = [np.ones(len(sup))] + [sup ** m for m in range(1, p, 2)] + [sup ** p]
    A = np.vstack(eqs)
    b = np.zeros(len(eqs)); b[0] = 1.0; b[-1] = 1.0
    w = np.linalg.solve(A, b)
    assert np.all(w > 1e-9), (p, w)
    return sup, w


def rows_ccs(F, p, w, d, rng):
    U = len(F[0]); re = np.empty(d)
    for j in range(d):
        h = rng.integers(0, w, size=U)
        ang = (2.0 * np.pi / p) * rng.integers(0, p, size=U)
        gr, gi = np.cos(ang), np.sin(ang)
        pr, pi = np.ones(w), np.zeros(w)
        for f in F:
            cr = np.bincount(h, weights=f * gr, minlength=w)
            ci = np.bincount(h, weights=f * gi, minlength=w)
            pr, pi = pr * cr - pi * ci, pr * ci + pi * cr
        re[j] = pr.sum()
    return re


def rows_real(F, sup, prob, w, d, rng):
    U = len(F[0]); re = np.empty(d)
    for j in range(d):
        h = rng.integers(0, w, size=U)
        s = sup[rng.choice(len(sup), size=U, p=prob)]
        pr = np.ones(w)
        for f in F:
            pr = pr * np.bincount(h, weights=f * s, minlength=w)
        re[j] = pr.sum()
    return re


def rows_peredge(F, w, d, rng):
    U = len(F[0]); re = np.empty(d); k = len(F)
    for j in range(d):
        h = rng.integers(0, w, size=U)
        s = [rng.integers(0, 2, size=U) * 2 - 1 for _ in range(k - 1)]
        signs = [np.prod(s, axis=0)] + s
        cs = [np.bincount(h, weights=f * sg, minlength=w)
              for f, sg in zip(F, signs)]
        re[j] = float(np.prod(cs, axis=0).sum())
    return re


def errs_for(F, p, B, real_sup, real_w, seed0):
    truth = float(np.prod(np.vstack([f + 1e-300 for f in F]), axis=0).sum())
    wc = max(2, int(B // (W_COMPLEX * D_ROWS)))
    wr = max(2, int(B // (W_REAL * D_ROWS)))
    has_real = real_sup is not None
    e = {k: np.empty(T) for k in ("CCS", "per-edge") + (("real-p",) if has_real else ())}
    for t in range(T):
        rng = np.random.default_rng(seed0 + t)
        e["CCS"][t] = abs(float(np.median(rows_ccs(F, p, wc, D_ROWS, rng))) - truth) / truth
        rng = np.random.default_rng(seed0 + 1000 + t)
        e["per-edge"][t] = abs(float(np.median(rows_peredge(F, wr, D_ROWS, rng))) - truth) / truth
        if real_sup is not None:
            rng = np.random.default_rng(seed0 + 2000 + t)
            e["real-p"][t] = abs(float(np.median(rows_real(F, real_sup, real_w, wr, D_ROWS, rng))) - truth) / truth
    return truth, wc, wr, e


def floor_stats(F, real_sup, real_w, p, truth):
    Q = float((np.prod(np.vstack(F), axis=0) ** 2).sum())
    target = EPS ** 2 * truth ** 2 / 4.0
    if real_sup is None:
        return Q, target, None, "N/A: no admissible real multiplier at even p"
    mu2p = float((real_w * real_sup ** (2 * p)).sum())
    floor = (mu2p - 1.0) * Q
    return Q, target, floor, "INFEASIBLE by floor" if floor > target else "feasible"


def main():
    os.makedirs(OUT, exist_ok=True)
    sel = []
    for name, fn, cc, ic in FACTS:
        path = os.path.join(TPCDS, fn)
        sel.append((name, fn, cc, ic, sha256(path), os.path.getsize(path)))
    with open(os.path.join(OUT, "..", "results", "table09_selection_sha256.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fact", "file", "customer_col_0based", "item_col_0based", "sha256", "bytes"])
        w.writerows(sel)
    print("selection registered (6 fact tables, no query dropped)", flush=True)

    # load all columns once
    cust, item = [], []
    for name, fn, cc, ic in FACTS:
        cust.append(load_col(os.path.join(TPCDS, fn), cc))
        item.append(load_col(os.path.join(TPCDS, fn), ic))
    print("all 12 columns loaded", flush=True)

    real5_sup, real5_w = exact_solve(5, np.array([-1.0, 0.5, 1.5, 2.5]))
    result_rows, floor_rows = [], []

    for dimname, cols in (("customer", cust), ("item", item)):
        for p in (5, 6):
            use = list(range(6)) if p == 6 else [0, 1, 2, 3, 4]  # drop web_returns at p=5
            domain = np.arange(1, int(max(cols[i].max() for i in use)) + 1)
            F = [reindex(np.unique(cols[i]), np.bincount(cols[i])[np.unique(cols[i])], domain)
                 for i in use]
            # guard against key 0 / NULL reindex issues
            for i in use:
                nz = np.bincount(cols[i])
                k = np.nonzero(nz)[0]
                F[use.index(i)] = reindex(k, nz[k], domain)
            real_sup, real_w = (real5_sup, real5_w) if p == 5 else (None, None)
            tag = f"{dimname}-{p}star"
            truth = float(np.prod(np.vstack([f + 1e-300 for f in F]), axis=0).sum())
            Q, target, floor, verdict = floor_stats(F, real_sup, real_w, p, truth)
            floor_rows.append([tag, p, f"{truth:.6g}", f"{Q:.6g}", f"{target:.6g}",
                               "NA" if floor is None else f"{floor:.6g}", verdict])
            print(f"[{tag}] tables={use} J={truth:.6g} Q={Q:.6g} floor={verdict}", flush=True)
            for kb in BUDGETS_KB:
                truth_chk, wc, wr, e = errs_for(F, p, kb * 1024, real_sup, real_w,
                                                seed0=4000 + 100 * kb + p)
                assert abs(truth_chk - truth) / truth < 1e-9
                for method, arr in e.items():
                    result_rows.append([tag, p, kb, method,
                                        f"{wc if method=='CCS' else wr}",
                                        f"{float(np.median(arr)):.6g}",
                                        f"{float(np.percentile(arr,95)):.6g}",
                                        f"{float(arr.mean()):.6g}",
                                        f"{float(arr.std(ddof=1)):.6g}", T])
                print(f"  {kb:>5} KB  " + "  ".join(f"{m}={np.median(a):.3g}" for m, a in e.items()),
                      flush=True)

    with open(os.path.join(OUT, "..", "results", "table09_tpcds_high.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["star", "p", "budget_KB", "method", "width_w",
                    "median_rel_err", "p95_rel_err", "mean_rel_err", "std_rel_err", "families"])
        w.writerows(result_rows)
    with open(os.path.join(OUT, "..", "results", "table09_floor_infeasible.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["star", "p", "J", "Q", "target_eps2J2_4", "real_floor", "verdict"])
        w.writerows(floor_rows)
    print("E2B_DONE", flush=True)


if __name__ == "__main__":
    main()
