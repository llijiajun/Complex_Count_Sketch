r"""Same-key star joins on the TPC-DS benchmark.

TPC-DS defines six fact tables over the shared customer and item dimensions,
so same-key stars of degree three and four arise in the benchmark itself.
The .dat files are the official dsdgen output at scale factor 1 (v2.13.0).

Stars (all keys reference the same dimension, so the p-star is defined):
  customer 3-star : store_sales.ss_customer_sk  x store_returns.sr_customer_sk
                    x catalog_sales.cs_bill_customer_sk
  customer 4-star : + web_sales.ws_bill_customer_sk
  item 4-star     : store_sales.ss_item_sk x store_returns.sr_item_sk
                    x catalog_returns.cr_item_sk x web_returns.wr_item_sk
  item 3-star     : store_sales.ss_item_sk x store_returns.sr_item_sk
                    x catalog_sales.cs_item_sk

Empty fields are NULL references and are dropped.
Estimators at w=256, d=64, T=24 hash families, equal stored bytes:
  CCS shared-root (median), T-MCCS (same sketch), per-edge real (width 2w).
Truths by exact enumeration over the dimension domain.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TPCDS = os.environ.get("TPCDS_DIR", "/tmp/tpcds_data")
W, D_ROWS, T = 256, 64, 24


def col(path, idx):
    import pandas as pd
    df = pd.read_csv(path, sep="|", header=None, usecols=[idx], engine="c")
    v = pd.to_numeric(df[idx], errors="coerce").dropna().astype(np.int64).values
    return v


def freqs_of(v):
    U = int(v.max()) + 1
    f = np.bincount(v, minlength=U).astype(np.float64)
    return f


def reindex(k, c, kcol):
    f = np.zeros(len(kcol), dtype=np.float64)
    f[np.searchsorted(kcol, k)] = c
    return f


def ccs_star(F, p, w, rng):
    U = len(F[0])
    re = np.empty(D_ROWS); im = np.empty(D_ROWS)
    for j in range(D_ROWS):
        h = rng.integers(0, w, size=U)
        ang = (2.0 * np.pi / p) * rng.integers(0, p, size=U)
        gr, gi = np.cos(ang), np.sin(ang)
        pr = np.ones(w); pi = np.zeros(w)
        for f in F:
            cr = np.bincount(h, weights=f * gr, minlength=w)
            ci = np.bincount(h, weights=f * gi, minlength=w)
            pr, pi = pr * cr - pi * ci, pr * ci + pi * cr
        re[j] = pr.sum(); im[j] = abs(pi.sum())
    return re, im


def tmccs(re, im):
    q1, q3 = np.percentile(im, [25, 75])
    keep = np.nonzero(im <= q3 + 1.5 * (q3 - q1))[0]
    if len(keep) < len(re) // 2:
        keep = np.argsort(im)[: len(re) // 2]
    return float(np.median(re[keep]))


def peredge_star(F, w, rng):
    U = len(F[0]); W2 = 2 * w; k = len(F)
    est = np.empty(D_ROWS)
    for j in range(D_ROWS):
        h = rng.integers(0, W2, size=U)
        s = [rng.integers(0, 2, size=U) * 2 - 1 for _ in range(k - 1)]
        signs = [np.prod(s, axis=0)] + [s[i] for i in range(k - 1)]
        cs = [np.bincount(h, weights=f * sg, minlength=W2) for f, sg in zip(F, signs)]
        est[j] = float(np.prod(cs, axis=0).sum())
    return est


def report(tag, truth, F, p):
    A = np.empty(T); G = np.empty(T); E = np.empty(T)
    for t in range(T):
        rng = np.random.default_rng(9900 + t)
        re, im = ccs_star(F, p, W, rng)
        A[t] = abs(float(np.median(re)) - truth) / truth
        G[t] = abs(tmccs(re, im) - truth) / truth
        rng = np.random.default_rng(9950 + t)
        est = peredge_star(F, W, rng)
        E[t] = abs(float(np.median(est)) - truth) / truth
    print(f"[{tag}] truth={truth:.6g} CCS={A.mean():.4g} T-MCCS={G.mean():.4g} "
          f"per-edge={E.mean():.4g} (med {np.median(A):.4g}/{np.median(G):.4g}/{np.median(E):.4g})",
          flush=True)


def col_sketch_stats(f):
    U = len(f)
    nz = int((f > 0).sum()); peak = int(f.max()); tot = int(f.sum())
    f3 = float((f ** 3).sum())
    print(f"  domain U={U} distinct={nz} rows={tot} peak={peak} F3={f3:.4g}", flush=True)


def main():
    d = TPCDS
    print("loading TPC-DS columns (SF=1)...", flush=True)
    ss_c = col(os.path.join(d, "store_sales.dat"), 3)
    sr_c = col(os.path.join(d, "store_returns.dat"), 3)
    cs_c = col(os.path.join(d, "catalog_sales.dat"), 3)
    ws_c = col(os.path.join(d, "web_sales.dat"), 4)
    ss_i = col(os.path.join(d, "store_sales.dat"), 2)
    sr_i = col(os.path.join(d, "store_returns.dat"), 2)
    cr_i = col(os.path.join(d, "catalog_returns.dat"), 2)
    wr_i = col(os.path.join(d, "web_returns.dat"), 2)
    cs_i = col(os.path.join(d, "catalog_sales.dat"), 15)
    print("  parsed", flush=True)

    stars = [
        ("customer 3-star ss-sr-cs", 3, (ss_c, sr_c, cs_c)),
        ("customer 4-star ss-sr-cs-ws", 4, (ss_c, sr_c, cs_c, ws_c)),
        ("item 3-star ss-sr-cs", 3, (ss_i, sr_i, cs_i)),
        ("item 4-star ss-sr-cr-wr", 4, (ss_i, sr_i, cr_i, wr_i)),
    ]
    for tag, p, cols in stars:
        kcol = np.arange(1, int(max(c.max() for c in cols)) + 1)
        F = []
        for c in cols:
            k, cnt = np.unique(c, return_counts=True)
            F.append(reindex(k, cnt, kcol))
        print(f"[{tag}] column profiles:", flush=True)
        for f in F:
            col_sketch_stats(f)
        truth = float(np.prod(np.vstack([f + 1e-300 for f in F]), axis=0).sum())
        report(tag, truth, F, p)
    print("EXP25_DONE", flush=True)


if __name__ == "__main__":
    main()
