r"""E1b -- TPC-DS bridge estimator on the q17/q25/q29 sub-chain.

The three templates share the join graph
catalog_sales -(customer,item)- store_returns -(customer,item)- store_sales;
the estimable non-same-key sub-chain is

    catalog_sales(customer)  x  store_returns(customer,item)  x  store_sales(item)

with a = customer, b = item, and store_returns the bridge.  Side A carries the
catalog_sales bill-customer marginal, side C the store_sales item marginal,
and the bridge B carries the store_returns (customer, item) pair counts at
position (h_a(a) + h_c(b)) mod w with sign g_a(a) g_c(b).

Estimators (24 hash families, d = 64 rows, median over rows then over
families; the two methods share A, C, B, so they are byte-matched, 3w
counters of 16 B per row):
  CCS-bridge        R = sum_u B[u] (A * C)[u], the circular convolution
  unaligned-control sum_cnt A[h_a(a)] C[h_c(b)], the no-convolution control
                    that the diagonal argument collapses to relative error 1

At p = 2 the CCS-bridge distribution coincides with the byte-matched per-edge
convolution estimator (Prop. peredge), so this column is also the byte-matched
chain Count Sketch.  Instance statistics (Ua, Uc, bridge_pairs, truth) are
registered in table14_instances.csv; truth = sum_pairs cnt fA(a) fC(b).

Seed convention: seed0 = 8100 + 100*q + budget_KB, one rng per row as in E1
(seed0 + 1000*t + j).  The original run's seed mapping was not archived with
the registered CSV; this script reproduces the instance statistics exactly
(Ua, Uc, bridge_pairs, truth) and re-registers the error table under the
committed convention.  The instance statistics of table14_instances.csv are
byte-identical to the original registration.
"""
import csv, os

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("TPCDS_DIR", "/tmp/tpcds_data")
BUDGETS_KB = (64, 256, 1024, 4096)
D_ROWS, T = 64, 24
QUERIES = (17, 25, 29)


def load_col(path, idx):
    import pandas as pd
    df = pd.read_csv(path, sep="|", header=None, usecols=[idx], engine="c")
    return pd.to_numeric(df[idx], errors="coerce").dropna().astype(np.int64).values


def load_pair(path, icust, iitem):
    import pandas as pd
    df = pd.read_csv(path, sep="|", header=None, usecols=[icust, iitem], engine="c")
    df = df.dropna()
    return (df[icust].astype(np.int64).values, df[iitem].astype(np.int64).values)


def circular_conv(x, y):
    n = len(x)
    return np.fft.ifft(np.fft.fft(x) * np.fft.fft(y)).real


def main():
    fA = np.bincount(load_col(os.path.join(DATA, "catalog_sales.dat"), 3)).astype(float)
    fC = np.bincount(load_col(os.path.join(DATA, "store_sales.dat"), 2)).astype(float)
    pc, pi = load_pair(os.path.join(DATA, "store_returns.dat"), 3, 2)
    pairs, cnts = np.unique(np.column_stack([pc, pi]), axis=0, return_counts=True)
    pa, pb = pairs[:, 0], pairs[:, 1]
    Ua, Uc = len(fA), len(fC)
    truth = float((cnts * fA[pa] * fC[pb]).sum())
    print(f"instance: Ua={Ua} Uc={Uc} bridge_pairs={len(pa)} truth={truth:.6g}",
          flush=True)
    rows = [["query", "budget_KB", "method", "median_rel_err", "p95_rel_err",
             "truth", "counters"]]
    with open(os.path.join(OUT, "..", "results", "table14_instances.csv"), "w",
              newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["query", "Ua", "Uc", "bridge_pairs", "truth"])
        for q in QUERIES:
            w.writerow([q, Ua, Uc, len(pa), f"{truth:.6g}"])
    for q in QUERIES:
        for kb in BUDGETS_KB:
            w = kb                       # registered counters column: 3w = 3*kb
            ecc = np.empty(T); ectl = np.empty(T)
            for t in range(T):
                rc = np.empty(D_ROWS); rs = np.empty(D_ROWS)
                for j in range(D_ROWS):
                    rng = np.random.default_rng(8100 + 100 * q + kb + 1000 * t + j)
                    h_a = rng.integers(0, w, size=Ua)
                    g_a = rng.integers(0, 2, size=Ua) * 2 - 1
                    h_c = rng.integers(0, w, size=Uc)
                    g_c = rng.integers(0, 2, size=Uc) * 2 - 1
                    A_sk = np.bincount(h_a, weights=fA * g_a, minlength=w)
                    C_sk = np.bincount(h_c, weights=fC * g_c, minlength=w)
                    u = (h_a[pa] + h_c[pb]) % w
                    B_sk = np.bincount(u, weights=cnts * g_a[pa] * g_c[pb],
                                       minlength=w)
                    rc[j] = float((B_sk * circular_conv(A_sk, C_sk)).sum())
                    rs[j] = float((cnts * A_sk[h_a[pa]] * C_sk[h_c[pb]]).sum())
                ecc[t] = abs(float(np.median(rc)) - truth) / truth
                ectl[t] = abs(float(np.median(rs)) - truth) / truth
            rows.append([q, kb, "CCS-bridge", f"{float(np.median(ecc)):.6g}",
                         f"{float(np.percentile(ecc, 95)):.6g}",
                         f"{truth:.6g}", 3 * w])
            rows.append([q, kb, "unaligned-control", f"{float(np.median(ectl)):.6g}",
                         f"{float(np.percentile(ectl, 95)):.6g}",
                         f"{truth:.6g}", 3 * w])
            print(f"q{q} {kb:>5}KB w={w}: bridge={np.median(ecc):.3g} "
                  f"unaligned={np.median(ectl):.3g}", flush=True)
    with open(os.path.join(OUT, "..", "results", "table14_tpcds_bridge.csv"), "w",
              newline="") as fh:
        csv.writer(fh).writerows(rows)
    print("E1B_DONE", flush=True)


if __name__ == "__main__":
    main()
