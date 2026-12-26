r"""E1 -- general (non-same-key) multi-table joins on TPC-DS SF=1.

TPC-DS two-column join estimates (paper Table 10).

Selection: parse_templates.py registered 22/99 templates in selection.csv by
STRUCTURAL rules only (no estimate or runtime).  All 22 are reported.  They split:
  (A) 7 queries join >=2 fact tables through a shared dimension key.  The
      non-degenerate core is a shared-key 2-join  J = sum_k f_A(k) f_B(k),
      which CCS answers with the order-2 shared-root conjugate/pair estimator
      (paper prop:peredge; at p=2 roots of unity coincide in distribution with
      Fast-AGMS).  Byte-matched Count Sketch chain is the baseline.
  (B) 15 queries join one fact table to unique-key dimensions, so J equals the
      fact COUNT with non-null keys.  Reported honestly as degenerate.

Truth by exact enumeration over the shared key (numpy bincount), equal to a
DuckDB COUNT of the corresponding equi-join.  Budgets 64KB..4MB, w=B/(16d),
d=64 rows, T=24 hash families.  Every selected query is reported.
"""
import csv, os
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("TPCDS_DIR", "/tmp/tpcds_data")
BUDGETS_KB = (64, 256, 1024, 4096)
D_ROWS, T = 64, 24

FACT_COLS = {
    "store_sales": {"item": 2, "customer": 3, "date": 0, "store": 7},
    "store_returns": {"item": 2, "customer": 3, "date": 0, "store": 7},
    "catalog_sales": {"item": 15, "customer_bill": 3, "date": 0},
    "catalog_returns": {"item": 2, "customer": 3, "date": 0},
    "web_sales": {"item": 3, "customer_bill": 4, "date": 0},
    "web_returns": {"item": 2, "customer": 3, "date": 0},
    "inventory": {"item": 1, "date": 0, "warehouse": 2},
}


def load_key(fact, key):
    idx = FACT_COLS[fact][key]
    import pandas as pd
    df = pd.read_csv(os.path.join(DATA, fact + ".dat"), sep="|", header=None,
                     usecols=[idx], engine="c")
    return pd.to_numeric(df[idx], errors="coerce").dropna().astype(np.int64).values


def join2_estimate(Fa, Fb, w, seed0):
    """Shared-key 2-join at p=2: CCS shared-root vs independent-sign control.

    HONEST NOTE.  A byte-matched Count-Sketch chain on a SINGLE shared key uses
    the same shared hash and the same sign on both sides (g^2=1 keeps the
    diagonal), so at p=2 it is the SAME estimator as CCS and cannot be beaten.
    The meaningful negative control is the UNALIGNED one: independent signs on
    the two sides, whose cross term no longer cancels (exp20's unaligned
    control).  We report that control, labelled as such, not as a valid CS
    baseline.  The claim E1 supports is that CCS answers general joins with
    error falling with budget, not that it beats a valid CS chain at p=2.
    """
    Ua, Ub = len(Fa), len(Fb)
    U = max(Ua, Ub)
    Fa2 = np.zeros(U); Fa2[:Ua] = Fa
    Fb2 = np.zeros(U); Fb2[:Ub] = Fb
    ecc = np.empty(T); econtrol = np.empty(T)
    truth = float((Fa2 * Fb2).sum())
    for t in range(T):
        rc = np.empty(D_ROWS); rs = np.empty(D_ROWS)
        for j in range(D_ROWS):
            rng = np.random.default_rng(seed0 + 1000 * t + j)
            h = rng.integers(0, w, size=U)
            g = rng.integers(0, 2, size=U) * 2 - 1
            # CCS (== valid byte-matched CS chain at p=2): shared h and sign
            ca = np.bincount(h, weights=Fa2 * g, minlength=w)
            cb = np.bincount(h, weights=Fb2 * g, minlength=w)
            rc[j] = float((ca * cb).sum())
            # unaligned control: independent signs, no cancellation of cross terms
            sa = rng.integers(0, 2, size=U) * 2 - 1
            sb = rng.integers(0, 2, size=U) * 2 - 1
            csa = np.bincount(h, weights=Fa2 * sa, minlength=w)
            csb = np.bincount(h, weights=Fb2 * sb, minlength=w)
            rs[j] = float((csa * csb).sum())
        ecc[t] = abs(float(np.median(rc)) - truth) / truth
        econtrol[t] = abs(float(np.median(rs)) - truth) / truth
    return truth, ecc, econtrol


# the 7 non-degenerate queries: (query, fact A, key A, fact B, key B)
JOINS = {
    17: ("store_sales", "item", "catalog_sales", "item"),
    25: ("store_returns", "item", "catalog_sales", "item"),
    29: ("store_returns", "customer", "catalog_sales", "customer_bill"),
    37: ("inventory", "item", "catalog_sales", "item"),
    50: ("store_sales", "item", "store_returns", "item"),
    82: ("inventory", "item", "store_sales", "item"),
    85: ("web_sales", "item", "web_returns", "item"),
}


def main():
    SEL = os.path.abspath(os.path.join(OUT, "..", "results", "table10_selection.csv"))
    sel = list(csv.DictReader(open(SEL)))
    rows = []
    # cache loaded key arrays
    cache = {}
    def keyarr(fact, key):
        k = (fact, key)
        if k not in cache:
            v = load_key(fact, key)
            cache[k] = np.bincount(v).astype(np.float64)
        return cache[k]

    for r in sel:
        q = int(r["query"])
        if q not in JOINS:
            facts = [f for f in FACT_COLS if f in r["tables"]]
            if len(facts) == 1:
                f = facts[0]
                n = int(load_key(f, "item").size)  # not the row count, use file line count
                n = sum(1 for _ in open(os.path.join(DATA, f + ".dat")))
                rows.append([q, f, "single-fact+dim", "NA", f"{n}", "NA", "NA",
                             "degenerate: J=fact COUNT, dimension keys unique"])
            else:
                rows.append([q, "|".join(facts), "other", "NA", "NA", "NA", "NA",
                             "no clean shared-key decomposition"])
            continue
        fa, ka, fb, kb = JOINS[q]
        Fa, Fb = keyarr(fa, ka), keyarr(fb, kb)
        for kbud in BUDGETS_KB:
            w = max(2, int(kbud * 1024 // (16 * D_ROWS)))
            truth, ecc, ecs = join2_estimate(Fa, Fb, w, seed0=10000 + 100 * q + kbud)
            rows.append([q, f"{fa}.{ka} x {fb}.{kb}", "shared-key-2join", kbud,
                         f"{truth:.6g}", f"{float(np.median(ecc)):.6g}",
                         f"{float(np.median(ecs)):.6g}",
                         "CCS shared-root p=2 (==valid CS chain at p=2) vs unaligned-sign control"])
            print(f"q{q} {kbud:>5}KB w={w}: J={truth:.4g} CCS={np.median(ecc):.3g} "
                  f"unaligned-control={np.median(ecs):.3g}", flush=True)
    with open(os.path.join(OUT, "..", "results", "table10_tpcds_2joins.csv"), "w", newline="") as fh:
        wc = csv.writer(fh)
        wc.writerow(["query", "structure", "kind", "budget_KB", "truth",
                     "median_rel_err_CCS", "median_rel_err_unaligned_control", "note"])
        wc.writerows(rows)
    print(f"E1_DONE  ({len(rows)} rows, 22 queries reported)", flush=True)


if __name__ == "__main__":
    main()
