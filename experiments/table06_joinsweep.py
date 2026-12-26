r"""Table 6 -- 3-star estimators at one budget on three synthetic instances.

Replaces the earlier four-budget sweep whose generation script was not
archived.  Three instances (N = 2x10^6 per column, D = 10^4, d = 64 rows,
24 hash families), one budget of 256 KB per column:

  zipf1.5 x zipf1.5 x zipf1.5      (all-Zipfian)
  uniform x zipf1.1 x zipf1.5      (mixed)
  uniform x uniform x uniform      (flat)

Four methods at equal stored bytes per column (256 KB = 16,384 counters):
  CCS      w = 256 complex counters, median over rows of Re(sum C^3)
  T-MCCS   the same sketches, rows filtered by |Im(X_j)| (Tukey fence)
  real-3   the two-point admissible multiplier of Remark rem:real-wins
           (sigma in {1+r, 1-r}, r = sqrt(3/2)), w = 512 real counters
  per-edge one Rademacher sign per edge, w = 512 real counters
Truth by exact enumeration over the shared domain.  Mean absolute relative
error over the 24 families, each family being the median over its 64 rows.
Seeds: family t uses 7000+t (CCS/T-MCCS), 8000+t (real-3), 9000+t (per-edge);
streams use seed 11 + 100*instance + column.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

D, N = 10_000, 2_000_000
DROWS, T = 64, 24
BUDGET_BYTES = 256 * 1024


def freq(name, seed):
    rng = np.random.default_rng(seed)
    if name == "uniform":
        a = rng.integers(0, D, size=N)
    else:
        alpha = float(name[4:])
        wts = np.arange(1, D + 1) ** (-alpha)
        a = rng.choice(D, size=N, p=wts / wts.sum())
    k, c = np.unique(a, return_counts=True)
    f = np.zeros(D)
    f[k] = c
    return f


def real3_law():
    r = np.sqrt(3.0 / 2.0)
    sup = np.array([1 + r, 1 - r])
    prob = np.array([(r - 1) / (2 * r), (r + 1) / (2 * r)])
    return sup, prob


def rows_ccs(F, w, rng):
    """Per-row Re(X_j) and |Im(X_j)| for the shared-root 3-star."""
    U = len(F[0])
    re = np.empty(DROWS); imr = np.empty(DROWS)
    for j in range(DROWS):
        h = rng.integers(0, w, size=U)
        ang = (2.0 * np.pi / 3) * rng.integers(0, 3, size=U)
        gr, gi = np.cos(ang), np.sin(ang)
        pr, pi = np.ones(w), np.zeros(w)
        for f in F:
            cr = np.bincount(h, weights=f * gr, minlength=w)
            ci = np.bincount(h, weights=f * gi, minlength=w)
            pr, pi = pr * cr - pi * ci, pr * ci + pi * cr
        re[j] = pr.sum(); imr[j] = abs(pi.sum())
    return re, imr


def rows_real3(F, sup, prob, w, rng):
    U = len(F[0])
    re = np.empty(DROWS)
    for j in range(DROWS):
        h = rng.integers(0, w, size=U)
        s = sup[rng.choice(len(sup), size=U, p=prob)]
        pr = np.ones(w)
        for f in F:
            pr = pr * np.bincount(h, weights=f * s, minlength=w)
        re[j] = pr.sum()
    return re


def rows_peredge(F, w, rng):
    U = len(F[0])
    re = np.empty(DROWS)
    k = len(F)
    for j in range(DROWS):
        h = rng.integers(0, w, size=U)
        s = [rng.integers(0, 2, size=U) * 2 - 1 for _ in range(k - 1)]
        signs = [np.prod(s, axis=0)] + s
        cs = [np.bincount(h, weights=f * sg, minlength=w)
              for f, sg in zip(F, signs)]
        re[j] = float(np.prod(cs, axis=0).sum())
    return re


def tmccs(re, imr):
    q1, q3 = np.percentile(imr, [25, 75])
    keep = np.nonzero(imr <= q3 + 1.5 * (q3 - q1))[0]
    if len(keep) < DROWS // 2:
        keep = np.argsort(imr)[: DROWS // 2]
    return float(np.median(re[keep]))


def main():
    w_c = BUDGET_BYTES // (16 * DROWS)          # 256
    w_r = BUDGET_BYTES // (8 * DROWS)           # 512
    sup, prob = real3_law()
    instances = [("zipf1.5", "zipf1.5", "zipf1.5"),
                 ("uniform", "zipf1.1", "zipf1.5"),
                 ("uniform", "uniform", "uniform")]
    csv_rows = []
    print(f"# Table 6: one budget of {BUDGET_BYTES // 1024} KB per column, "
          f"d={DROWS} rows, {T} families, N={N}, D={D}")
    for idx, names in enumerate(instances):
        F = [freq(n, 11 + 100 * idx + i) for i, n in enumerate(names)]
        truth = float(np.prod(np.vstack(F), axis=0).sum())
        ecc = np.empty(T); etm = np.empty(T); er3 = np.empty(T); epe = np.empty(T)
        for t in range(T):
            rng = np.random.default_rng(7000 + t)
            re, imr = rows_ccs(F, w_c, rng)
            ecc[t] = abs(float(np.median(re)) - truth) / truth
            etm[t] = abs(tmccs(re, imr) - truth) / truth
            rng = np.random.default_rng(8000 + t)
            r3 = rows_real3(F, sup, prob, w_r, rng)
            er3[t] = abs(float(np.median(r3)) - truth) / truth
            rng = np.random.default_rng(9000 + t)
            pe = rows_peredge(F, w_r, rng)
            epe[t] = abs(float(np.median(pe)) - truth) / truth
        print(f"{names[0]} x {names[1]} x {names[2]:<10} truth={truth:.4g}  "
              f"CCS={np.mean(ecc):.3e}  T-MCCS={np.mean(etm):.3e}  "
              f"real-3={np.mean(er3):.3e}  per-edge={np.mean(epe):.3e}", flush=True)
        for t in range(T):
            csv_rows.append([f"{names[0]}x{names[1]}x{names[2]}", truth, t,
                             f"{ecc[t]:.6g}", f"{etm[t]:.6g}",
                             f"{er3[t]:.6g}", f"{epe[t]:.6g}"])
    with open(os.path.join(RES, "table06_perfamily.csv"), "w") as fh:
        fh.write("instance,truth,family,ccs_rel_err,tmccs_rel_err,"
                 "real3_rel_err,peredge_rel_err\n")
        for row in csv_rows:
            fh.write(",".join(str(x) for x in row) + "\n")
    print("wrote table06_perfamily.csv", flush=True)
    print("TABLE6_DONE", flush=True)


if __name__ == "__main__":
    main()
