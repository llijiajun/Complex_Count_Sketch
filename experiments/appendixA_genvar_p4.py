r"""E6: exhaustive check of eq:gen-var-exact at p=4.

Pure exact enumeration; no new data.

For a bucket holding frequencies f_1..f_n, with root factors g_a i.i.d. uniform
on the 4th roots of unity, Y = sum_a f_a g_a.  The estimator of F_4 from this
bucket is Re(Y^4).  We enumerate all 4^n root assignments exactly and compare
E[Re Y^4] and Var[Re Y^4] with the closed forms:

  E[Y^4]      = sum_a f_a^4 + C(8,4)*sum_{a<b} f_a^4 f_b^4?  -- NO; see below.
  E[Re Y^4]   = sum_a f_a^4                              (unbiasedness; mu_m=0)
  Var[Re Y^4] = (C(8,4)/2 - 1) * sum_{a<b} f_a^4 f_b^4
              + (1/2) * sum_{M:|M|=4,|supp M|>=2} C(4;M)^2 * prod_a f_a^{2 m_a}

which is eq:gen-var-exact specialized to p=4 (C(8,4)=70, so the pair
coefficient is 70/2-1 = 34).  M ranges over multisets of size 4 drawn from the
bucket; singletons (|supp M|=1) are excluded (they cancel against the diagonal).

Note E[Re Y^4] = sum_a f_a^4 = F_4 of the bucket, i.e. unbiasedness at p=4,
which is exactly where no real multiplier exists (thm:impossible).

Usage: python3 genvar_p4_check.py
"""
import csv
import itertools
import json
import math
import os
import subprocess

import numpy as np
from math import comb, factorial

P = 4
ROOTS = np.exp(2j * np.pi * np.arange(P) / P)
OUTDIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))


def multisets(n, size):
    """All multiplicity vectors (tuples length n summing to size)."""
    def rec(i, rem):
        if i == n - 1:
            yield (rem,)
            return
        for k in range(rem + 1):
            for tail in rec(i + 1, rem - k):
                yield (k,) + tail
    return list(rec(0, size))


def gen_var_formula(fs):
    fs = np.asarray(fs, float)
    n = len(fs)
    pair = sum(fs[a] ** P * fs[b] ** P for a in range(n) for b in range(n) if a < b)
    total = (comb(2 * P, P) / 2 - 1) * pair
    for m in multisets(n, P):
        if sum(1 for x in m if x > 0) < 2:      # exclude singletons
            continue
        coef = factorial(P)
        for x in m:
            coef //= factorial(x)
        term = coef ** 2
        for a, x in enumerate(m):
            term *= fs[a] ** (2 * x)
        total += 0.5 * term
    return total


def enumerate_stats(fs):
    fs = np.asarray(fs, float)
    n = len(fs)
    vals = []
    for idx in itertools.product(range(P), repeat=n):
        Y = np.sum(fs * ROOTS[list(idx)])
        vals.append((Y ** P).real)
    v = np.array(vals)
    return v.mean(), v.var()


def main():
    print("E6  exhaustive check of eq:gen-var-exact at p=4")
    print("=" * 72)
    print(f"pair coefficient = C(8,4)/2 - 1 = {comb(8,4)/2 - 1:.0f}")
    print()
    CASES = [[1.0, 1.0], [7.0, 3.0], [5.0, 5.0],
             [7.0, 3.0, 1.5], [4.0, 4.0, 4.0],
             [6.0, 2.0, 2.0, 1.0], [3.0, 3.0, 2.0, 2.0]]
    rows = []
    allok = True
    for fs in CASES:
        mean, var = enumerate_stats(fs)
        form = gen_var_formula(fs)
        F4 = sum(f ** P for f in fs)
        n_out = P ** len(fs)
        rel_mean = abs(mean - F4) / max(abs(F4), 1e-300)
        rel_var = abs(var - form) / max(abs(form), 1e-300)
        ok = rel_mean < 1e-9 and rel_var < 1e-9
        allok &= ok
        rows.append(dict(bucket=str(fs), n_keys=len(fs), outcomes=n_out,
                         F4=F4, E_ReY4=mean, rel_mean=rel_mean,
                         var_enum=var, var_formula=form, rel_var=rel_var,
                         pass_1e9=int(ok)))
        print(f"f={str(fs):<24} n={n_out:4d}  E[ReY4]={mean:12.4f} "
              f"(F4={F4:12.4f}, rel {rel_mean:.1e})  "
              f"Var={var:14.4f} vs {form:14.4f} (rel {rel_var:.1e})  "
              f"{'OK' if ok else 'FAIL'}")
        if not ok:
            print("MISMATCH -> stop, do not touch theorem.")
            break

    # termination: bucket size ABOVE p must still match (no order>4 term)
    print()
    print("termination at >4 distinct keys:")
    term_ok = True
    for n in (5, 6):
        fs = [float(3 + i) for i in range(n)]
        mean, var = enumerate_stats(fs)
        form = gen_var_formula(fs)
        rel = abs(var - form) / max(abs(form), 1e-300)
        term_ok &= rel < 1e-9
        print(f"  n={n} keys: Var={var:.4f} vs {form:.4f} rel={rel:.1e} "
              f"{'OK' if rel < 1e-9 else 'FAIL'}")

    print()
    print("ALL CHECKS PASS (rel < 1e-9)." if allok and term_ok else "*** MISMATCH ***")
    if not (allok and term_ok):
        raise SystemExit(2)
    with open(os.path.join(OUTDIR, "appendixA_genvar_p4.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print("wrote appendixA_genvar_p4.csv")


if __name__ == "__main__":
    main()
