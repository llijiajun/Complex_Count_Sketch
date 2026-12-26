r"""E6b: exhaustive check of eq:gen-var-exact at p=5.

Same closed form and protocol as E6 (e6_genvar_p4.py) with P = 5: for a bucket
holding frequencies f_1..f_n with i.i.d. 5th-root multipliers g_a,
Y = sum_a f_a g_a and the estimator is Re(Y^5).  Enumerate all 5^n root
assignments exactly and compare E[Re Y^5] and Var[Re Y^5] against

  E[Re Y^5]   = sum_a f_a^5                              (unbiasedness at p=5)
  Var[Re Y^5] = (C(10,5)/2 - 1) * sum_{a<b} f_a^5 f_b^5
              + (1/2) * sum_{M:|M|=5,|supp M|>=2} C(5;M)^2 * prod_a f_a^{2 m_a}

with pair coefficient C(10,5)/2 - 1 = 125.  Six small instances (three with two
keys, three with three keys), matching the registered genvar p=5 CSV of the
round-2 run whose script was not archived; this reconstruction regenerates it.
Deterministic, no RNG.
"""
import csv
import itertools
import math
import os

import numpy as np
from math import comb, factorial

P = 5
ROOTS = np.exp(2j * np.pi * np.arange(P) / P)
OUTDIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "..", "results"))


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
    vals = []
    for idx in itertools.product(range(P), repeat=len(fs)):
        Y = np.sum(fs * ROOTS[list(idx)])
        vals.append((Y ** P).real)
    v = np.array(vals)
    return v.mean(), v.var()


def main():
    print("E6b exhaustive check of eq:gen-var-exact at p=5")
    print("=" * 72)
    print(f"pair coefficient = C(10,5)/2 - 1 = {comb(10,5)/2 - 1:.0f}")
    print()
    CASES = [[1.0, 1.0], [7.0, 3.0], [5.0, 5.0],
             [7.0, 3.0, 1.5], [4.0, 4.0, 4.0], [6.0, 2.0, 1.0]]
    rows = []
    allok = True
    for fs in CASES:
        mean, var = enumerate_stats(fs)
        form = gen_var_formula(fs)
        F5 = sum(f ** P for f in fs)
        n_out = P ** len(fs)
        rel_mean = abs(mean - F5) / max(abs(F5), 1e-300)
        rel_var = abs(var - form) / max(abs(form), 1e-300)
        ok = rel_mean < 1e-9 and rel_var < 1e-9
        allok &= ok
        rows.append(dict(bucket=str(fs), n_keys=len(fs), outcomes=n_out,
                         F5=F5, E_ReY5=mean, rel_mean=rel_mean,
                         var_enum=var, var_formula=form, rel_var=rel_var,
                         pass_1e9=int(ok)))
        print(f"f={str(fs):<24} n={n_out:4d}  E[ReY5]={mean:12.4f} "
              f"(F5={F5:12.4f}, rel {rel_mean:.1e})  "
              f"Var={var:14.4f} vs {form:14.4f} (rel {rel_var:.1e})  "
              f"{'OK' if ok else 'FAIL'}")
    print()
    print("ALL CHECKS PASS (rel < 1e-9)." if allok else "*** MISMATCH ***")
    if not allok:
        raise SystemExit(2)
    with open(os.path.join(OUTDIR, "appendixA_genvar_p5.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print("wrote appendixA_genvar_p5.csv")


if __name__ == "__main__":
    main()
