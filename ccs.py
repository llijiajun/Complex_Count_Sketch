"""ccs.py -- Core library for the Complex Count Sketch (CCS) experiments.

Everything the experiment scripts need to build and query the sketches of the
paper "Complex Count Sketch: Mergeable Frequency-Moment and p-Star Join Size
Estimation", in one place:

  * star_rows          -- the p-star / F_p row estimates of a p-column CCS
                          (shared h and g across columns, all-ones exponents)
  * f_p_rows           -- single-column F_p row estimates (same sketch, p=order)
  * join_rows          -- 2-join row estimates from two stored sketches
                          (conjugation: exponents +1, -1; answers at any order)
  * peredge_star       -- the real-valued per-edge Rademacher star estimator
                          (order-2 instance of Prop. 4.7; unbiased)
  * sharedsign_star    -- one +-1 hash shared by all columns (biased)
  * cubes_real         -- cubes of one real Count Sketch over the merged stream
  * tmccs              -- Tukey-truncated median over |Im(X_j)|
  * g_moments, exact_power_expectation
                       -- exact expectation of the power-sum estimator for a
                          real multiplier (used to verify unbiasedness)

Conventions
-----------
F          list of dense frequency vectors (float64), one per column, all over
           the same key universe of size U.
p          root order (sketch order).
w, d       width (buckets per row) and depth (number of rows).
rng        numpy Generator; each row uses independent draws from it.
"""
import math

import numpy as np


# --------------------------------------------------------------------------- #
# Complex Count Sketch
# --------------------------------------------------------------------------- #

def star_rows(F, p, w, rng, d=64):
    """Row estimates of the p-star join (and of every column's F_p).

    Builds one order-p CCS per column with SHARED h and g (the deployment
    requirement: the same key carries the same root in every table), then
    multiplies the counters element-wise across columns.

    Returns (re, im): per-row Re(sum_s prod_i C_i[j,s]) and |Im(...)|.
    """
    U = len(F[0])
    re = np.empty(d); im = np.empty(d)
    for j in range(d):
        h = rng.integers(0, w, size=U)
        g = rng.integers(0, p, size=U)
        ang = (2.0 * np.pi / p) * g
        gr, gi = np.cos(ang), np.sin(ang)
        pr, pi = np.ones(w), np.zeros(w)
        for f in F:                                  # element-wise product
            cr = np.bincount(h, weights=f * gr, minlength=w)
            ci = np.bincount(h, weights=f * gi, minlength=w)
            pr, pi = pr * cr - pi * ci, pr * ci + pi * cr
        re[j] = pr.sum()
        im[j] = abs(pi.sum())
    return re, im


def f_p_rows(freq, p, w, rng, d=64):
    """Single-column F_p row estimates: X_j = sum_s C[j,s]^p (real part)."""
    U = len(freq)
    re = np.empty(d); im = np.empty(d)
    for j in range(d):
        h = rng.integers(0, w, size=U)
        g = rng.integers(0, p, size=U)
        ang = (2.0 * np.pi / p) * g
        gr, gi = np.cos(ang), np.sin(ang)
        cr = np.bincount(h, weights=freq * gr, minlength=w)
        ci = np.bincount(h, weights=freq * gi, minlength=w)
        X = (cr + 1j * ci) ** p
        re[j] = X.real.sum()
        im[j] = abs(X.imag.sum())
    return re, im


def join_rows(CR, CI, CS, SI, p):
    """2-join row estimates from two STORED order-p sketches (conjugation).

    sum_s C^R_s * conj(C^S_s): exponents +1 and -1 sum to 0 mod p, so the same
    sketches answer the 2-join at every order.  CR/CI are the real/imaginary
    parts of the first sketch's counters (d x w); CS/SI of the second.
    """
    d = CR.shape[0]
    return ((CR * CS + CI * SI).sum(axis=1))


def stored_sketch(freq, p, w, rng, d=64):
    """One stored order-p CCS: returns (CR, CI), the d x w real/imag parts."""
    U = len(freq)
    CR = np.empty((d, w)); CI = np.empty((d, w))
    for j in range(d):
        h = rng.integers(0, w, size=U)
        g = rng.integers(0, p, size=U)
        ang = (2.0 * np.pi / p) * g
        CR[j] = np.bincount(h, weights=freq * np.cos(ang), minlength=w)
        CI[j] = np.bincount(h, weights=freq * np.sin(ang), minlength=w)
    return CR, CI


# --------------------------------------------------------------------------- #
# Real-valued star baselines (Section 5 baselines)
# --------------------------------------------------------------------------- #

def peredge_star(F, w, rng, d=64):
    """Per-edge Rademacher 3+-star at byte-matched width 2w (unbiased).

    One independent +-1 sign per edge of the star; column t carries the
    product of its incident edge signs, so the diagonal contributes
    prod_e s_e^2 = 1 (order-2 instance of Prop. 4.7).
    """
    U = len(F[0]); W2 = 2 * w; k = len(F)
    est = np.empty(d)
    for j in range(d):
        h = rng.integers(0, W2, size=U)
        signs = []
        for i in range(1, k):                        # edges (1, i+1)
            signs.append(rng.integers(0, 2, size=U) * 2 - 1)
        col_signs = [np.prod(signs, axis=0)] + signs  # col1 = product of edges
        cs = [np.bincount(h, weights=f * sg, minlength=W2)
              for f, sg in zip(F, col_signs)]
        est[j] = float(np.prod(cs, axis=0).sum())
    return est


def sharedsign_star(F, w, rng, d=64):
    """One +-1 hash shared by all columns: E[g^p] = E[g] = 0 for odd p (biased)."""
    U = len(F[0])
    est = np.empty(d)
    for j in range(d):
        h = rng.integers(0, w, size=U)
        s = rng.integers(0, 2, size=U) * 2 - 1
        cs = [np.bincount(h, weights=f * s, minlength=w) for f in F]
        est[j] = float(np.prod(cs, axis=0).sum())
    return est


def cubes_real(F, w, rng, d=64, p=3):
    """Sum of p-th powers of one real Count Sketch over the merged stream."""
    U = len(F[0])
    Fsum = np.sum(F, axis=0) if isinstance(F, list) else F.sum(axis=0)
    est = np.empty(d)
    for j in range(d):
        h = rng.integers(0, w, size=U)
        s = rng.integers(0, 2, size=U) * 2 - 1
        c = np.bincount(h, weights=Fsum * s, minlength=w)
        est[j] = float((c ** p).sum())
    return est


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #

def tmccs(re, im, keep_frac=0.5):
    """Tukey-truncated median: drop rows with |Im| > Q3 + 1.5 IQR (>=half kept)."""
    im = np.asarray(im)
    q1, q3 = np.percentile(im, [25, 75])
    keep = np.nonzero(im <= q3 + 1.5 * (q3 - q1))[0]
    if len(keep) < int(np.ceil(keep_frac * len(re))):
        keep = np.argsort(im)[: len(re) // 2]
    return float(np.median(re[keep]))


def median(re):
    return float(np.median(re))


def mean(re):
    return float(np.mean(re))


def med_of_means(re, groups=8):
    return float(np.median([g.mean() for g in np.array_split(re, groups)]))


# --------------------------------------------------------------------------- #
# Exact verification utilities (real multipliers)
# --------------------------------------------------------------------------- #

def g_moments(support, weights, upto):
    """mu_m for m = 0..upto of a real multiplier (mu_0 = 1 by convention)."""
    mu = np.ones(upto + 1)
    for m in range(1, upto + 1):
        mu[m] = float((weights * support ** m).sum())
    mu[0] = 1.0
    return mu


def exact_power_expectation(p, freq, mu):
    """E[(sum_alpha f_alpha S_alpha)^p], S_alpha iid with moments mu[0..p].

    Dynamic program over the keys; exact to machine precision (no sampling).
    The power-sum estimator is unbiased iff this equals sum_alpha f_alpha^p.
    """
    D = len(freq)
    dp = np.zeros(p + 1); dp[0] = 1.0
    for a in range(D):
        f = freq[a]
        if f == 0:
            continue
        new = np.zeros(p + 1)
        for e in range(p + 1):
            acc = 0.0
            for n in range(0, e + 1):
                # dp[e-n] is the ordinary e-n moment of the partial sum;
                # adding f*sigma contributes C(e, n) * f^n * sigma^n.
                acc += math.comb(e, n) * dp[e - n] * (f ** n) * mu[n]
            new[e] = acc
        dp = new
    return float(dp[p])


def exact_solve_real_multiplier(p, support):
    """Exact linear solve of the moment conditions on a fixed support.

    Equations: sum w = 1; odd moments m = 1,3,..,p-2 equal 0; mu_p = 1.
    Raises if the support admits no strictly positive solution.
    """
    eqs = [np.ones(len(support))] + [support ** m for m in range(1, p, 2)] \
        + [support ** p]
    A = np.vstack(eqs)
    b = np.zeros(len(eqs)); b[0] = 1.0; b[-1] = 1.0
    w = np.linalg.solve(A, b)
    assert np.all(w > 1e-9), f"support {support} not strictly feasible"
    return w


def stored_family(F, p, w, rng, d=64):
    """A SHARED-hash deployment: one order-p CCS per column, all columns using
    the same h and g draws (the deployment requirement for multi-task reuse).

    F: list of dense frequency vectors.  Returns a list of (CR, CI) pairs,
    one d x w real/imaginary counter array per column.
    """
    U = len(F[0])
    out = []
    for j in range(d):
        h = rng.integers(0, w, size=U)
        g = rng.integers(0, p, size=U)
        ang = (2.0 * np.pi / p) * g
        gr, gi = np.cos(ang), np.sin(ang)
        for i, f in enumerate(F):
            if j == 0:
                out.append((np.empty((d, w)), np.empty((d, w))))
            out[i][0][j] = np.bincount(h, weights=f * gr, minlength=w)
            out[i][1][j] = np.bincount(h, weights=f * gi, minlength=w)
    return out


def family_tasks(sketches, freqs, p):
    """Answer F_p / 2-join / p-star from one shared-hash deployment.

    sketches: list of (CR, CI) from stored_family.  freqs: dense vectors
    (for truths at the call site).  Returns dict of per-row estimates:
      'F_p[i]' per column, 'join(i,j)' pairwise, 'star' full product.
    """
    out = {}
    powers = [(CR + 1j * CI) ** p for (CR, CI) in sketches]
    for i, X in enumerate(powers):
        out[f"F_p[{i}]"] = X.real.sum(axis=1)
    for i in range(len(sketches)):
        for j in range(i + 1, len(sketches)):
            CR, CI = sketches[i]
            DS, DI = sketches[j]
            out[f"join({i},{j})"] = (CR * DS + CI * DI).sum(axis=1)
    prod = np.ones_like(powers[0])
    for (CR, CI) in sketches:                     # star: each counter ONCE
        prod = prod * (CR + 1j * CI)
    out["star"] = prod.real.sum(axis=1)
    return out
