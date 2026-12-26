r"""Real-data 2-joins (paper Table 11).

(A) Real 3-star join: MovieLens ratings split into three round-robin shards,
    joined on the shared key (aligned deployment case). Keys: userId, movieId.
(B) Real 2-joins answered from order-p sketches: MovieLens ratings x tags
    (userId, movieId) and Airlines (Origin-Dest, CRSArrTime-DepTime), with
    byte-matched Count Sketch (w=2048 real counters) as the order-2 baseline.

Runtime: ~4 min (dominated by the 25M-row MovieLens parse).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DS, int_col, freqs
import numpy as np

T = 24

def ccs_rows(F, p, w, d, rng):
    U = len(F[0])
    re = np.empty(d); im = np.empty(d)
    for j in range(d):
        h = rng.integers(0, w, size=U)
        g = rng.integers(0, p, size=U)
        ang = (2.0 * np.pi / p) * g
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
    if len(keep) < len(re) // 2: keep = np.argsort(im)[: len(re) // 2]
    return float(np.median(re[keep]))

def reindex(k, c, kcol):
    f = np.zeros(len(kcol), dtype=np.int64)
    f[np.searchsorted(kcol, k)] = c
    return f

def main():
    mlr = os.path.join(DS, "ML", "ratings")
    mlt = os.path.join(DS, "ML", "tags")
    print("loading MovieLens columns...", flush=True)
    ru, rm = freqs(os.path.join(mlr, "userId")), freqs(os.path.join(mlr, "movieId"))
    tu, tm = freqs(os.path.join(mlt, "userId")), freqs(os.path.join(mlt, "movieId"))

    # ---------- (A) aligned real 3-star: round-robin shards of ratings ----------
    for key, arr in (("userId", ru), ("movieId", rm)):
        kcol = np.unique(arr)
        shards = [np.unique(arr[i::3], return_counts=True) for i in range(3)]
        F = [reindex(k, c, kcol) for k, c in shards]
        truth = float((F[0].astype(object) * F[1] * F[2]).sum())
        A = np.empty(T); G = np.empty(T)
        for t in range(T):
            rng = np.random.default_rng(9000 + t)
            re, im = ccs_rows(F, 3, 256, 64, rng)
            A[t] = abs(float(np.median(re)) - truth) / truth
            G[t] = abs(tmccs(re, im) - truth) / truth
        print(f"[3star ML {key}] truth={truth:.6g} plain mean={A.mean():.4f} med={np.median(A):.4f} "
              f"T-MCCS mean={G.mean():.4f} med={np.median(G):.4f} win={float(np.mean(G<A)):.2f}", flush=True)

    # ---------- (B) real 2-joins: CS baseline + CCS at orders p=3..5 ----------
    def cs2(R, S, w, d, seed0, truth):
        allk = np.unique(np.concatenate([R[0], S[0]]))
        posR = np.searchsorted(allk, R[0]); posS = np.searchsorted(allk, S[0])
        U = len(allk)
        E = np.empty(T)
        for t in range(T):
            rng = np.random.default_rng(seed0 + t)
            rej = np.empty(d)
            for j in range(d):
                h = rng.integers(0, w, size=U)
                s = rng.integers(0, 2, size=U) * 2 - 1   # one sign per key, shared
                crR = np.bincount(h[posR], weights=R[1] * s[posR], minlength=w)
                crS = np.bincount(h[posS], weights=S[1] * s[posS], minlength=w)
                rej[j] = float(np.sum(crR * crS))
            E[t] = abs(float(np.median(rej)) - truth) / truth
        return E

    def ccs_cross2(R, S, p, w, d, seed0, truth):
        allk = np.unique(np.concatenate([R[0], S[0]]))
        posR = np.searchsorted(allk, R[0]); posS = np.searchsorted(allk, S[0])
        U = len(allk)
        E = np.empty(T)
        for t in range(T):
            rng = np.random.default_rng(seed0 + t)
            rej = np.empty(d)
            for j in range(d):
                h = rng.integers(0, w, size=U)
                g = rng.integers(0, p, size=U)          # one root per key, shared
                ang = (2.0 * np.pi / p) * g
                crR = np.bincount(h[posR], weights=R[1] * np.cos(ang)[posR], minlength=w)
                ciR = np.bincount(h[posR], weights=R[1] * np.sin(ang)[posR], minlength=w)
                crS = np.bincount(h[posS], weights=S[1] * np.cos(ang)[posS], minlength=w)
                ciS = np.bincount(h[posS], weights=S[1] * np.sin(ang)[posS], minlength=w)
                rej[j] = float(np.sum(crR * crS + ciR * ciS))
            E[t] = abs(float(np.median(rej)) - truth) / truth
        return E

    joins = [
        (int_col(os.path.join(mlr, "userId")),  int_col(os.path.join(mlt, "userId")),  1243199075,   "ML userId"),
        (int_col(os.path.join(mlr, "movieId")), int_col(os.path.join(mlt, "movieId")), 10883253790,  "ML movieId"),
        (int_col(os.path.join(DS, "Airlines", "Origin")),     int_col(os.path.join(DS, "Airlines", "Dest")),      1922584284057, "AL Origin-Dest"),
        (int_col(os.path.join(DS, "Airlines", "CRSArrTime")), int_col(os.path.join(DS, "Airlines", "CRSDepTime")), 177521585278,  "AL Arr-Dep"),
    ]
    for R, S, truth, name in joins:
        cs = cs2(R, S, 2048, 64, 3000, truth)
        line = [f"[2join {name}] truth={truth:.6g} CS(w=2048) mean={cs.mean():.3e} med={float(np.median(cs)):.3e}"]
        for p in (3, 4, 5):
            E = ccs_cross2(R, S, p, 1024, 64, 4000 + p, truth)
            line.append(f"CCS p={p} mean={E.mean():.3e} med={float(np.median(E)):.3e}")
        print("  ".join(line), flush=True)

if __name__ == "__main__":
    main()
