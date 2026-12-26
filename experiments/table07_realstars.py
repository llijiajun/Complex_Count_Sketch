r"""Real same-key star joins at orders p = 3, 4, 5.

(A) MovieLens ratings column split into p disjoint round-robin shards
    (aligned deployment case: every shard sees the same key support).
    Keys: userId and movieId.
(B) Kasandr top-p offer categories as verticals on the user column
    (misaligned deployment case: distinct user populations per fragment).

Estimators at equal stored bytes, w=256 complex rows d=64, T=24 hash families:
  CCS       shared p-th-root sketch, plain median of the row product;
  T-MCCS    same sketch, truncated median by |Im(row)| (no extra space);
  per-edge  real Rademacher sketch, one sign hash per star edge,
            byte-matched width 2w (k-1 sign hashes per column).

Runtime on the M4 laptop: ~15 min (dominated by the Kasandr parse).
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DS = os.environ.get("CCS_DATASETS", os.path.join(REPO, "experiment", "Distributed JoinSize", "datasets"))

W, D_ROWS, T = 256, 64, 24


def ccs_star(F, p, w, rng):
    """Row real and imaginary parts of the shared-root p-star estimator."""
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
    """Per-edge real estimator: column 1 carries the product of its k-1
    incident edge signs, column i>1 carries s_{1i}. Width 2w, one double."""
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
        rng = np.random.default_rng(9500 + t)
        re, im = ccs_star(F, p, W, rng)
        A[t] = abs(float(np.median(re)) - truth) / truth
        G[t] = abs(tmccs(re, im) - truth) / truth
        rng = np.random.default_rng(9600 + t)
        est = peredge_star(F, W, rng)
        E[t] = abs(float(np.median(est)) - truth) / truth
    print(f"[{tag} p={p}] truth={truth:.6g} "
          f"CCS={A.mean():.4g} T-MCCS={G.mean():.4g} per-edge={E.mean():.4g} "
          f"(med CCS={np.median(A):.4g} TM={np.median(G):.4g} PE={np.median(E):.4g})",
          flush=True)


def reindex(k, c, kcol):
    f = np.zeros(len(kcol), dtype=np.float64)
    f[np.searchsorted(kcol, k)] = c
    return f


def ml_shards(key, p):
    arr = np.fromstring(open(os.path.join(DS, "ML", "ratings", key), "rb").read(),
                        dtype=np.int64, sep=" ")
    kcol = np.unique(arr)
    shards = [np.unique(arr[i::p], return_counts=True) for i in range(p)]
    return [reindex(k, c, kcol) for k, c in shards]


def kas_verticals(p):
    sys.path.insert(0, HERE)
    import kasandr_3star as K
    users, cats, times, U = K.load()
    cc = np.bincount(cats)
    top = np.argsort(cc)[::-1][:p]
    Fs = []
    for cv in top:
        k, c = np.unique(users[cats == cv], return_counts=True)
        f = np.zeros(U); f[k] = c
        Fs.append(f)
    return Fs


def main():
    orders = (3, 4, 5)
    mlr = os.path.join(DS, "ML", "ratings")
    for key in ("userId", "movieId"):
        arr = np.fromstring(open(os.path.join(mlr, key), "rb").read(),
                            dtype=np.int64, sep=" ")
        kcol = np.unique(arr)
        for p in orders:
            shards = [np.unique(arr[i::p], return_counts=True) for i in range(p)]
            F = [reindex(k, c, kcol) for k, c in shards]
            truth = float(np.prod(np.vstack([f + 1e-300 for f in F]), axis=0).sum())
            report(f"ML {key} aligned", truth, F, p)
    for p in orders:
        F = kas_verticals(p)
        truth = float(np.prod(np.vstack([f + 1e-300 for f in F]), axis=0).sum())
        report(f"KAS category misaligned", truth, F, p)
    print("EXP19_DONE", flush=True)


if __name__ == "__main__":
    main()
