r"""Ganguly's 2004 arrangement vs CCS at equal stored bytes (Section 5.1).

Both methods get 16,384 complex counters (256 KB at 16 B each):
  CCS      w = 256 buckets x d = 64 rows, median over rows of Re(sum C^p)
  Ganguly  B = 256 buckets x s1 = 64 independent copies, mean over copies of
           Re(Z^p), one shared (h, g) per copy  (his Sec. 3.1 / Thm. 4)
Datasets: uniform, Zipf 1.1, Zipf 1.5 (D = 10^4, N = 10^7) and the MovieLens
userId and movieId columns. Orders p = 3, 4. Ten seeds per cell (seed0 = 6000),
median relative error reported. The point of the comparison is whether the
ordering between the two arrangements is distribution-independent; it is not.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
D, N = 10_000, 10_000_000
SEED0, TRIALS = 6000, 10


def col_dataset(name):
    if name.startswith("ML"):
        DS = os.environ.get("CCS_DATASETS", os.path.abspath(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..",
            "experiment", "Distributed JoinSize", "datasets")))
        key = "userId" if name == "ML-userId" else "movieId"
        path = os.path.join(DS, "ML", "ratings", key)
        v = np.loadtxt(path, dtype=np.int64)
        k, c = np.unique(v, return_counts=True)
        return k, c.astype(np.float64)
    rng = np.random.default_rng(7)
    a = rng.integers(0, D, size=N)
    if name != "uniform":
        alpha = float(name[4:])
        wts = np.arange(1, D + 1) ** (-alpha)
        a = rng.choice(D, size=N, p=wts / wts.sum())
    k, c = np.unique(a, return_counts=True)
    return k, c.astype(np.float64)


def ganguly_err(k, c, p, B, s1, seed0):
    U = len(k)
    truth = float((c ** p).sum())
    errs = np.empty(TRIALS)
    for t in range(TRIALS):
        rng = np.random.default_rng(seed0 + t)
        est = 0.0
        for _ in range(s1):
            ang = (2.0 * np.pi / p) * rng.integers(0, p, size=U)
            hb = rng.integers(0, B, size=U)
            zr = np.bincount(hb, weights=c * np.cos(ang), minlength=B)
            zi = np.bincount(hb, weights=c * np.sin(ang), minlength=B)
            pr, pi = zr.copy(), zi.copy()
            for _ in range(p - 1):
                pr, pi = pr * zr - pi * zi, pr * zi + pi * zr
            est += pr.sum()
        est /= s1
        errs[t] = abs(est - truth) / truth
    return errs


def ccs_err(k, c, p, w, d, seed0):
    U = len(k)
    truth = float((c ** p).sum())
    E = np.empty(TRIALS)
    for t in range(TRIALS):
        rng = np.random.default_rng(seed0 + t)
        re = np.empty(d)
        for j in range(d):
            ang = (2.0 * np.pi / p) * rng.integers(0, p, size=U)
            h = rng.integers(0, w, size=U)
            cr = np.bincount(h, weights=c * np.cos(ang), minlength=w)
            ci = np.bincount(h, weights=c * np.sin(ang), minlength=w)
            X = (cr + 1j * ci) ** p
            re[j] = X.real.sum()
        E[t] = abs(float(np.median(re)) - truth) / truth
    return E


def main():
    rows = []
    for name in ("uniform", "zipf1.1", "zipf1.5", "ML-userId", "ML-movieId"):
        k, c = col_dataset(name)
        for p in (3, 4):
            g = ganguly_err(k, c, p, 256, 64, SEED0)
            e = ccs_err(k, c, p, 256, 64, SEED0)
            gm, em = float(np.median(g)), float(np.median(e))
            rows.append((name, p, em, gm))
            print(f"{name:<12} p={p}: CCS={em:.4g}  Ganguly={gm:.4g}  "
                  f"ratio CCS/Ganguly={em / gm:.3g}", flush=True)
    print("GANGULY_EQUAL_BYTES_DONE", flush=True)


if __name__ == "__main__":
    main()
