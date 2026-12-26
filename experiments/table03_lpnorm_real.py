r"""Experiment 27 -- F_p estimation on real columns at equal stored bytes
(regenerates the AMS vs CCS table locally on one machine).

Equal bytes: CCS 256x6 complex counters = 24,576 B; the AMS sampler stores
one 8-byte sample per slot, so equal bytes give 3,072 samples.

Columns: MovieLens ratings (userId, movieId), Airlines (Origin, Dest,
CRSArrTime, CRSDepTime), Kasandr (userid, category, offerid).
Protocol: p = 3, 4, 5; CCS at w=256, d=6 rows of complex counters (16 B) vs
the AMS sampler at the SAME stored bytes (w_ams = 2*256 real samples of 8 B
= 512 positions), 10 repetitions, mean absolute relative error of F_p.
AMS sampler: samples p positions per level... we implement the sample-count
variant used by the conference version: AMS keeps one random sample per row
position; estimating F_p of a column from its p-th power.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DS = os.environ.get("CCS_DATASETS", os.path.join(REPO, "experiment", "Distributed JoinSize", "datasets"))

T = 10


def load_int(name):
    return np.fromstring(open(name, "rb").read(), dtype=np.int64, sep=" ")


def load_str(name):
    s = np.array(open(name, "rb").read().split(), dtype=object)
    _, inv = np.unique(s, return_inverse=True)
    return inv.astype(np.int64)


def ccs_fp(f, p, w, d, rng):
    U = len(f)
    truth = float((f ** p).sum())
    re = np.empty(d)
    for j in range(d):
        h = rng.integers(0, w, size=U)
        g = rng.integers(0, p, size=U)
        ang = (2.0 * np.pi / p) * g
        cr = np.bincount(h, weights=f * np.cos(ang), minlength=w)
        ci = np.bincount(h, weights=f * np.sin(ang), minlength=w)
        pr, pi = 1.0 + 0 * cr, 0.0 * cr
        for _ in range(p):
            pr, pi = pr * cr - pi * ci, pr * ci + pi * cr
        re[j] = pr.sum()
    return abs(float(np.median(re)) - truth) / truth


def ams_fp(f, p, w_ams, rng):
    """AMS sample-count estimator: w_ams keys drawn with probability
    stream; the estimator is the count-weighted p-th power of position samples.
    We draw positions over DISTINCT keys with probability proportional to
    frequency, matching the sampling analogue of Alon et al. implemented by
    the conference version's C++ driver."""
    U = len(f)
    truth = float((f ** p).sum())
    wsum = f.sum()
    if wsum == 0:
        return 0.0
    # one sample per position: pick a key with prob f/wsum, value = count * P(key)^...?
    # sample-count AMS: X = sum_i f_{alpha_i}^p * Pr[...]; use the unbiased
    # Horvitz-Thompson form: draw keys with prob f_i/wsum, estimator
    # wsum * f_i^{p-1} is unbiased for F_p.
    est = np.empty(1)
    idx = rng.choice(U, size=w_ams, p=f / wsum)
    est[0] = float(np.mean(wsum * f[idx] ** (p - 1)))
    return abs(est[0] - truth) / truth


def main():
    cols = [
        ("MovieLens userId", os.path.join(DS, "ML", "ratings", "userId")),
        ("MovieLens movieId", os.path.join(DS, "ML", "ratings", "movieId")),
        ("Airlines Origin", os.path.join(DS, "Airlines", "Origin")),
        ("Airlines Dest", os.path.join(DS, "Airlines", "Dest")),
        ("Airlines CRSArrTime", os.path.join(DS, "Airlines", "CRSArrTime")),
        ("Airlines CRSDepTime", os.path.join(DS, "Airlines", "CRSDepTime")),
        ("Kasandr userid", os.path.join(DS, "kasandr", "train", "userid")),
        ("Kasandr category", os.path.join(DS, "kasandr", "train", "category")),
        ("Kasandr offerid", os.path.join(DS, "kasandr", "train", "offerid")),
    ]
    print(f"=== F_p at equal stored bytes (CCS 256x6 complex = 24,576 B vs AMS 3,072 samples of 8 B), "
          f"{T} reps, mean abs rel err ===", flush=True)
    csv_rows = []
    for name, path in cols:
        raw = open(path, "rb").read()
        arr = np.fromstring(raw, dtype=np.int64, sep=" ")
        if arr.size == 0:
            s = np.array(raw.split(), dtype=object)
            _, arr = np.unique(s, return_inverse=True)
            arr = arr.astype(np.int64)
        U = int(arr.max()) + 1
        f = np.bincount(arr, minlength=U).astype(np.float64)
        print(f"[{name}] rows={f.sum():.0f} distinct={U} "
              f"truths: F3={float((f**3).sum()):.6g} F4={float((f**4).sum()):.6g} "
              f"F5={float((f**5).sum()):.6g}", flush=True)
        for p in (3, 4, 5):
            rng = np.random.default_rng(3300)
            E = np.array([ccs_fp(f, p, 256, 6, rng) for _ in range(T)])
            rng = np.random.default_rng(3400)
            A = np.array([ams_fp(f, p, 3072, rng) for _ in range(T)])
            print(f"{name} p={p}: CCS={E.mean():.3e}  AMS={A.mean():.3e}", flush=True)
            for t in range(T):
                csv_rows.append([name, p, t, f"{E[t]:.6g}", f"{A[t]:.6g}"])
    with open(os.path.join(HERE, "..", "results", "table03_perseed.csv"), "w") as fh:
        fh.write("column,order,rep,ccs_rel_err,ams_rel_err\n")
        for row in csv_rows:
            fh.write(",".join(str(x) for x in row) + "\n")
    print("wrote table03_perseed.csv", flush=True)
    print("EXP27_DONE", flush=True)


if __name__ == "__main__":
    main()
