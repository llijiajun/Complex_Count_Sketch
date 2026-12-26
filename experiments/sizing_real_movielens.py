r"""E11 -- the sizing rule on a real column (MovieLens userId).

Protocol identical to tab:sizing: true moments -> w*, d* = ceil(8 ln(1/delta)),
150 deployments at 16 B per counter, report ratio (measured over predicted
per-row variance), fail fraction (|est - F3| > eps), p95 error.
eps = 0.1, delta = 0.01.  Column: MovieLens ratings userId (D = 162,541).
"""
import os, sys
import numpy as np
REL = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REL)
import ccs

EPS, DELTA = 0.1, 0.01
DSTAR = 37
DS = os.environ.get("CCS_DATASETS", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiment", "Distributed JoinSize", "datasets")))
PER = 150

def width_rule(A, B, F3):
    T = EPS ** 2 * F3 ** 2 / 4
    return int(np.ceil((A + np.sqrt(A * A + 4 * B * T)) / (2 * T)))

def ab_from_moments(F2, F3, F4, F6):
    S2 = F2 * F4 + F3 ** 2 - 2 * F6
    S3 = (F2 ** 3 - 3 * F2 * F4 + 2 * F6) / 6
    return 4.5 * S2, 18.0 * S3

if __name__ == "__main__":
    raw = open(os.path.join(DS, "ML", "ratings", "userId"), "rb").read()
    arr = np.fromstring(raw, dtype=np.int64, sep=" ")
    U = int(arr.max()) + 1
    f = np.bincount(arr, minlength=U).astype(np.float64)
    D = int((f > 0).sum())
    F2, F3, F4, F6 = (float((f ** k).sum()) for k in (2, 3, 4, 6))
    A, B = ab_from_moments(F2, F3, F4, F6)
    w = width_rule(A, B, F3)
    pred = A / w + B / w ** 2
    print(f"MovieLens userId: D={D}, F3={F3:.4g}, w*={w}, d*={DSTAR}, "
          f"KB={w*DSTAR*16/1024:.0f}", flush=True)
    errs, rows = [], []
    for t in range(PER):
        rng = np.random.default_rng(77_000 + t)
        re, _ = ccs.f_p_rows(f, 3, w, rng, d=DSTAR)
        errs.append(abs(float(np.median(re)) - F3) / F3)
        rows.append(re)
    errs = np.array(errs); rows = np.vstack(rows)
    ratio = float(rows.var(ddof=1).mean() / pred)
    out = (D, w, DSTAR, w * DSTAR * 16 / 1024, ratio,
           float((errs > EPS).mean()), float(np.percentile(errs, 95)))
    print(f"ratio={out[4]:.3f} fail={out[5]:.4f} p95={out[6]:.3g}", flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "sizing_real_movielens.csv"), "w") as fh:
        fh.write("column,D,w,d,KB,ratio,fail,p95_err\n")
        fh.write("MovieLens userId," + ",".join(str(x) for x in out) + "\n")
    print("E11_DONE", flush=True)
