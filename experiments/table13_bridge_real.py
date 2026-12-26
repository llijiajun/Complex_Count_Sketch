r"""Experiment 20 -- general (non-star) joins with bridge tables on real data
(paper Table 13).

A chain A (join a) B (join b) C has J = sum_{a,b} fA(a) fB(a,b) fC(b).
The bridge sketch is indexed by the sum of the two key hashes with the
product sign g(a) g(b); the sides align by circular convolution, so the row
message is R = sum_u B[u] * (A convolved with C)[u]  (Section multi-way).

Real instances:
  (a) Airlines 10M flights: origin-airport marginal (join Origin) x flights
      bridge x dest-airport marginal (join Dest).
  (b) Kasandr 15.8M offer impressions: user marginal (join userid) x offers
      bridge x category marginal (join category).

Estimators, 24 hash families, w=256 buckets per side (CCS p=2 shared root is
the order-2 instance and coincides in distribution with per-edge Fast-AGMS):
  bridge      R = sum_u B[u] (A * C)[u]      (this paper, unbiased);
  unaligned   sum_s A[s] C[s]                (biased control: no bridge).
Truths by exact enumeration over the bridge table.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DS = os.environ.get("CCS_DATASETS", os.path.join(REPO, "experiment", "Distributed JoinSize", "datasets"))

W, T = 256, 24


def convolve(a, b):
    return np.fft.irfft(np.fft.rfft(a) * np.fft.rfft(b), len(a))


def rows_once(Fa, Fb, pairs, w=W, seed=0):
    rng = np.random.default_rng(seed)
    kl, kr, cnt = pairs
    hA = rng.integers(0, w, size=len(Fa)); gA = rng.integers(0, 2, size=len(Fa)) * 2 - 1
    hB = rng.integers(0, w, size=len(Fb)); gB = rng.integers(0, 2, size=len(Fb)) * 2 - 1
    A = np.bincount(hA, weights=Fa * gA, minlength=w)
    C = np.bincount(hB, weights=Fb * gB, minlength=w)
    pos = (hA[kl] + hB[kr]) % w
    Bsk = np.bincount(pos, weights=cnt * (gA[kl] * gB[kr]), minlength=w)
    return A, C, Bsk


def truth_chain(Fa, Fb, pairs):
    kl, kr, cnt = pairs
    return float((cnt * Fa[kl] * Fb[kr]).sum())


def run_instance(tag, Fa, Fb, pairs, d=64):
    """d independent rows per hash family, median over rows, T families."""
    truth = truth_chain(Fa, Fb, pairs)
    Eb = np.empty(T); En = np.empty(T)
    for t in range(T):
        Rm = np.empty(d); Nv = np.empty(d)
        for j in range(d):
            A, C, B = rows_once(Fa, Fb, pairs, seed=7700 + 100 * t + j)
            Rm[j] = float((B * convolve(A, C)).sum())
            Nv[j] = float((A * C).sum())
        Eb[t] = abs(float(np.median(Rm)) - truth) / truth
        En[t] = abs(float(np.median(Nv)) - truth) / truth
    print(f"[{tag}] truth={truth:.6g}  bridge d={d}: mean={Eb.mean():.4g} "
          f"med={np.median(Eb):.4g}   unaligned-control mean={En.mean():.4g} "
          f"med={np.median(En):.4g}",
          flush=True)


def load_int(name):
    return np.fromstring(open(name, "rb").read(), dtype=np.int64, sep=" ")


def load_str(name):
    s = np.array(open(name, "rb").read().split(), dtype=object)
    _, inv = np.unique(s, return_inverse=True)
    return inv.astype(np.int64)


def pairs_of(a, b, Ua, Ub):
    key = a * Ub + b
    uk, uc = np.unique(key, return_counts=True)
    return (uk // Ub).astype(np.int64), (uk % Ub).astype(np.int64), uc.astype(np.float64)


def main():
    import sys as _s
    # ---- Airlines ----
    d = os.path.join(DS, "Airlines")
    print("loading Airlines columns...", flush=True)
    ori = load_str(os.path.join(d, "Origin"))
    des = load_str(os.path.join(d, "Dest"))
    Ua = int(max(ori.max(), des.max())) + 1
    Fa = np.bincount(ori, minlength=Ua).astype(np.float64)
    Fb = np.bincount(des, minlength=Ua).astype(np.float64)
    run_instance("Airlines origin <> flights <> dest", Fa, Fb, pairs_of(ori, des, Ua, Ua))

    # ---- Kasandr ----
    print("loading Kasandr (exp2 loader)...", flush=True)
    sys.path.insert(0, HERE)
    import kasandr_3star as K
    users, cats, times, Uu = K.load()
    Uc = int(cats.max()) + 1
    Fu = np.bincount(users, minlength=Uu).astype(np.float64)
    Fc = np.bincount(cats, minlength=Uc).astype(np.float64)
    run_instance("Kasandr users <> offers <> categories", Fu, Fc, pairs_of(users, cats, Uu, Uc))
    print("EXP20_DONE", flush=True)


if __name__ == "__main__":
    main()
