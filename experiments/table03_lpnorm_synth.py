r"""Experiment 28 -- F_p estimation on synthetic columns at equal stored bytes
Companion of table03_lpnorm_real.py: same protocol on the synthetic streams
(uniform, zipf1.1, zipf1.5, mixture) over D=10^4 keys, N=10^7 draws.
CCS at w=256, d=6 rows (24,576 B) vs the AMS sampler at 3,072 samples of
8 B (24,576 B), 10 repetitions, mean absolute relative error of F_p.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from table03_lpnorm_real import ccs_fp, ams_fp

D, N = 10_000, 10_000_000
T = 10


def gen(name, seed):
    rng = np.random.default_rng(seed)
    if name == "uniform":
        draws = rng.integers(0, D, size=N)
    elif name == "mix":
        a1 = rng.integers(0, D, size=N // 2)
        wts = np.arange(1, D + 1) ** (-1.1)
        a2 = rng.choice(D, size=N - N // 2, p=wts / wts.sum())
        draws = np.concatenate([a1, a2])
    else:
        wts = np.arange(1, D + 1) ** (-float(name[4:]))
        draws = rng.choice(D, size=N, p=wts / wts.sum())
    k, c = np.unique(draws, return_counts=True)
    f = np.zeros(D)
    f[k] = c
    return f


if __name__ == "__main__":
    print(f"=== synthetic F_p at equal stored bytes (CCS 256x6 = 24,576 B vs "
          f"AMS 3,072 samples of 8 B), {T} reps, mean abs rel err ===", flush=True)
    for name in ("uniform", "zipf1.1", "zipf1.5", "mix"):
        f = gen(name, seed=2800)
        for p in (3, 4, 5):
            rng = np.random.default_rng(3300)
            E = np.array([ccs_fp(f, p, 256, 6, rng) for _ in range(T)])
            rng = np.random.default_rng(3400)
            A = np.array([ams_fp(f, p, 3072, rng) for _ in range(T)])
            print(f"{name} p={p}: CCS={E.mean():.3e}  AMS={A.mean():.3e}", flush=True)
    print("EXP28_DONE", flush=True)
