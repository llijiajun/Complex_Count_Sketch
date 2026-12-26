r"""Experiment 3 -- T-MCCS vs original CCS (plain median): absolute errors
(Table 5, p=3,4,5) plus 95% bootstrap CIs on the ratio of means and paired
sign tests (Wilson intervals on win rates). 1000 trials, same protocol and
seed base as tmccs_estimators.py detail mode."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module
import numpy as np

m = import_module("tmccs_estimators")
D, N, w, d = 1000, 100_000, 256, 64

def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z*z/n
    c = (p + z*z/(2*n)) / den
    hw = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return c - hw, c + hw

def main():
    for p in (3, 4, 5):
        print(f"--- p={p} ---")
        for a in (0.0, 0.5, 0.8, 1.0, 1.1, 1.5, 2.0):
            freq = m.make_freq(D, N, a, seed=12345)
            truth = float(np.sum(freq ** p))
            A = np.empty(1000); G = np.empty(1000)
            for t in range(1000):
                re, im_row, _ = m.ccs_row_stats(freq, p, w, d, 1000 + t)
                A[t] = abs(float(np.median(re)) - truth) / truth
                q1, q3 = np.percentile(im_row, [25, 75])
                keep = np.nonzero(im_row <= q3 + 1.5 * (q3 - q1))[0]
                if len(keep) < d // 2: keep = np.argsort(im_row)[: d // 2]
                G[t] = abs(float(np.median(re[keep])) - truth) / truth
            wins = int((G < A).sum())
            wlo, whi = wilson(wins, 1000)
            rng_bs = np.random.default_rng(1)
            means = np.array([G[b].mean() / A[b].mean() for b in
                              (rng_bs.integers(0, 1000, 1000) for _ in range(2000))])
            print(f"a={a:.1f}: plain={A.mean():.4e} tmccs={G.mean():.4e} "
                  f"ratio_of_means={means.mean():.3f} "
                  f"ci95=[{np.percentile(means,2.5):.3f},{np.percentile(means,97.5):.3f}] "
                  f"win={wins}/1000 wilson=[{wlo:.3f},{whi:.3f}]", flush=True)

if __name__ == "__main__":
    main()
