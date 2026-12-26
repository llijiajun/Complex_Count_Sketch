r"""Experiment 32 -- (w, d, p, alpha) sweep of the truncated-to-plain ratio.

Backs the artifact sentence in the T-MCCS section: "Across the (w, d, p,
alpha) sweep of this workload archived with the artifact, the
truncated-to-plain ratio stays near or below one."

Same workload and protocol as Table 5 (exp3_tmccs_stats.py): D = 1000 keys,
N = 100000 stream, Zipf(alpha) frequencies from make_freq(seed=12345),
row estimates X_j = Re(sum_s C[j,s]^p) from ccs_row_stats, T-MCCS = Tukey
fence Q3 + 1.5 IQR on |Im(X_j)| keeping >= half the rows.  The sweep adds
w in {64, 256, 1024} and d in {32, 64} around the Table 5 configuration
(w = 256, d = 64), 300 trials per configuration, ratio of mean errors
T-MCCS over plain median as in exp3.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module
import numpy as np

m = import_module("tmccs_estimators")

ALPHAS = (0.0, 0.5, 0.8, 1.0, 1.1, 1.5, 2.0)
PS = (3, 4, 5)
WS = (64, 256, 1024)
DS = (32, 64)
TRIALS = 300


def main():
    print(f"# (w,d,p,alpha) sweep, D=1000 N=100000, {TRIALS} trials, "
          f"ratio = mean err(T-MCCS)/mean err(plain)")
    for a in ALPHAS:
        freq = m.make_freq(1000, 100_000, a, seed=12345)
        truth = float(np.sum(freq ** 4))          # only used per p below
        for p in PS:
            truth = float(np.sum(freq ** p))
            for w in WS:
                for d in DS:
                    A = np.empty(TRIALS); G = np.empty(TRIALS)
                    for t in range(TRIALS):
                        re, im_row, _ = m.ccs_row_stats(freq, p, w, d, 1000 + t)
                        A[t] = abs(float(np.median(re)) - truth) / truth
                        q1, q3 = np.percentile(im_row, [25, 75])
                        keep = np.nonzero(im_row <= q3 + 1.5 * (q3 - q1))[0]
                        if len(keep) < d // 2:
                            keep = np.argsort(im_row)[: d // 2]
                        G[t] = abs(float(np.median(re[keep])) - truth) / truth
                    ratio = G.mean() / A.mean()
                    print(f"a={a:<3} p={p} w={w:<5} d={d:<3} "
                          f"plain={A.mean():.3e} tmccs={G.mean():.3e} "
                          f"ratio={ratio:.3f}")
    print("EXP32_DONE")


if __name__ == "__main__":
    main()
