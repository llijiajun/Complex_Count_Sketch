r"""Figure 2 -- misalignment at fixed frequency multisets (formal rerun).

For each (alpha, L) we build R = 10 INDEPENDENT layouts.  Every layout keeps
the frequency MULTISET of each column exactly the truncated Zipf(alpha)
vector: round(L*H) of the H = 40 heavy keys are selected (fixed count, not a
per-key coin) and swapped pairwise with distinct light keys drawn without
replacement, so the multiset is preserved by construction
(assert(sorted(g) == sorted(f))).  Swapping (rather than accumulate-and-zero)
also preserves the heavy keys' identities across columns.

Per layout we compute the exact pairwise measure Psi = sum Mix^2 / (2 J^2),
the truth J, and the CCS 3-star error over 24 hash families (w=256, d=64,
median over rows, mean over families).  Across the R layouts we report the
mean error and its range, separating layout-to-layout variation from the
hashing variation inside one layout.

Output: one line per (alpha, L, layout) with mean_err, psi, J, written to
results/figure2_misalignment.txt; the summary and the log-scale Spearman
rank correlation between error and Psi are printed.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
D, N, H = 2000, 2_000_000, 40
W, DROWS, T, R = 256, 64, 24, 10
ALPHAS = (0.8, 1.5)
LS = (0.0, 0.25, 0.5, 0.75, 1.0)


def base_freq(alpha):
    w = np.arange(1, D + 1, dtype=np.float64) ** (-alpha)
    return (w / w.sum() * N).round()


def swap_layout(f, L, rng):
    """Move round(L*H) heavy keys to distinct light keys by pairwise swap."""
    g = f.copy()
    heavy = np.arange(H)
    light = np.arange(H, D)
    n_move = int(round(L * H))
    if n_move == 0:
        return g
    src = rng.choice(heavy, size=n_move, replace=False)
    dst = rng.choice(light, size=n_move, replace=False)
    g[src], g[dst] = g[dst].copy(), g[src].copy()
    assert np.array_equal(np.sort(g), np.sort(f)), "multiset not preserved"
    return g


def truth_and_psi(cols):
    fa = np.stack(cols)
    pa = fa.prod(axis=0)
    J = float(pa.sum())
    PiSum = (fa[:, None, :] + fa[:, :, None]).prod(axis=0)
    Mix = PiSum - np.outer(pa, np.ones(D)) - np.outer(np.ones(D), pa)
    np.fill_diagonal(Mix, 0.0)
    psi = float((Mix ** 2).sum() / 2 / (2 * J ** 2))
    return J, psi


def star_error(cols, seed0):
    U = D
    J = float((cols[0] * cols[1] * cols[2]).sum())
    E = np.empty(T)
    for t in range(T):
        rng = np.random.default_rng(seed0 + t)
        re = np.empty(DROWS)
        for j in range(DROWS):
            h = rng.integers(0, W, size=U)
            ang = (2.0 * np.pi / 3) * rng.integers(0, 3, size=U)
            gr, gi = np.cos(ang), np.sin(ang)
            pr, pi = np.ones(W), np.zeros(W)
            for f in cols:
                cr = np.bincount(h, weights=f * gr, minlength=W)
                ci = np.bincount(h, weights=f * gi, minlength=W)
                pr, pi = pr * cr - pi * ci, pr * ci + pi * cr
            re[j] = pr.sum()
        E[t] = abs(float(np.median(re)) - J) / J
    return float(E.mean())


def main():
    out = []
    print(f"# figure 2 formal rerun: swap layouts, R={R} layouts per cell, "
          f"{T} families, w={W}, d={DROWS}, N={N}, D={D}")
    for alpha in ALPHAS:
        f = base_freq(alpha)
        for L in LS:
            errs, psis = [], []
            for r in range(R):
                lrng = np.random.default_rng(424242 + 1000 * int(100 * alpha) + 97 * r)
                cols = [f, swap_layout(f, L, lrng), swap_layout(f, L, lrng)]
                J, psi = truth_and_psi(cols)
                err = star_error(cols, 555000 + r * 1000)
                errs.append(err); psis.append(psi)
                out.append(f"alpha={alpha} L={L} layout={r} "
                           f"mean_err={err:.6g} psi={psi:.6g} J={J:.6g}")
            e = np.array(errs)
            print(f"alpha={alpha} L={L}: mean_err={e.mean():.4g} "
                  f"range=[{e.min():.4g}, {e.max():.4g}] psi_mean={np.mean(psis):.4g}",
                  flush=True)
    # overall rank correlation on the per-layout points
    errs = np.array([float(l.split("mean_err=")[1].split()[0]) for l in out])
    psis = np.array([float(l.split("psi=")[1].split()[0]) for l in out])
    rho, _ = spearmanr(np.log(errs), np.log(psis))
    print(f"Spearman(log err, log psi) over {len(out)} layout points: rho={rho:.3f}")
    with open(os.path.join(RES, "figure2_misalignment.txt"), "w") as fh:
        fh.write("# figure 2 formal rerun: swap layouts, R=%d per cell, %d families\n" % (R, T))
        fh.write("\n".join(out) + "\n")
        fh.write(f"# spearman_log = {rho:.4f}\n")
    print("FIGURE2_DONE", flush=True)


if __name__ == "__main__":
    main()
