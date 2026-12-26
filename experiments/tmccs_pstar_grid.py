r"""
04_tmccs_pstar.py — T-MCCS 用于 p-star join 的验证
================================================================================
论文对应 (papers/exp.tex §5.3 末段 "T-MCCS degrades gracefully and carries
over to p-star joins"):
  * "at p=3 it cuts the relative error to 0.67x for all-Zipfian columns and
    0.60x for Zipfian 1.5, never exceeding 1.04x on uniform combinations"
      -> 直接运行本脚本(无参数), 6 个组合的 G/A 列:
         z1-z1-z1 = 0.669 -> 0.67x, z2-z2-z2 = 0.596 -> 0.60x,
         uniform 组合最大 G/A = 1.039 -> 1.04x
  * 机制: p 列各建 CCS(同 h/g), 逐桶复数相乘再按行求和 R_j
    (论文 Algorithm \label{alg:join}), T-MCCS 按 |Im(R_j)| Tukey 截断。
运行: python3 04_tmccs_pstar.py   # ~16 秒(6 组合 x 1000 次)
"""
"""
T-MCCS 在 p-star join 估计上的验证。

p-star join: p 列数据各自建 CCS, 用相同的 h 与 g, 逐桶相乘后按行求和:
    R_j = sum_s prod_i CCS_i[j][s]
真值 = sum_alpha prod_i f^i_alpha
估计量 = median_j Re(R_j)          (论文 Algorithm alg:join)
T-MCCS = 先按 |Im(R_j)| 做 Tukey 截断再取 median
"""
import numpy as np

D, N = 1000, 100_000


def make_freq(D, N, alpha, seed):
    rng = np.random.default_rng(seed)
    if alpha == 0.0:
        items = rng.integers(0, D, size=N)
    else:
        wts = np.arange(1, D + 1, dtype=np.float64) ** (-alpha)
        wts /= wts.sum()
        items = rng.choice(D, size=N, p=wts)
    return np.bincount(items, minlength=D).astype(np.float64)


def pstar_rows(freqs, p, w, d, seed):
    """freqs: list of p frequency vectors(同一元素空间). 返回 (re, im) 各 d 维.

    注意: 每一行 j 使用独立的哈希函数 (h_j, g_j); 但在同一行内,
    p 个列共用同一组 (h_j, g_j) -- 这正是 p-star join 可估计的前提.
    """
    rng = np.random.default_rng(seed)
    D = len(freqs[0])

    re = np.empty(d)
    im = np.empty(d)
    for j in range(d):
        buckets = rng.integers(0, w, size=D)      # 行 j 的 h_j
        seeds = rng.integers(0, p, size=D)        # 行 j 的 g_j
        ang = 2.0 * np.pi * seeds / p
        g_re, g_im = np.cos(ang), np.sin(ang)

        prod_re = np.ones(w)
        prod_im = np.zeros(w)
        for i in range(p):
            f = freqs[i]
            cr = np.bincount(buckets, weights=f * g_re, minlength=w)
            ci = np.bincount(buckets, weights=f * g_im, minlength=w)
            new_re = prod_re * cr - prod_im * ci
            new_im = prod_re * ci + prod_im * cr
            prod_re, prod_im = new_re, new_im
        s = prod_re.sum() + 1j * prod_im.sum()
        re[j] = s.real
        im[j] = abs(s.imag)
    return re, im


def eval_pstar(freqs, w, d, n_trials, base_seed=2000):
    p = len(freqs)
    truth = float(np.sum(np.prod(np.vstack(freqs), axis=0)))
    A, G, B, Dd, wins, shifts = [], [], [], [], [], []
    for t in range(n_trials):
        re, im = pstar_rows(freqs, p, w, d, base_seed + t)
        a = float(np.median(re))
        q1, q3 = np.percentile(im, [25, 75])
        thr = q3 + 1.5 * (q3 - q1)
        keep = np.nonzero(im <= thr)[0]
        if len(keep) < d // 2:
            keep = np.argsort(im)[: d // 2]
        g = float(np.median(re[keep]))
        b = float(np.median(re[np.argsort(im)[: int(round(d * 0.8))]]))
        rng = np.random.default_rng(base_seed + t + 999_999)
        dk = rng.permutation(d)[: int(round(d * 0.8))]
        dd = float(np.median(re[dk]))
        ea = abs(a - truth) / truth
        eg = abs(g - truth) / truth
        A.append(ea); G.append(eg)
        B.append(abs(b - truth) / truth); Dd.append(abs(dd - truth) / truth)
        wins.append(eg < ea)        # 必须比较误差, 而不是估计值本身
        shifts.append(g - a)        # 截断对估计值的方向性影响
    A, G, B, Dd = map(np.array, (A, G, B, Dd))
    return dict(truth=truth, A=A.mean(), G=G.mean(), B=B.mean(), D=Dd.mean(),
                G_ratio=G.mean() / A.mean(), D_ratio=Dd.mean() / A.mean(),
                win=float(np.mean(wins)), shift=float(np.mean(shifts)) / truth,
                biasA=float((A * np.sign(shifts[:len(A)]) if False else 0)),
                medA=float(np.median(A)), medG=float(np.median(G)))


print(f"{'combo':>26} {'A plain':>11} {'G tukey':>11} {'B .2':>11} {'D rand':>11} | "
      f"{'G/A':>6} {'D/A':>6} {'G<A':>5} | {'med(A)':>9} {'med(G)':>9} | {'shift':>8}")
combos = [
    [(0.0, 'u'), (0.0, 'u'), (0.0, 'u')],
    [(0.0, 'u'), (0.0, 'u'), (1.1, 'z1')],
    [(0.0, 'u'), (1.1, 'z1'), (1.1, 'z1')],
    [(0.0, 'u'), (1.1, 'z1'), (1.5, 'z2')],
    [(1.1, 'z1'), (1.1, 'z1'), (1.1, 'z1')],
    [(1.5, 'z2'), (1.5, 'z2'), (1.5, 'z2')],
]
for ci, combo in enumerate(combos):
    freqs = [make_freq(D, N, a, seed=500 + 7 * ci + k) for k, (a, _) in enumerate(combo)]
    r = eval_pstar(freqs, w=256, d=64, n_trials=1000)
    name = "-".join(t for _, t in combo)
    print(f"{name:>26} {r['A']:>11.3e} {r['G']:>11.3e} {r['B']:>11.3e} {r['D']:>11.3e} | "
          f"{r['G_ratio']:>6.3f} {r['D_ratio']:>6.3f} {r['win']:>5.2f} | "
          f"med {r['medA']:>9.3e} {r['medG']:>9.3e} | shift {r['shift']:>+8.2e}")
