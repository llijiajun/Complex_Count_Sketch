r"""
tmccs_estimators.py — T-MCCS 截断中位数估计器验证
================================================================================
论文对应 (papers/exp.tex §5.3 "Truncated Median Estimator", \label{sec:tmccs-exp}):
  * Table 5 / \label{tab:tmccs}: "Relative error of the truncated median
    estimators, normalized by the plain median (lower is better);
    w=256, d=64, 1000 runs."
      -> 运行模式: detail  (14 行 = 7 个 alpha x p in {3,5})
         列对应: A=Plain median(分母), G=T-MCCS(Tukey, 论文列1),
                 B=|Im|固定20%(论文列2 Fixed_20), D=随机20%(论文列3 Rand_20)
         论文值 = G/A, B/A, D/A(需自行相除, 脚本打印了 B/A G/A 但 D/A 未打印,
         run_all.py 里会算)
  * §5.3 "T-MCCS improves accuracy on skewed data" 的绝对误差数字:
    plain 2.22/0.306/0.023 (x1e-3, alpha=1.1/1.5/2.0, p=3),
    T-MCCS 1.52/0.176/0.011, 降幅 32%/43%/54%, 胜率 78%/85%
  * §5.3 "T-MCCS degrades gracefully..." 段: 54 配置扫描
      -> 运行模式: robust  (w x d x p = 3x2x3=18 组 x 3 alpha, 500 次/组)
运行: python3 03_tmccs_estimators.py detail   # ~25 秒(14 配置 x 1000 次)
      python3 03_tmccs_estimators.py robust   # ~2 分钟(54 配置 x 500 次)
      python3 03_tmccs_estimators.py sweep    # 参数扫描(历史存档, ~10 分钟)
"""
"""
T-MCCS (Truncated Median CCS) 有效性验证

目的: 独立复现论文中的 CCS 估计量, 检验 "按 |Im| 截断后再取中位数" 是否真的
比普通的 median-of-rows 更准。

核心对照 (同样是 d 行草图、同样空间, 只改估计器):
  A. Plain-Median      : median_j Re(X_j)                -- 论文原估计量
  B. T-MCCS(|Im| row)  : 丢掉 |Im(X_j)| 最大的 f 比例行, 再取 median   -- 待验证方法
  C. T-MCCS(bucket)    : 丢掉 sum_s|Im(C[j,s]^p)| 最大的 f 比例行
  D. Rand-Trunc        : 随机丢掉同样行数再取 median      -- 关键对照(排除"少用行"的影响)
  E. Best-Trunc(oracle): 丢掉 |Re(X_j)-F| 最大的 f 比例行  -- 上界(作弊, 只看天花板)

若 B > A 但 B ≈ D, 说明截断的收益只来自"少用了行", |Im| 信号无价值。
"""
import numpy as np
import json
import sys

rng_global = np.random.default_rng(0)


def make_freq(D, N, alpha, seed):
    """生成 D 个不同元素的频数向量, 总长 N, Zipf(alpha)。alpha=0 即均匀。"""
    rng = np.random.default_rng(seed)
    if alpha == 0.0:
        items = rng.integers(0, D, size=N)
    else:
        w = np.arange(1, D + 1, dtype=np.float64) ** (-alpha)
        w /= w.sum()
        items = rng.choice(D, size=N, p=w)
    return np.bincount(items, minlength=D).astype(np.float64)


def ccs_row_stats(freq, p, w, d, seed):
    """
    单次 CCS 构建: 返回 (re_ests, im_row, im_bucket)
      re_ests[j]   = Re( sum_s C[j,s]^p )
      im_row[j]    = | Im( sum_s C[j,s]^p ) |
      im_bucket[j] = sum_s | Im( C[j,s]^p ) |
    """
    rng = np.random.default_rng(seed)
    items = np.nonzero(freq)[0]
    f = freq[items]
    D = len(items)

    buckets = rng.integers(0, w, size=(d, D))
    seeds = rng.integers(0, p, size=(d, D))
    ang = 2.0 * np.pi * seeds / p
    g_re, g_im = np.cos(ang), np.sin(ang)

    re_ests = np.empty(d)
    im_row = np.empty(d)
    im_bucket = np.empty(d)
    for j in range(d):
        wr = f * g_re[j]
        wi = f * g_im[j]
        b = buckets[j]
        re = np.bincount(b, weights=wr, minlength=w)
        im = np.bincount(b, weights=wi, minlength=w)
        c = re + 1j * im
        cp = c ** p
        s = cp.sum()
        re_ests[j] = s.real
        im_row[j] = abs(s.imag)
        im_bucket[j] = np.abs(cp.imag).sum()
    return re_ests, im_row, im_bucket


def median_of(re, keep_idx):
    return float(np.median(re[keep_idx]))


def eval_config(freq, p, w, d, f_trunc, n_trials, base_seed=1000):
    truth = float(np.sum(freq.astype(np.float64) ** p))
    n_keep = max(1, int(round(d * (1 - f_trunc))))

    keys = ["A", "B", "C", "D", "E", "F", "G", "H", "I"]
    res = {k: [] for k in keys}
    signed = {k: [] for k in keys}   # 有符号相对偏差
    diag_im, diag_err = [], []

    for t in range(n_trials):
        seed = base_seed + t
        re, im_row, im_bucket = ccs_row_stats(freq, p, w, d, seed)
        err_abs = np.abs(re - truth)

        keep_all = np.arange(d)
        keep_B = np.argsort(im_row)[:n_keep]
        keep_C = np.argsort(im_bucket)[:n_keep]
        rng = np.random.default_rng(seed + 7_000_000)
        keep_D = rng.permutation(d)[:n_keep]
        keep_E = np.argsort(err_abs)[:n_keep]

        for k, keep in (("A", keep_all), ("B", keep_B), ("C", keep_C),
                        ("D", keep_D), ("E", keep_E)):
            est = median_of(re, keep)
            res[k].append(abs(est - truth) / truth)
            signed[k].append((est - truth) / truth)

        # F: 普通均值估计量(不截断, 不取中位数) -- 检验 T-MCCS 的收益是否只是"去偏"
        est_mean = float(re.mean())
        res["F"].append(abs(est_mean - truth) / truth)
        signed["F"].append((est_mean - truth) / truth)

        # --- 无参数自适应规则: 目标是在均匀数据上自动退化为普通中位数 ---
        # G: Tukey 离群规则, 保留 |Im| <= Q3 + 1.5*IQR 的行 (至少保留一半)
        q1, q3 = np.percentile(im_row, [25, 75])
        thr = q3 + 1.5 * (q3 - q1)
        keep_G = np.nonzero(im_row <= thr)[0]
        if len(keep_G) < d // 2:
            keep_G = np.argsort(im_row)[: d // 2]
        # H: 保留 |Im| <= 3 * median(|Im|) 的行 (至少保留一半)
        med_im = np.median(im_row)
        keep_H = np.nonzero(im_row <= 3.0 * med_im)[0]
        if len(keep_H) < d // 2:
            keep_H = np.argsort(im_row)[: d // 2]
        # I: 碰撞能量占比自适应. 用"最大|Im| / |Re| 中位数"衡量碰撞强度,
        #    仅当该比值超过 1 时才截断 20%, 否则不截断(退化为 A)
        ratio = im_row.max() / (abs(np.median(re)) + 1e-300)
        keep_I = np.argsort(im_row)[:(d - d // 5)] if ratio > 1.0 else keep_all

        for k, keep in (("G", keep_G), ("H", keep_H), ("I", keep_I)):
            est = median_of(re, keep)
            res[k].append(abs(est - truth) / truth)
            signed[k].append((est - truth) / truth)

        if t < n_trials // 5:
            diag_im.append(im_row)
            diag_err.append(err_abs)

    out = {}
    for k in res:
        a = np.array(res[k])
        s = np.array(signed[k])
        out[k] = dict(mean=float(a.mean()), median=float(np.median(a)),
                      rmse=float(np.sqrt((a ** 2).mean())),
                      bias=float(s.mean()))
    # 诊断: |Im| 与该行绝对误差的秩相关
    if diag_im:
        I = np.concatenate(diag_im)
        E = np.concatenate(diag_err)
        if I.std() > 0 and E.std() > 0:
            out["corr_im_err"] = float(np.corrcoef(I, E)[0, 1])
        else:
            out["corr_im_err"] = 0.0
    out["truth"] = truth
    ra = np.array(res["A"])
    for k in ("B", "C", "D", "G", "H", "I"):
        out[f"{k}_beats_A"] = float((np.array(res[k]) < ra).mean())
    return out


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "sweep"

    if which == "sweep":
        # 参数扫描: 看 T-MCCS 在什么条件下有用
        D, N = 1000, 100_000
        print(f"{'alpha':>6} {'p':>2} {'w':>5} {'d':>4} {'ftr':>5} | "
              f"{'A plain':>10} {'B |Im|':>10} {'C bucket':>10} {'D rand':>10} "
              f"{'E oracle':>10} {'F mean':>10} | {'B/A':>6} {'D/A':>6} | {'corr':>6}")
        rows = []
        for alpha in [0.0, 0.5, 0.8, 1.0, 1.1, 1.3, 1.5, 2.0]:
            freq = make_freq(D, N, alpha, seed=12345)
            for p in [3, 4, 5]:
                for w in [64, 256, 1024]:
                    for f_trunc in [0.0, 0.2, 0.4]:
                        r = eval_config(freq, p, w, d=64, f_trunc=f_trunc,
                                        n_trials=200)
                        A = r["A"]["mean"]; B = r["B"]["mean"]
                        C = r["C"]["mean"]; Dd = r["D"]["mean"]
                        E = r["E"]["mean"]; Fm = r["F"]["mean"]
                        rows.append(dict(alpha=alpha, p=p, w=w, d=64, f_trunc=f_trunc,
                                         A=A, B=B, C=C, D=Dd, E=E, F=Fm,
                                         corr=r["corr_im_err"],
                                         biasA=r["A"]["bias"], biasB=r["B"]["bias"]))
                        print(f"{alpha:>6.1f} {p:>2d} {w:>5d} {64:>4d} {f_trunc:>5.2f} | "
                              f"{A:>10.3e} {B:>10.3e} {C:>10.3e} {Dd:>10.3e} {E:>10.3e} {Fm:>10.3e} | "
                              f"{B/A if A else float('nan'):>6.3f} {Dd/A if A else float('nan'):>6.3f} | "
                              f"{r['corr_im_err']:>6.3f}")
        with open("tmccs_sweep.json", "w") as fh:
            json.dump(rows, fh, indent=1)

    elif which == "robust":
        # 稳健性: Tukey 自适应规则在不同 w / d / p 下是否稳定
        D, N = 1000, 100_000
        print(f"{'alpha':>6} {'p':>2} {'w':>5} {'d':>4} | {'A plain':>11} {'B .2':>11} "
              f"{'G tukey':>11} {'H 3med':>11} | {'B/A':>6} {'G/A':>6} {'H/A':>6} | "
              f"{'G<A':>5} {'corr':>6}")
        for alpha in [0.0, 1.0, 1.5]:
            freq = make_freq(D, N, alpha, seed=12345)
            for p in [3, 4, 5]:
                for w in [128, 256, 1024]:
                    for d in [64, 128]:
                        r = eval_config(freq, p, w, d, 0.2, n_trials=500)
                        A = r["A"]["mean"]
                        print(f"{alpha:>6.1f} {p:>2d} {w:>5d} {d:>4d} | "
                              f"{A:>11.3e} {r['B']['mean']:>11.3e} {r['G']['mean']:>11.3e} "
                              f"{r['H']['mean']:>11.3e} | "
                              f"{r['B']['mean']/A:>6.3f} {r['G']['mean']/A:>6.3f} "
                              f"{r['H']['mean']/A:>6.3f} | {r['G_beats_A']:>5.2f} "
                              f"{r['corr_im_err']:>6.3f}")

    elif which == "detail":
        # 精细: 固定截断比例 vs 无参数自适应规则, 1000 次重复 + 逐次胜负统计
        # (--quick: 200 次, 仅用于快速冒烟, 不用于论文对账)
        D, N = 1000, 100_000
        hdr = (f"{'alpha':>6} {'p':>2} {'w':>5} {'ftr':>5} | {'A plain':>11} {'B |Im|':>11} "
               f"{'D rand':>11} | {'G tukey':>11} {'H 3med':>11} {'I self':>11} | "
               f"{'B/A':>6} {'G/A':>6} {'H/A':>6} {'I/A':>6} | {'B<A':>5} {'G<A':>5} {'H<A':>5}")
        print(hdr)
        for alpha in [0.0, 0.5, 0.8, 1.0, 1.1, 1.5, 2.0]:
            freq = make_freq(D, N, alpha, seed=12345)
            for p in [3, 5]:
                for w in [256]:
                    for f_trunc in [0.2]:
                        n_trials = 200 if "--quick" in sys.argv else 1000
                        r = eval_config(freq, p, w, d=64, f_trunc=f_trunc,
                                        n_trials=n_trials)
                        A = r["A"]["mean"]
                        print(f"{alpha:>6.1f} {p:>2d} {w:>5d} {f_trunc:>5.2f} | "
                              f"{A:>11.3e} {r['B']['mean']:>11.3e} {r['D']['mean']:>11.3e} | "
                              f"{r['G']['mean']:>11.3e} {r['H']['mean']:>11.3e} "
                              f"{r['I']['mean']:>11.3e} | "
                              f"{r['B']['mean']/A:>6.3f} {r['G']['mean']/A:>6.3f} "
                              f"{r['H']['mean']/A:>6.3f} {r['I']['mean']/A:>6.3f} | "
                              f"{r['B_beats_A']:>5.2f} {r['G_beats_A']:>5.2f} "
                              f"{r['H_beats_A']:>5.2f}")


if __name__ == "__main__":
    main()
