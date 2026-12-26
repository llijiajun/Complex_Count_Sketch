r"""
multijoin_grids.py — CCS 多表(多路) join 验证
================================================================================
论文对应 (papers/exp.tex §5.5 "Multi-way Join Estimation", \label{sec:multijoin-exp}):
  * Table 8 / \label{tab:multijoin}: "Relative error of multi-way join
    estimation on synthetic data"
      -> 运行模式: chain / starchain  (输出的 CCS err / p3 err / p2 err /
         real err 列即表中数字, 6 位小数输出, 论文取 3 位尾数 E 记法)
  * 关键结论(对应正文): chain join 下 CCS p=2 与实数域 Conv 逐位相同;
    star-chain(键被 3 表共享)下 p=2 崩塌(配平条件 sum e ≡ 0 mod p 在
    p=2 无解), p=3 恢复且在全部 5 个分布对上严格优于 Conv。
  * 运行模式 scaling / bias: 对应正文 "Scaling and unbiasedness" 段
    (W=256→2048 误差标度; 200 哈希族平均偏差 < 1.3 标准误)。
运行: python3 multijoin_grids.py chain      # ~2 秒
      python3 multijoin_grids.py starchain  # ~2 秒
      python3 multijoin_grids.py scaling    # ~1 分钟
      python3 multijoin_grids.py bias       # ~2 分钟
"""
"""CCS 多表连接（multi-way / chain join）验证实验。

设计要点（提炼自 ccs.tex 的多路连接一节，去掉 MG 部分，只保留 CCS 本体）：
  1. 查询图视角：列 = 节点，连接谓词 = 边，考虑无环查询。
  2. 每个「键」只定义一组哈希函数（位置哈希 h_k 与根哈希 ω_k），被所有以该键为连接列的
     表共享。
  3. 根哈希指数配平：对每个键，在所有共享该键的表中 ω_k 的指数之和必须 ≡ 0 (mod p)。
     p 阶星型连接是该规则的特例（单键、p 张表、指数全为 1）。
  4. star 分量用逐元素乘积收缩为一个「超节点」，桥接列用复域循环卷积（FFT）对齐。
  5. 素数加权位置哈希：位置 = (Σ_k P_k·h_k(x_k)) mod W，P_k 与 W 互素。桥接表的值域是多列
     的笛卡尔积，需要更大的投影数组 W 才能避免其内部碰撞。
  6. 逐行取 Re(Σ_s ...)，再对 d 行取中位数。

对照基线：实数域 Conv 风格——位置哈希按键共享，符号哈希按边独立（每条边的符号哈希被其两个
端点各用一次，故平方为 1，天然无偏）。这是实数域处理 p 阶连接的标准做法。
"""

import sys
import numpy as np

# ----------------------------------------------------------------------------- data


def zipf_keys(D, a, n, rng):
    """从截断 Zipf(a) 上采样 n 个键值（a 越大越偏态）。"""
    if a is None:
        return rng.integers(0, D, size=n)
    out, got = [], 0
    while got < n:
        k = rng.zipf(a, size=2 * n) - 1
        k = k[k < D]
        out.append(k)
        got += len(k)
    return np.concatenate(out)[:n]


def gen_query(D1, D2, dist1, dist2, n_side, n_bridge, seed):
    """生成 chain join 数据：R(alpha) ⋈ S(alpha,beta) ⋈ T(beta)。"""
    rng = np.random.default_rng(seed)
    fR = np.bincount(zipf_keys(D1, dist1, n_side, rng), minlength=D1).astype(float)
    fT = np.bincount(zipf_keys(D2, dist2, n_side, rng), minlength=D2).astype(float)
    a = zipf_keys(D1, dist1, n_bridge, rng)
    b = zipf_keys(D2, dist2, n_bridge, rng)
    fS = np.zeros((D1, D2))
    np.add.at(fS, (a, b), 1.0)
    return fR, fT, fS


# ----------------------------------------------------------------------------- hashes


def _pos_hash(vals, modulus, row, key_id, seed):
    rng = np.random.default_rng([seed, row, 17, key_id])
    tbl = rng.integers(0, modulus, size=int(vals.max()) + 1)
    return tbl[vals]


def _root_vals(vals, p, row, hash_id, seed):
    rng = np.random.default_rng([seed, row, 29, hash_id])
    idx = rng.integers(0, p, size=int(vals.max()) + 1)
    return np.exp(2j * np.pi * idx / p)[vals]


def _sign_vals(vals, row, hash_id, seed):
    rng = np.random.default_rng([seed, row, 29, hash_id])
    s = rng.integers(0, 2, size=int(vals.max()) + 1) * 2 - 1
    return s[vals].astype(float)


def build(pos_terms, val_terms, freq, W, d, p, seed, field="complex"):
    """构建一个表在投影数组 W 上的 d 行摘要。

    pos_terms: [(key_id, 取值数组, 键值域, 步长), ...]。位置 = Σ_k stride_k·h_k(x_k) mod W，
      其中 h_k 取值于 [0, 键值域)。键值域相同的表共享同一哈希函数。
    val_terms: [(hash_id, 取值数组, 指数), ...]
    """
    C = np.zeros((d, W), dtype=complex)
    for j in range(d):
        pos = np.zeros(len(freq), dtype=np.int64)
        for key_id, arr, modulus, stride in pos_terms:
            pos = (pos + stride * _pos_hash(arr, modulus, j, key_id, seed)) % W
        val = np.ones(len(freq), dtype=complex)
        for hid, vals, e in val_terms:
            base = (_root_vals(vals, p, j, hid, seed) if field == "complex"
                    else _sign_vals(vals, j, hid, seed))
            val = val * (base ** e)
        np.add.at(C[j], pos, val * freq)
    return C


# ----------------------------------------------------------------------------- estimator


def conv(x, y):
    """循环卷积 (x*y)_s = Σ_i x_i y_{(s-i) mod w}。"""
    return np.fft.ifft(np.fft.fft(x) * np.fft.fft(y))


def estimate(component, bridge, other, d):
    """逐行 J_row = Σ_s bridge[s]·(component * other)[s]，取 Re 后对 d 行取中位数。"""
    est = np.empty(d)
    for j in range(d):
        est[j] = np.real(np.sum(bridge[j] * conv(component[j], other[j])))
    return float(np.median(est)), est


# ----------------------------------------------------------------------------- queries


def _pair_arrays(fS):
    D1, D2 = fS.shape
    a = np.repeat(np.arange(D1), D2)
    b = np.tile(np.arange(D2), D1)
    f = fS.ravel()
    nz = f > 0
    return a[nz], b[nz], f[nz]


def ccs_chain(fR, fT, fS, W, d, p, seed, w_side=None, P=(1, 1), field="complex"):
    """CCS：R(a) ⋈ S(a,b) ⋈ T(b)。alpha 指数和 = 2，beta 指数和 = 2。"""
    D1, D2 = len(fR), len(fT)
    ws = w_side or W
    a, b, f = _pair_arrays(fS)
    i1, i2 = np.arange(D1), np.arange(D2)
    Cs = build([(0, a, ws, P[0]), (1, b, ws, P[1])], [(0, a, 1), (1, b, 1)],
               f, W, d, p, seed, field)
    Cr = build([(0, i1, ws, P[0])], [(0, i1, 1)], fR, W, d, p, seed, field)
    Ct = build([(1, i2, ws, P[1])], [(1, i2, 1)], fT, W, d, p, seed, field)
    return estimate(Cr, Cs, Ct, d)


def ccs_starchain(fA, fB, fC, fD, W, d, p, seed, w_side=None, P=(1, 1), field="complex",
                  eD=None):
    """CCS：A(a) ⋈ B(a) ⋈ C(a,b) ⋈ D(b)，alpha 侧 3 张表、beta 侧 2 张表。

    指数配平：alpha: A=1, B=1, C=1 → 3 ≡ 0 (mod p) 当 p=3；beta: C=1, D=eD。
    eD 默认 p-1，使二度键 beta 在每个 p 下都配平（p=2: 1+1=2≡0；p=3: 1+2=3≡0），
    因此 p=2 的失效只归因于三度键 alpha（1+1+1=3≡1 mod 2）。
    """
    D1, D2 = len(fA), len(fD)
    ws = w_side or W
    a, b, f = _pair_arrays(fC)
    i1, i2 = np.arange(D1), np.arange(D2)
    Ca = build([(0, i1, ws, P[0])], [(0, i1, 1)], fA, W, d, p, seed, field)
    Cb = build([(0, i1, ws, P[0])], [(0, i1, 1)], fB, W, d, p, seed, field)
    Cc = build([(0, a, ws, P[0]), (1, b, ws, P[1])], [(0, a, 1), (1, b, 1)],
               f, W, d, p, seed, field)
    Cd = build([(1, i2, ws, P[1])], [(1, i2, (p - 1) if eD is None else eD)],
               fD, W, d, p, seed, field)
    return estimate(Ca * Cb, Cc, Cd, d)


def real_chain(fR, fT, fS, W, d, seed, w_side=None, P=(1, 1)):
    """实数域 Conv 风格：位置按键共享，符号按边独立（e1=R-S 在 alpha，e2=S-T 在 beta）。"""
    D1, D2 = len(fR), len(fT)
    ws = w_side or W
    a, b, f = _pair_arrays(fS)
    i1, i2 = np.arange(D1), np.arange(D2)
    Cs = build([(0, a, ws, P[0]), (1, b, ws, P[1])], [(0, a, 1), (1, b, 1)],
               f, W, d, 2, seed, "real")
    Cr = build([(0, i1, ws, P[0])], [(0, i1, 1)], fR, W, d, 2, seed, "real")
    Ct = build([(1, i2, ws, P[1])], [(1, i2, 1)], fT, W, d, 2, seed, "real")
    return estimate(Cr, Cs, Ct, d)


def real_starchain(fA, fB, fC, fD, W, d, seed, w_side=None, P=(1, 1)):
    """实数域 Conv 风格 star-chain：边 e1=A-C、e2=B-C（键 alpha）、e3=C-D（键 beta）。"""
    D1, D2 = len(fA), len(fD)
    ws = w_side or W
    a, b, f = _pair_arrays(fC)
    i1, i2 = np.arange(D1), np.arange(D2)
    Ca = build([(0, i1, ws, P[0])], [(0, i1, 1)], fA, W, d, 2, seed, "real")
    Cb = build([(0, i1, ws, P[0])], [(1, i1, 1)], fB, W, d, 2, seed, "real")
    Cc = build([(0, a, ws, P[0]), (1, b, ws, P[1])],
               [(0, a, 1), (1, a, 1), (2, b, 1)], f, W, d, 2, seed, "real")
    Cd = build([(1, i2, ws, P[1])], [(2, i2, 1)], fD, W, d, 2, seed, "real")
    return estimate(Ca * Cb, Cc, Cd, d)


# ----------------------------------------------------------------------------- truth


def truth_chain(fR, fT, fS):
    return float(np.sum(fS * fR[:, None] * fT[None, :]))


def truth_starchain(fA, fB, fC, fD):
    return float(np.sum(fC * (fA * fB)[:, None] * fD[None, :]))


# ----------------------------------------------------------------------------- driver


DISTS = {"uniform": None, "zipf1.1": 1.1, "zipf1.5": 1.5}
COMBOS = [("uniform", "uniform"), ("uniform", "zipf1.1"), ("zipf1.1", "zipf1.1"),
          ("zipf1.1", "zipf1.5"), ("zipf1.5", "zipf1.5")]


def _relerr(est, T):
    return float(np.mean([abs(x - T) / T for x in est]))


def run(mode, D1=64, D2=64, n_side=20000, n_bridge=4000, W=2048, d=32,
        trials=20, combos=None):
    combos = combos or COMBOS
    print(f"# mode={mode}  D1={D1} D2={D2} n_side={n_side} n_bridge={n_bridge} "
          f"W={W} d={d} trials={trials}")
    if mode == "chain":
        print(f"{'distribution':<22}{'truth':>12}{'CCS p=2':>13}{'RealConv':>13}"
              f"{'CCS err':>11}{'Real err':>11}")
    else:
        print(f"{'distribution':<22}{'truth':>13}{'CCS p=3':>13}{'CCS p=2':>13}"
              f"{'RealConv':>13}{'p3 err':>10}{'p2 err':>10}{'real err':>11}")
    for i, (d1, d2) in enumerate(combos):
        fR, fT, fS = gen_query(D1, D2, DISTS[d1], DISTS[d2], n_side, n_bridge, 1000 + i)
        if mode == "chain":
            T = truth_chain(fR, fT, fS)
            e1 = [ccs_chain(fR, fT, fS, W, d, 2, 50000 + t)[0] for t in range(trials)]
            e2 = [real_chain(fR, fT, fS, W, d, 50000 + t)[0] for t in range(trials)]
            print(f"{d1+' x '+d2:<22}{T:>12.4e}{np.mean(e1):>13.4e}{np.mean(e2):>13.4e}"
                  f"{_relerr(e1, T):>11.6f}{_relerr(e2, T):>11.6f}")
        else:
            fA, fB, fD = fR, fR, fT
            T = truth_starchain(fA, fB, fS, fD)
            e3 = [ccs_starchain(fA, fB, fS, fD, W, d, 3, 50000 + t)[0] for t in range(trials)]
            e2 = [ccs_starchain(fA, fB, fS, fD, W, d, 2, 50000 + t)[0] for t in range(trials)]
            e4 = [real_starchain(fA, fB, fS, fD, W, d, 50000 + t)[0] for t in range(trials)]
            print(f"{d1+' x '+d2:<22}{T:>13.4e}{np.mean(e3):>13.4e}{np.mean(e2):>13.4e}"
                  f"{np.mean(e4):>13.4e}{_relerr(e3, T):>10.6f}{_relerr(e2, T):>10.6f}"
                  f"{_relerr(e4, T):>11.6f}")


def scaling(D1=64, D2=64, n_side=20000, n_bridge=4000, d=32, trials=20,
            Ws=(256, 512, 1024, 2048)):
    """固定 d，比较不同投影数组大小 W（两侧与桥接表共用同一 W）下的精度。

    注：我们也测试了 ccs.tex 中「素数加权位置哈希」（位置 = Σ P_k·h_k mod W），
    但在本组实验里其误差与朴素求和（P_k = 1）逐位相同，故不作为贡献写入论文。
    """
    print(f"# scaling（chain join 与 star-chain join, zipf1.1 x zipf1.5）"
          f"  D1={D1} D2={D2} d={d} trials={trials}")
    print(f"{'W':>8}{'chain CCS':>12}{'chain Real':>12}{'star CCS p=3':>14}"
          f"{'star Real':>11}")
    fR, fT, fS = gen_query(D1, D2, 1.1, 1.5, n_side, n_bridge, 1000 + 3)
    Tc, Ts = truth_chain(fR, fT, fS), truth_starchain(fR, fR, fS, fT)
    for W in Ws:
        c1 = [ccs_chain(fR, fT, fS, W, d, 2, 60000 + t)[0] for t in range(trials)]
        c2 = [real_chain(fR, fT, fS, W, d, 60000 + t)[0] for t in range(trials)]
        c3 = [ccs_starchain(fR, fR, fS, fT, W, d, 3, 60000 + t)[0] for t in range(trials)]
        c4 = [real_starchain(fR, fR, fS, fT, W, d, 60000 + t)[0] for t in range(trials)]
        print(f"{W:>8}{_relerr(c1, Tc):>12.4f}{_relerr(c2, Tc):>12.4f}"
              f"{_relerr(c3, Ts):>14.4f}{_relerr(c4, Ts):>11.6f}")


def bias_check(trials=200, Ws=(256, 2048, 8192)):
    """检验估计量的期望：对每行取均值（而非中位数）以分离哈希随机性带来的偏差。"""
    print("# bias_check：逐行取 Re(Σ_s ...) 后对行取均值，剔除中位数非线性")
    fR, fT, fS = gen_query(64, 64, None, None, 20000, 4000, 1000)
    Tc = truth_chain(fR, fT, fS)
    Ts = truth_starchain(fR, fR, fS, fT)
    a, b, f = _pair_arrays(fS)
    i1, i2 = np.arange(64), np.arange(64)
    print(f"chain truth={Tc:.6e}   star-chain truth={Ts:.6e}")
    print(f"{'W':>6}{'chain 相对偏差':>16}{'chain 标准误':>14}"
          f"{'star-chain 相对偏差':>20}{'star-chain 标准误':>18}")
    for W in Ws:
        vc, vs = [], []
        for t in range(trials):
            sd = 80000 + t
            Cs = build([(0, a, W, 1), (1, b, W, 1)], [(0, a, 1), (1, b, 1)],
                       f, W, 64, 2, sd)
            Cr = build([(0, i1, W, 1)], [(0, i1, 1)], fR, W, 64, 2, sd)
            Ct = build([(1, i2, W, 1)], [(1, i2, 1)], fT, W, 64, 2, sd)
            rows = np.array([np.real(np.sum(Cs[j] * conv(Cr[j], Ct[j])))
                             for j in range(64)])
            vc.append(rows.mean())

            Ca = build([(0, i1, W, 1)], [(0, i1, 1)], fR, W, 64, 3, sd)
            Cb = build([(0, i1, W, 1)], [(0, i1, 1)], fR, W, 64, 3, sd)
            Cc = build([(0, a, W, 1), (1, b, W, 1)], [(0, a, 1), (1, b, 1)],
                       f, W, 64, 3, sd)
            Cd = build([(1, i2, W, 1)], [(1, i2, 2)], fT, W, 64, 3, sd)
            rows = np.array([np.real(np.sum(Cc[j] * conv((Ca * Cb)[j], Cd[j])))
                             for j in range(64)])
            vs.append(rows.mean())
        vc, vs = np.array(vc), np.array(vs)
        print(f"{W:>6}{(vc.mean()-Tc)/Tc:>16.3e}{vc.std()/np.sqrt(trials)/Tc:>14.3e}"
              f"{(vs.mean()-Ts)/Ts:>20.3e}{vs.std()/np.sqrt(trials)/Ts:>18.3e}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "chain"
    if mode == "scaling":
        scaling()
    elif mode == "bias":
        bias_check()
    else:
        run(mode)
