r"""Real 3-star joins on Kasandr (train_de.csv, 15.84M rows, key=userid).
(a) 3 disjoint TIME-WINDOW shards (aligned deployment case: near-identical supports);
(b) 3 top-CATEGORY verticals (different user populations -> misaligned supports).
Reports per-fragment stats, support overlaps, exact truth J (full scan),
CCS p=3 plain vs T-MCCS (w=256, d=64, T=24 hash families)."""
import os
import sys
import numpy as np, time

DS = os.environ.get("CCS_DATASETS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "experiment", "Distributed JoinSize", "datasets"))
DS = os.path.join(DS, "kasandr", "train_de.csv")

def load():
    users, cats, times = [], [], []
    udict, cdict = {}, {}
    with open(DS, "r", encoding="utf-8", errors="ignore") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 6: continue
            u = p[0]
            ui = udict.get(u)
            if ui is None: ui = udict[u] = len(udict)
            c = p[3]
            ci = cdict.get(c)
            if ci is None: ci = cdict[c] = len(cdict)
            users.append(ui); cats.append(ci); times.append(int(p[5][:10].replace("-", "")))
    return np.array(users), np.array(cats), np.array(times), len(udict)

def frag_stats(mask, users, U, label):
    k, c = np.unique(users[mask], return_counts=True)
    f = np.zeros(U, dtype=np.int64); f[k] = c
    print(f"  {label}: rows={int(mask.sum())} distinct-users={len(k)} peak-f={int(c.max())}", flush=True)
    return f

def ccs_3star(F, w, d, rng):
    U = len(F[0])
    re = np.empty(d); im = np.empty(d)
    for j in range(d):
        h = rng.integers(0, w, size=U)
        g = rng.integers(0, 3, size=U)
        ang = (2.0 * np.pi / 3) * g
        gr, gi = np.cos(ang), np.sin(ang)
        pr = np.ones(w); pi = np.zeros(w)
        for f in F:
            cr = np.bincount(h, weights=f * gr, minlength=w)
            ci = np.bincount(h, weights=f * gi, minlength=w)
            pr, pi = pr * cr - pi * ci, pr * ci + pi * cr
        re[j] = pr.sum(); im[j] = abs(pi.sum())
    return re, im

def tmccs(re, im):
    q1, q3 = np.percentile(im, [25, 75])
    keep = np.nonzero(im <= q3 + 1.5 * (q3 - q1))[0]
    if len(keep) < len(re) // 2: keep = np.argsort(im)[: len(re) // 2]
    return float(np.median(re[keep]))

def run_construct(name, F, T=24, w=256, d=64):
    J = float((F[0] * F[1] * F[2]).sum())
    A = np.empty(T); G = np.empty(T)
    for t in range(T):
        rng = np.random.default_rng(9000 + t)
        re, im = ccs_3star(F, w, d, rng)
        A[t] = abs(float(np.median(re)) - J) / J
        G[t] = abs(tmccs(re, im) - J) / J
    print(f"{name}: truth J={J:.6g}  CCS plain: mean={A.mean():.4f} med={np.median(A):.4f}  "
          f"T-MCCS: mean={G.mean():.4f} med={np.median(G):.4f}  T<plain win={float(np.mean(G<A)):.2f}", flush=True)

if __name__ == "__main__":
    print("loading Kasandr...", flush=True)
    t0 = time.time()
    users, cats, times, U = load()
    print(f"loaded {len(users)} rows, {U} users, {len(set(cats.tolist()))} categories, {time.time()-t0:.0f}s", flush=True)

    q1t, q2t = np.percentile(times, [100/3, 200/3])
    masks_t = [times <= q1t, (times > q1t) & (times <= q2t), times > q2t]
    Ft = [frag_stats(m, users, U, f"time-window {i+1}") for i, m in enumerate(masks_t)]
    S = [set(np.nonzero(f)[0].tolist()) for f in Ft]
    print(f"  support overlaps |S1∩S2|={len(S[0]&S[1])} |S1∩S3|={len(S[0]&S[2])} |S2∩S3|={len(S[1]&S[2])}", flush=True)
    run_construct("TIME-WINDOW shards (aligned deployment case)", Ft)

    cc = np.bincount(cats)
    top = np.argsort(cc)[::-1][:3]
    print("top-3 categories:", top.tolist(), "sizes:", cc[top].tolist(), flush=True)
    masks_c = [cats == c for c in top]
    Fc = [frag_stats(m, users, U, f"category {c}") for c, m in zip(top, masks_c)]
    S = [set(np.nonzero(f)[0].tolist()) for f in Fc]
    print(f"  support overlaps |S1∩S2|={len(S[0]&S[1])} |S1∩S3|={len(S[0]&S[2])} |S2∩S3|={len(S[1]&S[2])}", flush=True)
    run_construct("CATEGORY verticals (misaligned)", Fc)
    print("ALL_DONE", flush=True)
