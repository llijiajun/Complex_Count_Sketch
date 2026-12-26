r"""E8c -- exact enumeration identity for the real pair variance V_R(a,b).

For one real multiplier law sigma (mean zero, E[sigma^3]=1) and one bucket
holding keys a, b with column frequencies f^i_a, f^i_b (i=1,2,3), the pair
contribution to the row estimate is
  Z = prod_i (f^i_a sigma_a + f^i_b sigma_b),   sigma_a, sigma_b i.i.d. ~ sigma.
The identity under test (rem:pair-layer):
  Var[Z] = (mu6-1)(c0^2 + c3^2) + mu2 mu4 (c1^2 + c2^2 + 2 c0 c2 + 2 c1 c3)
           + 2 c1 c2,
with c0 = prod_i f^i_a, c3 = prod_i f^i_b,
     c1 = sum_i f^i_b prod_{j != i} f^j_a,
     c2 = sum_i f^i_a prod_{j != i} f^j_b.
We enumerate Z exactly over all (sigma_a, sigma_b) value pairs with their
product probabilities, for N = 19,000 random key pairs per multiplier on
ten admissible p=3 multipliers, and report max/median relative deviation
from the identity.

Output: vr_pairs.csv (n_pairs, n_multipliers, max_rel_err, median_rel_err,
multipliers file), multipliers.csv.
"""
import numpy as np
from math import sqrt

PHI = (1 + sqrt(5)) / 2


def two_point(r):
    """Law on {1+r, 1-r} with E=0, E^3=1 (r>1)."""
    v_hi, v_lo = 1 + r, 1 - r
    p_hi = (r - 1) / (2 * r)
    p_lo = 1 - p_hi
    return [(v_hi, p_hi), (v_lo, p_lo)]


def golden_law():
    """Law on {phi, -1/phi} with E=0, E^3=1."""
    a, b = PHI, -1 / PHI
    p = 1 / (1 + PHI ** 2) * PHI ** 0
    # p*phi = (1-p)/phi  ->  p = 1/(phi+1/phi) * ... solve: p phi = (1-p)/phi
    p = 1 / (1 + PHI ** 2)
    p = (1 / PHI) / (PHI + 1 / PHI)
    # exact: p = 1/(phi^2+1)? verify numerically below and adjust by mu3 normalisation
    law = [(a, p), (b, 1 - p)]
    m1 = sum(v * w for v, w in law)
    m3 = sum(v ** 3 * w for v, w in law)
    if abs(m3 - 1) > 1e-9:      # renormalise the two masses on a,b keeping E=0
        # solve p a^3 = (1-p) b^3 *(-1)... b is negative: E3 = p a^3 + (1-p) b^3
        # with b = -1/phi: E3 = p phi^3 - (1-p)/phi^3; E1 = p phi - (1-p)/phi
        # E1=0 -> p = 1/(1+phi^2)?? solve p phi = (1-p)/phi -> p(phi + 1/phi)=1/phi
        # p = (1/phi)/(phi + 1/phi) = 1/(phi^2+1)
        p = (1 / PHI) / (PHI + 1 / PHI)
        law = [(a, p), (b, 1 - p)]
    return law


def solve_support(support):
    """Exact E=0, E^3=1 weights on a fixed symmetric-ish support via LP-free
    least squares with normalisation; returns weights or None."""
    support = np.array(sorted(support), dtype=float)
    k = len(support)
    if k < 2:
        return None
    A = np.vstack([support, support ** 3])
    b = np.array([0.0, 1.0])
    # least squares then project to simplex-like positivity
    from scipy.optimize import lsq_linear
    res = lsq_linear(A.T * np.eye(k) if False else np.vstack([support, support ** 3]),
                     b, bounds=(0, np.inf))
    w = res.x
    if w.sum() <= 0:
        return None
    w = w / w.sum()
    m1 = float((support * w).sum())
    m3 = float((support ** 3 * w).sum())
    if abs(m1) > 1e-8 or abs(m3 - 1) > 1e-6:
        # refine with a tiny correction on the two extreme points
        return None
    return list(zip(support.tolist(), w.tolist()))


def two_point_ab(a):
    """Law on {-a, b} with E=0, E[sigma^3]=1: b solves a*b^2 - a^2*b - 1 = 0."""
    b = (a * a + np.sqrt(a ** 4 + 4 * a)) / (2 * a)
    p = a / (a + b)                     # mass on b
    return [(b, p), (-a, 1 - p)]


def solve_support(support):
    """Exact E=0, E[sigma^3]=1 weights on a fixed 3-point support."""
    support = np.array(sorted(support), dtype=float)
    A = np.vstack([np.ones(3), support, support ** 3])
    try:
        w = np.linalg.solve(A, [1.0, 0.0, 1.0])
    except Exception:
        return None
    if (w < -1e-12).any():
        return None
    w = w / w.sum()
    m1 = float((support * w).sum())
    m3 = float((support ** 3 * w).sum())
    if abs(m1) > 1e-9 or abs(m3 - 1) > 1e-8:
        return None
    return list(zip(support.tolist(), w.tolist()))


def laws():
    out = []
    for a in (0.8, 1.0, 1.2, 1.5, 2.0):        # 1/phi ~= 0.618 is the a=1/phi case
        out.append((f"two-point {{-{a}, b(a)}}", two_point_ab(a)))
    out.append((f"golden two-point {{-1/phi, phi}}", two_point_ab(1 / PHI)))
    out.append(("{-1,1,2}", [(-1.0, 7 / 12), (1.0, 1 / 4), (2.0, 1 / 6)]))
    for sup in ((-3, 1, 2), (-2, 1, 3), (-1.5, 1, 2.5), (-4, 1, 2.5), (-2.5, 1, 3)):
        lw = solve_support(sup)
        if lw:
            out.append(( "{" + ",".join(str(x) for x in sup) + "} (solved)", lw))
    return out


def check_law(law, tol=1e-8):
    vs = np.array([v for v, w in law])
    ws = np.array([w for v, w in law])
    ws = ws / ws.sum()
    m1 = float((vs * ws).sum())
    m3 = float((vs ** 3 * ws).sum())
    if abs(m1) > tol or abs(m3 - 1) > tol:
        return None
    moms = {k: float((vs ** k * ws).sum()) for k in range(0, 7)}
    return list(zip(vs.tolist(), ws.tolist())), moms


def pair_identity(freqs, law, moms):
    """Exact Var[Z] by enumeration vs the closed identity."""
    fa = [freqs[0], freqs[1], freqs[2]]
    fb = [freqs[3], freqs[4], freqs[5]]
    c0 = fa[0] * fa[1] * fa[2]
    c3 = fb[0] * fb[1] * fb[2]
    c1 = sum(fb[i] * fa[(i + 1) % 3] * fa[(i + 2) % 3] for i in range(3))
    c2 = sum(fa[i] * fb[(i + 1) % 3] * fb[(i + 2) % 3] for i in range(3))
    mu = moms
    ident = ((mu[6] - 1) * (c0 ** 2 + c3 ** 2)
             + mu[2] * mu[4] * (c1 ** 2 + c2 ** 2 + 2 * c0 * c2 + 2 * c1 * c3)
             + 2 * c1 * c2)
    # exact enumeration over (sigma_a, sigma_b) value pairs
    EZ = 0.0; EZ2 = 0.0
    for va, pa in law:
        for vb, pb in law:
            z = ((fa[0] * va + fb[0] * vb)
                 * (fa[1] * va + fb[1] * vb)
                 * (fa[2] * va + fb[2] * vb))
            pr = pa * pb
            EZ += pr * z
            EZ2 += pr * z * z
    var = EZ2 - EZ ** 2
    return var, ident


if __name__ == "__main__":
    laws_list = laws()
    clean = []
    for name, law in laws_list:
        checked = check_law(law)
        if checked is None:
            print(f"  SKIP {name}: not admissible at p=3")
            continue
        law, moms = checked
        clean.append((name, law, moms))
        print(f"  law {name}: mu1={moms[1]:+.2e} mu2={moms[2]:.4f} "
              f"mu3={moms[3]:+.6f} mu4={moms[4]:.4f} mu6={moms[6]:.4f}")
    print(f"{len(clean)} admissible p=3 multipliers", flush=True)

    rng = np.random.default_rng(31)
    N = 19_000
    all_rel = []
    per_law = []
    for name, law, moms in clean:
        rels = []
        for t in range(N):
            freqs = rng.integers(1, 1000, size=6).tolist()
            var, ident = pair_identity(freqs, law, moms)
            rels.append(abs(var - ident) / max(abs(ident), 1e-300))
        rels = np.array(rels)
        all_rel += rels.tolist()
        per_law.append((name, float(rels.max()), float(np.median(rels))))
        print(f"  {name}: max rel = {rels.max():.3e}, median = {np.median(rels):.3e}",
              flush=True)
    all_rel = np.array(all_rel)
    print(f"TOTAL over {len(clean)} laws x {N} pairs: max={all_rel.max():.3e} "
          f"median={np.median(all_rel):.3e}")
    with open("vr_pairs.csv", "w") as f:
        f.write("n_pairs,n_multipliers,max_rel_err,median_rel_err\n")
        f.write(f"{N},{len(clean)},{all_rel.max():.3e},{np.median(all_rel):.3e}\n")
    with open("multipliers.csv", "w") as f:
        f.write("name,max_rel_err,median_rel_err\n")
        for name, mx, md in per_law:
            f.write(f"\"{name}\",{mx:.3e},{md:.3e}\n")
    print("E8c_DONE")
