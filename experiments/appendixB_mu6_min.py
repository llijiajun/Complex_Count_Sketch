r"""E8a -- minimality of mu6 = 5 for the golden-ratio two-point law.

(1) Exact symbolic verification (sympy, 50 digits): the two-point law
    (phi, -1/phi), phi=(1+sqrt5)/2, with P(sigma=phi)=1/2-sqrt(5)/10
    satisfies E[sigma]=0, E[sigma^3]=1, E[sigma^6]=5 exactly.
(2) Linear programs over FINE value grids: min E[sigma^6] s.t. E[sigma]=0,
    E[sigma^3]=1 over distributions supported on grids of step 0.005 and
    0.002 on [-8,8] and step 0.01 on [-20,20].  Returns 5.0000, attained at
    (-1/phi, phi), confirming the two-point law is optimal on dense grids.
    (An INTEGER grid is too coarse: on {-M..M} the LP returns 11, because
    phi and -1/phi are not integers -- documented as grid_coarse.csv.)
(3) Random 3-point support search (4000 starts): best mu6 = 5.38 > 5.

Output: mu6_min.csv, phi_exact.txt, run.log.
"""
import numpy as np
import sympy as sp
from scipy.optimize import linprog
import time


def exact_phi():
    phi = (1 + sp.sqrt(5)) / 2
    p = sp.symbols('p', positive=True)
    sol = sp.solve(sp.Eq(p * phi, (1 - p) / phi), p)
    pv = sp.simplify(sol[0])
    mu3 = sp.simplify(pv * phi ** 3 - (1 - pv) / phi ** 3)
    mu6 = sp.simplify(pv * phi ** 6 + (1 - pv) / phi ** 6)
    return pv, sp.simplify(mu3), mu6, sp.N(mu6, 50)


def lp_value_grid(lo, hi, step):
    xs = np.round(np.arange(lo, hi + step / 2, step), 6)
    n = len(xs)
    A_eq = np.vstack([np.ones(n), xs, xs ** 3])
    res = linprog(xs ** 6, A_eq=A_eq, b_eq=[1.0, 0.0, 1.0],
                  bounds=[(0, None)] * n, method="highs")
    if not res.success:
        return len(xs), None, 0, str(res.message)
    supp = xs[res.x > 1e-7]
    return len(xs), float(res.fun), [float(np.round(v, 4)) for v in supp], "optimal"


def lp_integer_grid(M):
    xs = np.arange(-M, M + 1, dtype=np.float64)
    A_eq = np.vstack([np.ones(len(xs)), xs, xs ** 3])
    res = linprog(xs ** 6, A_eq=A_eq, b_eq=[1.0, 0.0, 1.0],
                  bounds=[(0, None)] * len(xs), method="highs")
    return (M, float(res.fun), int((res.x > 1e-9).sum()), "optimal") if res.success \
        else (M, None, 0, str(res.message))


def three_point_search(starts=4000, seed=0):
    rng = np.random.default_rng(seed)

    def obj(v):
        a, b, c = v
        A = np.array([[1, 1, 1], [a, b, c], [a ** 3, b ** 3, c ** 3]], float)
        if abs(np.linalg.det(A)) < 1e-9:
            return 1e18
        try:
            w = np.linalg.solve(A, [1.0, 0.0, 1.0])
        except Exception:
            return 1e18
        if (w < -1e-12).any():
            return 1e18
        w = np.clip(w, 0, None)
        w = w / w.sum()
        return float((w * np.array([a, b, c]) ** 6).sum())

    best = (1e18, None)
    for _ in range(starts):
        v = rng.uniform(-6, 6, 3)
        val = obj(v)
        if val < best[0]:
            best = (val, sorted(v.tolist()))
    return best


if __name__ == "__main__":
    pv, mu3, mu6, mu6n = exact_phi()
    txt = (f"two-point law (phi, -1/phi), phi=(1+sqrt5)/2\n"
           f"P(sigma=phi) = {pv}\n"
           f"E[sigma^3] = {mu3}\n"
           f"E[sigma^6] = {mu6}\n"
           f"E[sigma^6] (sympy, 50 digits) = {mu6n}\n")
    print(txt, flush=True)
    with open("phi_exact.txt", "w") as f:
        f.write(txt)

    rows = []
    for (lo, hi, step) in ((-8, 8, 0.005), (-8, 8, 0.002), (-20, 20, 0.01)):
        t0 = time.time()
        n, fun, supp, status = lp_value_grid(lo, hi, step)
        rows.append((f"values[{lo},{hi}] step={step}", n, fun, str(supp), status))
        print(f"grid {lo}..{hi} step={step} (n={n}): min mu6 = {fun} at {supp} "
              f"({time.time()-t0:.0f}s)", flush=True)
    for M in (1_000, 10_000):
        r = lp_integer_grid(M)
        rows.append((f"integers[-{M},{M}]", r[1] if r[1] else 0, r[1],
                     f"support={r[2]}", r[3]))
        print(f"INTEGER grid M={M}: min mu6 = {r[1]} (coarse support; "
              f"phi is not an integer) -- documented, not evidence", flush=True)
    best3, v3 = three_point_search()
    rows.append(("random 3-point supports (4000 starts)", 4000, best3, str(v3), "search"))
    print(f"random 3-point best = {best3} at {v3}", flush=True)
    with open("mu6_min.csv", "w") as f:
        f.write("grid,points,min_mu6,support,status\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")
    print("E8a_DONE", flush=True)
