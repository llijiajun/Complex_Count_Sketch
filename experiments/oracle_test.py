r"""Oracle test -- brute-force enumeration of every estimator on tiny instances.

For each estimator used in the paper we enumerate ALL hash assignments on a
tiny instance (few keys, small w, few roots) with their exact probabilities,
and check the claims the paper makes.  Every expectation below is an exact
weighted average over the full assignment space -- no sampling, no RNG.

  (a) CCS F_p row:        E[Re X_j] = F_p                     (Lemma 2 + update rule)
  (b) shared-hash 3-star: E[Re R_j] = J and
      Var[Re R_j] = A/w + B/w^2 with A = 40.5, B = 50   (Theorem 4(i), eq:star-AB)
  (c) real per-edge 3-star (shared positions, independent Rademacher edge
      signs): E[R] = J at order 3                         (per-edge construction)
  (d) bridge chain A(a) join B(a,b) join C(b):
      E[R] = J with R = sum_u B[u](A*C)[u]                (Section multi-way)
  (e) real pair-bucket identity: Var[Z] equals the closed form of
      Remark "the pair layer favours the complex counter" for the
      admissible {-1,1,2} law                             (rem:pair-layer)
"""
import itertools
import numpy as np

PASS = []


def check(name, got, want, tol=1e-9):
    ok = abs(got - want) <= tol * max(1.0, abs(want))
    PASS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: got {got:.12g}, want {want:.12g}")


omega3 = np.exp(2j * np.pi / 3)

# ---------------------------------------------------------------------------
# (a) CCS F_p row: p = 3, two unit keys, w = 2 buckets.
#     2^2 placements x 3^2 root triples, each with probability 1/36.
# ---------------------------------------------------------------------------
print("(a) CCS F_p row (p=3, two unit keys, w=2, collisions included)")
F = [1.0, 1.0]
w, p = 2, 3
vals = []
for h in itertools.product(range(w), repeat=len(F)):
    for e in itertools.product(range(p), repeat=len(F)):
        c = np.zeros(w, dtype=complex)
        for i, (f, ee) in enumerate(zip(F, e)):
            c[h[i]] += f * omega3 ** ee   # shared bucket when h[0] == h[1]
        X = (c ** p).sum()
        vals.append(X.real.sum())
vals = np.array(vals)
check("E[Re X] = F3", float(vals.mean()), 2.0)
check("Var[Re X]", float(vals.var()), 9.0)

# ---------------------------------------------------------------------------
# (b) shared-hash 3-star: columns f^S1 = (2,1,0), f^S2 = (1,2,0),
#     f^S3 = (0,1,2); p = 3, w = 4.  4^3 placements x 3^3 root triples.
# ---------------------------------------------------------------------------
print("(b) shared-hash 3-star (p=3, w=4)")
F1, F2, F3 = [2, 1, 0], [1, 2, 0], [0, 1, 2]
cols = [F1, F2, F3]
J = sum(F1[i] * F2[i] * F3[i] for i in range(3))
w = 4
vals = []
for h in itertools.product(range(w), repeat=3):
    for e in itertools.product(range(3), repeat=3):
        cs = [np.zeros(w, dtype=complex) for _ in range(3)]
        for i in range(3):
            for k in range(3):
                cs[i][h[k]] += cols[i][k] * omega3 ** e[k]
        R = (cs[0] * cs[1] * cs[2]).real.sum()
        vals.append(R)
vals = np.array(vals)
check("E[Re R] = J", float(vals.mean()), J)


def mix(i, j):
    prod = 1.0
    for c in cols:
        prod *= c[i] + c[j]
    Xi = c0s[i] if False else F1[i] * F2[i] * F3[i]
    Xj = F1[j] * F2[j] * F3[j]
    return prod - Xi - Xj


c0s = [F1[i] * F2[i] * F3[i] for i in range(3)]
A = 0.5 * sum(mix(i, j) ** 2 for i, j in itertools.combinations(range(3), 2))
Ptot = sum(F1[p0] * F2[p1] * F3[p2]
           for p0, p1, p2 in itertools.permutations(range(3)))
B = 0.5 * Ptot ** 2
check("A = 40.5", A, 40.5, tol=1e-12)
check("B = 50", B, 50.0, tol=1e-12)
check("Var[Re R] = A/w + B/w^2", float(vals.var()), A / w + B / w ** 2)

# ---------------------------------------------------------------------------
# (c) real per-edge 3-star, shared positions, independent Rademacher edge
#     signs.  Columns: col1 = s12*s13, col2 = s12, col3 = s13.  Two keys,
#     order 3, w = 2.  2^3 placements x 2^4 sign assignments.
#     Frequencies: key a: (2, 1, 1); key b: (1, 3, 1).
# ---------------------------------------------------------------------------
print("(c) real per-edge 3-star (p=3, two keys, w=2)")
fa = [2.0, 1.0, 1.0]                  # freq of key a in columns 1..3
fb = [1.0, 3.0, 1.0]                  # freq of key b in columns 1..3
J2 = fa[0] * fa[1] * fa[2] + fb[0] * fb[1] * fb[2]   # star join: sum over keys
vals = []
w = 2
for h in itertools.product(range(w), repeat=3):
    for s12a, s12b, s13a, s13b in itertools.product((1, -1), repeat=4):
        c1 = np.zeros(w); c2 = np.zeros(w); c3 = np.zeros(w)
        c1[h[0]] += fa[0] * s12a * s13a; c1[h[1]] += fa[1] * s12b * s13b
        c2[h[0]] += fb[0] * s12a; c2[h[1]] += fb[1] * s12b
        c3[h[0]] += fa[2] * s13a; c3[h[1]] += fb[2] * s13b
        R = float((c1 * c2 * c3).real.sum())
        vals.append(R)
vals = np.array(vals)
check("E[R] = J (per-edge real)", float(vals.mean()), J2)

# ---------------------------------------------------------------------------
# (d) bridge chain A(a) join B(a,b) join C(b): two a-keys, two c-keys,
#     bridge pairs with counts; p = 2 signs, w = 2.
#     Side A carries g_A(a) over the a-hash; side C carries g_C(c) over the
#     c-hash; the bridge carries g_A(a) g_C(c) at (h_A(a)+h_C(c)) mod w.
#     R = sum_u B[u] (A * C)[u] with the circular convolution.
# ---------------------------------------------------------------------------
print("(d) bridge chain (p=2, 2 a-keys x 2 c-keys, w=2)")
fA = [3.0, 1.0]
fC = [1.0, 2.0]
Bpairs = {(0, 0): 2.0, (0, 1): 1.0, (1, 1): 3.0}
J3 = sum(cnt * fA[a] * fC[c] for (a, c), cnt in Bpairs.items())
vals = []
w = 2
for hA in itertools.product(range(w), repeat=len(fA)):
    for hC in itertools.product(range(w), repeat=len(fC)):
        for gA in itertools.product((1, -1), repeat=len(fA)):
            for gC in itertools.product((1, -1), repeat=len(fC)):
                A_sk = np.zeros(w); C_sk = np.zeros(w); B_sk = np.zeros(w)
                for a in range(len(fA)):
                    A_sk[hA[a]] += fA[a] * gA[a]
                for c in range(len(fC)):
                    C_sk[hC[c]] += fC[c] * gC[c]
                for (a, c), cnt in Bpairs.items():
                    B_sk[(hA[a] + hC[c]) % w] += cnt * gA[a] * gC[c]
                conv = np.array([sum(A_sk[v] * C_sk[(u - v) % w]
                                     for v in range(w)) for u in range(w)])
                vals.append(float((B_sk * conv).sum()))
vals = np.array(vals)
check("E[R] = J (bridge chain)", float(vals.mean()), J3)

# ---------------------------------------------------------------------------
# (e) real pair-bucket identity (rem:pair-layer), admissible {-1,1,2} law:
#     E[sigma]=0, E[sigma^3]=1, mu2 = 3/2, mu4 = 7/2, mu6 = 23/2.
#     One bucket, two keys, one column triple with frequencies
#     f^i_a = (2,1,1), f^i_b = (1,3,1): Z = prod_i (f^i_a sa + f^i_b sb).
#     Identity: Var[Z] = (mu6-1)(c0^2+c3^2)
#                        + mu2 mu4 (c1^2+c2^2+2 c0 c2+2 c1 c3) + 2 c1 c2
#     with c0 = prod f^i_a, c3 = prod f^i_b,
#          c1 = sum_i f^i_b prod_{j!=i} f^j_a,
#          c2 = sum_i f^i_a prod_{j!=i} f^j_b.
# ---------------------------------------------------------------------------
print("(e) real pair-bucket identity ({-1,1,2} law)")
law = [(-1.0, 7 / 12), (1.0, 1 / 4), (2.0, 1 / 6)]
mu = {k: sum(v ** k * wgt for v, wgt in law) for k in range(7)}
fa = [2.0, 1.0, 1.0]
fb = [1.0, 3.0, 1.0]
c0 = fa[0] * fa[1] * fa[2]
c3 = fb[0] * fb[1] * fb[2]
c1 = sum(fb[i] * fa[(i + 1) % 3] * fa[(i + 2) % 3] for i in range(3))
c2 = sum(fa[i] * fb[(i + 1) % 3] * fb[(i + 2) % 3] for i in range(3))
ident = ((mu[6] - 1) * (c0 ** 2 + c3 ** 2)
         + mu[2] * mu[4] * (c1 ** 2 + c2 ** 2 + 2 * c0 * c2 + 2 * c1 * c3)
         + 2 * c1 * c2)
vals = []
for sa_v, sa_p in law:
    for sb_v, sb_p in law:
        z = 1.0
        for i in range(3):
            z *= fa[i] * sa_v + fb[i] * sb_v
        pr = sa_p * sb_p
        vals.append(pr * z)
        vals.append(pr * z ** 2)
# E[Z], E[Z^2] over the product law
EZ = sum(((fa[0] * sa_v + fb[0] * sb_v)
          * (fa[1] * sa_v + fb[1] * sb_v)
          * (fa[2] * sa_v + fb[2] * sb_v)) * sa_p * sb_p
         for sa_v, sa_p in law for sb_v, sb_p in law)
EZ2 = sum(((fa[0] * sa_v + fb[0] * sb_v)
           * (fa[1] * sa_v + fb[1] * sb_v)
           * (fa[2] * sa_v + fb[2] * sb_v)) ** 2 * sa_p * sb_p
          for sa_v, sa_p in law for sb_v, sb_p in law)
var_emp = EZ2 - EZ ** 2
check("Var[Z] identity (mu6-1)(c0^2+c3^2)+mu2 mu4(...)+2 c1 c2",
      var_emp, ident, tol=1e-9)

print()
print(f"{sum(PASS)}/{len(PASS)} checks passed")
if all(PASS):
    print("ORACLE_TEST_ALL_PASS")
else:
    raise SystemExit("ORACLE_TEST_FAILURES")
