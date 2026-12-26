r"""E5b: exhaustive check of the REAL form of thm:star-var(ii) (Appendix A).

Instance (matches sec:validation): three columns over keys a, b, c,
    f^S1 = (2, 1, 0),  f^S2 = (1, 2, 0),  f^S3 = (0, 1, 2),
sharing the position hash h and ONE admissible multiplier sigma_x per key
(shared across columns, the construction of thm:impossible(2)).  sigma follows
the two-point law of Remark rem:real-wins: r = sqrt(3/2),
    sigma = 1+r  with prob (r-1)/(2r),
    sigma = 1-r  with prob (r+1)/(2r),
with E[sigma] = 0, E[sigma^2] = 1/2, E[sigma^3] = 1, E[sigma^6] = 11.125.

Row estimator R = sum_s prod_i C_i[s] with C_i[s] = sum_{h(x)=s} f^i_x sigma_x
(real counters).  For w = 1..5 we enumerate every placement h in w^3 and every
sigma outcome (2^3 with exact probabilities) and compute Var[R] exactly.  The
theorem's form is Var[R] = c0 + c1/w + c2/w^2 with
    c0 = (mu6 - 1) Q,                      Q = sum_a X_a^2,  X_a = prod_i f^i_a
    c1 = A' (the pair layer, read off the fit),
    c2 = mu2^3 * sum_{a<b<c} T3(a,b,c),
where T3 sums over the 90 placements of the three keys into the six factor
slots (two per column, each key used twice) the product of the six factor
values.

We fit (c0, c1, c2) at w = 1, 2, 3, predict w = 4, 5, and check the constant
and triple layers against their closed forms.  Deterministic, no RNG.
"""
import itertools
import os

import numpy as np

OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "..", "results"))

FC = np.array([[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 1.0, 2.0]])  # columns x keys
KEYS = ("a", "b", "c")

R = np.sqrt(3.0 / 2.0)
P1 = (R - 1) / (2 * R)          # prob of sigma = 1+r
P2 = (R + 1) / (2 * R)          # prob of sigma = 1-r
SIG = (1 + R, 1 - R)
PROB = (P1, P2)

mu = {k: sum(p * s ** k for s, p in zip(SIG, PROB)) for k in range(7)}
MU2, MU6 = mu[2], mu[6]


def row_value(assign, sigma):
    """Re R for one placement (bucket per key) and one sigma assignment."""
    w = max(assign) + 1
    buckets = {}
    for x, b in enumerate(assign):
        buckets.setdefault(b, []).append(x)
    total = 0.0
    for members in buckets.values():
        z = 1.0
        for i in range(3):
            z *= sum(FC[i][x] * sigma[x] for x in members)
        total += z
    return total


def exact_var(w):
    """Exact Var[R] at width w over all placements and sigma outcomes."""
    m2 = 0.0
    m1 = 0.0
    for assign in itertools.product(range(w), repeat=3):
        for si in itertools.product((0, 1), repeat=3):
            sigma = [SIG[k] for k in si]
            pr = 1.0 / w ** 3                 # placement probability
            for k in si:
                pr *= PROB[k]
            v = row_value(assign, sigma)
            m1 += pr * v
            m2 += pr * v * v
    return m2 - m1 * m1


def T3(a, b, c):
    """Sum over the 90 placements of keys a, b, c into six factor slots
    (two per column, each key used twice) of the product of the six factor
    values.  A placement assigns to each of the six slots (column i has two
    slots) one key, with every key used exactly twice."""
    total = 0.0
    for slots in itertools.product((a, b, c), repeat=6):
        if slots.count(a) != 2 or slots.count(b) != 2 or slots.count(c) != 2:
            continue
        prod = 1.0
        for col in range(3):          # two slots per column
            for k in (slots[2 * col], slots[2 * col + 1]):
                prod *= FC[col][k]
        total += prod
    return total


def main():
    print("E5b real-form check of thm:star-var(ii) (two-point multiplier)")
    print("=" * 72)
    print(f"moment check: E[sigma]={mu[1]:.6g} E[sigma^2]={MU2:.6g} "
          f"E[sigma^3]={mu[3]:.6g} E[sigma^6]={MU6:.6g}")
    X = np.prod(FC, axis=0)
    Q = float((X ** 2).sum())
    print(f"X = {X}   Q = {Q}   (mu6-1)Q = {(MU6 - 1) * Q:.6g}")
    print()

    vs = [exact_var(w) for w in (1, 2, 3, 4, 5)]
    for w, v in zip((1, 2, 3, 4, 5), vs):
        print(f"w={w}: enumerated Var[R] = {v:.12g}")

    A = np.array([[1.0, 1 / w, 1 / w ** 2] for w in (1, 2, 3)])
    c0, c1, c2 = np.linalg.solve(A, np.array(vs[:3]))
    print(f"\nfitted at w=1,2,3: c0={c0:.12g}  c1={c1:.12g}  c2={c2:.12g}")
    for w, v in zip((4, 5), vs[3:]):
        pred = c0 + c1 / w + c2 / w ** 2
        print(f"  predict w={w}: {pred:.12g}  enumerated {v:.12g}  "
              f"rel err {abs(pred - v) / abs(v):.2e}")

    # closed forms for the constant and triple layers
    t3 = T3(0, 1, 2)
    c2_closed = MU2 ** 3 * t3
    print(f"T3 (90 placements) = {t3:.6g}   mu2^3 = {MU2 ** 3:.6g}   "
          f"c2 closed = {c2_closed:.12g}")

    print(f"\nsummary: fitted c0={c0:.12g} = (mu6-1)Q = {(MU6 - 1) * Q:.12g}; "
          f"fitted c1={c1:.12g}; fitted c2={c2:.12g} = mu2^3*T3 = {c2_closed:.12g}")
    ok = (abs(c0 - (MU6 - 1) * Q) < 1e-9 * max(1, abs(c0))
          and abs(c2 - c2_closed) < 1e-9 * max(1, abs(c2)))
    print("FORM MATCHES ENUMERATION" if ok else "*** FORM MISMATCH ***")
    if not ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
