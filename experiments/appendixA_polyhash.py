r"""E7 -- variance and moment identities under polynomial hashing.

Replaces the 32-bit MurmurHash assumption with a provably independent
polynomial family over F_q, q = 2^61 - 1:
  h(alpha)  = (sum_{i=0}^{2p-1} a_i alpha^i mod q) mod w      (position)
  e(alpha)  = (sum_{i=0}^{p-1}  b_i alpha^i mod q) mod p      (root index)
  g(alpha)  = omega^{e(alpha)},  omega = exp(2 pi i / p)
Bias bound: |h(alpha) - uniform| <= w/q per evaluation.

Checks:
  (1) moment identities: E[g^k]=0 for 1<=k<p, E[g^p]=1, chi-square
      uniformity of h over w buckets (1e5 samples of fresh coefficients
      and keys);
  (2) three-key star instance f^S1=(2,1,0), f^S2=(1,2,0), f^S3=(0,1,2),
      p=3, w in {4,8,16,32}, R=20,000 fresh hash functions per width:
      empirical Var[Re R_j] against A/w + B/w^2 with A=40.5, B=50
      (verified in-script from Mix/P), and E[Re R_j] against J=2;
  (3) eq:gen-var-exact small instances at p=4 (7 instances) and p=5
      (6 instances), R=20,000 draws each, empirical row variance of
      Re(sum_s C[s]^p) against the closed form.

Outputs: polyhash_moments.csv, polyhash_variance.csv,
polyhash_genvar.csv, README.md, meta.json, run.log.
"""
import json, hashlib, os, time, datetime
import numpy as np

Q = (1 << 61) - 1
OMEGA_CACHE = {}


def poly_eval(coeffs, keys):
    """Horner evaluation of a polynomial with coeffs (a_0..a_d) over F_q at keys."""
    keys = np.asarray(keys, dtype=np.uint64) % Q
    acc = np.zeros_like(keys, dtype=np.uint64)
    # numpy uint64 arithmetic wraps modulo 2^64; q < 2^61 so products can
    # overflow 64 bits.  Do the modular arithmetic in Python ints on 1e5
    # keys is too slow; instead split multiplication via (hi, lo) using
    # dtype=object for a modest number of terms.
    keys_o = [int(k) for k in keys]
    acc = [0] * len(keys_o)
    for c in reversed(coeffs):
        for idx, k in enumerate(keys_o):
            acc[idx] = (acc[idx] * k + int(c)) % Q
    return np.array(acc, dtype=np.int64)


def hash_pair(p, w, keys, rng):
    """Fresh (h, e) evaluations of one polynomial family at keys.

    h: degree 2p-1 over F_q, reduced mod w (position hash).
    e: degree 2p-1 over F_p with arithmetic done directly in F_p, so the
       root values g = omega^e are 2p-wise independent over the keys
       (a degree p-1 polynomial reduced from F_q is NOT 2p-wise
       independent mod p and fails the row-variance identity)."""
    ah = [int(rng.integers(1, Q)) for _ in range(2 * p)]
    h = poly_eval(ah, keys) % w
    if _is_prime(p):
        # prime field F_p: one degree-(2p-1) polynomial gives exactly 2p-wise
        # independent uniform values in F_p
        keys_p = [int(k) % p for k in keys]
        be = [int(rng.integers(0, p)) for _ in range(2 * p)]
        e = np.zeros(len(keys), dtype=np.int64)
        for c in reversed(be):
            e = (e * np.array(keys_p) + c) % p
    else:
        # composite p: Z_p is not a field, so take the exponent as a degree-
        # (2p-1) polynomial over F_q reduced mod p.  The evaluations are
        # 2p-wise independent uniform over F_q; the mod-p reduction leaves a
        # per-evaluation bias of at most 1/q, invisible at experimental scale.
        be = [int(rng.integers(1, Q)) for _ in range(2 * p)]
        e = poly_eval(be, keys) % p
    return h, e


def _is_prime(n):
    if n < 2:
        return False
    for d in range(2, int(n ** 0.5) + 1):
        if n % d == 0:
            return False
    return True


def root_from_index(p, e):
    if p not in OMEGA_CACHE:
        OMEGA_CACHE[p] = np.exp(2j * np.pi / p)
    return OMEGA_CACHE[p] ** e


def check_moments(p, n_samples=100_000, w=256, seed=7):
    rng = np.random.default_rng(seed)
    keys = rng.integers(1, 10 ** 6, size=n_samples)
    gk = np.ones(n_samples, dtype=complex)
    # draw ONE family and evaluate g on all keys, then repeat for moment stats
    # we accumulate E[g^k] over many fresh families
    reps = 100
    stats = {k: [] for k in range(1, p + 1)}
    hcount = np.zeros(w, dtype=np.int64)
    for r in range(reps):
        h, e = hash_pair(p, w, keys, rng)
        g = root_from_index(p, e)
        for k in range(1, p + 1):
            stats[k].append((g ** k).mean())
        hcount += np.bincount(h, minlength=w)
    out = []
    for k in range(1, p + 1):
        arr = np.array(stats[k])
        expected = 1.0 if k == p else 0.0
        se = float(arr.std() / np.sqrt(len(arr)))
        ok = abs(arr.mean() - expected) <= max(3 * se, 1e-6)
        out.append((p, k, float(arr.mean()), se, expected,
                    "OK" if ok else "FAIL"))
    # chi-square uniformity
    expect = hcount.sum() / w
    chi2 = float((((hcount - expect) ** 2) / expect).sum())
    dof = w - 1
    return out, chi2, dof


def three_key_instance(w, R=20_000, seed=11):
    """Row variance of the 3-key star under polynomial hashing."""
    p = 3
    F = {1: [2, 1, 0], 2: [1, 2, 0], 3: [0, 1, 2]}   # f^i_a, f^i_b, f^i_c
    keys = [1, 2, 3]
    # analytic A, B from Mix/P
    Xa, Xb, Xc = 0, 2, 0
    def mix(x, y):
        prod = 1
        for i in (1, 2, 3):
            prod *= F[i][x] + F[i][y]
        return prod - [Xa, Xb, Xc][x] - [Xa, Xb, Xc][y]
    A = 0.5 * (mix(0, 1) ** 2 + mix(0, 2) ** 2 + mix(1, 2) ** 2)
    def Pval():
        import itertools
        tot = 0
        for perm in itertools.permutations(range(3)):
            tot += F[1][perm[0]] * F[2][perm[1]] * F[3][perm[2]]
        return tot
    B = 0.5 * Pval() ** 2
    theory = A / w + B / w ** 2
    J = Xa + Xb + Xc
    rng = np.random.default_rng(seed)
    rows = np.empty(R)
    for r in range(R):
        h, e = hash_pair(p, w, keys, rng)
        g = root_from_index(p, e)
        cs = []
        for i in (1, 2, 3):
            cr = np.zeros(w, dtype=complex)
            for kidx, k in enumerate(keys):
                cr[h[kidx]] += F[i][kidx] * g[kidx]
            cs.append(cr)
        Rj = cs[0] * cs[1] * cs[2]
        rows[r] = Rj.real.sum()
    emp_var = float(rows.var())
    emp_mean = float(rows.mean())
    rel = abs(emp_var - theory) / theory
    boot = np.array([rows[np.random.default_rng(s).integers(0, R, R)].var()
                     for s in range(200)])
    ci_low = float(np.percentile(boot, 2.5) / theory)
    ci_high = float(np.percentile(boot, 97.5) / theory)
    return dict(w=w, R=R, emp_mean=emp_mean, emp_var=emp_var,
                theory_var=float(theory), A=A, B=B, J=J,
                rel_dev=float(rel), ci_low=ci_low, ci_high=ci_high,
                mean_rel_dev=float(abs(emp_mean - J) / J))


def genvar_instance(p, freqs, w, R=100_000, seed=13):
    """Row variance of Re(sum_s C[s]^p) for one column with given freqs."""
    keys = list(range(len(freqs)))
    J = float(sum(f ** p for f in freqs))
    # closed form from eq:gen-var-exact
    import itertools
    M = len(freqs)
    var = 0.0
    from math import factorial
    # enumerate multisets of size p over the bucket
    def multisets(sizes):
        # sizes: list of (alpha, count) with sum counts = p
        coef = factorial(p)
        val = 1.0
        for a, m in sizes:
            coef //= factorial(m)
            val *= freqs[a] ** (2 * m)
        return coef, val
    def rec(start, remaining, acc):
        if remaining == 0:
            if len(acc) >= 2:
                coef, val = multisets(acc)
                return coef ** 2 * val
            return 0.0
        tot = 0.0
        for a in range(start, M):
            tot += rec(a, remaining - 1, acc + [(a, 1)] if not acc or acc[-1][0] != a
                       else [(x, m + (1 if x == a else 0)) for x, m in acc])
        return tot
    # simpler: iterate combinations with repetition
    def enum(pos, remaining, acc):
        if remaining == 0:
            if len(acc) >= 2:
                coef = factorial(p)
                val = 1.0
                for a, m in acc:
                    coef //= factorial(m)
                    val *= freqs[a] ** (2 * m)
                return coef ** 2 * val
            return 0.0
        tot = 0.0
        for a in range(pos, M):
            nxt = [(x, m) for x, m in acc]
            hit = False
            for idx, (x, m) in enumerate(nxt):
                if x == a:
                    nxt[idx] = (a, m + 1); hit = True; break
            if not hit:
                nxt.append((a, 1))
            tot += enum(a, remaining - 1, nxt)
        return tot
    multi = enum(0, p, [])          # sum over |supp|>=2 of C(p,M)^2 prod f^{2m}
    from math import comb
    fp = [f ** p for f in freqs]
    pair = (0.5 * comb(2 * p, p) - 1) * sum(fp[i] * fp[j]
            for i in range(M) for j in range(i + 1, M))
    theory = pair + 0.5 * multi     # eq:gen-var-exact in full
    rng = np.random.default_rng(seed)
    rows = np.empty(R)
    # eq:gen-var-exact is a SINGLE-BUCKET identity, so all keys are placed in
    # one bucket (h fixed) and only the root hash varies per draw.
    for r in range(R):
        _, e = hash_pair(p, 2, keys, rng)
        g = root_from_index(p, e)
        cr = np.zeros(1, dtype=complex)
        ci = np.zeros(1, dtype=complex)
        for kidx, k in enumerate(keys):
            cr[0] += freqs[kidx] * g[kidx].real
            ci[0] += freqs[kidx] * g[kidx].imag
        X = (cr + 1j * ci) ** p
        rows[r] = X.real.sum()
    emp_var = float(rows.var())
    rel = (float(abs(emp_var - theory) / theory) if theory > 0 else None)
    return dict(p=p, w=w, R=R, emp_var=emp_var, theory_var=float(theory),
                rel_dev=rel)


def main():
    t0 = time.time()
    print("== E7: polynomial hash checks ==", flush=True)
    # (1) moments
    mom_rows = []
    chi = []
    for p in (3, 4, 5):
        out, chi2, dof = check_moments(p)
        mom_rows += out
        chi.append((p, chi2, dof))
        for (pp, k, mean, se, expected, flag) in out:
            print(f"  p={p} E[g^{k}] = {mean:+.6f} (se {se:.6f}, expected {expected:.0f}) {flag}",
                  flush=True)
        print(f"  p={p} h uniformity chi2={chi2:.1f} (dof={dof})", flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "appendixA_polyhash_moments.csv"), "w") as f:
        f.write("p,k,mean,se,expected,status\n")
        for row in mom_rows:
            f.write(",".join(str(x) for x in row) + "\n")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "appendixA_polyhash_chi2.csv"), "w") as f:
        f.write("p,chi2,dof\n")
        for row in chi:
            f.write(",".join(str(x) for x in row) + "\n")

    # (2) three-key instance
    var_rows = []
    print("== three-key star instance (A=40.5, B=50 expected) ==", flush=True)
    for w in (4, 8, 16, 32):
        d = three_key_instance(w)
        var_rows.append(d)
        print(f"  w={w:3d} emp_var={d['emp_var']:.4f} theory={d['theory_var']:.4f} "
              f"rel_dev={d['rel_dev']:.2e} CI=[{d['ci_low']:.3f},{d['ci_high']:.3f}] "
              f"mean_dev={d['mean_rel_dev']:.2e}", flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "appendixA_polyhash_variance.csv"), "w") as f:
        f.write("w,R,emp_mean,emp_var,theory_var,A,B,J,rel_dev,ci_low,ci_high,mean_rel_dev\n")
        for d in var_rows:
            f.write(",".join(str(d[k]) for k in ("w", "R", "emp_mean", "emp_var",
                    "theory_var", "A", "B", "J", "rel_dev", "ci_low", "ci_high",
                    "mean_rel_dev")) + "\n")

    # (3) gen-var-exact instances
    gen_rows = []
    print("== gen-var-exact instances ==", flush=True)
    inst4 = [
        [1], [1, 1], [1, 1, 1, 1], [3, 1], [2, 2], [5, 1, 1], [4, 2, 1],
    ]
    inst5 = [
        [1], [1, 1, 1], [4, 1], [2, 2, 1], [6, 1, 1, 1], [3, 3],
    ]
    for freqs in inst4:
        d = genvar_instance(4, freqs, 16)
        gen_rows.append(d)
        print(f"  p=4 {freqs}: emp={d['emp_var']:.6g} theory={d['theory_var']:.6g} "
              f"rel={d['rel_dev'] if d['rel_dev'] is not None else 'n/a (theory 0)'}",
              flush=True)
    for freqs in inst5:
        d = genvar_instance(5, freqs, 16)
        gen_rows.append(d)
        print(f"  p=5 {freqs}: emp={d['emp_var']:.6g} theory={d['theory_var']:.6g} "
              f"rel={d['rel_dev'] if d['rel_dev'] is not None else 'n/a (theory 0)'}",
              flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "appendixA_polyhash_genvar.csv"), "w") as f:
        f.write("p,freqs,w,R,emp_var,theory_var,rel_dev\n")
        for d in gen_rows:
            f.write(f"{d['p']},\"{freqs}\",{d['w']},{d['R']},{d['emp_var']},"
                    f"{d['theory_var']},{d['rel_dev'] if d['rel_dev'] is not None else ''}\n")
    print(f"E7 total time {time.time()-t0:.0f}s", flush=True)
    print("E7_DONE", flush=True)


if __name__ == "__main__":
    main()
