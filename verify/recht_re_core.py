"""Zero-float exact core for the Recht-Re certificates.

Everything here uses Python integers and fractions.Fraction only.  No float
literals, no true division operator and no power operator are used (checked by
verify/ast_audit.py).  The inverse of a nonzero Fraction q is Fraction(q.denominator, q.numerator).

Notation (see the paper, Section 3).  Words are tuples of letters in range(n).
A certificate for the pair (m, n) and the side s in {+1 ('lo'), -1 ('hi')} is an
S_n-invariant family of symmetric Gram matrices
    Y_i  (i < n)   indexed by words of length <= d = m // 2, attached to X_i,
    Y_S            attached to the slack X_S = n - (X_0 + ... + X_{n-1}),
such that, in the free algebra,
    lambda + s * sum_{distinct j_1..j_m} X_{j_1} ... X_{j_m}
        = sum_i sum_{a,b} Y_i[a,b] a^* X_i b + sum_{a,b} Y_S[a,b] a^* X_S b .
Invariance means Y_i[a,b] depends only on the orbit key below.
"""
from fractions import Fraction
import itertools
import ast


def inv(q):
    q = Fraction(q)
    if q == 0:
        raise ZeroDivisionError("inverse of zero")
    return Fraction(q.denominator, q.numerator)


def relabel(seq):
    mp = {}
    out = []
    for x in seq:
        if x not in mp:
            mp[x] = len(mp)
        out.append(mp[x])
    return tuple(out)


def key_X(a, b):
    """Orbit key of Y_0[a,b] (the middle letter is 0)."""
    k1 = ('X', len(a), len(b), relabel((0,) + tuple(a) + tuple(b)))
    k2 = ('X', len(b), len(a), relabel((0,) + tuple(b) + tuple(a)))
    return min(k1, k2)


def key_S(a, b):
    k1 = ('S', len(a), len(b), relabel(tuple(a) + tuple(b)))
    k2 = ('S', len(b), len(a), relabel(tuple(b) + tuple(a)))
    return min(k1, k2)


def key_Xi(i, a, b):
    """Orbit key of Y_i[a,b]: transpose letters i and 0, then use key_X."""
    def f(x):
        if x == i:
            return 0
        if x == 0:
            return i
        return x
    return key_X(tuple(map(f, a)), tuple(map(f, b)))


def basis(n, d):
    B = [()]
    for k in range(1, d + 1):
        B += list(itertools.product(range(n), repeat=k))
    return B


def load_params(cert):
    keys = [ast.literal_eval(k) for k in cert["keys"]]
    vals = [Fraction(v) for v in cert["params"]]
    if len(keys) != len(vals):
        raise ValueError("keys/params length mismatch")
    return dict(zip(keys, vals))


def word_reps(n, d):
    reps = set()
    for L in range(0, 2 * d + 2):
        alph = range(min(n, L)) if L else range(1)
        for w in itertools.product(alph, repeat=L):
            if relabel(w) != w:
                continue
            reps.add(min(w, relabel(tuple(reversed(w)))))
    return sorted(reps, key=lambda w: (len(w), w))


def coefficient(par, n, d, w):
    """Coefficient of the word w in the right-hand side of the certificate identity."""
    c = Fraction(0)
    L = len(w)
    for k in range(L):
        a = tuple(reversed(w[:k]))
        b = tuple(w[k + 1:])
        if len(a) <= d and len(b) <= d:
            c += par[key_Xi(w[k], a, b)] - par[key_S(a, b)]
    for k in range(L + 1):
        a = tuple(reversed(w[:k]))
        b = tuple(w[k:])
        if len(a) <= d and len(b) <= d:
            c += n * par[key_S(a, b)]
    return c


def target(lam, s, m, w):
    if len(w) == 0:
        return Fraction(lam)
    if len(w) == m and len(set(w)) == m:
        return Fraction(s)
    return Fraction(0)


def check_identity_reps(cert):
    """Check the certificate identity on every orbit representative word."""
    n, m = cert["n"], cert["m"]
    d = m // 2
    s = 1 if cert["side"] == "lo" else -1
    lam = Fraction(cert["lambda"])
    par = load_params(cert)
    for w in word_reps(n, d):
        if coefficient(par, n, d, w) != target(lam, s, m, w):
            return False
    return True


def check_identity_full(cert):
    """Independent check: expand the whole certificate over all words (feasible for small n)."""
    n, m = cert["n"], cert["m"]
    d = m // 2
    s = 1 if cert["side"] == "lo" else -1
    lam = Fraction(cert["lambda"])
    par = load_params(cert)
    B = basis(n, d)
    coef = {}

    def add(w, c):
        coef[w] = coef.get(w, Fraction(0)) + c
    for a in B:
        ra = tuple(reversed(a))
        for b in B:
            ys = par[key_S(a, b)]
            add(ra + b, n * ys)
            for j in range(n):
                add(ra + (j,) + b, -ys)
            for i in range(n):
                add(ra + (i,) + b, par[key_Xi(i, a, b)])
    words = set(coef)
    for L in range(0, 2 * d + 2):
        for w in itertools.product(range(n), repeat=L):
            words.add(w)
    for w in words:
        if coef.get(w, Fraction(0)) != target(lam, s, m, w):
            return False
    return True


def ldl_pd(M):
    """Exact test that a symmetric rational matrix is positive definite (LDL^T, no pivoting)."""
    A = [[Fraction(x) for x in row] for row in M]
    n = len(A)
    for i in range(n):
        for j in range(n):
            if A[i][j] != A[j][i]:
                return False
    for k in range(n):
        p = A[k][k]
        if p <= 0:
            return False
        ip = inv(p)
        for i in range(k + 1, n):
            f = A[i][k] * ip
            if f != 0:
                for j in range(k + 1, n):
                    A[i][j] -= f * A[k][j]
    return True


def full_grams(cert):
    n, m = cert["n"], cert["m"]
    par = load_params(cert)
    B = basis(n, m // 2)
    Y0 = [[par[key_X(a, b)] for b in B] for a in B]
    YS = [[par[key_S(a, b)] for b in B] for a in B]
    return Y0, YS


def check_psd_full(cert):
    """Y_0 >= 0 and Y_S >= 0 via exact LDL; for tight certificates Y_0 1 = 0 and Y_0 + J > 0."""
    Y0, YS = full_grams(cert)
    N = len(Y0)
    if cert["tight"]:
        for row in Y0:
            if sum(row, Fraction(0)) != 0:
                return False
        Y0 = [[Y0[i][j] + 1 for j in range(N)] for i in range(N)]
    return ldl_pd(Y0) and ldl_pd(YS)


def block_terms(n, kind):
    """Symmetry-adapted vectors spanning one copy of each isotypic component (n >= 5)."""
    if kind == 'S':
        L = list(range(n))
        triv = [[((), 1)], [((i,), 1) for i in L], [((i, i), 1) for i in L],
                [((i, j), 1) for i in L for j in L if i != j]]

        def stdc(a):
            return [[((a,), 1)], [((a, a), 1)], [((a, j), 1) for j in L if j != a],
                    [((j, a), 1) for j in L if j != a]]
        e1, e2 = 0, 1
        a, b, c, d = 0, 1, 2, 3
    else:
        L = list(range(1, n))
        triv = [[((), 1)], [((0,), 1)], [((0, 0), 1)], [((i,), 1) for i in L],
                [((0, i), 1) for i in L], [((i, 0), 1) for i in L],
                [((i, i), 1) for i in L], [((i, j), 1) for i in L for j in L if i != j]]

        def stdc(a):
            return [[((a,), 1)], [((0, a), 1)], [((a, 0), 1)], [((a, a), 1)],
                    [((a, j), 1) for j in L if j != a], [((j, a), 1) for j in L if j != a]]
        e1, e2 = 1, 2
        a, b, c, d = 1, 2, 3, 4
    std = [X + [(w, -cf) for w, cf in Y] for X, Y in zip(stdc(e1), stdc(e2))]
    sym2 = [((a, b), 1), ((b, a), 1), ((c, d), 1), ((d, c), 1),
            ((a, c), -1), ((c, a), -1), ((b, d), -1), ((d, b), -1)]
    alt = [((a, b), 1), ((b, a), -1), ((b, c), 1), ((c, b), -1), ((c, a), 1), ((a, c), -1)]
    return [triv, std, [sym2], [alt]]


def block_matrices(cert, kind):
    n = cert["n"]
    par = load_params(cert)
    key = key_X if kind == 'X' else key_S
    out = []
    for T in block_terms(n, kind):
        k = len(T)
        G = [[Fraction(0)] * k for _ in range(k)]
        for i in range(k):
            for j in range(k):
                acc = Fraction(0)
                for x, cx in T[i]:
                    for y, cy in T[j]:
                        acc += cx * cy * par[key(x, y)]
                G[i][j] = acc
        out.append(G)
    return out


def check_psd_blocks(cert):
    """Y_0 >= 0 and Y_S >= 0 via the isotypic blocks (valid for n >= 5)."""
    if cert["n"] < 5:
        raise ValueError("block reduction needs n >= 5")
    for kind in ('X', 'S'):
        for bi, G in enumerate(block_matrices(cert, kind)):
            k = len(G)
            if cert["tight"] and kind == 'X' and bi == 0:
                for row in G:
                    if sum(row, Fraction(0)) != 0:
                        return False
                G = [[G[i][j] + 1 for j in range(k)] for i in range(k)]
            if not ldl_pd(G):
                return False
    return True


# ---------------------------------------------------------------- counterexamples

def matmul(A, B):
    n, k, m = len(A), len(B), len(B[0])
    return [[sum((A[i][t] * B[t][j] for t in range(k)), Fraction(0)) for j in range(m)] for i in range(n)]


def transpose(A):
    return [list(r) for r in zip(*A)]


def distinct_product_sum(As, m):
    """sum over ordered m-tuples of distinct indices of A_{j1} ... A_{jm} (subset dynamic programming)."""
    n = len(As)
    d = len(As[0])
    I = [[Fraction(int(i == j)) for j in range(d)] for i in range(d)]
    F = {0: I}
    S = [[Fraction(0)] * d for _ in range(d)]
    masks = sorted(range(1, 1 << n), key=lambda x: bin(x).count('1'))
    for mk in masks:
        k = bin(mk).count('1')
        if k > m:
            break
        M = [[Fraction(0)] * d for _ in range(d)]
        for i in range(n):
            if mk >> i & 1:
                P = matmul(F[mk ^ (1 << i)], As[i])
                M = [[M[r][c] + P[r][c] for c in range(d)] for r in range(d)]
        F[mk] = M
        if k == m:
            S = [[S[r][c] + M[r][c] for c in range(d)] for r in range(d)]
    return S


def falling(n, m):
    r = 1
    for t in range(m):
        r *= n - t
    return r


def check_counterexample(ce):
    """Returns (ok, ratio) where ratio = v^T S v / ((n)_m v^T v) and ok means ratio < -1,
    U U^T = I exactly, A_k = n C_k C_k^T (so A_k >= 0 and sum A_k = n I)."""
    n, m, d, r = ce["n"], ce["m"], ce["d"], ce["r"]
    U = [[Fraction(x) for x in row] for row in ce["U"]]
    v = [Fraction(x) for x in ce["v"]]
    UUt = matmul(U, transpose(U))
    for i in range(d):
        for j in range(d):
            if UUt[i][j] != int(i == j):
                return False, None
    As = []
    for k in range(n):
        C = [row[k * r:(k + 1) * r] for row in U]
        A = matmul(C, transpose(C))
        As.append([[n * x for x in row] for row in A])
    S = distinct_product_sum(As, m)
    Sv = [sum((S[i][j] * v[j] for j in range(d)), Fraction(0)) for i in range(d)]
    num = sum((v[i] * Sv[i] for i in range(d)), Fraction(0))
    den = sum((x * x for x in v), Fraction(0)) * falling(n, m)
    ratio = num * inv(den)
    return ratio < -1, ratio


def pad_with_identity(As):
    """Padding lemma: append the identity matrix."""
    d = len(As[0])
    return As + [[[Fraction(int(i == j)) for j in range(d)] for i in range(d)]]
