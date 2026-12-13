# Isotypic block-diagonal version of the orbit-reduced NC-SOS (valid for n >= 5).
import numpy as np, sys, math, time
import cvxpy as cp
from osos import Problem


def vec(pr, terms):
    v = np.zeros(pr.N)
    for w, c in terms:
        v[pr.idx[tuple(w)]] += c
    return v


def block_terms(n, kind):
    """Symmetry-adapted test vectors (as lists of (word, coef)) for each isotypic block."""
    if kind == 'S':
        L = range(n)
        triv = [[((), 1)], [((i,), 1) for i in L], [((i, i), 1) for i in L],
                [((i, j), 1) for i in L for j in L if i != j]]

        def stdc(a):
            return [[((a,), 1)], [((a, a), 1)], [((a, j), 1) for j in L if j != a],
                    [((j, a), 1) for j in L if j != a]]
        e1, e2 = 0, 1
        a, b, c, d = 0, 1, 2, 3
    else:
        L = range(1, n)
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


def block_maps(pr):
    out = {}
    for kind, G in (('X', pr.G0), ('S', pr.GS)):
        out[kind] = []
        for T in block_terms(pr.n, kind):
            W = [vec(pr, t) for t in T]
            k = len(W)
            Mb = np.zeros((k * k, pr.P))
            for i in range(k):
                for j in range(k):
                    np.add.at(Mb[i * k + j], G.ravel(), np.outer(W[i], W[j]).ravel())
            out[kind].append((k, Mb))
    return out


def solve(n, m, side, lam_fixed=None, tight=False, verbose=False):
    pr = Problem(n, m)
    bm = block_maps(pr)
    p = cp.Variable(pr.P)
    lam = cp.Variable()
    t = cp.Variable()
    sg = 1.0 if side == 'lo' else -1.0
    cons = [pr.M @ p == sg * pr.top + lam * pr.e0]
    mats = []
    for kind in ('X', 'S'):
        for bi, (k, Mb) in enumerate(bm[kind]):
            B = cp.reshape(Mb @ p, (k, k), order='C')
            if tight and kind == 'X' and bi == 0:
                one = np.ones(k)
                cons.append(B @ one == 0)
                B = B + np.outer(one, one)
            mats.append((B, k))
    if lam_fixed is None:
        cons += [(B + B.T) / 2 >> 0 for B, k in mats]
        obj = cp.Minimize(lam)
    else:
        cons += [lam == lam_fixed, t <= 1] + [(B + B.T) / 2 >> t * np.eye(k) for B, k in mats]
        obj = cp.Maximize(t)
    prob = cp.Problem(obj, cons)
    t0 = time.time()
    prob.solve(solver=cp.CLARABEL, verbose=verbose)
    return pr, bm, lam.value, p.value, time.time() - t0, t.value


if __name__ == "__main__":
    n, m = int(sys.argv[1]), int(sys.argv[2])
    side = sys.argv[3]
    pr, bm, l, pv, tt, _ = solve(n, m, side)
    msg = ""
    if pr.N <= 200:
        Y0 = pv[pr.G0]; YS = pv[pr.GS]
        msg = "full min eig Y0,YS: %.3g %.3g" % (np.linalg.eigvalsh(Y0)[0], np.linalg.eigvalsh(YS)[0])
    print(n, m, side, "lambda*", l, "ratio", l / math.perm(n, m), "time", round(tt, 2), msg, flush=True)
