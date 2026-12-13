import numpy as np, sys, math, json, time
import flint
from bsos import solve
from certify import ldl_pd

Q = flint.fmpq


def exact_bcert(n, m, side, tight, D=2**30, lam=None, fullcheck=False):
    lamv = math.perm(n, m) if lam is None else lam
    try:
        pr, bm, _, pv, tt, t = solve(n, m, side, lam_fixed=lamv, tight=tight)
        assert pv is not None
    except Exception:
        pr, bm, _, pv, tt, t = solve(n, m, side, tight=tight)
    P = pr.P
    sg = 1 if side == 'lo' else -1
    Mc = pr.M.tocoo()
    R = len(pr.reps)
    rows = [[Q(0)] * P for _ in range(R)]
    for i, j, v in zip(Mc.row, Mc.col, Mc.data):
        rows[i][j] += Q(int(v))
    lamq = Q(lamv) if not isinstance(lamv, flint.fmpq) else lamv
    rhs = [Q(sg * int(pr.top[r])) + lamq * int(pr.e0[r]) for r in range(R)]
    k0, M0 = bm['X'][0]
    if tight:
        for a in range(k0):
            row = [Q(0)] * P
            for b in range(k0):
                for j in np.nonzero(M0[a * k0 + b])[0]:
                    row[j] += Q(int(round(M0[a * k0 + b][j])))
            rows.append(row); rhs.append(Q(0))
    C = flint.fmpq_mat(len(rows), P + 1, [x for r, c in zip(rows, rhs) for x in r + [c]])
    Rr, rank = C.rref()
    for i in range(rank):
        assert any(Rr[i, j] != 0 for j in range(P)), "inconsistent system"
    Rm = flint.fmpq_mat(rank, P, [Rr[i, j] for i in range(rank) for j in range(P)])
    rv = flint.fmpq_mat(rank, 1, [Rr[i, P] for i in range(rank)])
    p0 = flint.fmpq_mat(P, 1, [Q(int(round(x * D)), D) for x in pv])
    p = p0 + Rm.transpose() * ((Rm * Rm.transpose()).solve(rv - Rm * p0))
    pe = [p[i, 0] for i in range(P)]
    for r, c in zip(rows, rhs):
        assert sum((a * b for a, b in zip(r, pe)), Q(0)) == c
    ok = True
    for kind in ('X', 'S'):
        for bi, (k, Mb) in enumerate(bm[kind]):
            B = [[sum((Q(int(round(Mb[i * k + j][q]))) * pe[q] for q in np.nonzero(Mb[i * k + j])[0]), Q(0))
                  for j in range(k)] for i in range(k)]
            for i in range(k):
                for j in range(k):
                    assert B[i][j] == B[j][i]
            if tight and kind == 'X' and bi == 0:
                B = [[B[i][j] + 1 for j in range(k)] for i in range(k)]
            r_ = ldl_pd(B)
            ok = ok and r_[0]
    res = {"n": n, "m": m, "side": side, "tight": tight, "lambda": str(lamq), "blocks_PD": ok,
           "margin": (None if t is None else float(t)), "params": [str(x) for x in pe],
           "keys": [repr(k) for k, _ in sorted(pr.par.items(), key=lambda kv: kv[1])]}
    if fullcheck:
        N = pr.N
        Y0 = [[pe[pr.G0[a, b]] for b in range(N)] for a in range(N)]
        YS = [[pe[pr.GS[a, b]] for b in range(N)] for a in range(N)]
        if tight:
            Y0 = [[Y0[a][b] + Q(1, N) for b in range(N)] for a in range(N)]
        res["full_PD"] = (ldl_pd(Y0)[0], ldl_pd(YS)[0])
    return ok, res


if __name__ == "__main__":
    n, m = int(sys.argv[1]), int(sys.argv[2])
    side = sys.argv[3]
    tight = 'tight' in sys.argv
    full = 'full' in sys.argv
    t0 = time.time()
    ok, res = exact_bcert(n, m, side, tight, fullcheck=full)
    json.dump(res, open(f"bcert_{n}_{m}_{side}.json", "w"))
    print(n, m, side, "tight" if tight else "", "blocks PD:", ok, "full:", res.get("full_PD"),
          "margin", res["margin"], "time", round(time.time() - t0, 1), flush=True)
