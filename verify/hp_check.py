#!/usr/bin/env python3
"""Layer (b): 50-digit mpmath audit (independent of the exact layer's LDL)."""
import json, os, sys, glob
from fractions import Fraction
import mpmath as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recht_re_core as core
mp.mp.dps = 50
CERTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "certs")


def M(F):
    return mp.matrix([[mp.mpf(x.numerator) / x.denominator for x in row] for row in F])


def min_eig(F):
    E = mp.eigsy(M(F), eigvals_only=True)
    return min(E[i] for i in range(len(F)))


def main():
    ok = True
    for f in sorted(glob.glob(os.path.join(CERTS, "counterexample_*.json"))):
        ce = json.load(open(f))
        n, m, d, r = ce["n"], ce["m"], ce["d"], ce["r"]
        U = [[Fraction(x) for x in row] for row in ce["U"]]
        As = []
        for k in range(n):
            C = [row[k * r:(k + 1) * r] for row in U]
            A = core.matmul(C, core.transpose(C))
            As.append([[n * x for x in row] for row in A])
        S = core.distinct_product_sum(As, m)
        lmin = min_eig(S) / core.falling(n, m)
        T = [[sum(A[i][j] for A in As) for j in range(d)] for i in range(d)]
        tmax = max(mp.eigsy(M(T), eigvals_only=True)) / n
        good = lmin < -1 and abs(tmax - 1) < mp.mpf(10) ** -45
        ok &= good
        print("HP %s: lambda_max(sum A/n) = %s, lambda_min(S)/(n)_m = %s  %s"
              % (os.path.basename(f), mp.nstr(tmax, 20), mp.nstr(lmin, 30), "PASS" if good else "FAIL"))
        if "nearoptimal" in f:
            lower = -lmin * core.falling(n, m)
            print("HP sharp constant lower bound: lambda*(5,5) >= %s" % mp.nstr(lower, 25))
    sharp = json.load(open(os.path.join(CERTS, "sos_m5_n05_lo_sharpconstant.json")))
    print("HP sharp constant upper bound (exact certificate): lambda*(5,5) <= %s = %s"
          % (sharp["lambda"], mp.nstr(mp.mpf(Fraction(sharp["lambda"]).numerator) / Fraction(sharp["lambda"]).denominator, 25)))
    worst = None
    for f in sorted(glob.glob(os.path.join(CERTS, "sos_*.json"))):
        cert = json.load(open(f))
        if cert["n"] >= 5:
            mats = []
            for kind in ("X", "S"):
                for bi, G in enumerate(core.block_matrices(cert, kind)):
                    if cert["tight"] and kind == "X" and bi == 0:
                        G = [[G[i][j] + 1 for j in range(len(G))] for i in range(len(G))]
                    mats.append(G)
        else:
            Y0, YS = core.full_grams(cert)
            if cert["tight"]:
                Y0 = [[Y0[i][j] + 1 for j in range(len(Y0))] for i in range(len(Y0))]
            mats = [Y0, YS]
        e = min(min_eig(G) for G in mats)
        good = e > 0
        ok &= good
        worst = e if worst is None else min(worst, e)
        print("HP %s: min eigenvalue over Gram blocks = %s  %s" % (os.path.basename(f), mp.nstr(e, 15), "PASS" if good else "FAIL"))
    print("HP smallest Gram-block eigenvalue over all certificates: %s" % mp.nstr(worst, 15))
    print("HP_ALL_PASS" if ok else "HP_FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
