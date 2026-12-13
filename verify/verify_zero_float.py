#!/usr/bin/env python3
"""Layer (a): exact rational verification of every certificate and counterexample.

Prints ALL_PASS on success.  Zero floats (see ast_audit.py).
Usage: python verify/verify_zero_float.py [--quick]
"""
import json, os, sys, glob
from fractions import Fraction
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recht_re_core as core

HERE = os.path.dirname(os.path.abspath(__file__))
CERTS = os.path.join(HERE, "..", "certs")


def load(name):
    with open(os.path.join(CERTS, name)) as fh:
        return json.load(fh)


def main(quick=False):
    ok_all = True
    results = []
    files = sorted(glob.glob(os.path.join(CERTS, "sos_*.json")))
    for f in files:
        cert = json.load(open(f))
        n, m = cert["n"], cert["m"]
        lam = Fraction(cert["lambda"])
        ident = core.check_identity_reps(cert)
        if n >= 5:
            psd = core.check_psd_blocks(cert)
        else:
            psd = core.check_psd_full(cert)
        extra = ""
        if n <= (6 if quick else 8):
            full_id = core.check_identity_full(cert)
            full_psd = core.check_psd_full(cert)
            extra = " full_identity=%s full_psd=%s" % (full_id, full_psd)
            ident = ident and full_id
            psd = psd and full_psd
        good = ident and psd
        ok_all &= good
        tag = "lower" if cert["side"] == "lo" else "upper"
        print("SOS (m,n)=(%d,%d) %s side, lambda=%s, (n)_m=%d: identity=%s psd=%s%s -> %s"
              % (m, n, tag, lam, core.falling(n, m), ident, psd, extra, "PASS" if good else "FAIL"))
        results.append((m, n, cert["side"], lam, good))
    # the Recht-Re statement needs lambda <= (n)_m on both sides
    for (m, n, side, lam, good) in results:
        if lam == core.falling(n, m) and not good:
            ok_all = False
    # coverage: the theorems need these exact certificates at lambda = (n)_m
    have = set((m, n, side) for (m, n, side, lam, good) in results if good and lam == core.falling(n, m))
    need = set()
    for n in range(4, 21):
        need |= {(4, n, "lo"), (4, n, "hi")}
    for n in range(6, 21):
        need |= {(5, n, "lo"), (5, n, "hi")}
    need.add((5, 5, "hi"))
    missing = sorted(need - have)
    print("COVERAGE m=4: n=4..20 both sides; m=5: n=6..20 both sides and (5,5) upper side: %s"
          % ("PASS" if not missing else "MISSING %s" % missing))
    ok_all &= not missing
    # counterexamples
    for f in sorted(glob.glob(os.path.join(CERTS, "counterexample_*.json"))):
        ce = json.load(open(f))
        good, ratio = core.check_counterexample(ce)
        ok_all &= good
        print("COUNTEREXAMPLE %s: (m,n)=(%d,%d), dim %d: lambda_min ratio <= %s (nearby fraction %s) < -1: %s"
              % (os.path.basename(f), ce["m"], ce["n"], ce["d"], "v^TSv/((n)_m|v|^2)",
                 str(ratio.limit_denominator(1000000000)) if ratio is not None else None, "PASS" if good else "FAIL"))
    # padding lemma, exact, on the small counterexample: (5,5) -> (6,6) -> (7,7)
    ce = load("counterexample_5_5_dim4.json")
    U = [[Fraction(x) for x in row] for row in ce["U"]]
    n, r, d = ce["n"], ce["r"], ce["d"]
    As = []
    for k in range(n):
        C = [row[k * r:(k + 1) * r] for row in U]
        A = core.matmul(C, core.transpose(C))
        As.append([[n * x for x in row] for row in A])
    S5 = core.distinct_product_sum(As, 5)
    pads = [(6, 6)] if quick else [(6, 6), (7, 7)]
    cur = As
    for (mm, nn) in pads:
        cur = core.pad_with_identity(cur)
        Sp = core.distinct_product_sum(cur, mm)
        # W_{n+1,n+1} = W_{n,n}  <=>  S_{n+1} = (n+1) S_n
        fac = core.falling(nn, mm) * core.inv(core.falling(5, 5))
        same = all(Sp[i][j] == fac * S5[i][j] for i in range(d) for j in range(d))
        ok_all &= same
        print("PADDING LEMMA exact check (5,5) -> (%d,%d): W equal: %s" % (mm, nn, "PASS" if same else "FAIL"))
    print("ALL_PASS" if ok_all else "SOME_FAIL")
    return ok_all


if __name__ == "__main__":
    sys.exit(0 if main("--quick" in sys.argv) else 1)
