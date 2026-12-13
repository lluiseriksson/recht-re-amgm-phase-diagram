import json, os, sys, copy, random
from fractions import Fraction
import pytest
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "verify"))
import recht_re_core as core
import ast_audit


def cert(m, n, side):
    with open(os.path.join(ROOT, "certs", "sos_m%d_n%02d_%s.json" % (m, n, side))) as fh:
        return json.load(fh)


def ce(name):
    with open(os.path.join(ROOT, "certs", name)) as fh:
        return json.load(fh)


@pytest.mark.parametrize("m,n,side", [(4, 4, "lo"), (4, 4, "hi"), (4, 6, "hi"), (5, 6, "lo"), (5, 5, "hi"), (4, 20, "lo"), (5, 20, "hi")])
def test_certificate_passes(m, n, side):
    c = cert(m, n, side)
    assert Fraction(c["lambda"]) == core.falling(n, m)
    assert core.check_identity_reps(c)
    assert (core.check_psd_blocks(c) if n >= 5 else core.check_psd_full(c))


@pytest.mark.parametrize("m,n,side", [(4, 4, "hi"), (5, 6, "lo")])
def test_full_expansion_agrees(m, n, side):
    c = cert(m, n, side)
    assert core.check_identity_full(c)
    assert core.check_psd_full(c)


def test_negative_tampered_lambda():
    c = cert(4, 5, "lo")
    c["lambda"] = str(Fraction(c["lambda"]) - 1)
    assert not core.check_identity_reps(c)


def test_negative_tampered_param():
    c = cert(5, 7, "hi")
    c["params"][3] = str(Fraction(c["params"][3]) + Fraction(1, 10 ** 6))
    assert not core.check_identity_reps(c)


def test_negative_wrong_n():
    c = cert(5, 6, "lo")
    c["n"] = 7
    c["lambda"] = str(core.falling(7, 5))
    assert not core.check_identity_reps(c)


def test_negative_tight_side_needs_kernel():
    c = cert(4, 6, "hi")
    k = [i for i, key in enumerate(c["keys"]) if key.startswith("('X', 0, 0")][0]
    c["params"][k] = str(Fraction(c["params"][k]) + 1)
    assert not core.check_psd_blocks(c) or not core.check_identity_reps(c)


def test_ldl_controls():
    assert core.ldl_pd([[2, 1], [1, 2]])
    assert not core.ldl_pd([[1, 2], [2, 1]])
    assert not core.ldl_pd([[1, 1], [1, 1]])
    assert not core.ldl_pd([[1, 0], [1, 1]])  # not symmetric


def test_counterexamples():
    ok, r = core.check_counterexample(ce("counterexample_5_5_dim4.json"))
    assert ok and r < Fraction(-104, 100)
    ok, r = core.check_counterexample(ce("counterexample_5_5_dim6_nearoptimal.json"))
    assert ok and r < Fraction(-1205, 1000)


def test_negative_counterexample_broken_frame():
    c = ce("counterexample_5_5_dim4.json")
    c["U"][0][0] = str(Fraction(c["U"][0][0]) + Fraction(1, 1000))
    ok, r = core.check_counterexample(c)
    assert not ok and r is None


def test_negative_equal_matrices_satisfy_bound():
    # A_i = I: sum over distinct tuples = (n)_m I, ratio +1, no violation
    d = 2
    As = [[[Fraction(int(i == j)) for j in range(d)] for i in range(d)] for _ in range(5)]
    S = core.distinct_product_sum(As, 5)
    assert S == [[Fraction(120 * int(i == j)) for j in range(d)] for i in range(d)]


def test_padding_lemma_random():
    rnd = random.Random(1)
    d = 2
    As = []
    for _ in range(4):
        C = [[Fraction(rnd.randint(-3, 3)) for _ in range(2)] for _ in range(d)]
        As.append(core.matmul(C, core.transpose(C)))
    S4 = core.distinct_product_sum(As, 4)
    S5 = core.distinct_product_sum(core.pad_with_identity(As), 5)
    assert S5 == [[5 * x for x in row] for row in S4]


@pytest.mark.parametrize("n,seed", [(5, 0), (5, 1), (6, 2), (6, 3)])
def test_block_reduction_matches_full(n, seed):
    """For random S_n-invariant Gram data, block PSD <=> full PSD (soundness of Section 3.3)."""
    rnd = random.Random(seed)
    base = cert(4, n, "lo")
    c = copy.deepcopy(base)
    c["tight"] = False
    vals = [Fraction(base["params"][i]) + Fraction(rnd.randint(-40, 40), 100) for i in range(len(base["params"]))]
    c["params"] = [str(v) for v in vals]
    seen = set()
    for shift in (Fraction(-1), Fraction(0), Fraction(1, 2), Fraction(3), Fraction(20)):
        cc = copy.deepcopy(c)
        # add shift*I to both Gram matrices: diagonal keys are keys of (a,a)
        diag = set()
        B = core.basis(n, 2)
        for a in B:
            diag.add(repr(core.key_X(a, a)))
            diag.add(repr(core.key_S(a, a)))
        cc["params"] = [str(Fraction(v) + (shift if cc["keys"][i] in diag else 0)) for i, v in enumerate(cc["params"])]
        b = core.check_psd_blocks(cc)
        assert b == core.check_psd_full(cc)
        seen.add(b)
    assert seen == {True, False}


def test_ast_zero_float():
    for f in ("recht_re_core.py", "verify_zero_float.py"):
        assert ast_audit.audit(os.path.join(ROOT, "verify", f)) == (0, 0, 0)
