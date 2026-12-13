# The Recht-Ré noncommutative AM-GM conjecture: m = 4, the diagonal, and the phase diagram for m ≤ 5

Recht and Ré (COLT 2012) conjectured that positive semidefinite `A_1, ..., A_n` with
`A_1 + ... + A_n ⪯ n I` satisfy, for every `m ≤ n`,

    -(n)_m I  ⪯  Σ_{j_1..j_m distinct} A_{j_1} ... A_{j_m}  ⪯  (n)_m I,      (n)_m = n!/(n-m)!.

Earlier work covers `m ≤ 3` (Lai-Lim 2020). Lai-Lim also found numerically that the lower bound fails at
`m = n = 5` and left `m = 4` open. Zhong (arXiv:2610.04874) proved the conjecture for `n ≥ 2⌈m/2⌉²`.

## Results (paper: `paper/main.pdf`)

| | statement | proof |
|---|---|---|
| **Theorem A** | the conjecture holds for **m = 4 and every n ≥ 4** | exact SOS certificates for 4 ≤ n ≤ 20, plus Zhong for n ≥ 8 |
| **Theorem B** | on the diagonal **m = n it holds iff n ≤ 4** | explicit exact 4×4 counterexample at (5,5), plus a padding lemma |
| **Theorem C** | for **m = 5 it holds iff n ≥ 6**; at n = 5 the upper bound still holds | certificates for 6 ≤ n ≤ 20, plus Zhong for n ≥ 18 |
| **Theorem D** | sharp constant `144.64866 ≤ λ*(5,5) ≤ 144.64876` (conjectured: 120) | explicit rational 6×6 matrices / exact certificate |

Corollary: for `m ≤ 5` the conjecture holds for every `m ≤ n` except `(m,n) = (5,5)`.

*Padding lemma.* Appending `A_{n+1} = I` leaves the diagonal average unchanged, `W_{n+1,n+1} = W_{n,n}`.
So the single (5,5) counterexample breaks every diagonal case `n ≥ 5`, with matrices of fixed size 4.

## Method

The certificates are sum-of-squares identities in the free algebra (Helton-Klep-McCullough degree bound),
`λ ± S = Σ_i Σ_{a,b} Y_i[a,b] a* X_i b + Σ_{a,b} Y_S[a,b] a* (n - ΣX) b`, with rational Gram matrices.
Two reductions make them small:

* S_n-orbit reduction: 81 unknowns and 51 equations for every n ≥ 5.
* An explicit isotypic decomposition: Gram blocks of sizes 8, 6, 1, 1 and 4, 4, 1, 1.

The upper bound is tight at `A_i = I`, which forces the kernel vector `1`. We impose this kernel exactly
before rounding.

## Layout

* `certs/sos_m{m}_n{nn}_{lo,hi}.json`: exact certificates (66 files), stored as orbit keys and rational parameters.
* `certs/counterexample_5_5_dim4.json`, `certs/counterexample_5_5_dim6_nearoptimal.json`: exact rational
  frames `U` (`U Uᵀ = I`, `A_k = 5 C_k C_kᵀ`) and the test vector `v`.
* `verify/`: zero-float verifier (`recht_re_core.py`, `verify_zero_float.py`), 50-digit audit
  (`hp_check.py`), AST audit, Lean axiom checker and LaTeX checker.
* `tests/`: `pytest -W error`, with negative controls.
* `lean/RechtRe.lean`: Lean 4.36.0, core only. Kernel-checked arithmetic for the (5,5) counterexample,
  the padding identity at n = 6, and both (4,4) certificates (identity on all 1365 words, symmetry,
  kernel, positive definiteness via Bareiss pivots). Axioms: `propext` only.
* `scripts/`: generators (SDP via cvxpy/Clarabel, rounding, Cayley frames, Lean generator). They use floats
  and are not part of the trusted base.

## Reproduce

    pip install mpmath pytest
    python verify/ast_audit.py verify/recht_re_core.py verify/verify_zero_float.py   # (0,0,0)
    python verify/verify_zero_float.py      # ALL_PASS   (about 2.5 min)
    python verify/hp_check.py               # HP_ALL_PASS
    python -m pytest -W error -q tests
    cd lean && lean -DwarningAsError=true RechtRe.lean

## Scope

Theorems B and D, and the (5,5) parts of Theorem C, are self-contained. For n ≥ 21, Theorems A and C use
Zhong's Theorem 1.2; our certificates (n ≤ 20) overlap that range. The table of sharp ratios in the paper
is numerical, apart from the bounds in Theorem D.

MIT licence.
