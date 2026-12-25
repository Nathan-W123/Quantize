# Current task
Task: T-173
Status: building
Request: (Q-264 auto-pick, D-340) in-repo rotational g-tensor from plain pyscf; validate; verify; measure on the 19

## Brief
- Outcome: the engine can compute the rotational g-tensor (and so the electronic correction) without pyscf-properties, validated against recorded pyscf-properties values and 59 measured components.
- Approach: electronic_g.py gains _rotational_g_cphf: angular momentum about the isotopologue's centre of mass (int1e_cg_irxp), imaginary-perturbation CPHF (only exact exchange couples; hybrid fraction for KS), g = M_p (N + 2 E2) I^-1, rotated to the principal axes as now. Used when pyscf.prop is not importable.
- Tradeoff: none by default (off). Turning it on adds one SCF + CPHF per isotopologue (cheap beside the Hessians) for accuracy: a later, separate question.
- Success: K and V of D-341; independent verifier with mutation tests; then the 19.

## Graph
- N1 · build · _rotational_g_cphf + fallback; tests run without pyscf.prop · after: none · done: common-origin CPHF; converges with basis
- N2 · verify · K: recorded pyscf-properties values and existing tests · after: N1 · K as written failed (GIAO vs common origin, D-342); amended K1-K3 running
- N3 · verify · V: measured components at B3LYP/6-31G(d), then HF/6-31G · after: N2 · pending
- N4 · verify · independent verifier, mutation tests · after: N2 · pending
- N5 · verify · computed g on the 19 through the harness (rule committed first) · after: N3, N4 · pending
- N6 · plan · records, wrap-up, next question · after: N5 · pending

## Progress

## Observations
- I set K against another implementation's numbers without checking which gauge it used; reading its default (London orbitals) would have shown K could not hold for a common-origin code. Check that a known answer comes from the same method before using it as one.

## Pending question

## Handoff
