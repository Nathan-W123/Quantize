# Current task
Task: T-173
Status: blocked
Request: (Q-264 auto-pick, D-340) in-repo rotational g-tensor from plain pyscf; validate; verify; measure on the 19

## Brief
- Outcome: the engine can compute the rotational g-tensor (and so the electronic correction) without pyscf-properties, validated against recorded pyscf-properties values and 59 measured components.
- Approach (D-343): London-orbital HF magnetizability xi from core pyscf integrals; g = M_p (N - Q - 4 xi) I^-1 about each isotopologue's centre of mass; rotated to the principal axes as now. Used when pyscf.prop is not importable. Common-origin version kept as a large-basis cross-check only.
- Tradeoff: none by default (off). Turning it on adds one SCF + CPHF per isotopologue (cheap beside the Hessians) for accuracy: a later, separate question.
- Success: K and V of D-341; independent verifier with mutation tests; then the 19.

## Graph
- N1 · build · _rotational_g_cphf + fallback; tests run without pyscf.prop · after: none · done: common-origin CPHF; converges with basis
- N2 · verify · K: recorded pyscf-properties values and existing tests · after: N1 · done: common origin failed (D-342); London orbitals pass K as first written (D-343)
- N3 · verify · V: measured components at HF/6-31G (B3LYP not in-repo) · after: N2 · done: fails (median 18.0%, 16% >50%; ozone, SO2), D-344
- N4 · verify · independent verifier, mutation tests · after: N2 · running
- N5 · verify · computed g on the 19 through the harness (rule committed first) · after: N3, N4 · blocked: V failed; ask the user
- N6 · plan · records, wrap-up, next question · after: N5 · pending

## Progress

## Observations
- Grid quadrature pinned every integral's sign before any physics was assembled; the assembled code then passed translation invariance first time. Pin conventions numerically before deriving on top of them.
- I set K against another implementation's numbers without checking which gauge it used; reading its default (London orbitals) would have shown K could not hold for a common-origin code. Check that a known answer comes from the same method before using it as one.

## Pending question
- Q-265 (asked 04:25 UTC, deadline 04:41 UTC, wake-up trig_01BzUh34MvgvGgnFHrktqP3t): HF g passes validation at aug-cc-pVTZ (median 6.4%) but failed at the pre-set 6-31G (18%). Options: 1 (Recommended) measure computed g on the 19 at HF/aug-cc-pVTZ, as an experiment with a rule committed first, flagged as chosen after seeing it pass; 2 add B3LYP's London-orbital terms first and validate at B3LYP/6-31G(d), D-341's first choice; 3 Done for now.

## Handoff
