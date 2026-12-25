# Current task
Task: T-172
Status: done
Request: (Q-263 auto-pick, D-337) T-168's setup with the measured electronic correction on the five molecules with measured g tensors; compare with T-168

## Brief
- Outcome: whether adding the electronic correction (which the references include) improves bond errors and their |z| where measured g exists.
- Approach: t172/make_g.py builds per-isotopologue g; t165/qeng11.py QGT switch injects it (wrapping resolve_corrections); QRHO=1.0 QLDIFF=ldiff_hf.json QTAG=_hfrho1el; rule D-338.
- Tradeoff: none in the test. A general fix needs computed g (pyscf.prop: a new dependency, reversing D-29), the user's call.
- Success: the five runs finish and D-338 gives a verdict.

## Graph
- N1 · build · g.json, harness switch, water smoke test · after: none · done: shift matches -(m_e/m_p) g B0 to 0.01%; water 0.221 mA (seen before the rule, disclosed)
- N2 · verify · formaldehyde, thioformaldehyde, ozone, SO2 runs · after: N1 · done: all rc=0, 49-151 s
- N3 · verify · score by D-338 · after: N2 · done: accuracy only (mean 0.667 -> 0.561 mA; max |z| 3.10 -> 2.47; z rms 1.34 > 1.2) (D-339)
- N4 · plan · records, wrap-up, next question · after: N3 · done

## Progress

## Observations
- I ran the water smoke test with the scorer's output visible before the rule was committed; next time commit the rule first and smoke-test on a molecule outside the scored set, or hide the score.

## Pending question
- Q-264 (asked 03:32 UTC, deadline 03:48, wake-up trig_01BP4fS3j75DoQPJwBgcwhBG): what next? 1 (Recommended) build an in-repo rotational g-tensor from plain pyscf (angular-momentum integrals + CPHF solver, both present; no new dependency), behind the existing switch with the default unchanged (off); validate on the 59 measured components first by a pre-set rule, independent verifier, then measure on the 19. 2 install pyscf-properties and use the engine's existing g code - a new dependency reversing D-29 (user-stated), the user's call. 3 keep T-168's weights and report widths from a fuller error model - the user's call. 4 Done for now.

## Handoff
