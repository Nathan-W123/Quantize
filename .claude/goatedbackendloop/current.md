# Current task
Task: T-172
Status: verifying
Request: (Q-263 auto-pick, D-337) T-168's setup with the measured electronic correction on the five molecules with measured g tensors; compare with T-168

## Brief
- Outcome: whether adding the electronic correction (which the references include) improves bond errors and their |z| where measured g exists.
- Approach: t172/make_g.py builds per-isotopologue g; t165/qeng11.py QGT switch injects it (wrapping resolve_corrections); QRHO=1.0 QLDIFF=ldiff_hf.json QTAG=_hfrho1el; rule D-338.
- Tradeoff: none in the test. A general fix needs computed g (pyscf.prop: a new dependency, reversing D-29), the user's call.
- Success: the five runs finish and D-338 gives a verdict.

## Graph
- N1 · build · g.json, harness switch, water smoke test · after: none · done: shift matches -(m_e/m_p) g B0 to 0.01%; water 0.221 mA (seen before the rule, disclosed)
- N2 · verify · formaldehyde, thioformaldehyde, ozone, SO2 runs · after: N1 · running
- N3 · verify · score by D-338 · after: N2 · pending
- N4 · plan · records, wrap-up, next question · after: N3 · pending

## Progress

## Observations
- I ran the water smoke test with the scorer's output visible before the rule was committed; next time commit the rule first and smoke-test on a molecule outside the scored set, or hide the score.

## Pending question

## Handoff
