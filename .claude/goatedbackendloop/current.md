# Current task
Task: T-214
Status: done
Request: Q-306 option 1 (auto-picked 00:31 UTC, D-446): water started linear with a stated C2v crashes the 3-start run (create_symmetry) and leaves the 1-start run at 180 deg. Make it fit, else refuse clearly.
## Brief
- Cause 1: a jittered 176 deg start with bonds 0.914/0.996 A: the apex-to-base vector is mostly along the line (unequal bonds), so the C2 axis is wrong and permutations fail. Retry once with its part across the line, only for such near-linear starts.
- Cause 2: at exactly linear, the usual axis (largest spread) is the line: every atom on the axis, the projection keeps it straight. A stated non-linear, non-planar group tries an axis across the line first, keeping the usual one if that fails.
- Cause 3: the first fit ends still linear, nothing regained; the Hessian refresh bends it, fitted without A. Ask components_regained once more after the refresh.
## Graph
- N1 · build · symmetry.py (_across_the_line, _bend_axis, retry), multistart.py (late regain) · after: none · done · handoff: 12-run matrix, every cell measured before identical
- N2 · verify · tests, full suite, independent verifier · after: N1 · done · handoff: verifier found a new crash path (HCN stated C2v), scope wider than meant, a recording gap, an unguarded call; 5 meaningful survivors in 14 mutants
- N3 · build · fix the verifier's findings 1, 2, 4, 5; tests for each survivor · after: N2 · done · handoff: all 5 survivors and 3 new mutants killed; matrix unchanged
## Progress
- 00:31 Q-306 auto-picked (D-446).
- First fix committed 27019c3 (suite 2666 passed).
- 01:21 full suite 2669 passed, 8 skipped.
- Verifier fixes: fallback to the usual axis, near-linear gate, guarded late check, late refit recorded like the first. 10 C2v-section tests; test_linear_start.py 77 pass.
## Observations
- The verifier's geometry sweep (HCN, OCS, CO2 under groups they don't have) found a crash my 12-run matrix could not: the matrix only covered water. A sweep over molecules, not only settings, belongs in the brief for symmetry changes.
## Pending question
- Q-307 (asked 01:22 UTC): what's next? 1. B4(o) near-linear starts held at 180 deg under a stated group (Recommended); 2. B10 hygiene: the 13 optimizer settings nothing passes; 3. B12 the placeholder BOB default (the user's call, never auto-picked); 4. Done for now. Deadline 01:37 UTC, wake-up trig_01DA8xsXtphYi4fprj9PXDtY.
## Handoff
