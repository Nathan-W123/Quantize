# Current task
Task: T-231
Status: building
Request: Q-323 option 1 (auto-picked 15:34 UTC): measure the three BOB settings (default, false, zero_centred) under the engine's own default setup on the 19; measurement only.
## Brief
- Outcome: whether D-391's ordering (zero_centred best, z rms closest to 1) holds without the harness's best setup, i.e. under the engine's default weighting: the evidence the B12 default decision needs.
- Approach: harness t165/qeng16.py (= qeng15 + QCDIR shared per-molecule quantum cache + per-process temp names + records QBOBZC) in mode meas (correlated weighting, floor "measurement", rho 0.99 engine default, no electronic term, BALANCED, B3LYP/6-31G(d)), engine pinned at worktree wt231 = 66bfb74. Arms A (nothing), B (QNOBOB=1), C (QBOBZC=1). 2 lanes x OMP 2; held-out ten first, then pool nine, then the out-of-sample three.
- Success: rule D-467 committed before any result; control (water A twice) identical; engagement checks pass; verdict as ruled.
## Graph
- N1 · plan · rule D-467 + harness + lanes · after: none · running
- N2 · build · control and runs · after: N1 · pending
- N3 · verify · score by the rule; engagement checks · after: N2 · pending
## Progress
## Observations
## Pending question
- Q-308b (delete /t215v and /probes_colarge.log) still pending, never auto-approved.

## Handoff
