# Current task
Task: T-171
Status: verifying
Request: (Q-262 auto-pick, D-333) third-level check: corrections at B3LYP/6-311+G(d,p) for formaldehyde, thioformaldehyde, formic acid; does a better level move toward the reference?

## Brief
- Outcome: whether the error both cheap levels miss (D-332) is the small basis's, by rule D-334.
- Approach: scratchpad t165/qeng11.py with level b3lyp_l (B3LYP/6-311+G(d,p)), mode meas, 3 jobs at once; t171/cmp.py reads the correction tables.
- Tradeoff: none in the test (measurement only). If it is the basis, any fix costs compute (a trade, the user's call).
- Success: the three runs finish and the rule gives a reading.

## Graph
- N1 · build · level b3lyp_l in the harness; cmp.py with plumbing check · after: none · done: cmp.py reproduces T-170 with HF in place of the new level
- N2 · verify · the 3 runs (est. 30-110 min each) · after: N1 · running
- N3 · verify · cmp.py b3lyp_l by D-334 · after: N2 · pending
- N4 · plan · records, wrap-up, next question · after: N3 · pending

## Progress
- 02:36 formaldehyde done at B3LYP/6-311+G(d,p) (651 s, rc=0; no bond-class offsets exist for that basis). Confound checked and ruled out: every level computes its corrections at its own untilted minimum before any offsets (log: 'corrections at ..., at its minimum ... kept for the whole fit'); t144's tilted and untilted 6-31G(d) runs give a geometry-like difference of 0.00.

## Observations
- T-170's direction claim used an unweighted r while its sizes used weights; the weighted r tells a weaker story (2 of 17, not 9). Use one inner product for every number in a comparison.

## Pending question

## Handoff
