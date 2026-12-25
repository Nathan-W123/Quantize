# Current task
Task: T-171
Status: done
Request: (Q-262 auto-pick, D-333) third-level check: corrections at B3LYP/6-311+G(d,p) for formaldehyde, thioformaldehyde, formic acid; does a better level move toward the reference?

## Brief
- Outcome: whether the error both cheap levels miss (D-332) is the small basis's, by rule D-334.
- Approach: scratchpad t165/qeng11.py with level b3lyp_l (B3LYP/6-311+G(d,p)), mode meas, 3 jobs at once; t171/cmp.py reads the correction tables.
- Tradeoff: none in the test (measurement only). If it is the basis, any fix costs compute (a trade, the user's call).
- Success: the three runs finish and the rule gives a reading.

## Graph
- N1 · build · level b3lyp_l in the harness; cmp.py with plumbing check · after: none · done: cmp.py reproduces T-170 with HF in place of the new level
- N2 · verify · the 3 runs (est. 30-110 min each) · after: N1 · done: 651 / 923 / 2416 s, all rc=0
- N3 · verify · cmp.py b3lyp_l by D-334 · after: N2 · done: not the basis (0 of 3 move); added check D-335 (measured electronic correction): mixed, 85% thioformaldehyde, 36% formaldehyde (D-336)
- N4 · plan · records, wrap-up, next question · after: N3 · done

## Progress
- 02:36 formaldehyde done at B3LYP/6-311+G(d,p) (651 s, rc=0; no bond-class offsets exist for that basis). Confound checked and ruled out: every level computes its corrections at its own untilted minimum before any offsets (log: 'corrections at ..., at its minimum ... kept for the whole fit'); t144's tilted and untilted 6-31G(d) runs give a geometry-like difference of 0.00.

## Observations
- Reading the references' own notes (which corrections they applied) found a lead three tests of vibrational levels could not: compare the data side term by term with the reference's before testing estimators.
- T-170's direction claim used an unweighted r while its sizes used weights; the weighted r tells a weaker story (2 of 17, not 9). Use one inner product for every number in a comparison.

## Pending question
- Q-263 (asked 03:09 UTC, deadline 03:25, wake-up trig_01WcXZU7AYAKpqFyG6NtVAT6): what next? 1 (Recommended) measurement, no install: rerun T-168's setup for the 5 molecules with measured g tensors (formaldehyde, thioformaldehyde, ozone, SO2, water via D2O) with the measured electronic correction applied; compare bond errors and |z| with T-168 by a pre-set rule. 2 install pyscf-properties so the engine computes g for every molecule, then rerun the 19 with the electronic correction on - a new dependency that reverses D-29 (user-stated), the user's call. 3 keep T-168's weights and report widths from a fuller error model - the user's call. 4 Done for now.

## Handoff
