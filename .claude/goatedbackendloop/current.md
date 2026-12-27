# Current task
Task: T-188
Status: done
Request: Q-280 option 1 (auto-picked, D-392): audit the default path for other placeholder shifts (fixed-sign built-in values applied without molecule-specific data); size each on the 19; measure any found, rule first; no default change.
## Brief
- What counts: a built-in number on the default path (runner defaults + best setup) that moves a target, prior or correction in a fixed direction and is not computed for the molecule nor taken from its data. Widths (sigmas) alone do not count; they are listed separately if they look like placeholders.
- Out of scope: the method's own fitted parts (bond-class offsets fitted from the reference pool; the D-29 electronic configurations; anything the user decided).
- Success: a complete list with file:line, what it shifts, its size on the 19 (from stored outputs where possible), and for each a measurement plan or a reason none is needed.
## Graph
- N1 · explore · trace the default path; list candidate built-in shifts · after: none · done · handoff: rovib records are vib (computed), elec (computed g, or 0 with a bound), BOB (placeholder), planarity (off); prior = theory minimum + pool-fitted class offsets
- N2 · verify · size each on stored outputs; drop what is not a shift · after: N1 · done · handoff: t188/complete.py: targets = B0 + vib + elec(g) (+ BOB in A) to 2e-10 ppm on 22 molecules x 3 arms; t188/plain.py: no corrections block -> BOB alone
- N3 · plan · rule for any measurement (before results) · after: N2 · dropped · handoff: nothing found to measure (D-393)
- N4 · build/verify · measure, score · after: N3 · dropped
## Progress
- 00:22 Q-280 auto-picked (D-392). 00:27 audit done: BOB is the only built-in shift (D-393).
## Observations
- The default offset table is in-sample for the nine pool molecules (calibration_left_out ""); the all-19 figure in D-387/D-390 rules mixes nine in-sample scores with ten held-out ones.
## Pending question
- Q-281 (asked 00:27 UTC, deadline 00:43 UTC, wake-up trig_01Vkzy953gXRAMoTgCmDec2y): what's next? 1 (Recommended) honest all-19: re-score the nine pool molecules with each left out of its own bond-offset table (zero-centred-BOB setup; measurement, rule first); 2 worker timeout B11(d); 3 make zero-centred BOB the default (user's call only); 4 done for now. Recommended: 1.
## Handoff
