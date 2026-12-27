# Current task
Task: T-188
Status: building
Request: Q-280 option 1 (auto-picked, D-392): audit the default path for other placeholder shifts (fixed-sign built-in values applied without molecule-specific data); size each on the 19; measure any found, rule first; no default change.
## Brief
- What counts: a built-in number on the default path (runner defaults + best setup) that moves a target, prior or correction in a fixed direction and is not computed for the molecule nor taken from its data. Widths (sigmas) alone do not count; they are listed separately if they look like placeholders.
- Out of scope: the method's own fitted parts (bond-class offsets fitted from the reference pool; the D-29 electronic configurations; anything the user decided).
- Success: a complete list with file:line, what it shifts, its size on the 19 (from stored outputs where possible), and for each a measurement plan or a reason none is needed.
## Graph
- N1 · explore · trace the default path; list candidate built-in shifts · after: none · running
- N2 · verify · size each on stored outputs; drop what is not a shift · after: N1 · pending
- N3 · plan · rule for any measurement (before results) · after: N2 · pending
- N4 · build/verify · measure, score · after: N3 · pending
## Progress
- 00:22 Q-280 auto-picked (D-392).
## Observations
## Pending question
## Handoff
