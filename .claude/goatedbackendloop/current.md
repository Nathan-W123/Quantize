# Current task
Task: T-186
Status: building
Request: Q-278 option 1 (auto-picked, D-386): measure the 19 with the built-in BOB placeholder off (use_builtin_bob: false) against the best setup with it on; measurement only; rule before results (D-387).
## Brief
- Arms, control, population, outcome cases and cost limit: D-387. Harness t186/qeng13.py = t165/qeng11.py + QNOBOB=1; engine wt163 (the stored arm's); quantum caches seeded from the stored arm.
## Graph
- N1 · build · qeng13.py, lane script · after: none · running
- N2 · verify · control: A rerun on water and formaldehyde reproduces the stored files · after: N1 · pending
- N3 · build · B on the 19 (2 lanes x 2 threads; cost timed on water, formaldehyde) · after: N2 · pending
- N4 · verify · score by D-387 · after: N3 · pending
## Progress
- 20:49 Q-278 auto-picked (D-386); D-387 committed before any run.
## Observations
## Pending question
## Handoff
