# Current task
Task: T-192
Status: building
Request: Q-284 option 1 (auto-picked, D-402): fix B4(d): with symmetry auto, a linear start's nudged starts are fitted as built but every step is rejected (0.066 A against a 0.005 A trust radius), so the run ends near-linear.
## Brief
- Success: dev/tests/test_linear_start.py's strict xfail (auto) passes; bent starts (auto, C2v, null) bit-identical to the pre-fix code; related tests pass; independent verifier with mutation tests.
## Graph
- N1 · build · find why every step is rejected under auto at a nudged near-linear start · after: none · running
- N2 · build · fix + flip the xfail · after: N1 · pending
- N3 · verify · independent verifier · after: N2 · pending
## Progress
- 02:03 Q-284 auto-picked (D-402).
## Observations
## Pending question
## Handoff
