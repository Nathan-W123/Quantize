# Current task
Task: T-196
Status: building
Request: Q-288 option 1 (auto-picked, D-410): B4(c): at a separate correction level the held-corrections probe accepts a saddle it stops on from start 1, so planar NH3 stays planar.
## Brief
- Success: planar NH3 with HF/6-31G corrections and an HF/STO-3G fit ends at the pyramid; ordinary runs bit-identical; regression test; verifier with mutation tests; no default change.
## Graph
- N1 · build · reproduce; find where the saddle is accepted · after: none · running
- N2 · build · fix + test · after: N1 · pending
- N3 · verify · independent verifier · after: N2 · pending
## Progress
- 05:55 Q-288 auto-picked (D-410).
## Observations
## Pending question
## Handoff
