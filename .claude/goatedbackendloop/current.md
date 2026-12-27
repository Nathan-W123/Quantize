# Current task
Task: T-196
Status: verifying
Request: Q-288 option 1 (auto-picked, D-410): B4(c): at a separate correction level the held-corrections probe accepts a saddle it stops on from start 1, so planar NH3 stays planar.
## Brief
- Success: planar NH3 with HF/6-31G corrections and an HF/STO-3G fit ends at the pyramid; ordinary runs bit-identical; regression test; verifier with mutation tests; no default change.
## Graph
- N1 · build · reproduce; find where the saddle is accepted · after: none · done · handoff: planar NH3, HF/6-31G corrections, STO-3G fit: probe from start 1 stops on the D3h saddle, _shared_held_corrections builds the table there (min_is_saddle), the shared step leaves the starts as built, best h 0.0 (planar)
- N2 · build · fix + test · after: N1 · done · handoff: _shared_held_corrections: a saddle is the fallback; the next start is tried, the first saddle kept only if no start reaches a minimum. Planar -> start 2 reaches the 6-31G pyramid, is seeded (T-194), best C3v h 0.4155, NH 1.0333; dz 0.02 unchanged; bent water null/auto, NH3 at fit level dz 0/0.02 and separate level dz 0.02 bit-identical (1 thread). 1 test updated (asserted the saddle from start 1), 8 added; 5 mutants all caught; 1574 related tests pass
- N3 · verify · independent verifier · after: N2 · running
## Progress
- 05:55 Q-288 auto-picked (D-410). Reproduced, fixed, tested.
## Observations
## Pending question
## Handoff
