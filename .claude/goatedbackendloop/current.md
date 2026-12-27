# Current task
Task: T-189
Status: building
Request: Q-281 option 1 (auto-picked, D-394): re-score the pool molecules with each left out of its own bond-offset table (zero-centred-BOB setup); measurement only; rule before results (D-395).
## Brief
- Only water, ozone, chlorofluoromethane and vinyl_fluoride are table members; the other 15 of the 19 are out of sample for the tilt already.
- LOO tables from the benchmark theory cache by the builder's formula; harness qeng14.py = qeng13 + QLOO (patches bond_offset_tilt.load_table) and records the offsets applied; lane t189/lane.sh arm z0loo.
## Graph
- N1 · build · LOO tables; check the no-leave-out rebuild reproduces the shipped table · after: none · pending
- N2 · build · qeng14 QLOO + lane · after: N1 · pending
- N3 · verify · water: applied offsets differ from shipped only in H-O · after: N2 · pending
- N4 · build · the other three · after: N3 · pending
- N5 · verify · score by D-395 · after: N4 · pending
## Progress
- 00:43 Q-281 auto-picked (D-394); scope found: four table members; rule D-395 written before any result.
## Observations
## Pending question
## Handoff
