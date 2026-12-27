# Current task
Task: T-189
Status: done
Request: Q-281 option 1 (auto-picked, D-394): re-score the pool molecules with each left out of its own bond-offset table (zero-centred-BOB setup); measurement only; rule before results (D-395).
## Brief
- Only water, ozone, chlorofluoromethane and vinyl_fluoride are table members; the other 15 of the 19 are out of sample for the tilt already.
- LOO tables from the benchmark theory cache by the builder's formula; harness qeng14.py = qeng13 + QLOO (patches bond_offset_tilt.load_table) and records the offsets applied; lane t189/lane.sh arm z0loo.
## Graph
- N1 · build · LOO tables; check the no-leave-out rebuild reproduces the shipped table · after: none · done · handoff: t189/loo.py: rebuild max |diff| 0.0 A, n and members equal; own-class changes: ozone O-O -2.13 -> +3.31 mA, CH2FCl C-Cl 34.32 -> 25.38, vinyl fluoride C-C 2.11 -> 4.06, water H-O 11.43 -> 11.97
- N2 · build · qeng14 QLOO + lane · after: N1 · done · handoff: t165/qeng14.py (patches BOT.load_table; records loo and bond_offsets_summary); t189/lane.sh arm z0loo; control: water with the shipped table via QLOO reproduces C's coordinates exactly
- N3 · verify · water: applied offsets differ from shipped only in H-O · after: N2 · done · handoff: applied H-O 11.97; water bond 0.225 -> 0.265 mA
- N4 · build · the other three · after: N3 · done · handoff: all rc=0 by 00:48:13 (CH2FCl 101 s, vinyl fluoride 94 s, ozone 33 s)
- N5 · verify · score by D-395 · after: N4 · done · handoff: F (D-396): all-19 0.7278 -> 0.7482; three of four worse, vinyl fluoride better; z unchanged
## Progress
- 00:43 Q-281 auto-picked (D-394); scope found: four table members; rule D-395 written before any result.
- 00:46 control and water done; the other three started; t189/score.py written.
- 00:48 all done; scored F (D-396).
## Observations
- "Pool" in these records (the nine non-held-out molecules of the 19) is not the offset table's pool; only four overlap. Membership was checked from the table before planning runs.
- Held-out per-bond errors under C show ring C-C long (+0.7 to +2.0 mA: cyclopropanone, pyridine, pyrimidine) and C-H short (-0.4 to -1.0): a possible class-level bias, unmeasured.
## Pending question
- Q-282 (asked 00:49 UTC, deadline 01:05 UTC, wake-up trig_01XJ4gvVvc3PuKGntTtKfYdB): what's next? 1 (Recommended) held-out signed error by bond class (reading the stored outputs; nothing fitted to the held-out set; rule first); 2 worker timeout B11(d); 3 make zero-centred BOB the default (user's call only); 4 done for now. Recommended: 1.
## Handoff
