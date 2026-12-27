# Current task
Task: T-193
Status: done
Request: Q-285 option 1 (auto-picked, D-404): fix B4(f): multistart's shared start symmetry reads start 1's group without the A check.
## Brief
- One rule, two places: MolecularOptimizer._linear_group_ruled_out(setting, group, isotopologues) (detected + linear + data observe A); the optimizer and _shared_start_symmetry both call it. run_multistart passes its isotopologues.
- Success: a linear start-1 group with A in the data is not imposed on the starts (fitted as built, reason given); a linear molecule (B/C only) and a stated linear group still are; bent starts bit-identical; related tests pass; verifier with mutation tests.
## Graph
- N1 · build · shared rule + multistart check + tests · after: none · done · handoff: quantize.py _linear_group_ruled_out (the optimizer now calls it; same behaviour); multistart.py _shared_start_symmetry(isotopologues=None) checks it after the C1 check; run_multistart passes isotopologues; test_bond_offset_tilt's stub takes **_; 12 new tests (37 in test_linear_start.py); removing the multistart check fails 2; null/auto/keep bent and linear-auto runs bit-identical to f23d02a; 177-deg start: both messages now agree, all starts 105.016 deg; 1535 related tests pass
- N2 · verify · independent verifier · after: N1 · done · handoff: criteria hold for quantize run; DEFECT: runner/run_from_config.py (quantize uncertainty) called the shared step without isotopologues, still projecting every start -> fixed, repro now keeps nudges; 4 surviving mutants + the uncertainty wiring now caught; 1511 related tests pass
## Progress
- 02:46 Q-285 auto-picked (D-404). Built and checked (N1, 04c5086). Verifier found the uncertainty path unfixed; fixed, tests added (D-405).
## Observations
- I fixed one caller of a shared helper and missed the second (quantize uncertainty); the verifier's caller grep found it. Grep every caller before calling a shared-helper change done.
## Pending question
- Q-286 (asked 03:38 UTC, deadline 03:53 UTC, wake-up trig_01C9WebrZ8wLJYtt6J1pdcQf): what's next? 1 (Recommended) B4(a) planar ammonia start: reproduce; if it stays planar, fix (negative-curvature nudge or seed from the probe minimum); verifier; 2 B4(e) let a linear start's fit take A back once it bends (0.34 mA gap); 3 worker timeout B11(d), opt-in, off by default; 4 done for now. Recommended: 1.
## Handoff
