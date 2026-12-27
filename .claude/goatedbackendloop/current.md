# Current task
Task: T-192
Status: done
Request: Q-284 option 1 (auto-picked, D-402): fix B4(d): with symmetry auto, a linear start's nudged starts are fitted as built but every step is rejected (0.066 A against a 0.005 A trust radius), so the run ends near-linear.
## Brief
- Success: dev/tests/test_linear_start.py's strict xfail (auto) passes; bent starts (auto, C2v, null) bit-identical to the pre-fix code; related tests pass; independent verifier with mutation tests.
## Graph
- N1 · build · find why every step is rejected under auto at a nudged near-linear start · after: none · done · handoff: each optimizer's own symmetry='auto' detects Cinf_v at its nudged start (176 deg; detection tolerance) and imposes it, fixing the bend; start 1 detects Dinf_h
- N2 · build · fix + flip the xfail · after: N1 · done · handoff: quantize.py: a detected Cinf_v/Dinf_h is dropped (C1, printed) when the isotopologues observe a finite positive A (_data_observe_a); a stated group is imposed as stated; xfail flipped to pass (105.016 deg); 23 tests in test_linear_start.py; bent starts null/auto/keep bit-identical (best + per-start coords, uncertainty rows, stdout); 1369 related tests pass
- N3 · verify · independent verifier · after: N2 · done · handoff: all 5 criteria hold; no defect; 2184-construction scan changed only the intended 92; mutant j (symmetry "") uncaught -> parametrised test added, caught; B4(f) suspicion recorded
## Progress
- 02:03 Q-284 auto-picked (D-402). Cause found, fixed, tests added (4e84007). Verifier: no defect; "" test added (D-403).
## Observations
- Verifier's construction scan (2184 cases, pre vs post) gave a stronger no-change proof than end-to-end runs alone: it showed the change touched exactly the intended set.
## Pending question
- Q-285 (asked 02:31 UTC, deadline 02:46 UTC, wake-up trig_01WNcapopJQ6gsu4FqZbg68P): what's next? 1 (Recommended) fix B4(f), multistart's shared start symmetry has no A check (same rule; bent starts bit-identical; verifier); 2 worker timeout B11(d) as an opt-in setting, off by default; 3 make zero-centred BOB the default (user's call only); 4 done for now. Recommended: 1.
## Handoff
