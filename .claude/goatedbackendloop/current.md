# Current task
Task: T-195
Status: done
Request: Q-287 option 1 (auto-picked, D-408): B4(e): a start that dropped A at a linear geometry fits B, C only for the whole fit, ends 0.34 mA / 0.08 deg off the bent answer, and wins the ranking over a start that fits A, B, C.
## Brief
- Found: ranking like with like would not help: within the spectral gate the lowest energy wins, and a start fitting fewer constants is held less by the data, so it sits nearer the quantum minimum. Root cause is the trimmed fit itself.
- Fix: MolecularOptimizer.components_regained(coords) re-asks the sanitizer at another geometry; multistart._run_one_start refits a start once from its answer when its answer observes components dropped at its start; result components_regained; run_generic prints the refitted starts.
- Success: linear water (null, auto) reaches the bent answer; ordinary runs bit-identical; tests; verifier with mutation tests; no default change.
## Graph
- N1 · build · find why the trimmed start wins; fix; tests · after: none · done · handoff: gate excluded the A,B,C start (649.5 MHz over A,B,C vs 294 over B,C; gate 2x); energy also favours the trimmed start (9.63e-6 vs 9.96e-6) so like-with-like ranking would not change the pick. Refit with regained components: linear water null and auto -> 0.95871 A, 105.092 deg (bent start's answer, to <2e-5 A); bent water null/auto/keep bit-identical incl. stdout and uncertainty rows; NH3 dz 0/0.02/0.05 bit-identical at OMP=1 (OMP=2 differs 1e-12..2e-9 A run to run, pre-existing pyscf thread noise); 7 new tests; 1565 related tests pass. Found: whether A drops at a linear start depends on rounding (exactly on the line A = 0 with a zero Jacobian row and is kept; 1e-9 A off, its row passes 1e9 and it is dropped).
- N2 · verify · independent verifier · after: N1 · done · handoff: criteria 1-4 hold across 10+ scenarios; 4 surviving mutants (reported fields, held table, start_coords) and an unguarded refit -> refit guarded, 2 tests added, all caught; not covered (pre-existing): 1-start quantize uncertainty (B4(g)); 1567 related tests pass
## Progress
- 04:58 Q-287 auto-picked (D-408). Diagnosed, fixed, tested (N1, 5d16f9b). Verifier: no defect; refit guarded, tests added (D-409).
## Observations
- The deadline's first suggestion (rank like with like) would not have fixed it; checking the selection rule's energy term before building avoided a wasted change.
## Pending question
- Q-288 (asked 05:39 UTC, deadline 05:55 UTC, wake-up trig_01BhSKxfSRTp8m1m4GXtFrpK): what's next? 1 (Recommended) B4(c) a saddle the probe stops on at a separate correction level (planar NH3, HF/6-31G corrections, STO-3G fit, stays planar): reproduce, fix (treat a saddle like no minimum, try the next start); verifier; 2 B4(g) single-start quantize uncertainty never regains A; 3 worker timeout B11(d), opt-in, off by default; 4 done for now. Recommended: 1.
## Handoff
