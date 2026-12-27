# Current task
Task: T-194
Status: done
Request: Q-286 option 1 (auto-picked, D-406): B4(a): does a planar ammonia start (the D3h inversion saddle) still fail to reach the pyramid? If so, fix it.
## Brief
- Success: from planar NH3 (HF/STO-3G, the test config in dev/tests/test_start_symmetry.py) the run's best answer is the pyramid (C3v) the probe reaches; ordinary starts bit-identical; regression test; verifier with mutation tests; no default change.
## Graph
- N1 · build · reproduce on HEAD: where do the starts end, and why · after: none · done · handoff: confirmed: planar NH3 (HF/STO-3G) best = planar saddle (h 0.0, NH 0.9964); probe reached the C3v pyramid from start 2 (h 0.426, NH 1.0325) but no fit started there; nudged starts (h 0.005-0.006 A) read Cs/C3h, both holding the molecular plane, and symmetrize to h 0
- N2 · build · fix + test (if N1 shows the defect) · after: N1 · done · handoff: multistart._shared_start_symmetry: when the starts are fitted as built for a saddle reason (start 1 reached no minimum; min off start 1's group; linear rule) and the group is detected, the start whose descent the probe followed is fitted from the probe's minimum (not a saddle, right shape); info seeded_start. Planar NH3 best -> C3v pyramid (h 0.409, NH 1.0304); dz 0.02 the same. 3 test_start_symmetry tests that asserted the old 'as built' updated to the new behaviour; 7 new tests; bent water null/auto/keep bit-identical; linear water auto: start 2 now reaches 105.092 (bent answer) but best stays start 3 (105.016, trimmed copy, fewer residuals; B4(e)); 1554 related tests pass
- N3 · verify · independent verifier · after: N2 · done · handoff: no defect; 380-run NH3 sweep: auto saddle starts -> C3v pyramid every seed, all else bit-identical; follow-up: linear-minimum guard, uncertainty message, docstrings, 4 surviving mutants now caught; 1558 related tests pass
## Progress
- 03:53 Q-286 auto-picked (D-406). Reproduced; fixed; tests updated and added (c28e4d7). Verifier: no defect; follow-ups done (D-407).
## Observations
- Three existing tests asserted the defective design (every start as built from a saddle); updated to assert the fix, with the old assertions' intent (nudged starts kept) retained. Flag to the user.
## Pending question
- Q-287 (asked 04:43 UTC, deadline 04:58 UTC, wake-up trig_018SubAjfUogU8ysA9jYQg8C): what's next? 1 (Recommended) B4(e) rank starts that fit different constant sets like with like (and/or let a trimmed copy take A back once it bends); ordinary runs bit-identical; verifier; 2 B4(c) a saddle the probe stops on at a separate correction level (planar NH3 with HF/6-31G corrections stays planar); 3 worker timeout B11(d), opt-in, off by default; 4 done for now. Recommended: 1.
## Handoff
