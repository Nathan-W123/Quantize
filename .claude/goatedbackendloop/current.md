# Current task
Task: T-194
Status: building
Request: Q-286 option 1 (auto-picked, D-406): B4(a): does a planar ammonia start (the D3h inversion saddle) still fail to reach the pyramid? If so, fix it.
## Brief
- Success: from planar NH3 (HF/STO-3G, the test config in dev/tests/test_start_symmetry.py) the run's best answer is the pyramid (C3v) the probe reaches; ordinary starts bit-identical; regression test; verifier with mutation tests; no default change.
## Graph
- N1 · build · reproduce on HEAD: where do the starts end, and why · after: none · running
- N2 · build · fix + test (if N1 shows the defect) · after: N1 · pending
- N3 · verify · independent verifier · after: N2 · pending
## Progress
- 03:53 Q-286 auto-picked (D-406).
## Observations
## Pending question
## Handoff
