# Current task
Task: T-201
Status: building
Request: Q-293 option 1 (auto-picked, D-420): B4(o): harmonic-from-Hessian corrections jump between consecutive Hessians near a torsion.
## Brief
- Success: find the cause of the jump (CH3OH eclipsed after its step-off: CH3OD A -457 -> +3953 MHz between Hessians); make the correction stable there, or say plainly where it cannot be; ordinary runs bit-identical where corrections are already stable; regression test; verifier with mutation tests; no default change.
## Graph
- N1 · plan · reproduce; find which term jumps and why · after: none · running
- N2 · build · fix and test · after: N1 · pending
- N3 · verify · independent verifier · after: N2 · pending
## Progress
- 15:09 Q-293 auto-picked (D-420).
## Observations
## Pending question
## Handoff
