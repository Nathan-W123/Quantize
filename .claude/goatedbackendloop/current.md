# Current task
Task: T-198
Status: building
Request: Q-290 option 1 (auto-picked, D-414): B4(i): a fit that ends on a saddle reports it as the answer with no warning (FAST_DEBUG from planar NH3).
## Brief
- Success: a run whose answer is a saddle of the quantum surface says so (run summary, uncertainty bundle); a one-start run from planar NH3 steps off downhill and ends at the pyramid; ordinary runs bit-identical; regression tests; verifier with mutation tests; no default change.
## Graph
- N1 · build · find how saddles are detected; reproduce · after: none · running
- N2 · build · fix + test · after: N1 · pending
- N3 · verify · independent verifier · after: N2 · pending
## Progress
- 08:13 Q-290 auto-picked (D-414).
## Observations
## Pending question
## Handoff
