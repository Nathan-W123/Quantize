# Current task
Task: T-191
Status: building
Request: Q-283 option 1 (auto-picked, D-400): fix B4(b) (N78): a start geometry that is linear (water at 180 deg) fitted with the Hessian-built (held) corrections crashes in spectral.stacked, 3 targets vs 2 computed constants.
## Brief
- Reproduce on HEAD with t146/verify/run_water.py (analytic water backend, no quantum cost), linear start coords.
- Fix where the 2-vs-3 mismatch arises; success = the linear start either fits (reaching the bent minimum) or stops at config/start time with a clear message, never a broadcast ValueError mid-fit. Bent starts unchanged (regression test on the existing water end-to-end).
## Graph
- N1 · build · reproduce on HEAD, find where 2 constants meet 3 targets · after: none · running
- N2 · build · fix + regression test · after: N1 · pending
- N3 · verify · independent verifier (fresh agent, diff + brief, mutation-tests the new test) · after: N2 · pending
## Progress
- 01:23 Q-283 auto-picked (D-400).
## Observations
## Pending question
## Handoff
