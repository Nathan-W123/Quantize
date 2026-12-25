# Current task
Task: T-177
Status: building
Request: (Q-270 auto-pick, D-362) measure the calibration-free MP2 bond targets on the current best setup, on the 19

## Brief
- Outcome: know whether MP2 targets (no calibration) improve on the class offsets (calibrated) once rho 1, the HF level estimate and computed g are in.
- Approach: 8 new MP2(fc)/cc-pVTZ minima (t177/mp2min.py, 4 lanes), then 19 fits through t165/qeng11.py with QTARGETS=mp2; score against D-354 by D-363.
- Tradeoff: MP2 costs minutes to an hour per molecule (opt-in already).
- Success: D-363 H.

## Graph
- N1 · plan · rule D-363 · after: none · done
- N2 · build · 8 MP2 minima · after: N1 · running
- N3 · build · 19 fits _hfrho1gbm2 · after: N2 · pending
- N4 · verify · score by D-363 · after: N3 · pending
- N5 · plan · records, wrap-up, next question · after: N4 · pending

## Progress

## Observations

## Pending question

## Handoff
