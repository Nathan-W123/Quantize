# Current task
Task: T-177
Status: done
Request: (Q-270 auto-pick, D-362) measure the calibration-free MP2 bond targets on the current best setup, on the 19

## Brief
- Outcome: know whether MP2 targets (no calibration) improve on the class offsets (calibrated) once rho 1, the HF level estimate and computed g are in.
- Approach: 8 new MP2(fc)/cc-pVTZ minima (t177/mp2min.py, 4 lanes), then 19 fits through t165/qeng11.py with QTARGETS=mp2; score against D-354 by D-363.
- Tradeoff: MP2 costs minutes to an hour per molecule (opt-in already).
- Success: D-363 H.

## Graph
- N1 · plan · rule D-363 · after: none · done
- N2 · build · 8 MP2 minima · after: N1 · done · handoff: all converged, 0.1-20 min
- N3 · build · 19 fits _hfrho1gbm2 · after: N2 · done · handoff: 19 rc 0
- N4 · verify · score by D-363 · after: N3 · done · handoff: does not help (held-out 0.783), D-364
- N5 · plan · records, wrap-up, next question · after: N4 · done

## Progress

## Observations
- 2026-12-25 A queue that started each fit as its MP2 minimum and a CPU slot appeared kept 4 CPUs busy without double runs (19 fits + 8 minima in 65 min).
- 2026-12-25 An earlier gain (T-148) did not survive the improved baseline: re-measuring old wins on the current setup before proposing defaults was worth the hour.

## Pending question

## Handoff
