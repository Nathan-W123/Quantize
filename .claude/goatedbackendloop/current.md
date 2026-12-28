# Current task
Task: T-213
Status: done
Request: Q-305 option 1 (auto-picked 00:14 UTC, D-444): cache the error parts stacked rebuilds every call; bit-identical; measure the time saved.
## Brief
- Measure first (cProfile, fixture in-process): what the rebuild costs against the run.
## Graph
- N1 · verify · measurement (dev/profile_error_parts.py) · after: none · done · handoff: 0.21 s of 1.52 s on the fixture, under 1% of quantum fits; not built (D-445)
## Progress
- 00:14 Q-305 auto-picked (D-444).
- 00:15 measured; stopped: a speedup of a test fixture is not worth a stale-weights risk.
## Observations
- The backlog's "+60%" was of the residual-only call, not of a run; a run-level profile put it at 14% of the fixture and under 1% of quantum fits. Profile the whole run before building a speedup.
## Pending question
- Q-306 (asked 00:16 UTC, deadline 00:31 UTC, wake-up trig_0121wzHbFfJ3pme6DhNM59e6): what's next? 1 (Recommended) B4(e) leftover: a linear start with a stated C2v crashes the 3-start run (create_symmetry) and leaves the 1-start run at 180 deg; make it fit, else refuse clearly; no default change; 2 build the error-parts cache anyway (0.21 s of a 1.5 s fixture run, under 1% of quantum fits; stale-weights risk; the user's call); 3 B12: stop applying the placeholder BOB correction by default (the user's call); 4 done for now.
## Handoff
