# Current task
Task: T-212
Status: done
Request: Q-304 option 1 (auto-picked 23:40 UTC, D-442): an exactly linear start keeps A with a zero Jacobian row, so a 1-start run stays at 180 deg. Measure first; stop if any answer moves.
## Brief
- Measured: only a linear start exactly on an axis keeps A; off the axis or 1e-9 A off it is dropped. Fix: drop a component whose moment is zero (computed constant exactly 0).
## Graph
- N1 · build + verify · one condition in sanitize_isotopologues, 2 tests, full suite · after: none · done · handoff: spectral.py; test_linear_start.py; full suite 2662 passed, 8 skipped
## Progress
- 23:40 Q-304 auto-picked (D-442).
- Before/after on water: 1 start 180 -> 105.06 deg; 3 starts identical; no reference molecule affected (static check, 39).
- 23:58 full test suite: 2662 passed, 8 skipped.
## Observations
- A crash in the probe looked like a regression; the same run failed without the change (the fixture's stated C2v on a linear start, pre-existing). Run the baseline beside every new failure before stopping.
- Reusing "fix" as both a script switch and a run label re-ran a broken patch: give probe switches names no label will take.
## Pending question
- Q-305 (asked 23:58 UTC, deadline 00:14 UTC, wake-up trig_01XxucQkcb25URsTQ6gbjVEA): what's next? 1 (Recommended) B10 (c): cache the error parts stacked rebuilds every call (residual-only +60% on cheap backends), bit-identical, efficiency only; 2 B4(e) leftover: a linear start with a stated C2v crashes in create_symmetry; make it fit (or refuse with a clear message); 3 B12: stop applying the placeholder BOB correction by default (the user's call, never auto-picked); 4 done for now.
## Handoff
