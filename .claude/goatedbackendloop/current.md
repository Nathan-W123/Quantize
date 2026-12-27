# Current task
Task: T-205
Status: done
Request: Q-297 option 1 (auto-picked 19:49 UTC, D-428): B13(c): record the modes left out of the vibrational corrections in the uncertainty summary, not only in the log. No default change.
## Brief
- The fit keeps the modes the correction table in force leaves out (D-421), set where a table is applied (held or rebuilt), replaced by the next table, kept when a build gives none; correction_modes_left_out() hands out a copy of plain floats.
- quantize uncertainty writes correction_modes_left_out ({} when none) and, when any, a warning in the summary and on stderr. quantize run's output unchanged; no number moves.
- Success: an end-to-end quantize uncertainty run on the analytic water fixture carries {} with no warning; with every build reporting a left-out mode it carries that mode and the warning; mutants of each new branch are killed.
## Graph
- N1 · build · record on the fit, accessor, summary field and warning, tests · after: none · done · handoff: quantize.py (_correction_modes_left_out, correction_modes_left_out()), cli.py (summary field + warning), test_correction_modes_left_out.py (8 tests)
- N2 · verify · mutation pass (mine: a record and a report field, no number moves) + related and full suites · after: N1 · done · handoff: 9 mutants, all killed (float conversion equivalent on current output, pinned); 204 related tests pass; full suite 2640 passed, 8 skipped
## Progress
- 19:49 Q-297 auto-picked (D-428).
- 20:09 full test suite: 2640 passed, 8 skipped; D-429 written, B13(c) updated.
## Observations
- The skill's "uncertainty bundle" is cli.py's summary_bundle (uncertainty_run_summary.json); quantize run's results are a separate record (left as is, noted in B13).
## Pending question
- Q-298 (asked 20:10 UTC, deadline 20:26 UTC, wake-up trig_012vRYxz3XEUjWgKvweX4NF8): what's next? 1 (Recommended) finish B13(c): quantize run's results and report record the left-out modes too; 2 B12: stop applying the placeholder Born-Oppenheimer-breakdown correction by default (a default change: the user's call, never auto-picked); 3 let the trust radius grow under repeated capped steps (changes every run: the user's call, never auto-picked); 4 done for now.
## Handoff
