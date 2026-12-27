# Current task
Task: T-209
Status: done
Request: Q-301 option 1 (auto-picked 22:04 UTC, D-436): a torsion run's report never shows its LAM section; read the summary where the run keeps it. Report only.
## Brief
- Confirmed on a run first: the water fixture with the torsion model on wrote torsion_summary.json, report.md had no LAM section. Fix: run_generic sets result["torsion_summary"].
## Graph
- N1 · build + verify · one line in run_generic, 1 test (fails without), full suite · after: none · done · handoff: runner/run_generic.py; test in test_report_rebuild_sections.py; full suite 2653 passed, 8 skipped
## Progress
- 22:04 Q-301 auto-picked (D-436).
- 22:15 confirmed on a run; fixed; the section shows and rebuilds identically.
- 22:29 full test suite: 2653 passed, 8 skipped.
## Observations
- A check command that greps "$f" with an empty $f reads stdin and hangs to the 600 s limit: guard with [ -n "$f" ] and < /dev/null.
## Pending question
- Q-302 (asked 22:29 UTC, deadline 22:45 UTC, wake-up trig_01PwGoVEJUdrwyYumBtaGy2B): what's next? 1 (Recommended) B10: measure how often the 'DEPARTS ... narrower' flag fires on heavy-tailed clouds whose widths are right (measurement only; a fix comes back as a question); 2 B10 correlated weighting (b): warn when a row is both marked and carries an unfolded correction sigma (today the marked one is silently dropped); 3 B12: stop applying the placeholder BOB correction by default (a default change: the user's call, never auto-picked); 4 done for now.
## Handoff
