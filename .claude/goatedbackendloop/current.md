# Current task
Task: T-207
Status: done
Request: Q-299 option 1 (auto-picked 20:59 UTC, D-432): B10: the log's Σα line prints the correction's sigma (alpha/2's) beside alpha's sum; print each number with its own sigma. Log text only.
## Brief
- The table's sigma_mhz is delta's (0.5 * the alpha sum's sigma); print Σα, then δ = Σα/2 ± sigma, and the drift.
## Graph
- N1 · build + verify · print, 2 tests, 4 mutants, full suite · after: none · done · handoff: quantize.py print loop; test_alpha_log_line.py; mutants all killed; full suite 2646 passed, 8 skipped
## Progress
- 20:59 Q-299 auto-picked (D-432).
- 21:12 full test suite: 2646 passed, 8 skipped.
## Observations
- I first wrote an assertion "x == approx(y) or s > 0" that could never fail; caught on reread and removed. A test assertion with "or" needs a second look.
## Pending question
- Q-300 (asked 21:13 UTC, deadline 21:29 UTC, wake-up trig_01FtXMiGvWC6deZ3jRUAHC6m): what's next? 1 (Recommended) B10: a rebuilt report (quantize report) loses the rovib-corrections and conformer sections; carry them in the report payload; 2 B10: a heavy-tailed bootstrap cloud is falsely flagged narrower than the posterior; 3 B12: stop applying the placeholder BOB correction by default (a default change: the user's call, never auto-picked); 4 done for now.
## Handoff
