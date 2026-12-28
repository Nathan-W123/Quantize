# Current task
Task: T-220
Status: done
Request: Q-312 option 1 (auto-picked 06:58 UTC, D-456): quantize uncertainty also respects a stated output.run_dir.
## Brief
- quantize run puts output.run_dir before output.root; the uncertainty command now does the same: <run_dir>/single/<name>, starts under <run_dir>/multistart_runs/<name>; reused by later runs (run refuses an existing run_dir; this keeps one folder per config, as under a root). A blank or non-text run_dir is refused by validation (T-219) and its refusal lands where the root would run.
## Graph
- N1 · build · cli._stated_output_root, README, 8 tests · after: none · done
- N2 · verify · 4 new tests fail on old code; 6 mutants killed; full suite · after: N1 · done · handoff: suite 2746 passed, 8 skipped
## Progress
- 06:58 Q-312 auto-picked (D-456).
## Observations
## Pending question
- Q-308b (asked 03:11 UTC, re-asked 05:59 and 06:03 UTC, an approval, never auto-picked): delete the stray /t215v folder (108 KB, the T-215 verifier's stubs) and /probes_colarge.log (191 B, a Dec 25 verifier's error log), both outside the project?
## Handoff
