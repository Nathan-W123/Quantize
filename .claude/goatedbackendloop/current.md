# Current task
Task: T-218
Status: verifying
Request: Q-310 option 1 (auto-picked 05:30 UTC, D-454): quantize uncertainty honours a config's stated output.root; a config that states none keeps output/trials.
## Brief
- Outcome: `quantize uncertainty cfg` with `output: {root: R}` writes its fit, starts and bundle under R/single/<name> and R/multistart_runs/<name>, as quantize run writes under R. No root stated: output/trials, as today.
- Approach: cli.py reads the stated root from the raw file (normalization fills in a default root, so the normalized config cannot tell stated from none) and sets `_run_dir` on a copy; config_workdir and build_run_inputs already take the base from it. One switch moves both folders and keeps the stale-bundle path equal to the fit's (config and usage errors replace the last bundle in the same folder).
- Trade-off: 10 of 13 shipped configs state root output/runs, so their uncertainty runs move from output/trials to output/runs/single/<name>. Assumption: the fixed `<root>/single/<name>` layout (later runs replace the bundle), not run's timestamped folder, because it keeps the stale-bundle rules unchanged.
- Success: the 11 tests in dev/tests/test_uncertainty_output_root.py; 7 fail on the old code; full suite green; verifier finds no break.
## Graph
- N1 · build · helpers and both call sites in cli.py; README · after: none · done · handoff: 29 lines in cli.py; README says where the workdir is
- N2 · verify · 11 new tests (7 fail on old code); full suite; independent verifier with a mutation pass · after: N1 · running
## Progress
- 05:30 Q-310 auto-picked (D-454).
## Observations
- T-217 left its runs' multistart_runs/<name> folders under output/trials (I moved only single/<name>); moved to the scratchpad at T-218's start.
## Pending question
- Q-308b (asked 03:11 UTC, an approval, never auto-picked): delete the stray /t215v folder (108 KB, the T-215 verifier's stubs) outside the project?
## Handoff
