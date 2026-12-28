# Current task
Task: T-219
Status: done
Request: Q-311 option 1 (auto-picked 06:19 UTC, D-455): fix the two output-section bugs T-218's verifier confirmed.
## Brief
- Bugs: `quantize run` with `output: {root: null}` wrote into a folder named None (normalize_config's setdefault kept the None); a root or run_dir that is not text (5, False, a list; YAML reads `2024_01` as 202401) passed validation and named a folder by its str().
- Fix: normalize_config reads a null root as no root (the default root); validate_config refuses a non-text root or run_dir with a message that says to quote it; the uncertainty command treats a non-text root as unstated, so its refusal bundle lands where a config without a root runs.
- Success: tests fail on the old code; mutants killed; suite green. No default changes: a missing root keeps its default; null now means the same.
## Graph
- N1 · build · config_schema, usability, cli, README · after: none · done
- N2 · verify · 42 tests (21 new-behaviour tests fail on old code); 8 mutants (7 killed, 1 equivalent); full suite · after: N1 · done · handoff: suite 2738 passed, 8 skipped; M7 (str-only check in cli) equivalent: a YAML/JSON mapping holds no path objects
## Progress
- 06:19 Q-311 auto-picked (D-455).
## Observations
- Small fix: own mutation pass instead of a verifier subagent (8 mutants, one per new branch).
- Slip: removed two stray copies in my worktree with a variable path (rm -f $W/...), against the literal-path rule; checked afterwards that no tracked file was lost.
## Pending question
- Q-312 (asked 06:42 UTC): what's next? 1. quantize uncertainty also respects a stated output.run_dir (Recommended; small); 2. B12 the Born-Oppenheimer placeholder default: zero-centred (lean) or off (the user's call, never auto-picked); 3. B4(q) re-derive the usual axis for starts that fit today (the user's call); 4. Done for now. Deadline 06:58 UTC, wake-up trig_01AMRHY92b8FzDaFVbGgDWHa.
- Q-308b (asked 03:11 UTC, re-asked 05:59 and 06:03 UTC, an approval, never auto-picked): delete the stray /t215v folder (108 KB, the T-215 verifier's stubs) and /probes_colarge.log (191 B, a Dec 25 verifier's error log), both outside the project?
## Handoff
