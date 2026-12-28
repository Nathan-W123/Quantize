# Current task
Task: T-222
Status: verifying
Request: Q-314 option 1 (auto-picked 08:20 UTC, D-458): say plainly when a run's answer is outside its stated point group (B14) instead of presenting it as converged; no answer, default or exit-status change.
## Brief
- Outcome: run output, report.md/html, report_payload.json and the uncertainty bundle say when the answer is outside the group its fit was held to, and that a fit with no accepted step is the start as given.
- Approach: one helper (backend.multistart.outside_group_record/_note) measures the largest atom distance from symmetry.symmetrize(answer); recorded per start, warned for the selected one; cli uncertainty adds it to its warnings. Tolerance 1e-4 A: accepted steps are always projected (quantize.py:4628, :4826), so any reached answer is inside to rounding.
- Success: flagged exactly when off (synthetic NH3 seeds 2 and 6; analytic water start 1.00/0.92); same answers, RMS and exit codes as before; no other bundle key changes.
## Graph
- N1 · build · helper + run/report/payload/uncertainty wiring + README · after: none · done · handoff: dev/tests/test_outside_group.py 10 pass
- N2 · verify · old vs new: answers, RMS, exit codes, bundle keys (water off/on, run + uncertainty) · after: N1 · done · handoff: identical (coords diff 0.0; exits 0/0, 3/3, 0/0)
- N3 · verify · full suite · after: N1 · running
- N4 · verify · independent verifier, mutation-tests the new tests (L-21) · after: N1 · running
## Progress
- 08:20 Q-314 auto-picked (D-458). 08:26 built; NH3 reproduction flags seeds 2 and 6 only; water probe flags only FAST_DEBUG/no-corrections starts 1.00/0.92 and 1.06/0.90.
## Observations
- My comparison script lost its own arguments: cli.main rewrites sys.argv. Copy argv before calling the CLI in-process.
## Pending question
- Q-308b (asked 03:11 UTC, re-asked 05:59 and 06:03 UTC, an approval, never auto-picked): delete the stray /t215v folder (108 KB, the T-215 verifier's stubs) and /probes_colarge.log (191 B, a Dec 25 verifier's error log), both outside the project?
## Handoff
