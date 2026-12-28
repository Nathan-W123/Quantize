# Current task
Task: T-222
Status: done
Request: Q-314 option 1 (auto-picked 08:20 UTC, D-458): say plainly when a run's answer is outside its stated point group (B14) instead of presenting it as converged; no answer, default or exit-status change.
## Brief
- Outcome: run output, report.md/html, report_payload.json and the uncertainty bundle say when the answer is outside the group its fit was held to, and that a fit with no accepted step is the start as given.
- Approach: one helper (backend.multistart.outside_group_record/_note) measures the largest atom distance from symmetry.symmetrize(answer); recorded per start, warned for the selected one; cli uncertainty adds it to its warnings. Tolerance 1e-4 A: accepted steps are always projected (quantize.py:4628, :4826), so any reached answer is inside to rounding.
- Success: flagged exactly when off (synthetic NH3 seeds 2 and 6; analytic water start 1.00/0.92); same answers, RMS and exit codes as before; no other bundle key changes.
## Graph
- N1 · build · helper + run/report/payload/uncertainty wiring + README · after: none · done · handoff: dev/tests/test_outside_group.py 10 pass
- N2 · verify · old vs new: answers, RMS, exit codes, bundle keys (water off/on, run + uncertainty) · after: N1 · done · handoff: identical (coords diff 0.0; exits 0/0, 3/3, 0/0)
- N3 · verify · full suite · after: N1 · done · handoff: 2756 passed, 8 skipped; on the final code (after N5) 2760 passed, 8 skipped
- N4 · verify · independent verifier, mutation-tests the new tests (L-21) · after: N1 · done · handoff: criteria 1-3 hold; the note overstated the distance (fixed frame, 0.065 vs 0.027 A nearest C2v); 16/26 mutants killed, 6 real survivors
- N5 · build · wording ('nearest structure its G constraint allows'), README scope (nudged starts as built too), 4 tests (tolerance pinned, NaN, converged off-group fit, selected-only, uncertainty 'accepted none') · after: N4 · done · handoff: 14 pass; all 22 non-equivalent mutants killed (the 6 survivors and the 16 killed before)
## Progress
- 08:20 Q-314 auto-picked (D-458). 08:26 built; NH3 reproduction flags seeds 2 and 6 only; water probe flags only FAST_DEBUG/no-corrections starts 1.00/0.92 and 1.06/0.90.
## Observations
- The verifier's mutation test found 4 real regressions my tests missed (L-21 again): a tolerance test that scaled with the constant pinned nothing; no test had an off-group start that converged, or an unselected failing start.
- The verifier ran pytest with the default /tmp/pytest-of-root basetemp; tell verifiers to pass --basetemp under the scratchpad.
- My comparison script lost its own arguments: cli.main rewrites sys.argv. Copy argv before calling the CLI in-process.
## Pending question
- Q-315 (asked 08:59 UTC): what's next? 1. measure B4(r): do stated groups get a wrong frame for exactly symmetric molecules in some orientations (CH4 C3v), and does it change any answer; measurement only (Recommended); 2. fix B14: project off-group starts onto a stated group (the symmetrisation trade; the user's call; lean yes); 3. B12 the Born-Oppenheimer placeholder default (the user's call; lean zero-centred); 4. Done for now. Deadline 09:15 UTC, wake-up trig_01F91vyPA5dotTMvUwFpK6Nv.
- Q-308b (asked 03:11 UTC, re-asked 05:59 and 06:03 UTC, an approval, never auto-picked): delete the stray /t215v folder (108 KB, the T-215 verifier's stubs) and /probes_colarge.log (191 B, a Dec 25 verifier's error log), both outside the project?
## Handoff
