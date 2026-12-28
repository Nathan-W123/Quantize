# Current task
Task: T-224
Status: done
Request: Q-316 option 1 (auto-picked 09:42 UTC, D-460): a clear message instead of the raw permutation traceback when a stated point group cannot be placed; no answer, default or exit-status change for runs that work today.
## Brief
- backend.symmetry.StatedGroupPlacementError(ValueError), raised by create_symmetry's stated branch from the "Atom permutation detection failed" ValueError only; message: 1-based unmatched atoms, both causes (geometry lacks the symmetry; a subgroup of a symmetric/spherical top), the geometry's detected group, "Use `symmetry: auto`". cli run and uncertainty print "Symmetry error: ..." and return 1 (the traceback's status); uncertainty writes its bundle (symmetry_error, exit_status 1).
- Success: the CH4 BALANCED crash and a refused start 1 print the message, no traceback, exit 1; placed groups built identically; other ValueErrors unchanged.
## Graph
- N1 · build · error + message + cli catches + README + tests · after: none · done · handoff: 8 tests pass; CH4 seed 0 FAST_DEBUG and seed 34 BALANCED print the message, exit 1, 0 tracebacks; old code raised in both commands (exit 1, no bundle)
- N2 · verify · full suite · after: N1 · done · handoff: 6 failed (test_linear_start matched the old text; one passes auto_orient=False, where my message wrongly named the principal axes) -> message names a given frame; the two tests check the new type and the old text as its cause; 113 pass; rerun 2769 passed, 8 skipped; final rerun after N4: 2775 passed, 8 skipped
- N3 · verify · independent verifier with mutation pass (L-21) · after: N1 · done · handoff: every failure path (start 1, a later start, uncertainty's build, pool workers) prints the message, exit 1; working runs identical (22 files, bundles); 1380 placing cases identical projections; message misled for full groups the rule misses (ethylene D2h, H2O2 C2, N2O4 D2h) and named 'inertia' for an unweighted spread; 7 real survivors of 31; legacy runner still a traceback
- N4 · build · third cause + spread wording + singular grammar + legacy runner catch + 8 tests (stderr, normalized label, failing detection, given-frame cause, non-placement ValueError left alone, ethylene, CH4 without a fixed seed) · after: N3 · done · handoff: 119 pass; all 24 mutants killed (the 7 survivors and 17 killed before)
## Progress
- 09:42 Q-316 auto-picked (D-460).
## Observations
- The verifier's sweep (2440 create_symmetry cases on both trees) found a cause my message did not name (ethylene D2h); my own probes had only tried the cases I expected.
- I committed while the verifier's brief said 'old code = HEAD': told it the old commit. Name a commit hash, not HEAD, in verifier briefs.
- Six existing tests matched the old error text; the full suite caught them, and one showed the message's frame wording was wrong for auto_orient=False.
## Pending question
- Q-317 (asked 10:28 UTC): what's next? 1. measure what the B14 fix would move: every benchmark and shipped-config start's distance from its group (Recommended; measurement only); 2. the B14 fix: project off-group starts onto the group (the user's call); 3. place stated groups in the detection frame (the user's call); 4. Done for now. Deadline 10:44 UTC, wake-up trig_01DbLXow1fWsVTAzGzp9YNTb.
- Q-308b (asked 03:11 UTC, re-asked 05:59 and 06:03 UTC, an approval, never auto-picked): delete the stray /t215v folder (108 KB, the T-215 verifier's stubs) and /probes_colarge.log (191 B, a Dec 25 verifier's error log), both outside the project?
## Handoff
