# Current task
Task: T-227
Status: verifying
Request: Q-319 option 1 (auto-picked 11:30 UTC, D-463): quantize validate places a stated point group on the config's own coordinates (and 12 fixed rotations of them) and refuses or warns as quantize run would; SMILES/bonds/PubChem left alone; no answer or default change.
## Brief
- runner/usability.py stated_group_check(cfg) -> (error, warnings); cli validate prints "Symmetry error: ..." on stderr and exits 1 (the run's status) on a refusal at the given coordinates; [config-warning] lines when the coordinates sit > OUTSIDE_GROUP_TOL_ANG (1e-4 A) off the placed group, or when any of 12 seeded rotations is refused or misplaced (off > 2*off_given + tol).
- validate_config (called by every run) does not call it, so runs are unchanged.
## Graph
- N1 · build · check + CLI + 18 tests + README · after: none · done · handoff: 9858714; 33 pass with the T-224 tests; every tracked config validates with identical output old vs new (15 configs, 0 diffs); CH4 C3v right orientation: refused in 10 of 12 rotations, misplaced in 1 (0.036 A)
- N2 · verify · full suite · after: N1 · done · handoff: 2793 passed, 8 skipped, 0 failed (9858714)
- N3 · verify · independent verifier with mutation pass (L-21) · after: N1 · running
## Progress
- 11:30 Q-319 auto-picked (D-463).
## Observations
- Two of my test expectations were wrong (water off 0.0065 not 0.005; a rotated CH4 copy is not placed like another orientation, since a spherical top's free directions follow 1e-16 noise); the code was right.
## Pending question
- Q-308b (asked 03:11 UTC, re-asked 05:59 and 06:03 UTC, an approval, never auto-picked): delete the stray /t215v folder (108 KB, the T-215 verifier's stubs) and /probes_colarge.log (191 B, a Dec 25 verifier's error log), both outside the project?
## Handoff
