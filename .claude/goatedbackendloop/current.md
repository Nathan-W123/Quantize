# Current task
Task: T-227
Status: done
Request: Q-319 option 1 (auto-picked 11:30 UTC, D-463): quantize validate places a stated point group on the config's own coordinates (and 12 fixed rotations of them) and refuses or warns as quantize run would; SMILES/bonds/PubChem left alone; no answer or default change.
## Brief
- runner/usability.py stated_group_check(cfg) -> (error, warnings); cli validate prints "Symmetry error: ..." on stderr and exits 1 (the run's status) on a refusal at the given coordinates; [config-warning] lines when the coordinates sit > OUTSIDE_GROUP_TOL_ANG (1e-4 A) off the placed group, or when any of 12 seeded rotations is refused or misplaced (off > 2*off_given + tol).
- validate_config (called by every run) does not call it, so runs are unchanged.
## Graph
- N1 · build · check + CLI + 18 tests + README · after: none · done · handoff: 9858714; 33 pass with the T-224 tests; every tracked config validates with identical output old vs new (15 configs, 0 diffs); CH4 C3v right orientation: refused in 10 of 12 rotations, misplaced in 1 (0.036 A)
- N2 · verify · full suite · after: N1 · done · handoff: 2793 passed, 8 skipped, 0 failed (9858714)
- N3 · verify · independent verifier with mutation pass (L-21) · after: N1 · done · handoff: criteria 2, 4-6 hold; D1 'H ' symbols refused falsely; D2 a 24-atom Cs config took 6 min (detect_symmetry per refused copy); D3 nudged-start failures missed (staggered ethane C3v); D4 'give coordinates in C3v' for exact-Td CH4; D5 1.00e-4 printed as 0.0001; 13 of 45 mutants survived
- N4 · build · fixes: run's reading of symbols/method/SMILES, explain=False, 12 nudged copies (as built and projected), wrong-frame message, exponent form, 15 tests · after: N3 · done · handoff: b941101; every config identical old vs new; 32 full-group cases x 20 orientations silent except CH2F2 C2v, whose BALANCED runs fail 2/2 (real); slow case 0.34 s; 30 mutants, 28 killed, 2 equivalent (raw vs centred rotation, nudge seed)
- N5 · verify · full suite on b941101 · after: N4 · done · handoff: 2807 passed, 8 skipped, 0 failed; the two tests added after it pass (49 with the T-224 file)
## Progress
- 11:30 Q-319 auto-picked (D-463).
## Observations
- The verifier's D3 was the important one: my check tested orientations, the run fails on nudges. CH2F2 C2v then turned up as a real failure of a full group.
- A mutant sweep run with a broken new test reported every mutant killed; caught only because two equivalent mutants came back killed.
- Two of my test expectations were wrong (water off 0.0065 not 0.005; a rotated CH4 copy is not placed like another orientation, since a spherical top's free directions follow 1e-16 noise); the code was right.
## Pending question
- Q-320 (asked 12:38 UTC): what's next? 1. a stated group refused on a nudged start: fit that start projected onto start 1's group instead of ending the run (Recommended; only failing runs change); 2. project every nudged start onto a stated group (the user's call: moves working runs); 3. fix detect_symmetry's frame choice (the user's call); 4. Done for now. Deadline 12:54 UTC, wake-up trig_01Np3Hf9wPbJo2nEN2dBnssM.
- Q-308b (asked 03:11 UTC, re-asked 05:59 and 06:03 UTC, an approval, never auto-picked): delete the stray /t215v folder (108 KB, the T-215 verifier's stubs) and /probes_colarge.log (191 B, a Dec 25 verifier's error log), both outside the project?
## Handoff
