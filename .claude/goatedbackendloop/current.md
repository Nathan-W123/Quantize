# Current task
Task: T-223
Status: done
Request: Q-315 option 1 (auto-picked 09:15 UTC, D-459): does a stated group get a wrong frame for exactly symmetric molecules in some orientations (B4(r), CH4 C3v), and does it change any fitted answer? Measurement only.
## Brief
- create_symmetry with a stated label orients by PCA (_orient_to_standard) and matches atoms at tol 0.5 A; "auto" keeps detect_symmetry's frame. Measure frames over random orientations for full groups and subgroups, then fit CH4 (HF/cc-pVDZ, synthetic rigid constants for CH3D, CH2D2, 13CH3D, CHD3 from r 1.087, start r 1.10 Td) stated C3v/C2v/Cs vs auto.
## Graph
- N1 · explore · frames over 20-200 orientations · after: none · done · handoff: full groups (NH3 C3v, CH3F C3v, BF3 D3h, benzene D6h, water/SO2/H2CO C2v, CO2, OCS, every shipped config) 20/20 right; subgroups along a degenerate inertia direction mostly refused, else a wrong frame: CH4 C3v 16 right/24 wrong (0.06-0.22 A)/160 refused of 200; CH4 C2v, Cs 0 right; NH3 Cs 0/20 built; CH3F Cs 4 wrong/16 refused; BF3 C2v 2 wrong/18 refused
- N2 · verify · fit CH4 from wrong-frame, right-frame and auto (16 fits) · after: N1 · done · handoff: wrong frame changes no answer (seed 9 vs 34); axis atom moves it 0.01-0.7 mA (no corr.), 1.8-10 mA (Hessian corr., rigid data); BALANCED stated-group runs 6/6 crash, auto 2/2 run
- N3 · build · dev/stated_subgroup_frames.py (frames + fit) · after: N2 · done · handoff: reproduces the frames table and seeds 9, 34 (FAST_DEBUG) and the BALANCED crash
## Progress
- 09:15 Q-315 auto-picked (D-459). Benchmarks state no group (auto); shipped stated groups are full groups: no shipped answer affected.
## Observations
- The question asked (does a wrong frame change an answer?) had a null answer; running the default preset, not only the fast one, exposed the crashes, which matter more.
- I first reported '7 of 7' BALANCED crashes; recounting from the logs gave 6 of 6 (L-22: count from the source).
- A heredoc piped to python with "< /dev/null" after it gives python an empty script, silently: put the script in a file when stdin must be /dev/null.
## Pending question
- Q-316 (asked 09:26 UTC): what's next? 1. a clear message instead of the raw permutation traceback when a stated group cannot be placed (no answer/default/exit change for working runs) (Recommended); 2. place stated groups in the detection frame (fixes the crashes; moves answers of runs that work today: the user's call); 3. fix B14 (project off-group starts; the user's call); 4. Done for now. Deadline 09:42 UTC, wake-up trig_01EZWezPKVfpfxxZaFKtYhBP.
- Q-308b (asked 03:11 UTC, re-asked 05:59 and 06:03 UTC, an approval, never auto-picked): delete the stray /t215v folder (108 KB, the T-215 verifier's stubs) and /probes_colarge.log (191 B, a Dec 25 verifier's error log), both outside the project?
## Handoff
