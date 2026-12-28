# Current task
Task: T-215
Status: done
Request: Q-307 option 1 (auto-picked 01:37 UTC, D-448): near-linear starts under a stated group held at 180 deg by the usual axis (B4(o)).
## Brief
- Held case: the usual axis close to the line, C2 maps every atom onto itself (all on its axis), the projection holds the molecule straight. New _on_a_rotation_axis; then try the bend axis, keep the usual one if that fails.
- Found on the way: T-214's near-linear gate (apex-to-base vector cos > 0.5) refused 446 of 2000 jittered starts (164-179 deg), which still raised. Gate now on spread: second spread below 1e-2 of the largest (about 160 deg); 104.5 and 150 deg starts the group does not fit are still refused.
## Graph
- N1 · build · symmetry.py (_on_a_rotation_axis, held retry, spread gate) · after: none · done · handoff: sweep 2000/2000 bend kept (T-214: 446 raise, 71 held); seed-53 one-start run 180 -> 105.0917 deg, A fitted; 12-run matrix and the 36-case geometry sweep identical
- N2 · verify · 5 tests (T-214's code fails 4), 8 mutants (7 killed, 1 equivalent), full suite, independent verifier · after: N1 · done · handoff: committed ae85ad4; verifier: threshold tail (1 in 20000), HCCH still held, a wrong comment, 5 survivors in 11
- N3 · build · gate 1.5e-2, no-apex bend axis, comment, 11 tests · after: N2 · done · handoff: all survivors killed; matrix and sweeps identical; suite 2685 passed
## Progress
- 01:37 Q-307 auto-picked (D-448).
- 02:04 full suite 2674 passed, 8 skipped; committed ae85ad4.
- 03:10 verifier fixes: full suite 2685 passed, 8 skipped.
## Observations
- The 2000-start sweep, rerun on the shipped T-214 code, showed 446 crashes that T-214's own verification missed: the verifier's sweep ran on the first version, before the scope gate was added. A sweep re-run after each fix to the fix would have caught it (L-21: re-verify a redesign).
## Pending question
- Q-308 (asked 03:11 UTC): what's next? 1. B4(p) flat AB3 starts under a stated C3v refused (Recommended); 2. B10 hygiene: the 13 optimizer settings nothing passes; 3. B12 the placeholder BOB default (the user's call, never auto-picked); 4. Done for now. Deadline 03:27 UTC, wake-up trig_01KAVgwZLaPMnKZkF4h1DU6F.
## Handoff
