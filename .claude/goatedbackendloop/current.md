# Current task
Task: T-221
Status: done
Request: Q-313 option 1 (auto-picked 07:47 UTC, D-457): does B4(q) (today's tilted axis for nearly flat AB3 under C3v) change any final answer? Measurement only.
## Brief
- No NH3 constants in the repo: synthetic rigid constants from r 1.0110 A, HNH 106.7 deg (14NH3, 15NH3, ND3: B, C; NH2D: A, B, C); pyscf HF/cc-pVDZ; stated C3v. Today's tree vs a scratch prototype re-deriving the usual axis from the pairing (not shipped).
## Graph
- N1 · explore · projection moves today vs prototype on 1600 jittered starts · after: none · done · handoff: the prototype changes 150-399 of 400 per height, not only flat ones; moves median 0.06-0.14 -> 0.04 A
- N2 · verify · fit the 8 most-changed starts in both trees · after: N1 · done · handoff: identical final structures in all 8 (B4(q) changes no answer; constants are rotation-invariant, so a converged C3v answer cannot depend on the frame's tilt); 6 of 8 answers outside C3v in both trees
- N3 · explore · the new defect: threshold sweep, 4 settings x 48 fits · after: N2 · done · handoff: start 1 is never projected under a stated group; failures from 0.042 A off; dev/stated_group_start.py reproduces
## Progress
- 07:47 Q-313 auto-picked (D-457).
## Observations
- Measuring B4(q)'s premise end to end exposed a larger defect (B14) than the one asked about; the comparison alone (8/8 identical) would have closed B4(q) without seeing it.
- The reproduction script first found no answers: the engine lower-cases run folder names; checking it against the harness's own seeds before committing caught it (L-22).
## Pending question
- Q-314 (asked 08:04 UTC): what's next? 1. flag B14: an answer outside its stated group is said to be, not presented as converged; no answer, default or exit status changes (Recommended); 2. fix B14: project start 1 onto a stated group (reverses D-277 for stated groups, moves off-group starts: the user's call; lean yes); 3. B12 the Born-Oppenheimer placeholder default (the user's call; lean zero-centred); 4. Done for now. Deadline 08:20 UTC, wake-up trig_017qc1us4wZJbpoBFjo3nG1N.
- Q-308b (asked 03:11 UTC, re-asked 05:59 and 06:03 UTC, an approval, never auto-picked): delete the stray /t215v folder (108 KB, the T-215 verifier's stubs) and /probes_colarge.log (191 B, a Dec 25 verifier's error log), both outside the project?
## Handoff
