# Current task
Task: T-190
Status: done
Request: Q-282 option 1 (auto-picked, D-397): held-out signed error by bond class from the stored outputs; reading only; rule before reading (D-398).
## Brief
- t190/classes.py: per distinct bond, class (engine bond_class; C-C ring/chain), signed error, sd; per-class table for the held-out ten, the pool nine (D for the four table members), the out-of-sample three; criterion B per D-398.
## Graph
- N1 · build · classes.py; check every scored bond gets a class · after: none · done · handoff: 94 distinct bonds over 22 molecules, all classified; t190/classes.json
- N2 · verify · apply D-398 · after: N1 · done · handoff: no class meets B (D-399); near misses ring C-C (+0.60, sign 0.62) and C-H (-0.39, sign 0.90)
## Progress
- 01:05 Q-282 auto-picked (D-397); rule D-398 written before the table. 01:07 scored: none (D-399).
## Observations
## Pending question
- Q-283 (asked 01:07 UTC, deadline 01:23 UTC, wake-up trig_01JeU1C2iHiKqjL86sM1uu2J): what's next? 1 (Recommended) fix B4(b), the linear-molecule crash with Hessian-built corrections (reproduce, fix, regression test, independent verifier; no default change); 2 worker timeout B11(d) as an opt-in setting, off by default; 3 make zero-centred BOB the default (user's call only); 4 done for now. Recommended: 1.
## Handoff
