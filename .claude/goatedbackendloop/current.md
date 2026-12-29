# Current task
Task: T-237
Status: building
Request: Q-331 option 1 (auto-picked 15:23 UTC, D-481): measure optimizer.symmetric_subspace_step on the T-231 held-out set (B3LYP, harness mode meas); measurement only, default unchanged
## Brief
- Outcome: the setting's effect on held-out accuracy (held-out ten, all 19, z), per molecule, so the user can decide the default.
- Approach: t165/qeng17.py (qeng16 + QSYMSTEP=1 hook on MolecularOptimizer.__init__), engine wt237 = 579772b, T-231 caches (keyed on exact coordinates: arms on the same path read them). Arms A2 (default; control vs T-231 arm A) and S (setting on). Two lanes x 2 threads.
- Tradeoff: planar-Cs molecules (7) cannot engage the setting; the expensive three (oxazole, triazole_124, thiazole) take A2's numbers as inferred, the cheap four run as spot checks.
- Success: control reproduces arm A to 1e-6 mA; verdict by the D-481 rule written before results (t237/score.py).
## Graph
- N1 · build · harness hook, worktree, score rule, lanes · after: none · done · handoff: t237/lane.sh, jobs.txt (22 a2 + 19 s)
- N2 · verify · control arm A2 = T-231 arm A · after: N1 · running · handoff: cut to water + aziridine (D-481 amendment: runs do not repeat bit for bit, so A2 recomputes everything); water A2 - A = 8e-11 mA
- N3 · build · arm S on 19 molecules · after: N1 · running · handoff: -
- N4 · verify · score (D-481), spot checks on planar Cs, engagement · after: N2, N3 · pending · handoff: -
## Progress
- 17:34 UTC: the 17:27 restart did not replay (new cache entries within 3 min: OpenMP rounding moves the path after a few calls, so a stopped run is not resumable); stopped it and relaunched the lanes detached (setsid nohup, as T-231 did). Pyridine S and furan S start over. ETA from T-231's times: held-out ten about 23:00 UTC, all 19 about 23:35, the out-of-sample three about 04:00. Check-in trig_017m1rx54u67RTVQEHU5UPaJ at 18:39 UTC.
- 17:27 UTC: the lanes were stopped at the 2 h background limit with pyridine S and furan S unfinished; restarted (task b19ks7hny). The harness cache holds their computed calls, so the reruns replay up to the stop. Restart again at each stop.
- 17:08 UTC: aziridine control A2 done; it differs from T-231's A by 5.4e-5 mA (over the 1e-6 limit). Traced to the quantum noise floor: the first difference is in CDc/CDt harmonic corrections before the optimiser starts; the default code is unchanged. Control limit amended to BAR/10 = 5e-4 mA before any counting S result (D-481). Pyridine S and furan S running. Next check-in trig_017m1rx54u67RTVQEHU5UPaJ at 18:39 UTC.
- 15:34 UTC: water S done (engaged; = A to 1e-10 mA, no breaking species). Check-in trig_01UQm2GkALvCRDxbui3TiozR at 17:05 UTC. Held-out ten expected about 20:30 UTC, all 19 about 21:00, the out-of-sample three overnight.
- 15:33 UTC: control cut to water + aziridine, rule amended before any S result; S arm running (water first).
- 15:26 UTC: lanes started.

## Observations
- 17:34 UTC: I launched T-237's lanes as a plain background task, not detached as T-231 had; the 2 h limit stopped them and cost about 3.5 CPU-hours. For runs past 2 h, launch detached from the start; a cache keyed on exact inputs does not make an OpenMP run resumable (fold into the learnings line on time limits at wrap-up).
- 17:08 UTC: the 1e-6 control limit came from water, which has no group-breaking species; aziridine's CDc/CDt harmonic corrections carry a 1e-5 relative noise that reaches the bonds at 5e-5 mA. A control limit needs the noise floor measured on a case with the sensitive feature (fold into L-19 at wrap-up).
- Assumed the cache would make the control arm cheap; T-231's own control (8.9e-10 mA) already showed runs do not repeat bit for bit (folded into L-19).
## Pending question
- Q-334 (asked 18:21 UTC, paper thread after the D-483 proposal): next? 1 (Recommended) copy novelty_check.md and proposal.md into the repo under docs/paper/ so they survive the session; 2 start gap 1 (write the frozen-version rebuild harness; its runs wait for T-237 to free the CPUs); 3 done with the paper thread for now. Deadline 18:37 UTC, wake-up trig_015nyYUsNXz76r8EarPqzwim. T-237's what's-next becomes Q-335.
- Q-308b: delete /t215v and /probes_colarge.log (never auto-approved).
## Handoff
