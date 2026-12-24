# Current task
Task: T-159
Status: done
Request: (Q-249 auto-pick, D-303) does the HF ring gain of "spread" carry to B3LYP/6-31G(d)? Pyrimidine, thiophene, thiazole under "measurement", "spread", "total"; rule committed first; measure only

## Brief
- Outcome: B3LYP/6-31G(d) bond RMS, z and calls for the three rings where "spread" gained most at HF (pyrimidine 5.05 -> 3.04, thiophene 9.64 -> 5.23, thiazole 8.08 -> 4.44 mA). No code change; engine at 36e78d2 (wt158; HEAD differs only in records and README).
- Pieces: B3LYP minima (t159/minimum.py, one file per molecule, merged into output/theory_geometries_b3lyp_6-31gd.json by hand to avoid the read-modify-write race; adding keys changes nothing for other molecules, qeng6.py reads only its own); then t155/qeng6.py runs, "measurement" and "spread" first, "total" (reference only) last.
- Disclosure: these rings were picked because their HF gains were the largest (selection on the HF outcome). B3LYP is a different level and none of its ring results have been seen.
- RULE (committed before any of these runs):
  - R1, "the ring gain carries to B3LYP": on these three at B3LYP, "spread" mean bond RMS at least 10% below "measurement"'s, "spread" better on at least 2 of 3, no |z| > 3 under "spread", and pooled z rms (all bonds of the three) <= 1.
  - R2: only if R1 holds AND the 12-molecule B3LYP mean (the 9 from T-158 + these 3) under "spread" is below "measurement"'s AND quantum calls are within +10%: put "make spread the default" to the user as a gate (never auto-picked), stating that HF ozone's |z| 3.01 still misses D-301's rule. Otherwise "spread" stays opt-in and backlog B1(a) records the result; no further default proposal from these 26 molecules.
  - "total" is a reference only; it decides nothing.
- Cost: B3LYP ring runs take hours each (sized from one timed Hessian, below); 4 at once at most.

## Graph
- N1 · build · B3LYP minima x3 (t159/minimum.py, 3 processes) and merge into the cache · after: none · done 20:32 (pyrimidine 541 s, thiophene 311 s, thiazole 314 s; merged by t159/merge.py, backup t159/cache_backup.json)
- N2 · build · commit this rule · after: none · done (05cfd18, 20:24:53)
- N3 · measure · 9 runs at wt158 (meas/spread done 01:2x 12-24; total x3 running, reference only), jobs t159/jobs.txt (meas and spread first, total last) · after: N1, N2 · running: started 20:33 with qeng6.py, killed by a container restart ~23:15 (no output); relaunched 23:21 with t155/qeng7.py + lane7.sh (exact per-run quantum cache, t159/qcache) · outputs t155/out6/b3lyp_<ring>_e6_<mode>.json · after another restart run t159/resume.sh
- N4 · verify · t159/sum.py against R1/R2; the 9 earlier B3LYP baselines untouched · after: N3 · done: R1 true, R2 true (12-mean checked by hand: (9 x 0.870 + 7.518)/12 = 1.279; (9 x 0.937 + 5.621)/12 = 1.171)
- N5 · records, wrap-up, Q-250 · after: N4 · done

## Progress
- 20:25 UTC: minima started (pyrimidine, thiophene, thiazole); one B3LYP gradient + Hessian of thiazole being timed on the fourth CPU (t159/hesstime.py).
- Full suite at c3f123d: 2302 passed, 14 skipped.
- Sizing: thiazole B3LYP/6-31G(d) at the start geometry, one core with 3 others busy: gradient 15 s, Hessian 164 s. With HF thiazole's 43 Hessians, ~2 h a run; pyrimidine ~4 h. Nine runs on 4 lanes: ~8-10 h.
- Rule commit: 05cfd18, 20:24:53 UTC (before any ring run).
- 23:13 (12-23): thiophene done (seconds are post-resume only): meas 1.966 mA (max|z| 0.96, width 3.91, angle 0.084), spread 1.506 mA (max|z| 0.89, width 2.91, angle 0.057); calls 62 each. Thiazole meas/spread started; pyrimidine ~39 Hessians.
- 00:3x (12-24): pyrimidine done: meas 1.423 mA (max|z| 0.86, width 3.54, angle 0.106), spread 1.453 mA (max|z| 0.82, width 3.26, angle 0.100); calls 62 / 63. "total" runs for pyrimidine and thiophene start in the freed lanes.
- 2026-12-19 ~01:01: the container was reclaimed after the pause; runs died with pyrimidine meas/spread at 26 Hessians banked, thiophene 35. 2026-12-23 22:07: resumed with t159/resume.sh (replays the banked calls).

- RESULT (t159/sum.py; B3LYP/6-31G(d), bond RMS mA, "measurement" -> "spread"): pyrimidine 1.423 -> 1.453 (+2%), thiophene 1.966 -> 1.506 (-23%), thiazole 4.129 -> 2.662 (-36%); mean 2.506 -> 1.874 (-25%), 2/3 better; spread pooled z rms 0.50 (27 bonds, meas 0.59), max|z| 1.06 (meas 1.37); angle RMS lower on all three; median widths 3.54/3.91/5.48 -> 3.26/2.91/4.51; calls 180 -> 181. R1 TRUE.
  - B3LYP 12 (T-158's 9 + these 3): 1.279 -> 1.172 (-8%), 7/12 better, calls +0.4%. R2 TRUE: the default question goes to the user (Q-250), never auto-picked; HF ozone |z| 3.01 still misses D-301's rule; water at B3LYP 0.07 -> 1.03 unchanged as the main loss.
  - Caveat: the 12-molecule mean is dominated by the large-error rings (thiazole alone -1.47 mA); the per-molecule count is 7/12.

## Observations
- The run watch never fired: its glob was run_b3lyp_*_<molecule>.txt but lane logs are run_b3lyp_<molecule>_<mode>.txt, so thiophene finished unseen; caught only because the cache listing showed thiazole had started. A watch was trusted for silence without testing it against a file that matches.
- A container restart at ~23:15 killed all four ring runs 2 h 45 min in; qeng6.py saves only at the end, so nothing survived. qeng7.py adds a per-run disk cache of gradients and Hessians keyed by exact coordinates (plus the chained SCF density), so a rerun replays finished calls. Checked against out6 before relaunch: HF formaldehyde and water fresh and fully replayed, and HF ketene killed at 35 s and resumed (15 Hessians replayed), all identical to out6 in every field.

## Pending question
- Q-250 · default or not, after T-159 (R2 true) · options: 1 (Recommended) keep "spread" opt-in and confirm it on 2-3 new held-out molecules (B5: pyridazine, 1,2,3-triazole, glycolaldehyde), rule committed first; 2 make "spread" the default now (user's call, never auto-picked); 3 stall guard and Hessian schedule on the weighted residual (B1b); 4 done for now · recommended: 1 · deadline 01:42 UTC · wake-up trig_01GghCNBHBB3C19QB19BvCdP

## Handoff

## Standing context
- Previous tasks: T-158 (D-301, D-302) opt-in "spread": HF -29% (17), B3LYP +8% (9, all water), failed its rule narrowly, stays opt-in; results t155/out6, sum6.py. T-156 (D-299) the floor on the total failed out of sample at HF and B3LYP, default back to "measurement"; T-157 (D-300) the "total" gain is on rings, and the corrections' isotopologue spread estimates the non-shared error. Harness and results: scratchpad t155 (qeng3/4/5.py, out3, out4, sum3/4.py, oz2.py), t157 (prior.py, spread.py, calib.py).
- User's standing preferences: learnings.md "Stated preferences" (workflow) and D-295 (project: joint QM + spectra method, not an ME engine; no tuning on the validation set; general accuracy).
- Decision page: https://claude.ai/artifact/144eMMauzGEeS3WLmW51Db at v68; its open items are on the page itself (backlog B6 lists them as of v68: 19, 22, 23, 24, 26 A).
- Environment: venv /tmp/claude-0/s/640900173570/scratchpad/venv (pyscf, numpy 2.5.x; no xdist). Suite: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider -m "not network and not orca and not slow"` (2302 passed, 14 skipped at c3f123d). At most 4 quantum runs at once (L-P50). output/ caches are untracked: symlink them into measurement worktrees (L-P51).
- Measurement harnesses (scratchpad): t147/out (13 held-out baseline JSONs), t151 (correlated-weighting arms; qgls*.py patch the engine and must not be run at HEAD, which whitens itself), t153 (engine equivalence, compare.py), t148 (MP2 targets).

