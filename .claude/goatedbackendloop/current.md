# Current task
Task: T-155
Status: done
Request: (Q-244 auto-pick, D-296) make the tighter weighting (T-151 arm 1) safe; measure first

## Brief
- Arm 1 weights corrected rows with Sigma = diag(sigma_eff^2) + rho s s off-diagonal (same component), so only ~(1-rho) s^2 stays independent and isotopologue contrasts are trusted ~7x more than today (D-292 keeps the 0.1% relative floor as independent noise). It measured 13-molecule bond RMS 2.07 mA against 2.92 today, but pyrimidine fails (11.70 mA, max|z| 6.6).
- Success: a version of arm 1 that (1) fixes pyrimidine without a reference, (2) keeps the gain on the other 12, (3) keeps widths honest (pooled z rms <= ~1, no |z| > 3), (4) costs no extra quantum work (else flagged), (5) nothing tuned on the held-out set.

## Graph
- N1 · explore · offline: can each molecule's own residuals estimate the independent part (REML)? · after: none · done
- N2 · explore · instrumented arm-1 pyrimidine (t155/qarm1.py: qgls.py + keyed cache + engine weighting off + histories): (a) default stop, (b) no plateau stop (conv_freq 1e-6), (c) started from the shipped answer · after: N1 · done · handoff: early stop, not bistability; full convergence 11.98 -> 1.03 mA
- N2b · explore · arm 1 (harness) + conv_freq 1e-6 on benzene, pyridine, thiophene only, as a cross-check of the engine build (the other 9 held via claims/) · after: N2 · running (started 12:25 UTC)
- N3 · build · (R1) under whitening the plateau stop judges the weighted RMS (0.1% relative over its window); (R2) model_error.correlated_floor: "total" (arm 1) opt-in, rescale scales the whole covariance · after: N2 · done (85cf191) · handoff: 12 new tests; stall guard and Hessian schedule still watch the MHz RMS (not seen to misfire)
- N4 · verify · independent subagent, mutation pass on the new tests · after: N3 · done · handoff: 218/218 bit-identity scenarios hold, f^2 widening exact; found a singular-covariance crash (rho = 1, sig_meas = 0), stated measurement sigma lost on inconsistent upstream rows, option acting on robust fits' widths, 9 uncaught mutations -> fixed (N4b)
- N4b · build · fixes: independent part never below the stated measurement sigma; option only where the weights can be correlated; conv_wrms_rel checked; 11 tests; 6 re-mutations all caught · after: N4 · done (suite running)
- N5 · measure · engine at 85cf191 (N4b changes nothing on pipeline rows: their stated measurement part is ~0) (worktree wt155) on the 13: total first, then measurement (= shipped weighting + new stop) · t155/qeng3.py, lane3.sh, sched3.sh, out3/ · after: N3 · done · handoff: total 1.253 vs measurement 2.926 mA mean (same round), pooled z 0.66, quantum calls +3%
- N6 · build · if total wins with honest widths: make it the default, README · after: N4, N5 · done (rule held; D-297)
  Decision rule, fixed before the results (12:58 UTC): "total" becomes the default if, against "measurement" in the same round, (1) the 13-molecule mean bond RMS is lower, (2) pooled z rms <= 1 and no |z| > 3, (3) quantum work (gradients + Hessians, seconds) rises by no more than ~10% in total -- more than that is flagged to the user, not shipped. No parameter is chosen from these results.
- N7 · records, wrap-up, Q-245 · done (suite 2274 passed at 73d6b26)

## Progress
- N1 (t155/vc.py, vc13.jsonl; no quantum work): at the shipped answers every molecule's REML estimate of the independent part hits its lower bound; projected contrast chi^2 at today's 0.1% is 0.001-1.4 over 5-62 dof. But the reference shows the corrections' real isotopologue-to-isotopologue errors are large where the data cannot see them: formaldehyde A 120 MHz, ketene A 96, thioformaldehyde A 309 (vs rings 0.1-0.6). Those errors are geometry-shaped (H/D shifts in A mimic a structure change), so they vanish into the fitted geometry and no residual-based estimate can find them. The planned per-molecule estimate is refuted: it would pick arm-1 tightness everywhere, including the three molecules arm 1 made worse.
- N1 finding on pyrimidine: arm 1's answer (t151 n85) has a weighted data chi^2 of ~1.0e5 under its own model (contrast RMS 35 MHz, parent A-B 95 vs 210 observed), not a plausible minimum. Every start stopped on the plateau rule ("rank-16 spectral floor", freq RMS 40-45 MHz flat within conv_freq 1 MHz, steps < 1e-3 A), which watches the unweighted MHz RMS, not the weighted objective. Hypothesis: arm 1's pyrimidine failure is an early stop, not bistability (T-152's reading). N2 tests it.

- N1 cont. (t155/chi13.py): arm 1's own weighted data chi^2 at its 13 answers: 0.1-4.8 on twelve, 101,887 on pyrimidine. Pyrimidine's arm-1 answer is a failed fit; at it the parent's in-plane axes are swapped relative to the HF minimum (log: "m-C4H4N2 ... A takes the B correction"), i.e. the fit went through the parent's A = B crossing, where constants sorted by size have a kink.

- N2 (pyrimidine HF/6-31G, arm 1, t155/out + logs):
  (a) default stop: bond RMS 11.98 mA, max|z| 6.99; starts stopped on the plateau rule at 11/495/24 iterations with weighted RMS 47.6/24.8/44.4 still falling ~3% per 10 iterations.
  (b) conv_freq 1e-6 (plateau rule off): 1.03 mA, angle 0.14 deg, max|z| 0.69, rms z 0.35; starts 0 and 2 ended on the stall guard at 355/339 iterations (weighted RMS 0.644/0.645), start 1 hit max_iter 500 at 24.5. +13 gradients, 0 extra Hessians.
  (c) default stop, started from the shipped answer: 1.04 mA, max|z| 0.71.
  Reading: arm 1's pyrimidine failure was the plateau rule stopping on a flat unweighted MHz RMS while the weighted objective was still falling; T-152's bistability reading was wrong. Settling in (b): weighted RMS within 1% of final ~34 iterations and within 0.1% ~17 iterations before the stall fired.
  Shipped weighting (trend.py over t153 logs): final passes are flat (0-2.6% per 10 iterations), first passes stop early but refresh passes follow, so the early stop mainly hurts arm 1.
  Projection: arm-1 13-molecule mean 2.07 -> ~1.25 mA if the other 12 hold (N2b re-measures them with full convergence).

- N5 (engine 85cf191, out3, sum3.py), "total" on 12 of 13 so far (maleic anhydride pending), against shipped (t151 arm 2 _eng): bond RMS 2.72 -> 0.96 mA mean, 9 better / 3 worse (aziridine 0.71->0.89, ketene 1.23->1.26, formaldehyde 0.42->0.66), angle 0.26 -> 0.15 deg, median width 6.4 -> 2.0 mA, pooled z rms 0.65 over 81 bonds, none |z| > 2; quantum calls +21 gradients, +1 Hessian, seconds +2% so far.
  Engine = harness where both ran: pyrimidine 1.049 vs 1.032 (same counts), thiophene 1.871 = 1.871, benzene 0.178 = 0.178, pyridine 0.921 vs 0.922. The new plateau fired at 345/336 on pyrimidine, where the trace analysis put it.

- N5 complete (out3, sum3.py; 13 held out, HF/6-31G, same round): "total" 1.253 mA mean (10 better, 3 worse vs "measurement"), angle 0.163 deg, median width 2.40 mA, pooled z rms 0.66 over 90 bonds, none |z| > 2; "measurement" + new stop 2.926 mA (shipped 2.934: the weighted stop alone moves pyrimidine 5.17 -> 5.05, aziridine 0.71 -> 0.74, nothing else), z rms 0.51. Quantum calls 782 -> 806 (+23 gradients, +1 Hessian); seconds 16016 -> 17228 (+7.6%, the "total" half ran under heavier contention) or 17124 -> 17228 against the shipped round (+0.6%).
- N6: the rule held on all three counts; correlated_floor defaults to "total" (MolecularOptimizer and SpectralEngine); README paragraph; D-297.

## Observations
- The planned estimator was refuted offline in minutes (L-20, L-17): what the data cannot see, the data cannot estimate.
- T-152 read a stop-rule artefact as physics (bistability); instrumenting the termination reason (N2) found it in one run. A stop rule must watch the objective the weights define (L-P55).
- Holding 9 of 12 harness jobs once the engine build was near saved ~3 CPU-hours; the 3 that ran served as the engine-equivalence check (L-22).
- The verifier found a real crash (singular covariance) and 9 surviving mutants; all closed (L-21).
- The decision rule was written before results arrived (L-24).

## Pending question
- Q-245 (asked 15:51 UTC, deadline 16:07 UTC, wake-up trig_01Y8KGodYHcczN9dMJWv7vvS): what's next after T-155? 1 (Recommended) B1(a) out-of-sample check of D-297 at B3LYP (cached minima first) and second-tier molecules, measure only; 2 B1(b) put the stall guard and Hessian schedule on the weighted residual too (small, consistency); 3 B3(d) cache the MP2 minimum so MP2 tilt targets stop recomputing it each run; 4 done for now.

## Handoff

## Standing context
- Previous task: T-153 done (D-293): correlated data weighting is the default; 13 held out at HF/6-31G 3.19 -> 2.92 mA bond RMS, widths 7.19 -> 6.69 mA, pooled z rms 0.51.
- User's standing preferences: learnings.md "Stated preferences" (workflow) and D-295 (project: joint QM + spectra method, not an ME engine; no tuning on the validation set; general accuracy).
- Decision page: https://claude.ai/artifact/144eMMauzGEeS3WLmW51Db at v68; its open items are on the page itself (backlog B6 lists them as of v68: 19, 22, 23, 24, 26 A).
- Environment: venv /tmp/claude-0/s/640900173570/scratchpad/venv (pyscf, numpy 2.5.x; no xdist). Suite: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider -m "not network and not orca and not slow"` (2251 passed, 14 skipped at 8010796). At most 4 quantum runs at once (L-P50). output/ caches are untracked: symlink them into measurement worktrees (L-P51).
- Measurement harnesses (scratchpad): t147/out (13 held-out baseline JSONs), t151 (correlated-weighting arms; qgls*.py patch the engine and must not be run at HEAD, which whitens itself), t153 (engine equivalence, compare.py), t148 (MP2 targets).

