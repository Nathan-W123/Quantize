# Current task
Task: T-157
Status: done
Request: (Q-247 auto-pick, D-300) measure only: why "total" helps at HF on the 13 but hurts at B3LYP and out of sample; can the non-shared correction error be estimated without a reference

## Brief
- No engine change. Reuse the 26 T-155/T-156 run pairs (logs and results in scratchpad t155); scripts in scratchpad t157 (prior.py, spread.py, calib.py).

## Graph
- N1 · measure · prior-target vs fit errors per run (prior.py) · done · handoff: compensation refuted
- N2 · measure · runtime proxies for the non-shared correction error (spread.py, calib.py) · after: N1 · done · handoff: isotopologue spread of the applied corrections tracks it
- N3 · records, wrap-up, Q-248 · after: N2 · done

## Progress
- Compensation for the HF prior: refuted. Prior-target bond RMS (minimum + offsets) 29 mA mean at HF, 16 at B3LYP; every fit lands at 0.1-10 mA whatever the prior; corr(prior RMS, gain of "total") 0.00 at HF (17 runs). What predicts the gain is how badly "measurement" fits (corr +0.88): the rings (thiazole 8.08 -> 2.07, thiophene 9.84 -> 1.93, pyrimidine 4.49 -> 1.08, pyridine 2.69 -> 0.96, acrolein 1.81 -> 0.54).
- The HF-vs-B3LYP contrast was a molecule-set contrast: B3LYP had no rings. On the nine small molecules run at both levels, "total" also loses at HF (1.24 -> 1.32 mA) and at B3LYP (0.87 -> 1.22).
- Non-shared correction error, 78 groups (molecule x level x component, from the rovib tables and the references): err_sd = sd across isotopologues of (applied minus reference-implied correction). Runtime proxy, sd across isotopologues of the applied corrections: log-log corr 0.90 (the current sqrt(1-rho) s: 0.87); err_sd / proxy median 0.19, 95% 1.15, max 3.85 (HF ozone A, HF SO2 A).
- Modelled vs realised non-shared sd (ratio, 1 = honest; calib.py): "measurement" median 0.07 (rings 0.05: its floor, counted as independent noise, is ~20x the realised difference error there, so the ring fits waste the isotopologue differences); "total" median 0.42, but 9 small-molecule groups > 1.5, max 4.8 (ozone, water, SO2 A); proxy at c = 1 (fixed a priori: the harmonic isotope dependence uncertain by its own size), independent part = c * that spread: median 0.17, max 1.57, 2 groups > 1.5 (B3LYP ozone A, B). The proxy is looser than "total" on rings (median 0.14 vs 0.39), so it would give back part of the ring gain.

## Observations
- The level comparison hid a molecule-set confound: B3LYP was run only where minima were cached (small molecules). Check that two arms differ only in the factor being compared before reading the difference as that factor (L-P56).
- Everything here came from existing logs: no quantum calls, ~10 min.

## Pending question
- Q-248 (asked 17:47 UTC, deadline 18:03 UTC, wake-up trig_01GprmvsV3MexNNoCvA7r8yn): what next? 1 (Recommended) build an opt-in placement with the independent part = isotopologue spread of the applied corrections (c = 1 fixed a priori), test against "measurement" on the 26 runs with a rule committed first, no default change; 2 rings at B3LYP (uncached minima, hours each) to see whether the ring gain carries; 3 stall guard and Hessian schedule on the weighted residual; 4 Done for now. Recommended: 1.

## Handoff

## Standing context
- Previous task: T-156 done (D-299): the floor on the total failed out of sample at HF and B3LYP; default back to "measurement", "total" opt-in; weighted plateau stop kept. Harness and results: scratchpad t155 (qeng3/4/5.py, out3, out4, sum3/4.py, oz2.py).
- User's standing preferences: learnings.md "Stated preferences" (workflow) and D-295 (project: joint QM + spectra method, not an ME engine; no tuning on the validation set; general accuracy).
- Decision page: https://claude.ai/artifact/144eMMauzGEeS3WLmW51Db at v68; its open items are on the page itself (backlog B6 lists them as of v68: 19, 22, 23, 24, 26 A).
- Environment: venv /tmp/claude-0/s/640900173570/scratchpad/venv (pyscf, numpy 2.5.x; no xdist). Suite: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider -m "not network and not orca and not slow"` (2251 passed, 14 skipped at 8010796). At most 4 quantum runs at once (L-P50). output/ caches are untracked: symlink them into measurement worktrees (L-P51).
- Measurement harnesses (scratchpad): t147/out (13 held-out baseline JSONs), t151 (correlated-weighting arms; qgls*.py patch the engine and must not be run at HEAD, which whitens itself), t153 (engine equivalence, compare.py), t148 (MP2 targets).

