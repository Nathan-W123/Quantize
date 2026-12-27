# Current task
Task: T-197
Status: done
Request: Q-289 option 1 (auto-picked, D-412): B4(g): quantize uncertainty's single-fit paths miss T-195 (a 1-start fit never regains A) and T-196 (multistart=False fits start 1 on a saddle).
## Brief
- Success: 1-start uncertainty from a near-linear water start reaches the bent answer; multistart=False from planar NH3 (HF/6-31G corrections) fits from the pyramid; multistart runs and bent starts bit-identical; regression tests; verifier with mutation tests; no default change.
## Graph
- N1 · build · fix + test · after: none · done · handoff: run_from_config.refit_with_regained_components (cli.py calls it after opt.run(); bundle components_regained; failed refit keeps the fit + warning); _ConfigRebuild (picklable) on the optimizer; multistart=False seeds from seeded_start k>1. CLI uncertainty FAST_DEBUG from 178 deg: 105.0158 -> 105.0921 (bent answer), angle width 1.67 -> 1.27 deg; BALANCED default/178 and FAST_DEBUG default bit-identical. Caught by my own suite: a closure did not pickle (bootstrap workers) -> class + test. 11 mutants caught (1 rewritten, was equivalent). 1990 related tests pass
- N2 · verify · independent verifier · after: N1 · done · handoff: criteria met except exactly linear 1-start (stays 180 deg, predates, nothing dropped -> B4(h)); 6 surviving mutants -> 4 tests added, all caught; seeding message corrected; refit error in the bundle; 1992 related tests pass
## Progress
- 06:44 Q-289 auto-picked (D-412). Fixed, tested (60d1a8f). Verifier: works; test gaps closed, message corrected (D-413).
## Observations
- The broad related suite (90 files) caught a defect the targeted tests missed: the bootstrap pickles the optimizer. Run it before the verifier, not only after.
## Pending question
- Q-290 (asked 07:57 UTC, deadline 08:13 UTC, wake-up trig_01AAxgn55Hdd62GnxZHKGPUz): what's next? 1 (Recommended) B4(i) an answer on a saddle: check the curvature where the fit ends, warn in the summary and bundle; with a one-start preset step off downhill once and refit; verifier; 2 B4(h) make the linear-A drop independent of rounding; 3 worker timeout B11(d), opt-in, off by default; 4 done for now. Recommended: 1.
## Handoff
