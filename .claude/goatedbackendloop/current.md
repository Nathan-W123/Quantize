# Current task
Task: T-202
Status: done
Request: Q-294 option 1 (auto-picked, D-422): how much does the rotation leak change the corrections at the benchmark molecules' answers? Evidence for B13(a); no default change.
## Brief
- Arms, per molecule (22: the 19 + 3 of t165 arm A, B3LYP/6-31G(d), engine wt163/wt179), each rebuilt with the current build_correction_table_from_hessian on the recorded Hessian and geometry, harmonic + Coriolis only (the cubic is not recomputed: its displacements follow the modes, so a second arm needs new Hessians):
  - code: the engine's projector (each isotopologue's own masses).
  - leak-free: harmonic_alpha._project_rigid_mw with unit masses (one projector for every isotopologue; equals the code's on a gradient-free Hessian).
- Points: M1 the correction level's minimum (the default held table); M2 the best start's last quantum point (what corrections that follow the fit would use). Yardstick: the engine's own held table's sigma per entry.
- Capture: t202/spy.py reruns each stored arm from its call cache (water: identical coordinates, every call a hit, 2 s).
## Reading rule (fixed before any result; applied as written)
- R0 equivalence (L-22): for 2 molecules (water, formaldehyde) the code arm with the recorded call's cubic (cache hits) reproduces the engine's recorded held table to 1e-9 MHz; else stop and fix the harness.
- R1 default path: "unaffected" if at M1 max |delta alpha| <= 0.01 MHz and <= 0.01 sigma in all 22; otherwise list the molecules over.
- R2 follow-the-fit path: "material" if at M2 max |delta alpha| >= 1 sigma in at least 1 molecule or >= 0.1 sigma in at least 8; "negligible" if < 0.1 sigma in all 22; otherwise "small".
- R3 direction: the leak-free arm at M2 is "closer to the minimum's table" if its rms distance to the M1 code table (harmonic part) is lower than the code arm's in >= 16 of 22; "further" if in <= 6; otherwise "no consistent direction".
- Extra readings (lowest-mode shifts, |g| at each point) are labelled extra and do not change R1-R3.
## Graph
- N1 · plan · arms, points, rule · after: none · done · handoff: above
- N2 · build · capture 22 runs; analysis script · after: N1 · done (21; furan rerunning) · handoff: t202/spy.py, one.sh, analyse.py, result.json; 21 reruns identical to the stored runs (coords, every call a hit); furan left the cache (threaded B3LYP not bit-reproducible) and is recomputing
- N3 · verify · independent check of the analysis (equivalence, arm definitions, rule application) · after: N2 · done · handoff: all checks pass except two defects: M2 from the wrong start in 8 of 21 (ids reused across starts) and a factor-2 yardstick (sigma is alpha/2's); both confirmed and corrected; verdicts as written unchanged; R2 in consistent units: small
## Progress
- 16:38 Q-294 auto-picked (D-422).
- 16:43 spy rerun of water matches the stored run exactly.
- 16:57 n=21 as written: R0 pass (0.0 MHz); R1 AFFECTED on the 0.01 MHz clause (8 molecules 0.017-0.14 MHz; all <= 0.0012 sigma); R2 material (acrolein 1.36 sigma, D5 A 153 MHz, lowest mode 125 vs 108 cm-1; ketene 0.125, formic acid 0.119; the other 18 < 0.06); R3 no consistent direction (12 of 21). Extra M2b (the answer's own Hessian; the later Hessians are step-off explorations): same picture (1 >= 1 sigma, 3 >= 0.1, 12 of 21).
## Observations
- "Last quantum point": I first read the far-off later Hessians as step-off explorations; the verifier showed they are other starts' answers, which my grouping by object id had merged (Python reuses ids). Same verdicts once corrected.
- The yardstick slip (alpha vs the correction's sigma) would have shown in one look at the run log's delta and sigma_eff (L-22).
- 17:12 verifier report: two defects confirmed and corrected (t202/analyse.py; first version kept as analyse_v1.py).
- 17:13 furan interrupted: its rerun left the cache before its first table (16 new B3LYP calls in 29 min); not measured, n = 21. D-423.
## Pending question
- Q-295 · what next? 1 (Recommended) B13(b) why each refresh pass stops about 1 deg on through a torsion's inflection (no default change); 2 B11(d) a Hessian-worker timeout; 3 done for now · deadline 17:30 UTC · wake-up trig_01AidTHvw8x75UWYCPp8av9Z
## Handoff
