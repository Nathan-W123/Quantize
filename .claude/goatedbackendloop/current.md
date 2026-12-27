# Current task
Task: T-202
Status: building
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
- N3 · verify · independent check of the analysis (equivalence, arm definitions, rule application) · after: N2 · running
## Progress
- 16:38 Q-294 auto-picked (D-422).
- 16:43 spy rerun of water matches the stored run exactly.
- 16:57 n=21 as written: R0 pass (0.0 MHz); R1 AFFECTED on the 0.01 MHz clause (8 molecules 0.017-0.14 MHz; all <= 0.0012 sigma); R2 material (acrolein 1.36 sigma, D5 A 153 MHz, lowest mode 125 vs 108 cm-1; ketene 0.125, formic acid 0.119; the other 18 < 0.06); R3 no consistent direction (12 of 21). Extra M2b (the answer's own Hessian; the later Hessians are step-off explorations): same picture (1 >= 1 sigma, 3 >= 0.1, 12 of 21).
## Observations
- "Last quantum point" in the rule assumed the last Hessian is at the answer; in these runs later ones are step-off explorations up to 44 mA away. Same verdicts either way, but a point definition should be checked against a capture before it is fixed.
## Pending question
## Handoff
