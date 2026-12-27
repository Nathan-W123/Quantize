# Current task
Task: T-200
Status: done
Request: Q-292 option 1 (auto-picked, D-418): B4(k): a refit started down a torsion stops partway at the "rank-N spectral floor".
## Brief
- Success: a refit that starts on a torsional slope (eclipsed ethane, CH3OH, cis/trans-planar H2O2 after T-198's step-off) reaches the staggered/gauche minimum, or the stop says why it cannot; answers that already end at a minimum bit-identical; regression test; verifier with mutation tests; no default change.
## Graph
- N1 · plan · reproduce; find which test stops the fit on a slope · after: none · done · handoff: not a stopping test: the refit's coordinate set has no torsion. Multistart resolves ic_use_dihedrals "auto" once at the start, counting only directions its point group allows; eclipsed ethane (D3h) needs none, and the refit off the saddle (D3) kept bonds+angles (rank 17 of 18), steps 1e-16 A, "spectral floor"
- N2 · build · decide dihedrals again at the stepped-off geometry (quantize run and uncertainty); tests · after: N1 · done · handoff: dbb57dd; 17 step-off cases rerun (no-chain ones identical; every torsion one gets dihedrals); quantize uncertainty on ethane exits 0 (was 3); water BALANCED uncertainty bit-identical; 15/15 mutants caught; 2127 related tests pass
- N3 · verify · independent verifier · after: N2 · done · handoff: no defect; bit-identical everywhere it should be; H2O2 cis 67 deg is a true second basin; CH3OH non-settling is the corrections jumping between Hessians (existing); 21/22 mutants killed, 1 equivalent; nit: as_built rewrote a non-auto setting (fixed)
## Progress
- 13:36 Q-292 auto-picked (D-418).
- ~14:00 fix in the working tree: ethane -> staggered (60/60/180, objective -7.1 vs -0.6); H2O2 trans -> gauche 125.7 deg (truth 125.0, 147 -> 2.8 mA); no-chain step-offs (NH3, H2CO, BF3) bit-identical.
- 14:07 dbb57dd pushed; verifier launched.
- 14:53 verifier: no defect; as_built nit fixed; D-419.
## Observations
- B4(k)'s "stops on a slope" was a missing coordinate, not a convergence test: the iteration log's "[B-matrix] rank=17 of 24 DOF" line showed it at once.
- H2O2 from cis reaches a local minimum at 67 deg (settled, +0.66, full rank) 227 mA from the data geometry; from trans it reaches the truth.
- CH3OH eclipsed: the refit's 3 Hessian-refresh passes do not settle (last 0.065 A), so its answer's curvature reads None.
## Pending question
- Q-293 (what's next after T-200): 1 (Recommended) B4(o) corrections that jump between Hessians near a torsion; 2 B4(m) a downward kink at a quantum minimum (needs a size cutoff: the user's call); 3 B11(d) a timeout for Hessian workers; 4 Done for now. Deadline 15:09 UTC, wake-up trig_01QQjKHCDD7mkFAxnrexZ6G4.
## Handoff
