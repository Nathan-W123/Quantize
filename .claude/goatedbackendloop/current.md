# Current task
Task: T-199
Status: done
Request: Q-291 option 1 (auto-picked, D-416): B4(j): a saddle the data make at a quantum minimum is missed (H2CO fitted to data from a 35 deg pyramid, planar start).
## Brief
- Success: answer_saddle reads the fit's objective along every internal mode of the held quantum Hessian (a smoothness check rejects kinks: symmetric tops' sorted constants); H2CO 35 deg from planar steps off to the Cs minimum (one start) or is reported (several starts); T-198's cases keep their outcomes; ordinary runs bit-identical apart from answer_saddle; no side effects on caches; regression test; verifier with mutation tests; no default change.
## Graph
- N1 · build · reproduce H2CO 35 deg; implement; test · after: none · done · handoff: 6ec1005; H2CO 35 deg steps off to Cs (-52.8, freq_rms 48327 -> 15721); kink filter skips the NH3 pyramid's E modes; ordinary runs bit-identical; 2077 related tests pass; 12/12 mutants caught
- N2 · verify · independent verifier · after: N1 · done · handoff: caught H2CO, BF3 20 deg, HCOOH torsion; no minimum flagged; bit-identical at minima; one regression: the kink filter hid ClF3's e' saddle (D3h); 9 survivors of 40; gap: NH3 from a distorted pyramid (downward kink at a quantum minimum)
- N3 · build · read a kink where the quantum surface curves downward; tests for the survivors · after: N2 · done · handoff: 0fec2dd; ClF3 steps off again (8.93 MHz, uncertainty exit 0); only the ClF3 runs among the verifier's 166 have such a mode; 13 mutants caught; 2091 related tests pass. Not re-verified independently: a one-condition patch, its only effect checked on every verifier run
## Progress
- 11:16 Q-291 auto-picked (D-416).
- 11:34 6ec1005 pushed: all-mode objective reading; messages say "along a mode of the quantum Hessian". Verifier launched.
- 13:19 0fec2dd pushed: the ClF3 regression fixed; D-417.
## Observations
- The NH3 pyramid's degenerate E modes read 3.7 at 1e-3 A, 2.0 at 2e-3 and 36 at 1e-4 (a kink, 1/h): the 5% two-step check skips them; the smooth A1 modes agree to 5 digits.
- Two mutants (read at 2h; no absolute floor) survived the first test set: a quartic-term test and a flat-mode test closed them.
- The verifier built a symmetric-top true saddle (ClF3 D3h) my brief's "check the kink filter on symmetric tops" never covered: I had checked only that minima stay minima.
## Pending question
- Q-292 (what's next after T-199): 1 (Recommended) B4(k) torsion refits that stop partway at the rank-N spectral floor; 2 B4(m) a downward kink at a quantum minimum (NH3 from a distorted pyramid; needs a depth threshold); 3 B11(d) a timeout for Hessian workers; 4 Done for now. Deadline 13:36 UTC, wake-up trig_01CiNxQjYRnfaVxkJpxQ2jFE.
## Handoff
