# Current task
Task: T-199
Status: building
Request: Q-291 option 1 (auto-picked, D-416): B4(j): a saddle the data make at a quantum minimum is missed (H2CO fitted to data from a 35 deg pyramid, planar start).
## Brief
- Success: answer_saddle reads the fit's objective along every internal mode of the held quantum Hessian (a smoothness check rejects kinks: symmetric tops' sorted constants); H2CO 35 deg from planar steps off to the Cs minimum (one start) or is reported (several starts); T-198's cases keep their outcomes; ordinary runs bit-identical apart from answer_saddle; no side effects on caches; regression test; verifier with mutation tests; no default change.
## Graph
- N1 · build · reproduce H2CO 35 deg; implement; test · after: none · done · handoff: 6ec1005; H2CO 35 deg steps off to Cs (-52.8, freq_rms 48327 -> 15721); kink filter skips the NH3 pyramid's E modes; ordinary runs bit-identical; 2077 related tests pass; 12/12 mutants caught
- N2 · verify · independent verifier · after: N1 · running
## Progress
- 11:16 Q-291 auto-picked (D-416).
- 11:34 6ec1005 pushed: all-mode objective reading; messages say "along a mode of the quantum Hessian". Verifier launched.
## Observations
- The NH3 pyramid's degenerate E modes read 3.7 at 1e-3 A, 2.0 at 2e-3 and 36 at 1e-4 (a kink, 1/h): the 5% two-step check skips them; the smooth A1 modes agree to 5 digits.
- Two mutants (read at 2h; no absolute floor) survived the first test set: a quartic-term test and a flat-mode test closed them.
## Pending question
## Handoff
