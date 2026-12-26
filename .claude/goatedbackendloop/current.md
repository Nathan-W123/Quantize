# Current task
Task: T-185
Status: done
Request: Q-277 option 1 (auto-picked, D-383): whose error is the deuterated-row trend, ours or the reference fits' own; no quantum calls; diagnosis only; rule before results.
## Brief
- Split each row's miss e into our correction's difference from the reference's (c) and the rest (rho), on the four entries with per-row source corrections (acrolein, aziridine, formic acid, maleic anhydride); project each onto the geometry Jacobian after removing the shared s_corr direction; read W1-W4 by D-384.
## Graph
- N1 · build · t185/whose.py per D-384 · after: none · done · handoff: all 111 rows matched; W1, W2, W3 fail; W4 not computed (benzene's inertial-defect rows keyed differently)
- N2 · verify · check that the parts are what they claim · after: N1 · done · handoff: obs - delta != source B0 (acrolein A -1.547 MHz): the engine's default built-in BOB term; rho also held the source's electronic term
- N3 · build · t185/extra2.py four-part split (asserted to sum to e) in bond units · after: N2 · done · handoff: acrolein 0.36 mA = ours 0.27, their residual 0.28, their electronic 0.14, our BOB 0.05; formic 1.03 = 0.69, 0.83, 0.42, 0.03 -> D-385; B12
## Progress
- 20:25 Q-277 auto-picked (D-383); 20:27 D-384 committed (430cd0f) before any number.
- By 20:32 (date -u): verdict as ruled, extra split, D-385, B12 recorded; B8 folded into B10.
## Observations
- D-384's split took e from the harness and c from the vibrational delta, so two terms (our default BOB, their electronic term) landed in rho unseen; comparing obs - delta with the source's printed B0 found it. L-22 outcome (+).
- The pre-registered verdict was read as written even though the extra split changes its story; the extra is labelled as after the verdict. L-24 outcome (+).
- I wrote "the D entry never applies" into B12 before checking; checked (benchmark element lists hold no D) and narrowed. L-18 outcome (+, caught before commit).
## Pending question
- Q-278 (asked 20:34 UTC; deadline 20:49 UTC; wake-up trig_01GWFBbX4573eWjfFDrtN4uw). Next: 1 measure the 19 with the built-in BOB placeholder off vs on (measurement only, cost checked first, no default change) (Recommended); 2 fix B4(b), a linear start with a held table crashes; 3 add a worker timeout, B11(d); 4 done for now.
## Handoff
