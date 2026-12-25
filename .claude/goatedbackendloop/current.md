# Current task
Task: T-178
Status: done
Request: (Q-271 auto-pick, D-365) out-of-sample check of the current best setup against the engine default

## Brief
- Outcome: know whether today's gains hold on molecules not used to choose them.
- Approach: benzene and maleic anhydride (already transcribed), pyridazine if openly readable; B3LYP default and best fits; HF estimate from existing HF logs; B3LYP g.
- Tradeoff: fresh B3LYP runs take hours (pyridine took 5.5 h); a test of two or three molecules is thin.
- Success: D-366 O.

## Graph
- N1 · plan · rule D-366 · after: none · done
- N2 · build · B3LYP default runs, benzene and maleic anhydride · after: N1 · done · handoff: benzene 0.367 mA (249 min), maleic anhydride 1.107 mA (171 min)
- N3 · explore · pyridazine data · after: N1 · dropped · handoff: D-226 (before this test) found its recommended r_e^SE fails the bar all 19 pass; two molecules decide
- N4 · build · HF estimate, g tensors, best fits (t178/chain.sh, waits on N2) · after: N2 · done · handoff: all rc 0; benzene 0.633, maleic anhydride 0.713
- N5 · verify · score by D-366 · after: N4 · done · handoff: O holds (D-367): mean 0.737 -> 0.673, 1/2 better, z rms 1.33
- N6 · plan · records, wrap-up, next question · after: N5 · done

## Progress
- 14:24 UTC default runs started (2 threads each; pyridine's took 5.5 h single-thread); chains queued; scorer t178/score.py written.

- 20:22 UTC all fits done; D-366 scorer: O HOLDS (D-367), narrowly.

## Observations
- The "all but at most one better" clause could not fail at n=2 (passed on 1 of 2); added to L-24's adjustment.
- Benzene: the best setup tightened C-H's sd 2.7 -> 0.16 mA while the error flipped to -0.29 (z 1.8): narrower, not truer, there.

## Pending question
- Q-272 (asked 20:23 UTC, deadline 20:38 UTC, wake-up trig_01VLZPDgo6hz1iHGCV9RPfmA): what's next?
  1. (Recommended) T-179: two or three more held-out molecules (B5 list; open data, 0-error re-read, rule first, measurement only)
  2. Trace benzene's regression: which of rho 1 / HF estimate / computed g moves its C-C and C-H (three ~13-min runs; diagnosis only)
  3. Make the best setup the default (user's call: a default change, an HF run per fit, touches D-29)
  4. Done for now

## Handoff
