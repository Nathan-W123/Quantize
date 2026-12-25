# Current task
Task: T-178
Status: building
Request: (Q-271 auto-pick, D-365) out-of-sample check of the current best setup against the engine default

## Brief
- Outcome: know whether today's gains hold on molecules not used to choose them.
- Approach: benzene and maleic anhydride (already transcribed), pyridazine if openly readable; B3LYP default and best fits; HF estimate from existing HF logs; B3LYP g.
- Tradeoff: fresh B3LYP runs take hours (pyridine took 5.5 h); a test of two or three molecules is thin.
- Success: D-366 O.

## Graph
- N1 · plan · rule D-366 · after: none · done
- N2 · build · B3LYP default runs, benzene and maleic anhydride · after: N1 · running
- N3 · explore · pyridazine data · after: N1 · dropped · handoff: D-226 (before this test) found its recommended r_e^SE fails the bar all 19 pass; two molecules decide
- N4 · build · HF estimate, g tensors, best fits (t178/chain.sh, waits on N2) · after: N2 · running
- N5 · verify · score by D-366 · after: N4 · pending
- N6 · plan · records, wrap-up, next question · after: N5 · pending

## Progress
- 14:24 UTC default runs started (2 threads each; pyridine's took 5.5 h single-thread); chains queued; scorer t178/score.py written.

## Observations

## Pending question

## Handoff
