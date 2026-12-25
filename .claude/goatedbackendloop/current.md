# Current task
Task: T-170
Status: done
Request: (Q-261 auto-pick, D-331) diagnose T-169's tail rows from existing logs; no quantum calls, no engine change

## Brief
- Outcome: what the rows that both levels miss have in common, sized well enough to choose the next fix.
- Approach: scratchpad t169/tails.py, planar.py and follow-ups on the T-165 replay budgets, the HF/B3LYP correction tables and the reference structures.
- Tradeoff: none (reading only).
- Success: the tail is attributed to a named cause with a size, or the candidates are narrowed with evidence.

## Graph
- N1 · verify · tail composition (molecule, constant, isotopologue) · after: none · done: 59 of 822 rows |z| > 4; 53 are C constants (C z rms 3.30, A 1.43, B 0.82); 39 deuterated; deuterated rows err one way, the rest the other
- N2 · verify · planarity test (does the planar mismatch of the corrected constants size the C error?) · after: N1 · done: r -0.99 but 10x too small: the C errors are geometry-like (planar-consistent), so they come with matching A and B errors
- N3 · verify · geometry-like test: how much of the non-shared error one X-H bond-length change explains, and the reference sources · after: N2 · done: >= 99% of every molecule's error is geometry-like; X-H not specific (heavy-atom control as good); HF difference geometry-like but 2-5x small in the tail molecules; references are r_e^SE from their own corrections, so whose error it is stays open (D-332)
- N4 · plan · records, wrap-up, next question · after: N3 · done

## Progress

## Observations
- I named X-H bonds as the cause before running a control direction; the control (heavy-atom stretch) explained as much, and I withdrew it in the next message. Run the control in the same step as the test.

## Pending question
- Q-262 (asked 02:06 UTC, deadline 02:22, wake-up trig_01XeNzbvLmbRfbLqk3JdSxdM): what next? 1 (Recommended) third-level check, measurement only: corrections for formaldehyde, thioformaldehyde and formic acid at B3LYP with a larger basis (about 1-1.5 h of compute), to see whether a better level moves toward the reference (the miss is our basis) or not (the functional, or the reference). 2 keep T-168's weights and report widths from a fuller error model - the user's call. 3 adopt T-168 as an opt-in HF mode with its known tail - a trade and a relaxed bar, the user's call. 4 Done for now.

## Handoff
