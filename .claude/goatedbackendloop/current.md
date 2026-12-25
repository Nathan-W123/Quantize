# Current task
Task: T-179
Status: done
Request: (Q-272 auto-pick, D-368) more out-of-sample molecules for the best setup

## Brief
- Outcome: a less thin answer to "do the best setup's gains hold on molecules not used to choose it?".
- Approach: one search agent lists candidates meeting D-226's bar (open sources only); a transcription agent per passing candidate (up to three) writes a dev/validation_molecules entry in a worktree; a separate re-read agent checks every number; then HF + B3LYP default runs and the best fit, scored by D-369 O2.
- Tradeoff: B3LYP runs take 3-4 h per molecule at 2 threads; earlier searches (D-226, D-239, D-246) found few candidates.
- Success: D-369 O2 applied as written.

## Graph
- N1 · plan · rule D-369 · after: none · done
- N2 · explore · search for candidates (agent, open sources) · after: N1 · done · handoff: one passes, HN3 (Owen 2022, CCSD(T)/cc-pCV5Z incl. electron-mass terms, 0.28 mA at 1-sigma; 14 species, sigmas from Amberger's 2015 dissertation); 1H-1,2,3-triazole fails (one species not open); MgCCH/CaCCH linear (B0 only); the rest fail on method, sigma or access
- N3 · build · transcribe HN3 (agent, worktree) · after: N2 · done · handoff: de13334 on worktree-agent-a35c708ab7494968d; 14 species, determinable constants (Owen thesis Table 2.6) with Amberger's S-fit sigmas; tests 124 pass (all dev/tests 2375); flags: B, C 0.43-0.81 MHz above S-reduced (DJK terms), Table 2.6's electron-mass row printed with the sign Eq. 2.S1 reverses
- N4 · verify · separate re-read, 0 wrong values · after: N3 · done · handoff: WRONG VALUES: 0 (own parses, page images, own isotope-shift site test, own refit of 42 moments reproduces Table III); both choices upheld
- N5 · build · HF + B3LYP default runs, g, level estimate, best fits · after: N4 · done · handoff: all rc 0; HF 8.50, B3LYP default 3.684, best 1.960 mA
- N6 · verify · score by D-369 · after: N5 · done · handoff: O2 HOLDS (D-370): pooled 1.720 -> 1.102, 2/3 better, z rms 1.27
- N7 · plan · records, wrap-up, next question · after: N6 · done

## Progress
- 20:45 UTC rule committed; search started.
- 21:10 UTC search done (one molecule, HN3); P = benzene, maleic anhydride, HN3, so O2(b) needs 2 of 3. Transcription started; t179/chain2.sh written (HF + B3LYP meas, g, level estimate, best fit).
- 21:58 UTC transcription done; re-read started; wt179 = 3ddb351 (wt163's engine) + the entry patch; t179/score.py (D-369 O2) written.
- 22:05 UTC re-read 0 wrong; entry merged (6c8fc3e, 20cee4f); chain2.sh hydrazoic_acid started on wt179 (HF 1 thread, B3LYP 2).
- 22:09 UTC chain done; scored: O2 HOLDS (D-370).

## Observations
- The best setup helps where B3LYP is poor (HN3's azide, maleic anhydride) and hurts where the default is already good (benzene): worth tracing before any default decision.
- The re-read agent independently confirmed two subtle source issues the transcriber raised (determinable constants; Table 2.6's sign) by refitting: two agents with no shared scripts agreed.
- The open-literature pool of CCSD(T)-level r_e^SE molecules outside the set is nearly exhausted: one of ~35 checked passed.

## Pending question
- Q-273 (asked 22:11 UTC, deadline 22:26 UTC, wake-up trig_01HHdpRVbJAwUgmdxnjpP5UM): what's next?
  1. (Recommended) T-180: trace which part (rho 1 / HF estimate / computed g) moves each out-of-sample molecule, benzene first (one-part-off fits; diagnosis only; spends the three as diagnostics)
  2. Make the best setup the default (user's call: default change, an extra HF run per fit, touches D-29)
  3. Supply 1H-1,2,3-triazole's missing species (Begtrup 1988 or the AIP supplement) so it can join the held-out set (the user's action)
  4. Done for now

## Handoff
