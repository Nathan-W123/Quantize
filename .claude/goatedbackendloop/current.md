# Current task
Task: T-180
Status: done
Request: (Q-273 auto-pick, D-371) which part of the best setup moves each out-of-sample molecule

## Brief
- Outcome: know whether benzene's regression and the gains on hydrazoic acid and maleic anhydride come from the same part (rho 1, HF level estimate, computed g).
- Approach: three one-part-off fits per molecule (D-372), seeded caches, two lanes at 2 threads.
- Tradeoff: the three become diagnostic molecules (D-371).
- Success: D-372 applied as written.

## Graph
- N1 · plan · rule D-372 · after: none · done
- N2 · build · nine one-part-off fits (t180/lane.sh) · after: N1 · done · handoff: out/b3lyp_<k>_e6_<mode>_<v>.json
- N3 · verify · score by D-372 (t180/score.py) · after: N2 · done · handoff: a trade (D-373)
- N4 · plan · records, wrap-up, next question · after: N3 · done

## Progress
- 22:33 UTC two lanes started (t180/lane.sh, 2 threads each, HN3 first, then benzene, maleic anhydride); scorer t180/score.py written.
- 22:30 HN3 all three done: no-HF 3.682, no-rho 2.120, no-g 1.954 mA (best 1.960, default 3.684).
- 01:30 benzene hfgb and rho1gb still running (3 h, 120 cached Hessians each, ~3.5 min per Hessian; benzene's default fit took 4.1 h); four fits queued after them.
- 02:26 container restart killed both benzene fits; claims moved to t180/stale/, two lanes restarted with the six remaining jobs; the coordinate-keyed cache replayed 142 Hessians in under 5 min, new ones from 02:31.
- 02:35 benzene no-HF (rho1gb) 0.363 mA (best 0.633, default 0.367): removing the HF estimate recovers benzene. Running: benzene hfgb, hfrho1; then maleic anhydride's three.
- 06:30 benzene no-rho (hfgb) 0.459 mA, 14606 s: also under 0.500, so removing either HF or rho 1 recovers benzene (the two act together). Running: benzene hfrho1, maleic hfgb.
- 06:40 benzene no-g (hfrho1) 0.641 mA: g has no effect. Benzene complete. Running: maleic hfgb, rho1gb; then maleic hfrho1.
- 09:25 maleic no-rho (hfgb) 1.058 mA (best 0.713, default 1.107): loses 0.345 of G = 0.394, over G/2, so rho 1 carries maleic's gain. Running: maleic rho1gb, hfrho1.
- 09:25 maleic no-HF (rho1gb) 1.099 mA: loses 0.386 of G, so HF also carries maleic's gain (both finished the same minute; the waiter caught one). Last: maleic hfrho1, one lane, 2 threads.
- 12:20 maleic no-g (hfrho1) 0.752 mA; scored: a trade (D-373).

## Observations
- Two fits finished in the same minute; a waiter armed after one had landed counted the other as already seen. Wait on named jobs, not on a count taken at arm time.
- The rule did not list the case of two parts passing at once; it happened on two of three molecules.
- A container restart kills setsid lanes too; the coordinate-keyed cache made the restart cost about 5 minutes instead of 4 hours.

## Pending question
- Q-274 (what's next, asked 12:23 UTC, deadline 12:39 UTC, wake-up trig_01NYKnEkxuN2W2vvFkuRhfV4): 1 (Recommended) speed: profile a benzene fit, land result-identical speedups (parallel starts, Hessian reuse), verified bit-identical on two molecules; 2 start-geometry fix (B4a): saddle starts nudged along the negative-curvature mode; 3 default decision (user's call, never auto-picked): best setup as opt-in preset or default; 4 done for now. Auto-pick: 1.

## Handoff
