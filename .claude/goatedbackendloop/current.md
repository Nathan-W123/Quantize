# Current task
Task: T-231
Status: done (verdict reported; pool nine and OOS three still running, D-468)
Request: Q-323 option 1 (auto-picked 15:34 UTC): measure the three BOB settings (default, false, zero_centred) under the engine's own default setup on the 19; measurement only.
## Brief
- Outcome: whether D-391's ordering (zero_centred best, z rms closest to 1) holds without the harness's best setup, i.e. under the engine's default weighting: the evidence the B12 default decision needs.
- Approach: harness t165/qeng16.py (= qeng15 + QCDIR shared per-molecule quantum cache + per-process temp names + records QBOBZC) in mode meas (correlated weighting, floor "measurement", rho 0.99 engine default, no electronic term, BALANCED, B3LYP/6-31G(d)), engine pinned at worktree wt231 = 66bfb74. Arms A (nothing), B (QNOBOB=1), C (QBOBZC=1). 2 lanes x OMP 2; held-out ten first, then pool nine, then the out-of-sample three.
- Success: rule D-467 committed before any result; control (water A twice) identical; engagement checks pass; verdict as ruled.
## Graph
- N1 · plan · rule D-467 + harness + lanes · after: none · done · handoff: D-467 committed 2402449 before any run; t165/qeng16.py; t231/lane.sh, jobs.txt (67); engine wt231 = 66bfb74; shared caches qcache/b3lyp_<k>_t231pool seeded from every stored b3lyp_<k>_e6_* cache
- N2 · build · control and runs · after: N1 · running · handoff: lanes launched 15:36 UTC (pids 19332, 19346); water control: max |d bond_err| 8.9e-10 mA, bars stay 0.005; water engagement checks pass
- N3 · verify · score by the rule; engagement checks · after: N2 · done · handoff: D-469: N, no measurable effect (held-out ten 1.8656 / 1.8624 / 1.8624 mA); engagement passed on all 11; A reproduces the stored meas fits to 1e-4 mA
## Progress
- 06:42 UTC: pool nine done (57 of 66); all 19 scored: 1.3940 / 1.3938 / 1.3938 mA, dC-A -0.0002, z rms 0.464; verdict N holds (D-469 updated, README, B12). Benzene and maleic anhydride running (1 h 09 min), HN3 queued.
- 05:05 UTC: Q-325 auto-picked option 1 (D-470): remaining runs continue; records consolidated (learnings 127 -> 114, lessons 86 -> 77, graph 224 -> 73 lines).
- 04:45 UTC: 30 of 30 held-out arms done; scored (D-469, verdict N); README BOB paragraph, docstring, B12, graph, lesson outcomes updated. Pool nine running (chlorofluoromethane, formaldehyde first).
- 19:27 UTC: Q-324 auto-picked option 1 (D-468): keep running; 2-hourly background waits.
- 21:23 UTC: 12 of 30 held-out arm outputs done. pyridine A/B/C 1.380 / 1.373 / 1.373; oxazole A/B/C 2.007 / 2.013 / 2.013 (C max|z| differs from B at the 7th digit, the first C that is not bit-equal to B). furan A and cyclopropanone A running.
- 23:20 UTC: 15 of 30. furan A 1.562; cyclopropanone A/B 1.755 / 1.751 (B in 6 min from the shared cache). furan B and C running.
- 01:16 UTC: 19 of 30. furan A/B/C 1.562 / 1.563 / 1.563; cyclopropanone C 1.751 (= B); triazole A 1.239. pyrimidine A and triazole B running.
- 03:12 UTC: 24 of 30. triazole A/B/C 1.239 / 1.230 / 1.230; pyrimidine A/B/C 1.423 / 1.425 / 1.425 (B in 1 min from the cache). thiazole A and thiophene A running.
- 19:10 UTC: done water x4, aziridine x3, acrolein x3, oxazole A (2.007, 65 min); pyridine A (2 h 19 min so far) and B running. Old-engine fresh fits at this setup (t155/t163/t165 out*): pyridine 19616 s, pyrimidine 9008, thiazole 8676, furan 7770, cyclopropanone 7061, oxazole 5861, acrolein 5752, triazole 5590: ~21 h per arm for the held-out ten; A and B both fresh (C replays B) -> ~20 h on 2 lanes, 4x D-467's 5 h. My 5 h came from T-187's cached replays, not fresh fits.
- 17:10 UTC: done water x4, aziridine A/B/C (1.282 / 1.290 / 1.290), acrolein A/B/C (1.913 / 1.908 / 1.908); pyridine A and oxazole A running.
- 16:40 UTC: aziridine A done in 32 min; B diverges from A at once (fresh Hessians, ~1.4 min each at OMP 2), so the shared cache saves little. Projection: held-out ten x 3 ~10-12 h on 2 lanes, past D-467's 5 h; by its cost clause the held-out ten give the verdict, the rest reported when done. 4 lanes x OMP 1 judged not worth a restart (~1.2x at best).
- 15:40 UTC: t231/score.py written (D-467 cases) before any held-out result; water rows only so far.
## Observations
- Under the engine default (floor "measurement") C = B: every row's measurement part plus the BOB width is at most 0.099 of the 0.1% relative floor (t231/bobsize2.py, all 22 molecules), so the floor sets each weight in both arms; aziridine and acrolein C equal B to 16 digits (max|z|), water to 1e-13; C replays B's path from the shared cache in minutes. D-391's width gain lived in the harness's ldiff/total weighting. T-231 reduces to A vs B; C stays as the measured check.
- The size check (bobsize2.py) that predicted C = B took minutes and came after ~12 h of runs had started (L-20 outcome).
- Monitor pipes must not end in `cut` (it buffers): the first two 30-min watches delivered nothing while 6 jobs finished.
## Pending question
- Q-326 (asked 06:45 UTC, deadline 07:01 UTC, wake-up trig_01ECzJ4jxf9V9mcvZyhd2mB5): what's next? 1 (Recommended) B3(c)+(d): cache the MP2 reference minimum on disk (re-runs with bond_targets: mp2 skip up to ~1 h; same answers) and make quantize validate refuse bond_offsets: true where run would; 2 ship the level-difference weighting as an opt-in (B1; the user's call, never auto-picked); 3 pick the BOB default (B12; the user's call); 4 done for now.
- Q-308b (delete /t215v and /probes_colarge.log) still pending, never auto-approved.

## Handoff
