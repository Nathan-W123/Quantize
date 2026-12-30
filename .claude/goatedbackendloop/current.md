# Current task
Task: T-238
Status: building
Request: the user, about 18:23 UTC (D-484): do all five paper gaps now (novelty review, one frozen version and one clean rerun of every table, a flexible or larger molecule, accuracy against cost, honest limits), then report /simple
## Brief
- Outcome: the paper's evidence from one commit and one script: theory alone, mixed estimation and the hybrid (default and calibration-free) on every molecule at HF/6-31G and B3LYP/6-31G(d), with times; a timed CCSD(T)/cc-pVTZ rung; one or two new flexible/larger molecules; a full novelty review; the limits written down.
- Approach: scripts/paper_benchmark.py (arms theory, hybrid, hybrid_mp2; ME fits the hybrid's own corrected constants), scripts/paper_cost_ladder.py; run at a frozen commit in a worktree, fresh (no caches), OMP 1 per job. Two helpers: the literature review and the new-molecule transcription; a third verifies the scripts.
- Tradeoff: about 1-2 days of computing; T-237 holds the CPUs until its 19 finish (about 23:35 UTC).
- Success: `paper_benchmark.py table` prints every group from one commit; docs/paper/ holds the review, the proposal, the limits and the tables; README points to it.
## Graph
- N1 · plan · scripts, arms, groups · after: none · done · handoff: 9b7c750 (scripts + 10 tests, water end to end)
- N2 · explore · literature novelty review (helper) · after: none · done · handoff: scratchpad/paper/lit/report.txt + refs.json (18 refs, 6 read in full); new as a formulation, not as a concept: closest the Moscow regularisation school (GED+MW, Tikhonov to the ab initio geometry and force field), mixed estimation, Ryde; claim narrowed to Hessian-set correlated weights + the tilt; key ablation (fixed quadratic vs full surface) needs an engine option, recorded, not run
- N3 · build · new flexible/larger molecule entries (helper) · after: none · done · handoff: scratchpad/paper/newmol: dimethyl ether (two rotors) and cis-hexatriene (14 atoms), both checked; hexatriene fails the 0.5 mA bar (0.87, level unstated)
- N4 · verify · independent check of the two scripts (helper, mutation tests) · after: N1 · done · handoff: round 1 (9b7c750): 2 defects, 6 gaps, 10 of 28 mutants killed; round 2 (16d89b6): pick and data term confirmed (chi2 equal to 1e-10), 5 issues (failed-refit pick, z/CPU tables ignoring validity, loose CCSD(T) checks, refresh hard-coded, small ones), 33 of 53 killed; all fixed at 25f3e23 (34 tests)
- N5 · build · add N3's molecules to the held-out set, tests · after: N3 · done · handoff: dimethyl ether added (D-485), 366 affected tests pass; HF theory 12.3 mA (26 s); hexatriene waits on Q-335
- N6 · run · the rebuild at the frozen commit, both levels, 28 molecules; CCSD(T) rung on 9 small ones · after: N4, N5 · running · handoff: frozen 6ea2e21 in wt239 (restarted there 22:5x UTC, D-497); 4 lanes x 1 thread; results in scratch t238/out; t238/relaunch.sh 4 restarts after a machine restart (skips finished jobs)
- N2b · explore · read the Moscow regularization papers in full (user's request 19:45) · after: N2 · done · handoff: their joint GED+IR+MW functional (2017 review eq. 11, 2024 thesis eq. 3.18, both read in full) is misfit + alpha(||F-F0||^2 + ||R-R0||^2), Euclidean, one alpha; the ab initio Hessian only as the force-field target; no energy/gradient along the fit, no geometry bias correction; descendants use diagonal 0.005 A / 0.5 deg penalties; 1998-2001 originals paywalled (unread); docs/paper/novelty.md updated
- N9 · build · ablation switch `prior_surface: harmonic` (backend/spectral/harmonic_prior.py; multistart, run_generic, quantize.py, usability; paper_benchmark arms hybrid_bowl, hybrid_mp2_bowl and `ablation` table) · after: N4 · done (verify pending) · handoff: default unchanged (197 affected tests + 18 new + 36 benchmark tests pass); HF water real 0.516 vs fixed 0.523 mA, fit CPU 4.7 vs 3.1 s; runs after the rebuild, at the new commit, with default controls
- N10 · build · methods section from the frozen code (helper, file:line cited) · after: none · done · handoff: docs/paper/methods_code_map.txt and code_vs_docs.txt; a plain version is in the Doc
- N11 · build · paper draft in Google Docs (user's request) · after: none · done · handoff: the Doc (user's Drive; id kept in the scratchpad, not in the repo) is now the working draft; headings unnumbered, internal labels removed; the methods section goes in when N10 reports
- N12 · verify · independent check of c81ea0b · after: N9 · done · handoff: default bit-identical to the parent; 3 defects (near-linear reference lost a bend; quantize uncertainty ignored the switch; failed controls skipped silently) fixed, the uncaught mutations now caught (10 of 10)
- N13 · build · refit the class offsets on r_e references only (rule: D-493) · after: none · done · handoff: adopted (D-497): held-out target error HF 17.35 -> 14.42, B3LYP 4.94 -> 4.41 mA; 23 new references; table, tests, README and groups updated; verify pending (N17)
- N17 · verify · independent check of the adoption diff · after: N13 · done · handoff: offsets, pools, scores and engine diff confirmed; found oxirane's twisted CH2 (angles only) and stale wording, fixed in cd59a81; new tests catch the table faults it slipped past
- N14 · build · thin-data runs and tables in paper_benchmark.py (design: D-494; smoke test HF formaldehyde: full run equals the frozen one bit for bit, thin runs reuse the cache) · after: none · done · handoff: runs wait for N13's table and the rebuild; partial dir and PAPER_CACHE_DIR per molecule
- N16 · verify · independent check of 961b3dd and d440744 · after: N14 · done · handoff: main paths confirmed (default run unchanged, thin constants identical for the hybrid and mixed estimation, all 75 pooled reference bonds match the paper). Fixed: the ablation table took thin or cached rows; a cached full run shared the frozen run's file name; no comparison with the MP2 targets themselves; z rms printed without its own n. 15 faults put back one at a time, all caught (7 + 5 had survived). Left for the refit's adoption: the two tests of the shipped table follow the old rule
- N15 · run · thin-data arms, 18 molecules x 2 levels x (natural, parent) x (offsets, MP2) plus theory · after: N13, N6, N16 · pending · handoff: -
- N18 · build · figure and table scripts (scripts/paper_figures.py) · after: N14 · done · handoff: fbd30a5; previews looked at; intervals are the wider of paired t and bootstrap (D-499); no independent verifier yet
- N19 · build · supporting information generated from the data · after: N13 · done · handoff: scripts/paper_si.py, docs/paper/si; S1 and S5 fill from the runs
- N21 · verify · every reference in the draft against its publisher record · after: none · done · handoff: references.bib; nine more checked and added after round 2
- N22 · build · reviewer questions and answers; email to a possible expert reader (the user sends it) · after: none · done · handoff: docs/paper/reviewer_questions.md, expert_email_draft.md
- N20 · build · reproducibility: pinned versions, clean-install test, CITATION.cff (licence is the user's) · after: none · done · handoff: requirements-frozen.txt; repeat the clean install at the final commits
- N23 · loop · write, swarm review, revise, repeat (D-498) · after: N18, N19, N21, N22 · running · handoff: rounds 1 to 4 closed (D-501, D-506, D-510, D-512); round 5 out with fresh reviewers (brief in scratch review/BRIEF5.txt)
- N24 · build · published high-level corrections, transcribed from open sources (D-504 q) · after: none · done · handoff: docs/paper/published_corrections.json (12 molecules at CCSD(T) for every species, 6 lower or partial); the fit adds them to the measured B0; H2CS fits its structure 20 times better with our per-species g tensors
- N25 · verify · independent check of the analysis scripts (a4057ac) · after: none · done · handoff: scratch review/r3/REPORT_verifier.txt; 9 findings, 3 already fixed, the rest fixed with tests; 24 of its kind of mutants rerun, none survives
- N26 · run · after the lanes: paper_controls.py hessians, dimethyl ether's g tensor, paper_prior_shape.py run hf|b3lyp · after: N6 · pending · handoff: -
- N7 · build · docs/paper/: review, proposal, limits, tables, cost; README pointer · after: N2, N6 · pending · handoff: -
- N8 · report · /simple · after: N7 · pending · handoff: -
## Progress
- 01:3x UTC (30 Dec): round 4 closed (D-512): 5 reviews, 11 majors, all confirmed and handled (one, the electronic term in the main fits, is Q-343). Code 3233abb, 227000f and after; 19 faults put back, all caught; draft rewritten; S2 notes and a column on the electronic term added. Round 5 goes out with fresh reviewers.
- 00:53 UTC (30 Dec): draft revised after round 3 (5447aeb, D-510); round 4 out with 5 fresh reviewers (reader, spectroscopy, statistics, quantum, referee). S2's corrections table added (D-511). 24 of 117 runs done, 4 lanes alive.
- 00:46 UTC (30 Dec): round 3 closed: 5 reviews and the verifier in. Rules D-507 to D-509 recorded and coded before any comparison was read: verdict = direction only, bounds always, eight primaries, every primary repeated with the electronic term, question 2 tested on correlation alone. The draft is being rewritten.
- 23:05 UTC: the user asked for the five waiting jobs (N18 to N22), then a loop on the paper: write, a swarm of agent reviewers, revise, repeat until nothing major is left (N23).
- 22:50 UTC: refit adopted (D-497). The rebuild at 25f3e23 was stopped (18 of 177; kept in t238/out_25f3e23) and restarts from the adoption commit, which also serves the ablation and thin-data runs. The deferral list (refit/deferred.txt) no longer applies.
- 22:27 UTC: while waiting (user's request): found why the hybrid lost on thin formaldehyde (D-496: the prior's shape, and an unusually good HF angle; no change, prediction recorded); docs/paper/references.bib (20 entries from Crossref). Refit: 22 of 23 B3LYP minima; pyridine's rebuild job resumed.
- 22:05 UTC: verifier's findings fixed (N16). Refit: HF done, B3LYP 15 of 23 plus one large molecule under way.
- 21:47 UTC: check-in: boot faabbaff, 4 lane shells alive, 18 of 177 results. HF minima for the refit done (23 references); B3LYP running (two workers); benzene and pyridine B3LYP rebuild jobs paused until they finish (t238 pids 11775, 12970; 12790 is benzene with the old offsets, resumed only if the refit is not adopted). Independent verifier started on 961b3dd and d440744 (N16).
- 21:40 UTC: the user asked whether results use the full isotopologue sets and whether partial sets should be computed too: yes to both (D-494, N14, N15).
- 18:41 UTC: scripts committed (9b7c750); water HF: theory 8.14, hybrid 0.52, ME 0.21, MP2 alone 1.30, CCSD(T)/cc-pVTZ 1.66 mA (32 s).
- 20:46 UTC: the draft is in Google Docs (N11 done); verifier on c81ea0b started (N12); rebuild 16 of 177, 4 lanes alive.
- 20:41 UTC: the user said do all the work possible while the rebuild runs (Q-336 answered: options 1 and 2). Built the ablation switch (N9) and docs/paper/draft.md; methods helper running (N10). The user then asked for the draft in Google Docs (N11).
- 20:16 UTC: check-in: 4 lanes alive (boot faabbaff), 12 of 177 results; next check-in 21:46 UTC (send_later), watcher until about 22:02.
- 20:08 UTC: a second container restart at about 19:57 (boot id changed; uptime 10 min at 20:07) stopped the lanes after 10 results; relaunched (t238/relaunch.sh 4) at 20:07, plus a harness-tracked watcher (t238/watch.sh, up to 115 min) so the session is not idle while the lanes run. Moscow reading done (N2b).
- 19:46 UTC: the user asked to start reading the Moscow group papers meanwhile; the literature helper is resumed on it (N2b).
- 19:43 UTC: rebuild started at the frozen commit 25f3e23 (4 lanes, one thread each, 177 jobs: 168 runs + 9 CCSD(T)); first result records the commit, a clean tree and the end commit. Preview (HF, held-out five, pre-freeze code): hybrid 0.42/1.45/1.23/0.63 mA (formaldehyde, formic acid, ketene, thioformaldehyde) against ME with the hybrid's data term 0.19/7.43/0.83/1.11; SO2 untilted at HF (no S=O offset), left out.
- 19:36 UTC: the user said yes to Q-308b; the removal of /t215v was refused by the harness's safety check (top-level directory), so both are left for the user (`rm -r /t215v /probes_colarge.log`). Preview: the five held-out small molecules at HF, hybrid arm with the new ME legs (t238/preview).
- 19:20 UTC: Q-335 auto-picked option 1 (D-487): hexatriene left out, kept in docs/paper/candidates; docs/paper/test_set.md written.
- 19:15 UTC: verifier round 1 fixed (16d89b6): a mixed-estimation leg with the hybrid's own data term (water HF: hybrid 0.516, ME 0.210, ME with the hybrid's data term 0.249 mA), groups split on the offsets pool, every dropped leg listed; round 2 running. Dimethyl ether HF hybrid 1.204 mA in 650 s.
- 19:02 UTC: dimethyl ether added (D-485); T-237 paused (D-486); the rebuild gets all four CPUs once the verifier is back.
- 18:45 UTC: literature review done (N2); refs copied to docs/paper/literature_refs.json.
- 18:44 UTC: rebuild queue ready (t238/lane.sh, jobs.txt: 171 jobs, about 76 lane-hours at T-231's OMP-2 rates, plus 9 CCSD(T)); it starts at the verified commit, 2 lanes beside T-237, 4 after.
- about 18:40 UTC: verifier started on 9b7c750.
- about 18:25 UTC: helpers started (literature review; new molecule).

- 2026-12-29, 23:2x UTC: clean install reproduces two results; supporting tables and full draft text done; the prior's shape matches theory's real errors (D-500, scripts/paper_prior_shape.py; rerun on the pool goes in the queue after the rebuild). Review round 1 running.
- 2026-12-29, 23:23 UTC check-in: 4 lanes alive (same boot), 16 of 177 results; 11 of 11 repeated theory and MP2-target runs match the earlier commit bit for bit. Next check 00:53 UTC.
- 2026-12-29, 23:37 UTC: rebuild restarted from 6531649 (wt240; the engine is 6ea2e21's, one comment differs) so that every fit saves its inputs; PAPER_EXACT_STEP=1 on the 117 jobs it cannot change; earlier results kept in t238/out_6ea2e21 (16). Review round 1: D-501; added analyses: D-502.
- 2026-12-30, 00:17 UTC: round 2 triaged and the draft rewritten; stricter verdict rules (D-505) and a repaired covariance test, both before their results; 4 lanes alive (same boot), 4 of 117 results. Round 3 running.

## Background: T-237 (D-481, measure symmetric_subspace_step; default unchanged) · paused
- Lanes detached (setsid nohup) since 17:34 UTC, t237/lane.sh, engine wt237 = 579772b; PAUSED 19:02 UTC (D-486): a machine restart at about 18:29 killed the lanes; the 18:44 check read the log, not the processes, and was wrong. Resume after the rebuild (B15).
- Control: water 8e-11, aziridine 5.4e-5 mA (quantum noise floor; limit amended to BAR/10 before any counting S result).
- ETA: held-out ten about 23:00 UTC, all 19 about 23:35. The out-of-sample three are cut (18:44 UTC, D-481 amendment) to free the CPUs.
- When done: score.py, verdict in D-481, worktree wt237 removed, what's-next question (turning it on is the user's call).

## Observations
- 2026-12-29: I copied two helper claims into the Doc unchecked and they were wrong or overstated (oxazole has no N-O bond; "no widths to choose" / "no calibration" ignored sigma_x, one width per level measured on references). A per-molecule check of the claim would have caught the first before publishing.
- 20:08 UTC: both restarts (about 18:29 and 19:57) came when nothing harness-tracked was running in the session (19:57: right after the helper finished and my turn ended); detached processes do not keep a cloud session alive. Keep a tracked background task running for as long as detached work runs, and check the boot id at every check-in.
- 19:02 UTC: a container restart (uptime 32 min at 19:01) killed T-237's detached lanes at about 18:29; detached is not enough across restarts, and my 18:44 check read lanes.log without `ps`, so it recorded dead lanes as running. A check-in must check the processes and the boot id, and the rebuild's relaunch must be idempotent (outputs skipped, claims reset).
- 18:42 UTC: wrote three progress times from memory (18:47, 18:55, 18:58) when date said 18:42; fixed from the commit times. Check `date -u` before every time I write.
- 17:34 UTC: I launched T-237's lanes as a plain background task, not detached as T-231 had; the 2 h limit stopped them and cost about 3.5 CPU-hours. For runs past 2 h, launch detached from the start; a cache keyed on exact inputs does not make an OpenMP run resumable (fold into the learnings line on time limits at wrap-up).
- 17:08 UTC: the 1e-6 control limit came from water, which has no group-breaking species; aziridine's CDc/CDt harmonic corrections carry a 1e-5 relative noise that reaches the bonds at 5e-5 mA. A control limit needs the noise floor measured on a case with the sensitive feature (fold into L-19 at wrap-up).
- Assumed the cache would make the control arm cheap; T-231's own control (8.9e-10 mA) already showed runs do not repeat bit for bit (folded into L-19).
- 18:35 UTC: multistart runs its starts in worker processes, so wrapping MolecularOptimizer.run in the parent saw nothing; the best start's spectral snapshot carries the fitted constants instead.
## Pending question
None. (Q-341, Q-342 and Q-343 answered "111" on 2026-12-30, 01:36 UTC: D-513.)

## Handoff
