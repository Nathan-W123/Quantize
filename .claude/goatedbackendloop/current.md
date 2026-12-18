# Current task
Task: T-154
Status: done
Request: (Q-243 auto-pick, D-294) consolidate the loop's records: learnings, lessons, graph, backlog, current.md

## Brief
- Bring every record under the skill's limits without losing anything git cannot restore: learnings ~120 lines, lessons ~80, graph ~150, backlog ten open rows, current.md the active task plus the standing context below. The pre-consolidation texts (current.md held every task section from T-76 to T-153, 230 KB) are in the commit before T-154.
- Success: (1) each file under its limit; (2) every id graph.md names exists in its record; (3) no lesson's adjustment lost (merged lessons name their sources under Retired); (4) old backlog ids still resolve (in brackets); (5) committed and pushed.

## Graph
- N1 · build · rewrite learnings.md, lessons.md (L-nn -> L-Pnn), graph.md, backlog.md, current.md; D-294, D-295 · after: none · done
- N2 · verify · script: line counts; every D-/L-/T-/C: id in graph.md resolves · after: N1 · done

## Progress
- learnings.md 205 -> ~110 lines: outcome lists compressed to dates and task ids; L-23 merged into L-04 (production path); validated L-04, L-06, L-10, L-14, L-17; the AskUserQuestion preference marked superseded by the skill's in-message questions.
- lessons.md 325 -> ~80 lines, grouped by theme; ids renumbered L-Pnn (the old L-07 .. L-54 collided with learnings' L-01 .. L-23); 15 lessons merged into 8 (listed under Retired); project L-18 folded into the workflow L-13.
- graph.md 472 -> ~110 lines: T-01 .. T-143 folded into the components' history; undefined components (decision, distortion, optimizer, symmetry, tests) folded into defined ones; edges kept: dependencies, governing decisions in force, lessons' scope, tasks from T-144.
- backlog.md 72 -> ~25 lines: ten open rows B1 .. B10 with old ids in brackets; closed rows one line each.
- decisions.md: D-294 (this task), D-295 (standing project preferences, as stated).

## Standing context
- Previous task: T-153 done (D-293): correlated data weighting is the default; 13 held out at HF/6-31G 3.19 -> 2.92 mA bond RMS, widths 7.19 -> 6.69 mA, pooled z rms 0.51.
- User's standing preferences: learnings.md "Stated preferences" (workflow) and D-295 (project: joint QM + spectra method, not an ME engine; no tuning on the validation set; general accuracy).
- Decision page: https://claude.ai/artifact/144eMMauzGEeS3WLmW51Db at v68; its open items are on the page itself (backlog B6 lists them as of v68: 19, 22, 23, 24, 26 A).
- Environment: venv /tmp/claude-0/s/640900173570/scratchpad/venv (pyscf, numpy 2.5.x; no xdist). Suite: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider -m "not network and not orca and not slow"` (2251 passed, 14 skipped at 8010796). At most 4 quantum runs at once (L-P50). output/ caches are untracked: symlink them into measurement worktrees (L-P51).
- Measurement harnesses (scratchpad): t147/out (13 held-out baseline JSONs), t151 (correlated-weighting arms; qgls*.py patch the engine and must not be run at HEAD, which whitens itself), t153 (engine equivalence, compare.py), t148 (MP2 targets).

## Observations
- The two lesson files had used overlapping ids since 2026-11-20 (L-07 .. L-23 in both); a graph edge to L-23 was ambiguous. Renumbered project lessons to L-Pnn.

## Pending question
- Q-244 (asked 11:18 UTC, deadline 11:34 UTC, wake-up trig_015xcpCoUpMszd48kekhdstr): what's next after T-154? 1 (Recommended) B1/N86 make the tighter weighting safe (measure-first: each molecule's independent correction-error part from its own contrasts); 2 B3LYP check of correlated weighting; 3 B2(c) stacked per-call overhead (N89); 4 done for now.

## Handoff
