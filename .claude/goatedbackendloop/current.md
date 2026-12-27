# Current task
Task: T-208
Status: done
Request: Q-300 option 1 (auto-picked 21:29 UTC, D-434): a rebuilt report (quantize report) loses sections; carry them in the report payload. Report only.
## Brief
- Measured first: run the analytic water fixture, rebuild, diff. Lost: corrections table, conformer section, bond-offset line, outputs list; with three isotopologues the Kraitchman section.
- Carry every field report.md reads (listed by script from write_markdown_report): the corrections table as plain rows, conformer_summary, bond_offsets, kraitchman, torsion fields, the outputs listed.
## Graph
- N1 · build + verify · payload fields, rows renderer, rebuild passes the outputs list, 7 tests, 10 mutants, full suite · after: none · done · handoff: usability.py, reporting.py; test_report_rebuild_sections.py; all mutants killed; full suite 2652 passed, 8 skipped
## Progress
- 21:29 Q-300 auto-picked (D-434).
- 21:48 full test suite: 2652 passed, 8 skipped.
## Observations
- Diffing the rebuilt report against the original found two losses the backlog line did not name (bond-offset line, outputs list) and, through the torsion test, a third (the torsion RMS).
- A round-trip test (rebuilt == written) cannot see an error both sides share: also check the rendered text against the input.
## Pending question
- Q-301 (asked 21:49 UTC, deadline 22:04 UTC, wake-up trig_012kFQTiyjMx2Xvpq3yACF3q): what's next? 1 (Recommended) B10: a torsion run's report never shows its LAM section (report.md reads a top-level torsion_summary no run sets); read it under torsion_artifacts; 2 B10: a heavy-tailed bootstrap cloud is falsely flagged narrower than the posterior; 3 B12: stop applying the placeholder BOB correction by default (a default change: the user's call, never auto-picked); 4 done for now.
## Handoff
