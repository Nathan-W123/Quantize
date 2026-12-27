# Current task
Task: T-210
Status: done
Request: Q-302 option 1 (auto-picked 22:45 UTC, D-438): measure how often the bootstrap check's "narrower" flag fires on heavy-tailed clouds whose widths are right. Measurement only.
## Brief
- Monte Carlo on the check as it stands (bootstrap._cloud_check): mixtures with 3-5% of refits in a tail 5-7x wider, normalised so the true sd is the analytic width; Gaussian control; 20-200 refits; 1 and 9 coordinates.
## Graph
- N1 · verify · measurement (dev/heavy_tail_cloud_check.py, 2000 clouds per cell) · after: none · done · handoff: misfires 6-35% of coordinates, 97-100% "narrower"; matches 2026-11-16; no code change (D-439)
## Progress
- 22:45 Q-302 auto-picked (D-438).
- 22:47 measured; no saved real run has 20+ refits, so real clouds' tails are unmeasured.
## Observations
- The rate was already measured (2026-11-16) and quoted in the report; the re-measure confirmed it still holds after the check's later changes. Read a check's docstring for prior measurements before planning a new one.
## Pending question
- Q-303 (asked 22:48 UTC, deadline 23:04 UTC, wake-up trig_019K7GwLge5vZm1nWr9K1gbM): what's next? 1 (Recommended) B10 correlated weighting (b): warn when a row is both marked correlated and carries an unfolded correction sigma (today the marking is silently dropped); warning only; 2 the narrower flag: assume a kurtosis floor on the narrow side, or demote narrow flags to a note (changes the check: the user's call); 3 B12: stop applying the placeholder BOB correction by default (the user's call); 4 done for now.
## Handoff
