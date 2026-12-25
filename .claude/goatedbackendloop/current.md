# Current task
Task: T-175
Status: clarifying
Request: (Q-267 auto-pick, D-355) refit the offsets with the electronic term on -- moot; replacement asked as Q-268

## Brief
- The auto-picked task cannot change anything: the offsets never see rotational data (D-355). The pattern (ozone and water worse with any g) points at reference types instead; the replacement direction goes to the user.

## Graph
- N1 · plan · check how the offsets are calibrated · after: none · done · handoff: theory minus reference only; refit is a no-op (D-355)
- N2 · gate · Q-268, what to do instead · after: N1 · pending

## Progress

## Observations
- 2026-12-25 I recommended a recalibration without checking what data the calibration reads; the check took four commands after the auto-pick. Check a calibration's inputs before proposing to recalibrate it.

## Pending question
- Q-268 (asked 11:53 UTC, deadline 12:09 UTC, wake-up trig_017VbavfUxN5zdmV2f6XTRx8): what to do instead of the moot offset refit. 1 (Recommended) audit the 19 references for whether each includes, omits or absorbs the electronic correction (papers' own text), then re-score T-174's fits by reference type under a rule committed first; 2 let runs use computed g, opt-in or default (user's call: config/default change, touches D-29); 3 look at the three bonds still beyond |z| 3 (furan C-H 4.5); 4 Done for now.

## Handoff
