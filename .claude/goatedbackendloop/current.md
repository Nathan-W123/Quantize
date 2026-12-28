# Current task
Task: T-216
Status: done
Request: Q-308 option 1 (auto-picked 03:27 UTC, D-450): jittered near-planar AB3 (flat NH3) under a stated C3v refused 59-95% of the time.
## Brief
- Cause: the apex sits near the base's centroid, so the apex-to-base vector is mostly the jitter (exactly flat: no vector, and the fallback, the largest spread, lies in the plane). The 3-fold axis of a flat molecule is its thinnest direction.
- Change: a second retry after the bend axis, _flat_axis (smallest spread; non-planar groups with order >= 3 only); the first error is re-raised if no retry fits. Only reached where the code raised.
## Graph
- N1 · build · symmetry.py (_flat_axis, retry loop) · after: none · done · handoff: NH3 refusals 950/867/634/195/2 -> 0 (C3v, C3); fitted-before starts bit-identical; random sweep 20000: 67 refused -> fitted, nothing else; bent sweep 2412: 203 refused -> fitted (benzene C6v 201, NH3 2); water and geometry sweeps identical
- N2 · verify · 7 tests (100 in the file), 7 mutants (5 killed, 2 equivalent), full suite, independent verifier · after: N1 · done · handoff: committed 77b7e97; verifier F1 tilted axes for near-symmetric tops (0.23-0.27 A moves), F2 first-error message, F4 API gate, M8 centring
- N3 · build · pairing refinement (flat retry only), 4 tests + rotated/shifted sweep · after: N2 · done · handoff: moves 0.03-0.05 A; 8 mutants, 7 killed, guard equivalent (0/20000)
## Progress
- 03:27 Q-308 auto-picked (D-450).
- 04:03 full suite 2692 passed, 8 skipped; committed 77b7e97.
- 04:40 pairing refinement: full suite 2696 passed, 8 skipped.
## Observations
- The starts the usual axis accepts for flat NH3 move a median 0.2 A when projected (a tilted axis); the retry's own fits move 0.04 A. Not changed here (it would move accepted starts); a follow-up for the user.
## Pending question
- Q-309 (asked 04:42 UTC): what's next? 1. measure real bootstrap clouds' tails (water HF, ~40 refits; does the narrower flag misfire on a real run?), measurement only (Recommended); 2. B4(q) re-derive the axis from the pairing for starts the usual axis fits (moves starts that fit today: the user's call); 3. B12 the placeholder BOB default: off or zero-centred (the user's call); 4. Done for now. Deadline 04:57 UTC, wake-up trig_01RSSzPWddCjEza9LQP1X9t4.
- Q-308b (asked 03:11 UTC, an approval, never auto-picked): delete the stray /t215v folder (108 KB, the T-215 verifier's stubs) outside the project?
## Handoff
