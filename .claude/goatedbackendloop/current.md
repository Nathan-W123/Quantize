# Current task
Task: T-217
Status: done
Request: Q-309 option 1 (auto-picked 04:57 UTC, D-452): do real bootstrap clouds have heavy tails, and does the "narrower" flag misfire on a real run (B10, T-210)? Measurement only.
## Brief
- T-210 (D-439): on simulated clouds with 3-5% of refits in a 5-7x wider tail, the check flags 6-35% of coordinates, 97-100% as narrower; no saved real run had >= 20 refits.
- Here: configs/example_water_semi_experimental.yaml copied to the scratchpad with pyscf HF/cc-pVDZ (ORCA is not installed); quantize uncertainty --mode bootstrap --samples 40 (error-model), then rto if time allows. Refits are held on the base's model, so only the base fit costs quantum time.
## Graph
- N1 · build · run the bootstraps · after: none · done · handoff: water em40, water em200 / rto200, FCHO em200 / rto200 (formaldehyde's config looks the molecule up on PubChem, which answered 503; FCHO built from the reference set instead)
- N2 · verify · read kurtosis, flags, the refits' distribution; compare with T-210's bars · after: N1 · done · handoff: kurtosis 2.5-4.0, 20-refit flag rate 0.3-1.1% (Gaussian rate 0.3-1.4%); dev/real_cloud_tails.py reproduces configs and numbers
## Progress
- 04:57 Q-309 auto-picked (D-452).
## Observations
- quantize uncertainty writes under the project's output/trials/single/<name> whatever output.root says (git-ignored); moved each run to the scratchpad.
- A unit slip (bonds in mA against an analytic column in A) gave ratio 1156; checking my ratio against the engine's own printed ratio caught it before any conclusion (L-22).
## Pending question
- Q-310 (asked 05:14 UTC): what's next? 1. quantize uncertainty honours output.root (it writes under output/trials/single/<name>; no output.root keeps today's place) (Recommended); 2. B4(q) re-derive the usual axis from the pairing (moves starts that fit today: the user's call); 3. B12 the placeholder BOB default: off or zero-centred (the user's call); 4. Done for now. Deadline 05:30 UTC, wake-up trig_01VBigXtpj2umE1dzAp67CDs.
- Q-308b (asked 03:11 UTC, an approval, never auto-picked): delete the stray /t215v folder (108 KB, the T-215 verifier's stubs) outside the project?
## Handoff
