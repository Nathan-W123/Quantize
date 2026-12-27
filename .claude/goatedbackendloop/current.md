# Current task
Task: T-201
Status: done
Request: Q-293 option 1 (auto-picked, D-420): B4(o): harmonic-from-Hessian corrections jump between consecutive Hessians near a torsion.
## Brief
- Success: find the cause of the jump (CH3OH eclipsed after its step-off: CH3OD A -457 -> +3953 MHz between Hessians); make the correction stable there, or say plainly where it cannot be; ordinary runs bit-identical where corrections are already stable; regression test; verifier with mutation tests; no default change.
## Graph
- N1 · plan · reproduce; find which term jumps and why · after: none · done · handoff: the refit crawls through the torsion inflection (HCOH 31-33 deg); off a stationary point the Eckart projection removes the gradient's rotational leak with each isotopologue's own masses, so the soft torsion's sign is mass-dependent (CH3OD +78.6 cm-1, the other three imaginary; true curvature +0.0026 Eh/rad^2, about 170 cm-1); only CH3OD kept the mode, 1/omega -> +7911 MHz
- N2 · build · fix and test · after: N1 · done · handoff: e41440d; one mode set per Hessian (build_correction_table_from_hessian; drop_lowest in compute_harmonic_alpha, explicit torsion_replacement indices shifted); 8 tests in dev/tests/test_alpha_mode_set.py; 54 of 57 runs bit-identical, the rule fires only in the 3 eclipsed-CH3OH runs; 924 + 135 related tests pass
- N3 · verify · independent verifier · after: N2 · done · handoff: cause and fix confirmed, stable, 42 runs bit-identical, full suite 2581 passed; 3 edge defects (cutoff mass shift at a stationary point, near-linear DCN losing a bend, blank report line) and 12 of 31 mutants surviving
- N4 · build · narrow the rule to the leak; close the survivors · after: N3 · done · handoff: 0612a17; acts only when counts agree under an unweighted projector; 25 tests; 36 mutants all killed; 6 firing runs unchanged; 941 related tests pass
## Progress
- 15:09 Q-293 auto-picked (D-420).
- by 15:27 cause found; rule written; 7 new tests pass.
- 15:27 57-case rerun: identical final geometry and output in every run where the rule does not fire; it fires only in the 3 eclipsed-CH3OH runs. There the drift is gone (0.02 MHz) but the refit now crawls at HCOH 33.6 (flagged not a minimum, still moving 6.8 mA) instead of being kicked to near-staggered by the spurious jump.
- 15:39 e41440d pushed; 10 more passes on the new CH3OH path reach staggered 61.1/61.1/180.0 and settle (last move 0.003 mA, saddle False); verifier running.
- 16:21 0612a17 pushed (D-421).
## Observations
- The jump was hiding a crawl: removing a wrong kick exposed the slower underlying failure (the projected Hessian has the torsion's curvature wrong-signed there, in the prior's model too).
- An analytic H-O-O-H model shows the projection distorts soft torsions for any isotopologue off a stationary point (0.02 A on the O-H bonds: DOOH 37 cm-1 against 308-522 for the others at 120 deg); a gradient-clean Hessian would fix the source but changes every run (user's call).
- The verifier's edge cases came from listing the honest ways the symptom can arise; I had gated on the symptom (L-28).
## Pending question
- Q-294 · what next? 1 (Recommended) measure the rotation leak's effect on corrections at the benchmark molecules' fitted answers (evidence for B13(a), no default change); 2 why each refresh pass stops about 1 deg on through a torsion's inflection (B13(b), no default change); 3 B11(d) a Hessian-worker timeout; 4 done for now · deadline 16:38 UTC · wake-up trig_01M189xYegZTwfETpaZ6sR64
## Handoff
