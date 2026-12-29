# Paper proposal (draft, D-483, 2026-12-29; claim narrowed after the literature review, D-484)

## Working title

Quantum refinement for rotational spectroscopy: equilibrium structures from a joint fit of
isotopologue rotational constants and a low-cost quantum energy surface

## Claim

Fitting isotopologue rotational constants together with a cheap quantum energy surface, used as
the prior, gives better equilibrium structures from cheap levels of theory (HF/6-31G,
B3LYP/6-31G(d)) than theory alone or mixed estimation, with uncertainties that can be checked
against semi-experimental structures.

What is new (see novelty.md):
- The Hessian, not the user, sets a fully correlated prior covariance on every coordinate.
- The prior is centred on a bias-corrected minimum (the tilt).
- With MP2 tilt targets, no bond offsets are calibrated. The prior's one width per level still is
  (measured against reference structures).

Ab initio regularisers are not new. The Moscow school (Kochikov, Kuramshina, Yagola, 1998-2001)
put a Euclidean penalty toward the ab initio geometry and force field into joint
electron-diffraction and microwave fits. Mixed estimation and SARACEN use computed parameter
values with hand-set widths. Ryde's quantum refinement uses the same objective shape for
crystals, but keeps the level's errors. Do not claim the first gas-phase quantum refinement.

## Method (one paragraph for the paper)

The objective is chi^2 over the isotopologues' equilibrium rotational constants (the
measured B0 plus computed rovibrational corrections, each with a width), plus the quantum
energy as a prior. Each step is a MAP step:
(J^T J + alpha H + damping) dp = J^T r - alpha g,
with g and H the quantum gradient and Hessian at the current geometry. The level's known
bond-length bias is removed by tilting the surface: either bond-class offsets (calibrated
on reference molecules), or the molecule's own MP2 minimum (no calibrated offsets).
Uncertainties come from the posterior (a Laplace approximation); the benchmark runs no bootstrap. When an isotopologue breaks
the point group, the step is solved inside the group's symmetric directions (T-236).

## Evidence in hand (mixed code versions; to be rebuilt, see gap 1)

- Nine molecules against published r_e^SE, mean bond RMS in mA, base setup:

  | Level | Theory alone | Mixed estimation | Hybrid |
  |---|---:|---:|---:|
  | RHF/6-31G | 21.47 | 17.35 | 11.03 |
  | B3LYP/6-31G(d) | 9.20 | 5.45 | 4.58 |

- Six held-out molecules, two levels, base and offsets: the hybrid beats theory alone on
  all 24 rows and mixed estimation on 16 of 24.
- Current engine default, B3LYP/6-31G(d): held-out ten 1.866 mA, all 19 molecules
  1.394 mA. The best setup in the benchmark harness, not yet in the engine: 0.62-0.69 mA
  on the held-out ten, pooled z rms 0.92-1.17.
- No calibrated offsets needed: the MP2 bond targets take the held-out mean from 3.20 to 2.21 mA
  at HF/6-31G.

## Gaps before submission (most important first)

1. One frozen code version, and one rebuild of every table at it: theory, mixed
   estimation and hybrid, at both levels, on all 22 molecules (9 + 10 held out +
   3 out of sample). About 1-2 days of computing on this machine.
2. A fair mixed-estimation baseline: the same rovibrational corrections and offsets, and
   predicate weights as Demaison and Vogt set them. An earlier baseline broke symmetry
   (README correction, 2026-11-26).
3. The key ablation: the energy-surface prior against the same information given as
   predicates. This is what reviewers will ask first.
4. The widths. Under the default, the held-out z rms is 0.47, so the widths are about
   twice the errors. Either report them as conservative, or ship the calibrated weighting
   (B1).
5. Scope: at least one larger or flexible molecule.
6. Cost: timings against CCSD(T)-corrected semi-experimental structures. The pitch is
   accuracy per unit of computing, not beating r_e^SE.
7. A full literature review, and a read by someone in the field.

## Plan

1. Freeze the version and write the rebuild harness (about 1 day).
2. Rebuild the tables and run the ablations (about 2 days, mostly unattended).
3. Fix or report the widths (B1 is your decision).
4. Write the paper (methods, benchmark, ablations, limits).

Possible journals: J. Chem. Phys., J. Phys. Chem. A, J. Chem. Theory Comput.,
J. Mol. Spectrosc.

## Risks

- Mixed estimation narrows the gap at the better level (5.45 against 4.58 at B3LYP).
  The ablation must show that the energy prior, not the corrections or offsets, gives
  the gain.
- The offsets are empirical. The calibration-free route (MP2 targets) is weaker today.
- Small test set: about 20 small rigid molecules.
