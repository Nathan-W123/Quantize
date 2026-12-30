# Novelty review: the quantum energy surface as the prior in a rotational-constant fit

Done 2026-12-29: about 50 searches and fetches over two passes. The 18 references are in
[`literature_refs.json`](literature_refs.json), each with how far it was read: six in full (or
through a summarising reader), the rest abstract or snippet level.

## Verdict

The exact method is new, but the idea is not.

We found no published work that fits isotopologue equilibrium rotational constants with a cheap
quantum level's energy surface, or its inverse Hessian, as the prior on the geometry.

**Corrected after review round 1.** The tilt is not new. Constant forces along bonds that correct a
low level's geometry are "offset forces" (Fogarasi, Zhou, Taylor & Pulay 1992, mean bond error 0.014
to 0.005 Å), and Sigfridsson & Ryde (2002) and Ryde & Nilsson (2003) already used them in a joint fit
to crystal data and a quantum energy. Bond lengths corrected by element pair already serve as
predicates in rotational fits (Ceselin, Barone & Tasinato 2021, "depend only on the atomic numbers";
Demaison & Liévin 2024). An earlier version of this page said the opposite about Ryde.

Ab initio regularisers in gas-phase structure fits are more than 25 years old, though, so the
claim has to be narrower than "an energy prior":

> **Claim.** One cheap calculation sets a fully correlated prior covariance on every coordinate
> (the Hessian, scaled by one hand-set width per level) in a rotational-constant fit, and a controlled test shows whether
> that helps. The centre is bias-corrected by a known device, offset forces.

Do not claim the first gas-phase quantum refinement, or an anharmonic energy prior.

## Closest work and how this differs

**Moscow regularisation school.** Kochikov, Tarasov, Kuramshina, Yagola, Spiridonov; J. Mol.
Struct. 1998, 1999, 2000, 2001. A second pass, on the user's request, read the two sources that
write their joint functional out in full: the Kuramshina & Yagola 2017 review (eq. 11, p. 59) and
a 2024 Moscow State thesis supervised by Tarasov (eq. 3.18, p. 100). The 18 + 11 references are in
the two JSON files.

- **Their functional:**
  M^α(F,R) = ‖ω(F,R) − ω_exp‖² + ‖M(s,F,R) − M_exp(s)‖² + ‖{A,B,C}(F,R) − {A,B,C}_exp‖²
  + α{‖F − F₀‖² + ‖R − R₀‖²},
  where F₀ and R₀ are the ab initio force field and geometry.
  - The thesis calls the stabiliser "the sum of two quadratic residuals ... with α as a common
    multiplier".
  - Every norm they define is plain Euclidean. The only weights are on the data.
- **The ab initio Hessian enters only as F₀:** the target for the fitted force field, which then
  gives the vibrational averaging. It is never the metric of the geometry prior, and no energy or
  gradient is computed along the fit.
- **Other details:**
  - They fit B0 directly, through constants averaged with the fitted cubic force field; there is no
    separate Be step.
  - Scale factors correct the force field; nothing corrects the geometry.
  - α is chosen by a discrepancy principle.
- **What to concede:** they call (F, R) "PES parameters", so their stabiliser keeps the refined
  surface close to the ab initio one, measured in parameter space with a Euclidean norm. Ours
  measures closeness with the energy itself (the Hessian metric), does not refine the force field,
  and tilts the surface to remove the level's bias.
- **Descendants:** the work citing them that we could check (Pogonin 2024; Vishnevskiy's UNEX
  program) uses diagonal penalties toward computed values: 0.005 Å for bonds, 0.5° for angles.
  Semantic Scholar lists 46 papers citing the 1998 paper; they were screened by title only.
- **Still unread:** the 1998–2001 originals (publisher paywall). The review says parameters live in
  "normalized finite-dimensional spaces", which could hide a per-parameter scaling. Nothing in
  either full text suggests a Hessian weighting, but only the 1999 original or the group's
  monograph settles it. Both need library access.
- **Closest by kind of data, also unread:** Krasnoshchekov & Stepanov 2006 (Russ. J. Phys. Chem. A,
  10.1134/s0036024406090160) regularise a fit to rotational constants alone. Only the abstract could
  be read; it does not say what the stabiliser is. This and the 1999 Kochikov paper (J. Mol. Struct.
  485-486, 421) have to be read before submission, through a library.

**Mixed estimation.** Demaison, Vogt, Rudolph, Craig; JCP 148, 064306 (2018) and earlier.
- What they do: add computed bond lengths and angles as predicates with hand-set widths. This is
  the standard for ill-conditioned semi-experimental structures.
- How ours differs: close to the quadratic limit of our fit, the difference is the covariance: we
  use the Hessian with correlations, they use a diagonal with chosen widths. The MP2-target variant
  is close to mixed estimation with MP2 predicates, weighted by the cheap Hessian.

**SARACEN and UNEX regularisation.** Rankin and Mitzel 1996–2003; Vishnevskiy 2012 onward.
- What they do: put computed parameter values with widths into electron-diffraction fits, with no
  energy, gradient or Hessian term.

**Ryde's quantum refinement.** JCC 23, 1058 (2002); THEOCHEM 632, 259 (2003, read in full); Q|R
2017; AQuaRef 2025.
- What it does: the same objective shape (data plus a weighted quantum energy, with quantum
  forces), applied to crystallography and cryo-EM.
- How ours differs: the data are rotational constants, the forces are solved for each molecule to hit a
  target, and the comparison with separate predicates is the point. Removing the level's bias is not a
  difference: they did it too (Sigfridsson & Ryde 2002; Table 5 of the 2003 paper, per reviewer's reading).

**Refining the potential energy surface.** Yurchenko et al., JMS 268, 123 (2011).
- What it does: refines a whole ab initio surface against spectra while keeping it close to the
  original. The surface is the prior, at a far higher cost.
- Use: the precedent, and the costly end of the accuracy-per-cost axis.

**Bayesian and machine-learning structure work.** Lee & McCarthy 2020; KREED 2024; Hegazy 2023.
- None of it puts a quantum energy prior on the geometry.

**Semi-experimental benchmark.** Pyridine, Zdanovskaia et al., JPCA 129, 10737 (2025).
- What it is: a pure least-squares fit at about ±0.0002 Å. Our pitch is accuracy per unit of cost
  when the data or the expensive corrections are scarce.

## The ablation the claim needs

Close to the minimum, α·E(p) ≈ ½ α (p − p₀)ᵀ H (p − p₀). The shifts the fit makes are only mÅ, so
a fixed quadratic about the minimum may give the same answer as the full surface.

The engine has measured this once already, at commit 1c74dad (README, decisions D-192 and D-194),
on the nine pool molecules. The table gives mean bond and angle errors, with a fixed quadratic bowl
about the theory minimum in the first column and the real surface in the second:

| Level | Fixed quadratic bowl | Real surface |
|---|---|---|
| RHF/6-31G | 10.52 mÅ / 0.78° | 8.91 mÅ / 0.96° |
| B3LYP/6-31G(d) | 4.55 mÅ / 0.60° | 4.60 mÅ / 0.61° |

At RHF almost the whole difference is isocyanic acid, whose real-surface bonds are far closer
(6.94 mÅ against 22.35 mÅ for the bowl). At B3LYP the two agree within about 0.1 mÅ.

So at B3LYP the full surface adds little; the gain comes from the Hessian weighting and the tilt.
State it that way, and cite the RHF isocyanic acid case as where the full surface matters.

That measurement also changed a second setting (ozone's ×3 correction width), so a clean rerun
with only the bowl switched, at the paper's frozen commit, is still to do.

## Must cite

- Kochikov et al., J. Mol. Struct. 445, 243 (1998); 485–486, 421 (1999); 550–551, 429 (2000);
  567–568, 29 (2001).
- Kuramshina & Yagola, Eurasian J. Math. Comput. Appl. 5(3), 53 (2017).
- Vogt, Demaison, Rudolph et al., JCP 148, 064306 (2018); Demaison & Craig, JPCA 115, 8049 (2011);
  the Demaison & Vogt book (2020).
- Mitzel & Rankin, Dalton Trans. 2003, 3650; Vishnevskiy et al., Chem. Eur. J. 18 (2012).
- Ryde, Olsen & Nilsson, JCC 23, 1058 (2002); Ryde & Nilsson, THEOCHEM 632, 259 (2003); Zubatyuk et
  al., Nat. Commun. 16, 9224 (2025).
- Yurchenko et al., JMS 268, 123 (2011); Lee & McCarthy, JPCA 124, 898 (2020); Zdanovskaia et al.,
  JPCA 129, 10737 (2025).

## Not checked

- The Kochikov 1998–2001 originals, Kochikov's 2003 doctoral thesis (chapter 3) and the group's
  monograph (2nd ed., KURS). All are paywalled; one of them, ideally the 1999 paper, settles what
  "normalized" means for R.
- SARACEN 1996, Vishnevskiy 2012 in full, and the Demaison & Vogt book.
- Later Moscow work blocked by publishers:
  - Kochikov & Tarasov, Struct. Chem. 2003;
  - Tarasov et al., J. Mol. Struct. 2018;
  - Khaikin et al., PCCP 2019 and 2020.
- Russian-language journals, conference abstracts and theses.
- Bayesian semi-experimental work from 2024–26.
- Several DOIs and author lists, flagged in the JSON files.
