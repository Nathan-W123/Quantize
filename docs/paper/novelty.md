# Novelty review: the quantum energy surface as the prior in a rotational-constant fit

Done 2026-12-29: about 50 searches and fetches over two passes. The 18 references are in
[`literature_refs.json`](literature_refs.json), each with how far it was read: six in full (or
through a summarising reader), the rest abstract or snippet level.

## Verdict

The exact method is new, but the idea is not.

We found no published work that fits isotopologue equilibrium rotational constants with a cheap
quantum level's energy surface as the prior, its gradient and Hessian recomputed along the fit, and
that tilts the surface to remove the level's known bond-length bias.

Ab initio regularisers in gas-phase structure fits are more than 25 years old, though, so the
claim has to be narrower than "an energy prior":

> **Claim.** One cheap calculation sets a fully correlated, tuning-free prior covariance on every
> coordinate (the Hessian, not hand-chosen predicate widths), centred on a bias-corrected minimum
> (the tilt). It needs no calibration when the tilt targets come from MP2.

Do not claim the first gas-phase quantum refinement, or an anharmonic energy prior.

## Closest work and how this differs

**Moscow regularisation school.** Kochikov, Tarasov, Kuramshina, Yagola, Spiridonov; J. Mol.
Struct. 1998, 1999, 2000, 2001. The 2017 Kuramshina & Yagola review was read in full.
- What they did: fitted the geometry and the force field together to electron diffraction,
  infrared and microwave data, with a Tikhonov term α(‖F − F₀‖² + ‖R − R₀‖²) toward the ab initio
  force field F₀ and geometry R₀.
- How ours differs:
  - their geometry term is a Euclidean distance to the ab initio minimum, while ours is weighted
    by the Hessian;
  - their F₀ is a target for the fitted force field, while ours supplies fixed corrections with
    widths;
  - they have no bias tilt;
  - they choose α by the discrepancy principle, while ours is checked by bootstrap.
- Still unread: the 1998–2001 originals. If their geometry norm is weighted by the Hessian, this
  is the most damaging prior art. Read them before submitting.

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
- How ours differs: Ryde keeps the level's systematic errors on purpose; our tilt removes them.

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

- The Kochikov originals, SARACEN 1996, Vishnevskiy 2012 in full, and the Demaison & Vogt book.
- Russian-language journals, conference abstracts and theses.
- Bayesian semi-experimental work from 2024–26.
- Several DOIs and author lists, flagged in the JSON file.
