# S5. Further fits and repeats

The main text names a fit in a few words. This part defines each one, with the name it has in the result files
(`*_controls.json`) and in `scripts/paper_controls.py` and `scripts/paper_prior_shape.py`. None of these fits needs a new
quantum calculation, except where a Hessian is mentioned. It also says what each outcome of the main comparison would mean, and what
simulations say the comparisons and the correlation test can show. Section, equation and table numbers without an S are those of the paper.

## How a refit is made

Each run stores what it was fitted to: the constants and their covariance, the bond targets, the theory minimum, the shifted
minimum, and the gradient and Hessian of the shifted surface at the answer. A refit starts at the answer and moves only
along displacements that keep the point group. The energy surface is replaced by the quadratic through the stored gradient
and Hessian (`hybrid_quadratic`). The rotational constants are always computed exactly.
Every refit is brought to its minimum and refused if it does not get there (S4).

So only the fits with the weights of Eq. (7) minimise Eq. (1) on the real surface. With other data weights, corrections or centres
the expansion at the hybrid's answer stands in for it. ⟨pending: how closely the expansion follows the real surface, for the two molecules that move most⟩
All fits use the constants of Eq. (6), and all fits within a comparison the same data weights and bond targets.

Four checks are made on every run, and the tables are refused if one of the last three fails:

- the hybrid refitted on its quadratic surface against the run itself (reported);
- the predicates "as run", refitted from the stored numbers, must return the stored bond error to 0.01 mÅ, with both weightings used in the run;
- the rebuilt covariance must equal the stored one to one part in 10⁶;
- the rows of the data must be those of the run.

## The bond targets

*The step that closes the rings.* The theory lengths less their class offsets seldom close a ring at the theory's angles, so a least-squares step
reconciles the two, with weights of 0.02 Å per degree (Sec. 3.4). That step is not innocent. In thiophene and thiazole at HF, where the C–S offset
is large, it takes about 14 mÅ of the 80 mÅ offset back and moves the opposite C–C or C–N bond by 20 mÅ; elsewhere it moves a target by at most
5 mÅ at HF and, everywhere, by at most 4 mÅ at B3LYP (S1). On average it changes their error by less than 0.1 mÅ (Table 1). We kept it, because it
is the program's, and repeat the fits with the targets before it.

*What the offsets leave.* On average the errors left after the offsets are 1.4 to 2.8 times smaller than σₓ (Table 1), but they differ fivefold
between kinds of bond (Table 2). At HF the error varies strongly within a class: in thiophene and thiazole the short ring bonds are still
19–21 mÅ too short after the offsets and the long ones 25–27 mÅ too long. For C–S the error left is as large as σₓ, mostly because C=S and C–S
share an offset (thioketene ends 35 mÅ too short at HF and 10 at B3LYP).

## Priors

"Targets" are the improved bond lengths of Sec. 3.4. Bonds without a target are centred on the theory minimum.
The angle width of the fits as run is 75° per ångström of σₓ.

*Table S5.1. Every prior. The fits that carry the argument are also in Table 3.*

| name in the text | name in the files | bonds centred on | angles centred on | widths |
|---|---|---|---|---|
| hybrid, quadratic surface | `hybrid_quadratic` | the quadratic's minimum | the same | from the Hessian, Eq. (5) |
| separate predicates, as run | `me_w`, `me_w_mp2` | targets | theory minimum | σₓ; 1.5° (HF), 0.525° (B3LYP) |
| held in symmetry | `same_weights` | targets | theory minimum | the same |
| angle widths halved, doubled | `angles_half`, `angles_double` | targets | theory minimum | σₓ; the angles' times 0.5 or 2 |
| class widths | `class_widths` | targets | theory minimum | Table 2 for bonds with an offset, σₓ for the others; 1.48° (HF), 0.49° (B3LYP) |
| class widths without ammonia's angle | `class_widths_less_ammonia` | targets | theory minimum | the same with 0.98° and 0.48° |
| MP2's angles | `same_weights_mp2_angles` | MP2 minimum | MP2 minimum | as in "held in symmetry"; for the parent alone the MP2 minimum is read from the single-substitution run |
| matched diagonal prior | `matched` | shifted minimum | shifted minimum | see below |
| 2(b) at the size of the errors, class offsets only | `hybrid_pool_size`, `matched_pool_size` | as the hybrid; as `matched` | the same | all widths times 10.4/20 (HF) or 3.8/7 (B3LYP) |
| each constant weighted on its own | `classic` | targets | theory minimum | as in "held in symmetry"; the data without the 0.1% floor and without correlation between species |
| the same about the uncorrected theory | `classic_theory` | theory minimum | theory minimum | the same |
| uncorrected MP2 values, tight | `practised` | MP2 minimum | MP2 minimum | 3 mÅ, 0.3° (published fits use 2 mÅ and 0.2–0.3° for values from better calculations [Dindic2021; Dindic2022; Koziol2023]) |
| no prior | `none` | – | – | only where the constants leave no bond more uncertain than 0.1 Å |
| σₓ for each distinct bond | `distinct_width` | as the hybrid | as the hybrid | the hybrid's λ, but with the average of Eq. (5) taken over distinct bonds and over displacements that keep the symmetry |
| width curve (added later, see below) | `width_curve` | as the hybrid; as "held in symmetry" | the same | all widths of either prior times 0.25, 0.35, 0.5, 0.71, 1, 1.41, 2, 2.83 and 4 |
| frequency calculation only | `one_hessian` | targets | where linear response puts them | the Hessian at the *unshifted* theory minimum, λ from Eq. (5) |
| targets before the ring step | `same_weights_unadjusted`, `one_hessian_unadjusted` | theory lengths less their offsets | as in `same_weights`, `one_hessian` | the same |

*Separate predicates.* The predicates are the bonds and those angles listed with the reference structure, not every angle. The hybrid
differs from them in more than correlation: in the angles' centres, in the angles' widths, and in narrower widths for stiff bonds and for
sets of equivalent ones (Sec. 2.4). S1 gives the result with the angle widths halved and doubled. Besides the fit as run there are three versions:

- *Held in symmetry.* As run, the fit ties equivalent bonds and angles together but may leave the plane of a planar molecule. Angle
  predicates of one degree resist puckering only weakly, so errors in the constants can be absorbed that way. No analyst would accept such
  a structure, so the version held in symmetry is the main one.
  It also ends at a well-defined minimum, which the version as run does not always reach: nothing but the constants resists a turn of the methyl groups in dimethyl ether, and
  at HF with single substitution the fit as run stopped after 4000 evaluations while it was still moving (bond error 6.36 mÅ where it stopped, 6.42 after 200 Newton steps more, 5.33 in symmetry).
- *Class widths.* Whoever takes offsets from a reference pool can take the scatter around them as well. Each bond gets the error left for
  its kind in Table 2, and the angles the rms error of the pool's theory minima. At HF more than half of that squared angle error comes from
  ammonia, hence the repeat without it. This uses only what the offsets use.
- *MP2's angles.* With MP2 targets the analyst has the angles of the MP2 minimum as well.

*Table S5.2. Separate predicates as run and held in symmetry, Eq. (7): mean bond error in mÅ, and the difference hybrid minus predicates with its 95% and adjusted (99.2%) interval. Single: single substitution.*

| data, level | targets | as run | in symmetry | difference from as run | difference from in symmetry |
|---|---|---:|---:|---|---|
| parent, HF | class offsets | 7.80 | 7.87 | −0.93 (−2.19 to 0.33; −2.71 to 0.85) | −1.00 (−2.26 to 0.25; −2.78 to 0.78) |
| parent, HF | MP2 | 4.51 | 4.83 | −0.26 (−1.62 to 1.10; −2.18 to 1.67) | −0.58 (−1.86 to 0.71; −2.40 to 1.24) |
| single, HF | class offsets | 6.54 | 6.54 | −0.88 (−1.94 to 0.18; −2.38 to 0.63) | −0.88 (−1.87 to 0.12; −2.29 to 0.54) |
| single, HF | MP2 | 4.31 | 4.45 | −0.63 (−1.69 to 0.44; −2.14 to 0.89) | −0.76 (−1.78 to 0.26; −2.20 to 0.68) |
| full, HF | class offsets | 4.72 | 4.75 | −0.89 (−1.93 to 0.14; −2.36 to 0.57) | −0.92 (−1.95 to 0.11; −2.38 to 0.53) |
| full, HF | MP2 | 3.40 | 3.47 | −0.73 (−1.61 to 0.15; −1.97 to 0.51) | −0.80 (−1.67 to 0.06; −2.03 to 0.42) |
| full, B3LYP | class offsets | 2.05 | 1.89 | −0.46 (−0.86 to −0.06; −1.03 to 0.11) | −0.30 (−0.59 to −0.01; −0.71 to 0.11) |
| full, B3LYP | MP2 | 2.28 | 2.02 | 0.39 (−0.22 to 0.99; −0.47 to 1.24) | 0.64 (0.12 to 1.17; −0.10 to 1.38) |

One molecule changes by more than 2 mÅ: aziridine at B3LYP (2.5 mÅ). ⟨pending: the sparse sets at B3LYP; the version as run with shared-error weights and with MP2's angles⟩

*Matched diagonal prior.* This is question 2(b). It removes those differences as far as separate predicates can.
One predicate is placed on every symmetry-distinct bond and valence angle that the symmetry leaves
free (benzene's 120° angles, for instance, are not). Each is centred on the shifted minimum. Its width is the standard
deviation the surface's prior gives that coordinate, times one factor for all bonds or one for all angles. The two factors
are iterated until the prior made of these predicates has the same rms standard deviation as the surface's, for bonds and
for angles. There are usually more bonds and angles than free displacements, so the coordinates remain correlated through
geometry, although the predicates are independent. Angles above 175° get no predicate, because their derivative is not defined at
180°. If one of them has a displacement of its own, the predicates leave that displacement free and the molecule has no matched
prior. That is so for none of the 19 test molecules, and for one of the blind ones, methacrylonitrile (C–C–N 178°); every other fit
of it is made.

The two priors of 2(b) still have much in common. Over six test molecules at HF ⟨pending: all molecules⟩ the rms correlation is 0.06 between two
bonds, 0.12 between a bond and an angle and 0.30 between two angles for the hybrid, and 0.03, 0.08 and 0.29 for the matched prior, because
ring angles depend on one another. 2(b) therefore tests only what correlation the Hessian adds. With class offsets σₓ is about twice the
errors left in the reference pool, so both priors are also compared at the size of those errors (10.4 and 3.8 mÅ), where a prior matters
more. For MP2 targets there is no such pool.

*Width curve.* The paper sets one σₓ per level by hand, so a reader should see what other values would have given. This curve was added on 31 December, at the suggestion of a review from outside the project and after the HF results of the main fits had been read. It carries no verdict, and σₓ was not changed because of it. ⟨pending: the curve, with both weightings⟩ The best point of the curve is chosen with the test molecules in view and is not a fair estimate of the error of either method.

*Frequency calculation only.* This asks whether the energy surface is needed at all, or only the output of an ordinary
frequency calculation. The Hessian at the theory minimum is kept fixed, and the centre is moved along the displacements that
cost least energy until the bonds have their targets.

## Fits with held parameters

A common practice is to hold some bonds or angles at computed or transferred values and to take the others from the constants alone
[Piccardo2015]. Neither kind of fit in the main comparison does that, so two such fits stand beside them. Here "held" means fixed at a value;
"held in symmetry" above means something else.

*Table S5.3. Fits with held parameters. The constants alone decide everything that is not held.*

| name in the text | name in the files | held at computed values |
|---|---|---|
| bonds and angles with hydrogen held at computed values | `held_hydrogen` | every distinct bond and angle that involves hydrogen |
| all other angles held too | `held_angles` | the same, and every other distinct angle |

*Values.* A held parameter stays exactly at the value on which the separate predicates are centred; the fit has no term for it. A bond stays at its target, or, if it has none,
at the length in the level's own minimum. An angle stays at its value in that minimum, also when the targets are MP2's. The target of a
bond that is not held is not used. Angles above 175° are not on the list, as in the matched diagonal prior.

*Weights.* Eq. (7), the shared-error weights, and each constant weighted on its own, without the 0.1% floor and the correlation between
isotopologues. With the last one the hybrid beside it keeps Eq. (7).

*Which molecules.* The fits exist only for molecules whose constants then fix every bond to better than 0.1 Å, the limit also used for the
fit without a prior. The hybrid is averaged over the same molecules, so with the parent alone its mean is not the one in Table 6. The
constants allow the fits for all 17 molecules with single substitution, for all 18 with the full data, and with the parent alone for 10 of 17 (11 when all angles are held).
Sulfur dioxide, the one test molecule without hydrogen, has no fit of the first kind; it is in none of the averages over fits anyway.

*Less is left free than the names suggest.* The three angles around an atom that lies in one plane with its neighbours add up to 360°. Where one of the
neighbours is a hydrogen, holding the two angles with it holds the third as well, and small rings tie their angles together in a similar way. To
first order the two definitions therefore hold the same thing in 12 of the 18 molecules; they differ in oxazole, thiazole, 1,2,4-triazole, maleic anhydride, hydrazoic acid and dimethyl ether.
The constants then decide 1 to 5 displacements per molecule with the first definition and 1 to 3 with the second (counted on the reference structures). In a ring whose angles are
all held, the bonds are no longer independent either: pyridine has three distinct ring bonds and two displacements left, aziridine two and one.

*Why and when.* These fits were added on 2 January 2027, because holding parameters is common practice and a reader will ask for the
comparison. By then the HF and B3LYP results with the full data and the HF results with sparse data had been read (S6). The definition was
written down before any of these fits had been made on a real run; only the numbers of molecules given above were known. The fits carry no
verdict and change neither the rule of Sec. 3.9 nor its six comparisons.

*Table S5.4. Fits with held parameters, Eq. (7): mean (median) bond error in mÅ, and the hybrid over the same molecules.*

| data, level | molecules | class offsets: hydrogen held | hybrid | MP2 targets: hydrogen held | hybrid |
|---|---:|---:|---:|---:|---:|
| parent, HF | 10 | 8.2 (6.8) | 5.0 (4.2) | 8.5 (6.0) | 3.2 (2.2) |
| single, HF | 17 | 10.2 (7.1) | 5.7 (4.3) | 9.9 (7.1) | 3.7 (2.4) |
| full, HF | 18 | 13.1 (8.4) | 3.8 (2.2) | 11.5 (8.4) | 2.7 (1.9) |
| full, B3LYP | 18 | 4.6 (2.5) | 1.6 (1.2) | 4.5 (2.1) | 2.7 (2.1) |

| data, level | molecules | class offsets: all angles held too | hybrid | MP2 targets: all angles held too | hybrid |
|---|---:|---:|---:|---:|---:|
| parent, HF | 11 | 18.5 (7.3) | 5.9 (4.5) | 32.7 (7.1) | 3.6 (2.6) |
| single, HF | 17 | 12.3 (7.7) | 5.7 (4.3) | 12.5 (10.7) | 3.7 (2.4) |
| full, HF | 18 | 13.6 (9.7) | 3.8 (2.2) | 13.7 (10.6) | 2.7 (1.9) |
| full, B3LYP | 18 | 5.7 (2.8) | 1.6 (1.2) | 5.0 (1.9) | 2.7 (2.1) |

A few molecules make the means: with the parent alone and all angles held one molecule is 119 mÅ off with class offsets and 273 mÅ with MP2 targets. By the median the hybrid is ahead everywhere but for MP2 targets at B3LYP, where the two are level. ⟨pending: the sparse sets at B3LYP⟩

An analyst may well hold better values than ours, which come from the class offsets, from MP2/cc-pVTZ or, for the angles, from an HF or B3LYP
minimum. And a fit of this kind treats the held values as exact: their errors go into the other bonds, and its standard deviations do not show them.

## Data weights

*Table S5.5. Every weighting of the constants.*

| name in the text | name in the files | covariance |
|---|---|---|
| Eq. (7) | `0.1%` | Eq. (7), independent part at least 0.1% |
| Eq. (7) with a lower floor | `0.03%`, `0.01%` | the same with 0.03% or 0.01% |
| shared-error weights | `shared` | 0.1% common to all species along each principal axis of the parent; independent 0.01%, or 0.03% with deuterium |
| the same, smaller independent part | `shared, 0.001%` | independent 0.001%, or 0.03% with deuterium |
| published corrections | `published` | 0.01% common; independent 0.001%, or 0.005% with deuterium |
| without the electronic term | `no electronic` | Eq. (7); the constants without ΔB_el |
| A and B only | `A and B` | Eq. (7); planar molecules, without C |

In the shared-error weights the common error of a constant is spread over the parent's axes by the squared cosines between
that species' principal axes and the parent's. Without a turn of the axes, each constant takes the error of its own axis.
In Eq. (7) the floor replaces a smaller measurement uncertainty; in the other weights the measurement uncertainty is added to the independent part.

Tables 6 and 8 also show, without a verdict, separate predicates with each constant weighted on its own, without the 0.1% floor and the
correlation between isotopologues (`me` and `me_mp2` as run, `classic` in symmetry). That is closer to common practice, where the weights of
the constants are often found by iteration [Dindic2021; Koziol2023].

## Repeats of the main comparison

Each gives a mean difference with its 95% interval, for the predicates held in symmetry and Eq. (7), in all six comparisons
unless stated otherwise. None can change the outcome of the rule in Sec. 3.9.

- Without the electronic term.
- Planar molecules only, fitted to A and B.
- With the targets before the step that closes the rings (class offsets, both weightings). The surface was shifted to the targets after that step, so here the hybrid is represented by the frequency calculation only, whose centre can be moved to either.
- Without the most influential molecule, the one whose difference lies farthest from the mean.
- Without the six molecules whose sources print two structures more than 0.5 mÅ apart (Sec. 5.3).
- With formaldehyde scored against its experimental structure.

## Published corrections

Twelve test molecules have sources that print CCSD(T) corrections for every species we fit (`published_corrections.json`).
The constants are then the measured ones plus the printed vibrational correction, any further printed term and our
electronic term. A constant the source does not print is left out. These fits show how the priors behave under tight constants, not what an
analyst with such corrections would do, who would then also have the CCSD(T) geometry and Hessian and so a better prior.

A reference can judge such a fit only if the constants agree with it. We therefore fit the constants alone, with all species, and see how far the
bonds move from the reference: at most 0.3 mÅ, except 0.7 mÅ for 1,2,4-triazole ⟨pending: final values⟩. S2 lists them for the twelve molecules.

The table gives for each molecule the number of constants used, the largest miss of the reference structure (its rigid
constants against the corrected ones), the largest change of a bond when the constants alone are fitted, and χ² of that fit
with its degrees of freedom. The fit of the constants alone uses the full data, also for the sparse sets. A molecule for
which that change exceeds 0.5 mÅ is left out of a second average.

## How the stated uncertainties are judged (Sec. 3.11)

For each distinct bond z = (fitted − reference)/(reported standard deviation), pooled over molecules. The reference's own uncertainty is not
included. Stated uncertainties that match the errors give an rms z near 1. In earlier versions it was mostly near 0.5 (S6), so the stated
uncertainties were about twice the errors. Table 11 gives the rms z for all bonds and by kind of bond, each with the number of bonds and molecules
and the 95% range a perfectly calibrated fit would show.

## What follows from each outcome

The advice for each outcome of the rule in Sec. 3.9 was fixed on 30 December 2026, before the results (S6). We take 1 mÅ as the smallest
difference that matters here, because the published structures of one molecule differ by that much (0.6–1.3 mÅ for six test molecules, Sec. 5.3).

*Table S5.6. Advice, for inexpensive levels and constants trusted to about 0.1%.*

| outcome | advice |
|---|---|
| more accurate | use the hybrid fit |
| less accurate, or one version named as better | use separate predicates, in that version |
| undecided, no version allows more than 1 mÅ | the choice does not matter; separate predicates are simpler and need no special program |
| undecided, some version allows more than 1 mÅ | no advice; more molecules or better weights are needed |

## What to expect: the simulations

We simulated the comparisons with the constants and weights of this study, drawing true structures around the hybrid's own centre with
errors of the size left in the pool (10.4 and 3.8 mÅ; 5 mÅ assumed for MP2 targets). The simulations use no score. The numbers here come from
model Hessians or from the first six molecules ⟨pending: all molecules⟩. They were written down before any comparison of the final runs was
read. The simulation with all molecules was meant to run before that as well, but had not.

- With sparse data: ⟨pending: the chance of a decision and the expected limit, for single substitution⟩
- With full data the rule will almost never decide: in at most 0.1% of simulated studies, whichever prior is the true one. The answer to
  2(a) will therefore be a limit. In the main version it should lie near 1.3 mÅ at HF and 0.6 mÅ at B3LYP, or 20–35% of the predicates'
  error; the version that allows most, near 4 and 1 mÅ.
- If the inverse Hessian were the right covariance, the hybrid would beat predicates of one uniform width by 7–10%. Most of that comes from
  centres and widths, not from correlation. If instead the errors are independent with the sizes of Table 2, predicates with class widths are
  the best prior, but even then the hybrid would be named as worse in only about 16% (HF) and 28% (B3LYP) of studies.
- In 2(b) the expected difference is within 1% either way at the hybrid's widths, and within 3% at the size of the errors.

So "undecided" will not show that the priors are equally good, nor that the Hessian is wrong. It limits how much the choice can matter for
molecules like these.

*How it is done.* The simulation is linear: true structures are drawn around the hybrid's own centre, errors of the constants are added, and
every prior is fitted to the same draw. It uses the stored weights and Hessians and no score (4000 draws per case).

- *True structures* follow the inverse Hessian, the matched diagonal prior, or independent errors with the class widths. In the first two cases their size is set so that the bonds err by 10.4 mÅ (HF), 3.8 mÅ (B3LYP) or, for MP2 targets, 5 mÅ (assumed).
- *Errors of the constants* follow Eq. (7), the shared-error weights, or are zero.
- *The rule* is applied to each simulated study with the t interval alone. The study itself takes the wider of the t interval and a bootstrap, so real intervals can only be wider.

Two things are left out. The predicates that may leave the plane cannot be simulated along symmetric displacements, and the
versions with MP2's angles are not included. The simulated chance of a decision is therefore an upper bound.

## The correlation test (Sec. 3.10)

*Coordinates.* A molecule with k symmetry-allowed displacements gets k coordinates: all distinct bonds, then one angle at a
time, always the one with the largest share of its prior variance not yet fixed by those taken.

*Molecules.* The pool has 23 molecules from Ref. [Piccardo2015] that appear in no fit of the paper. Two errors in it were known to be extreme
before the test was designed: ammonia's angle, which HF makes too flat by 9°, and the O–O bond of dioxirane. The main version leaves both
molecules out, which leaves 21.

*Model.* The errors, each divided by the prior's standard deviation, are normal with the correlations of Rᵗ. Two things the Hessian cannot know are left free. Each of five
kinds of coordinate (bonds to H; other bonds among C, N and O; bonds to other elements; angles with an H end; other angles) has one free
width factor, as in scaled quantum-mechanical force fields, because widths differ between kinds of bond (Table 2). Each of the two kinds of
angle has one free common error in degrees: a level may get all angles of one kind wrong in the same direction, and the offsets remove such
an error from the bonds, but nothing removes it from the angles. For every
t from 0 to 3 in steps of 0.1 the factors and common errors take their most likely values. The estimate is the t of highest likelihood.

*Interval.* For each t on that grid, 400 sets of errors are simulated with that t and refitted. A t belongs to the 95%
interval if the likelihood ratio of the real errors is not among the largest 5% of the simulated ones. Width factors and
common errors only rescale and shift the errors, so the distribution does not depend on them.

*Errors that follow by construction.* If the bonds miss their targets independently and the angles go to the minimum of
the surface for those bonds, moved by independent forces of their own, the same estimate is made on 400 simulated sets, with
the fitted width factors. With model force fields that gives about 1.7, the last row of Table S5.7.

*Table S5.7. What the test can tell apart: 1000 simulated studies for each truth, with model force fields for 21 molecules and 179 bonds and angles. ⟨pending: the calculated force fields⟩*

| if the truth is | estimated t: median (95% range) | its interval excludes 0 | excludes 1 | excludes 2 |
|---|---:|---:|---:|---:|
| independent errors, t = 0 | 0.0 (0.0–0.7) | – | 82% | 100% |
| the inverse Hessian, t = 1 | 1.1 (0.4–1.8) | 90% | – | 81% |
| independent forces, t = 2 | 2.1 (1.5–2.8) | 100% | 90% | – |
| independent bond errors that the angles follow (Sec. 2.2) | 1.7 (1.1–2.3) | 100% | 52% | 18% |

*How to read t.* An interval that contains 1 is compatible with the prior's correlations; it supports them only if it also excludes 0. Even
then it does not say where they come from, because errors of the bond targets that have nothing to do with the surface give t near 1.7 by
themselves, and the test can seldom tell that case from t = 2.

*What pulls t down*, towards 1 when the truth is 2: errors of the references, and widths that differ within one kind. In simulations with
t = 2, reference errors of a third of a width leave 2 in the interval in 75% of studies instead of 95%, and widths that vary by 30% in 87%.

*The bonds alone* say almost nothing about t, so the answer is mainly about bonds with angles and angles with each other.

*Repeats*, each changing one thing:

- with ammonia and dioxirane;
- without common errors of the angles;
- with the angles chosen by the displacements of the atoms instead of the prior's variance;
- with one width for each kind of coordinate instead of the prior's own;
- without bonds whose reference is uncertain by more than 0.5 mÅ;
- without allene, whose two equal ends the program finds as C₂ᵥ and counts apart;
- ⟨at PBE0/def2-TZVP, with class offsets made from its own minima of the same pool⟩.
