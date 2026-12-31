# S5. Further fits and repeats

The main text names a fit in a few words. This part defines each one, with the name it has in the result files
(`*_controls.json`) and in `scripts/paper_controls.py` and `scripts/paper_prior_shape.py`. None of these fits needs a new
quantum calculation, except where a Hessian is mentioned.

## How a refit is made

Each run stores what it was fitted to: the constants and their covariance, the bond targets, the theory minimum, the shifted
minimum, and the gradient and Hessian of the shifted surface at the answer. A refit starts at the answer and moves only
along displacements that keep the point group. The energy surface is replaced by the quadratic through the stored gradient
and Hessian (`hybrid_quadratic`). The rotational constants are always computed exactly.

Four checks are made on every run, and the tables are refused if one of the last three fails:

- the hybrid refitted on its quadratic surface against the run itself (reported);
- the predicates "as run", refitted from the stored numbers, must return the stored bond error to 0.01 mÅ, with both weightings used in the run;
- the rebuilt covariance must equal the stored one to one part in 10⁶;
- the rows of the data must be those of the run.

## Priors

"Targets" are the improved bond lengths of Sec. 3.4. Bonds without a target are centred on the theory minimum.
The angle width of the fits as run is 75° per ångström of σₓ.

| name in the text | name in the files | bonds centred on | angles centred on | widths |
|---|---|---|---|---|
| hybrid, quadratic surface | `hybrid_quadratic` | the quadratic's minimum | the same | from the Hessian, Eq. (5) |
| separate predicates, as run | `me_w`, `me_w_mp2` | targets | theory minimum | σₓ; 1.5° (HF), 0.525° (B3LYP) |
| held in symmetry | `same_weights` | targets | theory minimum | the same |
| angle widths halved, doubled | `angles_half`, `angles_double` | targets | theory minimum | σₓ; the angles' times 0.5 or 2 |
| class widths | `class_widths` | targets | theory minimum | Table 3 for bonds with an offset, σₓ for the others; 1.48° (HF), 0.49° (B3LYP) |
| class widths without ammonia's angle | `class_widths_less_ammonia` | targets | theory minimum | the same with 0.98° and 0.48° |
| MP2's angles | `same_weights_mp2_angles` | MP2 minimum | MP2 minimum | as in "held in symmetry" |
| matched diagonal prior | `matched` | shifted minimum | shifted minimum | see below |
| 1(b) at the size of the errors, class offsets only | `hybrid_pool_size`, `matched_pool_size` | as the hybrid; as `matched` | the same | all widths times 10.4/20 (HF) or 3.8/7 (B3LYP) |
| each constant weighted on its own | `classic` | targets | theory minimum | as in "held in symmetry"; the data without the 0.1% floor and without correlation between species |
| the same about the uncorrected theory | `classic_theory` | theory minimum | theory minimum | the same |
| uncorrected MP2 values, tight | `practised` | MP2 minimum | MP2 minimum | 3 mÅ, 0.3° (published fits use 2 mÅ and 0.2–0.3° for values from better calculations [Dindic2021; Dindic2022; Koziol2023]) |
| no prior | `none` | – | – | only where the constants leave no bond more uncertain than 0.1 Å |
| σₓ for each distinct bond | `distinct_width` | as the hybrid | as the hybrid | the hybrid's λ, but with the average of Eq. (5) taken over distinct bonds and over displacements that keep the symmetry |
| width curve (added later, see below) | `width_curve` | as the hybrid; as "held in symmetry" | the same | all widths of either prior times 0.25, 0.35, 0.5, 0.71, 1, 1.41, 2, 2.83 and 4 |
| frequency calculation only | `one_hessian` | targets | where linear response puts them | the Hessian at the *unshifted* theory minimum, λ from Eq. (5) |
| targets before the ring step | `same_weights_unadjusted`, `one_hessian_unadjusted` | theory lengths less their offsets | as in `same_weights`, `one_hessian` | the same |

*Matched diagonal prior.* One predicate is placed on every symmetry-distinct bond and valence angle that the symmetry leaves
free (benzene's 120° angles, for instance, are not). Each is centred on the shifted minimum. Its width is the standard
deviation the surface's prior gives that coordinate, times one factor for all bonds or one for all angles. The two factors
are iterated until the prior made of these predicates has the same rms standard deviation as the surface's, for bonds and
for angles. There are usually more bonds and angles than free displacements, so the coordinates remain correlated through
geometry, although the predicates are independent. Angles above 175° get no predicate, because their derivative is not defined at
180°. If one of them has a displacement of its own, the predicates leave that displacement free and the molecule has no matched
prior. That is so for none of the 19 test molecules, and for one of the blind ones, methacrylonitrile (C–C–N 178°); every other fit
of it is made.

*Width curve.* The paper sets one σₓ per level by hand, so a reader should see what other values would have given. This curve was added on 31 December, at the suggestion of a review from outside the project and after the HF results of the main fits had been read. It carries no verdict, and σₓ was not changed because of it. The best point of the curve is chosen with the test molecules in view and is not a fair estimate of the error of either method.

*Frequency calculation only.* This asks whether the energy surface is needed at all, or only the output of an ordinary
frequency calculation. The Hessian at the theory minimum is kept fixed, and the centre is moved along the displacements that
cost least energy until the bonds have their targets.

## Data weights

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
electronic term. A constant the source does not print is left out.

The table gives for each molecule the number of constants used, the largest miss of the reference structure (its rigid
constants against the corrected ones), the largest change of a bond when the constants alone are fitted, and χ² of that fit
with its degrees of freedom. The fit of the constants alone uses the full data, also for the reduced sets. A molecule for
which that change exceeds 0.5 mÅ is left out of a second average.

## The simulation behind "What to expect"

The simulation is linear: true structures are drawn around the hybrid's own centre, errors of the constants are added, and
every prior is fitted to the same draw. It uses the stored weights and Hessians and no score (4000 draws per case).

- *True structures* follow the inverse Hessian, the matched diagonal prior, or independent errors with the class widths. In the first two cases their size is set so that the bonds err by 10.4 mÅ (HF), 3.8 mÅ (B3LYP) or, for MP2 targets, 5 mÅ (assumed).
- *Errors of the constants* follow Eq. (7), the shared-error weights, or are zero.
- *The rule* is applied to each simulated study with the t interval alone. The study itself takes the wider of the t interval and a bootstrap, so real intervals can only be wider.

Two things are left out. The predicates that may leave the plane cannot be simulated along symmetric displacements, and the
versions with MP2's angles are not included. The simulated chance of a decision is therefore an upper bound.

## The correlation test (Sec. 3.10)

*Coordinates.* A molecule with k symmetry-allowed displacements gets k coordinates: all distinct bonds, then one angle at a
time, always the one with the largest share of its prior variance not yet fixed by those taken.

*Model.* The errors, each divided by the prior's standard deviation, are normal with the correlations of Rᵗ. Each of five
kinds of coordinate has one free width factor, and each of the two kinds of angle one free common error in degrees. For every
t from 0 to 3 in steps of 0.1 the factors and common errors take their most likely values. The estimate is the t of highest likelihood.

*Interval.* For each t on that grid, 400 sets of errors are simulated with that t and refitted. A t belongs to the 95%
interval if the likelihood ratio of the real errors is not among the largest 5% of the simulated ones. Width factors and
common errors only rescale and shift the errors, so the distribution does not depend on them.

*Errors that follow by construction.* If the bonds miss their targets independently and the angles go to the minimum of
the surface for those bonds, moved by independent forces of their own, the same estimate is made on 400 simulated sets, with
the fitted width factors. That gives the "about 1.7" of the text.

*Repeats*, each changing one thing:

- with ammonia and dioxirane;
- without common errors of the angles;
- with the angles chosen by the displacements of the atoms instead of the prior's variance;
- with one width for each kind of coordinate instead of the prior's own;
- without bonds whose reference is uncertain by more than 0.5 mÅ;
- without allene, whose two equal ends the program finds as C₂ᵥ and counts apart;
- ⟨at PBE0/def2-TZVP, with class offsets made from its own minima of the same pool⟩.
