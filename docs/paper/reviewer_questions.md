# Questions a reviewer will probably ask, with honest answers

For the author's preparation, not for submission. Brought up to date on 2 January 2027. Answers that need the
final runs are marked ⟨results⟩. Section numbers are those of `draft.md`.

## The ones most likely to decide the outcome

**1. What is new? Offset forces, quantum refinement and corrected predicates all exist.**
All three do, and Sec. 1 says so (Fogarasi 1992; Ryde 2002, 2003; Sigfridsson 2002; Ceselin 2021). What we did not find is a fit
to rotational constants whose prior covariance is the inverse Hessian of one cheap calculation, or a controlled test of
whether that helps. The application and the test are the contribution, whichever way it comes out, together with the measurement of how the errors of a cheap surface are correlated
(Sec. 3.10), for which we found no earlier example. That a correlated prior is *possible* is not new: mixed estimation has allowed any covariance since
Theil and Goldberger, and the field's own reviews are said to print it (Demaison 2007, Sec. 4.5, to be read).
*Weak spot:* the 1998–2001 papers of the Moscow group have not been read in the original. One of them (Kochikov 1999)
should be, before submission.

**2. Your comparison does not isolate the prior.**
Correct for questions 1 and 2(a), and Sec. 3.7 lists the differences. Question 2(b), the matched diagonal prior, removes most of them, but average
bond errors cannot settle it: the difference expected there is below 1%, and still small when both priors are narrowed to the size of the errors. That is why question 3 is measured without rotational data (Sec. 3.10). ⟨results⟩

**3. Nobody weights rotational data like that. A 0.1% floor throws the data away.**
It does blunt them: with it, the constants alone fix a bond only to about 15 mÅ (median). It is there because the cheap
corrections are not good to a part in 10⁴. Every method compared has the same floor. All fits are repeated with errors shared between
isotopologues, and nothing is called more accurate unless both weightings agree. *You knew better weightings.* Yes: S6 lists them, some with half the error at B3LYP. They were tuned while looking at these molecules, and need a second level of theory. ⟨results⟩

**4. You developed the program on the test set.**
Partly true. S6 gives the dates and the numbers. No parameter was fitted to those molecules, but choices were kept after looking at them.
The rule for the comparison was written before the final runs, with some earlier results already seen, and the paper says which.

**5. Why not simply run a better calculation?**
For a single small molecule that is the better way to get a structure, and the paper does not claim otherwise. The marker level, CCSD(T)/cc-pVTZ, shows the cost.
A double-hybrid level would be the fair competitor at the cost of our MP2 step. We have not run it. *This is a real gap.*

**5a. You derive that independent force errors give H⁺FH⁺, and then test H⁺.**
Yes. The inverse Hessian is what the fit uses, because the energy itself is the prior. Sec. 3.10 measures which pattern the errors follow, and t = 2 is
the other candidate. No fit with it is reported, because the comparisons were fixed first; Sec. 5.3 says so and leaves it for later. A value of t near 1.7 to 2 would not
show by itself that forces are the cause: errors of the bond targets that the angles follow give about 1.7 too. ⟨results⟩

**5b. Sparse data became the main question only after you had seen the full-data results.**
Yes, on 31 December 2026, and S6 says so. The HF results with the full data had been read and were undecided. No sparse-data run of the final version had started,
and the only comparison with separate predicates on sparse data that we knew, formaldehyde at HF, had gone against the hybrid. The sets, the rule and the six comparisons that can be decided were fixed on 29 and 30 December and did not change.

**5c. Why not simply hold the C–H bonds at computed values, as is usual?**
Such fits now stand beside the others: bonds and angles with hydrogen held at computed values, in a second version all other angles too, and the rest from the
constants alone (S5). They are not the main comparison for two reasons. Holding treats the values as exact, so their errors go into the other bonds and the stated
uncertainties do not show them. And the constants must then fix all the rest: with the parent alone that works for 10 of 17 molecules, with single substitution for
all 17. *How do they do?* Worst of all fits: 10.2 and 12.3 mÅ with single substitution at HF against 5.7 for the hybrid, 13.1 and 13.6 against 3.8 with the full data. A few molecules make these means (medians 7.1 and 7.7 against 4.3), and our held angles are HF's. *Even with good C–H bonds?* Yes: with MP2's bonds and HF's angles held it is 9.9 mÅ. *You added this late.* Yes, on 2 January 2027, after the HF results and the B3LYP results with the full data had been read. The definition was
written before any such fit had been made on a real run, and it carries no verdict. *Two things to know:* in 12 of 18 molecules the two versions hold the same thing, because angles around one atom depend on one
another; and our held values come from the offsets, from MP2/cc-pVTZ or from a cheap minimum, where an analyst might have better ones.

**5d. If I can afford an MP2 minimum, why would I need your fit?**
At HF you would not: separate predicates on MP2's bonds *and* angles are more accurate than the hybrid, by 1.5 mÅ with the parent alone and 1.3 mÅ with single substitution (Sec. 4.1), and they take seconds.
The hybrid takes only bond lengths from MP2; its angles come from the cheap surface. A hybrid whose surface is also moved to MP2's angles was not tried, because it would have been designed after seeing this result. With shared-error weights the gap is not clear in the sparse case (0.5 mÅ, −0.3 to 1.3) and gone with the full data. ⟨B3LYP⟩

## Method

**6. Why these two levels?** They are cheap and have large, regular errors, which makes the prior matter. They are not recommended
levels for structures. Nothing here shows what happens at a better level.

**7. Why is σₓ 20 and 7 mÅ, when the errors after the offsets are about 10 and 4?** They were set early as round numbers and
left alone. Narrowing them would fit a second quantity to the same molecules. A narrower prior was tried in December and gave
worse structures on ten of the test molecules and better ones on four of five others. The stated uncertainties come out about twice too large as a result, as earlier versions already showed (rms z 0.51 and 0.46).
The rival with class widths shows what better widths would give. ⟨results⟩

**8. Are thermal displacements on the surface a sensible model for the errors of the method?** That is the assumption under test.
Sec. 3.10 measures one number, t, on 21 molecules with no rotational data in it: 0 for independent errors, 1 for the inverse Hessian, 2 for independent force errors. Its interval is expected to be about ±0.6 wide and to rule out a wrong case about nine times in ten.
Part of the correlation is there by construction, because the angles follow the bonds on the surface; that alone gives t near 1.7, and the test can seldom tell it from 2. A result near 1 would mean compatible, not proven. ⟨results⟩
The widths are a separate matter, and there the answer is already known: the prior gives all kinds of bond nearly the same width, while their errors differ fivefold (Table 2).

**9. Your separate predicates let a planar molecule pucker.** They do, and we found it ourselves. Nothing is called more accurate unless it holds against the version as run and against the one held flat.

**10. The corrections come from HF/6-31G?** Yes, or from B3LYP/6-31G(d). It is the largest departure from normal practice and the
weakest physical input. The inertial defects in S2 show how good they are.

**11. Is the electronic term included?** Yes, from g tensors computed at B3LYP/6-31G(d). It matters for thioformaldehyde (0.30% of A), ozone (0.22%)
and formaldehyde (0.16%). The fits are repeated without it. The program's default leaves it out, so a plain run does not repeat the paper's numbers; the benchmark script's setting does.

**12. Is the program's default the method of the paper?** Not quite. The default projects a step that was solved in the full space, and when an
isotopologue breaks the symmetry it can stop up to 0.7 mÅ short. The paper's runs take the exact step.

## Data and statistics

**13. Eighteen molecules is few.** Yes. With full data the rule can almost never name a winner, and that was said in advance (S5, the simulations). What the paper gives is a limit on the difference, expected near 1.3 mÅ at HF and 0.6 mÅ at B3LYP in the main version and wider over all versions. What we advise for each outcome was written down before the results, with 1 mÅ as the smallest difference that matters (S5).

**14. Your references come from the same constants you fit.** Yes, so the test is whether cheap corrections and generic weights
recover the published structure, not whether the measurements are right. The sparse sets test it with most constants withheld.

**15. Six comparisons and no correction?** The rule uses intervals adjusted for six.

**16. Which analyses were added later?** S6 lists every version of the rules with its commit and what was known then. No comparison from the final runs had been read.
Two analyses came after results had been read, and neither carries a verdict: the curve over σₓ (31 December) and the fits with held parameters (2 January).
*Why were they changed so often?* Six rounds of review found faults in them, each before any result. The sixth found that the limit to be quoted had not been defined.

**16a. You dropped runs: why, and had you seen them?** Twenty fits, of five molecules for which we have no equilibrium structure: acetyl fluoride, fluoroacetylene, fluoroethane,
formyl fluoride and isocyanic acid. Without such a structure a bond error cannot be told from the difference between two kinds of structure, so the fits could not have answered any
question of the paper. None had been run, so there was nothing to see. *But you knew other results by then.* Yes, and S6 lists them with dates. The five were fitted with earlier versions of the program,
when σₓ was set, and S6 says that too. No other planned run was dropped with them; the blind test stays.

## Practical

**17. Can I run it?** ⟨licence and public address: the author's decision⟩ The versions are pinned, a clean install reproduced two
stored results to the last digit, and each fit stores its inputs, so the comparisons can be repeated without quantum chemistry.

**18. What did the AI assistant do?** Most of the programming, the literature search, the internal reviews and the first drafts. The
author must be able to explain every choice in this sheet without it. If one of these answers is not clear to you, that is the one
to work on first.
