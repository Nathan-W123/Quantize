# Questions a reviewer will probably ask, with honest answers

For the author's preparation, not for submission. Brought up to date after review round 4. Answers that need the
final runs are marked ⟨results⟩. Section numbers are those of `draft.md`.

## The ones most likely to decide the outcome

**1. What is new? Offset forces, quantum refinement and corrected predicates all exist.**
All three do, and Sec. 1 says so (Fogarasi 1992; Ryde 2002, 2003; Sigfridsson 2002; Ceselin 2021). What we did not find is a fit
to rotational constants whose prior covariance is the inverse Hessian of one cheap calculation, or a controlled test of
whether that helps. The test is the contribution, whichever way it comes out.
*Weak spot:* the 1998–2001 papers of the Moscow group have not been read in the original. One of them (Kochikov 1999)
should be, before submission.

**2. Your comparison does not isolate the prior.**
Correct for question 1(a), and Sec. 3.7 lists the five differences. Question 1(b), the matched diagonal prior, removes most of them, but average
bond errors cannot settle it: with noisy constants the correct correlated prior can even give the larger error. That is
why question 2 is tested without rotational data (Sec. 3.10). ⟨results⟩

**3. Nobody weights rotational data like that. A 0.1% floor throws the data away.**
It does blunt them: with it, the constants alone fix a bond only to about 15 mÅ (median). It is there because the cheap
corrections are not good to a part in 10⁴. Every method compared has the same floor. The fits are repeated with errors shared between
isotopologues, and for 12 molecules with published CCSD(T) corrections and much tighter weights (Table 9). A verdict reached with the 0.1% floor must also hold with the shared errors. ⟨results⟩

**4. You developed the program on the test set.**
Partly true. S6 gives the dates and the numbers. No parameter was fitted to those molecules, but choices were kept after looking at them.
The rule for the comparison was written before the final runs, with some earlier results already seen, and the paper says which.

**5. Why not simply run a better calculation?**
For a single small molecule that is the better way to get a structure, and the paper does not claim otherwise. The marker level, CCSD(T)/cc-pVTZ, shows the cost.
A double-hybrid level would be the fair competitor at the cost of our MP2 step. We have not run it. *This is a real gap.*

## Method

**6. Why these two levels?** They are cheap and have large, regular errors, which makes the prior matter. They are not recommended
levels for structures. Nothing here shows what happens at a better level.

**7. Why is σₓ 20 and 7 mÅ, when the errors after the offsets are about 8 and 3?** They were set early as round numbers and
left alone. Narrowing them would fit a second quantity to the same molecules. A narrower prior was tried in December and gave
worse structures on ten of the held-out molecules and better ones on four of five others. The stated uncertainties come out too wide as a result. ⟨results⟩

**8. Are thermal displacements on the surface a sensible model for the errors of the method?** That is the assumption under test.
Sec. 3.10 describes a direct test on 23 molecules with no rotational data in it. The surface has two rivals there: no correlation, and random
force errors, which are correlated through the same Hessian in another way. We said beforehand that the test will probably stay
open: the right answer comes out in about 15% of cases if the surface is right, 34% if there is no correlation and 29% if the errors are random forces. ⟨results⟩
The widths are a separate matter, and there the answer is already known: the prior gives bonds to hydrogen the widest margins although they need them least (Table 3).

**9. Your mixed-estimation fits let formaldehyde pucker.** They do, and we found it ourselves. The puckering absorbs the negative inertial defect
that the omitted electronic term leaves behind. A verdict counts only if it holds against the baseline as run and against the baseline held flat.

**10. The corrections come from HF/6-31G?** Yes, or from B3LYP/6-31G(d). It is the largest departure from normal practice and the
weakest physical input. The inertial defects in S2 show how good they are.

**11. Why leave out the electronic term?** It is off in the program's default and the main runs were set up that way. It matters for thioformaldehyde (0.30% of A), ozone (0.22%)
and formaldehyde (0.16%). At least 18 of the 19 reference structures include it, so the main fits are not compared like with like. Every comparison with a verdict is repeated with it, from computed g tensors. *A reviewer may well ask for it in the main fits.* That is
the author's decision.

**12. Why does the fit not reach its minimum by default?** The default projects a step that was solved in the full space. When an
isotopologue breaks the symmetry it can stop up to 0.7 mÅ short. ⟨The paper's runs use the exact step; pending the author's
decision.⟩

## Data and statistics

**13. Eighteen molecules is few.** Yes. An undecided verdict was the expected outcome, and Sec. 3.9 says so with numbers: even if the Hessian were exactly right, the gain would be 7–10% of the error, and the interval reaches 16–18% to either side. The bound
is called small only below 0.5 mÅ, a yardstick set in advance.

**14. Your references come from the same constants you fit.** Yes, so the test is whether cheap corrections and generic weights
recover the published structure, not whether the measurements are right. The reduced sets test it with most constants withheld.

**15. Eight comparisons and no correction?** Every verdict rests on the interval adjusted for eight.

**16. Which analyses were added later?** S6 lists every version of the rules with its time and what was known then. No comparison from the final runs had been read.

## Practical

**17. Can I run it?** ⟨licence and public address: the author's decision⟩ The versions are pinned, a clean install reproduced two
stored results to the last digit, and each fit stores its inputs, so the comparisons can be repeated without quantum chemistry.

**18. What did the AI assistant do?** Most of the programming, the literature search, the internal reviews and the first drafts. The
author must be able to explain every choice in this sheet without it. If one of these answers is not clear to you, that is the one
to work on first.
