# Questions a reviewer will probably ask, with honest answers

For the author's preparation, not for submission. Written after the first internal review round. Answers that need the
final runs are marked ⟨results⟩. Section numbers are those of `draft.md`.

## The ones most likely to decide the outcome

**1. What is new? Offset forces, quantum refinement and corrected predicates all exist.**
All three do, and Sec. 1 says so (Fogarasi 1992; Ryde 2002, 2003; Sigfridsson 2002; Ceselin 2021). What we did not find is a fit
to rotational constants whose prior covariance is the inverse Hessian of one cheap calculation, or a controlled test of
whether that helps. The test is the contribution, whichever way it comes out.
*Weak spot:* the 1998–2001 papers of the Moscow group have not been read in the original. One of them (Kochikov 1999)
should be, before submission.

**2. Your comparison does not isolate the prior.**
Correct for the main comparison, and Sec. 3.7 says so: the hybrid is tighter on sets of equal bonds and looser on angles, and
its angles have another centre. The matched diagonal prior removes those three differences. ⟨results⟩

**3. Nobody weights rotational data like that. A 0.1% floor throws the data away.**
It does blunt them: with it, the constants alone fix a bond only to about 15 mÅ (median). It is there because the cheap
corrections are not good to a part in 10⁴. Every method compared has the same floor, and Sec. 4.5 shows the result at lower
floors. What we cannot claim is anything about analyses with high-level corrections.

**4. You developed the program on the test set.**
Partly true. Table 2 gives the dates. No parameter was fitted to those molecules, but choices were kept after looking at them.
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
Sec. 3.9 describes a direct test on 23 molecules with no rotational data in it. ⟨results⟩

**9. Your mixed-estimation fits let formaldehyde pucker.** They do, and we found it ourselves. Holding the symmetry makes mixed
estimation *worse* on that molecule, which would favour our method, so the main comparison keeps the fits as they were and both
are given.

**10. The corrections come from HF/6-31G?** Yes, or from B3LYP/6-31G(d). It is the largest departure from normal practice and the
weakest physical input. The inertial defects in S2 show how good they are.

**11. Why leave out the electronic term?** The program can add it from measured or computed g tensors, but it is off by default and
measured ones exist for few of the molecules. On five where we tried measured ones, the bond error changed by up to about 0.5 mÅ, better for
three and worse for two. *A reviewer may well ask for it to be switched on.*

**12. Why does the fit not reach its minimum by default?** The default projects a step that was solved in the full space. When an
isotopologue breaks the symmetry it can stop up to 0.7 mÅ short. ⟨The paper's runs use the exact step; pending the author's
decision.⟩

## Data and statistics

**13. Eighteen molecules is few.** Yes. The paper gives, with each interval, the smallest difference the set could resolve.

**14. Your references come from the same constants you fit.** Yes, so the test is whether cheap corrections and generic weights
recover the published structure, not whether the measurements are right. The reduced sets test it with most constants withheld.

**15. Six intervals and no correction?** Each verdict is also given at the level corrected for six.

**16. Which analyses were added later?** Those marked "added after review" in Table 3, with the three extra rules in Sec. 3.9.
They were written down before any result of the final version was read.

## Practical

**17. Can I run it?** ⟨licence and public address: the author's decision⟩ The versions are pinned, a clean install reproduced two
stored results to the last digit, and each fit stores its inputs, so the comparisons can be repeated without quantum chemistry.

**18. What did the AI assistant do?** Most of the programming, the literature search, the internal reviews and the first drafts. The
author must be able to explain every choice in this sheet without it. If one of these answers is not clear to you, that is the one
to work on first.
