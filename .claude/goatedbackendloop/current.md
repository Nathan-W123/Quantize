# Current task
Task: T-174
Status: building
Request: (Q-266 auto-pick, D-350) B3LYP London-orbital terms for the in-repo g; validate; if it passes, the 19

## Brief
- Outcome: the in-repo g works with KS functionals (LDA/GGA, global hybrids such as B3LYP), so ozone's g need not come from HF, which gets it 2x wrong.
- Approach: the first-order density vanishes for an imaginary perturbation, so the XC kernel drops out. What remains are the London-phase derivatives of the XC potential matrix: a first-order matrix Ve^a (added to F0^a, so it enters the response and W^b) and a second-order term -Int[v_rho rho_GG + 2 v_sigma grad(rho).grad(rho_GG)], with rho_GG = sum D G_a G_b phi phi, on the SCF's own grid. Exact exchange is scaled by the hybrid fraction (already in place). The common-origin cross-check gains KS too (it needs no XC London terms).
- Tradeoff: none by default (off). B3LYP g costs about the same as HF g plus grid work.
- Success: K1-K4, then V, then N, as D-351.

## Graph
- N1 · build · XC London terms + KS support (common origin too) · after: none · pending
- N2 · verify · K1-K4 · after: N1 · pending
- N3 · verify · V at B3LYP/6-31G(d) (then aug-cc-pVTZ if it fails) · after: N2 · pending
- N4 · verify · independent verifier, mutation tests · after: N2 · pending
- N5 · verify · the 19 (D-351 N; caches seeded in the launcher) · after: N3, N4 · pending
- N6 · plan · records, wrap-up, next question · after: N5 · pending

## Progress

## Observations

## Pending question

## Handoff
