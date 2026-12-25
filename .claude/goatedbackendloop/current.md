# Current task
Task: T-174
Status: done
Request: (Q-266 auto-pick, D-350) B3LYP London-orbital terms for the in-repo g; validate; if it passes, the 19

## Brief
- Outcome: the in-repo g works with KS functionals (LDA/GGA, global hybrids such as B3LYP), so ozone's g need not come from HF, which gets it 2x wrong.
- Approach: the first-order density vanishes for an imaginary perturbation, so the XC kernel drops out. What remains are the London-phase derivatives of the XC potential matrix: a first-order matrix Ve^a (added to F0^a, so it enters the response and W^b) and a second-order term -Int[v_rho rho_GG + 2 v_sigma grad(rho).grad(rho_GG)], with rho_GG = sum D G_a G_b phi phi, on the SCF's own grid. Exact exchange is scaled by the hybrid fraction (already in place). The common-origin cross-check gains KS too (it needs no XC London terms).
- Tradeoff: none by default (off). B3LYP g costs about the same as HF g plus grid work.
- Success: K1-K4, then V, then N, as D-351.

## Graph
- N1 · build · XC London terms + KS support (common origin too) · after: none · done · handoff: _xc_london_terms (grid, LDA/GGA), hybrid fraction from the functional; meta-GGA, range-separated, NLC refused; constant-potential pin = overlap integrals to 8e-11
- N2 · verify · K1-K4 · after: N1 · done · handoff: K1 drift <= 1e-7 (svwn, pbe, b3lyp; 0.17 without the GGA term); K2 D2O aug-cc-pVQZ inside the common origin's step on all three; K3 5e-8; K4 26 fast tests pass (the b3lyp refusal case replaced by tpss/cam-b3lyp/wb97x)
- N3 · verify · V at B3LYP/6-31G(d) (then aug-cc-pVTZ if it fails) · after: N2 · done · handoff: validates (median 7.6%, 0 >50%, 0 sign), D-352
- N4 · verify · independent verifier, mutation tests · after: N2 · done · handoff: VV10 defect fixed, fast grad(G) test added (D-353); 33 g tests pass
- N5 · verify · the 19 (D-351 N; caches seeded in the launcher) · after: N3, N4 · done · handoff: helps + E3 (D-354)
- N6 · plan · records, wrap-up, next question · after: N5 · done

## Progress

## Observations
- 2026-12-25 Two extra lanes for the last fits double-ran with the original lane; stopped my own lane (pgid 3393) before it rewrote a scored file. Give each key one lane, or make the lane skip finished outputs.
- 2026-12-25 Verifier caught a silent wrong answer (built-in VV10) and a sign the fast tests could not see: L-21 again.
- 2026-12-25 L-P03 applied at launch this time: the fit launcher seeds caches itself (88 cached results for cyclopropanone before its first call).
- 2026-12-25 B3LYP D2O at aug-cc-pVQZ (London): 0.327/0.359/0.320 vs measured 0.325/0.360/0.325, against HF/6-31G's 15% bar.
- 2026-12-25 The constant-potential pin needs a fine grid (level 6: 8e-11; default: 2e-7): quadrature error, not a defect.

## Pending question
- Q-267 (asked 11:35 UTC, deadline 11:51 UTC, wake-up trig_01PeH2kLugh8AU6AMyegurd8): what's next after T-174. 1 (Recommended) refit the bond-class offsets with the computed electronic term on (ozone is in the offset pool and got worse with every g); 2 let runs use computed g, opt-in or default (user's call: config/default change, touches D-29); 3 look at the three bonds still beyond |z| 3 (furan C-H 4.5): error bars too tight; 4 Done for now.

## Handoff
