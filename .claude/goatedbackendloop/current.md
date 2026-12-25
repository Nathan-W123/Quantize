# Current task
Task: T-173
Status: done
Request: (Q-264 auto-pick, D-340) in-repo rotational g-tensor from plain pyscf; validate; verify; measure on the 19

## Brief
- Outcome: the engine can compute the rotational g-tensor (and so the electronic correction) without pyscf-properties, validated against recorded pyscf-properties values and 59 measured components.
- Approach (D-343): London-orbital HF magnetizability xi from core pyscf integrals; g = M_p (N - Q - 4 xi) I^-1 about each isotopologue's centre of mass; rotated to the principal axes as now. Used when pyscf.prop is not importable. Common-origin version kept as a large-basis cross-check only.
- Tradeoff: none by default (off). Turning it on adds one SCF + CPHF per isotopologue (cheap beside the Hessians) for accuracy: a later, separate question.
- Success: K and V of D-341; independent verifier with mutation tests; then the 19.

## Graph
- N1 · build · _rotational_g_cphf + fallback; tests run without pyscf.prop · after: none · done: common-origin CPHF; converges with basis
- N2 · verify · K: recorded pyscf-properties values and existing tests · after: N1 · done: common origin failed (D-342); London orbitals pass K as first written (D-343)
- N3 · verify · V: measured components at HF/6-31G (B3LYP not in-repo) · after: N2 · done: fails (median 18.0%, 16% >50%; ozone, SO2), D-344
- N4 · verify · independent verifier, mutation tests · after: N2 · done: no physics defect, 23/27 caught, gap + precision fixed (D-348)
- N5 · verify · computed g on the 19 at HF/aug-cc-pVTZ (D-346, rule D-347) · after: N3, N4 · done: verdict 'helps' by D-347 (|z|>3 7 -> 3, z rms 1.13 -> 1.06, bonds -2.3%, held out -0.4%), D-349
- N6 · plan · records, wrap-up, next question · after: N5 · done

## Progress

## Observations
- L-P03 not applied at launch: the computed-g fits started with empty caches; cyclopropanone ran 89 min against the baseline's 11. Seeded 1.5 h in (cp -n from _hfrho1; the 26 entries it had computed were all already in the baseline). Put the seeding step into the launcher, not in my head.
- The verifier ran an outside package I had not asked for, as a reference. Briefs should name the allowed references and say not to download code.
- Grid quadrature pinned every integral's sign before any physics was assembled; the assembled code then passed translation invariance first time. Pin conventions numerically before deriving on top of them.
- I set K against another implementation's numbers without checking which gauge it used; reading its default (London orbitals) would have shown K could not hold for a common-origin code. Check that a known answer comes from the same method before using it as one.

## Pending question
- Q-266 (asked 09:12 UTC, deadline 09:28 UTC, wake-up trig_019CYAKeYpyQGbBhkvPsBwqP): what's next after T-173. 1 (Recommended) B3LYP London-orbital terms for g (fixes ozone's HF failure, validates at D-341's first-choice level); 2 turn the electronic correction on with computed g, or wire g into run configs (user's call: default/contract change, touches D-29); 3 cheaper g at cc-pVDZ (accuracy/efficiency trade, user's call); 4 Done for now.

## Handoff
