### D-04 · Gauss-Newton stays the reported basis, but must announce itself (2026-11-10) · superseded by D-145 where the exact curvature is the larger
- Decision: keep JtJ as the Hessian behind reported uncertainties, and add a
  directional check that warns when the omitted sum_i r_i Hess(r_i) dominates
  the curvature it perturbs or flips its sign. Separately, refuse MCMC
  intervals when R-hat/ESS say the chains have not mixed.
- Why: Gauss-Newton is standard for nonlinear least squares and arguably the
  object you want -- the curvature of the model, not of one noisy draw.
  Switching the reported basis changes published numbers and needs a story
  for why a direction the fit appears to constrain is reported unconstrained.
  The silence is fixable now and is strictly an improvement under any later
  choice.
- Alternatives considered: (a) treat the exact posterior as authoritative and
  report that direction as prior-limited; (b) point MCMC at the Gauss-Newton
  objective so all three engines agree -- rejected because it demotes MCMC to
  a sampler of the approximation, removing the reason to have one.
- Source: stated by user (chose "Detect and warn first" from four options)
- Revisit if: a molecule's reported width is dominated by a flagged
  direction, or the systematic-error model lands and residuals drop to the
  few-sigma range where Gauss-Newton is valid anyway.
### D-05 · Do not weight the fit with the model error (2026-11-10)
- Decision: `systematic_in_weighting` exists, defaults off, and stays off.
  The model gap is a reporting term only.
- Why: it fixes the statistics (residuals 11.87 -> 0.51 sigma, monotonic
  intervals) and degrades fitted accuracy ~2.3x on the angle in 5 of 5
  starting geometries. Accuracy is a hard goal; this is the flagged-trade
  case the user asked to be told about rather than shipped.
- Alternatives considered: quadrature addition instead of a floor
  (numerically identical here, and asserts independence the coherent error
  does not have); full GLS with a correlated systematic covariance (correct
  in principle, needs a correlation model the inertial defect does not
  provide).
- Source: recommended and approved in advance by standing instruction D-03
- Revisit if: the B0-versus-Be correction lands and residuals fall to the
  few-sigma range on their own, at which point the floor would rarely bite;
  or if a correlated-covariance treatment is built.

### D-06 · Ship the row-consistency fix and restate the water claim (2026-11-12)
- Decision: fix the step-acceptance row mismatch and rewrite
  `test_calibrated_quantum_prior_improves_the_weakly_determined_angle` to
  assert the measured trade, with a 1.05x ceiling on the angle.
- Why: the gate was provably not a descent test (zero-step sides differed
  25-30%). Bond improves 3.9x, angle gives up 9.6% and lands 0.8% past
  theory's bar; the repo's own combined metric goes 1.384 -> 1.127 (2.0 =
  theory alone). Re-tuning cannot recover the angle -- nine values of
  quantum_prior_sigma_ang from 0.002 to 0.030, none beats theory on both, and
  0.005 is still best, so the calibration was not stale.
- Alternatives considered: keep the regression as an xfail; hold the fix and
  flag only; apply it to the bootstrap path alone (two acceptance rules in one
  optimiser).
- Source: stated by user (chose "ship it, update the test" when asked).
- Revisit if: the angle drifts past 1.05x theory's error, or a config is found
  where the fix costs real quantum chemistry.

### D-07 · Measure cost on a real molecule before tuning it (2026-11-12)
- Decision: establish whether the 2.4x iteration cost held with real quantum
  chemistry before touching convergence criteria or the trust-region schedule.
- Why: the 2.4x came from a 2-parameter analytic surface. Measured on three
  real molecules at HF/6-31G in internal mode, it is zero -- identical
  iterations and identical answers. Tuning would have been chasing an artefact.
- Alternatives considered: chase the iteration count immediately; log it and
  move on.
- Source: stated by user.
- Revisit if: a production config is found whose zero-step ratio sits near one,
  where the fix would change the accept/reject pattern.

### D-08 · Quantum weight from the Cartesian Hessian in internal mode (2026-11-12)
- Decision: compute the calibrated alpha's lambda_bar from the projected
  Cartesian Hessian in internal mode too; alpha_quantum = 1 and no heuristic
  or autoconfig rescaling when the prior sigma is calibrated.
- Why: the q-space definition mixes Hartree/A^2 and Hartree/rad^2 and is
  discontinuous in planarity (formyl fluoride 3438 / 76 / 1.4 at 0 / 1e-4 /
  1e-3 A out of plane); the Cartesian one stays 1911-1931.
- Cost accepted: +29% wall in no-symmetry internal config runs (92 vs 71 s
  over 9 molecules, 6 more Hessians, mostly vinyl fluoride); neutral with
  symmetry imposed.
- Alternatives considered: keep q-space alpha and warn.
- Source: stated by user (chose "Implement it").
- Revisit if: the extra Hessians turn out to be overhead rather than the
  quantum term doing work.

### D-09 · Library internal prior off when the quantum prior is on (2026-11-12)
- Decision: the internal-coordinate library prior defaults off whenever the
  quantum prior is active; it stays available and honours configured widths
  (no silent replacement) when switched on.
- Why: research design is spectra + QM in one objective; the library term
  silently replaced configured widths (0.12 A / 5 deg -> 0.015 A / 2 deg),
  has biased centres (vinyl fluoride H-C-H 109.5 vs 120.1 deg), and with it
  off formyl fluoride's angle error fell 2.03 -> 1.08 deg.
- Alternatives considered: keep on but honour widths; leave as is.
- Source: stated by user (chose "Off when the QM prior is on").
- Revisit if: a molecule is found where the QM prior alone leaves a
  direction unconstrained that the library prior used to hold.

### D-10 · Model error: correlated across isotopologues, counted once (2026-11-13)
- Decision: propagate the systematic as S R S with R_ab = Q[comp_a, comp_b] x
  (1 if same isotopologue else rho), rho = 0.99, Q = I by default (both
  constructor args); report the sandwich difference
  A [D (Sigma_meas + S R S) D - I] A^T so model error already in the weights
  (reference sigmas via sigma_constants_include_systematic, systematic floor,
  auto-filled sigma, correction sigma) is counted once; a vibrationally
  corrected row charges its correction sigma, not the removed gap.
- Why: measured correlation 0.94-1.00 across isotopologues (4 molecules,
  theory and experiment), no consistent sign across A/B/C; ozone's real gap
  vs r_e: z 2.9/3.5 independent -> 1.3/1.6 correlated (numpy rigid rotor),
  1.47/0.90 in the engine (was 2.31/1.42 double-counted).
- Alternatives considered: independent (shipped); uniformly coherent (refuted,
  z 62 on water's angle); per-isotopologue coherent (refuted); rho = 1
  (ill-conditioned FF spectral-only z 4.55); GLS weighting with the
  correlated error (fit-side, untested -- backlog).
- Source: physics decision delegated to Claude by the user ("Which model is
  right is a physics decision for you to make").
- Revisit if: a molecule's measured cross-isotopologue correlation falls well
  below 0.9, or near-prolate B-C coupling proves general (kappa-gated Q).

### D-11 · Start-anchored prior off when the quantum prior is on (2026-11-13)
- Decision: run_generic passes the preset's use_internal_priors (anchor each
  fit to its own start, 0.04 A / 2 deg; acts in cartesian mode only) only for
  spectral-only runs.
- Why: with it on, restarts and multistart seeds fit different objectives;
  9 molecules cartesian HF/6-31G: on 11.02 mA / 1.38 deg, 4/9 stationary
  (max 8.25 mA); off 9.53 mA / 0.97 deg, 8/9 (max 0.77) = internal mode.
  QM cost equal on 8/9 (HNCO converges only with it off).
- Alternatives considered: keep the presets as they are.
- Source: stated by user (chose "Off when the QM prior is on").
- Revisit if: a spectral+QM molecule needs a start anchor to stay in its
  basin.

### D-12 · Shipped configs do not state prior_weight (2026-11-13)
- Decision: remove internal_coordinates.prior_weight from the 10 shipped
  configs that stated it (template value); widths stay as documentation.
- Why: a stated weight is honoured (D-09), so the examples kept the library
  prior on; as shipped it measured mean bond 12.88 vs 9.51 mA, angle 2.34 vs
  0.97 deg, 2.3x iterations, +23% wall (9 molecules, internal mode).
- Alternatives considered: prior_weight: 0 explicitly; leave as is.
- Source: stated by user (chose "Remove prior_weight from them").
- Revisit if: a shipped molecule is shown to need the library prior.

### D-13 · The bootstrap checks the reported covariance (2026-11-13)
- Decision: default bootstrap strategy "error-model" draws the constants from
  constant_error_covariance (measurement part + correlated model error, the
  matrix the reported covariance propagates); "rto" adds the quantum-prior
  centre; "isotopologue-gaussian" kept as legacy. The reported uncertainty
  stays the analytic posterior; the bootstrap prints its analytic target
  beside the cloud as a refitting check.
- Why: the legacy draw (quoted sigma, independent) matched neither the fit's
  weights nor the reported covariance, so the cloud described a third model.
- Alternatives considered: keep the legacy draw and only relabel it; make
  rto the reported interval (16x cost on FF, quadratic-proxy dependent).
- Source: assumption, following the critic's step-8 plan ("label the
  bootstrap as the sandwich; RTO only as validation") and D-10.
- Revisit if: a user needs the bootstrap to include the correction chain's
  geometry dependence (frozen here).

### D-14 · Bootstrap refits hold the base's quantum model, under joint only (2026-11-13)
- Decision: _freeze_corrections sets orca_update_thresh = inf when the
  objective is joint; split refits keep refreshing. Also frozen: chi2_rescale,
  the rm1 mass-dependent refit. Draws use symmetric square roots.
- Why: the analytic column, its target and the rto shift are all built from
  the base's quadratic model; live refits fitted another model (FF C-H 7%
  narrow) at 21x the cost. Under split the step's gradient Pn(g + H dx) and
  the posterior's Pn(g + H Pn dx) agree only near the reference, so holding
  it there refused 4 of 12 converged refits.
- Alternatives considered: refresh the base Hessian at the fit before drawing
  (accuracy/efficiency trade on the base fit; flagged as backlog N1).
- Source: assumption (physics decision delegated: "Which model is right is a
  physics decision for you to make"), following the verifiers' recommendation.
- Revisit if: N1 changes which Hessian the base reports with.

### D-15 · The CLI interval is a sample of the posterior (2026-11-13)
- Decision: interval/PPC/plots from the MCMC chains when usable, else rto
  refits, else draws of the reported posterior; never pooled; v2 is the CLI
  default and "legacy" exits before loading the config.
- Why: the default cloud (error-model) is the posterior less its prior part
  (up to 13x narrow on FF) and was printed as a 95% credible interval.
- Alternatives considered: print no interval for error-model; analytic
  +/-1.96 sd without draws (loses the PPC and plots).
- Source: assumption, following D-13 ("the reported uncertainty is the
  analytic posterior").
- Revisit if: the MCMC target is shown to differ from the reported posterior.

### D-16 · Distortion rows: observed minus predicted, kept by the sanitizer (2026-11-13)
- Decision: fix the CD residual sign; sanitize_isotopologues carries
  cd_observed/cd_sigma; bootstrap draws the observed CD constants.
- Why: the old sign pushed every CD fit away from the data; the sanitizer
  made fit_cd_constants a silent no-op on the default path.
- Alternatives considered: refuse CD fitting until validated.
- Source: assumption (pre-existing correctness bug; opt-in feature, no shipped
  config supplies cd_observed, so no shipped result moves).
- Revisit if: CD predictions from the harmonic force field prove too crude to
  weight at the default cd_sigma.

### D-17 · No bootstrap under the split objective (2026-11-13) — superseded by D-21
- Decision: BootstrapEngine refuses every strategy when objective_mode is
  not joint; internal_coordinate_posterior warns under split that its widths
  are the posterior blocks', not the split estimator's spread.
- Why: the split posterior's quantum term Pn H Pn leaves out the step's
  range-null coupling; split error-model refits read 0.04x their target on
  the angle (step's own linear response predicts 0.05x).
- Alternatives considered: build the split target from the step's linear
  response (K_c Sigma K_c^T); correct the split covariance itself (backlog
  N7).
- Source: assumption ("the main solving method is hybrid joint method not
  svd"; split is legacy).
- Revisit if: someone needs uncertainty for split fits.

### D-18 · CD rows: geometry-dependent prediction, observed-based default sigma (2026-11-13)
- Decision: _predict_cd_for_iso uses the Hessian at the trial coordinates
  whenever one is set (attached pred_cd only without a Hessian); the default
  CD sigma is max(40%, fraction) of the OBSERVED value, fixed at engine
  construction; YAML configs may carry cd_observed / cd_sigma.
- Why: the attached prediction gave zero-Jacobian rows; a prediction-based
  sigma moved the weight with the geometry and left fits off their optimum.
- Source: assumption (correctness; opt-in path).
- Revisit if: a better (anharmonic) CD prediction is attached and should be
  used as an offset on the harmonic geometry dependence.


### D-19 · Split refusals test the meaning, not a proxy (2026-11-13) — superseded by D-21
- Decision: split_coupling is the null response |K| over the physical
  directions (tol 1e-6), and a split fit standing more than 0.25 posterior
  widths from its posterior's mode is refused by the bootstrap and warned in
  the report; --mode both still runs MCMC after a post-fit refusal.
- Why: the raw coupling |Pn H Pr| neither tracked the error (0.043 for 6%,
  0.085 for 95%) nor saw rank disagreements between step and posterior
  (internal-prior split: 0/400 usable at coupling 2.7e-16).
- Alternatives considered: build the posterior's null space from the step's
  own rank decision (backlog N7); compare ranks directly.
- Source: assumption (split is legacy; D-17's scope).
- Revisit if: split fits need uncertainty rather than a refusal.

### D-20 · Distortion rows keep one reduction and a stated model sigma (2026-11-13)
- Decision: cd_reduction ('A'/'S') names the observed block's reduction;
  without it 'auto' is decided once at the first prediction and kept. A
  cd_model_sigma that arrives with an entry is kept. cd_weight keeps its
  meaning (rows x sqrt(w)); the posterior says what the 40% becomes when
  w != 1. Uniform 40% kept (per-key fractions need more than water).
- Why: DJ/DJK/DK differ between reductions (water up to 3.8%); a per-call
  'auto' could step rows mid-fit; recomputed sigmas moved with draws.
- Source: assumption (opt-in path; no shipped config sets cd_weight).
- Revisit if: a second molecule validates per-key model errors.

### D-21 · Split fits are bootstrapped; the check reports departures (2026-11-16)
- Decision: under split only rto and an unformable posterior are refused;
  split refits are certified by a restart (unmeasured if it accepted no
  step and hit max_iter); the summary flags a cloud/analytic departure
  beyond 3 kurtosis-aware Monte Carlo errors that moves the reported width
  by >= 2%; |K| and the off-mode distance are warnings.
- Why: no threshold on a predictor separated accurate from broken split
  checks; the refits are the estimator, so the cloud is the measurement.
- Alternatives considered: refuse on |K| or distance (D-17, D-19); adopt the
  step's rank in the split posterior (backlog N7).
- Source: assumption (split is legacy; physics decisions delegated).
- Revisit if: split fits become a supported path needing correct widths.

### D-22 · `quantize uncertainty` exit codes 0/1/2/3 (2026-11-16)
- Decision: 0 interval and every part ran; 1 no interval; 2 usage error or
  refused before the fit; 3 interval reported but a requested part produced
  nothing usable (bundle partial: true, reasons). Every path writes
  exit_status; a stale bundle is removed at start.
- Why: exit 2 after a full MCMC interval was indistinguishable from a
  refusal where nothing ran.
- Source: assumption, unconfirmed (CLI contract).
- Revisit if: automation depends on the old 0 for partial runs.

### D-23 · `quantize uncertainty` recomputes the quantum Hessian at the answer (2026-11-16)
- Decision: the uncertainty command always recomputes the Hessian once at
  the converged geometry and re-converges (repeating only past the 5 mA
  drift rule) before any width is computed; `quantize run` and the library
  default keep the fit's own schedule and the Hessian-age warning.
  `--no-hessian-refresh` skips it (assumption: an escape hatch for
  expensive methods).
- Why: measured on 9 HF/6-31G molecules + water cfg: Hessians 4-20 mA old;
  refreshing moves widths up to 7%, alpha -14..+24%, the geometry under
  0.8 mA (below reference resolution) at +20-83% wall; restarts become
  stationary (<= 0.001 mA).
- Alternatives considered: every fit by default; opt-in only; keep as is;
  refresh only past 5 mA.
- Source: stated by user (policy "uncertainty only", threshold "always once
  at the end"); opt-out flag is an assumption.
- Revisit if: a method where one Hessian dominates the run makes the
  default too slow.

### D-24 · Split null step cut to the smaller of the two trust radii; split certificate kept (2026-11-16)
- Decision: the split step cuts its quantum-weighted null step to
  min(null_trust_radius, trust_radius) before the whole-step cut. The
  split bootstrap keeps the restart certificate (no trust floor, no Newton
  probe).
- Why: with the whole radius below an explicitly given null one (unset,
  the null radius is half the whole one everywhere; corrected 2026-11-16 by
  round 9) the null step
  filled the step and the whole-step cut starved the range step 500x:
  fits zigzagged at the cap (water C1 B,C at 1e-3: 0.28 widths off, 107
  MHz, 342 iterations; after 0.006, 0.03 MHz, 34) and their refits passed
  4.5-8.6 widths unconverged. A Newton-probe certificate measures a point
  the split procedure never reaches (its spectral acceptance test stops it
  first; internal-prior water's base fit is 0.35 widths from it), and
  restart trust floors moved refits to other stopping points.
- Alternatives considered: Newton-probe certificate; restart trust floor
  1e-4 / 1e-3; validator rule null <= trust (does not cover autoconfig).
- Source: assumption (physics/numerics delegated); no accuracy/efficiency
  trade (both improve; default radii unchanged).
- Revisit if: split becomes a supported path -- its stopping points depend
  on step size (backlog N12).

### D-25 · A target-centred prior keeps the target's Hessian (2026-11-16)
- Decision: with prior_target_coords (Cartesian), the Hessian that sets the
  prior's precision is computed at the target (in the current frame) once
  and rotated into the frame afterwards; energy and gradient stay the
  current geometry's; hessian_distance measures against the target.
- Why: a prior must be fixed before the data; H from wherever the fit had
  got to made it move with the fit (isocyanic acid HF/6-31G: 97 mA per
  restart, no fixed point under refreshes). Every shipped script starts at
  its target, so the benchmark answers are unchanged (<= 1e-8 mA); a fit
  that recomputes its Hessian on schedule changes (split + target, no
  shipped script: isocyanic acid 0.91 mA).
- Alternatives considered: tighten the plateau rule (the fits were already
  converged for their model); refresh the Hessian at the answer like D-23
  (wrong model for a target prior, and worse scores: 23.98 -> 40.13 mA).
- Source: assumption (physics delegated); no accuracy/efficiency trade.
- Revisit if: a target prior is wanted whose curvature follows the fit
  (that would be a different prior, and needs its own fixed point).

### D-26 · Config runs state their model error; unstated runs are labelled (2026-11-16)
- Decision: configs can state the B0-versus-Be model error
  (sigma_systematic_mhz per isotopologue, sigma_includes_systematic,
  model_error: {auto, isotopologue_correlation}); a run whose rows carry
  none keeps measurement-only widths and says so in the report and bundle.
- Why: raw-B0 config widths were 25x narrow on water (0.28 vs 6.9 mA) with
  no way to state the term; the auto estimate is 3-10x large (F13), so it
  stays opt-in.
- Alternatives considered: auto estimate by default; keys only.
- Source: stated by user ("Keys + honest label").
- Revisit if: F13's estimator is calibrated (then auto could be default).

### D-27 · A correction's sigma replaces a stated model error on its rows, and says so (2026-11-17)
- Decision: where a B0 -> Be correction with its own sigma is applied, that
  sigma is the row's model error and a stated sigma_systematic_mhz (or the
  engine's estimate) for the row is not used -- unchanged numbers -- but the
  label reads "corrections (stated replaced)" and the Laplace warnings name
  the rows and the knob that widens them (the correction's sigma).
  sigma_includes_systematic alone is refused.
- Why: both code paths (apply_corrections_to_isotopologues,
  _systematic_covariance) already do this by design: the correction removes
  the gap the stated value stood for, and its sigma is the error left. The
  defect was silence (round 10 B-7: a stated 1% / 10% left corrected water's
  widths unchanged with no message).
- Alternatives considered: add the two in quadrature (double counts when the
  user's value was meant as the total); stated wins (discards the
  correction's own error estimate).
- Source: assumption, unconfirmed (physics decision delegated; numbers unchanged).
- Revisit if: users state model error meaning "residual after corrections".

### D-28 · Earlier runs' outputs are named in the bundle, never deleted (2026-11-17)
- Decision: `quantize uncertainty` lists, under files_from_earlier_runs with
  one warning, every entry of its output folders whose newest file predates
  the run's start; it deletes nothing but its own stale bundle (as before).
- Why: a refused run (a typo such as --samples 0) left the last run's
  posterior and bootstrap summaries, samples and plots beside a new exit-2
  bundle (round 10 B-6); deleting them would cost hours of PySCF refits.
- Alternatives considered: delete them at run start; move them aside.
- Source: assumption, unconfirmed (the reviewer offered both; the non-destructive one chosen).
- Revisit if: a coarse-timestamp filesystem (2 s FAT) misfiles this run's own files.

### D-29 · The regenerated table leaves out `elec` and `all` (2026-11-17)
- Decision: N13's runs use every same-level configuration except `elec`
  and `all` (which includes elec); the README says they were not run.
- Why: their rotational g-tensor needs pyscf.prop (pyscf-properties), which
  the container lacks; installing it was blocked by the permission check.
  The benchmark's own notes say elec costs more than it returns on this set
  (ozone 2.32 -> 3.23 mA), and the base-only table does not depend on it.
- Alternatives considered: install pyscf-properties 0.1.0 --no-deps and run
  them as an extra pass at the same vintage.
- Source: stated by user ("Leave them out").
- Revisit if: pyscf.prop becomes available (one g-tensor per molecule).

### D-30 · A separate correction level, at its own minimum, built once, opt-in (2026-11-18)
- Decision: correction_method / correction_basis (constructor and
  rovibrational_corrections keys) build the Hessian-built corrections at that
  level's own minimum, once, kept across refreshes; off by default; refused
  without harmonic_from_hessian, with a backend that cannot optimise
  (pyscf_hf only), spectral-only, or with a torsion replacement.
- Why: on water the fit level's corrections set the floor (CCSD/cc-pVDZ
  -0.58 mA, data-only the same); MP2/cc-pVTZ corrections gave -0.03 mA for
  ~3 min. The benchmark's corr protocol (own minimum) is the measured one;
  evaluating another level's Hessian off its minimum gave an artefact there.
- Alternatives considered: the other level's Hessian at the fit's geometry
  (refreshed); making it the default (adds cost to every run: D-03).
- Source: recommended and approved ("Correction-level option").
- Revisit if: a default correction level is wanted (cost per molecule:
  ~7 Hessians at the correction level for a triatomic).


### D-31 · Vinyl fluoride's deuterated A0 carry a stated measurement sigma (2026-11-19) — superseded by D-32
- Decision: new optional `Isotopologue.measured_sigma_mhz` (measurement side:
  max with the quoted step, survives a vibrational correction, not in the
  systematic part). Vinyl fluoride 784/787/788/789/791 A get
  |Delta0 - Delta0(parent)| A^2/K rounded to 10 MHz: 910, 160, 1350, 280,
  70 MHz. Benchmark vinyl fluoride rows re-run at the branch head (only this
  change affects them since 5cfc5d4; base config reproduced exactly before
  it) and merged into the archive; the table states the vintage mix.
- Why: the compilation's round-number A values are inconsistent (negative
  defects for 784/788); data-only justification, no reference used. Effect:
  RHF hybrid 18.34 -> 13.90 mA vs ref (11.05 vs SE100), B3LYP 6.20 -> 5.48,
  matching hand-dropping 784/788 (13.63 / 5.42) without discarding data.
- Alternatives considered: drop the rows (loses B/C-consistent information,
  and dropping all D A made RHF worse, 15.75); sigma_rel (model error --
  removed by the correction, so no effect on corrected fits); robust losses
  (measured, no fix); sizing to SE100's misses (tunes to the yardstick).
- Source: recommended and approved ("Down-weight those A rows").
- Revisit if: the original A0 papers (NBS refs 804, 875, 948) or a modern
  measurement are found; or a component-aware defect floor lands in the
  engine (would make the stated values redundant).

### D-32 · Vinyl fluoride's constants are Hayashi & Inagusa's 1989 measurements (2026-11-19)
- Decision: replace NBS 1968 (entry 780) with Hayashi & Inagusa, J. Mol.
  Spectrosc. 138, 135 (1989), as tabulated in Piccardo et al. 2015's SI, for
  the module's eight species (adds A for both 13C species: 24 constants);
  each stated uncertainty becomes measured_sigma_mhz. D-31's defect-sized
  sigmas go. Rerun vinyl fluoride at both levels (also adds its r_e scoring).
- Why: the 1968 deuterated A were off by 118-1350 MHz; with the 1989 set
  every inertial defect is normal and Piccardo's r_e^SE reproduces all 24
  constants (with B3LYP corrections) to 0.06%.
- Alternatives considered: keep D-31's stated sigmas (estimates of errors
  now measured); also add the two CD2 isotopologues (offered; not chosen).
- Source: recommended and approved ("Yes, replace them").
- Revisit if: the original paper's table can be read directly (the SI is a
  secondary transcription; 791's B and C lack the source footnote).

### D-33 · Per-bond prior widths are not adopted (2026-11-20)
- Decision: keep the quantum prior's single sigma_x (the RMS that
  prior_sigma_for_molecule builds); do not widen the prior only along
  uncalibrated bond classes. The study is kept as
  scripts/archive/perbond_prior_widths.py.
- Why: exact per-class widening (added variance / s^2 = 1.0, alpha pinned)
  fixes CH2ClF with offsets on (17.64 -> 2.44 mA RHF, 11.22 -> 4.76 B3LYP vs
  Vogt r_e^SE) but makes HNCO worse at both levels (20.01 -> 24.81 mA and
  angle 1.49 -> 16.47 deg at RHF; 2.03 -> 3.62 at B3LYP, vs SE100 and r_s
  alike). Bond-only widths cannot cover an angle error (HF's H-N-C); the
  blended RMS width loosens the angles too. Without offsets it was mixed
  (CH2ClF worse at RHF, better at B3LYP; water/ozone worse at B3LYP).
- Alternatives considered: angle-aware widening (a third variant designed
  after seeing results; not run); calibration molecules for C-Cl, N-H, C-N
  (the root fix; backlog N16).
- Source: auto-picked, no answer in 15 min (Q-01, recommended option)
- Revisit if: calibration molecules cover these classes, or an angle-aware
  width is tested on molecules outside this set.

### D-34 · Next task: calibration molecules for the uncovered bond classes (2026-11-20)
- Decision: T-07 looks for calibration molecules for C-Cl, N-H and C-N
  (backlog N16's root fix), literature first, no engine change; candidates
  and sources are reported before any molecule is added.
- Why: per-bond widths failed (D-33); a class seen once cannot be calibrated
  by any width rule, only by more members.
- Alternatives considered: F13 (auto systematic sigma), N2 (sparse-data rows).
- Source: auto-picked, no answer in 15 min (Q-02, recommended option)
- Revisit if: the user picks another next step.

### D-35 · Calibration molecules: calibration-only, five classes, the 0.5 mA rule (2026-11-20)
- Decision: new molecules enter the bond-offsets pool as calibration-only
  entries (reference structure + theory geometry; not fitted or scored);
  they are sought for C-Cl, N-H, C-N, O-H and O-O; a reference must be r_e
  or r_e^SE with a stated uncertainty of 0.5 mA or better.
- Why: the offsets need only a reference and a theory geometry; scoring new
  molecules would change the 9-molecule comparison; O-H and O-O are
  singletons too (water, ozone); the rule keeps the yardstick independent.
- Alternatives considered: full benchmark molecules; only the three classes
  first named; accepting r_s / effective references.
- Source: auto-picked, no answer in 15 min (Q-03, recommended options)
- Revisit if: the user wants new molecules scored as well, or no N-H source
  meeting the rule turns up.

### D-36 · Add CH3Cl, HCN, H2O2 as calibration-only references behind calibration=extended (2026-11-20)
- Decision: dev.monofluoro_references.CALIBRATION_ONLY holds methyl chloride
  (Melosso 2025 r_e^SE), hydrogen cyanide (Carter, Mills & Handy 1992 r_e)
  and hydrogen peroxide (Baraban 2018 r_e^SE). The benchmark adds them to the
  offsets pool only with calibration=extended, writes those rows to a
  separate results file (_calext), and chooses the pool by key
  (offsets_pool). Default runs are unchanged.
- Why: measure what the extra calibration does before changing the archived
  tables; a flag keeps the README reproducible from the default code.
- Alternatives considered: add without HCN (C#N pooled with N=C); search
  more for N-H first; stop.
- Source: auto-picked, no answer in 15 min (Q-04, recommended option)
- Revisit if: the measurement says the extended pool helps, at the next gate
  (make it the default and rerun the tables), or it hurts (drop it).

### D-37 · Measure the extended calibration on all nine before deciding the default (2026-11-20)
- Decision: rerun only the offsets configuration for the nine scored
  molecules at RHF/6-31G and B3LYP/6-31G(d), default pool and
  calibration=extended back to back, in a frozen worktree at 41f13eb with
  copies of the 5cfc5d4 theory-geometry and Hessian caches; compare per
  molecule. No default, README or archived-table change.
- Why: four molecules measured so far; the other five's prior widths move,
  so their rows would too; a same-code default rerun makes the comparison
  pool-only.
- Alternatives considered: drop H2O2's O-O (bond-order mismatch with ozone;
  chosen after seeing results); stop and keep it opt-in.
- Source: auto-picked, no answer in 15 min (Q-05, recommended option)
- Revisit if: the rerun shows the five getting worse, or the user picks
  the O-O exclusion.

### D-38 · The extended offsets pool is the benchmark default (2026-11-20)
- Decision: the benchmark pools bond offsets from the scored molecules plus
  CALIBRATION_ONLY by default; calibration=scored restores the earlier pool
  and writes to *_calscored.json (the token is "scored", not "default", so
  the name says what it does). Each offsets row records its pool
  (offsets_pool). Every offsets-family row is rerun at both levels and the
  README tables regenerated.
- Why: nine molecules x two levels, offsets config: mean hybrid bond RMS vs
  primary references 8.56 -> 5.37 mA (RHF), 4.96 -> 4.13 (B3LYP); vs r_e
  where one exists 6.00 -> 2.30 and 3.33 -> 2.12; CH2ClF and HNCO gain most;
  the five fluorides move <= 0.2 mA. Cost: ozone vs r_e 0.37 -> 1.02 mA at
  B3LYP (H2O2's single O-O against ozone's 1.5-order bond); HNCO and CH2ClF
  angles worse at RHF.
- Alternatives considered: keep it opt-in with a README note; drop H2O2's
  O-O first (chosen after seeing results).
- Source: auto-picked, no answer in 15 min (Q-06, recommended option)
- Revisit if: the full offsets-family rerun reverses the offsets-config
  picture, or more O-O / N-H references arrive (bond-order split).


### D-39 · Next task: why chlorofluoromethane is worse at B3LYP (2026-11-20)
- Decision: T-08 diagnoses why CH2ClF's offsets hybrid is worse at B3LYP
  than at RHF (6.00 vs 2.91 mA vs Vogt r_e^SE; 8.18 vs 5.42 vs its primary
  reference). Diagnostic only, no engine change.
- Why: it is the one molecule that does not improve RHF -> B3LYP, an
  exception the README now states as unexplained; the per-bond pattern from
  T-07 (B3LYP C-Cl +7.4 / C-F -7.2 mA after offsets) fits backlog N16's
  mechanism but was not tested.
- Alternatives considered: an N-H calibration reference search; re-scanning
  the README's sparse-data sigma rows (N2).
- Source: auto-picked, no answer in 15 min (Q-07, recommended option)
- Revisit if: the user picks another option.

### D-40 · Next task: chlorofluoromethane's other isotopologues (2026-11-20)
- Decision: T-09 searches the literature for CH2ClF isotopologues beyond the
  benchmark's two Cl species (13C, D, CHD, CD2) with published ground-state
  constants. Literature first; adding data to the reference entry is a
  separate gate (it changes a benchmark molecule's input and its rows).
- Why: T-08 found the B3LYP error survives because two Cl isotopologues
  cannot see a C-Cl long / C-F short combination; more substituted species
  are the direct test. The benchmark's constants are also 1950s values (NBS
  Monograph 70).
- Alternatives considered: a second C-Cl calibration reference; an N-H
  calibration reference.
- Source: auto-picked, no answer in 15 min (Q-08, recommended option)
- Revisit if: the user picks another option.

### D-41 · Next task: a second C-Cl calibration reference (2026-11-20)
- Decision: T-10 looks for further C-Cl calibration-only references
  (CHF2Cl, CH2Cl2, CHCl3; r_e / r_e^SE with a stated sd <= 0.5 mA, D-35's
  rule), literature first, then measures whether they fix chlorofluoro-
  methane's C-Cl offset miss. Adding entries is a separate gate.
- Why: T-08 -- methyl chloride, the C-Cl class's only other member, misses
  CH2ClF's own C-Cl error by 12.4 mA (RHF, over) / 12.8 (B3LYP, under);
  T-09 -- more isotopologue data would not help under the engine's
  weighting.
- Alternatives considered: correlated (GLS) weighting on CH2ClF (F14); an
  N-H calibration reference.
- Source: auto-picked, no answer in 15 min (Q-09, recommended option)
- Revisit if: the user picks another option.

### D-42 · Measure C-Cl candidates on all nine molecules before adding (2026-11-20)
- Decision: run the offsets fits for all nine molecules at both levels with
  the current pool, the pool + CH2Cl2, and the pool + CHF2Cl (separately),
  from scratch theory geometries; nothing is added to the repository.
  Adding CHF2Cl would also need the user's say-so (it breaks D-35's 0.5 mA
  rule: C-Cl 0.9, C-H 1.1 mA).
- Why: only CHF2Cl narrows CH2ClF's C-Cl miss at both levels (3.1 / 5.4
  from 12.4 / 12.8 mA); CH2Cl2 fixes RHF's only; a better C-Cl centre made
  T-08's RHF fit worse, and new members also move every molecule's C-H
  (and, for CHF2Cl, C-F) offsets (L-17).
- Alternatives considered: add CH2Cl2 now; stop and record the fluorine
  dependence.
- Source: auto-picked, no answer in 15 min (Q-10, recommended option)
- Revisit if: the measurement shows either candidate hurting another molecule.

### D-43 · No second C-Cl calibration reference (2026-11-20)
- Decision: add neither CH2Cl2 nor CHF2Cl to CALIBRATION_ONLY; record the
  measurement (dev/monofluoro_references.py comment, backlog N16).
- Why: offsets fits on all nine molecules (T-10, one entry per unique
  bond, verified by a fresh agent): mean hybrid RHF 5.38 -> 5.57 (+CH2Cl2)
  / 5.70 (+CHF2Cl), B3LYP 4.13 -> 4.11 / 3.91. Neither improves both
  levels; CHF2Cl also breaks D-35 (C-Cl sd 0.9, C-H 1.1 mA). B3LYP's C-Cl
  error grows ~13-15 mA with a fluorine on the carbon, so only a
  fluorinated chloride transfers to CH2ClF at B3LYP.
- Alternatives considered: add CHF2Cl (rule exception; B3LYP -0.22, RHF
  +0.32); add CH2Cl2 (meets D-35; net loss).
- Source: auto-picked, no answer in 15 min (Q-11, recommended option)
- Revisit if: a fluorinated chloride with an r_e sd <= 0.5 mA appears, or
  uncalibrated-class widths stop depending on every class mean (N16).

### D-44 · Next task: decoupled widths for uncalibrated bond classes (2026-11-20)
- Decision: measure, in scratch only, a fallback width for uncalibrated
  classes that does not move with unrelated calibration members, on every
  molecule it reaches at both levels; no engine change without the user.
- Why: T-10 found HNCO's RHF row moves 8.14 -> 8.73 from a C-Cl member
  alone, because uncorrected_class_bias is the RMS of all class means and
  C-Cl's (~80 mA at HF) dominates it.
- Alternatives considered: correlated (GLS) weighting study (F14); r_e^SE
  references for the five r_s molecules (N3).
- Source: auto-picked, no answer in 15 min (Q-12, recommended option)
- Revisit if: the user picks another option.

### D-45 · Drop the robust fallback width; flag the chi2-rescale edge (2026-11-20)
- Decision: keep uncorrected_class_bias as the RMS of class means (no
  engine change); state in the benchmark docstring that isocyanic acid's
  RHF offsets figure (8.14) sits 1.9 mA of sigma_x above the chi2-rescale
  switch; backlog N19 for the switch.
- Why: T-11 (verified): the robust rule (1.4826 x median |class mean|)
  decouples only rows that barely moved (<= 0.13 mA) and costs HF HNCO 3
  mA without decoupling it; HF HNCO's row is a function of sigma_x alone,
  with a jump at ~17.3 mA where the first fit's reduced chi2 passes 4.0.
- Alternatives considered: backlog only (no docstring sentence).
- Source: auto-picked, no answer in 15 min (Q-13, recommended option).
  Option 1 said "README sentence"; the figure is stated in the benchmark
  docstring, not the README, so the sentence went there.
- Revisit if: N19 changes how the rescale fires.

### D-46 · Next task: how many benchmark rows sit near the chi2-rescale switch (2026-11-20)
- Decision: run the benchmark's base and offsets configurations at both
  levels with the optimiser instrumented (first-pass reduced chi2, dof,
  passes) and count rows near a threshold; measurement only.
- Why: T-11 found HF HNCO's offsets row 1.9 mA of sigma_x above the switch
  (N19); whether other published rows are as fragile is unknown.
- Alternatives considered: F14 GLS study; N3 references.
- Source: auto-picked, no answer in 15 min (Q-14, recommended option)
- Revisit if: the user picks another option.

### D-47 · Next task: the chi2-threshold check on the other configurations (2026-11-20)
- Decision: run the remaining benchmark configurations (HF: lam, bob,
  offsets+bob, defect, offsets+defect, cd, offsets+cd, track,
  offsets+track, track_direct, track_quadratic; B3LYP the same minus the
  two cd rows, which were never run there) at thresholds 4 / 3 / 5 with
  the T-12 instrumentation; torsion rows after, if time allows; measurement
  only.
- Why: T-12 covered base / offsets (1 of 36 fragile); the README's best-of
  table takes each leg's best over all configurations.
- Alternatives considered: F14 GLS study; N3 references.
- Source: auto-picked, no answer in 15 min (Q-15, recommended option)
- Revisit if: the user picks another option.

### D-48 · Record T-13's count in the benchmark docstring (2026-11-20)
- Decision: extend the docstring's rescale caveat (scripts/accuracy_upgrades_benchmark.py) from "the only base or offsets row" to the T-13 count: HNCO's six RHF offsets-family rows are one fit and flip together at 3.0 (best-of 5.34 -> 5.93, no win count change); every other row run stays within 1e-5 mA. No engine or row change.
- Why: the README's best-of table takes each leg's best over all configurations, so the base / offsets-only statement understated the reach (four more rows, one best-of figure).
- Alternatives considered: leave the docstring as is (true but incomplete); a README note (the README does not quote 8.14).
- Source: assumption, unconfirmed (within D-47's measurement-only scope)
- Revisit if: the rescale becomes smooth (N19 a) or the rows are rerun.

### D-49 · Next task: diagnose fluoroacetylene's tracked fits (2026-11-20)
- Decision: find why fluoroacetylene's 2nd and 3rd tracked hybrid fits (HF track / offsets+track / track_quadratic) start at reduced chi2 16.00 with dof = n_obs, and why tracking makes the row worse (13.59 -> 19.16 mA); diagnosis first, any fix proposed before it is made.
- Why: an exact 16.00 (= the x4 clamp squared) on three configurations points at a mechanism, possibly a defect, in a configuration the README's best-of table uses.
- Alternatives considered: F14 GLS study; B3LYP torsion rows for T-13's count.
- Source: auto-picked, no answer in 15 min (Q-16, recommended option)
- Revisit if: the user picks another option.

### D-50 · Fix the linear-molecule axial moment in the Watson harmonic term (2026-11-20)
- Decision: in compute_harmonic_alpha's Watson term, drop the axial inverse moment (index 0, A) whenever _rigid_mode_count says the geometry is linear -- the decision the normal modes and the Coriolis pair already use -- instead of only below an absolute I > 1e-8 amu A^2. Add a regression test (linear triatomic bent across I_A = 1e-8) that fails on the old code; rerun and archive fluoroacetylene's RHF track, offsets+track and track_quadratic rows.
- Why: T-14: on a geometry bent by ~1e-4 A the two linearity rules disagree; near the minimum the harmonic term steps 7-10 MHz, and at the tracking slope's off-stationary points it reached -7.5e6 MHz, leaving the tracked fits data-free (chi2 16.00) and the rows at theory (19.16 mA). The fix moves exactly those 3 rows (19.16 -> 13.64, 4.96 -> 4.36, 19.17 -> 13.64); every other row at both levels is bit-identical; best-of tables unchanged.
- Alternatives considered: also project rotations out of off-stationary Hessians in the slope (may move other tracked rows; not now); record only.
- Source: auto-picked, no answer in 15 min (Q-17, recommended option)
- Revisit if: the user picks another option; or the separate jump at the is_linear boundary itself (I_A ~5e-5, +25 MHz) matters for a molecule.

### D-51 · Next task: measure rotation projection in off-stationary alpha Hessians (2026-11-20)
- Decision: measure, on every benchmark row a projection can reach, what projecting translations and rotations out of the Hessian before the alpha normal-mode analysis would change (T-14 verifier: the tracking slope's +-step/2 points are off-stationary and their bends carry 1-18% rotation). Measurement only; any engine change proposed before it is made.
- Why: that contamination amplified the T-14 defect ~1e5x; whether it moves rows on its own is unmeasured.
- Alternatives considered: F14 GLS study; N2 sparse-data sigma re-scan.
- Source: auto-picked, no answer in 15 min (Q-18, recommended option)
- Revisit if: the user picks another option.

### D-52 · Project rigid motions out of the alpha Hessian in the engine (2026-11-20)
- Decision: in harmonic_alpha.py, project translations and rotations (mass-weighted, about the principal axes; the axial rotation left in when _rigid_mode_count says linear) out of the Hessian before both alpha normal-mode analyses (compute_harmonic_alpha and the cubic normal-mode derivative), with the prototype's exact arithmetic so its cached Hessians are reused. Add a test that alpha off a stationary point is rotation-free, rerun every row at both levels from the commit, and update the README and the benchmark docstring.
- Why: T-15: off a stationary point the raw Hessian's rotation leaks into the vibrational eigenvectors and, through the inertia-derivative term's a^{ab}/I_a piece, moved HNCO's offsets-table alpha_B by ~100 MHz (-125.8 vs -28.1 projected, -26.2 at the stationary point); the README's 8.14 mA RHF HNCO best-of came from it. Verified independently (own Hessians, projector, patch). At stationary points rows move <= 2e-3 mA.
- Alternatives considered: also take the offsets configs' alpha at the stationary geometry (removes the 23.2-28.65 mA recipe spread for HNCO offsets; changes what the configs measure; left as a backlog item); leave the engine and document.
- Source: auto-picked, no answer in 15 min (Q-19, recommended option)
- Revisit if: the user picks another option; or a molecule's row depends on the off-stationary recipe (mass-weighted vs valence vs stationary alpha) by more than its README figure's precision.

### D-53 · Next task: the failing test_prior_target check (backlog N20) (2026-11-21)
- Decision: find why test_a_target_prior_keeps_the_target_s_curvature's exact-zero refresh assertion fails, then bound it by a measured scale and show the bound still catches the defect it guards.
- Why: Q-20 option 1 (recommended): small, keeps the CI selection green; cause was unknown.
- Alternatives considered: sum-rule repair of the B3LYP Hessian (N19 b-ii); offsets configs take alpha at the stationary geometry (N19 b-i); done for now.
- Source: auto-picked, no answer in 15 min (Q-20)
- Revisit if: the user picks another option.

### D-54 · Next task: measure the acoustic-sum-rule repair of the B3LYP Hessian (backlog N19 b-ii) (2026-11-21)
- Decision: prototype the translational sum-rule repair on every B3LYP/6-31G(d) Hessian the benchmark consumes (after the disk cache, so the cache stays raw), measure per-molecule alpha and every B3LYP row, check against a converged-grid reference on a second molecule, and propose (or not) an engine change before making one.
- Why: Q-20/Q-21 option 1 (recommended): T-15's AF verifier found pyscf's analytic RKS Hessian lacks the grid-weight response; projection removes the rigid leak but CD3-AF A stays 0.8 MHz off the converged grid, and the repair brought it within 0.04 at no cost.
- Alternatives considered: more r_e^SE references (N3); offsets alpha at the stationary geometry (N19 b-i); done for now.
- Source: auto-picked, no answer in 15 min (Q-21)
- Revisit if: the user picks another option.

### D-55 · Impose the translational sum rule on every Hessian the engine consumes (2026-11-21)
- Decision: an engine helper that subtracts each atom's row sums from its diagonal block and symmetrises (exact for a symmetric input's symmetric part; a no-op on an invariant Hessian, idempotent to ~1e-18), applied where a Hessian enters: the optimizer's quantum state (_run_hessian) and the alpha module's consumers (the rigid-mode projector both mode analyses use, the rigid-direction derivatives, and the displaced Hessians of both cubic schemes). All levels. Test failing on the old code; full suite on 3.12; rerun every row at both levels from the commit; engine rows must reproduce the T-17 prototype's 18; README/docstrings updated.
- Why: T-17: every B3LYP/6-31G(d) Hessian from pyscf's analytic RKS (no grid-weight response) breaks the rule (row sums 2e-4 to 1.9e-2 Ha/bohr^2); the repaired level-3 Hessian matches level 7-9 on alpha (HCOF 0.032, O3 0.012, CH2ClF 0.006 MHz vs 0.40 / 0.49 / 0.82 raw) and CH2ClF's vibrations (within 0.1 cm-1 vs 5); RHF Hessians satisfy it to ~1e-9. Benchmark: 17 of 18 measured rows move <= 0.04 mA; CH2ClF improves vs its r_e^SE (base 9.24 -> 8.95, offsets 5.99 -> 5.91).
- Alternatives considered: alpha only (leaves the prior's curvature wrong -- CH2ClF's 5 cm-1); apply in the pyscf backend (the source; would mix repaired and raw entries in the shared disk cache unless every Hessian were recomputed); don't adopt, document.
- Source: auto-picked, no answer in 15 min (Q-22, recommended option)
- Revisit if: the user picks another option; a backend's Hessian breaks the rotational rule in a way the projection does not cover; or the B3LYP theory geometries are re-converged (N3 found HCOF 2.6e-4 A from its tight minimum, as large an alpha effect).

### D-56 · Next task: measure how far the theory geometries sit from tight minima (backlog N21) (2026-11-21)
- Decision: measure, per molecule at both levels (the nine scored plus the calibration-only ones), the distance from the cached theory geometry to a tight minimum of the same surface -- a Newton step on the cached (sum-rule-repaired) Hessian, checked against real tight optimisations -- and the bond-length changes; then, only if they matter, what they do to the rows. Propose before any engine or benchmark change.
- Why: Q-23 option 1 (recommended): the T-17 grid verifier found formyl fluoride's B3LYP theory geometry 2.6e-4 A from its tight minimum (optimiser gtol 2e-5 Ha/A on the largest component), moving A_e 17 MHz and alpha_A 0.42 MHz -- as large as the Hessian fix.
- Alternatives considered: more r_e^SE references (N3); offsets alpha at the stationary geometry (N19 b-i); done for now.
- Source: auto-picked, no answer in 15 min (Q-23)
- Revisit if: the user picks another option.

### D-57 · DFT geometry optimisation on the energy's own gradient, with a convergence check (2026-11-21)
- Decision: pyscf_backend.optimise() takes, for a DFT mean field, the gradient with the grid-weight response (the exact derivative of the energy it minimises), and after L-BFGS-B checks the final gradient against gtol, warning and recording (last_optimise) when it stopped above it. HF and correlated methods unchanged. Regenerate the B3LYP theory geometries, rerun every B3LYP row, update README/docstrings.
- Why: T-18: without the grid response the gradient is not the energy's derivative, so L-BFGS-B stops on ftol where the energy stops falling -- B3LYP theory geometries left |g| up to 3.2e-4 Ha/A (gtol 2e-5), bonds up to 0.24 mA off the energy's minimum (FE, HCOF, VF), silently; with the grid response all 12 converge to <= 1.4e-5 and HCOF / ozone land nearer the level-9 minimum (bond RMS 0.093 -> 0.047, 0.010 -> 0.006 mA). RHF geometries are converged to 0.008 mA and do not change.
- Alternatives considered: convergence check only; document as a limitation; grid response in run_gradient too (changes the gradient every fit sees -- not measured, left out).
- Source: auto-picked, no answer in 15 min (Q-24, recommended option)
- Revisit if: the user picks another option; or a fit's own gradient term turns out to need the grid response too.


### D-58 · Next task: measure the grid-response term the fit's gradient leaves out (backlog N22) (2026-11-21)
- Decision: measure, at every B3LYP/6-31G(d) theory geometry, the difference between pyscf's default RKS gradient (what run_gradient returns) and the grid-response gradient, and what it does to the fit: in the benchmark's target-prior mode (expected nothing: the step replaces the gradient with H(x - x_target)) and in the CLI's no-target mode (the prior's centre is x_ref - H^-1 g, so it moves by H^-1 dg). Gradient cost with and without. Propose before any change.
- Why: Q-25 option 1 (recommended): D-57 fixed optimise() but left run_gradient on the default gradient, unmeasured.
- Alternatives considered: more r_e^SE references (N3); offsets alpha at the stationary geometry (N19 b-i); done for now.
- Source: auto-picked, no answer in 15 min (Q-25)
- Revisit if: the user picks another option.

### D-59 · The fit's DFT gradient: flagged, not changed (2026-11-21)
- Decision: leave run_gradient and run_hessian's gradient on pyscf's default RKS gradient (no grid-weight response); document the effect in the README's results provenance and the backend's docstrings; backlog N22 stays open as a flagged trade-off for the user.
- Why: T-19: the benchmark cannot see it (target prior; rows bit-identical with the gradient replaced or corrupted); CLI fits (no target) centre the quantum prior up to 0.27 mA (bond) off the energy's minimum, and with the grid response on both gradients the two measured CLI answers move <= 0.14 mA (bond RMS HCOF 2.53 -> 2.49, FE 6.68 -> 6.61) for 7-14% more wall time. The user's stated preference: accuracy-efficiency trade-offs are flagged, not implemented.
- Alternatives considered: implement (needs the user's say-so); measure a cost-neutral variant first (one grid-response gradient per Hessian, its correction reused between); done for now.
- Source: auto-picked, no answer in 15 min (Q-26; the only option consistent with the stated preference)
- Revisit if: the user chooses to implement it, or a cost-neutral variant is measured.
- Correction (2026-11-21, T-19 fact-check): the 7-14% cost in Q-26 and above was wrong -- the verifier's wrapper computed a second gradient on every patched call. Timed with exactly the change (two alternating CLI runs each): formyl fluoride 55.5 / 55.4 -> 53.5 / 53.1 s (no slower), fluoroethane 122.8 / 128.2 -> 126.4 / 135.8 s (~4%, the repeats' own spread). Still a cost, so still the user's call under the stated preference; the decision stands until they choose.

### D-60 · Inertial-defect check: against the config's own structure (2026-11-21)
- Decision: the validator's inertial-defect warning compares each isotopologue's observed defect with the one its config geometry gives (geometry.method coords, the isotopologue's masses), warning beyond 1.0 amu*A^2 + 10% of the structure's own; without coordinates it warns only on a defect above +1.0 (no structure gives one). A separate warning when the labelled constants are not ordered A >= B >= C (what a label swap produces, and what the old two-sided rule caught as a large negative defect).
- Why: Q-27 option 1. The old rule warned on |defect| > 1, but I_c - I_a - I_b = -2 P_c is large and negative for every non-planar molecule (fluoroethane -6.3 to -7.7: false positive, T-19 N3). Measured T-20: observed vs reference structure, 37 benchmark isotopologues, gap -0.070 to +0.113; vs the benchmark's start geometries <= 0.26 (7.5%); fluorobenzene's bad constants +5.6.
- Alternatives considered: one-sided only (misses label swaps and negative errors on planar molecules); build every geometry form (smiles, pubchem, bonds) at validation (needs RDKit / the network).
- Source: auto-picked, no answer in 15 min (Q-27)
- Revisit if: a real config's start geometry misses its own defect by more than the tolerance.

### D-61 · Next task: re-measure the README's "which objective" rows (backlog N2) (2026-11-21)
- Decision: re-measure, at HF/6-31G with each script's own data, start and settings, the fluorobenzene (1 and 8 isotopologues) and monofluoro (parent only, all species) rows of the README's "Which objective to use" table, with the objective passed explicitly: split, joint at the calibrated default, joint at 0.003-0.050 A. Then correct the table and its prose; fix the scripts whose "split" leg passes nothing.
- Why: Q-28 option 1. The rows' 0.005 A predates the Cartesian-alpha units fix; and MolecularOptimizer's default objective became joint at 7216d87 (2026-08-14) while fluorobenzene_full_data.py, monofluoro_benchmark.py and monofluoro_tune.py still get their "split" legs by passing no objective_mode -- so a "split" number from them since then may be joint at the calibrated width.
- Alternatives considered: auto_systematic_sigma magnitudes (F13); implement N22 (user's call); done for now.
- Source: auto-picked, no answer in 15 min (Q-28)
- Revisit if: the user picks another option.

### D-62 · Next task: measure how far plain joint fits stop from their optimum (backlog N23) (2026-11-21)
- Decision: measure, at HF/6-31G on the nine benchmark molecules from theory's minimum and from a 0.03 A displaced start, the distance from a plain joint fit (no target prior, as the CLI runs) to the answer restarts settle on (three passes in a row under 1e-5 A RMS), and what each remedy recovers and costs: the engine's refresh_hessian_at_answer (one Hessian; quantize uncertainty already calls it) and orca_update_thresh 0.001. Propose before any change; a remedy that adds cost to every run is the user's call (stated preference).
- Why: Q-29 option 1. T-21: fluorobenzene from a displaced start stops 3.7-4.1 mA (largest atom) and 1.3-1.4 mA of bond RMS from its settled answer; the plain fit skips the at-answer refresh by design ("it costs one Hessian").
- Alternatives considered: auto_systematic_sigma magnitudes (F13); implement N22 (user's call); done for now.
- Source: auto-picked, no answer in 15 min (Q-29)
- Revisit if: the user picks another option.

### D-63 · The plain fit's stop short of its optimum: flagged, not changed (2026-11-21)
- Decision: leave `run` (the plain fit) without the at-answer Hessian refresh; document the gap in the README's Running section and refresh_hessian_at_answer's docstring; backlog N23 stays open as a flagged trade-off.
- Why: T-22: through `cli run` (HF/6-31G, HCOF and CH2ClF, warm and displaced starts) the plain answer is 0.03-0.6 mA rms (1.4 max atom) from its own optimum and its bond RMS moves up to 0.5 mA either way; the refresh reaches the optimum and removes a 0.5 mA thread-count variation for one Hessian (+15-21% wall time). The user's stated preference: accuracy-efficiency trade-offs are flagged, not implemented.
- Alternatives considered: refresh at the end of every plain run; an opt-in config key (default off); done for now.
- Source: auto-picked, no answer in 15 min (Q-30; the only option consistent with the stated preference)
- Revisit if: the user chooses either alternative.

### D-64 · Next task: the multistart's stale-energy ranking (backlog N24) (2026-11-21)
- Decision: measure, per start of a `cli run`, the energy the selection uses (the last quantum point's), the fit's own quadratic-model energy at the answer (free) and the true SCF energy at the answer, and which start each ranks first; then propose a fix before making it.
- Why: Q-31 option 1 (recommended). T-22's CLI verifier: reported per-start energies off by up to 6.3e-4 Ha against real differences of ~1e-5; formyl fluoride picked the wrong start and its restart chain oscillates.
- Alternatives considered: auto_systematic_sigma magnitudes (F13); implement N22 / N23 (user's call); done for now.
- Source: auto-picked, no answer in 15 min (Q-31)
- Revisit if: the user picks another option.

### D-65 · The multistart's stale per-start energy: flagged, not changed (2026-11-21)
- Decision: keep select_best_result's ranking; document in its docstring (and at _run_single_start) that each start's `energy` is the last quantum point's, with T-23's measurement; reword backlog N24 to the underlying issue.
- Why: T-23, 10 CLI runs (5 molecules x warm/cold, 30 starts): the stale energy is 8.6e-5 Ha (median), up to 1.6e-3, from the energy at the answer, yet it put the lowest-at-the-answer start first in 7/10; the model energy at the answer (free) 8/10; every miss of either was between starts within 1.4e-6 Ha, 0.15-12 mA apart along flat directions, where no energy ranking is meaningful. Re-ranking would change reported answers by up to 12 mA with no measured accuracy gain.
- Alternatives considered: rank and report by the model energy at the answer (free); by the true energy (one SCF per start); done for now.
- Source: auto-picked, no answer in 15 min (Q-32)
- Revisit if: a case shows starts whose energies at their answers differ by more than the model's error but are misranked; or the report's per-start energy is used for anything beyond ranking.

### D-66 · Next task: auto_systematic_sigma's magnitudes (backlog F13) (2026-11-21)
- Decision: measure the inertial-defect estimate (defect_model_sigma) behind model_error.auto against per-species B0-Be gaps -- the benchmark's own B3LYP VPT2 correction (0.5 |alpha_sum|) on nine molecules, and the r_e^SE structures in the repo as an independent yardstick -- and propose before any change.
- Why: Q-33 option 1 (recommended): F13 recorded it 3-10x off on water A and B.
- Alternatives considered: more r_e^SE references (N3); implement N22 / N23 (user's call); done for now.
- Source: auto-picked, no answer in 15 min (Q-33)
- Revisit if: the user picks another option.

### D-67 · model_error.auto (and the no-sigma fallback) use the flat relative default (2026-11-21)
- Decision: where a species gives no systematic sigma and auto_systematic_sigma is on, or gives no sigma at all, the engine fills in DEFAULT_SIGMA_REL_ABC (1% of A, 0.5% of B and C) instead of the inertial-defect estimate (defect_model_sigma, kept as a diagnostic). README, docstrings and the runner's comment corrected; a test that fails on the old code; CI selection; fact-check.
- Why: T-24: against the benchmark's B3LYP VPT2 gaps on seven molecules the defect estimate ran 0.17-8.9x (A), 0.05-6.1x (B), 0.04-1.06x (C) -- too small on B and C everywhere but water (fluoroethane 20-25x) -- and against the r_e^SE gaps 0.14-0.40 on B and C; the flat default 1.0-2.5 / 0.58-1.17 / 0.23-0.83 (VPT2) and 0.68-1.05 / 0.58-0.80 on B / C (r_e^SE). No compute cost; only opt-in users' widths (and API species with no sigma) change.
- Alternatives considered: flag only; remove model_error.auto; done for now.
- Source: auto-picked, no answer in 15 min (Q-34)
- Revisit if: a per-species estimate that beats the flat fractions on both yardsticks is found (the VPT2 correction itself already supplies its sigma when one is computed).

### D-68 · Next task: the other two defect-based corrections (2026-11-21)
- Decision: check defect_bias_floor and defect_bias_scale for the per-component split D-67 removed from the model-error estimate; propose before any behaviour change.
- Why: Q-35 option 1 (recommended).
- Outcome (T-25, by reading the code): defect_bias_scale multiplies all three components' sigmas by one ratio |defect after| / |defect before| -- no per-component split, nothing to change. defect_bias_floor floors each sigma at defect_model_sigma of the corrected constants (the split), but it is off by default and unreachable from MolecularOptimizer and the CLI (only resolve_corrections(defect_bias_floor=True), in tests), and its own docstring records it as superseded by the scale. Docstring note added; no measurement needed.
- Alternatives considered: make model_error.auto the default (user's call); implement N22 / N23 (user's call); done for now.
- Source: auto-picked, no answer in 15 min (Q-35)
- Revisit if: defect_bias_floor is wired into the engine.

### D-69 · Next task: say when multistart answers are near-tied but far apart (backlog N24) (2026-11-21)
- Decision: measure the tie and distance thresholds on T-23's ten CLI runs, propose the exact reporting behaviour, then build it; no extra quantum calls, ranking unchanged (D-65).
- Why: Q-36 option 1 (recommended). T-23: near-tied starts (within 1.4e-6 Ha true) sit up to 12 mA apart, so the reported answer is effectively arbitrary, and nothing says so.
- Alternatives considered: F3 hygiene; model_error.auto as default, N22, N23 (user's call); done for now.
- Source: auto-picked, no answer in 15 min (Q-36)
- Revisit if: the user picks another option.

### D-70 · Report multistart near-ties (2026-11-21)
- Decision: build the near-tie report as proposed in T-26 (model energy at each start's answer; near_tied_starts with 5e-5 Ha and 2 mA; stored on the best result, printed, listed in the md / html reports under "Best start"; "Final energy" relabelled as the last quantum point's; ranking unchanged).
- Why: T-26 thresholds from the T-23 data (model energy error 90th percentile 2.5e-5 Ha; flags 5 of 10 runs, the methyl-torsion molecules and VF cold, 8.7-20.6 mA apart).
- Alternatives considered: bundle only; configurable thresholds; done for now.
- Source: auto-picked, no answer in 15 min (Q-37)
- Revisit if: the flag fires on cases where the starts are not genuinely undecided.

### D-71 · Next task: F3 hygiene (BOMs, scripts package, rigid-mode test) (2026-11-21)
- Decision: confirm and fix three F3 items: the UTF-8 BOMs, `scripts/` as a namespace package, and the `all(s < 1.0)` proxy in test_rigid_modes_do_not_leak_into_the_widths.
- Why: Q-38 option 1 (recommended).
- Outcome (T-27): BOMs were in 57 tracked .py files (F3 named two, quantize.py and spectral.py, which had them too); every one failed ast.parse on utf-8-decoded text; stripped (first line only), all 243 parse. `scripts/` as a namespace package lost to a regular `scripts` package placed later on sys.path (measured: ImportError on scripts.uncertainty_plots, which cli.py imports); `scripts/__init__.py` added, after which ours wins. The test now asserts the covariance's rigid share < 1e-10 (measured 4e-17) and bond widths < 1e-3 A (measured 2.8e-4); with the rigid directions let into physical_basis it fails (share 1.0, widths 1.2e-2 A), where the old assertion passed.
- Alternatives considered: N19 chi-square rescale switch; model_error.auto as default, N22, N23 (user's call); done for now.
- Source: auto-picked, no answer in 15 min (Q-38)
- Revisit if: -

### D-72 · Next task: test-suite hygiene (writes into the repo, force-field tests' partial file) (2026-11-22)
- Decision: find every test that writes into the repository instead of tmp_path and make it write to tmp_path; make the force-field multireference tests skip, not KeyError, on a partial gitignored output/theory_geometries_hf_6-31g.json.
- Why: Q-39 option 1 (recommended). F3: the suite left 21 run directories in output/runs on the T-27 run alone.
- Alternatives considered: N19 chi-square rescale switch; model_error.auto as default, N22, N23 (user's call); done for now.
- Source: auto-picked, no answer in 15 min (Q-39)
- Revisit if: -

### D-73 · Next task: the chi-square rescale switch (N19 a) -- measure, then propose (2026-11-22)
- Decision: measure how close the current benchmark fits sit to the rescale's switch points (reduced chi2 4 and 1/4), then propose; no behaviour change without a proposal; any accuracy/efficiency trade-off flagged, not implemented.
- Why: Q-40 option 1 (recommended).
- Alternatives considered: embed the multireference test geometries; model_error.auto as default, N22, N23 (user's call); done for now.
- Source: auto-picked, no answer in 15 min (Q-40)
- Revisit if: -

### D-74 · Keep the chi-square rescale switch; record its checks (2026-11-22)
- Decision: keep the switch (threshold 4, two-sided) unchanged; MolecularOptimizer.run keeps one record per rescale check (chi2_rescale_checks: reduced chi-square, dof, outcome, factor) and its dof gate reuses the dof reduced_chi_square() computed; accuracy_upgrades_benchmark's hybrid_fit hands the checks back through an `info` dict and each row stores them; the benchmark docstring's rescale caveat gives the 03e7d03 margins. No fit's answer changes.
- Why: T-29 measured that no current result is decided by the switch: the nearest fits sit at 1.853 (HF HNCO offsets, 2.2x below 4) and 0.2175 / 0.2267 (B3LYP water base / ozone offsets, 13% / 10% below 1/4), and turning the rescale off moves those rows by 9e-10 and 1e-5 mA. A continuous rescale would move every firing fit (340 of 362 at T-15) for no measured benefit. Recording the checks lets the next rerun show a near-switch fit without instrumentation.
- Alternatives considered: docstring only; a continuous rescale (flagged, not recommended); done for now.
- Source: auto-picked, no answer in 15 min (Q-41)
- Revisit if: a rerun's chi2_rescale_checks show a check in [3, 5] or [1/5, 1/3] whose rescale-off row differs by more than 1e-3 mA.

### D-75 · Next task: the rescale's high-side widening while the sigma floor binds (N25) -- measure, then propose (2026-11-22)
- Decision: measure on real fits how often a widening refit runs on unchanged weights and how far the widening falls short, then propose (skip a refit whose weights did not change; or widen the weighting sigma); no behaviour change without a proposal; flag any accuracy/efficiency trade-off.
- Why: Q-42 option 1 (recommended).
- Alternatives considered: embed the multireference test geometries; model_error.auto as default, N22, N23 (user's call); done for now.
- Source: auto-picked, no answer in 15 min (Q-42)
- Revisit if: -

### D-76 · Chi-square rescale: a pass that moves no weight does not refit (N25 (a)) (2026-11-22) · superseded by D-77
- Decision: after scale_sigma, if the stated sigmas changed but every weighting sigma (_effective_sigma) is bit-identical, record "weights unchanged" and go to the next pass without refitting; keep scaling exactly as before. Only when nothing else in the fit reads the stated sigma (autoconfig off, no mass-dependent correction).
- Why: Q-43 option 1 (recommended). Departure from its wording, which said "stops": a stop would change answers (5 MHz water: the third x4 pass crosses C's 278 MHz floor; stopping at pass 1 would lose it). Skip-and-continue keeps "no result change", which the option promised: 17 analytic-water cases bit-identical (coords, sigmas, chi2 sequence, widths), 0-3 fewer fits each. Real fits: 0 of 86 script fits and 0 of 362 benchmark fits widen, so their answers cannot change.
- Alternatives considered: widen the weighting sigma itself (accuracy change, user's call, still open as N25 (b)); docstring only; done for now.
- Source: auto-picked, no answer in 15 min (Q-43); the skip-and-continue refinement is an assumption, unconfirmed
- Revisit if: a fit path reads the stated sigma outside _effective_sigma (the guard must then include it).

### D-77 · Revert D-76: keep the refit on unchanged weights (2026-11-22)
- Decision: restore run() as before 5eb7554 and add a comment saying why a pass whose weights did not change still refits; the skip's tests go with it.
- Why: the independent verifier refuted "bit-identical": a refit on identical weights is a no-op only after a fit that stopped at a stationary point. After a plateau or max_iter stop it keeps optimising (reproduced: water 5 MHz from a shifted start, chi2/nu 201.96614 -> 201.96841 -> 201.96874; final chi2 132.27626 refitting vs 132.27695 skipping; pyscf HF water 1.3e-10 A). So the skip trades convergence for time, which the stated preference says to flag, not implement. It never fires in a measured real fit (0 of 86 script fits, 0 of 35 benchmark fits), so it saved nothing real.
- Alternatives considered: skip only after a "converged" stop (the plateau stop is what these fits end on, so it would rarely fire, and bit-identity is still not guaranteed; diagnostics such as history length and iteration counts differ even then); keep D-76 as is (implements a trade-off).
- Source: assumption, unconfirmed (my call on the verifier's finding: reverting restores the behaviour the user had)
- Revisit if: the rescale becomes reachable from the CLI or config, or a real fit is seen refitting on unchanged weights.

### D-78 · Next task: does the reported width cover the multistart ambiguity? (N24) (2026-11-22)
- Decision: measure, for T-23's ten CLI runs rerun at HEAD, whether the selected start's reported 1-sigma bond and angle widths cover the distance to its near-tied rivals (|dq| / sigma per coordinate); then propose; no behaviour change without a proposal.
- Why: Q-44 option 1 (recommended). D-65 measured the ranking and D-70 reports near-ties; what is left of N24 is whether the arbitrariness is already inside the stated uncertainty or outside it.
- Alternatives considered: N8 (b) distortion sigma floor; N3 references; done for now.
- Source: auto-picked, no answer in 15 min (Q-44)
- Revisit if: -

### D-79 · The near-tie note says how far the reported coordinates move, in sigma (2026-11-22)
- Decision: near_tied_starts adds max_shift_in_sigma and max_shift_coordinate per listed start (largest |q_other - q_selected| / sigma_selected over the bonds, angles and dihedrals both posteriors carry; dihedrals wrapped; None without both posteriors); near_tie_note prints it. No extra compute; ranking and answers unchanged.
- Why: Q-45 option 1 (recommended). T-31: the 7 near-tied pairs in 10 CLI runs are 8.6-20.6 mA apart at the largest atom but move the reported bonds and angles by at most 0.29 sigma (median over the pairs 0.13; the commit message's 0.11 is the bonds-only median), so the note's atom distance alone overstated what a near-tie changes.
- Alternatives considered: docstring only; records only; done for now.
- Source: auto-picked, no answer in 15 min (Q-45)
- Revisit if: a run lists a start whose shift is above 1 sigma (then the reported width does not cover the ambiguity).

### D-80 · Next task: does the 0.01 MHz distortion sigma floor swamp heavy molecules' rows? (N8 (b)) (2026-11-22)
- Decision: measure, for the reference molecules, the harmonic DJ / DJK / DK the engine predicts (HF/6-31G Hessian) against the row sigma's 0.01 MHz floor: how many rows the floor sets, and by what factor it cuts their weight; then propose; no behaviour change without a proposal.
- Why: Q-46 option 1 (recommended). No reference molecule carries observed distortion constants (the benchmark docstring says the gate is data), so the predicted constants stand in for the observed ones the floor is applied to.
- Alternatives considered: N3 references; N7 split widths; done for now.
- Source: auto-picked, no answer in 15 min (Q-46)
- Revisit if: -

### D-81 · Distortion rows: flag the measured hazard, keep the floor (2026-11-22)
- Decision: no behaviour change. README's centrifugal-distortion note and a comment at the floor in SpectralEngine._cd_rows give T-32's numbers; backlog N8 updated.
- Why: Q-47 option 1 (recommended). T-32, as shipped: with synthetic distortion data the rows slow the fit (no rows 11-12 iterations; with rows 4 of 9 stopped after 59-133, 5 still moving at 200) and constants 30% off the prediction move bonds up to 42 mA, up to 2.9 of a bond's width; removing the 0.01 MHz floor moved bonds 0.2-31 mA, closer to the reference in only 3 of 9. (Commit 37cc82a's message and first README text said 59-199, 11-13, 6 of 18 and 45 mA, mixing in the no-floor runs and miscounting; corrected after the fact-check. T-33 then showed the 42 mA came from autoconfig-off fits that had not converged; with autoconfig on, the default, the moves were 1.1-3.5 mA; README corrected again.) No observed distortion constants for these molecules exist in the repo to settle the weighting.
- Alternatives considered: measure where the pull goes and what sigma keeps a model-sized mismatch inside the widths (accuracy-side, the user's call); remove the floor (accuracy change, not auto-picked); done for now.
- Source: auto-picked, no answer in 15 min (Q-47)
- Revisit if: published distortion constants for a reference molecule are added, or a user fits distortion rows on a heavy molecule.

### D-82 · Next task: why distortion-row fits do not converge (2026-11-22)
- Decision: diagnose the non-convergence T-32 found (as shipped 5 of 9 fits with distortion rows still taking full steps at 200 iterations, 11-12 without rows): the rows' Jacobian against finite differences, the prediction moving at Hessian refreshes, oscillation; then propose.
- Why: Q-48 option 1 (recommended). A fit that does not reach its own optimum makes every number it reports a stopping point, not an answer.
- Alternatives considered: N3 references; N7 split widths; done for now.
- Source: auto-picked, no answer in 15 min (Q-48)
- Revisit if: -

### D-83 · Next task: measure a growing trust radius on the scripts' fits (N26) (2026-11-22)
- Decision: prototype the standard trust-region growth (ratio > 0.75 with the step at the radius doubles it, capped at the start radius) by monkeypatch, and measure on fits without distortion rows, autoconfig off as the scripts run them: iterations, stop reason and answers against the shipped code; measurement only, no behaviour change.
- Why: Q-49 option 1 (recommended). T-33: adapt_lambda never enlarges the radius, so autoconfig-off fits crawl after early rejections; any fix changes every such fit's path, so its effect on the fits that already converge must be known first.
- Alternatives considered: settle the optimum in the distortion cases; N3 references; done for now.
- Source: auto-picked, no answer in 15 min (Q-49)
- Revisit if: -

### D-84 · Close N26: keep the trust rule as it is (2026-11-22)
- Decision: no code change. The standard trust-radius growth (rho > 0.75 with the step at the radius doubles it, capped at the pass's start radius) is not adopted; backlog N26 closed as measured, the narrowed cause of the distortion crawl recorded in N8 (f).
- Why: Q-50 option 1 (recommended). T-34: on nine molecules' plain joint fits (HF/6-31G, autoconfig off, no distortion rows) the rule never enlarged the radius -- its condition fired only before any rejection, at the cap -- and answers were bit-identical at 40 and 200 iterations; on the distortion crawl (formyl fluoride x1.0) it grew the radius 25 times and 24 of the doubled steps were refused (30 rejections against 6), still 200 iterations. The crawl is the step model failing beyond ~2 mA, not the radius bookkeeping.
- Alternatives considered: diagnose why steps beyond ~2 mA fail on distortion-row fits; N3 references; done for now.
- Source: auto-picked, no answer in 15 min (Q-50)
- Revisit if: a fit without distortion rows is seen crawling at a shrunken radius (fluoroacetylene crawls at ~95% of its radius and is the nearest case).

### D-85 · Next task: why distortion-row steps beyond ~2 mA fail the ratio test (2026-11-22)
- Decision: along the steps a distortion-row fit takes and refuses, split the objective change into the rotational rows, the distortion rows and the quantum term, and compare each with its Gauss-Newton prediction; check the rows' curvature; then propose.
- Why: Q-51 option 1 (recommended). T-33/T-34 ruled out the Hessian refresh, the rows' Jacobian and the trust bookkeeping; the step model failing beyond ~2 mA is what is left.
- Alternatives considered: N7 split widths; N3 references; done for now.
- Source: auto-picked, no answer in 15 min (Q-51)
- Revisit if: -

### D-86 · Distortion-row crawl: document the cause, no solver change (2026-11-22) · superseded by D-87
- Decision: README's distortion note and backlog N8 (f) say the crawl comes from the step model: the distortion rows pull along directions the rotational constants do not see to first order, where the rotational residuals' curvature (dropped by Gauss-Newton) outweighs their linear change beyond ~2 mA. No solver change.
- Why: Q-52 option 1 (recommended). T-35: on 56 refused steps of four formyl fluoride fits the rotational rows' change departs from the linear model by a median 1.9x the linear change (0.21 on accepted steps under 2 mA); the distortion rows' terms are 15-187x smaller; the steps lie entirely in the null space after iteration 20 (FF x1.0). Distortion fitting is opt-in and no reference molecule has observed constants to test a fix against.
- Alternatives considered: prototype a second-order term for the rotational rows along the step and measure it (a solver change; the user's call); N7 split widths; done for now.
- Source: auto-picked, no answer in 15 min (Q-52)
- Revisit if: observed distortion constants for a reference molecule are added, or a fit without distortion rows shows the same refused-step pattern.

### D-87 · The crawl is an orientation defect in the distortion prediction; README corrected (2026-11-22)
- Decision: correct the README note (D-86's mechanism was wrong) and propose a fix (Q-53) rather than leave it documented.
- Why: the fact-check of 5722ff2 (fc35) found the steps are rigid rotations (share >= 0.9998), the structural part of each step is linear (<= 0.002), and the distortion prediction changes under rotation; confirmed with my own check (t35/rotcheck.py): a 0.01 rad rotation moves the predicted constants up to 5.0e-3 relative, A/B/C 1e-15. The "curvature" D-86 cited is the stretch of a straight-line step along a rotation.
- Alternatives considered: keep D-86's documentation (wrong); fix without asking (a behaviour change to agreed doc-only work: asked as Q-53).
- Source: assumption, unconfirmed (my reading of the verifier's finding, which I reproduced)
- Revisit if: the fix shows the rotation is not the whole cause.

### D-88 · Fix: predict the distortion constants in the Hessian's own frame (2026-11-22)
- Decision: SpectralEngine.set_hessian_for_cd takes the geometry the Hessian was computed at (MolecularOptimizer passes _hessian_ref_coords at all three hand-offs); _predict_cd_for_iso aligns the trial geometry onto it (unweighted Kabsch, as _run_hessian rotates a held Hessian) before predicting. Without a stated geometry (direct engine use, tests) nothing changes.
- Why: Q-53 option 1 (recommended). T-35: the prediction kept the Cartesian Hessian in its own frame, so a 0.01 rad rotation moved DJ/DJK/DK up to 0.5% while A/B/C did not move; the fit turned the molecule to fit the rows. A correctness fix, opt-in distortion fits only.
- Alternatives considered: project rigid modes out of the rows' Jacobian (leaves the prediction orientation-dependent); leave it documented; done for now.
- Source: auto-picked, no answer in 15 min (Q-53)
- Revisit if: the distortion fits still crawl after the fix.

### D-89 · Next task: linear molecules' distortion prediction (N27) (2026-11-22)
- Decision: measure what compute_cd_constants and the distortion rows do for a linear molecule (at linear and slightly bent geometries), and what the rows should be (a linear molecule has one quartic constant, D); then propose; no behaviour change without a proposal.
- Why: Q-54 option 1 (recommended). T-36's verifier: fluoroacetylene's predicted DJ ~1e8 MHz at bent geometries, and rotation-dependent by up to 35x with an exactly linear reference.
- Alternatives considered: N7 split widths; N3 references; done for now.
- Source: auto-picked, no answer in 15 min (Q-54)
- Revisit if: -

### D-90 · Linear molecules: D only, from the perpendicular axes (2026-11-22)
- Decision: compute_cd_constants treats a geometry with I_min/I_max < CD_LINEAR_REL_TOL (1e-3) as linear and returns D = -(tau'_bb + tau'_cc)/8 as DJ (DJK, DK, the asymmetry parameters NaN, reduction "linear"); the distortion rows fit DJ alone for such a prediction and drop a stated DJK / DK with a note. README says to give D as DJ.
- Why: Q-55 option 1 (recommended; deadline passed with no answer). T-37: the asymmetric-top path gave DJ 1e11-1e13 MHz for fluoroacetylene and HCN bent 0.5-3 deg; the perpendicular-axis D is smooth (<= 0.35% at 5 deg); the ratio separates the reference set by 13x (HNCO 1.3e-2 against <= 5.6e-4 for the linear two bent 5 deg). Non-linear predictions bit-identical on one Hessian (nine molecules).
- Alternatives considered: refuse distortion rows for linear molecules; document only; done for now.
- Source: auto-picked, no answer in 15 min (Q-55)
- Revisit if: a quasi-linear molecule (I_min/I_max near 1e-3) is fitted.

### D-91 · Pin the linear branch once per isotopologue (fixes a regression from D-90) (2026-11-22) · rule revised by D-92
- Decision: the distortion rows decide linear-or-not once per isotopologue, with the reduction (SpectralEngine._cd_reduction): "linear" when no isotopologue observes A and the first geometry's I_min/I_max < CD_LINEAR_PIN_REL_TOL (2e-2), or when cd_reduction: linear is stated. compute_cd_constants switches by geometry only for reduction "auto" (CD_LINEAR_REL_TOL 1e-3); an explicit A, S or linear is honoured. The report says when stated DJK / DK are dropped; the harmonic printout gives D for a linear molecule.
- Why: the verifier of 5731f0c found D-90's per-geometry switch broke fits: just past 1e-3 the prediction took the asymmetric-top path while finite-difference steps fell in the linear branch (DJK, DK NaN), the Jacobian filled with NaN and the SVD failed -- a CLI HCN + DCN fit aborted where the parent commit completed (multistart jitter puts 12-15% of starts past 1e-3). Fixed: its reproducer gives one finite DJ row and the SVD succeeds at the threshold; the same CLI config completes with both isotopologues pinned linear and the dropped keys reported.
- Alternatives considered: refuse distortion rows for linear molecules; a single per-geometry threshold (crashes at the boundary); an explicit flag only (misses the common case).
- Source: assumption, unconfirmed (a fix of my own regression, within D-90's scope)
- Revisit if: a symmetric top with only B observed and I_min/I_max under 2e-2 is fitted (it would be pinned linear; state cd_reduction A or S).

### D-92 · The linear pin: B alone observed and atoms near the axis; diatomics; the table pinned too (2026-11-22)
- Decision: pin "linear" only when every isotopologue observes B alone and every atom of the first geometry lies within CD_LINEAR_PIN_OFF_AXIS_ANG (0.4 A) of the molecule's axis (replacing D-91's no-A / inertia-ratio rule); the linear branch also serves a pinned diatomic; the harmonic report table takes the pinned reduction.
- Why: the verifier of 86c99da refuted D-91: HNCO (B and C observed, no A) and short B-only symmetric tops (CH3C#CCN, ratio ~1.3e-2) were pinned linear, and a diatomic pinned linear raised "Unknown reduction 'LINEAR'" (the branch needed 3 atoms; at 5731f0c CO built its rows). Measured: 20000 jittered HCN / fluoroacetylene starts reach 0.21 A off-axis; every bent reference molecule has an atom >= 0.44 A off (ozone), methyl hydrogens ~1.0 A. The diatomic's D matches 4B^3/omega^2 to 1e-3 on an analytic Hessian.
- Alternatives considered: a tighter inertia ratio (2x margins at best, fails on HNCO's observed C); an explicit flag only.
- Source: assumption, unconfirmed (fix of my own regression within D-90's scope)
- Revisit if: a linear molecule's isotopologue lists C, or a molecule with every atom within 0.4 A of its axis is not linear.

### D-93 · Next task: diagnose fluoroacetylene's crawl (N28) (2026-11-22)
- Decision: T-38 diagnoses why fluoroacetylene's plain joint fit crawls (57-58 iterations, last steps 3-6e-3 A), starting from the hypothesis that the solver treats a linear molecule's 5 rigid modes as 6; then propose a fix.
- Why: Q-56's recommended option; diagnosis is reversible and the crawl means the reported geometry is not an optimum.
- Alternatives considered: N7 split widths; N3 reference search; done for now.
- Source: auto-picked, no answer in 15 min (Q-56)
- Revisit if: the user picks another option.

### D-94 · Cartesian steps use the Jacobian with its rigid part removed (2026-11-22)
- Decision: in Cartesian mode the stacked Jacobian the step, its rank and the ratio test use is J P_rigid (the unweighted rigid projector at the current geometry), under the same project_rigid_modes flag as the quantum terms.
- Why: T-38: near-linear molecules (B ~ C, gap/scale < 1e-4) take the finite-difference Jacobian, which leaks 1.5e-5 of |J| into rigid motion; the joint matrix has only the 1e-8 floor and lambda there, so the step became 95% translation/rotation and the fit crawled (fluoroacetylene 57 iterations, stopped 2.6 mA from its optimum). The true Jacobian has no rigid part, so the projection is exact; prototype: fluoroacetylene 19 iterations (same as the analytic Jacobian), 8 other molecules unchanged to 1e-6 mA.
- Alternatives considered: the analytic Jacobian nearer degeneracy (Q-57 option 2, not chosen); a README note only.
- Source: auto-picked, no answer in 15 min (Q-57)
- Revisit if: a Jacobian row is found that legitimately depends on the molecule's position or orientation. Found (T-38 verifier): the conformer mixture (lab-frame offsets); the projection is skipped for it (rows unprojected, results as before). _chi2_dof counts the same projected Jacobian.

### D-95 · Next task: measure the internal prior's angle-row units (N29) (2026-11-22)
- Decision: T-39 measures how much InternalPriorEngine's angle/dihedral Jacobian (57.3x too small against its degree residuals) moves the fits that use it, then proposes the unit fix.
- Why: Q-58's recommended option; a confirmed defect found by the T-38 verifier; measuring first is reversible.
- Alternatives considered: N7 split widths; N3 references; done for now.
- Source: auto-picked, no answer in 15 min (Q-58)
- Revisit if: the user picks another option.

### D-96 · The internal prior's angle units: documented, not fixed (2026-11-22)
- Decision: document the defect (README note under Running, a comment at InternalPriorEngine.stacked, backlog N29 open and flagged); leave the code.
- Why: T-39 measured it (Cartesian spectral-only with the BALANCED/STRICT prior, 9 molecules): the angle rows' Jacobian is 57.3x too small, 58-67 rejected steps, no uncertainty for 3/9 fits, angle widths 38-64 deg for 3 others; the fix gives 2-4 rejections and 0.3-2.1 deg widths but moves accuracy both ways (noisy starts, autoconfig off: bonds 24.16 -> 23.00 mA, angles 1.578 -> 1.922 deg; reference starts: 2.92 -> 3.27 mA, 0.217 -> 0.193 deg), which is the user's call.
- Alternatives considered: fix the units (Q-59 option 1, recommended, left for the user); move on to N7.
- Source: auto-picked, no answer in 15 min (Q-59); option 1 left for the user
- Revisit if: the user decides on option 1, or a calibration of the preset's angle sigma is wanted.

### D-97 · Next task: measure the split estimator's widths against its spread (N7) (2026-11-22)
- Decision: T-40 measures, for objective_mode split (and joint as the control), the reported geometry widths against the Monte Carlo spread of refits under the noise the posterior assumes; then proposes.
- Why: Q-60's recommended option; N7 says split widths are not the split estimator's (one-constant water: 0.05x); measuring is reversible.
- Alternatives considered: N29 fix (user's call, not auto-picked); N3 references; done for now.
- Source: auto-picked, no answer in 15 min (Q-60)
- Revisit if: the user picks another option.

### D-98 · Next task: why joint internal-mode fits stop short (N31) (2026-11-22)
- Decision: T-41 diagnoses why joint internal-coordinate fits (the CLI default) stop 0.03-1.0 posterior widths short of their own optimum on acetyl fluoride, fluoroethane and fluoroacetylene, then proposes.
- Why: Q-61's recommended option; default path; it leaves the CLI bootstrap with 0-27 of 50 usable refits.
- Alternatives considered: N7 split covariance; N30 spawned workers; done for now.
- Source: auto-picked, no answer in 15 min (Q-61)
- Revisit if: the user picks another option.

### D-99 · Complete the internal coordinate set when bonds and angles miss a direction (2026-11-22)
- Decision: in internal mode, when ic_use_dihedrals is off and bonds + angles do not span every direction the fit can move (the physical basis: not rigid, not symmetry-forbidden), add dihedrals, decided once per fit and said so; molecules already spanned unchanged.
- Why: T-41: acetyl fluoride and fluoroethane miss the methyl torsion (14/15, 17/18); the fit cannot move along it and stops 0.16-0.90 posterior widths from its optimum; with dihedrals both reach it (<= 1.7e-6) and acetyl fluoride agrees with the Cartesian fit (14.584 vs 14.602 mA).
- Alternatives considered: dihedrals on everywhere; a warning only.
- Source: auto-picked, no answer in 15 min (Q-62)
- Revisit if: any molecule already spanned changes, or an answer moves by more than the stuck fits' difference (0.17-0.22 mA bond RMS).

### D-100 · Automatic dihedrals committed as an opt-in (2026-11-22)
- Decision: internal_coordinates.use_dihedrals / ic_use_dihedrals accept "auto" (dihedrals added once, at the start geometry, when bonds and angles miss a direction the fit can move); the default stays False; README note on free torsions; the posterior records use_dihedrals and dihedrals_reason.
- Why: T-41 measured (9 molecules, HF/6-31G, joint internal): 7 unchanged; acetyl fluoride and fluoroethane reach their optimum (0.19 -> 1.7e-6, 0.16 -> 1.6e-7 widths) and keep 42/50 and 50/50 bootstrap refits (0, 4 before); but bond RMS moves -0.19/-0.08 (AF) and +0.22/+0.37 mA (FE, autoconfig off/on), beyond D-99's 0.22 bound, and AF costs one more Hessian (13 -> 27 s).
- Alternatives considered: auto as the default (Q-63 option 1, recommended, left for the user); drop it.
- Source: auto-picked, no answer in 15 min (Q-63); default change left for the user
- Revisit if: the user wants "auto" as the default.

### D-101 · Dihedral follow-ups from the T-41 verifier (2026-11-22)
- Decision: (A) the acceptance test's q-space prior rows wrap dihedral differences (_ic_prior_trial_rows); (B) the bootstrap's analytic reference takes dihedral spreads as wrapped deviations from the base; (C) multistart resolves "auto" once on the first start and passes the bool to every start; (D) "auto" counts a direction reached only where the damped inverse realises over half a step (s^2 > ic_damping), and adds dihedrals only when they reach more. Docstring figure corrected (AF 0.19, not 0.90).
- Why: the verifier of 4209882 (default path bit-identical on 6 molecules + a CLI run) found: crossing steps refused (spectral-only FE with dihedrals, 17/17), dihedral cloud spreads of 98-181 deg near +-180, per-start sets in a fluorobenzene multistart (24 vs 0 dihedrals), fluorobenzene's barely reached direction (stall at 0.056 widths), and notes/posteriors for dihedrals that reach nothing (linear FA "0.0 +- 0.0", planar HCOF). A and B were already wrong for use_dihedrals: true.
- Alternatives considered: decide the set from the bonding graph (not attempted); leave A/B as pre-existing.
- Source: assumption, unconfirmed (verifier findings on a change already chosen; each fix exact or opt-in only)
- Revisit if: "auto" with symmetry off on a near-linear molecule (FA start adds a dihedral of an almost linear chain) shows nonsense widths.

### D-102 · Next task: bootstrap workers without fork-after-threads (N30) (2026-11-22)
- Decision: T-42 measures, then proposes running single-worker bootstraps inline and multi-worker ones in spawned processes, so no refit is forked from a multi-threaded process.
- Why: Q-64's recommended option; T-40 saw a forked refit deadlock (pyscf, OMP 4); Python warns on every such fork (the CI selection's 37 warnings).
- Alternatives considered: auto dihedrals as default (user's call); N7 split covariance; done for now.
- Source: auto-picked, no answer in 15 min (Q-64)
- Revisit if: the measurement shows a time cost (then propose before committing).

### D-103 · Warn before forking several workers from a threaded in-process backend (2026-11-22)
- Decision: when a bootstrap or multistart pool forks more than one worker, the backend runs in-process and OMP_NUM_THREADS is not 1, print a warning naming the hang and the remedy; behaviour unchanged.
- Why: T-42: a forked refit hung 3/3 with pyscf at four threads; one worker now runs in-process (4f23b17), several still fork; forkserver costs +0.5 s and needs a __main__ guard (the user's call).
- Alternatives considered: forkserver pools (Q-65 option 2, not auto-picked); README only.
- Source: auto-picked, no answer in 15 min (Q-65)
- Revisit if: the user picks forkserver, or Python's default start method changes (3.14: forkserver).

### D-104 · Next task: fluoroacetylene's internal-mode refits (N31 rest) (2026-11-22)
- Decision: T-43 diagnoses why fluoroacetylene's joint internal-mode bootstrap keeps 27/50 refits (its coordinates span its directions), then proposes.
- Why: Q-66's recommended option; the default path's bootstrap.
- Alternatives considered: N7 split covariance; N3 references; done for now.
- Source: auto-picked, no answer in 15 min (Q-66)
- Revisit if: the user picks another option.

### D-105 · Internal mode: retake a step the back-transform could not realise in Cartesians (2026-11-22)
- Decision: T-43 implements and measures a Cartesian fallback: an internal-mode step refused whose back-transform failed is retaken as a Cartesian joint step on the same objective (rigid-free J, the q-space prior rows through Wilson B, the projected Cartesian quantum terms); propose before committing if anything other than the stalled fits moves.
- Why: T-43: fluoroacetylene's optimum is exactly linear; a valence angle cannot step through 180 deg, so the internal step back-transforms with a 1.6e-3 error, is refused, and is retried unchanged until the plateau rule stops the fit at 179.995 deg (0.008 widths); the bootstrap then keeps about half its refits. A Cartesian fit from there reaches 180.0000 deg (7e-11 widths) in 11 iterations.
- Alternatives considered: linear-bend coordinates (changes reported names); documentation only.
- Source: auto-picked, no answer in 15 min (Q-67)
- Revisit if: the fallback changes any fit that did not stall.

### D-106 · The Cartesian fallback committed as an opt-in (2026-11-22)
- Decision: ic_cartesian_fallback / internal_coordinates.cartesian_fallback (default false): a joint internal-mode step refused whose back-transform error exceeds max(0.1 |dq|, 1e-6) is retaken as a Cartesian step on the same objective, and the rest of the pass steps in Cartesians; history records cartesian_fallback; README note.
- Why: T-43 measured (9 molecules, HF/6-31G, joint): fluoroacetylene reaches its optimum (0.008 -> 1.9e-6 widths, bootstrap 27 -> 50 of 50, atoms <= 2.6e-4 A); acetyl fluoride's base fit 0.19 -> 2.8e-6 with bond RMS -0.18 mA and one more Hessian (13 -> 24 s), refits 9/50; seven others bit-identical. Without the 1e-6 floor, converged fits' zero steps switched on round-off; without the switch, acetyl fluoride ended at 0.40 widths. A free torsion is use_dihedrals: auto's case, not this one.
- Alternatives considered: as the default (moves AF's answer, costs a Hessian: the user's call, per D-100's precedent); linear-bend coordinates; documentation only.
- Source: assumption, unconfirmed (opt-in per Q-67's own condition: something other than the target fit moved)
- Revisit if: the user wants it on by default, or linear bends are preferred.

### D-107 · Next task: internal-mode water from a far start (N33) (2026-11-22)
- Decision: T-44 diagnoses why internal-mode water (analytic backend, start r 1.25 A / 80 deg, joint) refuses zero-length steps and ends 820 widths from its mode, then proposes.
- Why: Q-68's recommended option; the default path.
- Alternatives considered: a page of the decisions waiting for the user; N7; done for now.
- Source: auto-picked, no answer in 15 min (Q-68)
- Revisit if: the user picks another option.

### D-108 · Join disconnected fragments in the bond graph (2026-11-22)
- Decision: _detect_bonds adds, while the covalent-radii graph has more than one fragment, the shortest inter-fragment atom pair as a bond; a connected molecule's bonds are unchanged.
- Why: T-44: water started at 1.25 A (O-H threshold 1.164 A) had no bonds and no angles, so internal mode's steps were zero and the fit stopped at its start, 820 widths from its mode, silently; joined, it reaches 6.5e-6 widths. A weakly bound complex is disconnected the same way, so its intermolecular motion is unreachable in internal mode today; joining adds an intermolecular distance coordinate.
- Alternatives considered: warn only; join and warn.
- Source: auto-picked, no answer in 15 min (Q-69)
- Revisit if: a complex's report should not list the joining distance.

### D-109 · Next task: verify the four unchecked changes (2026-11-22)
- Decision: T-45 runs an independent verifier on 4f23b17 (one-worker bootstrap in-process), dda22df (fork warning), 23ca969 (opt-in Cartesian fallback), 81edad9 (fragment joining).
- Why: Q-70's recommended option; no one but me has checked them (L-10: every verifier round so far found something).
- Alternatives considered: a page of the decisions waiting for the user; N7; done for now.
- Source: auto-picked, no answer in 15 min (Q-70)
- Revisit if: the user picks another option.

### D-110 · T-45 verifier: one commit held, three fixed (2026-11-22)
- Decision: (1) Fragment joins are named `contact i-j` (angles and dihedrals through one are flagged) and get no rule-book prior; where the internal prior is on they are held to their start. (2) The Cartesian fallback uses the internal step's quantum weight, and the history records the step taken: its prior RMS, model change, own range/null split (rigid-free J with the prior rows), no back-transform error, and refused Cartesian steps after the switch. (3) fork_hang_warning counts psi4_num_threads; multistart without a backend key warns for Psi4, the default. (4) Wording: FA's optimum lies within 0.05 deg of linear, not on it; the fallback is joint-only (README and docstring).
- Why: independent verifier (L-10). Held: 4f23b17 inline bootstrap (bit for bit on five cases); dda22df for its stated rule; 23ca969's numbers (FA 8.0e-3 -> 1.9e-6 widths, bootstrap 27 -> 50/50; AF 0.189 -> 2.8e-6; seven bit-identical); 81edad9 for far starts and 34 connected sets. Refuted: 81edad9 for complexes -- the O-H rule pulled a dimer's O...H from 1.953 to 1.459 A (fixed: 1.949); Ar...HF came out 0.19 A asymmetric at chi2 44 (fixed: 1e-4 A, chi2 1.4e-5). Fallback: weight 2.667 against 2.2 (legacy rule), history fields from the refused internal step. Warning: silent on Psi4's own threads and on the default backend. My own check: the new split fields first broke the convergence test (None), caught by reading every reader (L-25).
- Alternatives considered: give contacts a soft van der Waals prior (no library for it); drop the fallback's history fields (multistart scoring reads prior_wrms).
- Source: assumption, unconfirmed (defect fixes within the agreed T-45 scope)
- Revisit if: a contact should carry its own prior, or a complex in joint mode needs converging (N34).


### D-111 · Next task: one page of the decisions waiting for the user (2026-11-22)
- Decision: T-46 gathers every open "user's call" from the records into one page: what each changes, the measured evidence, the options, and a recommendation.
- Why: Q-71's recommended option; about nine flagged trade-offs have piled up and none can be auto-picked.
- Alternatives considered: N7 split-objective widths; N34 dimer in joint mode; done for now.
- Source: auto-picked, no answer in 15 min (Q-71)
- Revisit if: the user picks another option.

### D-112 · Next task: measure automatic dihedrals and the Cartesian fallback together (2026-11-22)
- Decision: T-47 runs the nine molecules (HF/6-31G, joint, internal mode) in four settings -- neither, use_dihedrals: auto, cartesian_fallback, both -- and reports distance to each fit's own optimum, bond RMS, Hessians and wall time; no default changes.
- Why: Q-72's recommended option; decision page item 3 asks for this before either becomes a default (both act on acetyl fluoride, never measured together).
- Alternatives considered: N7 split-objective widths; N34 dimer in joint mode; done for now.
- Source: auto-picked, no answer in 15 min (Q-72)
- Revisit if: the user answers the decision page.

### D-113 · Automatic dihedrals and the Cartesian fallback do not interact (2026-11-22)
- Decision: no code change. Decision page items 2-4 updated with T-47's numbers; item 3's "after one check" condition is met (recommend yes for 2 and 3 together, still the user's call).
- Why: T-47 (nine molecules, HF/6-31G, joint, internal; t47/): with both on, every molecule's answer is bit-identical to the setting that acts -- dihedrals on AF and FE (the fallback takes 0 steps there), the fallback on FA (no dihedrals added); the other six bit-identical in all four settings, autoconfig off and on. Hessians and bootstraps equal the single setting's (AF 42/50, FE 50/50, FA 50/50; neither 0, 4, 27). The remaining 0.3-4.7 mA (worst atom) between the dihedral, fallback and Cartesian answers is the Hessian's expansion point: refreshed at each answer they agree to 0.01-0.15 mA (<= 1.2e-3 widths), bond RMS AF 14.5956 / 14.5954 / 14.5954, FE 12.502 / 12.504; so dihedrals' bond moves are the fit reaching the coordinate-free answer.
- Alternatives considered: none (measurement only).
- Source: assumption, unconfirmed (measurement within D-112's scope)
- Revisit if: the user switches either default.

### D-114 · Next task: split-objective widths against the split estimator's spread (N7) (2026-11-22)
- Decision: T-48 diagnoses why split-objective widths depart from the split estimator's bootstrap spread (T-40: 7 of 9 molecules, ratios 0.05-58.7), then proposes; no change before the cause is shown.
- Why: Q-73's recommended option; the largest confirmed width error left in the backlog.
- Alternatives considered: ozone's 0.006-width stop; N34 dimer in joint mode; done for now.
- Source: auto-picked, no answer in 15 min (Q-73)
- Revisit if: the user answers the decision page or picks another option.

### D-115 · Split fits: measure the stall and say so (2026-11-22)
- Decision: a per-fit check (MolecularOptimizer.split_stall) measures how far the split fit stopped from the minimum of its null-space energy (one Newton step on the fit's quadratic model, in posterior widths and Angstrom); split_inconsistency reports it first, with the measured cause, ahead of the coupling note. Reporting only: split answers unchanged.
- Why: T-48: split fits stall where their acceptance test refuses the energy-only null step on directions the data still weigh (rank cut sv_min_abs = 1/sigma_x); the null-space minimum lies 2.9-16.6 mA away on 5 of 7 molecules, the answer moves up to 1.47 widths with the trust radius, and no covariance formula reproduces the refit spread (coupling-only linear response 0.02-4.4x). Today's warning blames the coupling, which was refuted.
- Alternatives considered: also withhold split widths when it fires (Q-74 option 2); fix the split solver (option 3: changes split answers, the user's call).
- Source: auto-picked, no answer in 15 min (Q-74)
- Revisit if: the user wants split widths withheld or the split solver fixed.
- Outcome (2026-11-22, T-48): split_stall reads 0 where the data reach every direction (water, ozone, the five split-water test fixtures) and 0.10-43 widths on the seven benchmark molecules with a null space; 11 of their 14 Cartesian and internal fits pass the 0.25 limit (FA Cartesian 0.17, CFM 0.21 / 0.10 keep the coupling note). It is close to distance_to_mode on most of them [refuted by the T-49 verifier for AF and HNCO: 12.1 vs 4.0, 43 vs 4.25, a Hessian-floor artefact], so it replaces the off-mode note's rank-disagreement attribution, which was wrong in Cartesian mode (step and posterior null spaces identical). README split section corrected (it said sv_min_abs defaults to 0; it is 1/sigma_x with the quantum prior on). Tests: dev/tests/test_split_stall.py, 4/4 mutations caught (one only after moving the Newton-step test off the quantum point); CI selection 1718 passed, 15 skipped.


### D-116 · Next task: verify 58d159a and 9c1ad3c (2026-11-22)
- Decision: T-49 runs a fresh independent verifier on 58d159a (the T-45 fixes: contacts, fallback weight and history, warning gaps) and 9c1ad3c (split_stall and the split warning), trying to refute their claims and figures; defects found are then fixed.
- Why: Q-75's recommended option; neither commit has been checked by anyone but me (L-10: every verifier round so far found something).
- Alternatives considered: ozone's 0.006-width stop; N34 dimer in joint mode; done for now.
- Source: auto-picked, no answer in 15 min (Q-75)
- Revisit if: the user answers the decision page.

### D-117 · T-49 verifier: 58d159a held; split_stall rebuilt on the step's own record (2026-11-22)
- Decision: (1) split_stall measures on what the split step last solved with (_last_split_step: its own null space and rank, its gradient after any target pull, its Hessian, q-space in internal mode), and only when the last step was refused at this geometry; negative-curvature null directions are counted and left out; the atom figure is the physical part. (2) split_inconsistency gives the stall note only where the step's null space agrees with the posterior's (sine of the largest principal angle < 0.1, _split_null_mismatch); otherwise the off-mode note. (3) The bootstrap summary picks units by coordinate kind, not name (contacts were printed in degrees). (4) README: the config runner's split keeps sv_min_abs 0 (original paragraph restored) and the API defaults it to 1/sigma_x; stall figures by coordinate mode; the dimer sentence says the monomers keep their rule-book priors.
- Why: T-49 verifier (report: scratchpad t49v/REPORT.md). 58d159a held: contacts (dimer O...H 1.4589 -> 1.9491 A; 48 connected coordinate sets bit-identical), fallback weight and history, both warning gaps. 9c1ad3c: false stall on internal fits at their own fixed point (two-constant water 4.06 widths against 0.028 on the step's own null space; acetyl fluoride internal 3.64 vs 0.015), "over an Angstrom" a Hessian-floor artefact (negative null curvature, -0.042 / -0.119 Hartree/A^2), false stall with a prior target (0.85 widths at a fixed point), README sv_min_abs wrong for the config runner, contact units regression, 6 of 10 mutations uncaught. Re-measured (t48/stall9.py): the stall note now fires on 7 of 18 fits (HNCO, FF, VF both modes, FE Cartesian): 2.9-16.6 mA Cartesian, 0.8-8.8 internal, HNCO 28 mA + 1 negative direction; the reviewer's cases read 0.028 (off-mode note) and None (target fits ended on an accepted step). Tests: 16 split-stall + 3 fragment; 10 of 11 mutations caught (the 11th is equivalent in Cartesian mode); CI 1732 passed, 15 skipped.
- Alternatives considered: drop split_stall (the off-mode note alone); keep the posterior's null space and gate on rank only (equal ranks disagreed in internal mode: one-constant water with an internal prior).
- Source: assumption, unconfirmed (defect fixes within T-49's scope)
- Revisit if: a split fit's last step is accepted while it is stalled (the check then reads None), or the user wants split widths withheld.


### D-118 · Next task: a narrow check of af66799 (2026-11-22)
- Decision: T-50 runs a fresh independent verifier on af66799 only (split_stall on the step's own record, the null-space agreement rule, negative curvature, the physical atom figure, summary units by kind, README), trying to refute its claims and figures; defects found are then fixed.
- Why: Q-76's recommended option; af66799 replaced most of 9c1ad3c's logic and nobody but me has checked it (L-10).
- Alternatives considered: ozone's 0.006-width stop; N34 dimer in joint mode; done for now.
- Source: auto-picked, no answer in 15 min (Q-76)
- Revisit if: the user answers the decision page.

### D-119 · T-50 verifier: one rule for both null spaces; the record carried over the last step (2026-11-23)
- Decision: (1) _split_null_mismatch cuts the step's null space and the posterior's by one rule (eigenvalues of B^T P B above 0.5, P each null space's Cartesian projector). (2) _split_record carries the last record to the fit's geometry when the last step was accepted (g + H d, d that step in the step's parameters) instead of returning None. (3) split_off_mode names the range-null coupling, not a disagreement, when the two null spaces agree. (4) Docstrings and README: per-mode figures, the agreement condition, the internal-mode atom figure is a B+ linearisation; the "both rank 2" docstring corrected.
- Why: T-50 verifier (report: scratchpad t50v/REPORT.md): the record is what the step solved with in 10 modes; the parent's defects are fixed. Defects: cut by two rules, HDO under C2v read 1.0 for projectors equal to 2e-16 (stall 29.8 widths reported as a disagreement; HDO B-only's 0.456 as a coupling; ozone 1.0 harmlessly); "None after an accepted step" hid acetyl fluoride Cartesian (4.03 widths / 43.8 mA, after 11 refusals at the trust floor) and fluoroacetylene internal (1.34); the off-mode note blamed a disagreement where the null spaces agree (a prior target at sigma_x 5 mA, vinyl fluoride after a refresh); internal atom figures are linearised (FF 8.82 vs 6.82 realised); 5 of 16 mutations uncaught. Re-measured (t48/stall9.py): mismatch ~0 for HDO and ozone; the note fires on 9 of 18 fits (adds AF Cartesian 4.03 / 43.8 mA + 1 negative direction, FA internal 1.34 / 115 mA linearised); FE internal keeps the off-mode note (its step cannot turn the torsion: 15 of the posterior's 16 null directions). Tests 24 in test_split_stall.py; 11 of 11 mutations caught (incl. the verifier's 5 misses); CI 1740 passed, 15 skipped.
- Alternatives considered: compute a fresh record by running one more iteration (side effects on real backends); keep None after an accepted step and document it.
- Source: assumption, unconfirmed (defect fixes within T-50's scope)
- Revisit if: a fit ends several accepted steps from a refusal while still stalled (the carry covers one step), or the user wants split widths withheld.


### D-120 · Next task: make the multireference tests run in a fresh clone (F3) (2026-11-23)
- Decision: T-51 embeds the 3-atom geometries the two multireference tests read from the gitignored benchmark cache, so they run in CI; they must still pass and must fail when the property they test is broken.
- Why: Q-77's recommended option; the tests always skip in a fresh clone (F3), so CI never runs them.
- Alternatives considered: a narrow check of c4eb2b6; N34 dimer in joint mode; done for now.
- Source: auto-picked, no answer in 15 min (Q-77)
- Revisit if: the user answers the decision page.
- Outcome (2026-11-23, T-51): the ozone and water HF/6-31G minima regenerated exactly as the benchmark caches them (pyscf_hf optimise from start_geometry; O-O 1.25067, O-H 0.94963 A) give max T2 0.17935 and 0.04713 against the tests' 0.1794 and 0.0471, and are now written in the test; the cache reader is gone. Both tests run (0.5 s, 0.06 s); a threshold of 0.04 or 0.2 fails one each. CI selection 1742 passed, 13 skipped (was 1740 / 15).


### D-121 · Next task: unused imports and dead locals (F3) (2026-11-23)
- Decision: T-52 removes unused imports and dead local assignments in .github/backend, runner and cli.py (not scripts/archive, not tests), found with a linter; anything another module, a test or a script imports from there, or a test monkeypatches, stays; a dead assignment whose right side has effects keeps its call.
- Why: Q-78's recommended option; F3 lists 79 unused imports and ~15 dead locals from the 2026-11-19 audit.
- Alternatives considered: a narrow check of c4eb2b6; N34 dimer in joint mode; done for now.
- Source: auto-picked, no answer in 15 min (Q-78)
- Revisit if: the user answers the decision page.
- Outcome (2026-11-23, T-52): nothing to remove. ruff 0.17 (rules F401/F841, and the whole F set) finds no unused import or dead local in .github, runner, cli.py, scripts or dev; a planted unused import is found, so the check works. efabab3 (2026-11-19, "Remove dead code found by the bloat audit") had already acted on this audit: seven genuinely unused imports and the dead locals removed, the other 71 "unused" imports kept on purpose (backend registration, re-exports; marked noqa). The backlog row had not been updated; it is now.


### D-122 · Next task: a narrow check of c4eb2b6 (2026-11-23)
- Decision: T-53 runs a fresh independent verifier on c4eb2b6 only (one cut rule for both null spaces, the record carried over the last accepted step, the off-mode note naming the coupling, the docs' figures); defects found are then fixed.
- Why: Q-79's recommended option; c4eb2b6 is a code change nobody but me has checked (L-10).
- Alternatives considered: a status check of F3's remaining audit items; N34 dimer in joint mode; done for now.
- Source: auto-picked, no answer in 15 min (Q-79)
- Revisit if: the user answers the decision page.

### D-123 · T-53 verifier: the off-mode note names no cause it has not measured (2026-11-23)
- Decision: (1) split_off_mode, when the two null spaces agree, says the posterior is not centred on the fit and names no cause. (2) Docs: the carry is exact in Cartesian coordinates and first-order in internal ones; "ten refused steps, the last accepted 1e-4 A step at the trust floor" (c4eb2b6's commit message said eleven refusals at the floor); the unconverged back-transform figures (6.8, 186 mA) removed; the 9-of-18 count is from start_geometry (7 from the benchmark's warm starts); the check reads the quantum side only (ozone at trust radius 0.2 moves 0.63 widths with a stall of 0.001). (3) Tests for the carry over a range-and-null step in both modes, the dihedral wrap, and the wording.
- Why: T-53 verifier (report: scratchpad t53v/REPORT.md). Held: the one-rule cut (HDO reads 0, Cartesian fresh records <= 4.4e-14), 9 of 18, the mA ranges, AF Cartesian 4.03 / 43.8, FA internal 1.34, the record never from another quantum point (144+ fits). Refuted: the coupling attribution (it explained 1 of 11 off-mode cases; a prior target's unprojected pull and an unfinished range explained the others), "exact" in internal mode (AF 0.028 carried vs 0.015 fresh), the back-transform figures and the refusal count; 6 of 18 mutations survived (now 5 of 6 retested caught; the 0.99-cut one needs a null vector between 50 and 99% physical, which no fixture has). CI 1745 passed, 13 skipped.
- Alternatives considered: decompose the posterior gradient to name the cause (more machinery on a secondary objective, the user's call); drop the split diagnostics.
- Source: assumption, unconfirmed (defect fixes within T-53's scope)
- Revisit if: the user wants the off-mode cause measured, or the split diagnostics simplified.


### D-124 · Next task: status of F3's remaining audit items (report only) (2026-11-23)
- Decision: T-54 checks which of the 2026-11-19 audit's remaining items (unreferenced defs, unreferenced investigation scripts, backend modules unreachable from the CLI/runner, test/script-only functions, never-passed optimizer kwargs) are still open, with evidence per item; deletes nothing.
- Why: Q-80's recommended option; L-26 (T-52 found part of this row already done).
- Alternatives considered: measure the split posterior's unprojected prior-target pull; N34 dimer in joint mode; done for now.
- Source: auto-picked, no answer in 15 min (Q-80)
- Revisit if: the user answers the decision page.
- Outcome (2026-11-23, T-54; scratchpad t54/graph.py, kwargs.py): done -- unused imports and dead locals (efabab3, ruff clean), the five named unreferenced defs (0 references), ten investigation scripts archived (a2aafb9; build_methods_pdf.py kept), five unreachable modules deleted (988bad5: model_selection, prior_sensitivity, geometric_bridge and two more). Still there, by design: a static import graph from cli.py and runner/ reaches 65 of 72 backend modules; the other 7 (1,922 lines) serve benchmark scripts, tests and dev (two engine mentions are comments); 13 of 144 MolecularOptimizer parameters are passed by nothing outside quantize.py (isotropic_prior, chi2_rescale_threshold, spectral_analytic_jacobian, spectral_jacobian_degeneracy_tol, null_convergence_requires_energy, six guardrail tunables, accept_requires_geometry_valid, mass_dependent_frac_sigma). Not re-measured: the 47 test/script-only functions. Nothing deleted.


### D-125 · Next task: measure the split posterior's prior-target pull (2026-11-23)
- Decision: T-55 measures how far the split posterior's unprojected prior-target pull (gradient H(x - t) and energy 1/2 d^T H d, against a Pn H Pn curvature) moves its mode, distance_to_mode, the off-mode notes and widths, on analytic water and wherever split runs with a target; then proposes. No code change before the measurement.
- Why: Q-81's recommended option; T-53 found it (1.0 of 1.0 widths off mode at sigma_x 5 mA).
- Alternatives considered: N34 dimer in joint mode; a review of the 13 never-passed settings; done for now.
- Source: auto-picked, no answer in 15 min (Q-81)
- Revisit if: the user answers the decision page.
- Measured (2026-11-23, T-55; scratchpad t55/pull.py; analytic one-constant water, Cartesian split, sigma_x 20/10/5 mA, targets 5.6 and 15.5 mA from the fit): distance to the posterior's mode 0.023-0.998 widths as the code stands (full H(x - t)); 0.002-0.030 with the step's own left-projected pull Pn H (x - t); 0.126-1.54 with the split posterior's own definition Pn H Pn (x - t) (the coupling dropped, as without a target). Reported widths identical to 1e-6 in all three (the curvature is Pn H Pn throughout). No script, config or CLI path combines split with prior_target_coords (the benchmark's targets are joint-only). Proposal pending (Q-82).


### D-126 · Prior-target pull on the split posterior: document only (2026-11-23)
- Decision: no behaviour change. _posterior_gradient's and split_off_mode's docstrings and one README sentence say that with a prior target the split posterior keeps the target's pull along the data's directions while its curvature (alpha Pn H Pn) does not, so its mode lies 0.02-1.0 widths off the split fit (analytic water, sigma_x 20-5 mA), widths unaffected, and that no script or config combines the two.
- Why: Q-82's recommended option. Nothing in the repo runs split with a target (re-checked: the five scripts that pass prior_target_coords run joint; the config runner never passes one), widths do not move, and the two candidate fixes pull the mode distance opposite ways (0.030 vs 1.54), so neither is plainly right.
- Alternatives considered: make the target branch follow the split posterior's own definition, Pn H Pn (mode diagnostics move, widths do not); N34 dimer in joint mode; done for now.
- Source: auto-picked, no answer in 15 min (Q-82)
- Revisit if: a script or config starts combining split with prior_target_coords, or the user answers the decision page.

### D-127 · Next task: measure why the water dimer in joint internal mode stops off its mode (2026-11-23)
- Decision: T-56 measures why the hydrogen-bonded water dimer, joint objective, internal mode, quantum prior on, ends 0.29 posterior widths from its posterior's mode (backlog N31, ex-N34). No code change before the measurement.
- Why: Q-83's recommended option; it is the default path (joint), unlike the split work of T-48 to T-55.
- Alternatives considered: a report on the 13 MolecularOptimizer settings nothing outside quantize.py passes; N29 angle-row units (user's call); done for now.
- Source: auto-picked, no answer in 15 min (Q-83)
- Revisit if: the user answers the decision page.
- Measured (2026-11-23, T-56; scratchpad t56/dimer_reach.py, dimer_dirs.py, dimer_reach_seeds.txt; water dimer, five isotopologues, HF/6-31G pyscf, joint internal, 15 starts at 0.02 A noise): the start decides the point group. 7 of 15 get Cs (8 directions): bonds, angles and the contact reach 8 of 8, the fits end 8e-5 to 0.023 widths from their mode, and auto adds nothing. 8 of 15 get none (12 directions): the 10 coordinates reach 10 of 12 (singular value exactly 0 on the other 2: the torsions about the near-linear O...H-O bond, dihedrals 6-4-5-1 and 2/3-1-5-4); the fits end 0.068 to 4.0 widths from their mode (seed 8 at max_iter), yet within the 10 directions they reach 5e-5 to 0.041 widths (seed 11: 0.32, not explained), and their answers differ from the Cartesian one by 9 to 62 mA, almost all of it along the two torsions. With use_dihedrals auto: 13 coordinates reach 12 of 12, 0.003 to 0.080 widths, within 0.3 to 7.4 mA of the Cartesian answer (seed 23: 23.5 mA with both at their mode; NOT a second minimum, T-57: a 40.6 mA-old Hessian). The report says nothing below 2 widths (Gauss-Newton's "not the mode"); the bootstrap would refuse such refits (0.25 limit). Same cause as T-41's free torsions (D-99, D-100). Proposal pending (Q-84).

### D-128 · Report an internal set that cannot reach every direction (2026-11-23)
- Decision: report only, no fit changes. When internal mode runs without dihedrals and bonds and angles reach fewer directions than the fit can move (the reach test _resolve_ic_dihedrals already makes), the run and the uncertainty warnings say how many they reach, that the fit cannot move the rest, and that use_dihedrals: auto adds dihedrals (where dihedrals do reach more).
- Why: Q-84's recommended option. T-56: on the C1 water dimer the two H-bond torsions are out of reach and the fits end 0.068-4.0 widths from their mode with no note below 2 widths.
- Alternatives considered: make use_dihedrals auto the default (the user's call since D-100; never auto-picked); seed 23's second minimum; done for now.
- Source: auto-picked, no answer in 15 min (Q-84)
- Revisit if: the user makes auto the default (the note would then fire only for an explicit False).
- Outcome (2026-11-23, T-56; 6920019 then the follow-up commit; verifier report scratchpad t56v/REPORT.md): fits bit-identical (11 fits parent vs child, coordinates, history, Laplace widths; only dihedrals_reason's text differs, its "(a torsion has no bond or angle of its own)" dropped). Verifier findings fixed: the remedy now names use_dihedrals: true (multistart turns auto into the first start's True/False, so "auto adds them" was false for a later start); the note covers a set with dihedrals that still falls short (auto-added or True: an exactly linear H-O-O-C#C-H reaches 10 of 12 with them); the wording names what is measured (the step realises at most half of a move along a missed direction) instead of "a torsion" (fluorobenzene's missed direction is seen faintly; a planar start's is a wag); the counts are said to be the start geometry's; the note survives a saddle refusal and a Laplace summary with no covariance; the reach test cannot raise in the constructor (coincident atoms); the docstring's "only" claim corrected (acetone 22 of 24 and fluorobenzene 29 of 30 fire too). Tests 7 -> 17 cases in the section; 17 of 17 mutations caught (t56/mutations2.txt). Pushed commit messages are not rewritten: 6920019's "fires for ... only" is superseded here.

### D-129 · Next task: measure the water dimer's second minimum (2026-11-23)
- Decision: T-57 measures seed 23's two answers (internal with dihedrals and Cartesian, joint HF/6-31G, both at their mode, 23.5 mA apart): which is lower in the joint objective with real energies, whether each is a minimum (refit from the other's answer), how often starts land in each, and whether the report says anything. No code change before the measurement.
- Why: Q-85's recommended option; the reported answer would depend on the start and the coordinate mode.
- Alternatives considered: a report on the 13 MolecularOptimizer settings nothing outside quantize.py passes; multistart adding dihedrals when any start needs them (user's call: changes fits); done for now.
- Source: auto-picked, no answer in 15 min (Q-85)
- Revisit if: the user answers the decision page.
- Measured (2026-11-23, T-57; scratchpad t57/minima.py, refresh.py, age_note.py; C1 water dimer, joint HF/6-31G, 8 starts): no second minimum. Seed 23's Cartesian answer C lies below the internal answer A on both terms (E_HF 2.7e-5 Eh lower, 1/2|r|^2 0.0045 lower), so for any alpha, and refits from A move to C. The plain fits' Hessians were 4.5 to 40.6 mA from their answers (seed 23's A: 40.6) and their weights alpha = 1/(1/2 mean positive curvature sigma_x^2) ranged 2999 to 3712 with the start; one refresh_hessian_at_answer (what quantize uncertainty runs, D-63) moved A 0.6 to 14.4 mA rms and C 0.2 to 5.7, brought alpha to 3036-3048 and A to within 0.7 to 2.6 mA of C (from 0.3 to 23.5), and every answer to 13.1 to 13.6 mA from the truth (A up to 28.4 before). The posterior's Hessian-age warning fires (40.61 mA against the 5 mA threshold) but says only that the widths carry the old curvature; the Laplace summary carries no age warning. Proposal pending (Q-86).

### D-130 · The Hessian-age warning says the answer was fitted on that curvature (2026-11-23)
- Decision: wording and coverage only, no behaviour change. The Hessian-age warning says the answer itself was fitted on the old curvature and the weight alpha_q it sets, gives the C1 water dimer's measured figures, names refresh_hessian_at_answer / quantize uncertainty as the remedy, and the Laplace summary carries it too.
- Why: Q-86's recommended option. T-57: the plain dimer fits' Hessians were 4.5-40.6 mA old; one refresh moved answers up to 14.4 mA and alpha_q up to 18%, while the warning spoke of widths only and the Laplace summary had none.
- Alternatives considered: refresh the Hessian at the answer in the plain fit, or on drift (user's call: changes answers, costs a Hessian per fit; never auto-picked); a report on the 13 never-passed settings; done for now.
- Source: auto-picked, no answer in 15 min (Q-86)
- Revisit if: the user makes the plain fit refresh its Hessian.
- Outcome (2026-11-23, T-57): hessian_age_warnings() shared by internal_coordinate_posterior and both Laplace summary paths (with and without a covariance); wording says the answer was fitted on that curvature and weight, with the dimer's figures and the remedy; README sentence in the uncertainty section. The existing test extended (both channels, the geometry asked about, the no-covariance path); 7 of 7 mutations caught (t57/mutations.txt); CI 1759 passed. No independent verifier this time: wording and one extra channel, every line mutation-checked.

### D-131 · Next task: why a refreshed fit can stand 0.5 widths off its mode while "settled" (2026-11-23)
- Decision: T-58 measures why the water dimer's seed-3 Cartesian fit (joint HF/6-31G) stands 0.505 posterior widths from its mode after refresh_hessian_at_answer, which reports settled. No code change before the measurement.
- Why: Q-87's recommended option; `quantize uncertainty` quotes widths at that geometry, and the bootstrap's gate is 0.25 widths.
- Alternatives considered: a report on the 13 never-passed settings; refresh the Hessian in the plain fit or on drift (user's call; never auto-picked); done for now.
- Source: auto-picked, no answer in 15 min (Q-87)
- Revisit if: the user answers the decision page.
- Measured (2026-11-23, T-58; scratchpad t58/settled.py, soft.py, report.py; dimer, joint HF/6-31G, after refresh_hessian_at_answer): "settled" checks the Hessian's age and the answer's last move, not the distance to the mode. Seed 3 Cartesian's 0.505 widths lie along one direction, the concerted torsion about the near-linear hydrogen bond (dihedrals 2-1-5-4, 3-1-5-4, 6-4-5-1). There the raw HF Hessian has its one negative physical eigenvalue at every refreshed answer measured (-0.0007 to -0.0017 Eh/A^2), floored to 4.8e-8 by _spd_hessian, so the Gauss-Newton curvature is the data's alone: 0.0077 at seed 3 (1.5-3.0 at the others) against an exact 251.6 (188 at seed 23), the omitted residual term (84 MHz residuals) dominating. In exact curvature the torsion's component is 0.003 widths (the distance is 0.054, a stiffer direction's: T-60); its Gauss-Newton Newton step is 1.36 A rms. The reported widths of angles 2-1-5 and 3-1-5 are 227 deg (seed 3) and 17.6 deg (seed 23), about 1.3-1.6 deg with the exact curvature; the report warns "Gauss-Newton is doubtful along physical direction 0 ... treat that width as order-of-magnitude" (it is 181x and 11x). D-04's revisit condition ("a molecule's reported width is dominated by a flagged direction") is met. Proposal pending (Q-88).

### D-132 · The Gauss-Newton warning says by how much a width is off (2026-11-23)
- Decision: wording only; D-04 stands (Gauss-Newton widths are reported). The "doubtful" warning states by what factor and which way the width along that direction is off, sqrt(exact / Gauss-Newton curvature), instead of "treat that width as order-of-magnitude"; refresh_hessian_at_answer's docstring says "settled" is the Hessian's age, not the distance to the mode.
- Why: Q-88's recommended option. T-58: on the water dimer the flagged widths are 181x (seed 3) and 11x (seed 23) too wide by the exact curvature, more than the order of magnitude the warning allowed.
- Alternatives considered: revisit D-04 (exact-curvature or prior-limited widths along flagged directions; the user's own choice, never auto-picked; its revisit condition is met); a report on the 13 never-passed settings; done for now.
- Source: auto-picked, no answer in 15 min (Q-88)
- Revisit if: the user revisits D-04.
- Outcome (2026-11-23, T-58): _gn_width_factor gives sqrt(exact/Gauss-Newton) and its direction in the doubtful warning (a no-finite-width case kept); refresh_hessian_at_answer's docstring says settled is not the mode. Existing test asserts the factor; a parametrised test covers narrower, wider, the dimer's 181x and the guard. 5 of 6 mutations caught; the sixth was an equivalent mutant (no behaviour change). CI 1763 passed; lint unchanged.

### D-133 · The open-decisions page carries the calls T-56 to T-58 left (2026-11-23)
- Decision: update the open-decisions page (artifact 144eMMauzGEeS3WLmW51Db) with four calls for the user, each with its measured evidence and trade-off: revisit D-04 (Gauss-Newton widths), refresh the Hessian in the plain fit, use_dihedrals auto as the default, multistart adding dihedrals when any start needs them. No code change.
- Why: Q-89's recommended option; four user calls had accumulated in the records only.
- Alternatives considered: a report on the 13 never-passed settings; revisit D-04 now (user's call; never auto-picked); done for now.
- Source: auto-picked, no answer in 15 min (Q-89)
- Revisit if: the user answers any of them.
- Outcome (2026-11-23, T-59): page version 3 (https://claude.ai/artifact/144eMMauzGEeS3WLmW51Db; source scratchpad t46/quantize-open-decisions.html): twelve items. New: 6 multistart dihedrals (recommend yes, with item 2), 9 revisit D-04 (your call). Water-dimer rows added to item 2 (auto dihedrals) and item 4 (Hessian refresh in quantize run); items renumbered; footer sources D-04, D-59 to D-132. Checked: tags balanced, numbering 1-12, no horizontal scroll at 390 px.

### D-134 · Next task: does the bootstrap's gate refuse refits at their exact mode? (2026-11-23)
- Decision: T-60 runs error-model bootstraps of the refreshed water-dimer fits (seeds 3 and 23, Cartesian, joint HF/6-31G) and records each refit's Gauss-Newton distance_to_mode (what the 0.25-width gate reads) and its exact-Hessian distance, and how many refits the gate keeps. No code change before the measurement.
- Why: Q-90's recommended option; T-58 found the Gauss-Newton distance 0.505 where the exact one is 0.003, along the hydrogen-bond torsion.
- Alternatives considered: a report on the 13 never-passed settings; done for now.
- Source: auto-picked, no answer in 15 min (Q-90)
- Revisit if: the user revisits D-04.
- Measured (2026-11-23, T-60; scratchpad t60/gate.py, gate.txt, base_dirs.txt): error-model bootstraps (16 refits, one in-process worker) of the refreshed seed-3 and seed-23 Cartesian fits keep 8 of 16 each, exactly the usable minimum. Gate limits 0.068 and 0.050 (scaled to the cloud). Refused refits read 0.25 to 2.71 Gauss-Newton widths; for every one whose exact-corrected distance was recorded (8 of 8 at seed 3, 4 of 8 at seed 23: the recorder keyed on id(opt), which Python reuses), the exact curvature along the probed directions still puts them 0.18 to 1.39 widths short. So the gate is not refusing refits at their exact mode: half the refits stop short. Correction to T-58: the seed-3 base fit's 0.003 was the torsion's component only; with the exact curvature there the distance is 0.054, a stiffer direction's (docstring, page item 9 corrected; 07ea55c's message stands as pushed).

### D-135 · Next task: why half the dimer refits stop short (2026-11-23)
- Decision: T-61 measures, for refused error-model refits of the refreshed seed-3 dimer fit, the trust radius, how each loop ended, the last steps, the polish passes, and which direction carries the distance. No code change before the measurement.
- Why: Q-91's recommended option; T-60 found 8 of 16 refits refused, 0.18-1.39 widths short with the exact curvature too.
- Alternatives considered: a report on the 13 never-passed settings; done for now.
- Source: auto-picked, no answer in 15 min (Q-91)
- Revisit if: the user answers the decision page.
- Measured (2026-11-23, T-61; scratchpad t61/stopshort.txt, steps.txt; refreshed seed-3 dimer, 16 error-model refits, seed 7): every refused refit ends on the plateau rule (steps under 1 mA, residual flat within 1 MHz over 10 iterations) with the trust radius at 0.78 mA, its 1.6 mA steps refused and 0.78 mA ones accepted. With the exact curvature the remaining distance lies along the stiffest direction (curvature 1.4e7, width 0.27 mA); the Gauss-Newton distance the gate reads lies along the torsion. Cause, measured on the base fit's continued run: the proposed steps point 97.6-100% along the Gauss-Newton softest direction (the H-bond torsion; stiffest share 1e-9 to 1e-6), raw solves of 0.01-0.3 A refused until the trust radius is 0.8-3.1 mA, so the stiff direction barely moves; each run (and each polish pass) restarts at the base trust radius of 0.1 A. With 20 polish passes instead of 3 the exact-corrected distance falls slowly (0.729 -> 0.397, 1.346 -> 0.111, 1.7 -> 0.002, 0.224 -> 0.001) and the gate still keeps 8 of 16: two refits at 0.001-0.002 by the exact Hessian read 0.13 and 0.61 Gauss-Newton widths and are refused. So the Gauss-Newton gap of D-04 also steers the step. Page item 9 updated (v5). Proposal pending (Q-92).

### D-136 · Prototype: the joint step with the exact curvature on flagged directions (scratchpad only) (2026-11-23)
- Decision: T-62 monkeypatches, in a scratch script, the joint step to add the measured omitted curvature (exact minus Gauss-Newton) along the directions the Gauss-Newton check flags, and measures the water dimer's fit and error-model refits and the nine benchmark molecules' joint HF/6-31G Cartesian answers and run time against the code as it stands. Nothing goes into the repository.
- Why: Q-92's recommended option; evidence for decision page item 9 (D-04).
- Alternatives considered: a report on the 13 never-passed settings; done for now.
- Source: auto-picked, no answer in 15 min (Q-92)
- Revisit if: the user decides item 9.
- Measured (2026-11-23, T-62; scratchpad t62/proto.py, dimer.py, bench.py, formyl.py and their .txt; nothing in the repository): the prototype adds (exact - Gauss-Newton) v v^T along flagged directions to the joint step (class-level patch; Cartesian mode). Dimer seed 3: plain fit 32 -> 16 iterations, exact-corrected distance 0.026 -> 0.0045; after refresh 0.054 -> 0.0099 (GN 0.505 -> 0.082); error-model bootstrap keeps 15 of 16 refits (8 of 16 off), exact distances <= 0.017, 66-109 iterations per refit (91-210 off). Nine benchmark molecules, Cartesian joint HF/6-31G from benchmark starts: it acts on acetyl fluoride (10 of 19 steps), formyl fluoride (2/12), fluoroacetylene (8/19); bond RMS unchanged to 0.004 mA on eight; formyl fluoride 12.4701 -> 14.1354 mA, its old answer 1.4 mA out of plane (0.31 new) and above the new one on the real objective (Phi -0.020 at alpha 1803: E_HF 4.1e-5 Eh lower, 1/2|r|^2 0.054 higher); restarts from either answer with the code as it stands land 0.16-0.17 mA from the new one (bond RMS 13.76-13.78), so the old answer was a stopping point. Cost: 2-12% run time (a Gauss-Newton check per step, unoptimised). Internal mode untested. Page item 9 updated (v6).

### D-137 · Prototype in internal mode (scratchpad only) (2026-11-23)
- Decision: T-63 extends T-62's scratch prototype to internal mode, the default: the flagged Cartesian directions' added curvature carried into the q-space step, measured on the water dimer (seed 3, internal, dihedrals auto) and the nine benchmark molecules in internal mode, off against on. Nothing goes into the repository.
- Why: Q-93's recommended option; T-62 covered Cartesian mode only.
- Alternatives considered: a report on the 13 never-passed settings; adopting the step fix (user's call; never auto-picked); done for now.
- Source: auto-picked, no answer in 15 min (Q-93)
- Revisit if: the user decides page item 9.
- Measured (2026-11-23, T-63; scratchpad t63/proto.py, dimer.py, bench.py, compare.py and their .txt; nothing in the repository): internal mode, the correction carried into q-space as D (B+^T v)(B+^T v)^T. Dimer (seed 3, dihedrals auto): plain 36 -> 34 iterations, exact 0.0059 -> 0.0042; after refresh exact 0.024 -> 0.0006 (GN 0.014 -> 0.045); bootstrap 12 -> 14 of 16 (the two refused at exact 0.005, GN 0.55 and 0.75). Nine molecules, internal defaults: six unchanged (no step corrected); formyl fluoride 13.47 -> 13.76 mA (where the Cartesian restarts landed); fluoroacetylene GN 0.008 -> 0.262, bond RMS 15.36 -> 17.14, its answer higher on the real objective (Phi +0.107 at alpha 1639) and 6.2 mA from where restarts land (they land on the old answer); acetyl fluoride (no dihedrals) GN 0.189 -> 0.594, Phi +0.004, both answers stopping points (restarts land 3.6 mA from both). So, as tried, the correction harms the molecules whose bonds and angles miss directions (a near-linear chain, a free torsion). Page item 9 updated (v7).

### D-138 · Prototype refined: internal mode corrects only directions the q-space step reaches (scratchpad only) (2026-11-23)
- Decision: T-64 refines T-63's scratch prototype: in internal mode a flagged direction is corrected only where the q-space step realises at least half of a move along it (v^T B+ B v > 0.5, the reach rule of _resolve_ic_dihedrals), and reruns the internal comparison (dimer and nine molecules), with the real-objective check for any that move. Nothing goes into the repository.
- Why: Q-94's recommended option; T-63's version harmed fluoroacetylene and acetyl fluoride, whose bonds and angles miss directions.
- Alternatives considered: a report on the 13 never-passed settings; adopting the step fix for Cartesian mode (user's call; never auto-picked); done for now.
- Source: auto-picked, no answer in 15 min (Q-94)
- Revisit if: the user decides page item 9.
- Measured (2026-11-23, T-64; scratchpad t64/*.txt; nothing in the repository): with the reach rule (correct in q-space only where v^T B+ B v > 0.5): dimer as T-63 (every flagged direction realised 1.0); fluoroacetylene 0.021 mA from the code as it stands, Phi lower by 2e-5, restarts land on both (T-63's harm gone; 6 of 20 steps corrected, 1 skipped); formyl fluoride 13.76 mA as T-63; six unchanged; acetyl fluoride (dihedrals off) Phi +0.0076, 0.84 mA from off, both stopping points (restarts land 3.6 and 4.3 mA away); acetyl fluoride with use_dihedrals auto: 0.29 mA apart, both at their mode (GN 1.7e-6, 1.7e-7), Phi within 0.0003, bond RMS 14.584 -> 14.579 mA, 11 of 19 steps corrected, run time 26.2 -> 24.7 s. Page item 9 updated (v8).

### D-139 · Independent check of the prototype evidence on page item 9 (2026-11-23)
- Decision: T-65: a fresh background subagent checks the T-62 to T-64 prototype (scratchpad t62/, t63/, t64/): whether the patch does what it claims (the added curvature, the q-space image, the reach rule), whether the comparisons are fair, and whether the figures on page item 9 follow from the outputs. No repository change.
- Why: Q-95's recommended option; L-10; the user's decision on item 9 would rest on these figures.
- Alternatives considered: a report on the 13 never-passed settings; adopting the step fix (user's call; never auto-picked); done for now.
- Source: auto-picked, no answer in 15 min (Q-95)
- Revisit if: the check finds a defect.
- Outcome (2026-11-23, T-65; scratchpad t65v/REPORT.md and outputs): the check held the q-space image, the reach quantity, the correction's size, the owner wiring, the fairness of the comparisons (bit-identical reruns) and the T-61 figures. Defect: the prototype added the correction before _spd_hessian's floor and so also undid the floor along the torsion (Cartesian dimer: 729 of the intended 771 added; step within 6%) and inflated the damping scale (internal dimer: x13 at iteration 0, step changes median 21%, up to 200%). With the correction added exactly (t65v ideal runs): Cartesian results hold (dimer 15/16 kept, refreshed 0.0107; formyl 14.1354); internal dimer 0.0237 -> 0.0107 (not 0.0006), 14/16 kept; internal formyl fluoride 13.47 -> 13.56 mA, restarts 0.40 mA away (not 'reaches them'); fluoroacetylene neutral with the reach rule (0.027 mA), harmed without (4.1 mA); acetyl fluoride (dihedrals off) Phi +0.001 between stopping points. Overstated: cost '2-12%' (-3 to +15% per fit, the dimer bootstrap +50%, concurrent runs timed to whole seconds); 'the two whose bonds and angles miss directions' (fluoroacetylene reaches 5 of 5 at its start; its harm came through one probe realised 0.07); 'objective within 0.0003' (+0.00034, on higher); geometries moved up to 0.64 mA where bond RMS moved < 0.004; on the internal dimer the Gauss-Newton distance gets worse (0.014 -> 0.020) while the exact one improves. Page item 9 rewritten from the check's figures (v9).

### D-140 · Report on the 13 never-passed MolecularOptimizer settings (2026-11-23)
- Decision: T-66 reports, for each MolecularOptimizer parameter nothing outside quantize.py passes (D-124's list), whether any entry path (API, config runner, CLI, scripts) can reach it, whether a test covers it, what it does, and whether it is worth keeping. Nothing deleted, no behaviour change.
- Why: Q-96's recommended option, long pending.
- Alternatives considered: more dimer starts for the prototype; adopting the step fix (user's call; never auto-picked); done for now.
- Source: auto-picked, no answer in 15 min (Q-96)
- Revisit if: the user wants any removed or exposed.
- Outcome (2026-11-23, T-66; scratchpad t66/REPORT.md, never.txt, guard.txt): still 13 of 144. Keep 11 (isotropic_prior's negative result is documented on purpose; the Jacobian switches and chi2/rm1 knobs are tested at the engine level or at their defaults). null_convergence_requires_energy: candidate for removal (never set, untested). The geometry guardrails, whose six tunables and accept_requires_geometry_valid are in the list, are ON in the config runner, presets and run_water.py but have no test at all; on the nine benchmark fits they refuse 0 steps and change nothing (bit-identical). Backlog N35: a guardrail test. Nothing deleted.

### D-141 · A test of the geometry guardrails (2026-11-23)
- Decision: T-67 adds tests (dev/tests) for the geometry guardrails: the validity check's three rules (bond too short, too long, non-bonded clash) and its violation allowance, off by default (nothing refused), and in the fit loop a refused step with damping raised and trust radius shrunk by the configured factors, and accept_requires_geometry_valid. Test-only, no behaviour change, mutation-checked.
- Why: Q-97's recommended option; backlog N35: on in the config runner, no test.
- Alternatives considered: the corrected trial fix on more dimer starts; removing null_convergence_requires_energy (user's call: an API change); done for now.
- Source: auto-picked, no answer in 15 min (Q-97)
- Revisit if: a test shows the guardrails misbehave (then it is a fix, and asked).
- Outcome (2026-11-23, T-67): dev/tests/test_geometry_guardrails.py, 9 tests (each rule and its scale, the violation allowance, off by default, bonds from the start only, a refused trial in the loop with the boost and shrink against factors of 1 and of 3/0.5, accept_requires_geometry_valid both ways); 13 of 13 mutations caught (t67/mutations.txt); CI 1772 passed; lint clean. No behaviour change. Backlog N35 done.

### D-142 · The exact-correction trial on seven more dimer starts (scratchpad only) (2026-11-23)
- Decision: T-68 runs the reviewer's exact-correction prototypes (t65v/ideal, t65v/ideal63) on the other seven no-point-group water-dimer starts (seeds 4, 5, 6, 8, 11, 12, 23), Cartesian and internal with dihedrals auto, off against on: iterations, exact-corrected distance after the refresh, bootstrap kept. Nothing goes into the repository.
- Why: Q-98's recommended option; page item 9 rested on seed 3 alone.
- Alternatives considered: removing null_convergence_requires_energy (user's call: an API change); adopting the step fix (user's call); done for now.
- Source: auto-picked, no answer in 15 min (Q-98)
- Revisit if: the user decides page item 9.
- Measured (2026-11-23, T-68; scratchpad t68/*.txt, spread.txt; prototype t65v/ideal/proto.py: exact correction, reach rule): seven no-point-group dimer starts (4, 5, 6, 8, 11, 12, 23). Cartesian: plain-fit iterations 24-69 -> 13-54; exact-corrected distance after the refresh 0.016-0.062 -> 0.002-0.013; bootstrap 8/16 on every start -> 13-15/16; truth distance 13.21-13.62 -> 13.13-13.16 mA. Internal (dihedrals auto): iterations 33-106 -> 13-106; exact 0.007-0.066 -> 0.0001-0.052; bootstrap 8-13 -> 14/16 on every start. Start-to-start answer spread: Cartesian 0.12-3.00 mA rms (median 0.90) -> 0.03-1.06 (0.48); internal 0.10-0.96 (0.45) -> 0.03-0.77 (0.38); Cartesian vs internal from one start 0.41-1.51 -> 0.03-0.93. The Gauss-Newton distance (reported, gated) is larger with the fix on most starts (up to 0.534). Page item 9 updated (v10).

### D-143 · Measure the trial fix's real cost (scratchpad only) (2026-11-23)
- Decision: T-69 times the exact-correction prototype (t65v/ideal/proto.py) against the code as it stands, sequentially and repeated, on the nine benchmark molecules and the water dimer, plus a variant that runs the Gauss-Newton check once per quantum Hessian, with that variant's effect on the answers. Nothing goes into the repository.
- Why: Q-99's recommended option; cost is the open trade-off on page item 9 and the earlier figures came from concurrent runs timed to whole seconds.
- Alternatives considered: adopting the step fix (user's call); removing null_convergence_requires_energy (user's call); done for now.
- Source: auto-picked, no answer in 15 min (Q-99)
- Revisit if: the user decides page item 9.
- Measured (2026-11-23, T-69; scratchpad t69/timing.txt, timing_cached.txt, summary.txt; sequential, median of 3, internal defaults plus dimer seed 4 in both modes): fits whose answers are bit-identical across variants (vinyl fluoride, fluoroethane, chlorofluoromethane, water, ozone, isocyanic acid) vary 10-20% in wall time between runs, so differences below that are noise. Every-step check: acetyl fluoride 13.2 -> 16.2 s (+22%), formyl fluoride 3.35 -> 3.93 s (+17%), fluoroacetylene 7.7 -> 7.3 s; nine molecules 59.1 -> 60.8 s in all; dimer fits 2.3-2.4 -> 1.9-2.2 s (fewer iterations); dimer bootstraps 10.2 -> 12.7 s (internal, kept 13 -> 14) and 4.9 -> 7.1 s (Cartesian, kept 8 -> 15). Once-per-Hessian check (rows cached until the Hessian changes; 41 checks, 2721 reuses): dimer answers 7.1-7.4 mA from the every-step ones, the Cartesian dimer bootstrap keeps 0 of 16, fluoroacetylene moves 1.4 mA: not viable (directions go stale as the fit moves). The first attempt at the cached run failed on a wrong module name and was rerun alone. Page item 9 cost sentence updated (v11).

### D-144 · Fact-check of page item 9's T-68 and T-69 rows (2026-11-23)
- Decision: T-70: a fresh background subagent checks the "Seven more starts" row and the cost sentence of "A trial fix" on page item 9 against the outputs and scripts in scratchpad t68/ and t69/, reporting any figure that does not follow. No repository change.
- Why: Q-100's recommended option; L-10/L-18: the T-65 check found five overstated figures.
- Alternatives considered: adopting the step fix (user's call); removing null_convergence_requires_energy (user's call); done for now.
- Source: auto-picked, no answer in 15 min (Q-100)
- Revisit if: the check finds an error (then the page is corrected).
- Outcome (T-70): the checker confirmed the distances, kept counts, GN 'up to 0.53' and the +17-22%; found the +45% was the Cartesian dimer under an 'internal mode' label, the bootstrap timed once, fluoroacetylene (-5%) left out, the 10-20% noise band taken against a later run (adjacent runs -9% to +2%, water +62%), the spread quoted per component without saying so (per atom: Cartesian 0.21-5.2 -> 0.05-1.8 mA), 8 of 42 pairs moving apart, and every corrected refit within 0.019 exact widths (refusals on the GN reading only). Main session reproduced each (t70v/REPORT.md); page item 9 rewritten (version 12).

### D-145 · Exact curvature where Gauss-Newton is flagged: in the step and in the report (2026-11-23)
- Decision: T-71. Along the probed soft directions the Gauss-Newton check flags (finite difference stable, no sign flip, discrepancy over 50%, exact curvature above Gauss-Newton), the joint step adds the difference to its matrix after the floor and the damping (internal mode: the q-space image B+^T v, only where the step reaches the direction, v^T B+ B v > 0.5), and the reported widths, the distance to the mode and the bootstrap gate use the exact curvature there, while the geometry stands within 2 widths of its mode. The check itself keeps comparing against Gauss-Newton. Supersedes D-04.
- Why: water dimer (T-58 to T-70): Gauss-Newton kept 0.0077 of an exact 252 along the H-bond torsion; widths 181 and 11 times too wide; refits refused on the Gauss-Newton reading only; with the step fix the answers settle (exact distance 0.002-0.013, kept 13-15 of 16).
- Alternatives considered: the step fix only (widths stay Gauss-Newton); leave it open.
- Source: recommended and approved ("okay go ahead", after "My recommendation is both")
- Revisit if: a flagged direction with the exact curvature below Gauss-Newton turns up (kept on Gauss-Newton with the existing warning), or the cost per fit exceeds the measured -5% to +22%.
- Refined (T-71): the report uses the exact curvature either way along a flagged direction (the exact one smaller widens the width); the step only where it is the larger. Found on the dimer, internal seed 4: 64 by Gauss-Newton against an exact 31 along direction 1, which kept that start's widest angle at 6.77 deg against 9.58 with it. This is the user's 'the reported uncertainty also uses the true stiffness there'.
- Measured (T-71, new code, 8 starts x 2 modes): bootstrap keeps 16 of 16 on all 16 runs (8-13 before either change); distance after the refresh 0.002-0.013 (Cartesian), 0.00006-0.052 (internal); widest angle 6.6-9.6 deg against Gauss-Newton's 13.5-331 at the same answers; Gauss-Newton keeps 0.002-2.2% of the exact torsion curvature (~170). Seed 4 plain and refreshed answers bit-identical to the T-68 prototype.

### D-146 · quantize run refreshes the Hessian at its answer (2026-11-23)
- Decision: T-72. `quantize run` takes one more quantum Hessian at the converged geometry and re-converges on it (refresh_hessian_at_answer), as `quantize uncertainty` does; `--no-hessian-refresh` skips it. Page item 4, backlog N23, revisits D-63.
- Why: a plain run stops on the Hessian from its start: 0.03-0.6 mA RMS from its own optimum on formyl fluoride and chlorofluoromethane, a 0.5 mA thread-count difference; the water dimer's answers moved up to 14.4 mA and internal/Cartesian answers 23.5 -> 2.6 mA apart.
- Alternatives considered: keep the age note only (today).
- Source: stated by user ("1-4 go", item 1 of the list: refresh the quantum Hessian at the end of a plain quantize run fit)
- Revisit if: the cost (+15-21% wall measured) grows on larger molecules.

### D-147 · use_dihedrals: auto is the default (2026-11-23)
- Decision: T-72. Internal-coordinate fits add dihedrals when bonds and angles miss a direction the fit can move (D-100's auto) unless the configuration says otherwise. Page item 2.
- Why: acetyl fluoride 0.19 -> 1.7e-6 widths from its optimum, fluoroethane 0.16 -> 1.6e-7, bootstraps 0 -> 42 and 4 -> 50 of 50; 7 of 9 unchanged; the water dimer 0.07-4.0 -> 0.003-0.08 widths.
- Alternatives considered: keep false.
- Source: stated by user ("1-4 go", item 2)
- Revisit if: an auto-added dihedral set makes a fit worse than bonds and angles alone.

### D-148 · Multistart adds dihedrals when any start needs them (2026-11-23)
- Decision: T-72. With use_dihedrals: auto, multistart checks every start and gives all starts dihedrals when any one's bonds and angles miss a direction dihedrals reach: still one coordinate set for every start (D-101's reason). Page item 6, backlog N30.
- Why: a dimer with a Cs start first and a no-point-group start second ran both without dihedrals; the second ended 0.44 widths from its optimum.
- Alternatives considered: first start decides (today).
- Source: stated by user ("1-4 go", item 3)
- Revisit if: starts that did not need dihedrals move materially.

### D-149 · Remove null_convergence_requires_energy (2026-11-23)
- Decision: T-72. Delete the MolecularOptimizer option (never set by any caller, untested, T-54/T-66) and its branch.
- Why: dead option on the public constructor.
- Alternatives considered: keep it.
- Source: stated by user ("1-4 go", item 4)
- Revisit if: a caller outside the repository used it.
- Measured (T-71/T-72, HF/6-31G benchmark rows, Cartesian, base and offsets): 15 of 18 rows identical, acetyl fluoride and fluoroethane base +/-0.003 mA, isocyanic acid +0.26 (base) and +0.45 mA (offsets) against its r_s reference, landing on another stationary point 1.4-2.0 mA away whose objective is higher by 0.044-0.050 in log p (t71/chk/hnco_check.json). Reported to the user as a cost.
- Timed (T-71, interleaved on/off, median of three, current defaults incl. dihedrals auto; t71/timing.txt): where it acts -4.3% (acetyl fluoride), +5.0% (formyl fluoride, 21 iterations against 14), -3.5% (fluoroacetylene); where it does not +0.1% to +5.0% wall (CPU +1.7% to +6.1%), the per-step check; dimer fit -8.3% (internal) / +0.6% (Cartesian), bootstrap +63% (internal, kept 16 vs 13) / +1% (Cartesian, 16 vs 8). Answers bit-identical on vs off where it does not act, and identical to the T-69 prototype runs on every molecule the dihedral default leaves alone.
- Reviewed (T-72, fresh subagent, t72v/REPORT.md): seven findings, all fixed except the seeding-rank one (backlog N39). The bootstrap's error-model and rto targets now also leave out cov K cov (no refit spreads by K); the distance beyond 2 exact widths is the larger of the two readings (it read 0.21 for an exact 2.1 and passed the gate); the note says whether the step takes the exact curvature (split, spectral-only, unreached internal directions do not); relevance also judged on the reported variance; a refresh that fails after moving reports where the fit stands; quantize uncertainty decides dihedrals over every start; stale comments. Tests strengthened so nine mutations (the four that survived the review among them) are each caught. CI 1806 passed.
- Re-measured after the review fixes (T-72, t72/dimer): kept 14-16 of 16 (Cartesian 16,16,16,14,15,16,14,15; internal 16,16,15,16,16,15,15,15), distances and widths unchanged. The corrected error-model target is narrower along the torsion, so the gate's scale is 0.046 (limit 0.0115 widths); Cartesian seed 6 refuses two refits at 0.0138 and 0.0144, 0.30-0.31 cloud widths short. The 16/16 figures of T-71 came from the too-wide target.

### D-150 · Measure the ratio test judging the corrected step on its own model (2026-11-23)
- Decision: T-73. In a scratch copy only, make _joint_step_ratio's predicted reduction include the step's curvature term (pred -= 1/2 dp^T K dp, K the term the step added), and measure whether isocyanic acid's RHF rows return to the lower stationary point (off: 23.98 / 28.56 mA; on: 24.23 / 29.00) while the dimer (8 starts x 2 modes) and the other benchmark rows stay where D-145 put them. No repository change.
- Why: Q-102's recommended option; the ratio test still judges the corrected step on the Gauss-Newton model (D-145 docstring), the one inconsistency left between the step and its acceptance.
- Alternatives considered: reuse the step's Jacobian in the check (user's call: efficiency change); decide more page items (user's call); done for now.
- Source: auto-picked, no answer in 15 min (Q-102)
- Revisit if: it moves the dimer or other rows, or does not change isocyanic acid.
- Outcome (T-73, scratch t73/): the patched ratio test fired on the corrected steps everywhere (isocyanic acid 2 of 2, dimer 13-97 per fit) and flipped no acceptance: all 18 RHF benchmark rows identical to 4 decimals (isocyanic acid 24.2325 / 29.0037), the dimer answers, iteration counts and kept counts bit-identical on every start measured. Isocyanic acid's landing comes from the step's direction, not its acceptance; the patch is inert where measured, so it is not proposed. Backlog N36 keeps the question open.

### D-151 · Where the exact-curvature check's per-step time goes (2026-11-23)
- Decision: T-74. Profile, in scratch only, the per-step check (_step_curvature_correction -> gauss_newton_discrepancy -> _posterior_blocks, finite-difference residuals, eigen-decompositions) on HF/6-31G fits where it acts and where it does not, and estimate what a bit-identical reuse of the step's own quantities would save. No repository change.
- Why: Q-103's recommended option; T-71 measured +0.1% to +5% per fit from the check, a cost on every joint fit.
- Alternatives considered: decide more page items (user's call); rebuild the results table (user: wait); done for now.
- Source: auto-picked, no answer in 15 min (Q-103)
- Revisit if: the check is under 1% of a fit (nothing to save), or a saving needs a non-identical change (then it is the user's call).
- Outcome (T-74, t74/profile.json): profiled, the check is 0.3-2.2% of a benchmark molecule's fit (chlorofluoromethane 0.3%, acetyl fluoride 0.4%, vinyl fluoride 1.1%, ozone 1.8%, formyl fluoride 2.2%) and 4.0-4.1% of the dimer's; of it, finite-difference residuals ~65-75%, the spectral Jacobian inside _posterior_blocks ~15-20%, the physical basis ~0. Reusing the step's own Jacobian (the only bit-identical reuse) would save 0.01-0.02 s per fit, under 1% of the dimer's and 0.3% elsewhere: not worth the code, not proposed. Correction to T-71: its +0.1% to +5% wall differences where the correction does not act are mostly not the check (chlorofluoromethane +4.3% against a 0.3% check); I had named the check as their cause without measuring it (L-27). Cause of the rest not measured; T-71 ran 'on' first in every pair.

### D-152 · Focus on the four accuracy items, validation molecules first (2026-11-26)
- Decision: answer to Q-104. Work items 1-4 of the production list in turn: (1) the Cartesian internal-prior angle-unit bug (page item 1, N29); (2) more validation molecules with true equilibrium structures, then a results-table rebuild; (3) molecules the data cannot pin down (N16); (4) the open defaults (page items 3, 5, 7). First task: find more validation molecules (T-75).
- Why: the user, "We should focus on 1-4 ... can we find more validation molecules".
- Alternatives considered: packaging, backend CI, scaling, user guide (items 5-9), left for later.
- Source: stated by user
- Revisit if: the user reorders.

### D-153 · Validation-molecule scope and reference bar (2026-11-26)
- Decision: Q-105 option 1: any semirigid molecule of 12 atoms or fewer with a dipole (fluorine and non-fluorine). Q-106 option 1: keep RE_REFERENCE_MAX_UNCERTAINTY_MA = 0.5 mA on bonds for headline scoring; candidates within 1 mA listed as a second tier for the user.
- Why: the most candidates without weakening the bar the code already enforces.
- Alternatives considered: fluorine only; accept 1 mA now; accept SE100 without stated uncertainty.
- Source: auto-picked, no answer in 15 min (Q-105, Q-106)
- Revisit if: the user answers otherwise; the fit sigmas prove to understate real error (N3 search: HNCO's two structures differ 1.0-2.9 mA beyond their sigmas).

### D-154 · Six validation molecules, as a separate validation set (2026-11-26)
- Decision: Q-107 option 1: formaldehyde, thioformaldehyde, ketene, SO2, thiophene, pyrimidine. Q-108 option 1: a separate validation set, scored with bond-class offsets pooled from the benchmark molecules only; the nine benchmark rows unchanged.
- Why: open data for all six, 3-10 atoms; a held-out test leaves the published table as it is.
- Alternatives considered: all eight tier-1 (adds thiazole, pyridine); the four smallest only; merging into the benchmark pool.
- Source: auto-picked, no answer in 15 min (Q-107, Q-108; the wake-up fired at 00:57, two minutes before the stated 00:59)
- Revisit if: the user answers otherwise.

### D-155 · Reference uncertainties are compared at 1-sigma; SO2 uses its three species with stated sigmas (2026-11-26)
- Decision: RE_REFERENCE_MAX_UNCERTAINTY_MA (0.5 mA) applies to the 1-sigma bond uncertainty; a source quoting 2-sigma is halved and the entry says so (ketene: 0.69 -> 0.345 mA). SO2 is wired with 32S, 33S, 34S16O2 (fitted constants with sigmas); the Kivelson-Wilson species without sigmas are recorded in the draft but not scored.
- Why: the existing references (ozone, vinyl fluoride, CH2ClF) quote 1-sigma; mixing constant types with and without sigmas would weight unknown-quality values by their printed digits.
- Alternatives considered: compare at 2-sigma (ketene fails the bar); include all 19 SO2 species.
- Source: assumption, unconfirmed
- Revisit if: the user prefers 2-sigma, or more SO2 species are needed to locate O.

### D-156 · Keep the module's 18O mass for the validation entries (2026-11-26)
- Decision: the validation entries use dev/monofluoro_references.py's M_O18 = 17.9991610 u, 1.39e-6 u above NIST's 17.99915961286; noted in the new module.
- Why: it moves 18O species' constants by ~3.5e-8 relative (H2C18O B 0.0012 MHz), against fit sigmas floored at 0.5-1% model error (hundreds of MHz); updating the shared constant would change existing benchmark rows for no measurable gain. Both verifiers (T-75 N9a, N9b) found it and nothing else.
- Alternatives considered: update M_O18 everywhere (changes archived rows at ~1e-6 mA); a separate NIST value for new entries only (two masses for one isotope).
- Source: assumption, unconfirmed
- Revisit if: a fit ever weights 18O constants at their measurement sigma.

### D-157 · Validation-set wiring: scored= flag, whole-pool offsets, cross-ring distances are not bonds (2026-11-26)
- Decision: the benchmark scores the validation set with `scored=validation` into accuracy_upgrades_<level>[_calscored]_validation.json, with offsets from the whole pool (benchmark nine plus calibration), never leave-one-out on itself and never pooled; a run refuses if a validation key reaches the pool. Pyrimidine's cross-ring C2...C5 parameter is kept out of `bonds` (it would be scored as a bond and pooled as a C-C offset) and checked on the geometry in the tests; its 2-sigma 0.45 mA is read as 0.225 at 1-sigma (D-155).
- Why: D-154's separate set; `set=` is already read at import by scripts/monofluoro_benchmark.py.
- Alternatives considered: `set=validation` (collides); scoring C2...C5 as a bond.
- Source: assumption, unconfirmed
- Revisit if: a validation molecule should also calibrate (then it leaves the set).

### D-158 · Thiophene is scored on the 2021 S-reduced constants of the species used in the 2021 structure (2026-11-26)
- Decision: structure from Esselman et al. 2025 Table IV (46-isotopologue r_e^SE, 2-sigma 0.3 mA, read as 0.15 at 1-sigma); constants from Orr et al. 2021 Table II (S reduction, printed uncertainties), the 24 species that paper used, not the 2025 Table II constants (49 species, determinable A/S averages, no uncertainties printed).
- Why: D-155's rule that scored constants carry stated sigmas; the 2021 set is the same group's fitted constants; 24 species for a 9-atom molecule is ample.
- Alternatives considered: the 2025 49-species set floored at its printed digits; both sets.
- Source: assumption, unconfirmed
- Revisit if: the 2025 SI's S-reduced constants with sigmas are obtained, or the user prefers the larger set.

### D-159 · Fix the Cartesian internal prior's angle units (2026-11-26)
- Decision: InternalPriorEngine scales its angle and dihedral Wilson B rows by 180/pi so each row's Jacobian is in the units of its residual and sigma (degrees), and wraps dihedral residuals to [-180, 180). Supersedes D-96 (documented, not fixed).
- Why: the user put it first in the focus list (D-152, item 1; page item 1). Measured at HEAD (T-76, the T-39 harness): finite differences confirm the rows were 57.2958x small; the fix equals the T-39 prototype to 4.5e-11 on all 18 fits; rejections 58 -> 3 (autoconfig off), angle widths none / up to 64 deg -> 0.3-2.1 deg; accuracy both ways (bonds 24.16 -> 23.00 mA, angles 1.578 -> 1.922 deg; fluoroacetylene keeps its start's bend, 1.12 -> 3.86 deg, because the start-anchored prior now holds it at its stated 2 deg).
- Alternatives considered: leave it (D-96); also re-tune the presets' 2-deg angle sigma (a separate calibration, not done).
- Source: stated by user (focus item 1, D-152); the accuracy trade was on the page the user answered
- Revisit if: the start-anchored angle prior's 2-deg sigma should be calibrated (fluoroacetylene).


### D-160 · The offsets prior holds each equivalent bond and angle separately (2026-11-26)
- Decision: offset_corrected_geometry targets every symmetry-equivalent pair (and angle triple) at its own theory value minus the class offset, weighted 1/sqrt(n) per name, instead of the name's average; benchmark rows record bond_pair_spread_ma (largest difference between equivalent bonds) for theory, mixed estimation and hybrid.
- Why: found by the T-77 width-coverage check (|z| up to 24 on pyrimidine's offsets fit). The averaged targets left antisymmetric distortions to the 1e-4 tether, and on pyrimidine and thiophene (four equivalent pairs) the offsets prior came back 96-217 mA from symmetric while every averaged bond sat on target; the averaged score (5-6 mA) hid it. Measured (t78/compare.py): rings symmetric to the theory's own 0.003-0.013 mA; the nine benchmark molecules' priors move <= 0.0015 mA and the other four validation molecules' <= 0.0005, so no published row changes. A ring cannot take unequal class offsets with its angles held, so ring bonds now take 44-68% of their offsets and angles move <= 0.74 deg (the old code took 100% by breaking the ring).
- Alternatives considered: guard only (refuse a broken prior, keep the builder); impose the theory's symmetry after the solve; score per pair instead of averaged (changes every row's convention).
- Source: assumption (defect fix inside the validation work; no published number moves), unconfirmed
- Revisit if: ring offsets should be taken in full (would need the angle terms to give way, a calibration question), or the scores should move to per-pair.

### D-161 · Mixed estimation keeps the molecule's symmetry (2026-11-26)
- Decision: mixed_estimation_fit keeps its symmetry-averaged predicates and adds equality terms (weight 1e4 x the predicate's 1/sigma) holding each equivalent bond and angle at its theory offset from its name's mean -- symmetry imposed, as fitting symmetry-unique parameters does.
- Why: T-79 (found by the T-78 review): the averaged predicates left antisymmetric distortions to the rotational constants, and the baseline broke symmetry where the isotopologues cannot see it -- chlorofluoromethane's C-H pair 964 mA apart (averaged score 4.26 mA, offsets, the README's 'ME beats the hybrid' there), fluoroethane 63-67, acetyl fluoride 8-17, SO2 591, pyrimidine 79. HF nine (t79/out/me_hf_6-31g_benchmark_all.final.json): CH2ClF 31.38 -> 26.00 / 4.26 -> 6.03, fluoroethane 12.66 -> 11.28 / 8.24 -> 9.07, acetyl within 0.02, six unchanged. A synthetic CH2ClF case with constants from the reference structure breaks the old code too (383 mA; dev/tests/test_mixed_estimation_symmetry.py). The new code reproduces the study's 'sym' variant (t79/me_hf_bench_verify.log).
- Alternatives considered: soft per-pair predicates (D-160 recipe; equals sym except fluoroethane base 12.00, spread 7 mA); keep the baseline and report the spread beside it.
- Source: auto-picked, no answer in 15 min (Q-160, recommended option)
- Revisit if: the user prefers the soft variant or the unchanged baseline.

### D-162 · README: correction note now, table rebuild stays on hold (2026-11-26)
- Decision: withdraw the 'ME beats the hybrid on chlorofluoromethane' sentence and add a dated correction note with the measured HF changes; the tables themselves keep the old baseline until the rebuild the user put on hold ("5 wait on").
- Why: the claim rested on a broken structure; a note fixes the false statement without rebuilding tables the user asked to hold.
- Alternatives considered: leave the README until the rebuild.
- Source: auto-picked, no answer in 15 min (Q-161, recommended option)
- Revisit if: the user wants the note removed or the tables rebuilt now.

### D-163 · Cartesian fallback on by default (2026-11-26)
- Decision: ic_cartesian_fallback / internal_coordinates.cartesian_fallback default true (decision page item 3); false restores D-106's opt-in.
- Why: the user said yes ("Yes on all suggestions", page items 3, 5, 7). Re-measured at the new defaults (T-81, t81/defaults.py; nine molecules, HF/6-31G, joint, internal, dihedrals auto): acts on fluoroacetylene (9 fallback steps; 3.5e-3 -> 6.9e-7 widths from its optimum, bond RMS 15.3955 -> 15.3849 mA) and formyl fluoride (8 steps; answer 0.50 mA from the fallback-off one without a refresh; with the CLI's Hessian refresh 0.018 mA from the Cartesian fit against 0.072 without, Cartesian restarts differing by 0.053: t81/cart_check.py); the other seven bit-identical, wall time unchanged. The page's 'other seven bit-identical' (T-47) predates formyl fluoride's change.
- Alternatives considered: keep opt-in.
- Source: stated by user
- Revisit if: a fit the fallback acts on lands further from the Cartesian answer than without it.

### D-164 · DFT fits take the gradient with the grid response (2026-11-26)
- Decision: pyscf_hf's run_gradient and run_hessian's gradient include the grid-weight response for DFT (decision page item 5); supersedes D-59's flag.
- Why: the user said yes. Measured: on displaced water at B3LYP/sto-3g the gradient matches a central finite difference of the energy to 3.7e-7 Ha/bohr against 4.8e-6 without (6-31G 4.2e-7 / 3.0e-6); dev/tests/test_dft_fit_gradient.py fails on the old code. T-19's CLI figures stand (answers <= 0.14 mA, formyl fluoride no slower, fluoroethane ~4%); not re-timed. Benchmark rows unaffected (target prior). The Hessian itself still has no grid response (D-55).
- Source: stated by user

### D-165 · Model error in reported widths by default (2026-11-26)
- Decision: auto_systematic_sigma / model_error.auto default true (decision page item 7): a species with no stated systematic sigma gets the flat estimate (1% A, 0.5% B and C); model_error: {auto: false} for measurement precision only. The config validator treats an absent auto as on.
- Why: the user said yes. Measured: analytic water raw B0 O-H width 0.20 -> 1.76 mA, angle 0.03 -> 0.32 deg, geometry bit-identical; the nine benchmark molecules' fits unchanged (their inputs state a model error). Found while making it the default and fixed with it: (a) every corrected run warned 'the estimated model error is not used' -- an estimate a correction takes the place of is no longer marked replaced (a stated one still is); (b) an indefinite Laplace covariance was no longer refused once the systematic block was added (29214 A widths on the guard test) -- geometry_uncertainty and internal_coordinate_posterior now check the Laplace part before adding it; (c) test_geometry_uncertainty_agrees_on_scale's bond filter looked for the word 'angle', which no key holds, so it compared degrees with Angstrom.
- Source: stated by user
- Revisit if: a molecule class shows the flat estimate badly off (N42: rings at HF are a different cause).
- Review (2026-11-26, independent check of 122cc0f, scratchpad review81/): two defects, both fixed in the follow-up commit. (1) The engine wrote its fills into the caller's isotopologue dicts, so the runner's dihedral probe made the real fit see the estimate as stated: every default corrected CLI run warned 'the stated model error is not used' -- fills now work on copies. (2) The geometry claim was false: compute_corrected_targets took the estimate out of a quoted sigma on vibrationally corrected rows (0.98 mA on water with a 2000 MHz quoted sigma) -- an estimate beside a user-quoted sigma is now marked sigma_systematic_estimated and not taken out (where sigma_constants is filled from the same estimate it is, as before). Also: sigma_includes_systematic without a stated split is refused again unless auto: true is explicit (the estimate exceeded a 0.2 MHz sigma_mhz), and the engine skips the default fill for such a species (auto_systematic_sigma=None is the default, True/False explicit); stale opt-in comments rewritten; _indefinite_ratio refuses a matrix with no positive eigenvalue. Remaining measured difference: a fit with no quoted sigma whose chi2 rescale would tighten it stops at the estimate's floor (1.5e-5 A). New tests fail on 122cc0f. CI 1868 passed.

### D-166 · Next: measure fixes for N41 and N42 (2026-11-26)
- Decision: T-82 measures, in scratch only, remedies for N41 (offsets ignore bond order: pyrimidine's aromatic C-N takes HNCO/HCN's multiple-bond offset at HF) and N42 (ring widths too narrow at HF), and proposes before changing anything; the B3LYP validation ring rows go into the README when they finish.
- Why: Q-166's recommended option.
- Source: auto-picked, no answer in 15 min (Q-166)
- Revisit if: the user picks the table rebuild or ends the loop.

### D-167 · While B3LYP runs: the HF width-factor scan (2026-11-26)
- Decision: run the nine at HF/6-31G with sigma_x (and the offsets configs' per-molecule widths) x1.5 and x3, scratch only (t82/n42_nine.py f1.5, f3), so page item 13 has x1 / x1.5 / x2 / x3 at HF. Measurement only; no default changes (item 13 stays the user's call).
- Why: Q-167's recommended option.
- Source: auto-picked, no answer in 15 min (Q-167)
- Revisit if: the user picks N40 or ends the loop.

### D-168 · Next after T-82: N40, straight-line angles (2026-11-26)
- Decision: take backlog N40 as T-83: measure in scratch, fix, independent verify, report any moved rows before the README.
- Why: Q-168's recommended option; N40 is a confirmed defect in what every report says about a 180-degree angle.
- Source: auto-picked, no answer in 15 min (Q-168, 14:53 UTC).
- Revisit if: the user picks another option.

### D-169 · Next after T-83: report both bends of a near-linear angle (2026-11-26)
- Decision: T-84 = N40 (a): the posterior appends both bends of a near-linear angle the symmetry lets bend.
- Why: Q-169's recommended option; ketene without symmetry quoted one bend (2.04 deg) while the other is 3.23.
- Source: auto-picked, no answer in 15 min (Q-169, 15:39 UTC).
- Revisit if: the user picks another option.


### D-170 · Page item 13 yes: the prior's bond widths mean sigma_x (option A) (2026-11-27)
- Decision: the calibrated quantum prior's pull is set per molecule, from its own Hessian, so the prior's RMS bond-stretch width equals sigma_x (option A on the decision page); a config key turns it off. Every published row at both levels moves, and reported widths widen.
- Why: the user said yes ("13 14 yes"). Measured in scratch (T-82, variant iw): HF nine base / offsets 11.05 / 7.69 -> 10.43 / 7.31; B3LYP nine 4.58 / 4.10 -> 4.59 / 4.21 (neutral; better on every r_e offsets row); held-out six HF 4.59 / 3.39 -> 4.15 / 3.26, B3LYP 2.71 / 1.96 -> 2.28 / 1.74 (12 of 12 rows better).
- Alternatives considered: B, one factor per level fitted on the nine; C, leave as is.
- Source: stated by user
- Revisit if: the engine form (all connectivity bonds, recomputed with each Hessian) moves the rows materially away from the scratch measurement.
- Built (cd0365f, fa02137): SVD._calibrated_alpha_q = alpha_quantum * mean_b(b^T H+ b) / sigma_x^2; bonds and rows at the Hessian's geometry; optimizer.match_prior_bond_widths. Measured at cd0365f: nine HF 11.05 / 7.69 -> 10.52 / 7.42, B3LYP 4.58 / 4.10 -> 4.55 / 4.13; six HF 4.59 / 3.39 -> 4.19 / 3.28 (9/12 better), B3LYP 2.71 / 1.96 -> 2.41 / 1.82 (12/12); worst |z| 5.9 -> 4.6, 2.2 -> 1.9. Engine form tracks the scratch iw.
- Review (independent check, t85/verify/): one defect (bonds found at the target in internal mode; stretched-start Hessian gave 0.04-3.2x weights), fixed in fa02137. Kept: alpha drift through the rigid projector (pre-existing), silent fallback with no bond.

### D-171 · Page item 14 yes: keep the offsets classes, record and warn (2026-11-27)
- Decision: bond-offset classes stay element pairs; each offsets row records how many bonds its class pooled and their theory-length spread, and the benchmark warns when a bond borrows from members more than 0.08 A different in theory length. No number changes.
- Why: the user said yes. T-82 (t82/n41.py): no split by order or length beats today's classes at both levels.
- Source: stated by user
- Built (agent, d116ce1): bond_offsets.leave_one_out_class_diagnostic, MEMBER_LENGTH_WARN_ANG; flagged when every pooled member is > 0.08 A from the bond. Dry benchmark old vs new: 60 rows, 2360 fields identical. Flags at HF: VF C=C, FA C#C (helped), pyrimidine C-N (hurt); B3LYP also ozone O-O.

### D-172 · Q-170: options 2 and 3 too (2026-11-27)
- Decision: after items 13 and 14, (2) add a config key and CLI flag for exact_curvature_where_flagged (N38) and measure and propose N39 (quantize uncertainty's seeding multistart ranks before a Hessian refresh); (3) measure and propose a fix for N43 (near-linear molecules: symmetry detection and rigid-mode count). N39 costs a Hessian per start, so it is proposed, not implemented.
- Why: the user said "same for both options" in reply to Q-170's options 2 and 3.
- Source: stated by user
- Revisit if: a measurement shows a fix that trades accuracy for time (flag, do not implement).

### D-173 · Next after T-85: N46, say what the prior's weight was matched on (2026-11-27)
- Decision: T-86 = backlog N46: the run report and posterior say which covalent bonds the calibrated weight was matched on (D-170), its factor against the lambda_bar weight, and when it fell back to that formula (no bond at the Hessian's geometry, match off). No number changes.
- Why: Q-171's recommended option; the T-85 check found the fallbacks silent.
- Source: auto-picked, no answer in 15 min (Q-171, 19:15 UTC)
- Revisit if: the user picks items 15 / 16 / 8 or another option.

### D-174 · Next after T-86: N44, measure ranking starts by the fit's own objective (2026-11-27)
- Decision: T-87 = backlog N44, measure and propose only (scratch): rank multistart starts and flag near ties by the fit's own objective at each answer (model energy / joint objective) instead of the last-point quantum energy; compare winners, answers and near-tie flags with today's rule. No default changes (selection rule = D-65, the user's call to change).
- Why: Q-172's recommended option.
- Source: auto-picked, no answer in 15 min (Q-172, 19:37 UTC)
- Revisit if: the user picks items 15 / 16 / 8 or another option.

### D-175 · Next after T-87: N45, the acetaldehyde example's constants (2026-11-27)
- Decision: T-88 = backlog N45: find why the acetaldehyde example config's rotational constants fail the engine's inertial-defect check (read the config, its sources and the check), and propose a data fix; no default changes.
- Why: Q-173's recommended option; the example is where the fit wanders in T-85/T-87.
- Source: auto-picked, no answer in 15 min (Q-173, 20:25 UTC)
- Revisit if: the user picks items 15 / 16 / 17 / 8 or another option.

### D-176 · The rigid acetaldehyde example takes the catalog's principal-axis constants (2026-11-27)
- Decision: configs/example_acetaldehyde.yaml: obs_b0_mhz A 56799.051, B 10162.224, C 9089.087 MHz (JPL catalog 44003, data from Kleiner, Lovas & Godefroid JPCRD 25, 1113 (1996); rho-axis constants diagonalised with Dab -3677.76 as the catalog says); source comment corrected; torsion parameters marked unverified. The LAM example, its test and baseline are untouched.
- Why: Q-174's recommended option. T-88: the old constants match no source read and give inertial defect -0.48 (catalog set -3.03, geometry -3.17); fitted at HF/6-31G they left 74 MHz RMS and a distorted structure, the catalog set 1.1 MHz and a sensible one.
- Source: auto-picked, no answer in 15 min (Q-174, 20:47 UTC)
- Revisit if: the primary paper's Table I (unread: the reprint PDF did not extract) gives different ground-state constants, or the user prefers the E-state effective set (JPL 44005).

### D-177 · Page item 15 yes (option A): uncertainty refreshes every seeding start (2026-11-28)
- Decision: quantize uncertainty's seeding multistart refreshes each start's Hessian at its answer before ranking, as quantize run does (D-146); --no-hessian-refresh skips it as before.
- Why: the user: "Whatever u lean on do it" (item 15: I leaned A). T-87 at HEAD: only the water dimer disagreed (5.8 mA, widths 3.5x); A brings it within 2.3 mA and the others within 0.21 mA, for +36-108% of the seeding time.
- Source: stated by user

### D-178 · Page item 16 yes: one linearity rule (0.01 A) and the Cinf_v relabel (2026-11-28)
- Decision: N43 variant B: a geometry with every atom within 0.01 A of its principal axis has 5 rigid modes everywhere (rigid projector follows rigid_mode_count); detection relabels a finite axial group as Cinf_v / Dinf_h when its Cn (n >= 2) leaves every atom in place.
- Why: the user: "Whatever u lean on do it" (item 16: I leaned yes). T-85 N43 measurement: fluoroacetylene's C1 bends become equal; benchmark molecules unchanged.
- Source: stated by user
- Built c35cc2d; review (independent): the relabel needed every end-swap operation, not inversion alone (V-bent CO2 lost its D3h end swap; fixed 1a9d97e). Harmonic alpha still steps at the threshold, as at the old one.

### D-179 · Page item 17 yes: rank starts by the model energy at each answer (2026-11-28)
- Decision: select_best_result ranks gate-passing starts by energy_at_answer_model when every one has a finite value, else by the last-point energy as before. Supersedes D-65's ranking key.
- Why: the user: "Whatever u lean on do it" (item 17: I leaned yes). T-87: lowest true energy 10/10 vs 6/10, zero cost.
- Source: stated by user
- Built c35cc2d; review (independent): measured on refreshed starts only; unrefreshed the model energy is the worse key, so since 1a9d97e it ranks only when every gated start was refreshed at its answer.
- Item 8 (no lean) stays open.

### D-180 · Next after T-89: the LAM acetaldehyde example from the 1996 Table I (2026-11-28)
- Decision: T-90 = fix configs/example_acetaldehyde_lam.yaml, dev/tests/test_lam_acetaldehyde.py and the LAM benchmark baseline from Kleiner, Lovas & Godefroid 1996 Table I (V3 407.94707, F 7.655853, rho 0.329088 cm-1; A, B, C, Dab cross-checked with JPL 44003), after checking how the LAM pipeline defines its parameters; measure and report what moves.
- Why: Q-176's recommended option; every parameter in the example is wrong (V3 163.4 against 407.9).
- Source: auto-picked, no answer in 15 min (Q-176, 05:11 UTC)
- Revisit if: the LAM pipeline's parameter definitions differ from the paper's RAM ones in a way the example cannot express.

### D-181 · Next after T-90: N37, where Hessian-built corrections are evaluated (2026-11-28)
- Decision: T-91 = backlog N37: measure (scratch) corrections built from the Hessian at (a) the refreshed Hessian's point, as now, (b) the fit's start / first Hessian, held, (c) the stationary theory geometry, on the analytic-water end-to-end config and real HF/6-31G CLI configs; implement only a clear accuracy win at no time cost (stated preference: act on my lean), otherwise propose. Item 8 (the benchmark's own alpha) stays the user's.
- Why: Q-177's recommended option.
- Source: auto-picked, no answer in 15 min (Q-177, 05:35 UTC)

### D-182 · N37 built: Hessian-built corrections at the fit level's own minimum, held (2026-11-28)
- Decision: without a separate correction level, harmonic/anharmonic_from_hessian corrections are built once at the fit level's own stationary point (optimised from the first start; the fit's Hessian reused when the start is already there) and held for the whole run: every start, every refresh pass and quantize uncertainty's builder share one table. A saddle there (negative curvature outside the rigid motions) falls back to the old behaviour with a warning; an answer > 0.1 A RMS from the table's geometry is flagged in the posterior's warnings. Config key rovibrational_corrections.corrections_at_theory_minimum (default true; false restores the per-Hessian rebuild). Supersedes the "re-expand at the current geometry" behaviour (the "direct" scheme) as the default.
- Why: T-91 measurement (agent, scratchpad t91/): through quantize run at HF/6-31G, 3 starts, SO2 bond 2.37 -> 0.70 mA from r_e and its corrected A from 1.8x further from B_e than B0 to 0.69x; formaldehyde C-H -7.49 -> -6.90 mA; water (corrected config) -1.55 -> 0.46 mA; 84-88% less time (water 29 Hessians against 228). A clear accuracy win at lower cost, so built under the stated preference "Whatever u lean on do it".
- Source: assumed (my lean, under the user's standing instruction to act on it)
- Analytic-water end-to-end config: bond 2.99 -> 0.37 mA (no refresh), 0.87 mA with the refresh; A and C targets toward B_e, B's away: this surface's own sum of alpha_B at its minimum is -5366 MHz where real water implies +3449 (a property of the surface). Tests re-pinned to the held behaviour; the multi-pass refresh tests keep the old behaviour through the opt-out.
- Revisit if: a molecule's fit lands far (> 0.1 A) from the level's minimum, as HNCO did at HF/6-31G in the benchmark (0.32 A), where following looked better; or page item 8 settles alpha at another geometry.
- Built 5cb125a. Independent review (t91v/) held criteria 1-3, 6 and 7. The opt-out is bit-identical to 2b41ad2. On pyscf water HF/6-31G (3 starts) it took 5.4 s against 32.3 s and 25 Hessians against 228, with the bond at -0.77 against -2.76 mA.
- Fixes from the review:
  - F1, confirmed: the fallback minimiser stopped on its box without saying so. It now re-centres until it converges, checks |g| at 5e-4 Ha/bohr, and falls back with a warning.
  - F3: the direct-construction saddle branch is now tested.
  - F4: the probe works in multistart_runs/<job>/corrections.
  - F5: a held table that lacks one of the fit's isotopologues is refused.
  - F6: the probe tries the next start after a saddle; the far-answer note also shows on the Gauss-Newton saddle return; the stale constructor comment is fixed.
- Accepted as a change (F2): a separate correction_method level is now also built once for all starts and the uncertainty builder. A refresh no longer repeats passes for it, since its table never followed the Hessian. Old: 3 builds and 2 passes per start. New: 1 build and 1 pass, with targets within 0.22 MHz.

### D-183 · Next after T-91: N48, the README's worked water example (2026-11-28)
- Decision: T-92 = fix configs/example_water_semi_experimental.yaml's H2-18O constants from the published source (JPL 20003: A 825367.80, B 435354.05, C 276951.05 MHz; the example had 833931/411705/272914, B 24 GHz off). The example's forced quantum_prior_sigma_ang 0.005 is kept: its level (wB97X-D4/def2-TZVPP) is uncalibrated, the fallback is the loosest 0.020, and 0.005 sits beside the calibrated B3LYP/cc-pVTZ 0.004. The comment now says it is an estimate, and the stale "split is the default" text is gone. H2-16O and D2O checked against JPL 18003 and 20001 (within 0.2 MHz).
- Why: Q-178's recommended option.
- Source: auto-picked, no answer in 15 min (Q-178, 07:12 UTC)
- Revisit if: wB97X-D4/def2-TZVPP gets calibrated, or the user prefers the fallback width.

### D-184 · Next after T-92: N49, measure the runner's cubic_scheme default (2026-11-28)
- Decision: T-93 = measure quantize run with cubic_scheme cartesian (the runner's default) against normal_mode (the engine's and every benchmark's since fcc2067, 2026-11-09, which left run_generic at cartesian although its comment claims the defaults match). Cases: analytic water, water HF/6-31G (worked example as committed, and with the calibrated width), water on a B3LYP/6-31G(d) stand-in, formaldehyde and SO2 at HF/6-31G, all on the current code (held corrections, D-182). Report geometry against r_e, correction sigmas, chi2 and time; propose, and do not change the default without the user's yes.
- Why: Q-179's recommended option.
- Source: auto-picked, no answer in 15 min (Q-179, 07:32 UTC)

### D-185 · Q-180: item 18 left for the user; next is N51, measured only (2026-11-28)
- Decision: page item 18 (quantize run's cubic_scheme default to normal_mode) stays unapplied until the user says yes; it changes a default. T-94 = N51: for molecules with an equilibrium reference (water, ozone, vinyl fluoride, chlorofluoromethane, formaldehyde, SO2, ketene, thioformaldehyde), build the correction table at the HF/6-31G minimum (B3LYP/6-31G(d) for four) with each cubic scheme, and score z = (delta_computed - (B_e(ref) - B0)) / sigma per constant. This measures whether the stated correction sigmas are honest, separately from any fit. Change nothing.
- Why: Q-180's recommended option; the gate on (a) per D-184.
- Source: auto-picked, no answer in 15 min (Q-180, 07:55 UTC)

### D-186 · N50: the other H2-18O copies keep NIST SRD 117's values, now cited (2026-11-28)
- Decision: configs/Water.yaml, molecule_runners/run_water.py and the test fixture keep 825366.1 / 435331.6 / 276950.5 MHz, which are the NIST Triatomic Spectral Database values (H2O table, ref. 74005: 825366.08(8.7), 435331.59(8.0), 276950.46(8.0)). They now cite it, with JPL 20003's set (B 22.5 MHz higher) named as the alternative. No values changed.
- Why: two published compilations disagree by about 2.8 of NIST's own sigma in B, so no single source settles it. Theory (HF/6-31G, B3LYP/6-31G(d), B3LYP/cc-pVTZ; scratchpad t95/iso_shift.py) puts B0(18O) - B0(16O) at +12 to +20 MHz. That is nearer JPL's +2.4 than NIST's -20.1, but water's effective B depends on each fit's Hamiltonian by tens of MHz, so it is a hint, not proof. No fit is affected at today's correction sigmas (1.5-30 GHz). Q-181's option said to change only what the source settles.
- Source: auto-picked, no answer in 15 min (Q-181, 08:26 UTC); the keep-and-cite outcome is my call under that instruction.
- Revisit if: De Lucia et al. 1972 or a newer H2-18O fit (e.g. Golubiatnikov) is read; the configs' H2-18O sigma 0.2 MHz is also 40x below NIST's stated 8 MHz.

### D-187 · N3 searched again: no new equilibrium references (2026-11-28)
- Decision: nothing is wired in. A 2026-11-28 extended search, one per molecule, found:
  - HNCO: no open r_e^SE with stated uncertainties. The arXiv 1607.03799 lead was HNCS, not HNCO.
  - Formyl fluoride: Margules, Demaison & Boggs 1999 (JPCA 103, 7632), mostly ab initio and paywalled.
  - Fluoroacetylene: 1993 and later CCSD(T)-mixed estimates whose CC and CF disagree by about 10 mA.
  - Fluoroethane and acetyl fluoride: nothing.
- Why: Q-182's recommended option said to wire in only what a primary source states, and to stop and report otherwise.
- Source: auto-picked, no answer in 15 min (Q-182, 08:51 UTC)
- Revisit if: the user can supply Penocchio et al. 2015 (JCTC) or Margules et al. 1999, or a new r_e^SE paper appears.

### D-188 · N47 measured: no build (2026-11-28)
- Decision: no smoothing of harmonic alpha across the 0.01 A linearity threshold. N47 is closed.
- Why: since D-182 the corrections are evaluated at the theory minimum. For HCCF, HCN, OCS, CO2 and HC3N at HF/6-31G, that minimum lands at most 7.3e-5 A off axis from quantize run's jittered starts (sigma 0.03 A; starts up to 0.078 A off axis), about 140x inside the threshold, so the default path never reaches the step. It is still reachable under corrections_at_theory_minimum false, and for a molecule whose true minimum lies 0.01-0.1 A off axis (quasi-linear). There VPT2 is ill-defined for bending this large anyway, so a blend would be a guess, not a fix.
- Measured: scratchpad t97/min_offaxis.py. The step itself, from t89/verify: HCCF alpha_B -4.57 -> -13.72, HCN -91.4 -> -256.8, HC3N +0.97 -> -2.36 MHz; alpha_C is unchanged.
- Source: auto-picked, no answer in 15 min (Q-183, 09:08 UTC); "build only if..." was the option's own condition.
- Revisit if: a quasi-linear molecule (e.g. HCNO, C3O2) joins the benchmark.

### D-189 · N46's remaining part measured: no build (2026-11-28)
- Decision: the rigid projector keeps using the current coordinates. N46 is closed.
- Why: measured with scratchpad t98/drift.py, comparing the current code with a variant that projects the quantum terms at the Hessian's geometry. Analytic water config: final geometry identical to 4.6e-12 A. Formaldehyde HF/6-31G: the answer moves 2.9e-5 A and the final weight 7.5e-5 relative, but the fit needed 2.6x the weight evaluations (72 against 28). That is consistent with the step then projecting J and H at different geometries. The within-Hessian drift does not move answers measurably; the fix costs iterations and has no accuracy evidence. The alpha_q spread across a fit (16% water, 3.4% formaldehyde) comes from the Hessian refreshes, which is intended.
- Source: auto-picked, no answer in 15 min (Q-184, 09:27 UTC); the option's own condition ("only if ... without moving any answer by more than noise") is not met.

### D-190 · The Q-185 "Done for now" is withdrawn; the loop runs until the user ends it (2026-11-28)
- Decision: superseded the Q-185 auto-pick. "Done for now" is never the Recommended option again, and the loop restarted with Q-186.
- Why: the user, after the loop ended at the Q-185 deadline: "Why do you keep stopping the loop what has been implemented". This is the second correction on this point; the first was "stop breaking the loop".
- Source: stated by user


### D-191 · Page item 18 yes: quantize run's cubic_scheme default is normal_mode (2026-11-28)
- Decision: runner/run_generic.py defaults rovibrational_corrections.cubic_scheme to "normal_mode", matching build_correction_table_from_hessian, MolecularOptimizer and every benchmark; "cartesian" stays available. The analytic end-to-end fixture (dev/configs/water_analytic_endtoend.yaml) pins cartesian, because its cubic field has the wrong-sign alpha_B (-5366 against +3449 MHz). Under normal_mode its angle test went 0.061x -> 0.70x theory's error and its bond 0.12x -> 0.39x raw, which measures the toy surface, not the engine. A new test file checks that the three defaults agree and runs the fixture under the default.
- Why: the user said "Go" to Q-186, where item 18's Recommended option was yes. T-93: 4 of 6 cases much better, 2 slightly worse within their widths, 35-45% faster. T-94: normal_mode's sigmas are about right at HF, cartesian's 3-10x too wide.
- Source: stated by user ("Go" to the Recommended options of Q-186)
- Not moved: published benchmark rows, since the benchmark builds its own tables with normal_mode.
- Independent check (t99v/), after aecebb3: every config entry point gets normal_mode, and explicit cartesian reproduces the old default bit for bit; no crash on linear molecules, harmonic-only runs or a free rotor. Fixed after it:
  - A false "[anharmonic] WARNING: cubic_nm" printed on every default run.
  - A log line that announced the Cartesian cubic.
  - cubic_scheme: null meant cartesian, and typos ("normal-mode", "nm") ran cartesian silently. Now null means the default and bad values are a ConfigError.
  - Documented: under normal_mode harmonic_sigma_fraction has no effect with the cubic on, and nonconvergent_policy flags FD error > term or ratio > 20. The README now gives the water trade (0.46/0.11 -> 0.85/0.29, inside the new widths), the 2(3N-6) cost, and that the D-182 figures are cartesian-era.
  - The first new test now also checks the runner default (it passed on the old code). Two end-to-end tests' docstrings say they run the fixture's cartesian, and the two scripts that load the fixture say so too.
  Left (N52): isotopologue order moves alpha 0.2% under normal_mode (the first species supplies the modes); with no masses the 6N cubic is still computed and unused. Several bootstrap and CLI test scenarios (prior share < 0.9, Hessian age > 0.1 mA, ridge narrowing) do not arise under the default.

### D-192 · T-100 measured: quantize run and the benchmark fit with different priors (2026-11-28)
- Finding (agent, scratchpad t100/; all nine HF/6-31G molecules, measured only):
  - Hybrid bond RMS mean: 11.03 mA in the published rows (ba67cfe), 10.52 for the benchmark at HEAD, 8.91 through quantize run.
  - Drift from published to HEAD: D-170 on 8 rows and D-145 on HNCO (+0.26). Switching both off at HEAD reproduces all nine archived rows to <= 0.0008 mA. The README note already gives 10.52.
  - Benchmark against quantize run: the benchmark passes prior_target_coords, a harmonic prior around the theory minimum in Cartesian mode. quantize run uses the real HF surface and has no config key for a target. HNCO: 22.35 against 6.94 mA (N-H +40 against +8.8 mA), but its angle 1.28 against 2.91 deg (N-C-O 4.1 deg off). CH2ClF 13.16 against 13.94. Without HNCO, 9.05 against 9.15.
  - Smaller: the benchmark's multireference x3 correction width (ozone, no engine equivalent) costs ozone 0.35 mA. The per-start Hessian refresh moves up to 0.25 mA. Starts, BOB, solver and iteration knobs, and the held table are inert.
- Decision: put on the decision page as item 19 (which prior the benchmark and quantize run should share). It is the user's call: either direction moves published numbers or the shipped default.
- Source: measured; the choice is gated for the user.

### D-193 · Q-187: page item 19 left for the user; next is the B3LYP repeat of T-100 (2026-11-28)
- Decision: T-101 = the T-100 comparison at B3LYP/6-31G(d), measuring only: the published rows, the benchmark at HEAD, quantize run, a knob-by-knob attribution, and angle means at both levels. It goes to the same agent with the cached B3LYP Hessians. Page item 19 then gets the B3LYP rows and my lean.
- Why: Q-187's recommended option; item 19 is gated.
- Source: auto-picked, no answer in 15 min (Q-187, 21:07 UTC)

### D-194 · T-101 measured: at B3LYP the benchmark and quantize run agree to 0.06 mA; lean on page item 19 (2026-11-28)
- Finding: nine B3LYP/6-31G(d) rows, mean bond RMS 4.580 published, 4.546 benchmark at HEAD, 4.604 quantize run. Ozone +0.38 is the benchmark-only multireference x3 width (it helps at B3LYP and hurts at HF); CH2ClF +0.35 is the prior target (0.18 of it the per-start Hessian refresh). The other seven within 0.08. Published -> HEAD drift is D-170 alone.
- Lean put on page item 19: A (the benchmark measures the real surface quantize run uses) when the table rebuild comes off hold; a README note (C) now; the x3 width stays out of the engine. Neither prior wins at both levels, so the choice is by what the rows should describe.
- Source: measured (agent, scratchpad t100/b3lyp/); the lean is mine (assumption); the choice is gated for the user.

### D-195 · Q-188: N52 next (2026-11-28)
- Decision: T-102 = N52. The normal-mode cubic's reference isotopologue becomes the lightest with masses (order-independent); no cubic is sampled without masses. N52's third part (scenarios tested only under the pinned cartesian fixture) is left, with the reason in current.md.
- Why: the user picked option 2. The rule on masses costs nothing, and every benchmark molecule and shipped config lists the lightest first, so no published number or default moves.
- Source: user (Q-188 answer '2'); the lightest-mass rule is my choice (assumption: no accuracy reason prefers another isotopologue; the error is finite-difference truncation along the reference modes).

### D-196 · Q-189: README note on what the published benchmark rows measure (2026-11-28)
- Decision: T-103 = a README provenance note: the rows come from the benchmark's harness (harmonic bowl around the theory minimum, ozone's x3 multireference width); quantize run's measured means at both levels beside them. No published number changes; page item 19 stays the user's.
- Why: Q-189's recommended option; true under any item-19 option; the user asked for notes instead of the table rebuild.
- Source: auto-picked, no answer in 15 min (Q-189, 23:12 UTC)

### D-197 · T-104: HNCO's angle loss on the real surface is HF's H-N-C error leaking through the data, not a defect (2026-11-28)
- Decision: no code change. The real-surface path does what its inputs say and its reported width covers the miss (0.66 sigma); the bowl's better angle is a Cartesian-linearisation artefact that costs N-H 37 mA. Added to page item 19 as evidence for option A. The misleading summary table is N55.
- Why: measured (t104/), at HF and B3LYP.
- Source: user picked Q-191 option 1 ('Yeah go 1'); the finding is measured.

### D-198 · Q-192: N55, an honest run summary (2026-11-28)
- Decision: T-105 = relabel the start spread, rename the score to Convergence score, a verdict that names what pulled the score down, and a line naming the prior-dominated coordinates. Output text only. The score's sigma (N56) is not changed: it moves the score and changes what an existing test checks, so it goes to the user.
- Source: user ('Go' to Q-192, option 1).

### D-199 · T-106: CH2ClF's error is theory error in directions its six constants cannot see (2026-11-29)
- Finding: the data and corrections are consistent with r_e^SE (chi2 0.06 / 0.23); the joint fit does what its inputs say. HF's C-H error and B3LYP's C-Cl error pass into the answer along the data-invisible directions (C-H length; C-Cl against C-F). At B3LYP the reported widths under-cover C-Cl and C-F (1.7 and 2.1 sigma) because one calibrated sigma_x cannot hold a 5.4 sigma_x class error. No code change. The lever is a per-class correction of the prior (the benchmark's offsets), which quantize run lacks: proposed to the user.
- Source: user picked Q-193 (b) option 1 ('1'); measured (t106/). Whether '1' also answered (a) N56 is asked back; N56 stays gated.

### D-200 · Q-194 (b): prototype bond-class offsets through quantize run and measure (2026-11-29)
- Decision: T-107 = a scratch prototype (no repo change): the real surface tilted per bond so its minimum sits at the benchmark's offset-corrected bond lengths, with the benchmark's per-molecule sigma_x; measured on the nine and the six held-out molecules at both levels. A config key or default goes back to the user (N57). Q-194 (a) N56 stays gated.
- Why the tilt and not the benchmark's bowl: T-104 showed the Cartesian bowl misreads large displacements (HNCO N-H), and quantize run's real-surface prior is the shipped method.
- Source: auto-picked, no answer in 15 min (Q-194, 00:18 UTC); the tilt design is my choice (assumption).

### D-201 · T-107: offsets through quantize run reproduce the benchmark's held-out gain (2026-11-29)
- Finding: as above (six held out HF 4.26 -> 3.36, B3LYP 2.39 -> 1.80; matches the benchmark's 3.28 / 1.82; nothing chosen on the six). Trade flagged: the offsets' narrower width over-states confidence on some benchmark molecules. Put on the decision page as item 20 (A opt-in at the two calibrated levels / B default / C neither); my lean A, B after measuring offsets with the uncorrected width.
- Source: measured (agent, t107/); the lean is mine.

### D-202 · Q-195 (c): measure the offsets tilt with the uncorrected width (2026-11-29)
- Decision: T-108 = T-107's tilt with the default calibrated sigma_x; measure only. (a) N56 and (b) page item 20 stay gated.
- Source: auto-picked, no answer in 15 min (Q-195, 02:46 UTC)

### D-203 · T-108: offsets with today's prior width beat the narrowed width on accuracy and on honesty (2026-11-29)
- Finding: as in current.md T-108. Page item 20 updated: options now all keep today's width; my lean moves from A to B (default at the two calibrated levels, with an off switch; other levels unchanged). Still the user's call.
- Source: measured (agent, t108/); the lean is mine.

### D-204 · Q-196 (c): measure the multireference correction width through quantize run (2026-11-29)
- Decision: T-109, measure only. (a) N56 and (b) page item 20 stay gated.
- Source: auto-picked, no answer in 15 min (Q-196, 03:40 UTC)

### D-205 · T-109: no multireference correction-width rule in the engine (2026-11-29)
- Finding/decision: as in current.md T-109; quantize run keeps no x3. The benchmark's x3 stays a benchmark setting (page item 19 notes it). Not a default change, so no gate.
- Source: measured (agent, t109/).

### D-206 · Q-197 (c): N8(a), measure the distortion model's error per key (2026-11-29)
- Decision: T-110, measure only; any per-key fraction from the nine only, checked on the six; proposals go on the decision page. (a) N56 and (b) page item 20 stay gated.
- Source: auto-picked, no answer in 15 min (Q-197, 04:02 UTC)

### D-207 · T-110: keep the flat 40% distortion model width; diagnose the K-term predictions (2026-11-29)
- Finding/decision: as in current.md T-110. No per-key fractions (one calibration molecule, contradicted by the held-out one). New backlog N58 for the K-term discrepancy.
- Source: measured (agent, t110/).

### D-208 · Q-198 (c): diagnose and fix N58 (2026-11-29)
- Decision: the K-term defect was confirmed (missing 2 tau_abab in Watson's tau'), so it is fixed with a failing test first; distortion rows are opt-in, so no default or published number moves. (a) N56 and (b) page item 20 stay gated.
- Source: auto-picked, no answer in 15 min (Q-198, 04:29 UTC); the fix follows the measured cause.

### D-209 · Q-199 (c): measure distortion rows on thiophene after N58 (2026-11-29)
- Decision: T-112, measure only (thiophene is held out; nothing chosen from it). (a) N56 and (b) page item 20 stay gated.
- Source: auto-picked, no answer in 15 min (Q-199, 05:19 UTC)

### D-210 · T-112: distortion rows do not help a heavy molecule's geometry as built (2026-11-29)
- Finding: inert under the 0.01 MHz floor; without it, small moves along a fixed-Hessian derivative that has the wrong sign for DJK on thiophene. No default change (rows stay opt-in, the floor stays: lifting it alone would let the rows pull the wrong way). README says so; unknown observed keys are now named in the warning (N60). The real fix, a derivative that follows the force field, is N59.
- Source: measured (agent, t112/); thiophene is held out and nothing was chosen from it.

### D-211 · Q-200 (c): prototype and measure a force-field-following distortion derivative (2026-11-29)
- Decision: T-113, measure only (scratch hooks; thiophene held out). (a) N56 and (b) page item 20 stay gated.
- Source: auto-picked, no answer in 15 min (Q-200, 07:28 UTC)

### D-212 · Q-201: resume T-113 when the usage limit resets (2026-12-01)
- Decision: a check-in at 2026-12-04 17:10 UTC resumes the T-113 agent; nothing else runs meanwhile. N56 and page item 20 stay gated.
- Source: auto-picked, no answer in 15 min (Q-201, 23:19 UTC)


### D-213 · Q-202 (2): grow the held-out validation set (2026-12-01)
- Decision: find molecules with published r_e^SE structures, stated uncertainties and ground-state constants for enough isotopologues, not already in the nine or the six; check sources and transcription as dev/validation_molecules/ does; none enters a calibration pool. Ranked by how general the evidence is. Offsets (page item 20) and N56 stay gated.
- Source: auto-picked, no answer in 15 min (Q-202, 23:42 UTC)

### D-214 · T-114 outcome: four held-out molecules added (2026-12-02)
- Decision: thiazole (24-isotopologue CCSD(T)-corrected column, Esselman 2021), trans-formic acid (Piccardo 2015 Table 4 literature r_e^SE), aziridine (same table; 15N-D kept but not scored: its A0 exceeds N-D's) and s-trans-acrolein (Piccardo's own CCSD(T)-corrected r_e^SE) wired into dev/validation_references.py, never pooled. Labels the source left ambiguous (aziridine CDc/CDt and CD2, acrolein D5-D8) settled from the source's own corrected constants. README: a note with the four benchmark rows and the ten-molecule quantize run means; the table rebuild stays on hold. Page item 20 updated with the out-of-sample result (v37-38); the lean (B) unchanged.
- Why: D-213's brief; the four add O-H, single C-O, N-H, single C-N and sp3 C-C, which the six lacked.
- Source: assumed within D-213 (the user's auto-picked brief); column and scoring choices are mine and stated in each module's docstring.
- Result: quantize run mean bond RMS over ten held out, base -> offsets (today's width): HF 5.48 -> 3.47 mA, B3LYP 2.97 -> 2.02; the four new alone HF 7.30 -> 3.92 (4 of 4 better), B3LYP 3.85 -> 2.63 (3 of 4; thiazole worse, N61). No fit over two widths with offsets (HF base: thiophene 2.6).

### D-215 · Q-203 (1): N41, bond-order-aware offsets, measure only (2026-12-02)
- Decision: measure offset rules that respect bond order or theory length (T-82's rules plus 'skip a class offset when no pool member is within the D-171 tolerance' and an order-with-fallback rule) on the nine + ten held out, both levels; prior first (cached theory geometries), then quantize run with offsets at today's width (page item 20's recommended form) for molecules whose offsets change. A rule is chosen on the nine and only checked on the ten. Adopting any rule changes the offsets rows: gated.
- Source: auto-picked, no answer in 15 min (Q-203, 05:23 UTC)


### D-216 · T-115 outcome: no change to the offsets classes (2026-12-02)
- Decision: keep element-pair bond classes. No bond-order or length rule passes the brief (better on the nine at both levels, not worse on the ten). The one rule run through quantize run at today's width, 'skip' (no class offset for a bond with no pool member within 0.08 A), is worse at HF: nine 4.26 -> 5.12 mA, ten 3.47 -> 4.00; at B3LYP it ties on the nine (4.274 -> 4.271) and ten 2.02 -> 1.97 (pyrimidine not finished). Order and length rules were worse than today's on the HF nine at prior level (T-82, T-115 N1) and were not run further.
- Why: in the form we would ship, the borrowed C-N offset helps the HF held-out molecules that the narrow-width benchmark rows showed it hurting (aziridine 3.93 -> 1.91, skip 2.81). N41's harm is a narrow-width / prior-level effect.
- Source: assumed within D-215 (measure only; nothing adopted, nothing to gate).

### D-217 · Q-204 (1): N61, a C-S calibration reference for the offsets pool, measure only (2026-12-02)
- Decision: find molecules outside the held-out set with a C-S bond and a published equilibrium structure (r_e^SE or diatomic/triatomic r_e), add them to the offsets pool at HF/6-31G and B3LYP/6-31G(d), and measure the held-out molecules whose offsets change (thiophene, thiazole, thioformaldehyde) through quantize run at today's width. Adoption changes the offsets rows and page item 20's numbers: gated.
- Source: auto-picked, no answer in 15 min (Q-204, 07:46 UTC)

### D-218 · T-116 outcome: propose C-S calibration references for the offsets pool (page item 21, gated) (2026-12-02)
- Decision: propose, not adopt, six calibration-only C-S references for the offsets pool: Penocchio et al. 2016 (Can. J. Chem. 94, 1065) r_e^SE with B2PLYP/VTZ corrections, uncertainties as 1-sigma (paper's 95% / 1.96): thiirane, thioketene, 1,3,4-, 1,2,3-, 1,2,4-thiadiazole, isothiocyanic acid (left out at HF by the existing conformer check). Each names its C-S bonds only, so only the three sulfur molecules' x_c move. Builder kept in patches/t116_csref.py. Through quantize run at today's width (tiltbw2) the brief's test passes at both levels: sulfur three HF 7.315 -> 7.228, B3LYP 3.258 -> 2.678 mA; ten held out HF 3.473 -> 3.447, B3LYP 2.017 -> 1.843; fits over two widths 0 -> 0.
- Price: thioformaldehyde gets worse at both levels (HF 0.71 -> 1.58, B3LYP 0.97 -> 1.79; the C-S class mixes single and double bonds and over-corrects its C=S, whose own error is the pool's smallest, and the fit moves the error into C-H); HF six 3.173 -> 3.302; the HF gain is small (thiophene 11.59 -> 11.49, thiazole 9.65 -> 8.62) where B3LYP's is large (thiophene 3.44 -> 2.06, thiazole 5.37 -> 4.18). Angles: ten HF 0.317 -> 0.320, B3LYP 0.190 -> 0.194 deg. Same quantum work per fit; one-time theory minima for six small molecules per level (cached).
- Not measured: the benchmark's narrow-width offsets rows (adoption changes them); a separate C=S class (it would be chosen after seeing a held-out molecule, so it needs out-of-sample C=S references first, N62).
- Source: assumed within D-217 (measure only). Adoption is the user's (page item 21); never auto-picked.

### D-219 · Q-205 (1): tilt angles too, measure only (2026-12-02)
- Decision: prototype a tilt whose minimum sits at x_c in angles as well as bonds (today's tilt pins bonds only, so angles relax on the tilted surface), and measure the ten held-out molecules through quantize run at today's width at both levels, against today's offsets pool (the C-S references stay gated, item 21). Adoption would change page item 20's numbers: gated.
- Source: auto-picked, no answer in 15 min (Q-205, 11:22 UTC)

### D-220 · T-117 outcome: no change (angle-pinned tilt not proposed) (2026-12-02)
- Decision: keep today's bond-only tilt for page item 20. Pinning angles at the planar offset-corrected geometry is worse at HF on the ten held out (bond 3.473 -> 3.600 mA, angle 0.317 -> 0.351 deg, |z|>2 0 -> 1) and slightly better at B3LYP (2.017 -> 1.981 mA, 0.190 -> 0.188 deg); the brief needs neither mean worse at either level.
- Why: the bond-only tilt's angle response is the theory's own bond-angle coupling, and at HF it brings the prior's angles closer to the reference (pooled 2.03 -> 1.88 deg).
- Also measured: the planar corrected geometry (N63's fix) changes item 20's quantize run results by <= 0.26 mA per molecule (ten: HF +0.023, B3LYP -0.020 mA). The benchmark's offsets rows at the puckered geometry stay unmeasured (N63, open).
- Source: assumed within D-219 (measure only; nothing adopted, nothing to gate).

### D-221 · Q-206 (1): N63, measure the benchmark's offsets rows with the flat corrected geometry, measure only (2026-12-02)
- Decision: re-run the benchmark's offsets rows for pyrimidine, thiophene and thiazole at HF/6-31G and B3LYP/6-31G(d) with offset_corrected_geometry patched in scratch to hold bonded dihedrals (rings flat), against the same rows at HEAD. The fix to shipped code changes published rows, so it stays gated.
- Source: auto-picked, no answer in 15 min (Q-206, 14:18 UTC)

### D-222 · T-118 outcome: propose keeping the offset-corrected geometry in the theory's point group (page item 22, gated) (2026-12-02)
- Decision: propose, not adopt, solving offset_corrected_geometry's objective only over displacements in the theory minimum's own point group (scratch t118/symgeom.py, patches/t118_symgeom.py). The benchmark's offsets answers for pyrimidine, thiophene and thiazole are puckered today (0.04-0.19 A out of plane; negative inertial defects against the observed small positive ones), because the correction lowers the prior's symmetry and the fitter takes its point group from the prior. Measured through the benchmark at HEAD, offsets rows, three rings: averaged bond RMS HF 8.710 -> 8.849 mA, B3LYP 3.349 -> 3.264; angles HF 0.726 -> 0.723, B3LYP 0.160 both; answers planar; aligned RMSD to the reference HF 61.8/28.4/19.2 -> 8.9/11.2/9.8, B3LYP 16.5/19.8/16.6 -> 1.7/3.9/5.6 mA. Other molecules: bonds unchanged; shape unchanged except exact symmetry restored (HF fluoroethane 1.01, B3LYP H2O2 0.49 mA RMSD at most).
- Price, stated: HF's averaged bond mean for the three rings +0.14 mA (a score that cannot see the pucker); the shipped test test_correction_keeps_symmetry_equivalent_bonds_equal fails (its 0.4 fraction bound was measured on puckered output; flat rings take 0.24-0.27 of the offset on two bonds by ring closure), so the build re-derives that bound and adds a symmetry check; every offsets-enabled row of the three rings (and, by <= 1 mA, fluoroethane and acetyl fluoride) changes.
- Source: assumed within D-221 (measure only). Adoption is the user's (page item 22); never auto-picked.

### D-223 · Q-207 (1): N64, a shape column in the benchmark's rows (2026-12-02)
- Decision: add to every benchmark row the hybrid answer's aligned Cartesian RMSD to the reference (and to r_e where the molecule has one) and its point group against the theory minimum's, with a printed warning when the answer's group is lower. Report only: no fit, default or existing number changes; new fields appear on rows as they are re-run.
- Source: auto-picked, no answer in 15 min (Q-207, 20:03 UTC)

### D-224 · T-119 outcome: benchmark rows record each structure's shape (2026-12-02)
- Decision: built and committed (820d59d, e4fd8eb). Every benchmark row carries 'shape' (prior, ME, hybrid: aligned RMSD to the reference and to r_e, point group at 0.005 A) beside the theory minimum's group; a hybrid answer lacking one of its operations prints [SYMMETRY LOWERED]. Report only: no fit, default or score changed (checked on 130 stubbed rows and on real cached rows). Archived rows gain the field when re-run.
- Source: within D-223 (auto-picked); a record, not a default or published-number change, so not gated.

### D-225 · Q-208 (1): grow the held-out set again, measure only (2026-12-02)
- Decision: add another batch of held-out molecules (published r_e^SE, never pooled), transcribed, independently re-read, wired into dev/validation_references.py, then measured through quantize run (base and today's offsets tilt) at both levels.
- Source: auto-picked, no answer in 15 min (Q-208, 20:39 UTC)

### D-226 · T-120 outcome: pyridine and maleic anhydride join the held-out set (2026-12-03)
- Decision: added (6ec0296, f308cbc). Of eight candidates checked against the bar (r_e^SE <= 0.5 mA at 1-sigma on every bond, constants with sigmas, semirigid, <= 11 atoms), two passed: pyridine (Zdanovskaia et al. 2025; 27 of 32 species scored, the authors' zero-weighted five not) and maleic anhydride (Vogt et al. 2011 via Piccardo et al. 2015 Table 4, level unstated, read at 1-sigma as for formic acid). Both transcribed with provenance files and independently re-read (0 wrong numbers). The heavy-atom isotope-shift tests' line moved 0.15 -> 0.075 percentage points (pyridine's ortho/meta 13C sit 0.088 apart; the right-site check gets stricter).
- Measured (quantize run, today's width): HF twelve 5.190 -> 3.541 mA with today's offsets (two new 3.761 -> 3.879: pyridine helped, maleic anhydride hurt by bond-order mixing), B3LYP twelve 2.894 -> 1.870 (two new 2.503 -> 1.138). Page item 20 updated; the lean holds out of sample.
- Second tier, not added: glycolaldehyde (O-H r_e^SE differs 2.5 mA between methods), 1H-1,2,3-triazole (constants only in an AIP supplement the session cannot fetch), pyridazine (only a non-recommended subset passes). Backlog N65.
- Source: within D-225 (auto-picked); a data addition with new tests, not a default or published-number change.

### D-227 · Q-209 (1): N41(a), offsets classes split by bond order, measured on the twelve, measure only (2026-12-03)
- Decision: measure T-115's 'orderfb' rule through quantize run at today's width on the twelve held out at both levels: a bond takes the mean offset of the pool's bonds of the same element pair AND bond order; where the pool has none of that order, today's element-pair class mean. Orders by hand from T-115's table (Kekule for rings; aromatic 1.5), extended now, before any result, to pyridine (every ring bond 1.5, as pyrimidine) and maleic anhydride (C1=C2 2, C3=O7 2, others 1). The strict 'order' rule (no offset without a same-order member) is not run: it drops every aromatic correction, the 'skip' effect T-115 measured as worse at HF.
- Source: auto-picked, no answer in 15 min (Q-209, 04:42 UTC)

### D-228 · T-121 outcome: offsets classes stay element pairs (no change) (2026-12-03)
- Decision: keep element-pair classes. Splitting by bond order ('orderfb': same element pair and order, else today's class) lowers the twelve held out's mean bond error at HF (3.541 -> 3.138 mA through quantize run at today's width) but raises it at B3LYP (1.870 -> 1.934); the brief needs neither level worse.
- Why: the pool has one C=C bond (vinyl fluoride), so the double-bond offset is a single molecule's error, and at B3LYP its sign is opposite to the class mean. A rule like this needs each order class populated first (backlog N66).
- Source: assumed within D-227 (measure only; nothing to gate).

### D-229 · Q-210 (1): N66, populate the one-member order classes with calibration-only references, then re-measure the order rule, measure only (2026-12-03)
- Decision: ethylene (C=C) and ethane (single C-C) as calibration-only references contributing ONLY their carbon-carbon bond (as T-116's C-S references did), if a published r_e passes the bar; then three arms through quantize run at today's width on the twelve: A today's pool + element-pair classes (existing), B new pool + element-pair classes, C new pool + order rule. Which classes to populate was chosen after seeing T-121's result; stated as such.
- Source: auto-picked, no answer in 15 min (Q-210, 05:44 UTC)

### D-230 · T-122 outcome: no C=C or C-C calibration reference passes the bar; the order rule is not re-tested (2026-12-03)
- Decision: stop at the source check. Ethylene's best r_e (Craig et al. 2006, 1.3305(10), a range not a sigma) misses the 0.5 mA bar and the open B3LYP-corrected value (Piccardo 2015, 1.3317(1)) disagrees with it by 1.2 mA; ethane has nothing better than 1.522(2). Element-pair classes stay (D-228).
- Source: within D-229 (measure only; nothing built).

### D-231 · Q-211 (1): N66 continued, C=C / single C-C references from Piccardo 2015's CCse set, measure only (2026-12-03)
- Decision: source-check the CCse set's C=C and C-C bonds (allene, cis-CHF=CHCl, cyclobutene, trans-glyoxal, diacetylene) against the bar with the CCSD(T)-corrected r_e^SE; if any pass, add them as calibration-only references (C-C bonds only) and re-test the order rule (arms A/B/C) through quantize run. Criteria fixed before reading the values; the classes to populate were chosen after T-121's result (stated).
- Source: auto-picked, no answer in 15 min (Q-211, 06:15 UTC)

### D-232 · T-123 outcome: offsets by bond order with five C=C / C-C references, proposed as page item 23 (2026-12-03)
- Decision: propose (the user's call, gated; not built). Five calibration-only references from Piccardo et al. 2015 Table 1 (CCSD(T)-corrected r_e^SE, 0.1-0.4 mA as printed, level unstated): allene, cis-CHF=CHCl, cyclobutene, trans-glyoxal, diacetylene, each adding only its C-C bonds (class 4 -> 11 members). Through quantize run at today's width on the twelve held out: arm C (new pool + order rule) HF 3.541 -> 3.281 mA, B3LYP 1.870 -> 1.783; angles not worse; |z|>2 0 -> 0. Arm B (new pool, element-pair classes) worse at both levels (3.863, 1.898). Brief's pre-fixed test (C not worse than A at either level) passed.
- Why gated: it changes the offsets (item 20's numbers, the benchmark's offsets rows) and needs an automatic bond-order step that quantize run does not have (the length rule in internal_prior_library disagrees with the hand table). Independent check passed (offsets recomputed, no held-out key in the pool, fresh-cache rerun bit-identical); it found thiophene C3-C4 at 1.5 inside a Kekule ring (set 2026-11-26): as single, twelve HF 3.287, B3LYP 1.808, still better than A (sensitivity only; the verdict keeps the pre-registered table).
- Source: within D-231 (auto-picked); the proposal is the user's call.

### D-233 · Q-212 (1): N67, an automatic bond-order step, prototype and measure only (2026-12-03)
- Decision: prototype bond orders from geometry alone (connectivity by covalent radii, then the average over all Kekule structures with standard valences, extended valences or charge separation only where none exists), and test whether it reproduces the hand ORDER table on every named bond of every pool, calibration and held-out molecule. Before running it, fix the table to one convention: Kekule bonds where a ring has one Kekule structure (thiophene C3-C4 and thiazole N3-C4 become 1), 1.5 where it has two (pyridine, pyrimidine), and assign the C-S references' orders by chemistry (they had none). No default, pool or score changes; no quantize run.
- Source: auto-picked, no answer in 15 min (Q-212, 09:26 UTC)

### D-234 · T-124 outcome: an automatic bond-order step reproduces the hand table; page item 23 updated (2026-12-03)
- Decision: prototype only (patches/t124_auto_order.py; no repository code changed). Connectivity at 1.25 x summed covalent radii (bonded ratios <= 1.108, non-bonded >= 1.320 on the set), then each bond's order = its mean over all Kekule structures (standard valences; extended S, then one charge pair, only where none exists), rounded to 0.5. Against the hand table fixed first to one convention (D-233): 102 of 102 named bonds on all 35 pool, calibration, C-S, C-C and held-out molecules, from the reference geometry and from both levels' theory minima. Fourteen out-of-set molecules with orders written before the run (benzene, naphthalene, toluene, furan, pyrrole, butadiene, p-benzoquinone, acetonitrile, CO2, CO, N2O, nitromethane, DMSO, SO3): 14 of 14. Median 0.13 ms per molecule. Not covered: charged or open-shell molecules, elements beyond H C N O F S Cl, very large conjugated systems; Python's half-to-even rounding would send a Pauling 1.25 to 1.0.
- Item 23's option A now reads: build the step from the prototype with tests on the 49 molecules, add the five references and the order rule; molecules the step cannot handle keep today's element-pair offset. Lean still A, weakly (page v48). No independent review of the prototype yet: due with the build.
- Source: within D-233 (auto-picked; measure only).

### D-235 · Q-213 (1): page items 21 + 23 together on the twelve, measure only (2026-12-03)
- Decision: arm D = today's pool + the six C-S references (item 21) + the five C-C references, with the order rule on every class using the fixed table (t124/order_table.py, which gives the C-S references their orders); through quantize run tiltbw2 at today's width on the twelve held out, both levels. Compare with A (today), item 21 alone (T-116's sulfur runs, others = A) and item 23 alone (T-123 arm C with the fixed table: thiophene from the C3-C4 = 1 run). Only molecules whose x_c differs from item 23 alone are run. Note before any run: under the order rule the C=S class has one member at HF (thioketene; HNCS is left out by the conformer check) and two at B3LYP, so thioformaldehyde's result measures those molecules (L-40).
- Source: auto-picked, no answer in 15 min (Q-213, 09:47 UTC)

### D-236 · T-125 outcome: items 21 + 23 together beat either alone; both cards updated (2026-12-03)
- Decision: report (both items stay the user's; page v49). Twelve held out, quantize run tiltbw2 at today's width, mean bond RMS: HF A 3.541 / 21 alone 3.519 / 23 alone (fixed table) 3.286 / both 3.128 (-11.7%); B3LYP 1.870 / 1.725 / 1.808 / 1.552 (-17.0%). Angles HF 0.338 -> 0.328, B3LYP 0.175 -> 0.165; |z|>2 0 at both levels. More than additive (HF gains 0.022 + 0.255 alone, 0.413 together; B3LYP 0.145 + 0.062, 0.318): the order rule splits C-S into single (HF +86.1, B3LYP +25.6 mA) and double (+51.5 thioketene only at HF; +12.9 B3LYP), so the rings' single C-S get a larger offset and thioformaldehyde's C=S a smaller one (HF 1.58 -> 1.24, B3LYP 1.79 -> 1.44; today 0.71, 0.97). B3LYP thiophene 1.35 (today 3.44).
- Checks: D's x_c equals item 23 alone's on the nine molecules without C-S; merged theory cache identical on the 22 common keys; the C-S order means reproduce from T-116's independently checked per-molecule offsets by arithmetic. No new independent review (pieces already reviewed in T-116 and T-123); item 21 alone's sulfur runs are T-116's (same harness; today's code reproduces archived rows bit for bit per T-123's check).
- Source: within D-235 (auto-picked; measure only).

### D-237 · Q-214 (1): item 22's symmetric x_c with items 21 + 23, measure only (2026-12-03)
- Decision: arm DS = arm D (T-125) with x_c solved inside the theory minimum's point group (t118 symgeom route, per-bond offsets unchanged); quantize run tiltbw2 at today's width on the twelve held out, both levels. Rerun molecules whose x_c moves by more than 0.1 mA from D's; the others keep D's value (their shift reported). Compare with D and A.
- Source: auto-picked, no answer in 15 min (Q-214, 10:41 UTC)

### D-238 · T-126 outcome: in quantize run the symmetric correction is slightly worse; item 22 scoped to the benchmark (2026-12-03)
- Decision: report; item 22's option A now reads 'adopt in the benchmark only; quantize run keeps today's correction' (page v50; still the user's call). With items 21 + 23 on the twelve held out (quantize run tiltbw2, today's width): mean bond HF 3.128 -> 3.230, B3LYP 1.552 -> 1.597 with the symmetric x_c; angles HF 0.328 both, B3LYP 0.165 -> 0.166; |z|>2 HF 0 -> 1 (thiophene, at 2.0). Five rings HF 5.725 -> 5.970, B3LYP 1.700 -> 1.809; thiophene carries it (HF 9.91 -> 11.49, B3LYP 1.35 -> 2.00); pyridine, pyrimidine, maleic gain slightly.
- Why: quantize run takes symmetry from the theory minimum, so its answers are flat with either x_c (out of plane < 0.0005 A in both arms, all five rings); the symmetric solve only changes bond targets (ring closure absorbs part of the offsets, up to 5.8 mA on HF thiophene). The puckering defect (N63) therefore affects the benchmark, whose fitter takes symmetry from x_c. Not measured: the benchmark fitter given the theory's symmetry instead (backlog N69).
- Source: within D-237 (auto-picked; measure only).

### D-239 · Q-215 (1): N68, aromatic C-C calibration references, source check then measure only (2026-12-03)
- Decision: source-check calibration-only references for the aromatic (1.5) C-C class. Criteria fixed before reading values: not one of the twelve held out or the pool; the molecule has C-C bonds the T-124 automatic step calls 1.5 (a ring with two or more Kekule structures); r_e^SE of those bonds from CCSD(T)-level vibrational corrections (or two correction levels within 0.5 mA), stated uncertainty <= 0.5 mA as printed (level noted); openly readable. Each contributes only its aromatic C-C bonds. If any pass: re-measure items 21 + 23 (arm D) on the molecules whose x_c moves, both levels.
- Source: auto-picked, no answer in 15 min (Q-215, 12:18 UTC)

### D-240 · T-127 outcome: pyridazine as an aromatic C-C reference helps B3LYP, hurts HF; not proposed (2026-12-03)
- Decision: no change to item 23's proposal; measured variant noted on its card (page v51). Pyridazine (Owen et al. 2021, CCSD(T)/cc-pCVTZ r_e^SE, C-C 0.38 / 0.48 mA at 1 sigma) passes D-239's source criteria; benzene fails (1.0 mA, MP4 corrections). Added to items 21 + 23 (arm DA), twelve held out, quantize run tiltbw2: HF 3.128 -> 3.257 (pyridine 3.30 -> 4.30, pyrimidine 5.47 -> 6.02), B3LYP 1.552 -> 1.449 (0.53, 0.67; angles 0.165 -> 0.157); |z|>2 0 throughout. Applying T-123's test (not worse at either level; D-239 named no rule, so the earlier one is used, stated here): fails at HF.
- Why: the 1.5 class holds one molecule, so its offset is pyridazine's own error: HF -1.0 mA (pyridine and pyrimidine need about +7 at HF), B3LYP +6.8 (matching them). L-40 again.
- Source: within D-239 (auto-picked; measure only).

### D-241 · Q-216 (1): N69, item 22's other route on the benchmark, measure only (2026-12-03)
- Decision: keep offset_corrected_geometry as shipped and give the benchmark's offsets fitter the theory minimum's symmetry (as quantize run takes it); measure the ring molecules' benchmark offsets rows at both levels against today's rows and T-118's symmetric-correction rows (bond score and shape). No default change.
- Source: auto-picked, no answer in 15 min (Q-216, 13:42 UTC)

### D-242 · T-128 outcome: the theory-symmetry route is worse than item 22's symmetric correction on the benchmark; item 22 unchanged (2026-12-03)
- Decision: report (page v52, item 22 row 'Another route (measured)'); item 22's option A stays (benchmark only, symmetric correction). Benchmark offsets rows, three rings (pyrimidine, thiophene, thiazole), mean bond / angle / answer RMSD to ref: HF head 8.710 / 0.726 / 36.5, sym 8.849 / 0.723 / 10.0, thsym 9.464 / 0.738 / 10.4; B3LYP 3.349 / 0.160 / 17.7, 3.264 / 0.160 / 3.7, 3.414 / 0.166 / 4.0. Both sym and thsym answers flat (oop < 0.0005 A).
- Note: the two paths disagree. In quantize run (tilted surface, T-126) a puckered target with theory symmetry beat the symmetric correction; in the benchmark (harmonic prior centred on the target) it loses. Each path keeps what measured better (L-42).
- Source: within D-241 (auto-picked; measure only).

### D-243 · Q-217 (1): N68 continued, web source check for more aromatic C-C references, measure only (2026-12-03)
- Decision: search the open literature for calibration-only aromatic C-C references under D-239's criteria (outside the twelve held out and the pool; ring C-C bonds the T-124 step calls 1.5; r_e^SE with CCSD(T)-level corrections or two correction levels within 0.5 mA; <= 0.5 mA at 1 sigma, stated 2-sigma or 95% converted, unstated level as printed; openly readable). If at least one passes, the aromatic class gets two or more molecules with pyridazine; then re-measure items 21 + 23 (+ the aromatic references) on pyridine and pyrimidine, both levels, with T-123's test (not worse at either level).
- Source: auto-picked, no answer in 15 min (Q-217, 14:12 UTC)

### D-244 · T-129 outcome: benzene passes; two aromatic C-C references still lose at HF; the cause is the aromatic C-N fallback (2026-12-03)
- Decision: no proposal (page v53, item 23 rows). Benzene (Esselman et al. 2023 JACS, CCSD(T)/cc-pCVTZ r_e^SE, C-C 1.39134(2) at 2 sigma) passes; substituted benzenes, pyrazine, triazines, naphthalene do not (DFT corrections, theory-only structures or closed). Arm DA2 (D + pyridazine + benzene): aromatic C-C offset HF -1.70, B3LYP +6.39 mA. HF pyridine 3.30 -> 4.18, pyrimidine 5.47 -> 5.95 (twelve 3.128 -> 3.241): fails T-123's test at HF. B3LYP runs were killed by a container restart (14:59 UTC, 32 min in) and not rerun: HF already decides it (B3LYP offsets within 0.4 mA of T-127's measured arm).
- Why HF loses: the aromatic C-C offset now matches the rings' HF C-C errors (-0.9 to -4.2 mA); the aromatic C-N bonds fall back to the whole C-N class (HF -23.48 mA) against actual errors of -1.0 to -3.4: about 20 mA over-corrected, in today's offsets too. At B3LYP the class mean (+4.37) matches. Pyridazine's N2-C3 passes the bar (0.40 mA at 1 sigma); using it is chosen after seeing this (backlog N70).
- Source: within D-243 (auto-picked; measure only).

### D-245 · Q-218 (1): N70, pyridazine's ring C-N as an aromatic C-N reference, measure only (2026-12-03)
- Decision: add pyridazine's N2-C3 (Owen 2021 Table 3 full data set, 1.33093(79) at 2 sigma -> 0.40 mA) as a named bond of the calibration-only pyridazine entry, order 1.5, alongside the aromatic C-C references (pyridazine, benzene); arm DA3 = DA2 + it. Chosen after seeing T-129's HF result (stated). Measure items 21 + 23 + aromatic references on every held-out molecule whose x_c moves (pyridine, pyrimidine; aziridine and thiazole if the C-N fallback moves them), both levels, T-123's test.
- Source: auto-picked, no answer in 15 min (Q-218, 15:16 UTC)

### D-246 · T-130 outcome: aromatic references (pyridazine C-C + C-N, benzene C-C) help both levels; offered as item 23 option A2, lean stays A (chosen on held-out data) (2026-12-03)
- Decision: page v55: item 23 options A (five C-C references + order rule + automatic bond orders), A2 (A + the aromatic references), B neither; lean A, weakly. Arm DA3 (items 21 + 23 + aromatic refs), twelve held out, quantize run tiltbw2: HF 3.128 -> 2.921 (today 3.541, -17.5%), B3LYP 1.552 -> 1.482 (today 1.870, -20.7%); angles down; |z|>2 0. Pyridine HF 3.30 -> 1.79, pyrimidine 5.47 -> 4.69; aziridine worse at both levels (HF 2.25 -> 2.48), thiazole B3LYP 4.03 -> 4.06. Independent check: all six items pass (offsets recomputed, root copy differs only in pyridazine's offsets, x_c of the other eight identical to D, HF aziridine from an empty cache bit-identical, means recomputed).
- Why A2 is not the lean: the C-N fix was found by comparing the corrections with pyridine's and pyrimidine's own (held-out) theory errors, and it is the third aromatic variant scored on the twelve. The user's rule 'no tuning on the validation set' makes A2's numbers a development result, not validation; it needs aromatic molecules outside the twelve to confirm (backlog N71). I first wrote 'lean A2' on the page (v54) and corrected it within minutes (v55).
- Source: within D-245 (auto-picked; measure only).

### D-247 · Q-219 (1): N71, source check for new held-out aromatic molecules, measure only (2026-12-03)
- Decision: look for six-membered aromatic molecules outside the twelve held out and outside A2's references (pyridazine, benzene) with an r_e^SE inside the bar on every bond (CCSD(T)-level corrections) and open isotopologue rotational constants with sigmas. Start from T-129's two searches (which already failed every other aromatic r_e^SE on method, uncertainty or access), plus a few targeted searches for 2021-2026 papers they may have missed. Source check only.
- Source: auto-picked, no answer in 15 min (Q-219, 16:29 UTC)

### D-248 · T-131 outcome: no new held-out aromatic molecule exists to confirm A2 (2026-12-03)
- Decision: N71 stays open; nothing to add. Six-membered aromatics with a CCSD(T)-corrected r_e^SE (McMahon/Woods/Stanton series): benzene (2023, A2 reference), pyridine (2025, held out), pyrimidine (held out), pyridazine (2021, A2 reference). Two targeted searches (2022-2025) found no benzonitrile, halobenzene or pyrazine r_e^SE; T-129's searches had failed every other aromatic on method, uncertainty or access. 1H-1,2,4-triazole (2022, 26 isotopologues) is a five-membered ring with one Kekule structure, outside the 1.5 class. The nearest test: swap benzene from reference to held out (its isotopologue constants are in Esselman 2023), which tests only A2's C-C part.
- Source: within D-247 (auto-picked; source check only).

### D-249 · Q-220 (1): benzene as a held-out molecule for a partial out-of-sample test of A2, measure only (2026-12-03)
- Decision: check feasibility first (open isotopologue constants with sigmas in Esselman 2023 or its sources); if feasible, transcribe benzene as a held-out entry (re-read independently), drop it from A2's references, and score A vs A2-without-benzene on it at both levels.
- Source: auto-picked, no answer in 15 min (Q-220, 16:46 UTC)

### D-250 · T-132 outcome: benzene out of sample: offsets (item 20) confirmed tenfold; item 23 slightly worse than today; A2 fails (2026-12-04)
- Decision: report (page v58): item 20 gains an out-of-sample row; item 23's lean becomes 'no lean' (mixed evidence: twelve held out +5-7% / +12-17% with item 21; benzene slightly worse); A2 marked 'would drop'. Benzene held out (Esselman 2023 Table 3 refit constants, seven C2v species; transcribed, independently re-read, no wrong number), quantize run tiltbw2 at today's width, bond RMS mA: HF none 3.454, today 0.325, A+21 0.856, A2m 1.614; B3LYP 2.971, 0.270, 0.302, 0.746. Pre-registered test (A2m no worse than today and A at both levels): fails at both. C-C right in every offsets arm (|err| <= 0.36 mA); the differences sit in C-H (corrected identically in all three arms).
- Cost note: the B3LYP runs took ~9 h of wall time (cold cache duplicated across four parallel runs for 2 h; a container restart at 00:01 cost a further ~4 h of the warm-up, recovered from the disk cache).
- Source: within D-249 (auto-picked; measure only).

### D-251 · Q-221 (1): add benzene to the repository's held-out set, data + tests (2026-12-04)
- Decision: wire the re-read benzene entry (patches/t132_benzene.py: Esselman 2023, Table 3 refit constants for the seven C2v deuterated species; r_e^SE Table 2) into dev/validation_molecules/ and dev/validation_references.py with tests, as T-120 did for pyridine and maleic anhydride. A data addition: no default, fit or score of existing molecules changes. Independent review before commit.
- Source: auto-picked, no answer in 15 min (Q-221, 02:31 UTC)

### D-252 · T-133 outcome: benzene is the thirteenth held-out molecule (2026-12-04)
- Decision: done (c64539b + review fix). dev/validation_molecules/benzene.py (+ provenance), wired into dev/validation_references.py (VALIDATION_SET, 1-sigma 0.05 mA), tests, README note (quantize run: RHF 3.45 -> 0.32 mA with offsets, B3LYP 2.97 -> 0.27; measured in T-132 before the addition). Full suite 2066 passed, 20 skipped at c64539b; validation tests 94 passed, 1 skipped after the fix.
- Review (independent agent): five of six criteria pass (only the five intended files; every number matches the PDF; loader right; no other behaviour changes; README numbers supported). One defect: the new placement test read the 'd_atoms' annotation, never the scored 'subs'; three subs-only mutants passed. Fixed: the test takes D positions from the species' own masses and asserts they equal d_atoms (all three mutants now fail); the heavy-atom shift test now skips benzene instead of passing with zero checks. Noted: any scored=validation benchmark run now also optimises benzene's theory minimum into output/theory_geometries_<tag>.json, as for pyridine and maleic anhydride.
- Source: within D-251 (auto-picked; data addition).

### D-253 · Q-222 (1): benchmark base rows for pyridine, maleic anhydride and benzene, measure only (2026-12-04)
- Decision: run scripts/accuracy_upgrades_benchmark.py configs=base scored=validation for the three newest held-out molecules at both levels in scratch roots (theory cache = the repository's 22 keys + the three, from t130/root; shared Hessian cache), so the held-out table's base column is complete. Offsets rows wait on page item 22. Nothing in output/ is written.
- Source: auto-picked, no answer in 15 min (Q-222, 03:06 UTC)

### D-254 · T-134 outcome: base benchmark rows for the newest three held out (2026-12-04)
- Decision: done, measure only (README note; committed tables unchanged). scripts/accuracy_upgrades_benchmark.py configs=base scored=validation in scratch roots (t134/roots), 24-58 s per row with the warm Hessian cache. Bond RMS vs r_e^SE, mA, theory / ME / hybrid: RHF pyridine 7.01 / 4.71 / 3.03, maleic anhydride 6.18 / 5.88 / 4.39, benzene 5.82 / 1.40 / 3.42; B3LYP 6.00 / 1.89 / 1.79, 6.86 / 1.72 / 3.32, 5.84 / 2.14 / 2.99. Hybrid within 0.07 mA of the quantize run base values. Thirteen-molecule base means: RHF hybrid 5.08 (ME 7.64, theory 23.85), B3LYP 3.06 (3.54, 9.88). ME beats the hybrid on 3 of the 6 new rows (benzene both levels, maleic B3LYP), against 2/10 RHF and 3/10 B3LYP committed; held-out data, so an observation only (L-43), not a tuning target.
- Vintage: two HF rows stamped d71a7fd, four 78434f3; the commits between change only current.md.
- Source: within D-253 (auto-picked; measure only).

### D-255 · Q-223 (1): N59 step 1 = finish T-113 now, measure only (2026-12-04)
- Decision: option 1 is T-113's job (paused 2026-11-29 on the usage limit, check-in at 17:10 UTC). Its runs had finished before the pause (t113/summary113.txt): the derivative check and V2F/V2Fmin fits of thiophene (held out) and water, at both levels. What remains: the diagnostic refpred113.py (do the level's own Hessians reproduce the observed constants at the reference geometry?), the write-up, records, README note. No calibration molecule carries distortion constants (benchmark docstring), so the 'calibration first' step of the option has nothing to run on. Measure only; no default change (cd_weight stays 0).
- Source: auto-picked, no answer in 15 min (Q-223, 03:28 UTC)

### D-256 · T-113 outcome: the force-field-following distortion derivative is right but does not help; N59 closed, not adopted (2026-12-04)
- Decision: no code change; README distortion paragraph extended; N59 done (not adopted); N72 (shared-scale idea) added as a possibility. Derivative check (brute = recomputed Hessians, central differences, three geometries): full matches brute mostly within 15% on the larger components; held often has the wrong sign. Fits, bond RMS vs reference (mA), no rows / held (V2) / full (V2F) / full with the minimum's cubic (V2Fmin): thiophene B3LYP 2.975 / 2.850 / 3.717 / 3.597; HF 14.524 / 14.415 / 19.258 / 17.936; water HF 0.493 / 0.365 / 0.267 / 0.259; analytic water 1.282 / 1.251 / 1.236 / 1.235; detuned 1.511 / 1.507 / 1.518 / 1.518. Mechanism (refpred113, parent): at the reference geometry the level's own Hessian gives DJK -15.6% (B3LYP) / -32.5% (HF) thiophene, -43.3% water HF; the full-derivative answers move DJK toward the observed value (-10.6%, -10.9%) by moving the geometry away from the reference. No calibration molecule carries distortion constants, so nothing else could be measured. Thiophene is held out: this result only stops an adoption, it chooses nothing (L-43).
- Cleanup: the 17:10 UTC T-113 check-in (trig_01Gp8yNVniwxqwfdu9HjcQQA) deleted; its agent is no longer needed.
- Source: within D-255 (auto-picked; measure only).

### D-257 · Q-224 (1): N72 ratio diagnostic, measure only (2026-12-04)
- Decision: thiophene (held out), both levels, cached Hessians at the level minimum, the r_e^SE reference and T-112's V0 answer: predict DJ and DJK (S reduction) for every isotopologue with an observed, not-held-fixed value (Orr 2021 Table II); per constant, divide out a shared scale (measurement-weighted mean of ln pred/obs) and compare the ratio residuals' chi2 (measurement sigma only) at the reference against the minimum. Pre-registered reading: ratios carry geometry information only if chi2 at the reference is well below chi2 at the minimum at both levels. Diagnostic only; nothing chosen from thiophene (L-43).
- Source: auto-picked, no answer in 15 min (Q-224, 03:47 UTC)

### D-258 · T-135 outcome: isotopologue ratios of distortion constants do not inform the geometry; N72 closed (2026-12-04)
- Decision: no code change; README distortion paragraph extended; N72 done (negative). Thiophene, 24 species (DJ), 16 (DJK), cached Hessians, 2 min. Shared scale removed; ratio spread RMS (DJ / DJK): RHF minimum 0.46% / 7.10%, reference 0.22% / 4.58%, V0 answer (14.5 mA from the reference) 0.22% / 1.21%; B3LYP minimum 0.20% / 2.35%, reference 0.20% / 3.92%, V0 0.21% / 3.04%. Change from minimum to reference: DJK 11.4% (RHF), 5.5% (B3LYP); DJ 0.38%, 0.12%. Measurement sigmas (median 0.01% DJ, 0.06% DJK) are negligible: chi2 at the reference is 10^3-10^5 per row, so the floor is the harmonic model's isotopologue-dependent error. Pre-registered test (chi2 at the reference well below the minimum at both levels): fails (B3LYP DJK spread rises at the reference; RHF ratios fit best at a geometry 14.5 mA away). With T-113, both routes for distortion data into the geometry are closed at these levels.
- Source: within D-257 (auto-picked; measure only).

### D-259 · Q-225 (1): why ME beats the hybrid on calibration rows, measure only (2026-12-04)
- Decision: step 1, fresh base rows for the nine calibration molecules at both levels at HEAD in scratch (t136; the committed rows are ba67cfe / 4614cd0, before ME's T-79 fix), with ME and hybrid answers captured. Only the four molecules with an r_e (water, ozone, vinyl fluoride, chlorofluoromethane) can rank a 1-2 mA gap; the r_s references (+-5 mA) cannot (README). Step 2 (if a gap survives on the r_e four): find the mechanism -- the two fits share targets, prior centre and width, and differ in prior shape (ME: independent equal-width predicates per named bond and angle; hybrid: Hessian-shaped Cartesian prior) and the hybrid's chi-square rescale. Held-out data only to confirm afterwards (L-43). No default change.
- Source: auto-picked, no answer in 15 min (Q-225, 04:06 UTC)

### D-260 · T-136 outcome: no general mechanism makes ME better; nothing to fix (2026-12-04)
- Decision: README note only; no code or default change. Calibration base rows rerun at HEAD (t136; 16 of 18, B3LYP fluoroethane and acetyl fluoride still running, both r_s references). Against r_e (water, ozone, vinyl fluoride, chlorofluoromethane x 2 levels): ME ahead on 2/8 (RHF water 0.17 vs 0.59, RHF ozone 2.88 vs 3.15), hybrid on 6/8; means RHF 9.26 vs 6.17 mA, B3LYP 4.78 vs 2.97. The earlier 4/9 and 3/9 counts were stale rows (ba67cfe / 4614cd0) against mostly r_s references.
- Mechanism (ablations, t136/logs): same corrected targets and weights (benzene 21/21 rows identical); chi2 rescale changes nothing (HY = HY_norescale everywhere). Fully determined molecules: ME and hybrid meet as the prior widens (water, ozone at 10x; vinyl fluoride HF and ozone HF at 100x: 0.577 / 0.591, 2.704 / 2.761); at the default width which is ahead flips with level (water, ozone). Underdetermined chlorofluoromethane (RHF): hybrid 10.55 vs ME 23.29; at 10x still 8.87 vs 15.68 (the prior shape sets the open directions). Held-out confirmation (benzene both levels, maleic B3LYP): the two do NOT meet at 100x (benzene RHF 2.31 vs 0.57); the hybrid stops on its plateau test after 11 iterations (conv_freq 0.01 and 400 iterations change nothing; a restart stays put) at a point its own objective improves on by data chi2 0.11 (log p -0.058 vs -0.002, structural prior 0, energy term ~3e-5); at the default width its answer is the best point on the line to ME's (proxy log p -0.349 vs -0.600; with the exact energy ME's point is higher by 0.11).
- Side observations: vinyl fluoride RHF data-only (prior x100) lands 0.58 mA from r_e^SE against 10.39 at the default width -- the prior's pull on a well-determined molecule (page items 13 / 20 territory, the user's). The plateau stop at very weak priors is a minor optimizer issue at non-default widths (N73).
- Source: within D-259 (auto-picked; measure only).

### D-261 · Q-226 (1): N73 quick check, do default-width hybrid answers sit at their own objective's best point? measure only (2026-12-04)
- Decision: t137/n73.py, nine calibration molecules x 2 levels: rerun the base hybrid, evaluate its own log p (proxy energy) along the lines to ME's answer and to the data-only answer (ME at prior x100), t in -0.1..1.0. Reading fixed beforehand: a default fit is affected if some t > 0 raises log p by more than 0.01 (a data chi-square of 0.02) and moves the bonds by more than 0.1 mA RMS.
- Source: auto-picked, no answer in 15 min (Q-226, 04:52 UTC)

### D-262 · T-137 outcome: the plateau stop leaves a measurable gain on 1 of 18 default-width calibration rows; N73 stays open at P3 (2026-12-04)
- Decision: README sentence corrected; no code or default change. Own log p (proxy) along aligned lines from each default-width hybrid answer to ME's answer and to the data-only answer (ME x100), t in -0.1..1: 17/18 calibration rows at their own optimum (largest gain 0.0008; HF acetyl fluoride 0.0004); HF fluoroethane gains 0.011 at t = 0.1 toward data-only (data chi2 0.022; bond RMS vs its effective reference 9.34 -> 8.58 mA), over the pre-set line (0.01 and 0.1 mA). Held-out confirmations: B3LYP benzene and maleic at optimum; HF benzene gains 0.0035 / 0.0042 at t = 0.1 (bond 3.42 -> 3.22 / 3.14). Every fit ends on the plateau test (11 iterations; HF HNCO 14).
- Correction: T-136's 'at the default width its answer is the best point on the line' came from unaligned lines (the proxy energy is not rotation-invariant; ME's answer comes back rotated); with alignment the best point is at t = 0.1. The 100x claim stands (endpoint data chi2 is rotation-invariant; the energy term there is ~5e-5). T-136 also finished all 18 rows (B3LYP acetyl fluoride 5.96 / 8.16, fluoroethane 6.66 / 6.58 vs effective references); r_e counts unchanged.
- Fixing the stop would move published rows (HF fluoroethane by ~0.8 mA), so it is the user's call; benefit small, inside the fit's stated noise.
- Source: within D-261 (auto-picked; measure only).

### D-263 · Q-227 (1) and T-138 outcome: N54 fixed, the normal-mode cubic's cost line counts 3N-5 for a linear geometry (2026-12-04)
- Decision: done. MolecularOptimizer._normal_mode_cubic_hessians: 2 x (3N - rigid_mode_count) along the cubic's reference isotopologue (the build's own rule); the progress line uses it. Found while building the test: that line prints only where the table is built at the fit's own Hessian (corrections_at_theory_minimum=False, or the D-182 fallback); the default correction-level path prints no cubic count. New dev/tests/test_normal_mode_cubic_cost_line.py (HCCF 14, water 6, HNCO 12, the count equals the build's Hessian calls on water, the printed line); a 3N-6 mutant fails the linear test. Full suite 2069 passed, 21 skipped. Message only: no number moves.
- Source: auto-picked, no answer in 15 min (Q-227, 05:13 UTC)

### D-264 · Q-228 (1): N73 prototype, measure only (2026-12-04)
- Decision: instead of a new stop rule first, measure how far each default-width hybrid answer is from its own objective's optimum: t139/polish.py polishes the answer (L-BFGS-B on the fit's log p, proxy energy, over the fit's symmetric rigid-free directions) and reports the log p gain, the bond shift and the accuracy change. 18 calibration rows first; the 13 held out x 2 as confirmation only (L-43). A stop rule that reaches these optima would move published rows: the user's call.
- First row: HF fluoroethane gains 0.065 in log p (data chi2 0.60 -> 0.36), bonds move 0.9 mA RMS (max 1.6), 9.34 -> 8.69 mA vs its effective reference; L-BFGS-B reported no convergence at 95 iterations, so the gain is a lower bound.
- Source: auto-picked, no answer in 15 min (Q-228, 05:37 UTC)

### D-265 · T-139 outcome: finishing each fit at its own optimum helps slightly; page item 24 (gated) (2026-12-04)
- Decision: page v59 adds item 24 (A build a final QM-free polish or a stricter stop, re-measure benchmark and quantize run before publishing; B leave). My lean A, as a correctness fix. No code change.
- Measured (t139/polish.py: L-BFGS-B then Powell on the fit's own log p, proxy energy, symmetric rigid-free directions): calibration 18 rows, 1 over the pre-set line (HF fluoroethane, gain 0.065, bonds 0.9 mA RMS / 1.6 max, 9.34 -> 8.71 vs its effective reference); mean bond RMS 7.011 -> 6.972, 5 better, 1 worse (+0.010). Held out (confirmation, 22 of 26; the four B3LYP rows acrolein, pyrimidine, thiophene, thiazole cut by the 2 h limit and rerunning): 3 over the line (HF benzene -0.62, HF aziridine -0.33, B3LYP aziridine gain 0.35 / -0.37); mean 4.005 -> 3.921, 13 better, 2 worse (HF thioformaldehyde +0.052, HF maleic +0.002). Cost: no QM; calibration rows took 2-40 s in all (slow held-out rows were correction-table cache misses, not the polish).
- Caught on the way: the first polish run used L-BFGS-B alone, which failed at iteration 0-1 on several rows (finite-difference gradient noise) and read as 'no gain'; a Powell pass after it confirmed which rows are truly at their optimum (vinyl fluoride: 1e-12).
- Source: within D-264 (auto-picked; measure only; adoption gated).

### D-266 · Q-229 (1): measure page item 24 through quantize run, measure only (2026-12-04)
- Decision: t140/h_P (copy of t132/h_A; theory cache t130/root; shared Hessian cache) with a 'basepol' mode: polish_patch.py wraps MolecularOptimizer.refresh_hessian_at_answer so each start's answer is polished (own log p, proxy energy, symmetric rigid-free directions; L-BFGS-B then Powell) after the refresh, before the posterior. Thirteen held out x {base, basepol}, HF then B3LYP, one job at a time. First pair: HF formaldehyde 0.577 -> 0.524 mA (10 s each). Item 24 stays gated.
- Source: auto-picked, no answer in 15 min (Q-229, 07:57 UTC)
- Addendum (08:25 UTC): the four B3LYP held-out rows finished (acrolein 0, pyrimidine -0.057, thiophene -0.011, thiazole 0 mA). All 26 held out: mean 3.907 -> 3.833, 15 better, 2 worse, 3 over the line. Page v60 updated (20 better, 3 worse overall).

### D-267 · T-140 outcome: item 24 through quantize run changes almost nothing and interacts with start selection; lean flips to B (2026-12-04)
- Decision: page v61 (item 24 lean B; 'Through quantize run' and 'A side effect' rows). No code change. Thirteen held out, today's defaults (3 starts, refresh), base vs basepol (polish after each start's refresh): HF mean 5.057 -> 5.053 mA (4 better, 4 worse: aziridine +0.118, thioformaldehyde +0.054), B3LYP 2.900 -> 2.876 (5 better, 1 worse +0.001). The polish changed the reported start on HF benzene and B3LYP benzene and pyridine (1 -> 3, 1 -> 3, 1 -> 2); those starts carried less imposed symmetry (polish over 30 / 21 directions against 2 for start 1), so the reported ring has unequal C-C (B3LYP benzene -0.46 / -0.63 / -0.42 mA against -0.35 each) and widths 8-12x wider (0.77 -> 6.0 mA). A build would need symmetric polishing on every start and a selection rule consistent with it; the gain does not justify that now.
- Side observation: in quantize run the three starts of a symmetric molecule can fit under different imposed point groups (benzene: D6h on start 1, lower on 2 and 3); the base run reports start 1, but a small change in the selection inputs reports a lower-symmetry answer with much wider widths (N74).
- Source: within D-266 (auto-picked; measure only).

### D-268 · Q-230 (1): N74 diagnostic, measure only (2026-12-04)
- Decision: find why quantize run's starts fit under different point groups and how often the default reports a lower-symmetry start; no code change.
- Found so far (t141/sym.py, replicated starts + existing outputs): run_generic jitters starts 2-3 by N(0, 0.03 A) per coordinate (atom 0 anchored) and symmetry 'auto' detects each start's group from its own geometry at DETECT_TOL 0.05 A, so jittered starts often lose symmetry: 28 of 44 runs (13 held out at HEAD + 9 calibration at 2026-11-29 code, both levels). 5 of 44 default runs reported a lower-symmetry start: HF fluoroacetylene (Cs for Cinf_v), HF chlorofluoromethane (C1 for Cs, old code), B3LYP ketene (Cs for C2v), maleic anhydride (C1 for C2v), thiazole (C1 for Cs). Bonds match the symmetric start's to <= 0.004 mA; widths can inflate where the lost elements matter: benzene B3LYP median sd 1.85 -> 6.49 mA, HF 4.39 -> 17.0, pyridine B3LYP 3.52 -> 6.14 (T-140 base vs basepol, which reported different starts); ketene B3LYP unchanged (2.998 vs 2.993). Running: one-start (symmetric) runs for the 5 cases to measure their widths.
- Source: auto-picked, no answer in 15 min (Q-230, 13:56 UTC)

### D-269 · T-141 outcome: jittered starts lose symmetry; 5 of 44 default runs report one, 2 with wider widths; page item 25 (gated) (2026-12-04)
- Decision: page v62 adds item 25 (A detect the group once from the unjittered start and impose it on every start, jitter within it; B leave). My lean A. No code change.
- Measured: one-start ('sym1') reruns of the five lower-symmetry reports, median bond width default -> symmetric: B3LYP maleic anhydride 6.73 -> 4.10 mA, HF chlorofluoromethane 16.93 -> 13.90; HF fluoroacetylene, B3LYP ketene, B3LYP thiazole unchanged; bonds equal to <= 0.004 mA; max |err|/sd with symmetric widths <= 1.81. T-140's benzene/pyridine show 1.7-3.9x when a lower-symmetry start is picked. Cause: run_generic jitter N(0, 0.03 A) per coordinate vs symmetry DETECT_TOL_ANG 0.05 A, detection per start.
- Source: within D-268 (auto-picked; measure only).

### D-270 · Q-231 (1) and T-142 outcome: N40(b) measured immaterial; dropping near-linear angle rows would harm (2026-12-04)
- Decision: no code change; N40(b) closed as measured. Spectral-only Cartesian fits, internal prior on, B0 data, three starts each (theory minimum + two 0.02 A jitters), symmetry None with the prior as is (V1) vs without angle rows above 175 deg (V2), and symmetry auto (V3): fluoroacetylene max |bond V1 - V2| 0 / 0.039 / 0.058 mA, ketene (held out, check) 0.112 / 0.067 / 0.217 mA -- against these fits' own start-to-start spread of tens of mA. Isocyanic acid's N-C-O (175.8 deg, a real bend) loses information when its row is dropped: answers move 15.6-18.8 mA and the fits hit max_iter. So the one-sided Wilson-B row at an exactly linear angle does not move answers measurably, and the 'drop > 175 deg' remedy is harmful; a linear-bend pair would be the only safe remedy and is not worth building on this evidence. The fallback-rows part was already fixed (rows from each label's own atoms at the current geometry). N40(c), opt-in dihedrals through a linear angle, stays open (opt-in only).
- Source: auto-picked, no answer in 15 min (Q-231, 14:53 UTC)

### D-271 · Q-232 (1): prototype page item 25, measure only (2026-12-04)
- Decision: t140/h_P 'symall' mode (symall_patch.py): symmetry 'auto' detects the group from the unjittered start (theory minimum) for every start, and each jittered start is projected onto that group's symmetric subspace before its fit. Runs: the nine held out whose jittered starts lost symmetry, at HF; B3LYP ketene and aziridine only (symmetrised starts are new geometries, so their Hessians miss the cache: HF ketene 24 misses, 95 s against 26 s; at B3LYP that is hours per ring molecule). Compare widths, bonds and quantum calls with T-140's base rows. Item 25 stays gated.
- First run: HF ketene, every start C2v, bond 3.1207 mA (base 3.121).
- Source: auto-picked, no answer in 15 min (Q-232, 15:11 UTC)

### D-272 · T-143 outcome: item 25's prototype gives the symmetric widths with three starts and no extra quantum work (2026-12-04)
- Decision: page v63 (item 25 'Prototype (option A)' and 'Cost' rows). No code change; item 25 stays gated, lean A. HF chlorofluoromethane median width 16.93 -> 13.89 mA (one-start symmetric 13.90), bonds unchanged; HF fluoroacetylene and B3LYP ketene widths unchanged (ketene bond 4.450 -> 4.442); HF ketene, aziridine, acrolein, maleic anhydride (already symmetric reports) identical within 0.003 mA. Quantum calls equal in every pair (21/21, 25/25, 25/25, 43/43, 49/49); the slowness was cold cache for the symmetrised start geometries. Not run: B3LYP maleic anhydride and thiazole (hours each with an empty cache), HF ring molecules after maleic (moved to jobs/skipped).
- Source: within D-271 (auto-picked; measure only).

### D-273 · Page item 20 option B: bond-class offsets in quantize run, default at the two calibrated levels (2026-12-17)
- Decision: build item 20 as measured in T-107/T-108/T-120 (tilt of the real surface to the offset-corrected bond lengths, tau refined on the real surface, today's prior width, corrections on the real surface), on by default where a per-level table exists (HF/6-31G, B3LYP/6-31G(d)), config key bond_offsets: auto | true | false. The table is generated from the benchmark's own pool by a script and pinned by a test.
- Why: the largest measured accuracy gain available to the shipped engine (twelve held out HF 5.19 -> 3.54 mA, B3LYP 2.89 -> 1.87; benzene out of sample tenfold) with widths that stay honest (fits over two widths HF 1 -> 0) and the same quantum work per fit.
- Alternatives considered: A (opt-in only), C (neither); item 21 (C-S references) and 23 (order classes) are follow-ups on the same machinery.
- Source: stated by user (2026-12-17: 'implement the highest impact thing for the engine itself, aiming to improve accuracy and uncertainty'), with the standing 2026-11-28 'do what I lean on'; the choice of item 20 and option B is my lean.
- Revisit if: the end-to-end measurement through the built code does not reproduce the prototype's gain, or widths over-cover/under-cover.

### D-274 · T-144 outcome: bond-class offsets ship in quantize run, on by default at HF/6-31G and B3LYP/6-31G(d) (2026-12-17)
- Decision: built and kept (d7818e8, 2e71cc1, 401c06b, 70bd885, a36a2f3). bond_offsets: auto (default) | true | false; auto applies where the level has a table and the held corrections are on at the theory minimum (harmonic_from_hessian: true, no separate correction level), otherwise runs untilted and says why; true is refused at config time in those cases. Targets from the frame-aligned symmetrised minimum; tau restricted to symmetric tilts; a non-converged tilt is not applied (HF ammonia). Measured through quantize run (three starts, today's width), mean bond error off -> on: twelve held out HF 5.190 -> 3.570 mA (9 better, 2 worse: maleic anhydride 4.417 -> 5.548, thioformaldehyde 0.311 -> 0.707; SO2 no class), angles 0.414 -> 0.339 deg, |z| > 2 1 -> 0; benzene HF 3.454 -> 0.324; B3LYP six 2.691 -> 1.287 (|z| > 2 0 -> 0). Median widths unchanged; time +1-3%. Off mean of thirteen 5.057 reproduces T-140's base exactly. Six HF rows rerun on the final code reproduced bit for bit. Full suite 2089 passed, 21 skipped. B3LYP benzene still running at wrap-up (cold correction table, hours).
- Why: D-273's revisit test passed: the built code reproduces the prototype (HF 3.57 vs 3.54; the 0.03 is maleic anhydride, 5.55 vs 5.20, unexplained and not from the symmetry changes).
- Alternatives considered: the review fixes changed the design (symmetric tilts, refusal of non-converged tilts, frame alignment); running offsets without held corrections (extra optimisation + Hessian per run) left as N76, an efficiency trade for the user.
- Source: within D-273 (stated by user 2026-12-17; item and option my lean).
- Revisit if: B3LYP benzene does not reproduce the prototype (2.97 -> 0.27), or N75's width measurement shows the tilt's curvature term moves widths materially.
- Update 2026-12-17: B3LYP benzene finished (about 10 h each, four other runs sharing the CPUs): 2.971 -> 0.270 mA, max|z| 1.43 -> 0.47, median width 1.85 -> 1.84 mA, time +1.4%. Reproduces the prototype; that revisit condition is cleared.

### D-275 · Q-233 (1): page item 21, the six C-S references in the offsets pool (2026-12-17)
- Decision: build item 21 option A: Penocchio et al. 2016's six C-S molecules (thiirane, thioketene, 1,3,4-, 1,2,3-, 1,2,4-thiadiazole, isothiocyanic acid) join CALIBRATION_ONLY, each contributing its C-S bond(s) only; regenerate both level tables; tests; independent check; re-measure the three sulfur molecules through quantize run at both levels (others' targets unchanged by construction, checked). The benchmark's offsets configuration takes them too (its validation sulfur rows change; the nine have no C-S).
- Why: my lean on page item 21 (T-116: B3LYP sulfur three 3.26 -> 2.68 mA, ten 2.02 -> 1.84; HF small gain); it removes the shipped offsets' known loss on sulfur rings at B3LYP.
- Alternatives considered: 2 item 25 (per-start symmetry), 3 N75 (tilt curvature on widths); item 23 (order classes) has no lean.
- Source: auto-picked, no answer in 15 min (Q-233, 07:15 UTC), under the user's standing 'whatever u lean on do it'.
- Revisit if: the measurement through the built engine does not reproduce T-116 (sulfur three B3LYP gain), or thioformaldehyde's loss grows beyond T-116's (HF 0.71 -> 1.58, B3LYP 0.97 -> 1.79).

### D-276 · T-145 outcome: the six C-S references join the offsets pool (2026-12-17)
- Decision: built and kept (3eda755, 6cff18b, a598e6e, 00b3a47; README 095c25a, this commit). Penocchio et al. 2016's thiirane, thioketene, 1,3,4-, 1,2,3-, 1,2,4-thiadiazole and isothiocyanic acid are CALIBRATION_ONLY references (CALIBRATION_CS), each adding only its C-S bond(s). Tables: C-S +79.19 mA from five at HF/6-31G (HNCS's HF minimum is linear, RMSD 0.240 A, so the conformer guard drops it), +21.37 from six at B3LYP/6-31G(d); every other class bit-identical. Measured through quantize run (T-144 harness), bond mA off / offsets without C-S / with: HF thioformaldehyde 0.311/0.707/1.576, thiazole 16.321/9.642/8.608, thiophene 14.524/11.466/9.951 (sulfur three 7.272 -> 6.712; twelve 3.570 -> 3.430, angles 0.339 -> 0.334); B3LYP thioformaldehyde 1.850/0.965/1.794, thiazole 3.756/5.369/4.180, thiophene 2.975/3.473/1.960 (three 3.269 -> 2.645, T-116 3.26 -> 2.68; the eight measured at B3LYP 2.071 -> 1.837, off 2.859). No fit over two widths at either level (largest HF 1.73, B3LYP 1.39); median widths unchanged (B3LYP three 3.988 -> 3.992 mA). Run times not compared: five runs shared four CPUs (L-50). Independent verifier PASS (paper re-read from PMC5595238). Full suite 2128 passed, 21 skipped.
- Why: D-275's success test passed: B3LYP sulfur mean falls as T-116 measured (thiazole reproduces it exactly, 5.37 -> 4.18); HF mean not worse (falls); no width overrun.
- Alternatives considered: none at build time (option A of page item 21). The price is thioformaldehyde at both levels (HF +0.87, B3LYP +0.83 mA), from one class holding single and double C-S; item 23's order rule would split it.
- Source: within D-275 (auto-picked, Q-233, under the user's standing 'whatever u lean on do it').
- Revisit if: item 23 is decided (C-S would split by order); or HF thiophene's gain over the prototype (9.95 vs 11.49, prototype code lost) matters to a decision -- it is untraced.

### D-277 · Q-234 (1): page item 25 option A, every start in the theory minimum's point group (2026-12-17)
- Decision: build item 25 option A: quantize run (run_generic's starts, so config runs too) detects the point group once from the unjittered start and projects each jittered start onto it before its fit; symmetry null unchanged; start 1 untouched. Tests on every reference molecule over several seeds; measure HF thirteen held out (after arm; before = T-144/T-145 outputs) and the B3LYP rows whose starts lose symmetry; independent check; README, page item 25, records.
- Why: my lean A on page item 25 (D-269, D-272): widths that do not depend on which start wins (CH2ClF HF 16.93 -> 13.89 mA in the prototype), bonds unchanged, the same quantum calls.
- Alternatives considered: 2 N75 (tilt curvature on widths), 3 item 23 (no lean).
- Source: auto-picked, no answer in 15 min (Q-234, 17:31 UTC), under the user's standing 'whatever u lean on do it'.
- Revisit if: any held-out bond error moves by more than convergence noise (0.01 mA) without a width explanation, or a symmetrised start detects a different group than start 1.

### D-278 · Q-235 (1): the single-isotopologue water test checks the score's rank part (2026-12-17)
- Decision: test_run_reports_low_confidence_for_a_single_isotopologue asserts internal_dof 3, constrained_rank 2, rank_fraction < 1 instead of score < 60; the docstring records why the score rose (58.5 -> 65.0: energy_stability 0.0 -> 1.0, the reported start no longer begins off-symmetric after D-277; other parts unchanged).
- Why: the score has no part for how many directions the data fix, and 'score < 60' rested on two artifacts (N56's sigma ratio and the off-symmetric start's energy spike); the rank part is what the test's name claims.
- Alternatives considered: 2 keep < 60 failing until N56 is decided; 3 raise the bound to 70 (a looser check).
- Source: auto-picked, no answer in 15 min (Q-235, 17:56 UTC).
- Revisit if: N56 is decided (the score's data part may then make a score bound meaningful again).


### D-279 · T-146 outcome: start 1's point group on every start, once start 1 is shown to lead to a minimum in it (2026-12-17)
- Decision: run_multistart (and run_from_config) project the nudged starts onto start 1's point group (_shared_start_symmetry) after the held corrections' probe, only when the probe reached its minimum from start 1, that point is a minimum (saddle check now recorded at a separate correction level too, from the Hessian already computed) and it lies in start 1's group (aligned, <= 0.01 A). Otherwise, or with no probe, the nudged starts are fitted as built and the summary's start_symmetry says why. The dihedral choice runs on the starts fitted.
- Why: D-277's first build (411b97b) projected in build_run_inputs and lost the saddle escape (D-182): a first start on or near a symmetric saddle held every start to the saddle's group (two independent reviews: planar NH3, NH3 0.02 A off planar, a separate correction level). Without a probe nothing says start 1 is a minimum, so default configs without Hessian corrections keep the nudged starts (narrower than D-277's wording, chosen for safety). Measured at HF/6-31G from theory minima, 13 held out: bond mean 3.191 -> 3.196 mA, angles 0.308 -> 0.310 deg, widths unchanged (7.195), max|z| 1.73 -> 1.73; 10 rows unchanged to 0.001 mA; benzene +0.123 (a different converged D6h start selected, inside the starts' new 0.19 mA spread; before, starts 2-3 sat 2.0 mA away and were flagged near-tied), pyridine -0.041, aziridine -0.014. Quantum calls: Hessians equal; gradients equal or fewer (formaldehyde 13 -> 11, ketene 15 -> 10, SO2 23 = 23). Acrolein bit-identical between the two builds. B3LYP/6-31G(d) on the final code (a45f024): ketene 1.252 -> 1.248 (its nudged start had read Cs; gradients 13 -> 9, Hessians 25 = 25), formaldehyde 2.109 -> 2.107, thioformaldehyde 1.794 -> 1.798; widths unchanged to 0.002 mA. A third review finding (my own run): the first 0.01 A tolerance on the minimum's group misfired on optimiser noise (cached minima up to 0.015 A off their group); the check uses DETECT_TOL_ANG (0.05 A). Full suite 2183 passed, 21 skipped (at 585e135; start-symmetry, held-corrections and end-to-end suites re-run at a45f024).
- Alternatives considered: keep the build_run_inputs projection (loses the escape); impose without a probe (no confirmation that start 1 is a minimum); a Hessian at start 1 to confirm when no probe ran (one extra quantum call per run: an efficiency trade, not taken).
- Source: assumption, unconfirmed (my design from the reviewers' confirmed defects, under D-277).
- Revisit if: default configs gain Hessian-built corrections (the projection then covers them), or N77 (seeding later starts from the probe's minimum) is built.

### D-280 · Q-236 (1): N75, measure whether the bond-offset tilt's curvature moves the reported widths (2026-12-17)
- Decision: T-147 measures, on the held-out molecules through quantize run's own posterior, how much the tilt's curvature term (-sum_b tau_b d2r_b/dx2) moves the reported widths, against the same posterior with the real surface's curvature at the same answer. Measure only; a curvature-preserving tilt is proposed only if it matters.
- Why: item 20's offsets are now the default at both calibrated levels; the tilt is meant to move the prior's centre, not its curvature, so any width change from it is an artefact in every default run's uncertainty (HF ammonia's umbrella 0.042 -> 0.003 Ha/bohr^2).
- Alternatives considered: 2 consolidate the records; 3 N77 (seed later starts from the probe's minimum at a saddle).
- Source: auto-picked, no answer in 15 min (Q-236, 20:15 UTC).
- Revisit if: the user picks another option.

### D-281 · T-147 outcome: the bond-offset tilt's curvature stays; N75 closed, no engine change (2026-12-17)
- Decision: keep the tilted surface's Hessian as the posterior's quantum curvature; no curvature-preserving tilt.
- Why: (1) N75's premise was off. The tilt is linear in bond lengths, so in internal coordinates it adds no curvature; its Cartesian term -sum tau d2r/dx2 exactly cancels the real surface's gradient ("tension") term +g_r d2r/dx2 at the tilted minimum. The tilted Hessian there is the real surface's stationary-point curvature at the corrected geometry, the right curvature for a prior centred there (independent check, t147/verify). (2) Measured through quantize run's default (bond_offsets auto, refresh_hessian) on 15 runs with a tilt (twelve held-out HF molecules; B3LYP formaldehyde, thioformaldehyde, ketene; SO2 has no offset class, so no tilt): putting the tension term back (the real Hessian at the same answer) moves the largest reported width 2.7% (an aziridine angle), the median per molecule and kind at most 1.8%, max|z| at most 0.005 (maleic anhydride 0.896 -> 0.891). Reported widths, bond RMS and max|z| reproduce T-146 exactly. Every coordinate is data-constrained (data fraction 0.96-0.995), so the prior's curvature barely reaches the widths. The exact-curvature correction (D-145) acted in none of the ten runs that recorded it (harness v2: Hessian-only swap, caches cleared); the five v1 runs give the same widths where it does not act (verify (b)).
- Alternatives considered: a curvature-preserving tilt (angle terms cancelling -tau K at the target): it would put back the tension term, the curvature of a surface that is not stationary at the prior's centre; nothing measured needs it.
- Source: recommended and approved (D-280 measure-only; outcome measured).
- Revisit if: a run's coordinates are prior-dominated (few isotopologues). There the prior's curvature sets the width, and the stationary curvature at the corrected geometry can differ a lot from the theory minimum's (HF NH3 umbrella 0.003 vs 0.042 Ha/bohr^2; prior-only widths 5-8% on formaldehyde and water). Which one suits a prior centred off the minimum is untested; no held-out molecule has such a coordinate.

### D-282 · Q-237 (1): measure a calibration-free prior centre, MP2/cc-pVTZ bond lengths as the tilt's targets (2026-12-17)
- Decision: T-148 measures, on the held out through quantize run's default, the bond-offset tilt with per-bond targets from the molecule's own MP2(fc)/cc-pVTZ minimum (gradients only, quasi-Newton from the HF/6-31G minimum seeded with its Hessian) in place of the calibrated class offsets; HF/6-31G and B3LYP/6-31G(d) keep the force field and corrections. HF on the thirteen against T-146/T-147's rows; B3LYP on formaldehyde, thioformaldehyde, ketene, SO2 and formic acid against baselines from the same code. Measure only; nothing chosen from held-out errors; the extra MP2 cost is reported and flagged (efficiency trade).
- Why: the user asked (2026-12-17) whether the engine can avoid empirical calibration: the class offsets cover only bond classes in the reference pool (SO2's O-S has none) and come from other molecules. A better calculation of the same molecule needs no pool and covers every bond.
- Alternatives considered: 2 add larger or flexible held-out molecules; 3 speed (parallel cubic-field Hessians; skip displacements that cannot move B); earlier: item 23 (C-C by order), parent-only measurement, N77, records consolidation.
- Source: auto-picked, no answer in 15 min (Q-237 revised, 22:15 UTC).
- Revisit if: the user picks another option.

### D-283 · T-148 outcome: calibration-free MP2 targets beat the calibrated class offsets; proposed, not adopted (2026-12-18)
- Decision: propose MP2(fc)/cc-pVTZ tilt targets as page item 26: A make them the default (trades run time for accuracy: the user's call), B an opt-in config key with the class offsets kept as default (lean), C leave. Nothing in the engine changes in T-148.
- Why: measured through quantize run's default, held out, against the calibrated offsets: HF thirteen 3.196 -> 2.206 mA bond RMS (10 better, 3 worse), max|z| 1.73 -> 0.83; B3LYP five 1.287 -> 0.947 (3 better, 2 worse), angles 0.194 -> 0.081 deg. Widths unchanged (median 7.195 -> 7.223 mA at HF). Independent check passed all four criteria (t148/verify): MP2 gradients recomputed, frozen core right, control patch bit-identical to auto, the tilt reaches its targets, no reference read before scoring, gain holds against alternative references (nine 4.13 -> 2.98), Wilcoxon p = 0.021, sign test p = 0.146. Thiophene and maleic anhydride give ~70% of the gain (the other ten 2.561 -> 2.173). It also covers bonds with no calibrated class (SO2 now tilted).
- Cost: one MP2/cc-pVTZ optimisation per molecule (4-7 gradients; single thread 0.3-60 min, scaling ~N^5): roughly doubles an HF run on the rings, a small share of a B3LYP run. That is an efficiency trade, so a default switch is the user's call.
- Limits: C=O comes out 5-7 mA long at MP2/cc-pVTZ, so formaldehyde, ketene and formic acid lose against the calibrated C-O offset; sulfur needs tight d functions (cc-pV(T+d)Z, not in pyscf), SO2's MP2 alone is 29 mA off; the prior width sigma_x is still the per-level calibrated one; MP2 minima were found in the symmetric subspace only (benzene's MP2/cc-pVTZ minimum is known to pucker from intramolecular BSSE).
- Alternatives considered: adopt silently as the new default (refused: trades efficiency, D-282's rule); stop at the measurement (loses a clear gain that an opt-in key can offer without a trade).
- Source: recommended (outcome of D-282's measure-only task); page item 26 awaits the user.
- Revisit if: a larger or flexible held-out set changes the picture, or a basis with tight d for sulfur becomes available.

### D-284 · Q-238 (1): build page item 26 option B, opt-in MP2 bond targets (2026-12-18)
- Decision: add bond_targets: mp2 to quantize run (and the uncertainty path that shares the tilt): the tilt's targets come from the molecule's own MP2(fc)/cc-pVTZ minimum, as measured in T-148; the calibrated class offsets stay the default. Through the fit's backend class at the reference level (pyscf_hf); other backends refused with a clear message.
- Why: T-148 (D-283) measured a held-out gain at both levels with no change to widths; an opt-in key gives it without slowing default runs, so no accuracy/efficiency trade is made for the user.
- Alternatives considered: A make it the default (efficiency trade, left as the user's call on page item 26); C leave; 2 speed (parallel Hessians); 3 larger or flexible test molecules.
- Source: auto-picked, no answer in 15 min (Q-238, 02:28 UTC).
- Revisit if: the user picks A or another option.

### D-285 · T-149 outcome: bond_targets: mp2 built (opt-in), falls back to the class offsets on failure (2026-12-18)
- Decision: ship bond_targets (offsets default | mp2) in quantize run and the uncertainty path. mp2 needs a backend whose class declares frozen-core MP2 (pyscf_hf), refused otherwise at validate and run time; when the MP2 targets cannot be made (reference search error or no convergence, or the tilt's refinement) the run warns and uses the level's class offsets where they exist, untilted otherwise.
- Why: verified end to end (reproduces T-148's HF formaldehyde and thioformaldehyde rows exactly; independent verify passed all criteria). The fallback: untilted HF formaldehyde was 0.574 mA against 0.251 with the offsets (verify), so the offsets are the better floor for a user who asked for more accuracy.
- Alternatives considered: fall back untilted (worse accuracy, verify measured); abort the run on a failed reference (loses the held corrections already built); allow any backend that accepts method/basis (the analytic surfaces silently gave their own minimum as "MP2").
- Source: recommended (verify findings), within D-284's scope.
- Revisit if: the user picks page item 26 A (make it the default), or another backend gains frozen-core MP2.

### D-286 · Q-239 (1): measure what keeps thiophene and thiazole worst at HF with MP2 targets (2026-12-18)
- Decision: T-150 splits the two molecules' HF bond error (MP2 targets: 5.06, 7.25 mA; about 40% of the thirteen's mean) into vibrational corrections, prior targets and the rest, with oracle arms built from their own r_e^SE (used for diagnosis and scoring only, never as an engine input). Measure only.
- Why: they dominate the held-out mean; knowing which part is wrong decides the next engine change (better corrections, better targets, or neither).
- Alternatives considered: 2 speed (parallel cubic-field Hessians); 3 larger or flexible test molecules.
- Source: auto-picked, no answer in 15 min (Q-239, 03:30 UTC).
- Revisit if: the user picks another option.

### D-287 · T-150 outcome: the MP2 bond targets, not the corrections, keep thiophene and thiazole worst; the data are under-weighted (2026-12-18)
- Decision: no engine change in T-150. Propose a shared correction-error model (backlog N84) as the next measured step: each component's correction error mostly shared across isotopologues (one force field), so isotopic differences keep their information.
- Why: oracle arms through quantize run (HF/6-31G, MP2 targets; bond RMS mA base / perfect corrected data / r_e^SE targets / both): thiophene 5.06 / 5.15 / 0.93 / 0.82, thiazole 7.25 / 7.25 / 2.61 / 2.57; independent check passed all five criteria (t150/verify). 72-90% of each MP2 ring-bond target error reaches the answer even with perfect data, because today's sigma model treats the ~10% correction error as independent per row: data-only bond SE 23-61 mA against a 20 mA prior. A linear check (t150/model) gives data-only SE 2-6 mA at 99% shared; the HF correction error, measured ~97% shared on these two molecules, then moves bonds only 1.2-1.8 mA.
- Alternatives considered: better targets for sulfur rings (N81: their MP2 errors sit on C-C / C-N, not on S bonds, so a tight-d basis on S is not the likely fix); narrower prior (would trust the wrong targets more); scale the HF corrections (their ~6% shortfall moves bonds < 2 mA).
- Source: recommended (outcome of D-286's measure-only task).
- Revisit if: the shared fraction measured on the benchmark pool is far below 0.9, or the gain does not hold on the held-out thirteen.

### D-288 · Q-240 (1): measure the shared correction-error model (N84) (2026-12-18)
- Decision: T-151 measures, through quantize run at HF, a data covariance in which each component's correction error is shared across isotopologues (fraction rho) instead of independent; rho is set on the benchmark pool only, then the held-out thirteen are scored (bond RMS, angles, widths, max|z|). Harness patch only; no engine change in this task.
- Why: T-150 (D-287) found the data under-weighted: 72-90% of a wrong tilt target reaches the answer; a linear check gives data-only bond SE 2-6 mA at rho 0.99 against 23-61 today. No extra quantum cost, so no accuracy/efficiency trade.
- Alternatives considered: 2 consolidate the records; 3 page item 26 A (efficiency trade, the user's call).
- Source: auto-picked, no answer in 15 min (Q-240, 05:02 UTC).
- Revisit if: the user picks another option.

### D-289 · T-151 outcome: shared correction error in the fit's weights helps; how much depends on the independent part; fix the axis defect first (2026-12-18)
- Decision: no engine change in T-151. Next: fix N85 (held corrections mapped to A/B/C by moment order at the correction geometry; pyrimidine's [2-13C], [5-13C] get swapped A/B corrections), then re-measure. A default change to the weighting is a page item, decided after that.
- Why: 13 held out at HF/6-31G, class-offset targets, against T-147 (bond RMS mA): arm 2, the engine's own constants error model (diag sigma_meas^2 + S R S, rho 0.99, the 0.1% relative floor independent) in the weights: 3.196 -> 2.934 (10 better, 3 worse), widths 7.20 -> 6.69, pooled z rms 0.51. Arm 1, independent part only the measurement and electronic sigma (contrasts to ~0.1 s): 3.196 -> 2.533 (9 better, 4 worse), but pyrimidine 5.25 -> 17.70 from the axis defect; the other twelve 3.03 -> 1.27 with honest widths (z rms 0.69 over 80 pairs, none > 2) 3x narrower. Independent check (t151/verify): algebra and paths pass; it caught that arm 1 is not the engine's model (which arm 2 then measured).
- Caution: arms 1 and 2 were both measured on the held-out set, so picking arm 1 from these numbers is selection on it. The principled case for arm 1 stands apart from them: the engine's own comment says the relative floor stands for the uncorrected rigid-rotor model error, which a vibrational correction supersedes (the systematic floor is already skipped for that reason). Formaldehyde, ketene and SO2 lose in both arms (formaldehyde's A error is ~55% shared across its 6 species).
- Alternatives considered: adopt arm 2 now (honest, -8%, but leaves most of the gain); adopt arm 1 now (pyrimidine breaks until N85); calibrate the independent part on the pool (its references are effective structures, so not possible against true corrections); estimate it per molecule from its own contrasts (possible next).
- Source: recommended (outcome of D-288's measure-only task).
- Revisit if: arm 1 with N85 fixed loses its gain on pyrimidine or its widths turn dishonest; B3LYP disagrees.

### D-290 · Q-241 (1): fix N85, held corrections assigned by body-fixed axis (2026-12-18)
- Decision: T-152 changes the engine so a held vibrational correction (built once at the correction level's minimum) is applied to the rotational constant whose principal axis it was computed about, judged at the current fit geometry, instead of by moment order at the correction geometry; tests; then re-measure pyrimidine in both T-151 weighting arms.
- Why: T-151 (D-289) found pyrimidine's [2-13C] and [5-13C] get swapped A/B corrections (their a and b axes swap between the HF minimum and r_e^SE); it is a correctness defect for near-symmetric tops and blocks any shared-error weighting.
- Alternatives considered: 2 estimate the independent part per molecule from its own contrasts; 3 consolidate the records.
- Source: auto-picked, no answer in 15 min (Q-241, 08:44 UTC).
- Revisit if: the user picks another option.

### D-291 · T-152 outcome: held corrections follow their principal axes (N85 fixed); arm 1 is bistable on pyrimidine (2026-12-18) · amended by D-293 (first assignment at the first start)
- Decision: keep the fix (bb19ff5 + 0f64304): harmonic_alpha.assign_table_to_geometry carries the held table's axes to the current geometry and hands out A/B/C by B_e - delta at each Hessian; symmetric-top pairs (moment gap < 1e-4 of the mean, the spectral Jacobian's own test) are left alone; the final refresh repeats while the assignment at the answer differs from the one in force; the report warns otherwise. Do not adopt arm 1 (T-151's tighter weighting) as it stands.
- Why: pyrimidine's [2-13C], [5-13C] correction errors at the answer -6.7/-1.2 -> -3.9/-4.0 MHz (the other 14 ~-4); formaldehyde unchanged to 1.5e-14 A; suite 2221 passed. Bond RMS (mA): today 5.245 -> 5.541 (prior-dominated: the data barely move ring bonds there, D-287), arm 2 5.169 -> 5.045, arm 1 17.70 -> 11.70: arm 1's answer stays on the HF side of the crossing, where the parent's A - B is 95 MHz against 210 observed, a common offset its 99%-shared model absorbs, so the prior wins. Thirteen-molecule means with the fix: today 3.22, arm 2 2.92, arm 1 2.07 but with a pyrimidine max|z| 6.6.
- Alternatives considered: assign by the reference structure (needs a reference; the fit must work without one); pick the assignment by residual at the current geometry (the two assignments differ only by delta_a - delta_b there, so the residual does not identify the axis).
- Source: recommended (outcome of D-290's task); the verifier's defects were confirmed before fixing.
- Revisit if: a fit lands on the wrong side of a crossing under the default weighting (it did not for pyrimidine: today and arm 2 crossed).

### D-292 · Q-242 (1): make arm 2 the default (the engine's own error covariance in the fit's weights) (2026-12-18)
- Decision: T-153 changes the engine so that rows a vibrational correction with a stated sigma was applied to are weighted with the engine's constants error covariance (diag sigma_meas^2 + S R S, rho 0.99), i.e. T-151's arm 2; the reported covariance's sandwich term then vanishes where weights and model agree. Opt-out config key.
- Why: weights and reported widths then describe one error model; 13 held out at HF 3.22 -> 2.92 mA bond RMS with N85 fixed (10 better / 3 worse), widths 7.2 -> 6.7 mA, z rms 0.51, no extra quantum cost. Nothing tuned on the held-out set: rho 0.99 and the model are the engine's pre-existing ones.
- Alternatives considered: 2 consolidate the records; 3 make arm 1 safe (N86).
- Source: auto-picked, no answer in 15 min (Q-242, 09:49 UTC).
- Revisit if: the user picks another option; B3LYP disagrees.

### D-293 · T-153 outcome: the fit's weights use the engine's error model on corrected rows (default); nudged starts assign at the first start (2026-12-18)
- Decision: keep correlated data weighting on by default (bd6c247, 8010796): on rows a vibrational correction with a stated sigma was applied to, the weights are the engine's constants error covariance (diag sigma_meas^2 + S R S, rho 0.99), equal to T-151's arm 2 to <= 1e-8 A on six molecules. Amend D-291: a held table's first assignment is made at the first start (c632c8c), not at a nudged start, since the 0.03 A nudge is a search device and close axes cross under it. Verify fixes kept: a widening chi^2 rescale scales the correction sigma too (Birge on Sigma_w), a tightening only the measurement part; an input mark on corrected rows is dropped; the identifiability table reads each start's weighted Jacobian. Follow-ups N87-N89.
- Why: 13 held out at HF/6-31G (pyrimidine with the nudge fix): bond RMS 3.19 -> 2.92 mA (10 better; SO2, ketene, formaldehyde worse), angles 0.309 -> 0.277 deg, mean median width 7.19 -> 6.69 mA, max|z| 1.73 -> 1.68, pooled z rms 0.51 over 90 pairs, none |z| > 2. No extra quantum cost. The nudge fix alone moves pyrimidine under today's weighting 5.541 -> 5.178 and aziridine back to T-151 (0.709 mA). Nothing tuned on the held-out set.
- Alternatives considered: keep the nudge-start assignment and rely on the refresh to restore labels (it does, but pass 1 decides where the refresh Hessian lands: aziridine 0.709 -> 0.782 mA).
- Source: recommended (outcome of D-292's task); every verifier defect confirmed before fixing.
- Revisit if: B3LYP disagrees; a nudged start's own first assignment ever matters (e.g. user-supplied starts far from the theory minimum).

### D-294 · Q-243 (1): consolidate the loop's records (2026-12-18)
- Decision: T-154 consolidates the records per the skill's limits: learnings 205 -> ~110 lines, lessons 325 -> ~80 (project ids renumbered L-nn -> L-Pnn, which collided with the workflow reference's L-nn), graph 472 -> ~110 (tasks before T-144 folded into their components), backlog to ten open rows (old ids kept in brackets), current.md 230 KB -> the current task plus standing context. Nothing deleted that git cannot restore; full pre-consolidation texts are in the commit before T-154.
- Why: every record was past its consolidation threshold; the collided lesson ids made graph edges ambiguous (T-153 --taught--> L-23 could mean either file).
- Alternatives considered: 2 make arm 1 safe (N86, now B1); 3 B3LYP check of correlated weighting.
- Source: auto-picked, no answer in 15 min (Q-243, 11:12 UTC).
- Revisit if: the user wants the old record layout back (git history).

### D-295 · Standing project preferences, as the user stated them (recorded 2026-12-18)
- Decision: carry these as constraints on every Quantize task: (1) "this cannot become a ME engine, the whole research purpose is to combine QM with vib spectra in a joint function to create an optimized geometry"; (2) "the main solving method is hybrid joint method not svd" (split/SVD is legacy); (3) no tuning on the validation set (held-out results chosen by reading held-out errors are development results, L-P43); (4) chase general accuracy, ranked by the average over the held-out set.
- Why: stated by the user across the session; until now they lived only in current.md history and in individual decisions (e.g. D-246), so a consolidated record keeps them findable.
- Alternatives considered: none (recording only).
- Source: stated by user (dates in current.md's git history; (2) quoted in D-17 (2026-11-13), (3) cited in D-246, (4) 2026-12-01).
- Revisit if: the user restates any of them differently.

### D-296 · Q-244 (1): make the tighter weighting safe (backlog B1, was N86), measure first (2026-12-18)
- Decision: T-155 measures before building: (a) whether each molecule's own isotopologue residuals can estimate the independent part of the constants' error (no reference), (b) why arm 1's pyrimidine fit fails. Engine changes only if a measured fix holds on the 13 held out without widths going dishonest.
- Why: arm 1 is the largest accuracy lead measured (13-molecule mean 2.07 vs 2.92 mA today) and blocked only by pyrimidine.
- Alternatives considered: 2 B3LYP check of correlated weighting; 3 the per-call overhead (B2c).
- Source: auto-picked, no answer in 15 min (Q-244, 11:34 UTC).
- Revisit if: the user picks another option.

### D-297 · Floor on the total, and a plateau stop on the weighted residual, by default (2026-12-18)
- Decision: (1) under correlated weighting MolecularOptimizer's plateau stop judges the weighted RMS the step minimises (flat to conv_wrms_rel = 0.1% across its 10-iteration window) instead of the MHz RMS; rows weighted one by one keep the MHz test bit for bit. (2) model_error.correlated_floor (new) defaults to "total": on corrected rows the 0.1% relative floor bounds the whole sigma, correction included (weights' diagonal sigma_eff^2, independent part never below the stated measurement sigma); "measurement" restores D-292. A chi-square widening scales the whole covariance under "total". Commits 85cf191, 459d596 and the default flip.
- Why: arm 1's pyrimidine failure (T-152 "bistable") was the plateau rule stopping on a flat MHz RMS while the weighted RMS still fell (11.98 -> 1.03 mA run on). The floor's own comment in _effective_sigma says it is a floor, not a quadrature sum; D-292 added it in quadrature on corrected rows. Same round, 13 held out, HF/6-31G: bond RMS 2.93 -> 1.25 mA (10 better, 3 slightly worse: formaldehyde, aziridine, ketene), angle 0.28 -> 0.16 deg, median width 6.7 -> 2.4 mA, pooled z rms 0.66, none |z| > 2; quantum calls 782 -> 806 (+23 gradients, +1 Hessian). The weighted stop alone under the D-292 placement changes nothing material (2.93 -> 2.93; pyrimidine 5.17 -> 5.05).
- Rule fixed before the results (current.md, 12:58 UTC): lower mean than "measurement" in the same round, pooled z rms <= 1 and no |z| > 3, quantum work up <= ~10%. All three held. No parameter was chosen from held-out errors, but picking between two discrete error models on the held-out set is still model selection on it (L-P43): out-of-sample confirmation is backlog B1.
- Alternatives considered: each molecule estimates its own independent part from its residuals (refuted offline, N1: the correction errors that matter are geometry-shaped and invisible to residuals); conv_freq 1e-6 (switches the plateau off and leans on the stall guard); warm-starting arm 1 from the D-292 answer (an extra fit stage per start).
- Source: assumption under D-296 (auto-picked: build only if a measured fix holds on the 13 with honest widths), decision rule written before the results.
- Revisit if: out-of-sample molecules or B3LYP show widths going dishonest (pooled z rms > 1, |z| > 3) or a mean loss; formaldehyde / aziridine / ketene losses grow.
- Status: part (2), the "total" default, superseded by D-299 (2026-12-18). Part (1), the weighted plateau stop, stands.

### D-298 · Q-245 (1): out-of-sample check of D-297, measure only (2026-12-18)
- Decision: T-156 runs both floor placements at HF on four benchmark-pool molecules not used for D-297, and at B3LYP/6-31G(d) on those plus five held-out molecules with cached minima; the pass/fail rule is in current.md, written before any run.
- Why: D-297 picked between two error models on the held-out set (L-P43); the next step is confirmation where it was not picked.
- Alternatives considered: 2 the stall guard and Hessian schedule on the weighted residual (B1b); 3 cache the MP2 minimum (B3d).
- Source: auto-picked, no answer in 15 min (Q-245, 16:07 UTC).
- Revisit if: the user picks another option.

### D-299 · Q-246 (1): floor placement back to "measurement" by default; "total" opt-in (2026-12-18)
- Decision: model_error.correlated_floor defaults to "measurement" again (D-292's placement); "total" stays available. D-297's weighted plateau stop stays (every T-156 run used it). Commit after 364c010.
- Why: D-297's pre-registered out-of-sample rule (current.md, committed 16:08:58 UTC before any output) failed at both levels. HF/6-31G, four pool molecules: mean bond RMS 1.64 -> 1.87 mA (+14%), pooled z rms 1.07 -> 1.83, ozone |z| 4.6. B3LYP/6-31G(d), nine molecules: 0.87 -> 1.22 mA (+40%), pooled z rms 0.46 -> 1.31, ozone |z| 3.2; angles 0.18 -> 0.14 deg better. Outside the 13 it was chosen on, "measurement" leads 1.11 vs 1.42 mA. Mechanism (t155/oz2.py): on ozone and water the correction's error differs between isotopologues by up to 2.5x sqrt(1-rho)*s, and "total" leaves no independent part to absorb it. Verified: with the key unset the engine reproduces the "measurement" runs bit for bit (water, ozone HF).
- Alternatives considered: 2 keep "total" and first look for a guard for non-shared correction error (no runtime signal found yet: the ratio needs the reference); 3 keep "total" as is.
- Source: auto-picked, no answer in 15 min (Q-246, 17:22 UTC).
- Revisit if: the user picks another option, or a guard for non-shared correction error passes out of sample at both levels.

### D-300 · Q-247 (1): measure why "total" helps at HF and hurts elsewhere; estimate the non-shared error without a reference (2026-12-18)
- Decision: T-157, measure only, from the 26 existing run pairs. Result: not compensation for the HF prior (corr 0.00); the gain is on the rings, where "measurement" counts ~20x too much independent error; B3LYP had no rings. The isotopologue spread of the applied corrections estimates the non-shared error at runtime (log-log corr 0.90 over 78 groups); at c = 1 no group is more than 1.6x overconfident ("total": 4.8x, 9 groups > 1.5).
- Why: Q-247's recommended option; it decides whether a tighter weighting can be made to hold out of sample.
- Alternatives considered: 2 B3LYP baseline on the rest of the 13 (rings uncached); 3 the stall guard and Hessian schedule on the weighted residual.
- Source: auto-picked, no answer in 15 min (Q-247, 17:44 UTC).
- Revisit if: the user picks another option.

### D-301 · Q-248 (1): opt-in placement "spread", measured against "measurement" on the 26 runs (2026-12-18)
- Decision: T-158 adds correlated_floor "spread" (opt-in) and measures it with the rule in current.md, committed before any run. No default change in this task.
- Why: T-157 found a runtime estimate of the non-shared correction error (isotopologue spread of the applied corrections, log-log correlation 0.90 over 78 groups; max 1.6x overconfident at c = 1 against 4.8x for "total").
- Alternatives considered: 2 the rings at B3LYP (uncached minima, hours each); 3 the stall guard and Hessian schedule on the weighted residual.
- Source: auto-picked, no answer in 15 min (Q-248, 18:03 UTC).
- Revisit if: the user picks another option.

### D-302 · "spread" stays opt-in: it failed its rule narrowly at both levels (2026-12-18)
- Decision: correlated_floor "spread" ships as an option (T-158); the default stays "measurement" (D-299).
- Why: the rule committed before the runs (18:07:44) required, at each level, a lower mean than "measurement", pooled z rms <= 1, no |z| > 3 and calls <= +10%. HF (17): -29% (2.62 -> 1.88 mA, 14 better), z rms 0.62, calls +0.8%, but ozone max|z| 3.01. B3LYP (9): +8% (0.87 -> 0.94), all from water (0.07 -> 1.03; without it -4%), z rms 0.49. Over all 26 runs it is -23%, but the rule is per level.
- Alternatives considered: making it the default anyway (overrides a pre-registered rule; the user's call, not taken); a different factor or a small-n correction for two-isotopologue molecules (tuning on these molecules).
- Source: decision rule written before the results (D-301).
- Revisit if: molecules outside these 26 (backlog B5) or the rings at B3LYP are measured; the user wants it as default despite the rule. (Rings at B3LYP measured in T-159: see D-304.)

### D-303 · Q-249 (1): B3LYP check on the three HF-winning rings, measure only (2026-12-18)
- Decision: run pyrimidine, thiophene and thiazole at B3LYP/6-31G(d) under "measurement", "spread" and "total", with the rule in current.md (T-159) committed before any run.
- Why: D-302's B3LYP miss came from small molecules (water); the HF gain was on rings, and no ring had been run at B3LYP (L-P56 confound).
- Alternatives considered: weighted-residual stall guard and Hessian schedule (B1b); making "spread" the default despite the rule miss (user's call).
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-304 · T-159: the ring gain carries to B3LYP; the default question goes to the user (2026-12-24)
- Decision: R1 and R2 (committed in 05cfd18 before the runs) both held, so "make spread the default" is put to the user as Q-250; it is never auto-picked. Until answered, "spread" stays opt-in (D-302 stands).
- Why: B3LYP rings 2.51 -> 1.87 mA (-25%, 2/3 better, max|z| 1.06); B3LYP 12 1.28 -> 1.17 (-8%, 7/12 better), calls +0.4%. Against it: HF ozone |z| 3.01 (D-301's rule), B3LYP water 0.07 -> 1.03, the rings were picked by their HF result, and the proxy was chosen after looking at these molecules (development evidence; L-P43 asks for other molecules before a default).
- Alternatives considered: making it the default automatically (the rule forbids it); dropping it (it wins on 21 of 29 runs and on the mean at both levels).
- Source: decision rule written before the results (D-303)
- Revisit if: the user answers Q-250; molecules outside these 26 are measured (B5).

### D-305 · Q-250 (1): "spread" stays opt-in; confirm it on new held-out molecules first (2026-12-24)
- Decision: search for, transcribe and re-read 2-3 new held-out molecules, then measure "measurement" vs "spread" at HF and B3LYP with a rule committed before the runs (T-160). Option 2 (make it the default) was not auto-pickable and stays open.
- Why: the 26 molecules so far informed the proxy and picked the rings; L-P43 asks for other molecules before a default.
- Alternatives considered: default now (user's call); weighted-residual stall guard (B1b).
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks option 2 or another task. Outcome: D-306.

### D-306 · T-160: "spread" holds out of sample at HF, misses the bar at B3LYP; stays opt-in (2026-12-24)
- Decision: the rule committed in feadfc4 before any run was not met at both levels, so "spread" is not confirmed out of sample; it stays opt-in (D-302 stands) and this test proposes no default. Q-250's option 2 (make it the default) remains the user's call.
- Why: three new held-out molecules (furan, cyclopropanone, 1H-1,2,4-triazole; transcribed, re-read 0 wrong). HF/6-31G: 2.478 -> 1.871 mA (-24%), 2/3 better (furan 0.721 -> 1.157 worse), z rms 0.28, max|z| 0.64, calls +1.5%: C(hf) holds. B3LYP/6-31G(d): 1.519 -> 1.395 (-8%, hand-checked 4.556/3 vs 4.186/3), 3/3 better, z rms 0.44, max|z| 0.92, calls +1.2%: misses ">= 10% lower". Across T-158/T-159/T-160 "spread" is -24 to -29% at HF and -8% at B3LYP (twelve and these three), never dishonest here, calls within +2%. Both modes' widths are 2-4x the errors on these three (z rms 0.28 / 0.44).
- Alternatives considered: reading the B3LYP -8% with 3/3 better as "close enough" (would bend a pre-set rule: refused, L-24).
- Source: rule pre-registered (recommended and approved through D-305); outcome measured
- Revisit if: the user picks the default anyway, or a principled change to the floor is proposed and tested on new molecules.

### D-307 · Q-251: next task is diagnosing why reported widths are 2-4x the errors (2026-12-24)
- Decision: T-161 measures, per bond, which term of the reported width (measurement floor, shared and non-shared correction error, quantum prior, other priors, systematic remainder) makes the widths 2-4x the realised errors (z rms 0.28 HF / 0.44 B3LYP on T-160's three; 0.5-0.6 before), on existing runs replayed from the per-run cache (no new quantum jobs). Any fix must be principled, not a scale fitted to held-out errors, and is confirmed on new molecules by a rule committed before the runs; no default changes in this task without the user.
- Why: the widths are honest but loose; a principled tightening raises the information each answer carries and the weights the fit uses.
- Alternatives considered: fewer Hessians per run (option 2); "spread" as default (option 3, the user's call).
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option. Outcome: the width budget (current.md T-161) and D-308.

### D-308 · Q-252: prototype the level-difference error model at HF (2026-12-24)
- Decision: T-161 continues with a harness-only prototype, mode "ldiff" (t161/qeng10.py): the "total" placement, with each corrected row's independent part at least the non-shared part of the HF-minus-B3LYP correction difference for its constant type (sd over isotopologues; t161/ldiff.json from t161/levels.py); shared part (s, rho 0.99) unchanged. HF/6-31G on the 15 molecules with corrections at both levels, against "measurement" and "spread". Rule committed before the runs (current.md); scored by t161/sum10.py, written with it. No default change.
- Why: the diagnosis (T-161 N2-N3) found the widths loose because the data are underweighted, and the level difference the best runtime estimate of the non-shared error found so far (median ratio 1.06/1.31, partial r 0.80 against 0.55-0.66 for the spread). A development test; these molecules informed the estimate, so a pass is not an out-of-sample result (L-P43).
- Alternatives considered: keep the widths (option 2); stop (option 3).
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-309 · T-161: the level-difference prototype gains 52% at HF but fails its honesty bar on ozone; not shipped (2026-12-24)
- Decision: by the rule committed in 5723e77, "ldiff" does not hold (R1: ozone |z| 3.33 > 3); nothing ships, the engine is unchanged. Recorded as the strongest lead for accuracy and honest widths so far.
- Why: HF/6-31G, the 15 molecules with corrections at both levels: mean bond RMS 2.73 ("measurement") / 1.88 ("spread") -> 1.31 mA (-52% / -30%), better than "measurement" on 11 of 15 (worse: furan 0.72 -> 1.59, water 0.52 -> 0.89, formaldehyde 0.42 -> 0.59, ozone 2.83 -> 3.37); median width 6.34 -> 2.18 mA; pooled z rms 0.66 -> 0.84; calls +3%. Ozone is near 3 in every mode (2.67, 3.01, 3.33), its width ~1.0 mA in all three. The diagnosis behind it: widths are loose because the data are underweighted (the independent part 5x the realised non-shared error at the median), so the prior holds 35-86% of each width; widths-only fixes cannot help.
- Caveats: development evidence (these 15 informed the estimator); in production the level difference needs the correction at a second level (about 45 more Hessians: +20-30% for a B3LYP run with HF as the second level, several times an HF run with B3LYP), an efficiency cost that is the user's call.
- Alternatives considered: reading ozone's 3.33 as "close to 3" (refused, L-24).
- Source: rule pre-registered (auto-picked through D-308); outcome measured
- Revisit if: the user asks to take it further (B3LYP measurement, the shared-level misses, the cost).

### D-310 · Q-253: measure the level-difference prototype at B3LYP (2026-12-24)
- Decision: T-162 runs mode "ldiff" (t161/qeng10.py, same ldiff.json: the HF-minus-B3LYP difference is the same number at either level) at B3LYP/6-31G(d) on the same 15 molecules, against "measurement" (t155/out4 for the nine small ones, out6 for the six rings and T-160's three) and "spread" (out6), with the HF rule's three criteria committed before the runs; scored by t161/sum11.py, written with it. Development evidence; no default change.
- Why: at B3LYP the second level is the cheaper one (HF), so this is the configuration that could be deployed; HF passed accuracy (-52%) and failed honesty only on ozone.
- Alternatives considered: the shared-level error term first (option 2); park it (option 3).
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-311 · T-162: the level-difference prototype holds its rule at B3LYP; the gain is in the rings (2026-12-24)
- Decision: by the rule committed in 4658bb8 the prototype "holds in development at B3LYP" (R1 pooled z rms 0.63, max|z| 1.80; R2 mean bond 1.327 -> 1.061 mA (-20%), better on 10 of 15; R3 calls +1.5%). Combined with T-161: holds at B3LYP, fails at HF on ozone (|z| 3.33). Nothing ships; the engine is unchanged; the next step (out of sample, or an engine mode with its second-level cost) goes to the user.
- Why / what it shows: median width 3.22 -> 1.96 mA (-39%) with z rms rising 0.49 -> 0.63 toward 1 (more honest, still conservative). The mean gain is in the rings with large errors (thiazole 4.13 -> 1.48, thiophene 1.97 -> 0.85, furan 1.56 -> 0.80, triazole 1.24 -> 0.77); the typical molecule is unchanged (median ratio 0.97, geometric mean 1.01): small molecules get worse (formaldehyde 0.36 -> 0.80, thioformaldehyde 0.55 -> 1.06, water 0.07 -> 0.34, formic acid 0.96 -> 1.25, ozone 0.18 -> 0.28), where the HF-B3LYP difference misses error both levels share (T-161's 3-8x misses). Patch active in every run (logs10/*.ldiff: rows raised).
- Caveats: development evidence (the estimator was chosen on these molecules; it has no fitted factor); in production it needs the HF correction as well (about 45 more HF Hessians, +20-30% for a B3LYP run).
- Source: rule pre-registered (auto-picked through D-310); outcome measured
- Revisit if: out-of-sample results, or a shared-level error term.

### D-312 · Q-254: test the level-difference prototype out of sample at B3LYP (2026-12-24)
- Decision: T-163 tests mode "ldiff" at B3LYP/6-31G(d) (HF corrections as the second level) on molecules that played no part in choosing it: aziridine, acrolein and pyridine (validation entries with HF corrections from T-155 but no B3LYP run, so outside T-161's 15), and oxazole (Q-254's named candidate; transcribed and re-read first, added only if the re-read finds nothing wrong). Benzene and maleic anhydride are left out for cost (B3LYP benzene took 10 h in T-144). Per molecule: a B3LYP "measurement" run (the baseline and the B3LYP corrections), the level difference from it and the HF table, then the "ldiff" run. Harness only; rule committed first; no default change.
- Why: the auto-picked option names new held-out molecules; three untouched ones were already in the set and cover the small molecules where T-162 lost, which a ring-only test (oxazole) would not.
- Alternatives considered: oxazole alone (one molecule, a ring, where the prototype is expected to gain).
- Source: auto-picked, no answer in 15 min (the molecule list is my reading of option 1)
- Revisit if: the user names other molecules.

### D-313 · T-163: out of sample the level-difference prototype gains 39% on all four, but its widths stay loose; rule not met (2026-12-24)
- Decision: by the rule committed in 45f4346 the prototype does not hold out of sample (R1: pooled z rms 0.40 < 0.6); R2 (mean bond 1.645 -> 0.996 mA, -39%, better on 4 of 4) and R3 (calls 238 -> 249, +4.6%) hold. Nothing ships; the engine is unchanged.
- Why / what it shows: B3LYP/6-31G(d), HF corrections as the second level, on aziridine 1.282 -> 0.789, acrolein 1.913 -> 1.134, pyridine 1.380 -> 1.182, oxazole 2.007 -> 0.880 mA (oxazole new to the repo, re-read 0 wrong; the other three validation entries never used by T-161/T-162). Median width 4.53 -> 3.11 mA, max|z| 0.72 -> 0.85, z rms 0.39 -> 0.40: errors and widths shrink together, so the widths stay ~2.5x the errors (the safe side; the prior still holds them, T-161). The out-of-sample gain is larger than in development (-20%) and includes the two small molecules. HF, report-only: 1.792 -> 1.021 mA mean (aziridine worse, 0.736 -> 0.965). Cost in production: the HF correction. Measured here, a whole HF "measurement" run takes 8.5-16% of the B3LYP run's time (aziridine 314/2378 s, acrolein 488/5752, pyridine 2947/19616, oxazole 932/5861), so the correction alone costs less than that; the +20-30% estimated in D-309/D-311 was high. Still a trade of efficiency for accuracy: the user's call.
- Source: rule pre-registered (auto-picked through D-312); outcome measured
- Revisit if: a cheaper second level, or a principled width fix, is tested.

### D-314 · Q-255: test HF/STO-3G as a cheap second level for the level difference (2026-12-24)
- Decision: T-164 measures whether the HF/STO-3G-minus-B3LYP correction difference can stand in for the HF-minus-B3LYP one. Stage A, corrections only (cheap STO-3G "measurement" runs on the 19 molecules of T-162/T-163), scored against the realised non-shared B3LYP correction error; Stage B, only if A passes: B3LYP "ldiff" runs with the STO-3G estimate on the 19, against the HF-estimate runs. Rules committed before any run (current.md). Measurement only; no engine change.
- Why: with HF the second level costs up to 8.5-16% of a B3LYP run (D-313); STO-3G Hessians cost a small fraction of that, which would remove most of the efficiency trade the user must otherwise weigh.
- Alternatives considered: build the HF-second-level mode (a trade: not auto-pickable); the widths' looseness first.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-315 · T-164: HF/STO-3G serves as the second level for the level-difference estimate (2026-12-24)
- Decision: by the rules committed in ae841c2 (A) and d5684a0 (B), STO-3G serves: Stage A passed narrowly (median realised/estimate 0.67, log-log r 0.854 >= 0.85; HF 1.05, 0.936 on the same 57 groups); Stage B holds on all three (19 molecules, B3LYP "ldiff": mean bond 1.049 vs 1.047 mA with the HF estimate, pooled z rms 0.54 vs 0.57, max|z| 1.89, calls 875 vs 875). Nothing ships; the engine is unchanged; an engine mode stays the user's call.
- Why / what it shows: against "measurement" the STO-3G estimate gives 1.394 -> 1.049 mA over the 19 (-25%, better on 14), 1.645 -> 0.967 on T-163's four (-41%, 4/4). Per molecule it tracks the HF estimate within ~0.12 mA except formaldehyde (0.80 -> 0.45), thioformaldehyde (1.06 -> 0.52), water (0.34 -> 0.26) better, and ozone worse (0.28 -> 1.25; 0.18 with "measurement"). Cost: a whole STO-3G "measurement" run is a median 4.6% of the B3LYP run (5.2% in total, max 17.6% thiophene), against 8.5-16% for HF on T-163's four; the correction alone costs less. The widths stay loose (z rms 0.54 < 0.6).
- Source: rules pre-registered (auto-picked through D-314); outcome measured
- Revisit if: an engine mode is built (then re-check ozone), or the widths are fixed.

### D-316 · Q-256: diagnose the remaining looseness of the widths, then test one principled fix (2026-12-24)
- Decision: T-165 replays the 19 T-164 runs (B3LYP, "ldiff" with the STO-3G estimate) from their caches with the T-161 per-bond width budget, to find which term now holds the widths (~2x the errors, pooled z rms 0.54). A fix, if one is principled (no factor fitted to the validation errors), is tested by a rule committed before its runs. Measurement only; no engine change.
- Why: accuracy is now ~25% better with the estimate, but the widths stay loose on every molecule set; uncertainty is a stated goal of the loop.
- Alternatives considered: build the STO-3G mode (a trade, the user's call); ozone first.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-317 · T-165: the prior is the widths' main term; test a per-molecule prior width from the offsets' own table (2026-12-24)
- Decision: test, by the rule committed with this entry (current.md, t165/score.py), sigma_x per molecule = bond_offsets.prior_sigma_for_molecule's rule computed from the shipped offset table alone (t165/widths.py): each bond the table's pooled within-class residual (5.00 mA) if its class has an offset, else the uncorrected class bias (13.89 mA); RMS over the molecule's bonds, floor 2 mA. 17 of the 19 get 5.00 mA, triazole 6.79 (N-N), sulfur dioxide 13.89 (O-S) instead of the flat 7.00. On the T-164 configuration (B3LYP, "ldiff" with the STO-3G estimate); measurement only; no engine change.
- Why: the width budget of the 19 (t165/agg.py): the quantum prior holds 51% of the pooled width variance (correction within-isotopologue 26%, the ldiff raise 17%); without it z rms would be 0.84. The 7 mA is the raw level's all-bond error (prior_widths.py), but the prior is centred on the offset-corrected geometry: on the 112 bonds whose class has an offset the centre is off by 3.21 mA rms, on the 3 without (O-S x2, N-N) 27.0 (t165/prior.py). bond_offsets.residual_sigma_after_offsets already calls correcting the bias without narrowing sigma_x "incoherent"; prior_widths.py kept the per-molecule rule out of production because a production run had no offset table, which it now has (bond_offset_tilt). Not fitted to these molecules: the table's pool holds 4 of the 19 (chlorofluoromethane, ozone, vinyl fluoride, water) and no held-out one.
- Alternatives considered: remove the within-isotopologue (1-rho) part where the level difference already sizes the non-shared error (26%, also a double count; second candidate); a per-molecule evidence (type-II ML) scale for the prior (no calibration, but new machinery).
- Source: recommended (auto-picked direction D-316); rule pre-registered
- Revisit if: the rule fails, or the fix is taken to the engine (then also the default "measurement" configuration and HF).

### D-318 · T-165: the per-molecule prior width brings the widths toward the errors but costs accuracy; rule not met (2026-12-24)
- Decision: by the rule committed in 4c082e2 the per-molecule prior width does not hold: R2 fails (mean bond 1.049 -> 1.150 mA, +10% > 5%); R1 holds (pooled z rms 0.54 -> 0.66, max|z| 2.07 ozone); R3 holds (calls 875 = 875). Nothing ships; the engine is unchanged.
- Why / what it shows: worse on all ten held-out molecules (1.081 -> 1.285 mA; thiazole 1.60 -> 2.17, oxazole 0.85 -> 1.16, thiophene 0.81 -> 1.08) and on the four in the offsets' pool (1.294 -> 1.340); better on four of the five others (formaldehyde 0.45 -> 0.40, formic acid 1.29 -> 1.22, thioformaldehyde 0.52 -> 0.40, sulfur dioxide 0.65 -> 0.44 with its prior widened to 13.9 mA; ketene worse 1.04 -> 1.17). Median width 2.14 -> 1.80. So a prior about twice as wide as its centre's error, by the per-bond measure, still gives better answers than one sized to it: the prior's errors are not the independent per-bond errors its width describes (class offsets are shared within a molecule), so pulling harder toward the centre moves the answer toward a shared bias the data had corrected. The width of the prior is not a free calibration knob for the error bars: it sets the answer too.
- Source: rule pre-registered (D-317); outcome measured
- Revisit if: a widths-only change is considered (the reported covariance with the prior's width matched to its centre, the fit unchanged), or the prior is given a shared (class-correlated) error.

### D-319 · Q-257 auto-picked: test the within-isotopologue (1-rho) allowance next (2026-12-24)
- Decision: T-166 measures the correction model's non-shared (1-rho) allowance with the level-difference estimate on: isotopologue_correlation 0.99 -> 1, so the non-shared part of a corrected row comes from the measurement and the level-difference estimate alone (T-164 configuration, 19 molecules); measurement only, no engine change.
- Why: it holds 26% of the reported width (T-165) and counts the non-shared error twice where the level difference already sizes it; it is the largest term left after the prior, which D-318 showed is not a free knob.
- Alternatives considered: build the STO-3G mode (a trade, the user's call); a widths-only prior fix (the user's call); done for now.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-320 · T-166 rule, set before the runs (2026-12-24)
- Decision: rho = 1 holds over the 19 B3LYP "ldiff" (STO-3G estimate) runs against the same with rho 0.99 (t164/out _sto) if R1 accuracy: mean bond <= 1.05 x 1.049 mA and held-out ten mean <= 1.05 x their baseline; R2 calibration: 0.6 <= pooled z rms <= 1.2 and no |z| > 3; R3 cost: quantum calls <= 1.10 x 875. Scored by scratchpad t165/score_rho.py. Accuracy comes first: a pass on R2 alone does not hold.
- Why: D-318 showed a width gain can hide an accuracy loss, so accuracy now leads the rule and covers the held-out ten separately.
- Alternatives considered: a cap at the estimate (min) instead of removing the allowance: it keeps the double count wherever the allowance is smaller, and rho is already a user setting (model_error.isotopologue_correlation in [0, 1]), so rho = 1 needs no new code.
- Source: assumption, unconfirmed (rule set by me before the runs)
- Revisit if: it holds: then the question is whether rho = 1 should go with the level-difference mode, which is still not in the engine; the engine default (no level difference) has no other non-shared allowance, so rho = 1 there is a different change and is not tested here.

### D-321 · T-166: rho = 1 with the level difference: much better bonds, error bars near 1, but ozone confidently wrong; rule not met (2026-12-24)
- Decision: by D-320 rho = 1 does not hold: R1 holds (mean bond 1.049 -> 0.986 mA; held-out ten 1.081 -> 0.829, better on 10/10); R2 fails on its no-|z|>3 clause (ozone |z| 5.39, both O-O bonds; pooled z rms 0.54 -> 0.97); R3 holds (calls 875 -> 894). Nothing ships; the engine default stays 0.99.
- Why / what it shows: better on 15/19 (all but ozone 1.037 -> 0.861 mA); worse on ozone 1.25 -> 3.25, formic acid 1.29 -> 1.57 (z rms 1.50), formaldehyde 0.45 -> 0.53, thioformaldehyde 0.52 -> 0.56. Without ozone the pooled z rms would be 0.67 (post hoc, not the verdict). Median width 2.14 -> 1.44 mA. For ozone the STO-3G estimate of the non-shared error (A 22.8 MHz) is below the (1-rho) allowance it replaced (0.1 x s_corr 327 = 32.7 MHz); STO-3G is known weak there (T-164). So the double-counted allowance was the margin for the estimate's misses: summing the two overcounts, dropping one leaves the hard case bare.
- Source: rule pre-registered (D-320); outcome measured
- Revisit if: the two are combined by max instead of sum (each row raised only by the estimate's excess over the allowance), or a better estimate (HF) is used with rho = 1.

### D-322 · Q-258 auto-picked: combine the allowance and the estimate by max (2026-12-24)
- Decision: T-167 tests the (1-rho) allowance and the level-difference estimate combined by max instead of sum: each corrected row's independent part is raised only by the estimate's excess over the allowance, so its non-shared variance is max(sig_meas^2 + (1-rho) s^2, estimate^2). rho stays 0.99; T-164 configuration, 19 molecules; measurement only, no engine change.
- Why: D-321 showed the sum double counts (rho 1 helped 15 of 19) and dropping the allowance leaves ozone bare (|z| 5.4, estimate 22.8 below its 32.7 MHz allowance); max keeps whichever is larger.
- Alternatives considered: rho 1 with the HF estimate (measurement, but HF costs 8.5-16% of a run against ~5%); build the STO-3G mode (a trade, the user's call); done for now.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-323 · T-167 rule, set before the runs (2026-12-24)
- Decision: the max combination holds over the 19 against the sum (t164/out _sto, rho 0.99) by D-320's bars unchanged: R1 mean bond <= 1.05 x 1.049 mA and held-out ten <= 1.05 x 1.081; R2 0.6 <= pooled z rms <= 1.2 and no |z| > 3; R3 calls <= 1.10 x 875. Scored by scratchpad t165/score_max.py.
- Why: same bars as T-166 so the two are comparable; the change was chosen from T-166's diagnosis (ozone), and ozone is in the scored set, so a pass on ozone is not independent evidence: that is said in the result.
- Source: assumption, unconfirmed (rule set by me before the runs)
- Revisit if: it holds: then the question is whether the level-difference mode with the max combination goes into the engine as an opt-in, a trade the user decides.

### D-324 · T-167: the max combination keeps part of the gain but ozone still fails; rule not met (2026-12-25)
- Decision: by D-323 the max combination does not hold: R1 holds (mean bond 1.049 -> 1.047 mA; held-out ten 1.081 -> 0.996); R2 fails (ozone |z| 3.24 > 3; pooled z rms 0.54 -> 0.66); R3 holds (875 -> 885). Nothing ships.
- Why / what it shows: between the sum and rho 1 almost everywhere (held out: sum 1.081, max 0.996, rho 1 0.829; all but ozone 1.037 / 0.990 / 0.861); ozone 1.25 (sum) -> 2.07 (max) -> 3.25 (rho 1). Ozone needs both terms, so the sum was not double counting there: its non-shared error exceeds the allowance and the STO-3G estimate alike. Read with T-164 Stage A (STO-3G realised/estimate median 0.67; HF 1.05): the cheap estimate runs low, and the (1-rho) allowance has been covering for it. The fix is the estimate, not the combination.
- Source: rule pre-registered (D-323); outcome measured. Ozone chose the change and is in the scored set, so even a pass would not have been independent.
- Revisit if: rho 1 is tried with the HF estimate, whose ratio was near 1.

### D-325 · Q-259 auto-picked: rho 1 with the HF level-difference estimate (2026-12-25)
- Decision: T-168 runs the 19 with isotopologue_correlation 1 and the HF estimate of the non-shared correction error (t161/ldiff.json + t163/ldiff.json, the estimate T-161 to T-163 used) instead of STO-3G's; T-164 configuration otherwise; measurement only, no engine change.
- Why: D-324 put the fault in the STO-3G estimate's undershoot (realised/estimate 0.67 against HF's 1.05 in T-164 Stage A); rho 1 removes the allowance that was covering for it. Pre-check (read, not tuned): ozone's HF estimate A 34.2 MHz exceeds both STO-3G's 22.8 and the 32.7 MHz allowance.
- Alternatives considered: build the STO-3G mode at rho 0.99 (a trade, the user's call); done for now.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option. If it holds, shipping it means an HF second level at 8.5-16% of a B3LYP run (T-163 measured) against STO-3G's ~5%: a trade the user decides.

### D-326 · T-168 rule, set before the runs (2026-12-25)
- Decision: D-320's bars unchanged against the same baseline (t164/out _sto, rho 0.99, STO-3G estimate; mean 1.049, held-out ten 1.081): R1 mean bond <= 1.05 x 1.049 and held-out <= 1.05 x 1.081; R2 0.6 <= pooled z rms <= 1.2 and no |z| > 3; R3 calls <= 1.10 x 875. Scored by scratchpad t165/score_hfrho1.py; the HF estimate at rho 0.99 (t161/out10 + t163/out; T-164 Stage B, 1.047 mA) is reported beside it.
- Why: the same bars and baseline as T-166 and T-167 keep the three comparable.
- Source: assumption, unconfirmed (rule set by me before the runs)
- Revisit if: it holds: the HF second level is then a cost the user weighs.

### D-327 · T-168: rho 1 with the HF estimate: bonds -24%, z rms 1.13, ozone fixed, but four C-H bonds too sure; rule not met (2026-12-25)
- Decision: by D-326 it does not hold: R1 holds (mean bond 1.049 -> 0.796 mA; held-out ten 1.081 -> 0.692); R2 fails on its no-|z|>3 clause (furan 4.50, formaldehyde 3.10, oxazole 3.08, thioformaldehyde 3.04; pooled z rms 1.13 is in range); R3 holds (875 -> 871). Nothing ships.
- Why / what it shows: better on 16/19 (worse: formaldehyde 0.45 -> 0.90, thioformaldehyde 0.52 -> 1.23, aziridine 0.74 -> 0.77); ozone 1.25 -> 0.48 at |z| 0.70, so fixing the estimate fixed ozone (L-P59). Against the HF estimate at rho 0.99 (1.047) the gain is the same. All four failures are C-H bonds whose error is almost all the correction's (furan -0.70 of -0.71 mA) and whose width is mostly the stated measurement (furan 91%): the estimate is one sd per constant type over all isotopologues (44 for furan, mostly heavy-atom substitutions), which dilutes the larger non-shared error of the deuterated rows that fix C-H bonds; with the oracle non-shared errors furan's width would be 0.61 mA, not 0.16. Formaldehyde and thioformaldehyde (6 and 8 isotopologues) also miss error both levels share (T-162).
- Source: rule pre-registered (D-326); outcome measured
- Revisit if: the estimate is made per row (each row's own level difference less the shared part), or the widths are reported from the fuller model while keeping these weights.

### D-328 · Q-260 auto-picked: a per-row level-difference estimate (2026-12-25)
- Decision: T-169 sizes each corrected row's non-shared error from its own HF-minus-B3LYP correction difference: est_i = max(sigma_c, |d_i|), with d_i = (Delta_HF,i - Delta_B3LYP,i) less its mean over the molecule's isotopologues for that constant type, and sigma_c the current per-type sd (so the per-row value only raises a row above the pooled estimate, never lowers it). Then rho 1, the 19 molecules; measurement only, no engine change.
- Why: D-327 found the four failures were C-H bonds fixed by deuterated rows, whose larger level differences the pooled per-type sd dilutes (furan: 44 isotopologues). max() keeps the pooled value as a floor against two levels agreeing by chance.
- Alternatives considered: |d_i| alone (one sample per row, heavy-tailed z); an estimate proportional to each row's isotopic shift (a second modelling choice); widths from the fuller model with these weights (the user's call); done for now.
- Source: auto-picked, no answer in 15 min (the estimator's form chosen by me before looking at per-row data)
- Revisit if: the user picks another option.

### D-329 · T-169 rules, set before looking at per-row data (2026-12-25)
- Stage A (no new quantum calls; HF and B3LYP correction tables already in the logs, realised errors from the T-165 replays' budgets: err_i = obs - delta - be_ref, non-shared part = err_i less its per-type mean): the per-row estimate passes if A1 the rms of z_i = ns_i / est_i over all corrected rows lies in [0.5, 2] and so does its rms over deuterated rows alone, and A2 the fraction of rows with |z| > 3 is below the per-type sd's. Plumbing checked first: the per-type sd recomputed from the same logs must reproduce t161/ldiff.json and t163/ldiff.json.
- Stage B (only if A passes): rho 1 with the per-row estimate over the 19, by D-326's bars unchanged against the same baseline (t164/out _sto; mean 1.049, held-out 1.081): R1 accuracy, R2 0.6 <= z rms <= 1.2 and no |z| > 3, R3 calls <= 1.10 x 875.
- Why: Stage A checks the estimator against realised values before spending runs (L-P59); the realised values come from the reference structures, so they are used to check a form fixed in advance, not to choose or tune one.
- Source: assumption, unconfirmed (rules set by me before the data was read)
- Revisit if: Stage A fails: then report it and ask, rather than try a second form on the same data.
- Amended 2026-12-25 (formula only, bars unchanged): the realised error is err_i = obs - be_ref, because the budget's obs is Be,SE = B0 + delta; the text above (obs - delta - be_ref) is B0 - be_ref, the true correction, not its error. The first Stage A run used the wrong formula (z rms ~27-30, implausible against T-164's ratio 1.05) and was discarded; a known-answer check was added (per-type realised/HF median 1.02 against T-164's 1.05) before the second run.

### D-330 · T-169: Stage A fails narrowly; the per-row estimate helps but realised errors are heavy-tailed against any level difference (2026-12-25)
- Decision: by D-329 the per-row estimate does not pass Stage A: A1 fails (row z rms 2.13 > 2; deuterated 2.02); A2 holds (|z| > 3 on 11.2% of rows against the per-type sd's 13.5%). Stage B not run; nothing ships.
- Why / what it shows: per-row max(sd, |d_i|) improves on the per-type sd everywhere (z rms 2.43 -> 2.13; deuterated 2.31 -> 2.02), but realised non-shared errors run about twice the HF-minus-B3LYP difference with heavy tails: up to |z| 10.9 (furan), 11.7 (oxazole), 7.1 (thioformaldehyde), 6.2 (formic acid). Per molecule the medians stay near 1 (per-type ratio 1.02), so the gap is in a minority of rows that both levels get wrong alike. The cubic term is included at both levels (anharmonic_from_hessian on; the logs build the cubic force field), so the shared miss is not an omitted cubic term; a candidate is a VPT2 near-resonance both levels share, unsized.
- Source: rule pre-registered (D-329, formula amended); outcome measured
- Revisit if: the tail rows' shared miss is sized (which rows, which modes), or the user chooses widths from a fuller model or accepts T-168's tail.

### D-331 · Q-261 auto-picked: diagnose the tail rows from existing logs (2026-12-25)
- Decision: T-170 is diagnosis only, no new quantum calls and no engine change: which rows make up T-169's tail, and what both levels share there.
- Why: four tests in a row failed on the same tail; another estimator form without knowing its cause would repeat L-P59's mistake.
- Alternatives considered: widths from a fuller model than the weights (the user's call); T-168 as an opt-in HF mode with its tail (a trade and a relaxed bar, the user's call); done for now.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-332 · T-170: the missed error is geometry-like, and the level difference is too small where it matters (2026-12-25)
- Decision: diagnosis only, nothing ships. Next is to tell whose the shared miss is, ours or the references'.
- Why / what it shows: (1) 53 of the 59 rows at |z| > 4 are C constants of planar molecules, with deuterated and normal isotopologues erring in opposite directions. (2) In every molecule at least 99% of the realised non-shared error is what some geometry change would produce (planar test: r -0.99; full-geometry least squares 99-100%), so the fit cannot see it as misfit and it passes into the bonds. (3) The HF-minus-B3LYP difference is geometry-like too, but in the tail molecules its geometry-like part is 2-5x smaller (in units of each row's estimate: realised 1.7-3.2, level 0.5-0.7) and not always the same direction (furan r -0.50, oxazole -0.32; |r| >= 0.85 in 9 of 17). Amended 2026-12-25 (T-171): those r were unweighted, so dominated by the large A rows; weighted like the rms (1/est^2) the direction agrees in only 2 of 17 (|r| >= 0.85: cyclopropanone -0.87, pyrimidine -0.85; furan +0.33, oxazole +0.41). (4) An early attribution to X-H bonds was withdrawn: a uniform heavy-atom stretch explains as much (furan 98% vs 94.5%).
- Open: the references are r_e^SE structures built from their own, higher-level corrections, so these data cannot say whether the gap is the B3LYP/6-31G(d) correction's error or the reference's.
- Source: measured (diagnosis; no rule needed: nothing chosen from it)
- Revisit if: a third, better correction level is run on some of these molecules.

### D-333 · Q-262 auto-picked: a third, better correction level on three small tail molecules (2026-12-25)
- Decision: T-171 reruns the vibrational corrections at B3LYP/6-311+G(d,p) (56-64 basis functions against 32-36 at 6-31G(d)) for formaldehyde, thioformaldehyde and formic acid, 3 jobs at once; measurement only, no engine change.
- Why: D-332 left open whether the shared miss is the B3LYP/6-31G(d) correction's error or the references'; a better level that moves toward the references says it is ours.
- Alternatives considered: widths from a fuller model (the user's call); T-168 as an opt-in HF mode (a trade, the user's call); done for now.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-334 · T-171 rule, set before the larger-basis tables exist (2026-12-25)
- Measure (scratchpad t171/cmp.py): per molecule, gR = geometry-like part of the realised B3LYP/6-31G(d) error (T-170), gL = geometry-like part of (Delta_6-311+G(d,p) - Delta_6-31G(d)), both centred per type, inner product weighted 1/est^2 as in T-170. Closure f = -<gL, gR>/<gR, gR>; r = the same weighted correlation.
- Per molecule: "moves to the reference" if f >= 0.5 and r <= -0.7; "does not" if f < 0.25; else "partial". Overall: the shared miss is mostly the basis if 2 of 3 move; not the basis if 2 of 3 do not; else mixed.
- Plumbing, done before the runs: with HF in place of the larger basis the script reproduces T-170's numbers exactly (realised 1.67, 2.71, 2.05; HF 0.69, 0.66, 0.73); HF itself scores f +0.12, -0.11, +0.01 ("does not", as D-332 found).
- Why: a pre-set reading of a diagnostic; nothing is chosen or tuned from it.
- Source: assumption, unconfirmed (rule set by me)
- Revisit if: a run fails or its table lacks rows: report it rather than change the molecules.

### D-335 · T-171 follow-up rule: is the shared miss the electronic correction the references apply and our runs do not? (2026-12-25)
- Context: the references for these molecules include an electronic (g-tensor / electron-mass) correction (dev/validation_molecules: thioformaldehyde, formic acid, furan, oxazole say so); the harness runs never switch on the engine's g-tensor term. Measured g tensors exist for H2CO, D2CO and H2CS (dev/g_tensor_references.py).
- Measure: as D-334, with (Delta_L - Delta_B3LYP) replaced by delta_el = -(m_e/m_p) g_alpha B0_alpha per row, g scaled from the parent by B0(iso)/B0(parent) (checked on D2CO before reading any comparison: -1.456 predicted, -1.445 measured). Molecules: formaldehyde, thioformaldehyde (formic acid has no measured g).
- Reading, fixed before running: "explains it" if both give f >= 0.5 and r <= -0.7; "does not" if both give f < 0.25; else mixed.
- Source: assumption, unconfirmed (rule set by me; a free check on existing data, added after D-334's reading)
- Revisit if: the reading is positive: then check the sign convention against the engine's own electronic_delta_b before acting on it.

### D-336 · T-171: not the basis; part of the shared miss is the electronic correction our runs leave out (2026-12-25)
- Decision: measurement only, nothing ships. By D-334 the small basis is not the cause: B3LYP/6-311+G(d,p) changes the corrections by 0.19-0.47 (units of each row's estimate) against realised 1.67-2.71, and in formaldehyde and thioformaldehyde slightly away from the reference (f -0.10, -0.12; formic acid +0.13): 0 of 3 move. By D-335 the measured electronic (g-tensor) correction, which the references include and our runs do not, reads mixed: it removes 85% of thioformaldehyde's geometry-like error (r -0.99) and 36% of formaldehyde's (r -0.49).
- Why it matters: some of what "both levels miss" is not a vibrational error at all but a term missing from the data side; no vibrational level difference can size it. The engine has the term (electronic_g.py, correction_models.electronic_delta_b) but it needs pyscf.prop, which is not installed; D-29 (user-stated "Leave them out", 2026-11-17) left it out when the install was blocked and an older benchmark saw ozone worsen with it (2.32 -> 3.23 mA, computed g).
- Checks: tilt confound ruled out (corrections are built at each level's own untilted minimum; t144 pair differs by 0.00); D2CO's measured g confirms g scaling with B (-1.456 predicted, -1.445 measured). Costs: 651 / 923 / 2416 s at the larger basis.
- Source: rules pre-registered (D-334, D-335); outcome measured
- Revisit if: the electronic correction is applied in fits (measured g where available, or computed once pyscf.prop is available).

### D-337 · Q-263 auto-picked: the measured electronic correction in real fits, five molecules, no install (2026-12-25)
- Decision: T-172 reruns T-168's setup (rho 1, HF level-difference estimate) on the five of the 19 with measured g tensors (formaldehyde, thioformaldehyde, ozone, SO2, water) with the measured electronic correction applied; measurement only, no engine change, nothing installed.
- Why: D-336 found the omitted electronic term explains 85% / 36% of two molecules' geometry-like error; this checks whether applying it improves the fitted bonds and their |z|.
- Alternatives considered: install pyscf-properties to compute g for all 19 (a new dependency reversing the user-stated D-29, the user's call); widths from a fuller model (the user's call); done for now.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-338 · T-172 rule (2026-12-25)
- Inputs: per-isotopologue g = measured g x B0(iso)/B0(measured species), per axis (scratchpad t172/make_g.py -> g.json; D2CO check -1.456/-0.1875/-0.0773 vs measured -1.445/-0.1917/-0.0788). Ozone: Pochan's set (first listed, all negative per the authors; the other source's positive A is flagged as a likely misprint in dev/g_tensor_references.py). Water: D2O (G_gg = g, high confidence). Engine sign checked: electronic_delta_b adds -(m_e/m_p) g B0, the sign D-335 used. Injected by wrapping backend.quantize.resolve_corrections in the harness (the config accepts only one molecule-wide g); verified on water: corrected constants moved by -(m_e/m_p) g B0 to 0.01%, vibrational part unchanged. Engine default 10% sigma on the electronic term.
- Compared with T-168 (t165/out ..._ldiff_hfrho1) on the same five: bond rms 0.903, 1.233, 0.476, 0.517, 0.207 mA (mean 0.667); max |z| 3.10, 3.04, 0.70, 1.13, 0.15.
- E1 accuracy: mean bond rms over the five <= 0.667, and formaldehyde and thioformaldehyde each below their T-168 value. E2 widths: no bond |z| > 3 among the five, and pooled z rms over their bonds in [0.6, 1.2]. Verdict: helps (E1 and E2); accuracy only (E1 alone); does not help (E1 fails).
- Disclosed: the water smoke test's result was seen before this rule was written (bond 0.221 mA against T-168's 0.207, max |z| 0.16). Ozone and water are in the offset pool, whose bond-class offsets were fitted without the electronic term, so their results are not held out.
- Source: assumption, unconfirmed (rule set by me)
- Revisit if: a run fails: report it rather than drop the molecule.

### D-339 · T-172: the measured electronic correction helps accuracy; widths still a little tight (2026-12-25)
- Decision: by D-338 the verdict is "accuracy only"; nothing ships (measured g exists for only five of the 19).
- Result (bond rms, T-168 -> with the electronic term): formaldehyde 0.903 -> 0.724, thioformaldehyde 1.233 -> 0.723, SO2 0.517 -> 0.484, ozone 0.476 -> 0.653, water 0.207 -> 0.221 mA; mean 0.667 -> 0.561 (-16%). E1 passes. No bond |z| > 3 now (max 2.47, was 3.10), but pooled z rms 1.34 > 1.2, so E2 fails. The worst bonds are still C-H: formaldehyde -1.02 mA (sd 0.41), thioformaldehyde -0.85 (sd 0.56). Against the T-164 baseline (rho 0.99) formaldehyde (0.45) and thioformaldehyde (0.52) remain better there.
- Reading (inference): ozone worsens as in the older benchmark (D-29), and ozone and water sit in the offset pool, whose bond-class offsets were fitted without the electronic term, so the offsets may already absorb part of it there.
- Costs: 49-151 s per run (cached); the term itself is free given g.
- Source: rule pre-registered (D-338); outcome measured
- Revisit if: g can be computed for every molecule (pyscf.prop, or an in-repo CPHF g); then rerun the 19 and refit the offsets with the term on.

### D-340 · Q-264 auto-picked: an in-repo rotational g-tensor from plain pyscf (2026-12-25)
- Decision: T-173 adds a CPHF rotational g-tensor to .github/backend/spectral/electronic_g.py using only core pyscf (int1e_cg_irxp angular-momentum integrals and scf.cphf.solve), used when pyscf-properties is absent; the electronic correction stays off by default and no config option is added (wiring a computed g into run configs is a contract change, asked separately). Then validate, verify independently, and measure on the 19 through the harness.
- Why: D-339 showed the electronic term helps where g is known; measured g exists for 5 of the 19, and the engine's g code needs a package the container lacks (D-29).
- Alternatives considered: install pyscf-properties (a new dependency reversing the user-stated D-29, the user's call); widths from a fuller model (the user's call); done for now.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-341 · T-173 rules, set before the code exists (2026-12-25)
- K (correctness): with the archived harness's own geometries (scripts/archive/g_tensor_validation.py: B3LYP/6-31G(d) optimised), the in-repo HF/6-31G g must reproduce pyscf-properties' recorded values (commit 2ba7b32) within 0.005 absolute or 2% relative each: D2O +0.291 / +0.337 / +0.289, LiF g_perp +0.0735, LiH -0.576, CO -0.317, O3 g_aa -9.98; and the existing tests' values (H2O g_bb +0.682, D2O +0.341 at HF/6-31G; OCS g_perp -0.028 +- 0.004 at HF/cc-pVTZ; frame invariance) must pass unchanged.
- V (usefulness, against the measured components, linear molecules' A excluded): a level validates if median |relative error| <= 15%, no sign error where |g_exp| >= 0.05, and at most 10% of components off by more than 50%. Levels tried, in this order of preference for the next step: B3LYP/6-31G(d) (the fit's own level), then HF/6-31G (the module default). The first that validates is the one measured on the 19; if neither does, report and ask.
- Source: assumption, unconfirmed (rules set by me)
- Revisit if: K fails: fix the implementation, never the tolerances.

### D-342 · T-173: K fails as written; the in-repo g uses a common gauge origin, so rules amended (2026-12-25) · superseded by D-343
- What failed: K compared the in-repo code with pyscf-properties' recorded HF/6-31G values, but those use London (GIAO) orbitals (its default gauge_orig=None), while the in-repo CPHF uses a common gauge origin at the centre of mass. In a small basis a common origin underestimates the paramagnetic term (6-31G has no p functions on H to let the electrons follow the rotation): HF/6-31G water g_bb +0.812 vs +0.682 (+19%), D2O +0.406 vs +0.341. What held: the isotope ratio (2.00) and translation invariance.
- Diagnosis (seen before this amendment, disclosed): D2O at HF across a basis ladder: 6-31G +0.385/+0.406/+0.391, cc-pVTZ +0.349/+0.364/+0.333, aug-cc-pVTZ +0.353/+0.368/+0.335, aug-cc-pVQZ +0.345/+0.368/+0.333 (measured +0.325/+0.360/+0.325). The two gauges share a complete-basis limit; the common origin needs a large basis to reach it.
- Amended K (no tolerance loosened; different checks): K1 frame invariance (rotation, translation) and isotope scaling as in the existing tests; K2 separated neutral atoms: He2 at 8 A, HF/aug-cc-pVTZ, |g_perp| <= 0.05 x its nuclear term alone (electrons must follow their nuclei); K3 basis convergence on water, aug-cc-pVTZ -> aug-cc-pVQZ <= 3% per component (seen: 2.3 / 0.1 / 0.8%).
- Amended V: same bars, evaluated at aug-cc-pVTZ (B3LYP first, then HF), the converged basis by K3, not chosen from the measured comparison. The 6-31G-class levels are reported for information only.
- Code consequence: small-basis use of the in-repo path is wrong by design; the function's docstring must say so, and callers that pass 6-31G must not use it silently.
- Source: assumption, unconfirmed (amendment set by me; disclosed as post hoc)
- Revisit if: a London-orbital version is wanted (it would converge in smaller bases).

### D-343 · T-173: London orbitals instead of a common origin; K passes as first written; V as D-341 (2026-12-25)
- Decision: the in-repo g-tensor uses London orbitals (GIAO): g = M_p (N - Q - 4 xi) I^-1, xi the London-orbital HF magnetizability, Q the electrons' second moment about the centre of mass. The common-origin code is kept only as a large-basis cross-check. D-342's amended rules are void; K and V of D-341 apply as written. B3LYP is not available in-repo (the XC functional's London-orbital terms are not implemented), so V's level is HF/6-31G, the module default, as D-341 lists.
- Why: the common origin cannot validate: OCS at HF +0.143 / +0.117 / +0.080 at cc-pVTZ / aug-cc-pVTZ / aug-cc-pVQZ against -0.0287 measured (heavy-atom cores off the centre of mass). Core pyscf has every London-orbital integral (libcint); each one's sign and scale was pinned against grid quadrature (t173/probe.py, probe2.py: igovlp, igkin, ignuc, ggovlp, ggkin, ggnuc, int2e_ig1, int2e_gg1 = minus the plain operator; giao_irjxp, grjxp, rr_origj = plus; residuals <= 5e-9).
- Evidence so far: xi does not move when the molecule is translated (water, STO-3G and 6-31G, 5 decimals) and is symmetric to 1e-8; the direct (J/K-contraction) code equals a dense 4-index reference to 4e-11. K: all five recorded pyscf-properties values reproduced (D2O +0.2906 / +0.3368 / +0.2888, LiF +0.0735, LiH -0.5760, CO -0.3172, O3 g_aa -9.986, against +0.291 / +0.337 / +0.289, +0.0735, -0.576, -0.317, -9.98), and the existing tests (H2O 0.682, D2O 0.341, OCS -0.028 at cc-pVTZ, frame invariance) pass with pyscf-properties absent.
- Disclosed: those runs printed 9 of the measured comparisons at HF/6-31G (water 3, ozone 3, CO, LiH, LiF: median |err| 11.2%) before this record; the other 50 are unseen.
- Source: assumption, unconfirmed (method change within the agreed outcome; rules unchanged from D-341)
- Revisit if: V fails at HF/6-31G (report and ask; no other level picked from the comparison), or B3LYP is wanted (the XC London-orbital terms are the work).

### D-344 · T-173: V fails at HF/6-31G; the in-repo g is correct but HF is not accurate enough (2026-12-25)
- Result (scripts/archive/g_tensor_validation.py, 16 species, 31 measured components, geometry B3LYP/6-31G(d), g at HF/6-31G): median |relative error| 18.0% (bar 15%), 5 of 31 (16%) off by more than 50% (bar 10%), no sign error where |g| >= 0.05 (one where |g| = 0.024: H2CS g_cc). V fails on two of its three bars.
- Where it fails: ozone g_aa -9.99 vs -2.97 and g_bb -0.51 vs -0.23; SO2 g_aa -1.38 vs -0.60 and g_bb -0.18 vs -0.12; H2CS g_cc +0.008 vs -0.024. The large components elsewhere are close (H2CO g_aa -4.0%, D2CO -4.4%, H2CS -12.5%, LiF -0.2%, water -7 to -11%); the diatomics are 12-31% out.
- Reading (inference): ozone and SO2 are the cases where HF magnetic properties are known to fail (near-instability of the HF reference), and K shows the code reproduces pyscf-properties exactly, so this is the method, not the implementation; installing pyscf-properties would give the same numbers.
- Per D-341 / D-343: not measured on the 19; report and ask. An information-only basis ladder (cc-pVDZ, aug-cc-pVTZ) is running and will not be used to pick a level.
- Source: rule pre-registered (D-341, D-343); outcome measured
- Revisit if: a B3LYP (XC London-orbital terms) g is built, or the user chooses to measure anyway.

### D-345 · T-173: information-only basis ladder; HF passes V's bars at cc-pVDZ and aug-cc-pVTZ (2026-12-25)
- Result (same 31 components, same geometries, HF): cc-pVDZ median 11.9%, 3/31 (9.7%) off > 50%, no sign error; aug-cc-pVTZ median 6.4%, 3/31 (9.7%), no sign error. Both meet D-341's bars (15%, 10%, none); 6-31G did not (D-344). The three misses at aug-cc-pVTZ: ozone g_aa -5.86 vs -2.97, g_bb -0.37 vs -0.23, H2CS g_cc -0.006 vs -0.024. SO2 g_aa improves to -22%; OCS, SiO, SiS, LiH within 3%. 14-90 s per species.
- Status: information only (D-344). aug-cc-pVTZ was the pre-registered V level under D-342 (set by basis convergence, before any aug-cc-pVTZ comparison) until D-343 replaced it; adopting it now would still be a choice made after seeing it pass, so it goes to the user (Q-265).
- Source: measured; adoption not decided
- Revisit if: the user picks a level.

### D-346 · Q-265 auto-picked: measure the computed g on the 19 at HF/aug-cc-pVTZ, as an experiment (2026-12-25)
- Decision: an experiment only, with nothing shipped and the default left off. The level was chosen after seeing it pass the g validation (D-345), and it is recorded that way. The verifier (N4) finishes, and anything it confirms is fixed, before any fit runs.
- Why: it is the only level at which the in-repo g meets D-341's bars, and the 19-molecule fit is a test on different data (geometries, not g values).
- Alternatives considered: B3LYP London-orbital terms first (validate at D-341's first-choice level); done for now.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-347 · T-173 N5 rule, set before any g on the 19 is computed (2026-12-25)
- Inputs: one g per isotopologue from the in-repo code at HF/aug-cc-pVTZ, at the B3LYP/6-31G(d) minimum (the prior's level; optimised through the pyscf_hf backend as scripts/archive/g_tensor_validation.py does). They are injected through the harness's QGT switch (D-338) into T-168's setup (QRHO=1.0, QLDIFF=ldiff_hf.json), with tag _hfrho1gc. The engine's 10% sigma on the electronic term is unchanged.
- Baseline T-168 (_hfrho1) over the 19: mean bond rms 0.796 mA, held-out ten 0.692, pooled bond z rms 1.125, 7 bonds with |z| > 3 (max 4.5).
- E1 accuracy: the held-out-ten mean bond rms is < 0.692 and the all-19 mean is <= 0.796. E2 widths: the pooled z rms is in [0.6, 1.2], and no more than 7 bonds have |z| > 3. Verdict: helps (E1 and E2); accuracy only (E1); does not help (E1 fails).
- Also reported: for the five molecules with measured g, computed vs measured g and this fit vs T-172's measured-g fit; and the g cost per molecule.
- Disclosed: the level was chosen after it passed (D-345). The four offset-pool molecules were fitted without the term, so they are not held out. Ozone's HF g_aa is about 2x the measured value, so ozone is expected to worsen; it stays in.
- Source: assumption, unconfirmed (rule set by me)
- Revisit if: a run fails (report it, never drop the molecule).

### D-348 · T-173 N4: independent verifier, mutation tests (2026-12-25)
- Result: no physics defect. The tests caught 23 of 27 mutations, covering sign flips and dropped factors in every London-orbital term, wrong centres of mass, swapped labels and wrong isotopologue masses. Two survivors changed nothing (the linear-axis zeroing; xi already symmetric). One was a real gap: principal axes from unweighted masses passed every test, because the test molecules are symmetric. A new HDO test with axes computed independently now catches it (checked by re-applying that mutation). Independent checks passed: far-apart Ne-Ne, Ne-He and Ar-Ar give g = 0; the dipole-shift isotope identity holds to 1e-14; GIAO and common origin converge on each other at aug-cc-pVQZ; cartesian and spherical bases agree; CPHF residuals are 2e-9 to 2e-8.
- Fixed (commit 0124051): precision loss far from the coordinate origin (7e-5 in g at 100 A; now centred and converged to 1e-11); elements beyond Kr refused (ECP bases ran silently all-electron); a docstring. Not fixed: PySCF's Krylov WARN lines (cosmetic); the private _magnetizability_giao accepts DF/X2C objects (the public API refuses them).
- Disclosed: to get an independent reference, the verifier downloaded the pyscf-properties source and ran it from the scratchpad through PYSCF_EXT_PATH, without installing it. The venv is unchanged (pyscf.prop is not importable). It agreed with the in-repo code to <= 5e-7 on 19 species. I did not ask for this. It touches D-29 (the install had been blocked), so it goes to the user, and it is not used further.
- g for the first 9 molecules came from the code before the fix; the fix moves g by < 1e-6 within 10 A of the origin, so they stand.
- Source: measured (verifier); fixes applied
- Revisit if: the user objects to the reference run.

### D-349 · T-173: computed g on the 19 — verdict "helps" by D-347, the held-out gain is tiny (2026-12-25)
- Result (T-168 -> with computed g, HF/aug-cc-pVTZ): held-out ten 0.692 -> 0.689 mA; all 19 0.796 -> 0.778 (-2.3%); pooled z rms 1.125 -> 1.056; bonds with |z| > 3 went from 7 to 3 (max 4.49, furan). E1 and E2 pass, so by D-347 the verdict is "helps".
- Where: thioformaldehyde 1.233 -> 0.776, formaldehyde 0.903 -> 0.748, SO2 0.517 -> 0.483 mA. The measured g gave 0.723, 0.724 and 0.484, so the computed g keeps 90%, 87% and 100% of the measured gain. Ozone got worse, 0.476 -> 0.802 (0.653 with measured g), because its HF g is 2x too large; water went 0.207 -> 0.228. The rings moved by <= 6% (acrolein -6%, cyclopropanone -2%, furan +2%, oxazole +2%): their |g| is about 0.1 or less, so the term is small there.
- Reading: the term is right where g is large and well computed, and it is the main remaining lever on the four C-H bonds T-168 left too sure. The held-out margin (0.003 mA) is too small to call a general accuracy gain. Ozone needs a better g (correlated, e.g. B3LYP London-orbital terms) or measured values.
- Cost: g took 1-60 min per molecule at aug-cc-pVTZ on shared CPUs (pyridine 60 min for 27 isotopologues; furan 47 min for 44). That is comparable to or more than a cached fit. cc-pVDZ also passed V (median 11.9%) and would be several times cheaper: an accuracy/efficiency trade, the user's call.
- Nothing ships (D-346). Turning the term on by default, or wiring computed g into run configs, is the user's call: a default/contract change that touches D-29.
- Source: rule pre-registered (D-347); outcome measured
- Revisit if: a correlated g is built, or the user turns the term on.

### D-350 · Q-266 auto-picked: B3LYP London-orbital terms for the in-repo g (T-174) (2026-12-25)
- Decision: add the XC functional's London-orbital terms (LDA and GGA, global hybrids; meta-GGA, range-separated and NLC refused) to the in-repo g. No new dependency; default off. Not doing: turning the term on, wiring g into configs, a cheaper basis (all the user's call).
- Why: HF's g fails on ozone (2x, D-344/D-349), and B3LYP was D-341's first-choice level.
- Alternatives considered: turn the term on / config wiring (user's call); cc-pVDZ g (a trade, user's call); done for now.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-351 · T-174 rules, set before any code or B3LYP number exists (2026-12-25)
- K (correctness), all required: K1, the KS magnetizability does not move when the molecule is translated, to 1e-6 au, for B3LYP, PBE and LDA (water, 6-31G*); K2, at aug-cc-pVQZ the B3LYP London-orbital g for D2O lies within the B3LYP common origin's own last basis step (aug-cc-pVTZ -> aug-cc-pVQZ) + 5e-4 per component, the same form as the HF test; K3, far-apart He-He gives |g| < 0.005 at B3LYP; K4, every existing g test passes unchanged (the HF path does not move).
- V (usefulness): the archived harness (scripts/archive/g_tensor_validation.py, B3LYP/6-31G(d) geometries, 31 measured components), g at B3LYP/6-31G(d). It validates if the median |relative error| <= 15%, there is no sign error where |g| >= 0.05, and at most 10% of components are off by more than 50% (D-341's bars). If 6-31G(d) fails, B3LYP/aug-cc-pVTZ is evaluated next; it is fixed here, before any B3LYP comparison. The first that passes is the level used. If neither passes, report and ask.
- N (the 19), only if V passes: g at the validated level, at the same B3LYP/6-31G(d) minima as T-173 (t173/gc/*.json geometry), into T-168's setup with tag _hfrho1gb. E1 and E2 are as D-347 (held-out ten < 0.692, all 19 <= 0.796; z rms in [0.6, 1.2], |z| > 3 count <= 7). E3 (better than HF g): the all-19 mean < 0.778 (T-173) and ozone < 0.802 mA. Verdict: helps / accuracy only / does not help as D-347, plus whether E3 holds.
- Source: assumption, unconfirmed (rules set by me)
- Revisit if: K fails (fix the code, never the tolerances).

### D-352 · T-174: the B3LYP London-orbital g validates at B3LYP/6-31G(d) (2026-12-25)
- Result: K1-K3 pass (translation drift <= 1e-7 au for svwn/pbe/b3lyp, 0.17 au with the GGA term removed; D2O at aug-cc-pVQZ inside the common origin's own step on all three axes; He-He 5e-8). K4: the HF tests pass; the old "b3lyp is refused" case was replaced by the functionals still refused (tpss, cam-b3lyp, wb97x), since refusing B3LYP was the thing T-174 removes.
- V at B3LYP/6-31G(d), 31 measured components: median |rel err| 7.6% (HF/6-31G 18.0%, HF/aug-cc-pVTZ 6.4%), none off by > 50% (HF/aVTZ 3), no sign errors. VALIDATES, so by D-351 this is the level used; aug-cc-pVTZ was not needed.
- Ozone g_A -3.99 against -2.97 measured (-35%; HF/6-31G -9.99, HF/aVTZ -5.86); SO2 g_A -19%; H2CS g_C +42% (a small component).
- Cost: 6-31G(d) is ~5x fewer basis functions than aug-cc-pVTZ, so g is much cheaper than T-173's (water 1 s).
- Source: rule pre-registered (D-351); outcome measured
- Revisit if: the verifier (T-174 N4) confirms a defect.

### D-353 · T-174 verifier: one defect (built-in VV10 accepted) fixed; a fast test now pins the grad(G) sign (2026-12-25)
- Found (independent verifier, 30 mutations, all reproduced by me where they mattered): K1-K4 hold. HF path bitwise identical to the parent commit. An independent finite-difference build of the XC terms matches the code to 3e-10. Two problems:
  - CONFIRMED defect: libxc's "vv10" (a GGA with VV10 built in, no nlc string) passed the refusal and gave a xi that moves 0.033 au under translation, with no error. Fixed: refuse when libxc reports built-in NLC, and when mf.do_nlc() is set. Tests: early refusal before any SCF, and mf.nlc = "vv10" on a B3LYP SCF.
  - CONFIRMED test gap: a flipped sign of grad(R x r) is invisible to translation invariance (those terms depend only on R_m - R_n). Only the 2.5-minute aug-cc-pVQZ test caught it. Added a 3-second test that builds the terms from their definitions with finite-difference gradients. The mutant now fails it.
  - Also fixed: two docstrings still said HF only; the K1 test's "0.17 au" became "about 0.1 au" (the verifier measured 0.12-0.14 on the test's geometry).
- Still a survivor: the mf.do_nlc() check alone, because the nlc-string and built-in checks cover every case it covers. It is kept as defence in depth.
- The 19's g used B3LYP, which the fix does not touch, so they stand.
- Source: verifier evidence, confirmed by me
- Revisit if: pyscf changes how NLC is flagged.

### D-354 · T-174: B3LYP computed g on the 19 — "helps" by D-351, and better than HF g (E3) (2026-12-25)
- Result (T-168 -> with B3LYP/6-31G(d) computed g): held-out ten 0.692 -> 0.688 mA; all 19 0.796 -> 0.767 (-3.6%); pooled z rms 1.125 -> 1.043; bonds with |z| > 3 went from 7 to 3 (max 4.49, furan). E1, E2 pass: "helps". E3 passes: against HF g (T-173) the 19 go 0.778 -> 0.767 and ozone 0.802 -> 0.703.
- Per molecule (none -> HF g -> B3LYP g -> measured g): thioformaldehyde 1.233 -> 0.776 -> 0.707 -> 0.723; formaldehyde 0.903 -> 0.748 -> 0.723 -> 0.724; SO2 0.517 -> 0.483 -> 0.482 -> 0.484; ozone 0.476 -> 0.802 -> 0.703 -> 0.653; water 0.207 -> 0.228 -> 0.226 -> 0.221. The rings move by <= 6%, as before.
- Reading: the computed g now does as well as the measured g where both exist, and it is available for every molecule. Ozone is worse with any g, measured included, so its remaining problem is not g. The held-out gain stays small (rings have |g| < 0.1), so this is not a general-accuracy step for rings.
- Cost: g took 1-60 s per molecule (pyridine 52 s for 27 species, against 60 min for HF/aug-cc-pVTZ). That makes it negligible next to a fit: no efficiency trade.
- Nothing ships (D-346). Turning the term on, or wiring computed g into run configs, stays the user's call (default/contract change; touches D-29).
- Source: rule pre-registered (D-351); outcome measured
- Revisit if: the offsets are refit with the term on, or the user turns it on.

### D-355 · Q-267 auto-pick (offset refit with the electronic term on) is moot; the pattern points at reference types (2026-12-25)
- Found: the bond-class offsets (data/bond_offsets_by_level.json, scripts/build_bond_offset_table.py) are the mean over the pool of theory-minimum minus reference bond length. No rotational constant and no correction enters, so a refit "with the electronic term on" would reproduce the table exactly. Q-267's rationale (offsets absorbed the missing term) was my assumption, unchecked; wrong.
- What fits instead: the molecules worse with any g (measured included) are ozone (reference: Tyuterev 1999, an effective potential fitted to infrared spectra) and water (Csaszar 2005, spectroscopic equilibrium structure from a fitted surface). Such an r_e likely absorbs the electronic (and nonadiabatic) effects into the fitted potential, so a fit that removes the electronic term is compared with a yardstick that kept it. Most of the 19 are r_e^SE, whose papers list the corrections they applied; SO2's is an experimental r_e (Flaud & Lafferty 1993). Unverified: no paper was read for this.
- Not done: no refit (it would change nothing). The departure goes to the user as Q-268.
- Source: assumption, unconfirmed (reading of code and reference metadata)
- Revisit if: the reference audit (Q-268 option 1) reads the papers.

### D-356 · Q-268 auto-picked: audit the 19 references for the electronic correction (2026-12-25)
- Decision: classify each reference structure by how it treats the electronic (g-tensor, a.k.a. electron-mass) correction, from the papers' own text, then re-score T-174's fits by class. No engine change, no new fits.
- Why: ozone and water, the two references from potentials fitted to spectra, are the two worse with any g (D-355).
- Alternatives considered: computed g opt-in/default (user's call); the three |z| > 3 bonds; done for now.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-357 · T-175 rule, set before any paper is read (2026-12-25)
- Classes: I, the structure includes the electronic / electron-mass correction; O, an r_e^SE or experimental r_e that omits it; A, an r_e from an effective potential fitted to spectra (absorbs it); U, the paper is unread or unclear. Classification only from a paper's own text, quoted with its location. The repo's own transcriptions count where they quote the paper (12 molecules are I that way: acrolein, aziridine, formic acid via Piccardo 2015's dagger footnote; cyclopropanone, furan, ketene, oxazole, pyridine, pyrimidine, thiazole, thiophene "electron-mass"; thioformaldehyde "electronic", Table 6). The seven others are read by agents given only the citation and the question, not the fit results.
- Score: per class, the mean change in bond rms (T-174 _hfrho1gb minus T-168 _hfrho1), all molecules and the large-g subset (parent max|g| >= 0.3: acrolein, formaldehyde, ketene, ozone, SO2, thioformaldehyde, water).
- H (reference type explains the sign): in the large-g subset, the I mean < 0 and the A+O mean > 0, each with >= 2 molecules. Otherwise not supported.
- Disclosure: the per-molecule changes are already known (D-354), so this test is post hoc and can only be suggestive. Nothing ships on it. If H holds, scoring like with like (term on only against references that include it) is a benchmark-method change, for the user.
- Source: assumption, unconfirmed (rule set by me)
- Revisit if: a paper cannot be read (it stays U, not guessed).

### D-358 · T-175: 16 of the 19 references include the electronic correction; water omits it; ozone and SO2 unread (2026-12-25)
- Classification (D-357), each from the paper's own text:
  - I, 16: acrolein, aziridine, formic acid, vinyl fluoride (Piccardo 2015's dagger, "denotes the inclusion of dB_el", read in the accepted manuscript; aziridine and formic acid are that paper's statement about the literature fits); formaldehyde (Penocchio 2016: "systematically included in our computations"); triazole (Bunn 2022 Table 5 b, "vibration-rotation interaction and electron-mass corrections"); chlorofluoromethane (Vogt 2014, abstract only: "...and electronic g-factors"); the other nine from the repo's transcriptions ("electron-mass" / "electronic" corrections). The electron-mass correction is the g-tensor term under another name.
  - O, 1: water (Csaszar 2005, preprint p. 10: "no electronic contributions to the effective rotational constants have been computed"; r_e^sp is experimental B0 corrected for vibration only, Table 6).
  - U, 2: ozone (Tyuterev 1999, abstract only: an effective potential fitted to spectra, the profile of A, not confirmed) and SO2 (Flaud & Lafferty 1993 unread; Demaison 2007 silent on it). Both are paywalled, and every copy was blocked.
- Score (T-174 change in bond rms, term on minus off): I mean -0.047 mA over 16; large-g I (acrolein, formaldehyde, ketene, thioformaldehyde) -0.182. O (water) +0.019. U: ozone +0.226, SO2 -0.035.
- Verdict by D-357: H not supported. A+O has one large-g member (water); the rule needed two. The direction is as predicted where it can be tested.
- What it does settle: for 16 of 19 references the term-on fit is the like-for-like comparison. The engine's default (term off) is therefore scored against references that removed the effect: a mismatch against the engine, not in its favour. Ozone's case stays open. Demaison 2007 (Sec. 2.3) calls its magnetic correction "extremely large" (dB_el(A) -36.9 MHz).
- Nothing ships. Scoring like with like, and the default, stay the user's call (Q-267/268 option 2).
- Source: papers' text (agents' quotes spot-checked against the saved text and one page image)
- Revisit if: the ozone or SO2 paper becomes readable (the user could supply them).

### D-359 · Q-269 auto-picked: why three bonds' error bars are still too tight (T-176) (2026-12-25)
- Decision: diagnose, then test one remedy under a pre-set rule; measurement only.
- Why: furan C3-H (two bonds, z -4.49) and oxazole C4-H (z -3.06) are the three |z| > 3 left in T-174, unchanged by the electronic term. Their cause is known (D-327, D-330, D-332): our B3LYP/6-31G(d) vibrational correction errs on the deuterated rows 2-5x more than the HF-B3LYP difference predicts, and the error is 99% geometry-like, so the fit cannot see it.
- Alternatives considered: computed g opt-in/default (user's call); the ozone/SO2 papers (the user's to supply); done for now.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-360 · T-176 rule: a proportional-error model sized by each isotopologue's planarity mismatch, set before computing it (2026-12-25)
- Model (no reference, nothing fitted): our correction for isotopologue i, delta_i = (dA, dB, dC), is off by a fraction f_i of itself, so the error is e_i = f_i delta_i. A planar molecule's corrected constants must satisfy C = AB/(A+B). Linearised, the mismatch m_i = C - AB/(A+B) of the corrected constants equals f_i dp(delta_i), with dp(v) = v_C - (B^2 v_A + A^2 v_B)/(A+B)^2. So f_i = m_i / dp(delta_i) and the predicted error is e_pred_i = f_i delta_i, including its geometry-like part. Motivation: T-170 found the mismatch tracks the realised non-shared C error at r -0.99 but 10x smaller. A proportional error of a mostly geometry-like correction would be mostly geometry-like too.
- Data: T-174's fits (_hfrho1gb): t161 constants (obs = corrected, delta, be_ref, e_real, sig_ind). Planar molecules only, tested as T-170 does (be_ref exactly planar). Non-shared parts: subtract each constant type's mean over isotopologues, for realised and predicted alike. Guard: an isotopologue with |dp(delta_i)| < 1% of max|delta_i| gets no prediction; such rows are counted.
- Measures, pooled over planar rows A, B and C: r = corr(ns, ns_pred); slope of ns on ns_pred through the origin; z rms of ns with sigma = sig_ind, and with sigma = sqrt(sig_ind^2 + ns_pred^2); the |z| > 3 count. Also reported: furan's and oxazole's rows, per molecule.
- S (worth building into a fit): r >= 0.7 AND slope in [0.5, 2] AND the new z rms in [0.6, 1.5]. If S passes, a fit-level test of the 19 with its own rule is the next task. If it fails, report and stop: no tuning of a factor (no calibration on the validation set).
- Source: assumption, unconfirmed (rule set by me)
- Revisit if: the guard drops more than a quarter of the rows (then the model is ill-posed, and the report says so).

### D-361 · T-176: the planarity-sized proportional error model fails its rule; the three tight bonds stay (2026-12-25)
- Result (D-360; T-174's recorded constants, 720 planar rows, 45 dropped by the guard): r(ns, pred) +0.62 (bar 0.7), slope 3.18 (bar <= 2), z rms 1.96 -> 1.45 (in range), |z| > 3 79 -> 33. S fails. Nothing is built, and no factor is tuned.
- Where it works and where it does not: r >= 0.78 with slope 0.75-2.15 in thiazole, thiophene, vinyl fluoride, thioformaldehyde, ketene and SO2. The sign is wrong in formaldehyde (r -0.99), furan (-0.44) and oxazole (-0.26), the two target molecules included. Formic acid and triazole show none (|r| < 0.1). So the correction's error is not a fraction of itself in the molecules that matter here. Where z improves there, it is inflation, not prediction.
- Where the three bonds stand: the cause is as D-327/D-332 found, our correction's error on the deuterated rows, about 4x the width estimate and geometry-like. Untried remedies: a better correction level, where only anharmonic force fields beyond B3LYP would change it (D-336 ruled out the basis), an efficiency trade; or widths with a calibrated factor (empirical calibration, against the user's stated preference).
- Source: rule pre-registered (D-360); outcome measured
- Revisit if: a correlated-level force field is run on furan or oxazole.

### D-362 · Q-270 auto-picked: calibration-free MP2 bond targets on the current best setup (T-177) (2026-12-25)
- Decision: measure bond_targets: mp2 (D-284/D-285, opt-in) stacked on T-168 + B3LYP computed g (_hfrho1gb, D-354) on the 19; compute the 8 missing MP2(fc)/cc-pVTZ minima. Measurement only.
- Why: the user asked for a way around empirical calibration. MP2 targets beat the class offsets in T-148 (D-283), but they have never been measured with rho 1, the HF level estimate or computed g. Their cost per molecule is one MP2 optimisation, already opt-in.
- Alternatives considered: computed g opt-in/default (user's call); a correlated-level force field on furan/oxazole (hours; a trade); done for now.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-363 · T-177 rule, set before any MP2 minimum or fit is run (2026-12-25)
- Runs: the 19 B3LYP/6-31G(d) fits as D-354 (QRHO 1.0, QLDIFF ldiff_hf.json, QGT t174/gb), with the tilt's targets from each molecule's own MP2(fc)/cc-pVTZ minimum (t165/qeng11.py with QTARGETS=mp2, tag _hfrho1gbm2). Each minimum is started from the engine's HF/6-31G theory geometry (no reference geometry read) and must converge (max gradient < 1e-5 Ha/A). A molecule whose minimum fails is reported and scored on its offsets row, as the engine falls back.
- H (helps): (a) held-out ten mean bond rms < 0.688 mA AND all 19 < 0.767; (b) pooled z rms in [0.6, 1.2] AND |z| > 3 count <= 3.
- Reported either way: per-molecule change, better/worse counts, angle rms, MP2 minutes per molecule.
- Nothing ships and no default changes: mp2 stays opt-in. If H holds, making it the default is an efficiency trade (the user's call).
- Source: assumption, unconfirmed (rule set by me)
- Revisit if: an MP2 minimum fails to converge on more than two molecules.

### D-364 · T-177: calibration-free MP2 bond targets do not help on the current best setup; offsets stay (2026-12-25)
- Result (D-363; 19 B3LYP fits, all 8 new MP2(fc)/cc-pVTZ minima converged, all fits rc 0): held-out ten 0.688 -> 0.783 mA, all 19 0.767 -> 0.772, angles 0.087 -> 0.084 deg, z rms 1.043 -> 1.077, |z| > 3 3 -> 3 (furan 4.49, oxazole 3.13). Better 9, worse 10. H(a) fails, H(b) holds: "does not help". Nothing ships; mp2 stays opt-in.
- Where it helps: molecules the class offsets cover poorly: ozone 0.70 -> 0.25, chlorofluoromethane 2.13 -> 1.21, water 0.23 -> 0.09, pyridine 0.79 -> 0.69, pyrimidine 0.89 -> 0.78. Where it hurts: thiazole 0.68 -> 1.16, thiophene 0.67 -> 0.95, ketene 1.04 -> 1.66, aziridine 0.77 -> 0.92, cyclopropanone 1.44 -> 1.63.
- Why (by bond class, fitted error, 19 pooled): MP2 brings its own systematic errors. C-N mean +0.28 -> +1.06 mA (7 bonds), C=O +0.06 -> +0.56, C-O +0.05 -> +1.78 (2); C-H rms 0.86 -> 0.77, C-C 0.94 -> 0.80, C-F 2.08 -> 1.34, O-O 0.70 -> 0.25. They are about as large as what the calibrated offsets leave. B3 (b) predicted C=O and sulfur (cc-pVTZ lacks sulfur's tight d).
- Against T-148 (D-283, MP2 better at B3LYP on five, 1.287 -> 0.947): that gain does not survive rho 1, the HF level estimate and computed g. D-283's proposal to make MP2 the default (page item 26 A) loses its evidence.
- No hybrid (MP2 for some classes, offsets for others) is chosen from these numbers: that would be tuning on the validation set. Any such rule needs molecules not yet seen.
- Cost: MP2 minima 0.1-60 min per molecule (here 0.1-20).
- Source: rule pre-registered (D-363); outcome measured
- Revisit if: a better calibration-free level (CCSD(T) targets, or MP2 with sulfur's tight d) is run, or new held-out molecules arrive.

### D-365 · Q-271 auto-picked: an out-of-sample check of the current best setup (T-178) (2026-12-25)
- Decision: test T-168 + B3LYP computed g (_hfrho1gb settings) against the engine default on molecules that played no part in choosing any of its settings. Measurement only.
- Why: every setting since T-161 was chosen on the same 19. Whether the gains (bonds 1.39 -> 0.77 mA over the 19 against the default "measurement" placement) carry to other molecules is what any default decision needs.
- Alternatives considered: computed g opt-in/default (user's call); CCSD(T) targets (hours; a trade); done for now.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-366 · T-178 rule, set before any run (2026-12-25)
- Molecules: benzene and maleic anhydride (transcribed validation entries, not among the 19, and no part in choosing rho 1, the HF level estimate or computed g; they did inform earlier offset-tilt decisions, T-14x), plus pyridazine only if an agent finds its isotopologue constants and r_e^SE openly (Owen et al. 2021) and a separate re-read finds 0 wrong values, before any fit of it.
- Runs, B3LYP/6-31G(d), t165/qeng11.py on wt163: default = mode meas (the engine's measurement placement, rho 0.99, no electronic term); best = mode ldiff with QRHO 1.0, the HF estimate (HF and B3LYP meas logs, t163/levels2.py's entry()) and QGT = B3LYP computed g at the B3LYP minimum (t174 method). HF logs: t155/logs3 (e3), as T-163.
- O (gains hold out of sample): best's mean bond rms over the new molecules below default's, AND best better on all but at most one molecule, AND best has no |z| > 3 with pooled z rms in [0.5, 1.5] (wider than D-363's range: few bonds).
- Reported either way: per molecule bonds, angles, max|z|, run minutes.
- Nothing ships; no default changes.
- Source: assumption, unconfirmed (rule set by me)
- Revisit if: a run fails, or pyridazine's data cannot be read openly (then two molecules decide, and the report says the test is thin).


### D-367 · T-178: the current best setup holds its out-of-sample rule on two new molecules, narrowly (2026-12-25)
- Result (D-366, B3LYP/6-31G(d), default = meas, best = _hfrho1gb): benzene 0.367 -> 0.633 mA (worse; C-C +0.51 -> +0.85, C-H +0.12 -> -0.29 with its sd 2.7 -> 0.16, max|z| 1.82); maleic anhydride 1.107 -> 0.713 mA (better; angles 0.105 -> 0.036 deg; C-O -1.04 -> +0.09, C2-C3 +1.90 -> +1.06; max|z| 0.92). Mean 0.737 -> 0.673 mA (-9%), better 1/2, no |z| > 3, pooled z rms 0.41 -> 1.33 (in [0.5, 1.5]). O holds as written.
- Read with care: with two molecules "better on all but at most one" passes on 1 of 2, so that clause did not bite; the mean is carried by maleic anhydride's larger errors, and benzene, already accurate under the default, got worse. The widths went from loose (z rms 0.41) to about right (1.33), but benzene's C-H is now too sure (sd 0.16 mA for a 0.29 error).
- Cost: benzene 13 min (seeded cache) vs 249; maleic anhydride 170 vs 171 min.
- Nothing ships; no default changes. Evidence for a default decision is: 19 in-sample (0.767 vs 1.394) plus this thin out-of-sample pass.
- Source: rule pre-registered (D-366); outcome measured
- Revisit if: more held-out molecules (B5) are run; benzene's C-C/C-H shift is traced (HF level estimate or rho 1).

### D-368 · Q-272 auto-picked: more out-of-sample molecules for the best setup (T-179) (2026-12-25)
- Decision: find two or three more molecules outside the 21 transcribed entries and the offset pool, transcribe them from open sources (a separate re-read must find 0 wrong values), and score best against default by a rule committed before any fit. Measurement only.
- Why: T-178 (D-367) passed on two molecules, one better and one worse; any default decision needs more than that.
- Alternatives considered: trace benzene's regression (diagnosis only); make the best setup the default (user's call); done for now.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-369 · T-179 rule, set before any search result or run (2026-12-25)
- Molecules: those meeting D-226's bar (r_e^SE with CCSD(T)-level or two-level-agreeing corrections, <= 0.5 mA at 1-sigma on every bond (a 2-sigma figure halved, an unstated level read as printed), isotopologue ground-state constants with sigmas, semirigid, <= 12 atoms, openly readable), outside the 21 entries and the offset pool, not already failed by D-226/D-239 (glycolaldehyde, pyridazine, closed 1,2,3-triazole supplement). At most three, fewest atoms first (runtime). Each transcribed and re-read with 0 wrong values before any fit.
- Runs: as D-366 (default = meas; best = _hfrho1gb settings), plus an HF meas log per molecule for the level estimate.
- O2, on the pooled out-of-sample set P = benzene, maleic anhydride and the new molecules: best's mean bond rms over P below default's, AND best better on a strict majority of P (L-24: this clause can fail at n >= 3), AND best has no |z| > 3 on the new molecules, with pooled z rms over P in [0.5, 1.5]. The new molecules alone are reported beside it.
- If no molecule meets the bar: nothing runs, and the report says the out-of-sample evidence stays at two molecules.
- Nothing ships; no default changes.
- Source: assumption, unconfirmed (rule set by me)
- Revisit if: a run fails.

### D-370 · T-179: the best setup holds its pooled out-of-sample rule with hydrazoic acid added (2026-12-25)
- Search (D-369 bar, one agent, ~35 molecules checked): one passes, hydrazoic acid (Owen et al. 2022, CCSD(T)/cc-pCV5Z vibration-rotation and electron-mass corrections, 0.28 mA at 1-sigma, 14 species; constants: the fit's determinable constants from Owen's thesis Table 2.6 with Amberger's 2015 thesis S-fit sigmas). Near misses: 1H-1,2,3-triazole (12 of 13 species open), MgCCH/CaCCH (linear, B0 only). Entry 6c8fc3e; independent re-read 0 wrong values (20cee4f).
- Result (B3LYP/6-31G(d), engine of wt163 + the entry): hydrazoic acid 3.684 -> 1.960 mA (N1-N2 -4.21 -> -2.13, N2-N3 +4.77 -> +2.64, H-N1 +0.49 -> -0.00), angles 0.142 -> 0.114 deg, max|z| 1.17 -> 0.90. Pooled P (benzene, maleic anhydride, hydrazoic acid): mean 1.720 -> 1.102 mA, better 2/3, z rms 0.50 -> 1.27, max|z| 1.82. Every O2 clause holds: O2 HOLDS.
- Read with care: the pattern across the three is that the best setup helps where B3LYP is poor (hydrazoic acid's azide bonds, maleic anhydride) and hurts where the default is already good (benzene). The N-N bonds still sit 2-3 mA off, within their widths. A's harmonic vibration correction is very uncertain for this 611 GHz rotor (HF -5212, B3LYP -1201 MHz against the source's CCSD(T) -1987), so the fit leans on B and C (A's width ~4800 MHz; the HF level estimate adds 3281).
- Cost: 6 min default, 1 min best (seeded cache); HF baseline 1 min.
- Nothing ships; no default changes. Out-of-sample evidence: 3 molecules, 2 better.
- Source: rule pre-registered (D-369); outcome measured
- Revisit if: more held-out molecules become available (B5), or benzene's regression is traced.

### D-371 · Q-273 auto-picked: trace which part of the best setup moves each out-of-sample molecule (T-180) (2026-12-25)
- Decision: one-part-off fits on benzene, maleic anhydride and hydrazoic acid; diagnosis only.
- Why: the best setup helps where B3LYP is poor and hurts benzene (D-370); a default decision needs to know whether one part causes the harm and whether it is the same part that carries the gains.
- Alternatives considered: make the best setup the default (user's call); the user supplies 1H-1,2,3-triazole's missing species; done for now.
- Cost of the choice: the three molecules become diagnostic; a refinement chosen from this cannot be tested on them, and the open pool of held-out candidates is nearly exhausted (D-370).
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-372 · T-180 rule, set before any run (2026-12-25)
- Variants (B3LYP/6-31G(d), engine wt179 = wt163 + the hydrazoic acid entry; caches seeded from the meas and best runs, which hold geometry-only quantum results): no-rho = ldiff + HF estimate + g, rho 0.99 (tag _hfgb); no-HF = meas + rho 1 + g (tag _rho1gb); no-g = ldiff + HF estimate + rho 1 (tag _hfrho1).
- Per molecule and part X: d_X = bond rms(best without X) - bond rms(best); reported with z rms and max|z| of each variant.
- Benzene's regression R = 0.633 - 0.367 = 0.266 mA: part X explains it if removing X brings benzene below 0.500 mA (recovers more than R/2). For hydrazoic acid and maleic anhydride, gain G = default - best: X carries the gain if removing X loses more than G/2. No single part over half: reported as shared.
- Reported either way: whether the part that explains benzene also carries the gains (a trade) or not (separable; any refinement would need new held-out molecules to test).
- Nothing ships; no default changes.
- Source: assumption, unconfirmed (rule set by me)
- Revisit if: a run fails.

### D-373 · T-180: benzene's regression and the gains come from the same two parts, a trade (2026-12-26)
- Result (one-part-off fits, B3LYP/6-31G(d), bond rms in mA; d = without X minus best):
  - benzene (best 0.633, default 0.367): without rho 1 0.459 (d -0.174); without the HF estimate 0.363 (-0.270); without g 0.641 (+0.008).
  - maleic anhydride (best 0.713, default 1.107, G 0.394): without rho 1 1.058 (+0.345); without HF 1.099 (+0.385); without g 0.752 (+0.039).
  - hydrazoic acid (best 1.960, default 3.684, G 1.724): without rho 1 2.120 (+0.160); without HF 3.682 (+1.722); without g 1.954 (-0.006).
- Verdict by D-372: rho 1 and the HF estimate each explain benzene's regression (removing either alone brings it under 0.500). The HF estimate carries the gain on hydrazoic acid; both carry it on maleic anhydride. The parts behind the harm are the parts behind the gains: a TRADE, not separable. Computed g moves none of the three (|d| <= 0.04 mA), as D-354 found for rings.
- Not foreseen by the rule: on benzene and maleic anhydride two parts each pass, so they act together (with either one off, most of the effect is gone). The rule's "shared" case assumed no single part passes. Reported as measured.
- Read with care: on benzene the pair narrows the widths (median sd 1.73 -> 0.35 mA) while C-C moves away (+0.51 -> +0.85, sd 0.54); without HF C-C is +0.50, without rho 1 +0.56. On maleic anhydride it also narrows (C2-C3 sd 3.3 -> 1.1) while the bonds move toward the reference.
- Implication: no one-part change keeps the gains and drops benzene's regression. Computed g is inert on these three but helps the 19's small molecules (D-354), so it stays in the best setup.
- Cost: 9 fits, about 13.5 h wall clock (two lanes, 2 threads each); a container restart at 02:26 cost about 5 min (the coordinate-keyed cache replayed 142 Hessians).
- Nothing ships; no default changes. The three are now diagnostic (D-371).
- Source: rule pre-registered (D-372); outcome measured
- Revisit if: new held-out molecules become available (B5), or a change targets the HF estimate and rho 1 together.

### D-374 · Q-274 auto-picked: faster fits with no change in results (T-181) (2026-12-26)
- Decision: profile a fit and land only speedups whose effect on results is no larger than the code's own noise.
- Why: a cold benzene fit takes ~4 h; 2(3N-6) displaced Hessians for the cubic force field are ~90% of its Hessians (benzene 60 of 67, maleic anhydride 42 of 49, hydrazoic acid 12 of 19); a speedup with no accuracy cost is not a trade.
- Alternatives considered: start-geometry fix (B4a); the default decision (user's call, never auto-picked); done for now.
- Departure from the option as worded: "bit-identical" is not reachable. The backend chains each SCF from the previous geometry's density, so any reordering changes the last digits. The bar is the change that reordering the same calls makes, measured before any speedup is judged.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-375 · T-181 profile and rule, set before any speedup is built or measured (2026-12-26)
- Profile (benzene, one B3LYP/6-31G(d) analytic Hessian, SCF from scratch; SCF is 3% of it): 1 thread 445 s, 2 threads 219 s, 4 threads 174 s. Concurrent: 2 processes x 2 threads 227-232 s each (116 s per Hessian); 4 x 1 thread 471-526 s (123-131 s per Hessian). Symmetry (operations of the fitted geometry, HF/STO-3G mode shapes): the minus step is the image of the plus step for 19 of benzene's 30 modes, 12 of maleic anhydride's 20, 1 of hydrazoic acid's 6.
- Changes, both opt-in and default off (on by default is the user's call): (S) cubic_symmetry: in the normal-mode cubic loop, where an operation of the reference geometry (like-mass atom permutation + orthogonal map about the centre of mass, residual <= 1e-5 A) maps the plus-step displacement onto the minus-step one, the minus-step Hessian is the transformed plus-step one, with no quantum call; (P) hessian_workers W: the displaced Hessians run W at a time in separate processes, threads split evenly, each SCF started from the reference geometry's density.
- K, off is unchanged: with both off, the displaced Hessians are requested in the same order as before (test), and a cold hydrazoic acid fit at 2 threads reproduces T-179's meas result exactly (bond, angle, z rms, max|z|, median sd, every bond error).
- Floor F, per molecule (hydrazoic acid, maleic anhydride): the current sequential code with each mode's two displaced Hessians in the opposite order (minus first), 4 threads, against the existing meas runs (base: T-179, T-178). F_bond = max over bonds |error(F) - error(base)|; likewise F for angle rms, z rms, max|z|, median sd.
- Exactness E: with S and P on (W = 2, 2 threads each), each quantity within max(2 F, eps) of base, eps = 0.002 mA (bond errors, median sd), 0.0005 deg (angle rms), 0.002 (z rms, max|z|).
- Speed V: maleic anhydride's fit wall clock with S and P at most 0.75 x F's (both on the whole machine); its displaced-Hessian calls reported against the symmetry count.
- Outcome: K, E and V all pass -> land both opt-in and ask the user about defaults. E fails -> report the sizes; whichever part fails does not land. Nothing changes a default.
- Source: assumption, unconfirmed (rule set by me)
- Revisit if: a run fails.

### D-376 · T-181 outcome: the workers are correct and 19% faster on maleic anhydride (V not met); symmetry engages on no real geometry (2026-12-26)
- K (off unchanged): with both off, the request order is the old one (test), and the verifier found off mode bit-identical to the old code in 25 deterministic cases (HF/STO-3G, single thread) and through both optimizer call sites. The cold HN3 B3LYP fit matches T-179 to ~1e-11 mA, not bit for bit: its first cached call (the Hessian at the correction-level minimum, before any T-181 code) already differs by 1.7e-13 Eh, so a threaded fit does not reproduce itself exactly. Old-vs-old control (the pre-T-181 tree, same settings, 17:21): the old code differs from T-179 by the same amount (bond errors -1.8e-11 .. +1.2e-11 mA; new vs old -9e-12 .. -1e-12). K holds in substance: off is unchanged to the code's run-to-run noise.
- Floor F (minus step first, 4 threads): HN3 bond errors move <= 0.00218 mA; maleic <= 0.00105 mA (6952 s alone on the machine).
- E (S+P, W = 2 x 2 threads): HN3 bond errors move <= 0.00141 mA (bar 0.00435), angle 1.8e-4 deg (bar 5.4e-4); maleic <= 0.00059 mA (bar 0.00211), angle 1.1e-5 deg; z rms, max|z|, median sd <= 3e-4 on both (bar 2e-3). PASS.
- V: maleic 5644 s vs F's 6952 s = 0.81 (bar 0.75). FAIL. Its 42 cubic Hessians took 112 s each through the workers against ~145 s in sequence at 4 threads (-23%); the rest of the fit (~1000 s) is unchanged. The profile's 0.67 was benzene's; a maleic Hessian scales better on 4 threads. HN3 461 -> 346 s (0.75).
- Symmetry: 0 minus steps from symmetry on both (HN3 0 of 6, maleic 0 of 21). The theory start geometries are symmetric only to ~1e-5 A (HN3 out of plane 6e-6 A, maleic 2.5e-5 A), and each operation is built from two reference atoms, so its residual is 2.3e-5 .. 7.9e-5 A, above the 1e-5 A gate. D-375's counts (12 of 20 for maleic) used the finder's 1e-3 A tolerance.
- Not foreseen by the rule: V failing alone (it named only E failing). Both stay as committed: opt-in, off by default; nothing changes a default. Removing cubic_symmetry, or making it engage, is the next decision (Q-275).
- Verifier: no code bug; its mutation runs found the first test file weak (13 of 28 mutants lived, all transform-convention ones among them); after two rounds of added tests 26 of 31 die, the rest harmless or since killed.
- Source: rule pre-registered (D-375); outcome measured
- Revisit if: the reference geometry is symmetrised (symmetry would then engage), or a backend's Hessians scale worse with threads (the workers gain more).

### D-377 · Q-275 auto-picked: make cubic symmetry engage (T-182) (2026-12-26)
- Decision: with cubic_symmetry on (opt-in), make the reference geometry exactly symmetric and the Hessian symmetric before sampling the cubic, then re-measure maleic anhydride and hydrazoic acid by D-375's floor.
- Why: T-181 symmetry skipped 0 of 27 minus steps because the minima are symmetric only to 1e-5 .. 8e-5 A (D-376); on the cached reference Hessians symmetrisation gives 1 of 6 (HN3) and 13 of 21 (maleic) skips, moving the geometry 2.5e-6 / 1.8e-5 A.
- Alternatives considered: back to accuracy (benzene's C-C under the best setup); remove cubic_symmetry; done for now.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks another option.

### D-378 · T-182 rule, set before the runs (2026-12-26)
- Floor F: D-375's (HN3 bond errors 0.00218 mA, maleic 0.00105 mA; the other quantities as recorded there).
- E: with S (now symmetrising) and P on (W = 2, 2 threads each), on HN3 and maleic anhydride, each quantity within max(2 F, eps) of base (D-375's eps).
- V: maleic anhydride's fit wall clock at most 0.75 x 6952 s = 5214 s, alone on the machine; report its cubic Hessians (13 of 21 minus steps expected from symmetry) and HN3's (1 of 6).
- Off: unchanged by construction (the new code runs only with cubic_symmetry on; the off-path tests are array_equal), so no new K fit.
- Outcome: (a) E passes on both and V passes -> keep it in cubic_symmetry (opt-in) and ask the user about defaults; (b) E passes on both, V fails -> keep it opt-in, report the time; (c) E fails on either, whatever V -> report the sizes and revert the symmetrisation (a speedup that moves results past the floor is a trade, flagged not landed), and recommend removing cubic_symmetry, which then engages on nothing. Nothing changes a default.
- Source: assumption, unconfirmed (rule set by me)
- Revisit if: a run fails.

### D-379 · T-182 outcome: symmetrising the reference moves a bond error past the floor, so it is reverted (2026-12-26)
- Result (S+P, W = 2 x 2 threads, e60d9c4, alone on the machine): maleic anhydride E FAILS on one quantity: a bond error moved 0.00218 mA against its bar of 0.00211 (2 F); the other bonds moved <= 0.00177; angle 6.5e-5 deg (bar 5e-4), rms z 1.2e-4, max|z| 5.8e-4, median sd 2.8e-5 (bars 2e-3). V passes: 4226 s against 6952 (0.61, bar 0.75); 29 cubic Hessians, 13 minus steps from symmetry (largest residual 6.9e-15 A); the reference moved 5.9e-5 A RMS. HN3 E passes (bonds <= 0.00132, bar 0.00435; 1 of 6 skipped).
- Decision: outcome (c) of D-378, as written. harmonic_alpha.py and quantize.py are back to T-181 (byte-identical to 8b227b8); the worker fixes and their tests (e60d9c4, 5750f08) stay. Removing cubic_symmetry, which again skips nothing on real minima, is recommended (Q-276).
- Why: the moved bond error is 5e-4 of the median measurement sd (4.06 mA), but the bar was set before the run, and a speedup that moves results past the floor is a trade, flagged and not landed.
- Alternatives considered: keep it under a wider bar (widening a gate after the result; L-19, L-24); keep the code with symmetrize_reference off (then cubic_symmetry is T-181's option, which skips nothing).
- Source: assumption, unconfirmed (D-378 applied as written)
- Revisit if: the user accepts a ~5e-4 sigma change for a fit 39% faster with workers on symmetric molecules (the code is at b8f3e9c, e60d9c4).

### D-380 · Q-276 auto-picked: remove cubic_symmetry (T-183), then back to accuracy on benzene's C-C (T-184) (2026-12-26)
- Decision: (a) remove the cubic_symmetry option, its code and tests; a config that still sets it is refused with a message saying why. (b) Next, trace why the best setup hurts benzene's C-C bonds (D-373), aiming for a change that keeps the maleic anhydride and hydrazoic acid gains.
- Why: without the symmetrisation (D-379) cubic_symmetry skips nothing on real minima; D-378 (c) recommended removing it. Accuracy is the loop's aim.
- Alternatives considered: keep cubic_symmetry as is; restore the symmetrisation as an opt-in trade (the user's call, never auto-picked); hessian_workers on by default (the user's call, never auto-picked); done for now.
- Source: auto-picked, no answer in 15 min (deadline 19:56 UTC)
- Revisit if: the user wants the symmetrisation trade (code at b8f3e9c, e60d9c4; the option itself at 8b227b8).

### D-381 · T-184 trace and Stage A rule, set before the Laurie numbers are computed (2026-12-26)
- Trace (read from the best-setup output, t165/out/b3lyp_benzene_e6_ldiff_hfrho1gb.json, before this rule): benzene's data are seven deuterated species only. The realised correction errors (obs - be_ref) trend with the number of D: A -2.86 MHz (C6H5D) .. -2.02 (C6HD5), B -2.54 .. -1.81, C -1.36 .. -0.94. Under rho 1 only a common offset per type is shared, so the trend (about 0.3 MHz on A) is left to the rows' independent widths (stated 0.04-0.11 MHz): benzene's z rms 1.70, widths 1.73 -> 0.35 mA. This is D-327 / D-332's deuterated-row correction error, seen on benzene.
- Hypothesis: the trend is a Laurie-type isotope effect left in the correction: the corrected constants behave as if each X-D bond were a little longer or shorter than X-H. A nuisance parameter delta (every X-D bond lengthened by delta, X-H unchanged) would then absorb it instead of r(C-H) and r(C-C).
- Stage A (t184/laurie.py; no quantum calls; the 22 best-setup outputs b3lyp_*_e6_ldiff_hfrho1gb.json; rows with s_corr > 0; reference geometries from the pool): per molecule and type, the shared direction is the rows' s_corr vector (what rho 1 absorbs); everything below has it removed by least squares with weights 1/stated^2. ns = realised error less its shared part; v_L = dB/d(delta) at the reference geometry; J = all Cartesian geometry derivatives. Shares of ns (weighted): f_L by v_L alone, f_G by J (D-332 found ~0.99), f_GL by [J, v_L].
- Benzene test (B): fit ns by least squares on the two D6h parameters (r_CC, r_CH, symmetric stretches) alone and with delta; data-driven bond shifts with delta must be at most half of those without, for both bonds.
- Pool test (P): over the 19's molecules with deuterated rows (at least 2 rows per type), median f_L / f_G >= 0.5, and the fitted delta has one sign in at least two thirds of them.
- Outcome: B and P pass -> propose an opt-in Laurie nuisance term (one delta per molecule, flat) to the user; not auto-picked, since it adds a mass-dependent term to the joint fit (the user's "not a ME engine" condition is theirs to read). Either fails -> report; T-184 closes as diagnosis (the regression is the known deuterated correction error, remedied only by a better correction level, an efficiency trade, or calibrated widths, against the user's stated preference).
- Caveat recorded now: benzene found the hypothesis, so it cannot count as held out for any remedy built from it; maleic anhydride and hydrazoic acid have no deuterated rows, so such a term cannot touch their gains.
- Source: assumption, unconfirmed (rule set by me)
- Revisit if: the script finds fewer than four deuterated molecules in the 19 (then P is too thin to read).

### D-382 · T-184: benzene's regression is the known deuterated-row correction error; a Laurie term cannot remove it (2026-12-26)
- Stage A (t184/laurie.py, laurie.json; rule D-381): B FAILS: on benzene the Laurie direction is exactly what r_CC and r_CH changes produce once the shared offset is removed (share 1.000000), so a free delta is not identifiable there (the three-parameter fit is singular). P FAILS: over the 16 deuterated molecules of the 19, median f_L / f_G 0.26 (bar 0.5); f_G 0.94-1.00 everywhere (D-332's geometry-like error, reproduced). The fitted delta has one sign in 15 of 16 (-0.05 .. -0.65 mA: our corrected constants act as if X-D were shorter than X-H; water +0.13 the exception), so the effect is real but carries about a quarter of the error. Mostly Laurie-shaped: formaldehyde 0.95, thioformaldehyde 0.92, hydrazoic acid 0.96 (outside the 19); hardly: furan 0.05, aziridine 0.04, ketene 0.12.
- Benzene's data alone (shared part removed, no prior) pull C-C +8.7 mA and C-H -2.1 mA, 93% of its non-shared error; the best setup's narrow widths let about a tenth of that through (C-C +0.85, z rms 1.70).
- Decision: T-184 closes as diagnosis; no engine change. Benzene's regression under the best setup is D-327 / D-332's deuterated-row correction error, and on benzene it cannot be told from a geometry change in its two parameters, so no data-side nuisance term can take it out. What is left is the user's: a better correction level (an efficiency trade) or calibrated widths (against the stated preference); or finding that part of it is the references' own (D-332's open question).
- Correction to D-381: maleic anhydride (D2 species, 15 rows) and hydrazoic acid ([2H] species, 21 rows) do have deuterated rows; I wrote otherwise without checking. Nothing here depends on it (both are outside the 19 and not in P).
- Source: rule pre-registered (D-381); outcome measured
- Revisit if: a correlated-level force field is run on a deuterated molecule, or the references' own residuals are separated from ours.

### D-383 · Q-277 auto-picked: whose error is the deuterated-row trend (T-185) (2026-12-26)
- Decision: diagnosis from data already in the entries, no quantum calls, no engine change.
- Why: D-332 left open whether the geometry-like miss is our correction's or the references'; it decides whether the biggest remaining accuracy limit (16 of 19 molecules, D-382) is ours to fix.
- Alternatives considered: measure an MP2 force field on formaldehyde (measurement only); fix B4(b), a linear start with a held table crashes; done for now.
- Source: auto-picked, no answer in 15 min (deadline 20:25 UTC)
- Revisit if: the user picks another option.

### D-384 · T-185 reading rule, set before the split is computed (2026-12-26)
- Found before this rule (entries only, no numbers computed): four entries store the source's own vibrational corrections per row: acrolein at CCSD(T) (the reference's level), MP2, B3LYP/SNSD and B3LYP/AVTZ (Piccardo 2015 SI Table 1); aziridine, formic acid and maleic anhydride at B3LYP/SNSD (their references' level). The other references use CCSD(T) (benzene, the McMahon-group rings, ketene, thioformaldehyde, cyclopropanone, hydrazoic acid) or B2PLYP (thiazole) and store only inertial defects.
- Method (t185/whose.py): rows from the best setup without g (b3lyp_<k>_e6_ldiff_hfrho1.json: its delta is our vibrational correction only); per row c = delta_ours - delta_theirs (their reference level) and rho = e - c (their own fit's residual against their structure, electronic terms aside); per molecule and type the s_corr direction removed (what rho 1 absorbs), weights 1/stated^2; G(v) = the part of v that a geometry change reproduces (all Cartesian derivatives at the reference geometry); norms ||.||_W.
- W1 (whose): if ||G(rho)|| <= 0.2 ||G(e)|| in each of the four, the bond-biasing error is our correction's difference from the reference's, not the reference's fit residual.
- W2 (acrolein only; basis or functional): b = delta_B3LYP/AVTZ - delta_CCSD(T); if ||G(b)|| >= 0.5 ||G(c)|| and the weighted correlation of G(b) with G(c) >= 0.7, the miss is a B3LYP property that a larger basis does not remove; otherwise our small basis carries it.
- W3 (acrolein only; MP2): m = delta_MP2 - delta_CCSD(T); if ||G(m)|| <= 0.5 ||G(c)||, an MP2 force field would remove at least half of it (then measuring one, option 2 of Q-277, is worth proposing).
- W4 (descriptive, benzene): our corrected constants' inertial defects against the source's Delta_ie_vib, per species, against the number of D.
- One molecule carries W2 and W3: read as one case, not a pattern. Nothing is built from this task.
- Source: assumption, unconfirmed (rule set by me)
- Revisit if: the rows cannot be matched to the source's species (then report which).

### D-385 · T-185: the geometry-like miss is about half ours and half the references' own; no other level in reach does better than ours on acrolein (2026-12-26)
- Verdict as ruled (t185/whose.py, whose.json): W1 FAILS: the references' own residuals carry 0.26-1.19 of the geometry-like norm (bar 0.2) in all four; W2 FAILS and W3 FAILS (acrolein: B3LYP/AVTZ - CCSD(T) 3.29x, B3LYP/SNSD 2.59x, MP2 1.31x the norm of ours - CCSD(T), weighted correlations -0.2 .. -0.5). W4 not computed (the benzene entry's inertial-defect rows are keyed differently; descriptive only).
- Found while checking, so labelled extra (t185/extra2.py, extra2.json): D-384's method put two terms into rho that are not the references' residual: (1) the engine's built-in BOB correction (use_builtin_bob, on by default; u = 0.015 for H on every axis, "order-of-magnitude placeholders" in its own docstring; the reported delta is the vibrational part only, so obs - delta is B0 + BOB, e.g. acrolein A -1.547 MHz), which the references do not apply; (2) the source's electronic term, which the run without g leaves out. Separated (the four parts sum to e exactly), in bond-length units (rms over bonds of the least-squares geometry change, data only, no prior): acrolein: all 0.36 mA = our vibrational correction vs theirs 0.27, their own fit residual 0.28, their electronic term 0.14, our BOB 0.05; formic acid: 1.03 = 0.69, 0.83, 0.42, 0.03. Aziridine and maleic anhydride: the data alone leave the geometry too loose for mA readings (39.7 and 3.3 mA totals); there too c_vib and rho_true are the two large parts, BOB 5-6%.
- On acrolein the other levels differ from CCSD(T) by about as much as ours in bond units: B3LYP/AVTZ 0.31, B3LYP/SNSD 0.20, MP2 0.33, ours 0.27 mA. A larger basis or an MP2 force field would not take it out (as D-336 found for the basis).
- Reading: against r_e^SE references at the ~0.3 mA level, about half of what moves our bonds is the references' own inconsistency (their structure does not reproduce their own corrected constants within the widths we give the rows), not our correction. Benzene's +0.85 mA (D-382) is larger than that floor.
- Also found: the engine applies placeholder BOB corrections by default, which r_e^SE practice does not; it is 3-14% of the pull here. Turning it off by default is the user's call (backlog B12).
- Nothing is built; no default changes.
- Source: rule pre-registered (D-384), verdict as ruled; the four-part split is an extra reading after the verdict
- Revisit if: the user wants use_builtin_bob measured off on the 19.

### D-386 · Q-278: measure the built-in BOB placeholder off (2026-12-26)
- Decision: option 1, measure the 19 with use_builtin_bob: false against the same setup with it on; measurement only, no default change.
- Why: D-385 found the engine applies placeholder BOB corrections by default (u = 0.015 per H on every axis, sigma = u) that r_e^SE references do not apply; options 2 and 3 are code fixes of rare paths.
- Alternatives considered: fix B4(b); a worker timeout (B11(d)); done for now.
- Source: auto-picked, no answer in 15 min (deadline 20:49 UTC)
- Revisit if: the user picks another option.

### D-387 · T-186 reading rule: the BOB placeholder off (2026-12-26, before any result)
- Arms: A = the stored best-setup fits b3lyp_<k>_e6_ldiff_hfrho1gb (ldiff + HF estimate + rho 1 + computed g; harness t165/qeng11.py, engine wt163 = 3ddb351, OMP 1). B = the same, with rovibrational_corrections.use_builtin_bob: false and nothing else changed (harness copy t186/qeng13.py, switch QNOBOB=1), seeded from A's quantum cache. The BOB code is unchanged between 3ddb351 and HEAD.
- Control first: rerun A for water and formaldehyde under a new tag; each must reproduce its stored bond_err_ma exactly, else stop and find why before any B result is read.
- Population: the 19 (held-out ten: aziridine, acrolein, pyridine, oxazole, furan, cyclopropanone, triazole_124, pyrimidine, thiazole, thiophene; plus the nine pool members). Benzene, maleic anhydride and HN3 reported separately, outside the verdict.
- A's figures (from the stored files): held-out-ten mean bond rms 0.6879 mA; all-19 0.7674; pooled bond z rms 1.043; |z| > 3: 3.
- Outcome cases (dB = B - A):
  - H helps: dB(held-out ten) <= -0.005 mA AND dB(all 19) <= +0.002 AND |z| > 3 count <= 3 AND z rms in 0.6..1.2.
  - T trade: the accuracy clauses of H hold but a z clause fails. Flagged, not implemented.
  - M mixed: dB(held-out ten) <= -0.005 but dB(all 19) > +0.002. Reported, no recommendation.
  - N no measurable effect: |dB(held-out ten)| < 0.005 AND |dB(all 19)| < 0.005. B12 closes as harmless at this level.
  - W hurts: dB(held-out ten) >= +0.005.
  - Anything else (e.g. |dB(held-out)| < 0.005 but |dB(all 19)| >= 0.005): reported as measured, no recommendation.
- Each clause can fail at n = 10 / 19 (deterministic fits at OMP 1: A's control rerun sets the noise; 0.005 mA is 0.7% of A's held-out mean).
- Whatever the outcome, no default changes: turning the placeholder off by default is the user's call, offered at most as a non-Recommended option.
- Cost limit: time B on water and formaldehyde first; if the 19 then project past 4 h on 2 lanes x 2 threads, run the held-out ten first.
- Source: assumption, unconfirmed (rule written by me under D-386, committed before any result)
- Revisit if: the control does not reproduce.

### D-388 · T-186 outcome: the BOB placeholder off helps (H, by D-387) (2026-12-26)
- Verdict as ruled (t186/score.py, score.json): H. Held-out-ten mean bond rms 0.6879 -> 0.6253 mA (-0.063, -9%); all 19 0.7674 -> 0.7352 (-0.032, -4%); 17 of 19 better; angles 0.087 -> 0.083 deg; pooled bond z rms 1.043 -> 1.168 (bar 0.6..1.2); |z| > 3: 3 -> 3.
- Worse: chlorofluoromethane +0.128 mA (underdetermined, B10) and ozone +0.0001. Largest gains: thiophene -0.12, pyridine -0.10, pyrimidine -0.09, thiazole -0.08, furan -0.06. Out of sample (outside the verdict): benzene -0.011, maleic anhydride -0.065, HN3 -0.001.
- Cost of the gain: widths narrow where BOB's sigma (= u, 100%) had widened rows (furan median sd 0.46 -> 0.30 mA), so the tight C-H bonds of T-176 sharpen: furan C3-H |z| 4.49 -> 6.22 (two equivalent bonds), oxazole C4-H 3.06 -> 3.83.
- Checks: control reruns of A on water and formaldehyde reproduce the stored files exactly; over all 22 molecules the arms differ only by the BOB term (-46 .. 0 ppm per constant), vibrational deltas identical (furan 1e-6 MHz: its cubic was recomputed because the minimum's coordinates differed at the bit level, energy equal to 1e-10 Eh).
- Reading: the placeholder's assumed sign and size (u = +0.015 per H on every axis) moves H-bearing constants away from what the r_e^SE references use; with no molecule-specific u, applying it adds a bias, not information.
- No default changed. Turning use_builtin_bob off by default is the user's call (it changes a default); a zero-centred BOB with its width kept (as the engine treats the electronic term without g) is a measurable middle option.
- Launcher defects found and fixed during the run: the three out-of-sample molecules need their own ldiff files and HN3 the wt179 engine (= wt163 + the HN3 entry); both were recorded in the stored outputs.
- Source: rule pre-registered (D-387), verdict as ruled
- Revisit if: the user turns it off by default, or a zero-centred variant is measured.

### D-389 · Q-279: measure a zero-centred BOB (2026-12-26)
- Decision: option 1, measure BOB with no shift and its width kept (arm C) against A (placeholder on) and B (off) on the 19; measurement only.
- Why: D-388's gain came with sharper C-H z (furan 6.2); C separates the shift (bias) from the width, and matches how the engine already treats the electronic term without g (zero with an honest bound).
- Alternatives considered: make B the default (user's call, never auto-picked); fix B4(b); done for now.
- Source: auto-picked, no answer in 15 min (deadline 22:50 UTC)
- Revisit if: the user picks another option.

### D-390 · T-187 reading rule: zero-centred BOB (2026-12-26, before any result)
- Arm C = D-387's B setup with the placeholder on but every BOB delta replaced by 0 and its sigma kept (harness patch QBOB0=1 on backend.spectral.correction_models.bob_delta_b; the run records how many calls it zeroed, which must be > 0). Tag _hfrho1gbz0; engine wt163 (HN3 wt179); per-molecule settings as the stored outputs record them. Check first on water: C's obs - delta must equal B's row by row, and C's row sigmas must equal A's.
- Population and metrics as D-387. A: held-out ten 0.6879, all 19 0.7674; B: 0.6253, 0.7352, z rms 1.168, |z| > 3: 3, max |z| 6.22 (furan C3-H).
- G (gain kept): dC-A(held-out ten) <= 0.5 x dB-A(held-out ten) = -0.0313 mA, AND dC-A(all 19) <= +0.002.
- Z (honesty better than B): max |z| over the 19 < 6.22 AND |z| > 3 count <= 3 AND pooled z rms in 0.6..1.2.
- Outcome cases: G and Z -> the zero-centred variant keeps the gain without the sharper C-H; both C and B are offered to the user as default options (never Recommended). G not Z -> the width does not fix the C-H z; reported. Z not G -> a trade between B and C; flagged. Neither -> C adds nothing over B. Also reported: dC-B(held-out ten), with |dC-B| < 0.005 read as "C and B equally accurate".
- Each clause can fail at n = 10 / 19.
- No default changes in any case.
- Cost limit: as D-387 (4 h on 2 lanes x 2 threads; held-out ten first if exceeded). Cache seeded from both A's and B's.
- Source: assumption, unconfirmed (rule written by me under D-389, committed before any result)
- Revisit if: the water check fails.

### D-391 · T-187 outcome: zero-centred BOB keeps the gain and fixes the C-H z (2026-12-27)
- Decision: verdict "G and Z" under D-390. Arm C (BOB shift 0, its width kept): held-out ten 0.6237 mA (A 0.6879, B 0.6253), all 19 0.7278 (A 0.7674, B 0.7352), angles 0.084 deg (A 0.087, B 0.083); pooled z rms 0.919 (A 1.043, B 1.168), |z| > 3: 2 (A 3, B 3), max |z| 3.81 (A 4.49, B 6.22; furan C3-H). dC-A held-out -0.064 (bar -0.031); dC-B held-out -0.0016 (equally accurate).
- Per molecule: C better than A on 17 of 19 (chlorofluoromethane +0.003, ozone +0.0001). C removes B's one real loss (chlorofluoromethane: B +0.128 over A, C +0.003): there the width changes the weighting, not the shift. Out-of-sample: benzene 0.573 (A 0.633, B 0.622), maleic 0.648 (= B), HN3 1.959 (= B).
- Reading: the placeholder's fixed-sign shift (u = +0.015 per H, sigma = u) is a bias; its width as an honest "size unknown, sign unknown" bound is what helps the z. This mirrors how the engine treats the electronic term without g.
- Caveat: the width is still the same order-of-magnitude placeholder; the 19 were used to choose among three pre-ruled arms (a discrete choice, no fitted parameter); the out-of-sample three agree (C <= B <= A on all three).
- No default changed. Making C (or B) the default is the user's call; both are offered, never Recommended.
- Source: rule pre-registered (D-390), verdict as ruled
- Revisit if: the user picks a default, or molecule-specific BOB values become available.

### D-392 · Q-280: audit the default path for other placeholder shifts (2026-12-27)
- Decision: option 1, list every built-in value the default path applies as a fixed-sign shift without molecule-specific data, with its size on the 19; measure any found with a rule written before results; no default change.
- Why: T-185..T-187 found one such value (the BOB placeholder) costing 9% held-out accuracy; a cheap read finds whether others exist.
- Alternatives considered: make zero-centred BOB the default (user's call, never auto-picked); worker timeout B11(d); done for now.
- Source: auto-picked, no answer in 15 min (deadline 00:22 UTC)
- Revisit if: the user picks another option.

### D-393 · T-188 outcome: the BOB placeholder is the only built-in shift on the default path (2026-12-27)
- Decision: nothing further to measure; the audit's planned measurement nodes are dropped.
- Target side, checked on the data: for all 22 molecules and arms A, B, C, every corrected target equals source B0 + its own vibrational delta + the electronic term from its computed g (+ the BOB term in A), to 2e-10 ppm (t188/complete.py, complete.out). Nothing else reaches the targets.
- Prior side, from the code: theory minimum + bond-class offsets from data/bond_offsets_by_level.json (class means over the calibration pool; a class with no offset gets none). That is the method's fitted calibration, not a placeholder. Two notes: the default table leaves nothing out (calibration_left_out ""), so the nine pool molecules are scored in-sample for the tilt; and some classes are thin (B3LYP H-N from one molecule, isocyanic acid; C-Cl, C-N, H-O, O-O from two).
- Off by default and so not on the path: planarity constraint, freq_scale (1.0), lam_freq_cm (0), CD from the Hessian, the defect bias floor.
- New fact for B12: a run with no rovibrational_corrections block applies the BOB placeholder alone (water H2-16O A: vib none, BOB -13.647 MHz; t188/plain.py), because resolve_corrections runs whenever BOB params are present.
- Built-in widths on the path (not shifts; inventory from the code, not measured): sigma_vib_fraction 0.1, sigma_elec_fraction 0.1, BOB sigma_u, the no-g electronic bound, DEFAULT_SIGMA_FLOOR_REL 1e-3, _OMITTED_CUBIC_SCALE 3, MULTIREFERENCE_SIGMA_SCALE 3, harmonic_sigma_fraction 0.02, cd_sigma_fraction 0.05, DEFAULT_PRIOR_SIGMA_ANG 0.020 (the best setup replaces it), isotopologue_correlation 0.99 (the best setup uses 1.0). See B7.
- Source: assumption, unconfirmed (audit under D-392)
- Revisit if: a new correction term is added to the default path.

### D-394 · Q-281: honest all-19 with the bond-offset table left out per molecule (2026-12-27)
- Decision: option 1, measurement only.
- Source: auto-picked, no answer in 15 min (deadline 00:43 UTC)
- Revisit if: the user picks another option.

### D-395 · T-189 reading rule: leave-one-out offsets (2026-12-27, before any result)
- Scope found first: of the nine pool molecules in the 19, only four are in the shipped B3LYP offset table (water: H-O; ozone: O-O; chlorofluoromethane: C-Cl, C-F, C-H; vinyl_fluoride: C-C, C-F, C-H). The other fifteen are not members, so their leave-one-out table is the shipped one and arm D = arm C for them by construction (asserted, not run).
- Arm D = arm C (D-390: zero-centred BOB, best setup) with the molecule's own bonds removed from every class mean it feeds, by the builder's own formula (scripts/build_bond_offset_table.py: class offset = mean over all member bonds) from the benchmark theory cache. Check first: the rebuild with nothing left out must reproduce the shipped b3lyp/6-31g(d) entry (each class's offset to 1e-12 A, n and members exactly), and the run must record the offsets it applied; for water only H-O may differ from the shipped table.
- Metrics: honest all-19 = mean bond rms over the 19 with D for the four and C for the rest, against C's 0.7278 mA; per molecule D - C; max |z|, |z| > 3 count and pooled z rms over the 19.
- Outcome cases (on all-19(D) - all-19(C)): > +0.005 mA -> F, the in-sample tilt flattered the all-19 figure; later rules use D's four as the all-19 baseline. |.| <= 0.005 -> N, negligible at the all-19 level. < -0.005 -> L, leaving the molecule out helps; reported. Any of the four with |z| > 3 in D is flagged.
- The held-out ten are unchanged by construction; no default changes in any case.
- Cost limit: 1 h on 2 lanes x 2 threads.
- Source: assumption, unconfirmed (rule written by me under D-394, committed before any result)
- Revisit if: the rebuild check fails.

### D-396 · T-189 outcome: the in-sample offset table flattered the all-19 figure by 0.020 mA (2026-12-27)
- Decision: case F under D-395. Arm D (each table member left out of its own offsets, zero-centred BOB): all-19 0.7482 mA against C's 0.7278 (+0.0204, +2.8%); the nine pool molecules 0.8865 against 0.8435 (+5%); held-out ten 0.6237 unchanged by construction. z rms 0.926 (C 0.919), |z| > 3: 2, max |z| 3.81, none of the four flagged.
- Per molecule (D - C): chlorofluoromethane +0.246 (C-Cl offset 34.3 -> 25.4 mA from methyl chloride alone), ozone +0.144 (O-O -2.1 -> +3.3 from hydrogen peroxide alone), water +0.040 (H-O 11.4 -> 12.0), vinyl fluoride -0.042 (C-C 2.1 -> 4.1).
- Reading: 0.7482 is the honest all-19 baseline for the best setup with zero-centred BOB; later rules' all-19 clauses use D's four. Earlier arm comparisons (A/B/C) shared the same in-sample table, so their differences stand. The two-member classes move by 5-9 mA when one member is left out: thin classes are not reliable offsets (see B5).
- Scope note: only four of the nine "pool" molecules of the 19 are in the offset table's pool; formaldehyde, formic acid, ketene, sulfur dioxide and thioformaldehyde were already out of sample for the tilt.
- Checks: the no-leave-out rebuild reproduced the shipped table exactly; the shipped table fed through the patched loader reproduced C's water coordinates exactly; each run recorded the offsets it applied.
- No default changed.
- Source: rule pre-registered (D-395), verdict as ruled
- Revisit if: the offset table is regenerated or gains references in the thin classes.

### D-397 · Q-282: held-out signed error by bond class (2026-12-27)
- Decision: option 1, reading the stored outputs only; nothing fitted to the held-out set.
- Source: auto-picked, no answer in 15 min (deadline 01:05 UTC)
- Revisit if: the user picks another option.

### D-398 · T-190 reading rule: a class bias in the held-out errors (2026-12-27, before the table is computed)
- Disclosure: the hypothesis (ring C-C long, C-H short) came from looking at four held-out molecules' bond rows (cyclopropanone, pyridine, pyrimidine, aziridine) in T-189; the rule below is applied to all ten, and to sets outside them.
- Data: arm C (D-390) stored outputs for the held-out ten; the four table members of the pool from arm D (D-396), the other five from C; the out-of-sample three from C. Unit: each distinct bond (its name) once per molecule, its signed error (fit minus reference, mA) and the fit's own sd. Class: the engine's bond_class of the two elements; C-C split into ring and chain by the reference geometry's bond graph (a bond is in a ring if its atoms stay connected without it).
- Per class: molecules carrying it, distinct bonds, mean signed error, sd, mean z.
- Bias (B) for a class over the held-out ten: carried by >= 3 molecules, AND |mean| >= 0.5 mA, AND the per-molecule class means share the mean's sign in >= 80% of those molecules.
- Outcome cases: classes meeting B are reported with the same class's numbers in the pool and the out-of-sample three (same sign there = not a held-out artifact). Any fix must come from references outside the held-out ten (B5, B6 item 23), never from these numbers; no class meeting B -> the held-out bond errors show no class bias at this resolution.
- No default changes, no fit.
- Source: assumption, unconfirmed (rule written by me under D-397, committed before the table is computed)
- Revisit if: the class assignment fails for any bond.

### D-399 · T-190 outcome: no bond class meets the bias rule in the held-out errors (2026-12-27)
- Decision: outcome "none" under D-398; nothing to fix from these numbers.
- Near misses, reported not bent: ring C-C (8 molecules, 12 bonds) mean +0.60 mA passes the size bar but its sign is shared by 5 of 8 molecules (0.62 < 0.8: oxazole -0.01, furan -0.00, thiazole -0.14; cyclopropanone +1.68, pyrimidine +1.04). C-H (10 molecules, 25 bonds) is short in 9 of 10 (aziridine +1.13 the exception) but its mean -0.39 mA is under 0.5; its mean z -0.83, and -0.86 over the out-of-sample two (benzene, maleic anhydride), says the C-H rows sit low against their own widths. That is consistent with the deuterated-row correction error of D-327 (C-H bonds are set mostly by the D-substituted species), not a new finding.
- Other classes (held-out): C-N +0.26 (6 molecules, all same sign), C-O -0.38 (4; cyclopropanone -1.39 carries it), C-S +0.22 (2), H-N -0.46 (2), N-N +0.43 (1). Pool and out-of-sample tables in t190/classes.json.
- 94 distinct bonds over the 22 molecules, every one classified.
- No default changed, nothing fitted.
- Source: rule pre-registered (D-398), verdict as ruled
- Revisit if: more held-out molecules with ring C-C bonds arrive (the 0.62 sign share rests on three near-zero molecules).

### D-400 · Q-283: fix B4(b), the linear-start crash with held corrections (2026-12-27)
- Decision: option 1: reproduce, fix in the engine on the branch, regression test, independent verifier that mutation-tests the new test; no default change.
- Source: auto-picked, no answer in 15 min (deadline 01:23 UTC)
- Revisit if: the user picks another option.

### D-401 · T-191 outcome: the linear-start crash is fixed (B4(b)) (2026-12-27)
- Decision: at each held-correction rebuild, the engine's isotopologue copy takes the rebuilt vectors at its own components, in its own order (MolecularOptimizer._component_positions; a component the rebuild lacks, or a rebuild whose indices disagree with its constants, is refused). Commit a719a79 + the alignment test.
- Cause: sanitize_isotopologues drops A at a linear start (A infinite), and _apply_harmonic_alpha_corrections wrote the raw isotopologue's three corrected constants (and its sigma split and correction rows) over the two-component copy.
- Verified: water from 180 deg, symmetry null, reaches O-H 0.95905 A, HOH 105.016 deg (bent start 0.95871, 105.092); pre-fix code fails the same test with the original broadcast error; bent starts bit-identical to the pre-fix code (null and C2v: best and per-start coordinates, uncertainty rows, score, stdout); 335 related tests pass (verifier: 100 + 189 + 52 across the files touching held corrections). Independent verifier: 12 mutations, 3 uncaught at first (sigma split, correction rows, correction MHz left 3-long beside 2 components: their readers silently drop a wrong-size vector, moving the weights); a test wrapping the rebuild now checks every written key's length and values on a trimmed copy and catches all three.
- Not fixed here (recorded in B4): (d) symmetry auto with a linear start completes near-linear (176 deg) because every step of the nudged starts is rejected; strict xfail. (e) a trimmed copy keeps B and C for the whole fit even after the geometry bends (linear-start answer 0.34 mA and 0.08 deg from the bent one). A linear start with a stated C2v fails in create_symmetry, as before.
- No default changed.
- Source: recommended (Q-283) and auto-picked; fix verified as above
- Revisit if: B4(d) or (e) is fixed (the xfail flips).

### D-402 · Q-284: fix B4(d), auto symmetry freezing a linear start's nudged starts (2026-12-27)
- Decision: option 1: find why every step is rejected, fix in the engine on the branch; the strict xfail must flip to a pass; bent starts bit-identical; independent verifier with mutation tests; no default change.
- Source: auto-picked, no answer in 15 min (deadline 02:03 UTC)
- Revisit if: the user picks another option.

### D-403 · T-192 outcome: no detected linear group on a molecule whose data observe A (B4(d)) (2026-12-27)
- Decision: in MolecularOptimizer.__init__, a group detected under symmetry auto/"" that is Cinf_v or Dinf_h is dropped (C1, printed) when any isotopologue carries a finite positive A (_data_observe_a). A stated group is imposed as stated. Commits 4e84007 + the "" test.
- Why: a finite A means the molecule is not linear; within the detection tolerance a nudged start of linear-started water (176 deg) read as Cinf_v, the imposed group fixed the bend, and every step overshot the trust radius.
- Verified: linear start, auto: 176.215 -> 105.016 deg (bent start 105.092; 0.34 mA, 0.076 deg); robust to rng seeds 1-6, unequal bonds, z-axis and 175/177 deg starts. Bent, C2v-within-tolerance, Cs and 171.6-deg starts bit-identical under auto/null/keep/Cs (verifier); 2184-construction scan changed exactly the 92 auto + linear-detected + A-present cases. Linear molecules (OCS, CO2 B-only) keep their group; stated linear groups imposed. 1369 related tests pass; verifier 745 across the 31 files naming linear groups. Mutation: 14 mutants, 13 caught at first; the uncaught "" mutant now caught by a parametrised test. One more is in practice equivalent (pre-sanitize list).
- Alternatives considered: drop to the largest finite subgroup the start satisfies (C2v/Cs) instead of C1: not done; water's bonds still come out equal to 4.5e-5 mA, but widths are C1 widths.
- Source: recommended (Q-284) and auto-picked; verified as above
- Revisit if: B4(f) (multistart's shared start symmetry has no A check) is fixed, or a molecule with a placeholder A appears.

### D-404 · Q-285: fix B4(f), the shared start symmetry's missing A check (2026-12-27)
- Decision: option 1: apply the same linear-group rule in multistart's shared start symmetry; bent starts bit-identical; independent verifier with mutation tests; no default change.
- Source: auto-picked, no answer in 15 min (deadline 02:46 UTC)
- Revisit if: the user picks another option.

### D-405 · T-193 outcome: one linear-group rule for the fit and the shared start symmetry (B4(f)) (2026-12-27)
- Decision: MolecularOptimizer._linear_group_ruled_out(setting, group, isotopologues) decides for both the fit and multistart._shared_start_symmetry; both callers of the shared step (run_multistart, and quantize uncertainty's build_optimizer_from_config) pass their isotopologues. Commits 04c5086 + the uncertainty-path fix.
- Verified: verifier on 04c5086: __init__ byte-identical over 624 constructions; 31 water runs coordinate-identical (only the near-linear reason text changes, as intended); full suite 2429 passed. A constructed case (linear theory minimum, A-observing data) shows the change: before, starts 2-3 were projected to exactly 180 deg and stayed pinned; after, they keep their nudges. Verifier found the uncertainty path (runner/run_from_config.py) still called the shared step without isotopologues, so it still projected every start (175.4/174.1 -> 180 deg): fixed, and its reproduction now keeps 177/175.4/174.1 deg. 4 surviving mutants (run_multistart wiring, check order x2, padded "auto") plus the uncertainty wiring are now caught by new tests (43 in test_linear_start.py); 1511 related tests pass.
- Source: recommended (Q-285) and auto-picked; verified as above
- Revisit if: another caller of _shared_start_symmetry appears (it must pass isotopologues).

### D-406 · Q-286: B4(a), a planar ammonia start (2026-12-27)
- Decision: option 1: reproduce a planar ammonia start on the current code; if the fit stays planar instead of reaching the pyramid, fix it in the engine; ordinary starts bit-identical; regression test; independent verifier with mutation tests; no default change.
- Source: auto-picked, no answer in 15 min (deadline 03:53 UTC)
- Revisit if: the user picks another option.

### D-407 · T-194 outcome: the start the probe followed is fitted from the minimum it reached (B4(a)) (2026-12-27)
- Decision: in multistart._shared_start_symmetry, when the starts are fitted as built for a saddle reason (start 1 reached no minimum; start 1's minimum is off its group; the linear rule with a bent minimum) and the group is detected, the start whose descent the probe followed (from_start) is fitted from the probe's minimum (not a saddle, right shape); info seeded_start. Not for stated groups, a saddle the probe stopped on, a C1 start 1, or a linear minimum. Commits c28e4d7 + the verifier follow-up.
- Why: each fit detects its group from its own start; planar NH3's nudged starts (a few mA off the plane) read Cs/C3h, both holding the plane, so no fit left the D3h saddle and the run's best answer was the saddle.
- Verified: verifier sweep, 380 NH3 runs (HF STO-3G and 3-21G, dz 0-0.05 A, 5 seeds, auto/""/null/D3h/C3v): auto from dz 0, 0.005 and 0.02 went from mostly the planar saddle to the C3v pyramid in every seed (STO-3G h 0.409 A, N-H 1.0304; 3-21G h 0.315); null, "", stated groups and dz 0.05 bit-identical; exactly one start changes, the others bit-identical. Formaldehyde and bent water bit-identical. quantize uncertainty now seeds its optimizer at the pyramid. Linear and near-linear water under auto: the seeded start reaches the bent answer (105.092) but the best pick stays a trimmed start (105.016) because select_best_result compares freq_rms over different constant sets (B4(e)). Three test_start_symmetry tests that asserted the old as-built starts were rewritten (verifier: none weakened; each still checks the nudged starts are kept). Mutation: 15 mutants; 4 survivors (linear branch, C1 branch, padded/upper-case setting) now caught; 2 equivalent. Follow-up guard: under the linear rule a probe minimum that is itself linear is not seeded. 1558 related tests pass.
- Alternatives considered: fit the nudged starts with no group (C1) at a saddle: not chosen; C1 widths, and a start 5 mA off the plane would descend slowly within the trust radius.
- Source: recommended (Q-286) and auto-picked; verified as above
- Revisit if: B4(e) changes how starts with different constant sets are ranked.

### D-408 · Q-287: B4(e), rank starts that fit different constant sets like with like (2026-12-27)
- Decision: option 1: make the ranking compare like with like (and/or let a trimmed copy take A back once it bends); ordinary runs bit-identical; regression test; independent verifier with mutation tests; no default change.
- Source: auto-picked, no answer in 15 min (deadline 04:58 UTC)
- Revisit if: the user picks another option.

### D-409 · T-195 outcome: a start that regains components at its answer is refitted with them (B4(e)) (2026-12-27)
- Decision: MolecularOptimizer.components_regained(coords) re-asks the sanitizer at another geometry; multistart._run_one_start refits a start once from its answer when it is non-empty (guarded: a failed refit keeps the first fit, recorded in components_regained_error); run_generic prints the refitted starts and any failed refit. Commits 5d16f9b + the verifier follow-up.
- Why: the fit never saw a component dropped at its start again; water started linear ended at 105.016 deg on B, C and beat the start fitting A, B, C (gate over fewer constants, and lower energy, being less held by the data). Ranking like with like would not have changed the pick (the energy term).
- Verified: verifier: linear water null/auto -> 105.0921 deg, r 0.958711 (bent start's answer); H2O+D2O, mixed ABC/BC, harmonic-only, 176-179 deg starts, quantize uncertainty with multistart all reach the bent-start answer; bent water (null/auto/C2v), both dev/configs, NH3 from planar (1 thread) and a tiny-target A bit-identical; refit kwargs are the first fit's objects, refresh runs on the refit, start_coords the original; components_regained right across 10 unit cases. Mutation: 14 mutants; 4 survivors (first fit's history/snapshot/RMS reported, refit without the held table, start_coords from the refit) and an unguarded refit now caught; 3 equivalent. 1567 related tests pass.
- Alternatives considered: rank starts on their common constants: would not change the pick (lowest energy within the gate); restore components mid-fit: changes the objective under the step-acceptance comparisons.
- Source: recommended (Q-287) and auto-picked; verified as above
- Revisit if: B4(g) (single-start quantize uncertainty) or B4(h) (A dropped by rounding) is taken up.

### D-410 · Q-288: B4(c), a saddle the probe accepts at a separate correction level (2026-12-27)
- Decision: option 1: reproduce (planar NH3, HF/6-31G corrections, STO-3G fit); fix in the engine (e.g. treat a saddle like no minimum and try the next start); ordinary runs bit-identical; regression test; independent verifier with mutation tests; no default change.
- Source: auto-picked, no answer in 15 min (deadline 05:55 UTC)
- Revisit if: the user picks another option.

### D-411 · T-196 outcome: the held-corrections probe passes over a saddle (B4(c)) (2026-12-27)
- Decision: _shared_held_corrections keeps the first saddle as a fallback and tries the next start; the saddle is held only when no start reaches a minimum, or when a later start's probe raises (then a warning is printed). Commits 94b0a21 + the verifier follow-up.
- Why: at a separate correction level the table is built at any stationary point, and from planar NH3 (HF/6-31G corrections, STO-3G fit) start 1 stopped on the D3h saddle; every fit stayed planar.
- Verified: verifier: planar NH3 -> C3v (N-H 1.0333) with 11 seeds at HF/6-31G and 3 at HF/3-21G corrections (old: D3h); 51 runs bit-identical (NH3 probe reaching a minimum at once, fit-level corrections, analytic water); capture/table/Hessian are the used probe's own objects; all-saddle fallback matches a solo probe exactly; cost +1 correction-level optimisation and Hessian (cubic too, if anharmonic) per saddle passed over, only then. 7 mutants caught. 1574 related tests pass.
- Alternatives considered: perturb the saddle and re-descend inside the probe (new geometry nobody asked for; the nudged starts already exist).
- Source: recommended (Q-288) and auto-picked; verified as above
- Revisit if: the wasted saddle table (cubic included) matters for cost; B4(g) multistart=False is taken up.

### D-412 · Q-289: B4(g), quantize uncertainty's single-fit paths (2026-12-27)
- Decision: option 1: fit from where the multistart run would: a 1-start fit refits with components regained at its answer; multistart=False with several starts seeds from the probe's seeded start; ordinary runs bit-identical; regression test; verifier with mutation tests; no default change.
- Source: auto-picked, no answer in 15 min (deadline 06:44 UTC)
- Revisit if: the user picks another option.

### D-413 · T-197 outcome: quantize uncertainty's single fits get the refit and the probe's seed (B4(g)) (2026-12-27)
- Decision: runner/run_from_config.refit_with_regained_components (cli.py calls it after opt.run(), before the Hessian refresh; bundle components_regained, and components_regained_refit_error + a warning when the refit fails and the first fit is kept); _ConfigRebuild (picklable) on the config-built optimizer; multistart=False seeds from the probe's seeded start k > 1. Commits 60d1a8f + the verifier follow-up.
- Why: a 1-start preset from near-linear water fitted B, C only (105.0158 deg against the bent 105.0921); multistart=False fitted start 1 on a saddle though the probe had found the minimum from start 2.
- Verified: verifier: 176-179 deg x null/auto/C2v with FAST_DEBUG -> 105.0921-105.0923 (pre 105.0158), widths equal to the bent start's (ratios 1.000; pre 1.3-2.5x off), every width computed from the refit; pyscf HF/6-31G water with the tilt: refit 108.2039 vs bent 108.2011; multistart=False planar NH3 -> C3v; ~30 configs bit-identical (bundle, stdout, every optimizer's coords); pickle/deepcopy round-trips exact, +2.1 kB. 6 surviving mutants (first opt kept downstream, refit after the refresh, seeding on the multistart path, refit without symmetry or workdir, warning not in the bundle) now caught; seeding message corrected (also seeds after a non-stationary start-1 probe). 1992 related tests pass.
- Alternatives considered: re-sanitize the optimizer in place (many derived caches); refit inside MolecularOptimizer.run() (changes every caller).
- Source: recommended (Q-289) and auto-picked; verified as above
- Revisit if: exactly linear 1-start fits matter (B4(h)); FAST_DEBUG from a saddle should warn.

### D-414 · Q-290: B4(i), an answer that sits on a saddle (2026-12-27)
- Decision: option 1: check the curvature where the fit ends, warn in the run summary and the uncertainty bundle; with a one-start preset, step off once downhill and refit; ordinary runs bit-identical; regression test; verifier with mutation tests; no default change.
- Source: auto-picked, no answer in 15 min (deadline 08:13 UTC)
- Revisit if: the user picks another option.

### D-415 · T-198 outcome: an answer that is not a minimum of the fit is caught; one start steps off it (B4(i)) (2026-12-27)
- Decision: MolecularOptimizer.answer_saddle reads the held quantum Hessian at the answer (internal motions; no quantum call) and, where it curves downward (below -1e-4 of its largest), the fit's own objective along that direction (log_probability second difference, 1e-3 A); both below -1e-4 = not a minimum. A run of one start with no constraining group (C1 counts as none) steps off once (0.05 A RMS) and refits, kept when its answer is lower in fit_objective at the first fit's quantum weight; results and the uncertainty bundle carry answer_saddle; warnings say "not a minimum of the fit". Corrections held at a saddle of their level now say so. Commits b1579ea, f2cf4a0, d4a0ba1, c995fd4.
- Why: FAST_DEBUG from planar NH3 reported the D3h saddle (h 0.0) with no warning. The first version read the quantum surface alone: the verifier showed it flags minima the data hold off the quantum minimum (H2O2, CH3OH with O-H 0.02-0.035 A short: quantum -1.5e-3 to -2.1e-2, objective +0.005 to +0.31) and stepped a one-start H2O2 fit off a minimum to a worse one (freq_rms 10845 -> 15264 MHz) on quantum energy alone.
- Verified: two independent verifiers. Planar NH3 (B,C or A,B,C data; fit-level or HF/6-31G corrections; auto/null/C1) -> C3v h 0.409-0.414, objective change -27 to -35; cis/trans-planar H2O2, eclipsed ethane and CH3OH caught and stepped off; stated D3h keeps the saddle and warns; every minimum seen (CH3OH, H2O2, water pulled to 150-172 deg, NH3 inversion data, H2CO, H2S, HOCl) reads no saddle, margins 50x+; 121/133 run/uncertainty pairs bit-identical to before T-198 (data, stdout, quantum-call counts), the rest true saddles. Cost only at a saddle of one start: +1 fit, +1 refresh. 46 mutants of mine and 32 of the re-verifier's: all non-equivalent ones caught. 2067 related tests pass.
- Alternatives considered: quantum curvature alone (the false saddles); the full objective Hessian (symmetric tops' data term has a cusp along E directions, 1/h second differences); quantum-energy acceptance (picked the worse H2O2 fit); select_best_result's energy-in-a-gate rule for the step-off (would also have taken it).
- Source: recommended (Q-290) and auto-picked (D-414); redesign after the verifier's defect, within the task
- Revisit if: B4(j) (a saddle the data make at a quantum minimum) or B4(k) (a refit stopping on a torsion slope) is taken up; step-offs gaining under ~4 in the objective where corrections follow each fit (targets differ: NH3 -28.99 vs -29.15 at common targets).

### D-416 · Q-291: B4(j), a saddle the data make at a quantum minimum (2026-12-27)
- Decision: option 1: read the fit's objective along every internal mode of the held quantum Hessian (no quantum call), step off as T-198 does; ordinary runs bit-identical; regression test (H2CO fitted to data from a 35 deg pyramid, planar start); independent verifier with mutation tests; no default change.
- Source: auto-picked, no answer in 15 min (deadline 11:16 UTC)
- Revisit if: the user picks another option.

### D-417 · T-199 outcome: the fit's objective is read along every mode; saddles the data make are caught (B4(j)) (2026-12-27)
- Decision: answer_saddle reads the fit's objective (log_probability) along every internal eigen-mode of the held quantum Hessian, by second differences over 1e-3 and 2e-3 A (1 + 4 per mode calls, no quantum call), and reports the lowest reading; below -1e-4 of the quantum prior's largest curvature = not a minimum (step-off as T-198). A reading counts where the two differences agree within 5% of the larger (+1e-6 floor); a kinked mode (a symmetric top's sorted constants) is read, over 1e-3 A as T-198 read it, only where the quantum surface also curves downward along it (below -1e-4). The probe restores the quantum weight's cache. Warnings say "along a mode of the quantum Hessian". Commits 6ec1005, 0fec2dd.
- Why: planar H2CO fitted to A, B, C from a 35 deg pyramid is a quantum minimum (+0.049) and a saddle of the fit (-0.30); T-198 read the objective only at a quantum saddle, so it was missed (every BALANCED start too). The kink rule came from the verifier: skipping every kink hid planar ClF3's e' saddle (D3h, quantum -0.157; c1 -7.3e4) which 51fd461 had caught.
- Verified: H2CO 35 deg steps off to Cs (-52.8, freq_rms 48327 -> 15721 MHz) in run and uncertainty; the verifier's BF3 20 deg (338 -> 207) and HCOOH 30 deg torsion (404 -> 225) too; ClF3 D3h -> T-shape again (A,B,C 4215 -> 8.93 MHz; B,C 0.77; uncertainty exit 0). No minimum flagged across ~45 verifier cases (NH3, CH3F, CH3Cl, BF3, CH4, ethane, benzene, ClF3 minimum; kinks skipped where expected); answers at a minimum bit-identical to 51fd461 apart from answer_saddle (51 cases); T-198's saddles same outcomes and counts. Cost 121 calls / 0.14 s on benzene. Mutants: 12 of mine + 40 of the verifier's + 13 on the fix: all non-equivalent ones caught. 2091 related tests pass.
- Alternatives considered: softest mode only (missed H2CO); every kink skipped (hid ClF3); every downward kink read (would flag BF3/CH3F fitted to B and C, within round-off: an asymmetric minimum 2 mA and ~0.03 lower); a cusp model with a depth threshold (catches NH3 below; needs a threshold: backlog B4(m)).
- Source: recommended (Q-291) and auto-picked (D-416); kink rule within the task after the verifier's defect
- Revisit if: B4(m) is taken up; a symmetric-top saddle whose quantum surface curves upward along its E pair matters.

### D-418 · Q-292: B4(k), torsion refits that stop partway (2026-12-27)
- Decision: option 1: find why a refit started down a torsion stops at the "rank-N spectral floor" on a slope (eclipsed ethane -11 deg, CH3OH -20, H2O2 26.5/159.7) and make it reach the minimum; ordinary runs bit-identical where they already end at a minimum; regression test; independent verifier with mutation tests; no default change.
- Source: auto-picked, no answer in 15 min (deadline 13:36 UTC)
- Revisit if: the user picks another option.

### D-419 · T-200 outcome: a refit off a saddle decides its dihedrals again (B4(k)) (2026-12-27)
- Decision: the refit off a saddle (quantize run's one-start step-off, quantize uncertainty's) decides an ic_use_dihedrals "auto" setting again at the stepped-off geometry (multistart._step_off_kwargs; _ConfigRebuild.step_off); a stated true/false, or dihedrals already chosen, are kept; the stepped-off fit's rebuild carries the set it settled on (as_built, only for "auto"). Commits dbb57dd, and the as_built nit after the verifier.
- Why: "auto" is resolved once at the start and counts only directions the start's point group allows; a torsion saddle (eclipsed ethane D3h, cis/trans-planar H2O2, eclipsed CH3OH) needs no dihedrals, so the refit in the lower group could not turn the torsion and stopped where the step put it ("rank-N spectral floor", steps 1e-16 A, rank 17 of 18). It was a missing coordinate, not a stopping test.
- Verified: independent verifier, no defect. Ethane -> staggered (objective -7.1 vs -0.6; uncertainty exit 3 -> 0); H2O2 trans -> gauche 125.7 deg (truth 125.0; RMSD 147 -> 2.8 mA); HCOOH tor40 91 -> 39 mA; CH3OH reaches staggered given more refresh passes; Cartesian mode and stated use_dihedrals true land on the same answers. Bit-identical to f393243: 17 runs without a step-off, 8 no-chain step-offs, stated false/true, Cartesian, 7 BALANCED, 13 uncertainty bundles; --workers 2 and pickling fine; no new failure path (near-linear HNCO, propyne, cyclobutane). Mutants: 15 of mine + 22 of the verifier's, all non-equivalent ones caught. 2127 related tests pass.
- Alternatives considered: resolving "auto" without the start's point group (would add dihedrals to every symmetric start: their fits change); dihedrals always on after a step-off (overrides a stated false).
- Source: recommended (Q-292) and auto-picked (D-418)
- Revisit if: B4(n) (one step-off settles in a wrong basin) or B4(o) (corrections jump between Hessians) is taken up.

### D-420 · Q-293: B4(o), corrections that jump between Hessians near a torsion (2026-12-27)
- Decision: option 1: find why the harmonic-from-Hessian corrections jump between consecutive Hessians near a torsion (CH3OD A -457 -> +3953 MHz, "alpha drift 8820 MHz") and make them stable; ordinary runs bit-identical where corrections are already stable; regression test; independent verifier with mutation tests; no default change.
- Source: auto-picked, no answer in 15 min (deadline 15:09 UTC)
- Revisit if: the user picks another option.

### D-421 · T-201 outcome: one mode set for every isotopologue of one Hessian, where the gradient's leak decides it (B4(o)) (2026-12-27)
- Decision: build_correction_table_from_hessian leaves a mode out of every isotopologue when the isotopologues keep different numbers of modes AND agree once the rigid block is removed without mass weighting (the leak is the cause); the extra modes are each isotopologue's lowest (compute_harmonic_alpha drop_lowest; explicit torsion_replacement indices follow). A mass shift across the 50 cm-1 cutoff and a linear/bent split by mass-dependent axes keep the old treatment. The run prints each mode left out. Commits e41440d, 0612a17.
- Why: off a stationary point the gradient leaks into the rotations (H R = L g) and the Eckart projection removes it with each isotopologue's own masses, so a soft mode's sign can depend on them (Sylvester's law holds only for a clean rigid block). Eclipsed CH3OH's refit at HCOH 32.8 deg: CH3OD kept a real 78.6 cm-1 torsion, the other three had it imaginary; 1/omega moved CH3OD's alpha_A -908 -> +7911 MHz between Hessians and the refresh did not settle.
- Verified: independent verifier (cause confirmed: an unweighted projector makes every sign agree; the extra mode was the lowest kept in every disagreeing build; corrections stable, CH3OD -908.3/-908.2/-908.2; full suite 2581 passed). Bit-identical: 54 of my 57 runs and 42 of the verifier's; the rule fires only where the leak decides (3 eclipsed-CH3OH runs, the verifier's HCOOH tor30 and ethane BALANCED, which now converges). Its 3 edge defects (cutoff mass shift at a stationary point, near-linear DCN losing a bend, a blank report line) fixed in 0612a17; its 12 surviving mutants closed: 25 tests, 36 mutants all killed; 941 related tests pass.
- Outcome on the motivating case: the corrections are stable, but within the default 3 passes the refit now ends at HCOH 33.6 deg, flagged not a minimum and still moving (the spurious jump had kicked it to near-staggered); 10 more passes reach staggered 61.1/61.1/180.0 and settle (0.003 mA, a minimum). Both are reported honestly; neither settles in 3 passes.
- Alternatives considered: a gradient-clean or shared-projector Hessian for every table (fixes the source and keeps real torsions the drop discards: HCOOH 124 vs 293 cm-1 unweighted; changes every off-stationary table: the user's call, B13(a)); the first rule gated on the count difference alone (fired on two honest differences: replaced).
- Source: recommended (Q-293) and auto-picked (D-420)
- Revisit if: B13(a) is decided, or a case shows a leak-made disagreement where the lowest mode is not the undetermined one.

### D-422 · Q-294: measure the rotation leak's effect on corrections (B13(a)) (2026-12-27)
- Decision: measure, at the benchmark's 22 stored B3LYP answers (t165 arm A), how much removing the gradient's rotational leak with one mass-independent projector changes the correction tables, on the default path (the table held at the correction level's minimum) and on the follow-the-fit path (the Hessian at each run's last quantum point). Evidence for the user's B13(a) decision; no code or default change.
- Why: B13(a) would change every table built off a stationary point; the default path builds at a minimum, so its reach is unmeasured (L-17).
- Alternatives considered: the refresh crawl (B13(b)); B11(d) a Hessian-worker timeout.
- Source: auto-picked, no answer in 15 min (Q-294, 16:38 UTC)
- Revisit if: the user picks another option.

### D-423 · T-202 outcome: the rotation leak barely reaches the default corrections; on the follow-the-fit path only a soft torsion (B13(a)) (2026-12-27)
- Decision: no code or default change. B13(a) recorded as low value: the leak matters only for soft modes on paths that build corrections off a minimum.
- Why (21 of 22 benchmark B3LYP answers, harmonic + Coriolis, code projector vs one unit-mass projector for every isotopologue; furan's rerun left the call cache before its first table and is not measured): at the correction level's minimum (the default held table) the leak is 100-1000x smaller than at the answers (|H r| 2e-6..5e-5 vs 8e-4..5e-2) and the tables move <= 0.14 MHz, <= 0.0012 of their sigma. At each best start's answer the correction moves 0.68 sigma in acrolein (D5 A; its torsion 125 vs 108 cm-1) and <= 0.063 sigma in the other 20. The leak does not explain why tables built at the answer differ from the minimum's (water 2397 MHz rms, ketene 571, harmonic part): the leak-free projector is closer to the minimum's table in 12 of 21. Rule verdicts as written (commit 4701c74): R0 pass (0.0 MHz); R1 affected, on the 0.01 MHz clause only (8 molecules, 0.017-0.14 MHz); R2 material by acrolein alone (1.36 as written); R3 no consistent direction. Clause defect: R2's yardstick compared delta alpha with the correction's sigma (that of alpha/2); in the correction's own units R2 reads small (0 >= 1 sigma, 1 >= 0.1). The unit-mass projector is one mass-independent choice: the parent's masses for all give acrolein 0.12 sigma.
- Verified: independent verifier re-implemented the projectors, modes and alpha (agrees to 2e-8 MHz in every entry, both arms, all points); reruns identical to the stored runs (coordinates, every call a hit); the patch reaches the one projector call; on a gradient-free analytic Hessian the arms agree to 3e-11 MHz. It found my M2 taken from the wrong start in 8 of 21 (optimizer ids reused across starts) and the factor-2 yardstick; both corrected; verdicts unchanged under the rule as written.
- Alternatives considered: a full rerun of the benchmark with the projector swapped (bit-identical in sigma terms on the default path: no information for its cost); measuring the cubic term too (a second arm moves the displacements: new Hessians).
- Source: recommended (Q-294) and auto-picked (D-422)
- Revisit if: a run follows the fit for a molecule with a soft torsion (acrolein-like), or corrections are moved off the minimum by default.

### D-424 · Q-295: why a refresh pass crawls through a torsion's inflection (B13(b)) (2026-12-27)
- Decision: find why each Hessian-refresh pass moves only about 1 deg through eclipsed CH3OH's torsion inflection; fix it if it is a defect; no default change.
- Why: eclipsed CH3OH needs about 5 passes past the default 3 to settle (T-201); a stop that is not a convergence would affect any flexible molecule.
- Alternatives considered: B11(d) a Hessian-worker timeout.
- Source: auto-picked, no answer in 15 min (Q-295, 17:30 UTC)
- Revisit if: the user picks another option.


### D-425 · T-203 outcome: a step cut to its trust radius no longer counts as settled (B13(b)) (2026-12-27)
- Decision: the plateau stop's "geometry flat" test (|dx| < 1e-3 A) now also requires that the last accepted step was not cut to its trust radius (within 1%): the whole step against trust_radius, and a split step's null part against its own cap (not for the joint step or a preconditioned one; on the Cartesian fallback, the radius the fallback cut to). The test reads the step with each dihedral part beyond pi wrapped (MolecularOptimizer._step_at_trust_cap, _dihedral_steps_wrapped). No default changes.
- Why: eclipsed CH3OH's refresh passes took every step at the radius (null part 2.1148e-3 of 2.1154e-3: 0.12 deg of HCOH, 0.78 mA Cartesian, under the 1e-3 bar) with |g_n| 28x conv_grad_null, so each pass "converged" at iteration 11, 1.3 deg on. With the fix the three eclipsed-CH3OH suite runs reach staggered (HCOH -61.06 / 61.06 / 180.0): weighted residual 0.219 -> 0.080, energy 1.45 mEh lower, the final "not a minimum" warning gone; 183 -> 499 iterations, Hessians 8 -> 10, gradients 9 -> 22 (HF/STO-3G). The MHz RMS rises 75 -> 397 (A carries the 2% correction width); the old answer was a point mid-crawl that only fitted the data better by mis-twisting.
- Verified: 21 benchmark molecules on their own engine (3ddb351 + fix) bit-identical (coordinates, bond rms, every start's termination, every call a cache hit); 54 of the 57-case suite bit-identical (only the 3 CH3OH differ); 2628 tests pass. The first version also changed eclipsed ethane and trans-H2O2: a symmetrised internal step is re-read unwrapped, so a dihedral at 180 deg reads 2 pi (B14, pre-existing); fixed by the wrap. An independent verifier (384-config model grid, 32 mutants: 30 killed, 1 equivalent, 1 gap closed) found the fallback read the wrong radius after autoconfig moved it (7 of 83 accepted fallback steps under 0.99 of the recorded radius) and the null clause flagged uncut joint steps (2 of 96 configs, 2.6e-9 in energy); both fixed and tested; a re-verify (32 + 12 mutants: 3 equivalent, 2 survivors closed by checking the fallback's radius against the one it read; the grid 366 of 384 identical, the other 18 stop later on the plateau rule, 11 at the optimum, none worse) passed. test_split_stall's ends-on-an-accepted-step premise is rebuilt with max_iter=17, the same state the old plateau stop left (widths 0.0158); the fit now runs to 19 and ends 0.0068 widths from its optimum.
- Alternatives considered: let the trust radius grow under repeated accepted capped steps (changes every run: the user's call, left in B13); more refresh passes (a default); gate on |g_n| as well (a second threshold; the cap alone fixed the case and left every uncapped run identical).
- Source: recommended (Q-295) and auto-picked (D-424)
- Revisit if: a fit crawls at a tiny radius (e.g. the 1e-4 floor) to the 40-flat fallback where it used to stop early: the verifier saw none in 169 floor runs.

### D-426 · Q-296: fix the unwrapped dihedral step under symmetry (B14) (2026-12-27)
- Decision: wrap the dihedral parts of the internal step re-read after symmetrising (as _dp_realised does), so model_delta, the step-size convergence test and the history read the step taken; measure its reach on the 57-case suite and the benchmark before calling it done; align the bootstrap's _trust_limited with _step_at_trust_cap. No default change.
- Why: a dihedral at +-180 deg that barely moved reads 2 pi; that step feeds acceptance (eclipsed ethane: 11 of 19 such rows refused) and convergence.
- Alternatives considered: B7 a Hessian-worker timeout; growing the trust radius under capped steps (changes every run: the user's call).
- Source: auto-picked, no answer in 15 min (Q-296, 18:47 UTC)
- Revisit if: the user picks another option.

### D-427 · T-204 outcome: the re-read internal step wraps its dihedrals (B14) (2026-12-27)
- Decision: in internal mode with symmetry on, the step re-read after symmetrising (q_trial - q_curr) has each dihedral part beyond pi wrapped at its source (_dihedral_steps_wrapped), so model_delta, the step-size convergence test, the Cartesian fallback's trigger (bt_err > 0.1 |dp|) and the history read the step taken. The plateau cap test reads the history norms directly (T-203's separate wrapped copy removed). The cap test's preconditioner exclusion (T-203) is removed: the preconditioner acts only in Cartesian mode and leaves a cut null part at its cap. The bootstrap is unchanged: with the history wrapped at its source its _trust_limited already matches the fit's test on every split row. No default change.
- Why: a dihedral at +-180 deg that barely moved read 2 pi (eclipsed ethane |dx_n| 8.886 for a 6e-15 A step; trans-H2O2 66 of 371 rows).
- Verified (rule R1-R4, committed 18:48 UTC before any result): R1 21 benchmark molecules bit-identical; suite 55 of 57 bit-identical against T-203's final runs, the two expected differ. R2 no row > 3 in any rerun. R3 kept: ethane and trans-H2O2 have the same answers (max |dx| 0), refusals (32, 37), iterations, Hessians and gradients, weighted rms and energy; only the 19 ethane rows' dx/dq norms and model_delta (and the printed tables) change. B14's "11 of 19 refused" was correlation: the default joint step's ratio test reads _dp_realised, already wrapped; model_delta gates acceptance only for a split step under enforce_quantum_descent. R4 the full test suite passes; an independent verifier (42 + 32 non-crossing fits bit-identical; 35 trans-HOOH fits: no row > pi, |model_delta| <= 1.65e-3 from 0.45-0.50, answers equal to 2.6e-13 A, two split fits stop 2-3 iterations earlier on their own convergence rule; 24 mutants: 19 killed, 4 equivalent, 1 gap) found that the preconditioner premise was wrong (null parts at exactly 1.0 of the cap read as uncut, internal and Cartesian) and the fallback trigger untested; both fixed and their mutants killed. Every other place that differences internal coordinates wraps or cannot see a turn (verifier's list).
- Left: a nearly linear chain given dihedrals by hand (ic_use_dihedrals=True) reads half-turns on its undefined dihedral (|dx_n| pi; "auto" adds none there); docstrings of _wrap_dihedral_diff and _ic_prior_trial_rows say (-pi, pi], the code gives [-pi, pi).
- Alternatives considered: keep the bootstrap's null_capped/fallback change (no reachable row differs: the fallback needs the joint objective and the bootstrap reads split refits).
- Source: recommended (Q-296) and auto-picked (D-426)
- Revisit if: a split fit under enforce_quantum_descent refuses steps near +-180 deg.

### D-428 · Q-297: record the modes left out of the corrections in the uncertainty summary (B13(c)) (2026-12-27)
- Decision: keep, on the fit, the modes the correction table in force leaves out (D-421) and write them to quantize uncertainty's summary, with a warning when any is. No default change.
- Why: the run log printed them; the summary, which a reader of the widths reads, did not.
- Alternatives considered: let the trust radius grow under repeated capped steps; read a downward kink at a quantum minimum (B4(m)); both the user's call.
- Source: auto-picked, no answer in 15 min (Q-297, 19:49 UTC)
- Revisit if: the user picks another option.

### D-429 · T-205 outcome: the uncertainty summary names the modes the corrections leave out (2026-12-27)
- Decision: MolecularOptimizer keeps _correction_modes_left_out with the table in force (set where a table is applied, held or rebuilt; a build that gives no table leaves the previous table and its record), read by correction_modes_left_out() (a copy, plain floats). quantize uncertainty writes it as correction_modes_left_out ({} when none) and, when any, adds a warning ("the widths do not cover what those modes would add") to the summary's warnings and stderr. quantize run's output is unchanged.
- Verified: 8 new tests (model H-O-O-H tables; two end-to-end quantize uncertainty runs on the analytic water fixture, one with every build reporting a left-out mode); 9 mutants, all killed (one, dropping the float conversion, equivalent on the builder's current output; pinned by a numpy-values test); 204 related tests pass; full suite 2640 passed, 8 skipped. A mutation pass by me, not an independent verifier: the change adds a record and a report field, and no number moves.
- Source: recommended (Q-297) and auto-picked (D-428)
- Revisit if: quantize run's results or the report should carry it too.

### D-430 · Q-298: quantize run's results and report record the modes left out too (B13(c)) (2026-12-27)
- Decision: finish B13(c): each start's result carries the modes its corrections leave out; quantize run prints a warning for the selected answer; report.md, report.html and a rebuilt report carry it. No default change.
- Why: T-205 put them in the uncertainty summary only; a quantize run reader saw them only in the log.
- Alternatives considered: B12 stop applying the placeholder BOB correction by default; growing the trust radius under capped steps; both the user's call.
- Source: auto-picked, no answer in 15 min (Q-298, 20:26 UTC)
- Revisit if: the user picks another option.

### D-431 · T-206 outcome: quantize run's results, output and reports name the modes the corrections leave out (2026-12-27)
- Decision: one wording, harmonic_alpha.modes_left_out_note (None when nothing is left out), used by quantize uncertainty's warning, quantize run's line for the selected answer, and a "Warning:" line in report.md and report.html (from the selected start's correction_modes_left_out, which report_payload.json now carries so a rebuilt report keeps it). Each start's result records its own (a diagnostic that cannot fail the fit). Nothing is printed or written as a warning when nothing is left out; numbers do not move.
- Verified: 4 more tests (two quantize run runs on the analytic water fixture, one with every build reporting a left-out mode: results, printed line, both reports, payload, rebuilt report); 10 mutants of the new wiring, all killed; the T-205 tests unchanged; full suite 2644 passed, 8 skipped. A mutation pass by me (report wiring, no number moves).
- Source: recommended (Q-298) and auto-picked (D-430)
- Revisit if: a soft-mode molecule's report should say how much the left-out modes might add (needs an estimate of their alpha: not available, the Hessian does not determine them).

### D-432 · Q-299: print each correction number with its own sigma (B10) (2026-12-27)
- Decision: the run log's Σα line printed the correction's sigma (that of delta = alpha_sum/2) beside the alpha sum; print the sum and, beside it, delta with its sigma. Log text only.
- Alternatives considered: B12 stop applying the placeholder BOB correction by default; growing the trust radius under capped steps; both the user's call.
- Source: auto-picked, no answer in 15 min (Q-299, 20:59 UTC)
- Revisit if: the user picks another option.

### D-433 · T-207 outcome: the Σα log line prints delta beside its sigma (2026-12-27)
- Decision: "[harmonic-alpha] NAME: Σα (correction δ = Σα/2 ± its sigma) = A=+776.0 (δ=+388.0±98.0[, Δ=+x]); B=..." (components joined by "; "). The sigma is the table's sigma_mhz, which build_correction_table_from_hessian sets to half the alpha sum's (0.5 * sigma, to match delta = 0.5 * alpha_sum). No number moves.
- Verified: 2 tests (the line against the table built from the same Hessian, and the drift field); 4 mutants, all killed; full suite 2646 passed, 8 skipped. No other code or test read the old text.
- Source: recommended (Q-299) and auto-picked (D-432)
- Revisit if: a table entry gives delta_mhz directly (none from the Hessian builder does).

### D-434 · Q-300: a rebuilt report keeps every section (B10) (2026-12-27)
- Decision: carry in report_payload.json what report.md reads and the payload lacked, so `quantize report` rebuilds the report the run wrote. Report only.
- Alternatives considered: the heavy-tailed bootstrap "narrower" flag (B10); B12 the placeholder BOB default (the user's call).
- Source: auto-picked, no answer in 15 min (Q-300, 21:29 UTC)
- Revisit if: the user picks another option.

### D-435 · T-208 outcome: a rebuilt report.md is the one the run wrote (2026-12-27)
- Decision: the payload now carries the corrections table as plain rows (runner.reporting.rovib_report_rows; generate_rovib_report_section(entries=) renders them, and the isotopologue path renders through the same rows), the selected start's conformer_summary, bond_offsets, kraitchman, torsion_summary, torsion_objective_rows, torsion_rms_cm-1, and the outputs report.md listed (report_artifacts, which the rebuild passes back). An older payload rebuilds as before. report.html was already identical.
- Evidence: on the analytic water fixture the rebuilt report.md lost 40 lines (the corrections table, the conformer section, the bond-offset line, 7 outputs); with three isotopologues also the Kraitchman section. After: both rebuild byte-identical; a torsion table handed to the outputs rebuilds identically too (its RMS line read a field the payload lacked, found by that test).
- Verified: 7 tests; 10 mutants (one per carried field, the rebuild's outputs list, the rows branch, warnings, names), all killed after one survivor (names never checked against the input) was closed; 52 related tests pass; full suite 2652 passed, 8 skipped.
- Found, left (pre-existing): report.md reads result["torsion_summary"], which no run sets (run_generic keeps it under torsion_artifacts), so a torsion run's report has never shown its LAM section (B10).
- Source: recommended (Q-300) and auto-picked (D-434)
- Revisit if: report.md reads a new field: add it to the payload (test_report_rebuild_sections compares the two reports).

### D-436 · Q-301: a torsion run's report shows its LAM section (B10) (2026-12-27)
- Decision: report.md's LAM section reads result["torsion_summary"], which no run set; set it from torsion_artifacts. Report only.
- Alternatives considered: the heavy-tailed bootstrap "narrower" flag (B10); B12 the placeholder BOB default (the user's call).
- Source: auto-picked, no answer in 15 min (Q-301, 22:04 UTC)
- Revisit if: the user picks another option.

### D-437 · T-209 outcome: torsion runs' reports show the LAM / Torsion section (2026-12-27)
- Decision: run_generic puts torsion_artifacts["torsion_summary"] at result["torsion_summary"], where generate_lam_report_section's caller reads it. T-208's payload already carries that key, so a rebuilt report keeps the section.
- Evidence: the analytic water fixture with torsion_hamiltonian on (F 5, rho 0.1, V3 20 cm-1) wrote exports/torsion_summary.json and a report.md with no LAM section; after, the section shows F, rho, A/B/C, the LAM correction and the run's warnings, and the rebuilt report is byte-identical.
- Verified: 1 test (fails without the fix, passes with it), checking the section's numbers and warnings against torsion_summary.json and the rebuild; no other code reads the key (searched); full suite 2653 passed, 8 skipped.
- Source: recommended (Q-301) and auto-picked (D-436)
- Revisit if: torsion_summary gains fields the section should show.

### D-438 · Q-302: measure the "narrower" flag on heavy-tailed clouds (B10) (2026-12-27)
- Decision: measure how often the bootstrap cloud check flags heavy-tailed clouds whose widths are right, against the check as it stands. Measurement only.
- Alternatives considered: warn on a row both marked correlated and carrying an unfolded sigma (B10 (b)); B12 the placeholder BOB default (the user's call).
- Source: auto-picked, no answer in 15 min (Q-302, 22:45 UTC)
- Revisit if: the user picks another option.

### D-439 · T-210 outcome: the flag misfires as documented; every fix trades away the check's power (2026-12-27)
- Decision: no code change. The check (bootstrap._cloud_check) is as its docstring and the report's caveat describe; a fix is the user's call.
- Evidence: dev/heavy_tail_cloud_check.py, 2000 clouds per cell, seed 20261227, true mixture sd = analytic width = posterior width. Gaussian clouds: 0.3-0.5% of coordinates, 0.3-1.4% of nine-coordinate clouds flagged. 3-5% of refits in a tail 5-7x wider: 6-35% of single coordinates and 21-93% of nine-coordinate clouds flagged at 20-200 refits, 97-100% of flags "narrower"; worst near 50 refits (more refits reach the tails, fewer flags: at 200, 4-13% of coordinates). Matches the 2026-11-16 measurement (7-35%, 34-92%, 99%) the report's caveat quotes.
- Why no fix here: the cloud cannot tell a heavy tail it has not sampled from a narrow cloud. An assumed kurtosis floor that covers these tails (excess 17-28) moves the narrow-side bar at nine coordinates from 0.56 to 0.11-0.17 at 20 refits and from 0.83 to 0.50-0.57 at 200, so a truly narrow cloud is seldom caught; demoting narrow flags from DEPARTS to a note changes what the check reports. Both change a check's default: the user's call.
- Not measured: whether real clouds are this heavy-tailed. No saved run here has 20+ refits (the 379 saved checks are test runs with 3-4).
- Source: recommended (Q-302) and auto-picked (D-438)
- Revisit if: a real run with 50+ refits shows kurtosis above about 6, or the user wants one of the fixes.

### D-440 · Q-303: warn on a row with two correction sigmas (B10 (b)) (2026-12-27)
- Decision: report rows that carry both a correction sigma stated in the input and the sigma of a correction this run applied. Warning only.
- Alternatives considered: change the narrower check (the user's call); B12 the placeholder BOB default (the user's call).
- Source: auto-picked, no answer in 15 min (Q-303, 23:04 UTC)
- Revisit if: the user picks another option, or wants such rows refused or combined.

### D-441 · T-211 outcome: the run prints a [correction-warning] for such rows; nothing else changes (2026-12-27)
- Decision: SpectralEngine.rows_with_two_correction_sigmas() lists rows marked in vibrational_correction_rows that also have a correction sigma not yet folded in (sigma_correction_constants or a RovibCorrection's); MolecularOptimizer prints one warning per set of rows, after a correction table is applied at construction and after each harmonic correction.
- Evidence: water fixture, one in-process worker: the default run marks 8298 rows over 2766 weighting calls, none conflicting, no warning. With sigma_correction_mhz [0.5, 0.5, 0.5] on H2-16O all 2714 calls see A, B, C conflicting. The weights add 0.5 MHz in quadrature to a folded sigma of about 35700 MHz on this surface (no visible change), but the correlated error model takes 0.5 as the correction's sigma, and the fit took 2714 calls against 2766.
- Verified: 7 tests (both run paths, labels, a RovibCorrection's sigma, what the warning says the fit does, once per set of rows); 7 mutants, all killed after one survivor (the construction path untested) was closed; full suite 2660 passed, 8 skipped.
- Source: recommended (Q-303) and auto-picked (D-440)
- Revisit if: refusing or combining the two sigmas is wanted (the user's call).

### D-442 · Q-304: B4(h), an exactly linear start keeps A (2026-12-27)
- Decision: make the sanitizer treat an exactly linear start like a near-linear one; measure first, stop if any benchmark or suite answer moves.
- Alternatives considered: cache the error parts (B10 (c)); B12 the placeholder BOB default (the user's call).
- Source: auto-picked, no answer in 15 min (Q-304, 23:40 UTC)
- Revisit if: the user picks another option.

### D-443 · T-212 outcome: a component whose moment is zero is dropped at the start (2026-12-27)
- Decision: sanitize_isotopologues drops a component whose computed constant is exactly 0 (the zero-moment sentinel of _rotational_constants: the constant is infinite, not 0). One condition, spectral.py.
- Evidence: water's A at an exactly linear start on an axis was kept (its row zero by symmetry); on another line, or 1e-9 A off, it was dropped (row 2.5e12, 6.4e9). Water from LINEAR, symmetry none/auto, one in-process worker: FAST_DEBUG (1 start) 180 deg, r 0.8458, rms 4.9e5 -> 105.0600 deg, r 0.958656, A regained by refit (from the bent start FAST_DEBUG gives 105.0922, 0.958711: 0.03 deg off, rms 706 vs 649); BALANCED (3 starts) 105.0921 deg, rms identical before and after. No reference molecule (39, at their reference geometries) observes a constant whose moment is zero, so the benchmark's starts are not affected.
- Verified: 2 tests (sanitizer drops A on the axis as off it, bent keeps A, B, C; one-start run bends to within 0.5 deg and 2 mA of the one-start bent answer), both fail without the change; 70 linear-start tests pass; full suite 2662 passed, 8 skipped.
- Found, left (pre-existing, B4(e)): the fixture's stated C2v with a linear start fails in create_symmetry (unchanged by this).
- Source: recommended (Q-304) and auto-picked (D-442)
- Revisit if: a one-start linear run should reach the bent answer exactly (it stops 0.03 deg short under FAST_DEBUG).

### D-444 · Q-305: cache the error parts stacked rebuilds (B10 (c)) (2026-12-28)
- Decision: cache the constants' error parts, keyed on everything they read; answers bit-identical; measure the time saved.
- Alternatives considered: the stated-C2v linear-start crash (B4(e)); B12 the placeholder BOB default (the user's call).
- Source: auto-picked, no answer in 15 min (Q-305, 00:14 UTC)
- Revisit if: the user picks another option.

### D-445 · T-213 outcome: measured, not built; the saving does not pay for a stale-weights risk (2026-12-28)
- Decision: no code change. dev/profile_error_parts.py profiles the fixture: 1.52 s in all, stacked 0.454 s over 888 calls, of which _weighting_factor (parts, covariance, cached Cholesky) 0.213 s (0.24 ms a call), constant_error_parts 0.125 s, _effective_sigma 0.058 s. A cache saves at most 0.21 s (14%) of a run on the analytic surface, less its key's cost, and well under 1% of a quantum fit (ORCA, Psi4, PySCF); only backend none (spectral only) would gain much. The key would read about 20 inputs (eight iso keys, a RovibCorrection, eleven engine settings), mutated in place by scale_sigma, the harmonic rebuild and _widen_correction_sigma; one missed input weights the fit with stale errors, silently.
- Why: changing working code for a test-fixture speedup, with an accuracy risk, is not worth it; the user can still ask for it.
- Source: auto-picked (D-444); stopped on the measurement
- Revisit if: spectral-only (backend none) loops become a supported workload, or the suite's run time matters.

### D-446 · Q-306: a linear start with a stated C2v (B4(e) leftover) (2026-12-28)
- Decision: reproduce; make it fit to the bent answer, or refuse clearly if that would move another answer; no default change.
- Alternatives considered: build the error-parts cache anyway (the user's call); B12 the placeholder BOB default (the user's call).
- Source: auto-picked, no answer in 15 min (Q-306, 00:31 UTC)
- Revisit if: the user picks another option.

### D-447 · T-214 outcome: a linear start with a stated C2v fits to the bent answer (2026-12-28)
- Decision: symmetry.py: at an exactly linear geometry a stated non-linear, non-planar group tries an axis across the line first and keeps the usual one if that fails (_across_the_line); where the usual orientation fails on a near-linear start (apex-to-base vector mostly along the line), retry once with its part across the line (_bend_axis); other failures are refused as before. multistart.py: components_regained is asked once more after the Hessian refresh (guarded), and a start not yet refitted is refitted once and refreshed again; recorded like the first refit (components_regained, components_regained_error).
- Evidence: water from LINEAR, stated C2v: BALANCED crashed in create_symmetry (a jittered start: 176 deg, bonds 0.914/0.996 A) -> 105.0921 deg, 0.958711 A, A fitted; FAST_DEBUG 180 deg -> 105.0599 (as under none, 105.0600). A 12-run matrix ({FAST_DEBUG, BALANCED} x {none, auto, C2v} x {linear, bent}): every cell measured before is identical to the last digit.
- Verified: independent verifier (14 mutants: 7 killed, 5 meaningful survivors, 2 equivalent). It found a new crash path, confirmed here: linear HCN stated C2v and linear water stated C3v raised. Fixed with the fallback. Also fixed: the retry now runs only on near-linear starts (a bent start with bonds 0.4 A apart is refused as before), the late check is guarded, and a failed late refit is recorded. All 5 survivors and 3 new mutants are now killed. 10 tests in test_linear_start.py (77 pass); full suite 2669 passed, 8 skipped.
- Found, left (not a regression): 71 of 2000 jittered near-linear starts (verifier) still get the usual axis close enough to the line that every atom maps to itself, so the projection holds them at 180 deg; a 1-start run from one stays there (BALANCED picks another start).
- Source: recommended (Q-306) and auto-picked (D-446)
- Revisit if: such a start matters (treat "every atom its own image under a 2-fold or higher rotation" as a failed orientation).

### D-448 · Q-307: near-linear starts held at 180 deg under a stated group (B4(o)) (2026-12-28)
- Decision: treat "a proper rotation maps every atom onto itself" after the usual orientation as a failed orientation; try the bend axis, keep the usual one if that fails; no default change.
- Alternatives considered: B10 hygiene (13 optimizer settings nothing passes); B12 the placeholder BOB default (the user's call).
- Source: auto-picked, no answer in 15 min (Q-307, 01:37 UTC)
- Revisit if: the user picks another option.

### D-449 · T-215 outcome: near-linear starts under a stated group keep their bend (2026-12-28)
- Decision: symmetry.py: when the usual orientation succeeds but a proper rotation maps every atom onto itself (_on_a_rotation_axis), try the bend axis and keep the usual one if that fails or also holds. _bend_axis gates on near-linear spread (second below 1.5e-2 of the largest, about 157 deg for water; replaces T-214's cos > 0.5 gate on the apex-to-base vector), and with no apex (HCCH) takes the second spread.
- Evidence: 2000 jittered water starts under C2v: T-214 446 raise + 71 held straight -> 2000 keep their bend (verifier: 0 of 20000 raise at 0.03 A). Seed-53 one-start run 180 -> 105.0917 deg, A fitted. Jittered HCCH under C2v/C2: held -> ends paired (400/400). 12-run water matrix and 36-case geometry sweep identical; verifier: 2412 bent-molecule projections, Cinf_v/Dinf_h and 600 auto cases identical.
- Accepted (verifier findings 1, 2): bent starts with very unequal bonds under C2v, and near-planar AB3 under C3v, that T-214's cos gate had let through are refused again, as before T-214 (40afe19).
- Verified: own mutants 8 (7 killed, 1 equivalent); verifier 11 (5 meaningful survivors); all closed with tests, plus 2 new mutants killed. 93 tests pass in test_linear_start.py; full suite 2685 passed, 8 skipped.
- Source: recommended (Q-307) and auto-picked (D-448)
- Revisit if: a flat AB3 start under C3v matters (the apex-to-base axis is noise there: try the smallest-spread axis, B4(p)).

### D-450 · Q-308: flat AB3 starts under a stated C3v (B4(p)) (2026-12-28)
- Decision: when the usual orientation fails for a non-planar group with a 3-fold or higher axis, try the thinnest direction; keep the refusal (first error) if that fails too; no default change.
- Alternatives considered: B10 hygiene (13 optimizer settings nothing passes); B12 the placeholder BOB default (the user's call).
- Source: auto-picked, no answer in 15 min (Q-308, 03:27 UTC)
- Revisit if: the user picks another option.

### D-451 · T-216 outcome: flat AB3 starts under a stated C3v fit (2026-12-28)
- Decision: symmetry.py: where the usual orientation fails, a non-planar group with a 3-fold or higher axis also tries the thinnest direction (_flat_axis), after the near-linear bend axis; its frame is then re-derived from the principal C_n's own pairing (_axis_from_pairing, a Kabsch fit) and kept if the pairing is the same. A start neither retry fits is refused with its first error.
- Evidence: jittered NH3 (N-H 1.0 A, 0.03 A) under C3v and C3: refused 950/867/634/195/2 of 1001 at heights 0/0.05/0.1/0.2/0.38 A -> 0; starts that fitted before bit-identical; new fits move a median 0.04 A. 20000 random cases: 67 change, all refused -> fitted; 2412 bent-molecule cases: 203, all refused -> fitted (benzene stated C6v 201, NH3 2). Water and geometry sweeps identical.
- Verified: verifier (10 mutants, 1 meaningful survivor; F1: near-symmetric tops CH4, SF6, P4, cyclopropane stated C3v fitted with a 5-15 deg tilted axis, moves 0.23-0.27 A). Fixed by the pairing refinement (thinnest-direction retry only, so T-214 / T-215 bend frames are unchanged): CH4 0.254 -> 0.054 A, SF6 0.234 -> 0.053, P4 0.229 -> 0.031, cyclopropane median 0.118 -> 0.062. Own mutants 15 (12 killed; retry order, the API gate before its test, and the same-pairing guard equivalent: 0 of 20000 cases differ without it). Full suite 2696 passed, 8 skipped.
- Left: the usual axis's own fits of flat NH3 are tilted (moves median 0.2 A where the retry's are 0.04); changing them would move accepted starts (backlog B4(q)).
- Source: recommended (Q-308) and auto-picked (D-450)
- Revisit if: B4(q) is picked.

### D-452 · Q-309: measure real bootstrap clouds' tails (2026-12-28)
- Decision: run water at HF with a ~40-refit bootstrap; read each coordinate's kurtosis and whether the cloud check's "narrower" flag fires; measurement only.
- Alternatives considered: B4(q) re-derive the usual axis from the pairing (moves starts that fit today: the user's call); B12 the placeholder BOB default (the user's call).
- Source: auto-picked, no answer in 15 min (Q-309, 04:57 UTC)
- Revisit if: the user picks another option.

### D-453 · T-217 outcome: real bootstrap clouds are not heavy-tailed; the "narrower" flag does not misfire on them (2026-12-28)
- Decision: no change to the cloud check. Measured four real 200-refit clouds (pyscf HF/cc-pVDZ): water C2v and formyl fluoride Cs (dev.monofluoro_references, measurement widths), each with error-model and rto. Kurtosis 2.5-4.0; 0-1.0% of refits beyond 3 sd (Gaussian 0.27%). The check on 4000 random 20-refit subsets flags 0.3% (water, both), 1.1% (FCHO error-model), 0.7% (FCHO rto) of clouds, all as narrower; at 40 refits 0.1-0.4%. Its own Gaussian rate at 20 refits was 0.3-1.4% (T-210); the heavy-tail simulation 21-93%. dev/real_cloud_tails.py makes the configs and reproduces every number.
- Why: the T-210 concern (heavy tails read as "narrower") has not been seen on real runs, so neither of its fixes (a kurtosis floor; demoting the flag) is needed on this evidence.
- Limits: refits hold the base's quadratic model, so a cloud cannot carry tails from the quantum surface's anharmonicity; two small rigid molecules, one method.
- Source: recommended (Q-309) and auto-picked (D-452)
- Revisit if: a larger or flexible molecule's cloud shows kurtosis well above 4 or tail shares above 2%.

### D-454 · T-218: quantize uncertainty writes under a stated output.root (2026-12-28)
- Decision: Q-310 option 1. A config file that states output.root gets its uncertainty fit, starts and bundle under <root>/single/<name> and <root>/multistart_runs/<name>; one that states none keeps output/trials. Read from the raw file, since normalization fills in a default root.
- Why: quantize run honours output.root and the uncertainty command ignored it, so its runs landed in a folder the config never named (seen in T-217).
- Alternatives considered: run's timestamped folder per run (changes the stale-bundle rules: assumption, unconfirmed, that the fixed folder is wanted); honouring the normalized root (moves configs that state none: a default change, the user's call); output.run_dir left as it is (run treats it as a fresh folder).
- Source: recommended (Q-310) and auto-picked, no answer in 15 min; the layout an assumption, unconfirmed
- Revisit if: the user wants a timestamped folder per uncertainty run, or wants configs without a root moved too.

### D-455 · T-219: a null output root is no root; a root that is not text is refused (2026-12-28)
- Decision: Q-311 option 1. normalize_config replaces a null output.root with the default root (it kept the None, and quantize run wrote into a folder named None); validate_config refuses an output.root or output.run_dir that is not a str or path, saying to quote it; quantize uncertainty treats such a root as unstated, so the refusal bundle lands in output/trials.
- Why: both were silent wrong folders (T-218's verifier); YAML reads `root: 2024_01` as the integer 202401.
- Alternatives considered: refusing a null root (null reads naturally as "not set"); coercing numbers with str() (keeps the silent 202401).
- Source: recommended (Q-311) and auto-picked, no answer in 15 min
- Revisit if: a config needs a numeric folder name (quote it).

### D-456 · T-220: quantize uncertainty puts a stated output.run_dir before the root (2026-12-28)
- Decision: Q-312 option 1. A config that states output.run_dir gets its uncertainty fit, starts and bundle under <run_dir>/single/<name> and <run_dir>/multistart_runs/<name>, before any root, as quantize run puts run_dir first. Later runs reuse the folder and replace the bundle (run refuses an existing run_dir).
- Why: the last output-section mismatch between the two commands (T-218 verifier).
- Alternatives considered: refusing an existing run_dir as run does (a second uncertainty run of a config would fail); ignoring run_dir (the mismatch).
- Source: recommended (Q-312) and auto-picked, no answer in 15 min
- Revisit if: the user wants run_dir to mean a fresh folder per uncertainty run.

### D-457 · T-221 outcome: B4(q) changes no answer; a stated group never projects start 1 (B14) (2026-12-28)
- Decision: Q-313 option 1 (auto-picked, no answer in 15 min). Measurement only; no code or default changes. B4(q) closed: re-deriving today's axis from the pairing (scratch prototype) changes the start projection of 150-399 of 400 jittered NH3 starts per height (moves median 0.06-0.14 -> 0.04 A), but the final structures of the 8 most-changed starts are identical in both trees, as they must be: the fit's subspace is C3v about some axis and rotational constants do not depend on orientation.
- Found (B14): under a stated group, start 1 is fitted as given (symmetrize_starts, D-277: "start 1 untouched", decided for a detected group, which is within 0.05 A of the start). From a start off the group, each projected trial jumps by the off-group distance, every step is rejected (0/42 accepted), and the run reports the given start, outside the stated group, as "Converged" (score 65/100), spectral RMS 3.7-37 GHz. Synthetic NH3, 8 seeds per jitter level: with no Hessian corrections 1-4 of 8 from 0.01 A jitter up (smallest failing start 0.042 A off), in FAST_DEBUG and BALANCED alike (the nudged starts are then fitted unprojected); with Hessian corrections 0/48 BALANCED, 1/48 FAST_DEBUG (0.276 A off). dev/stated_group_start.py reproduces.
- Why: B4(q)'s premise was "tilted fits"; only an end-to-end fit tests whether a tilt reaches the answer.
- Alternatives considered: shipping the pairing axis (changes no answer, moves accepted starts: dropped).
- Source: recommended (Q-313) and auto-picked, no answer in 15 min
- Revisit if: a converged answer is found that depends on the frame (it would mean the subspace is not the group's).

### D-458 · T-222: a run says when its answer is outside its stated point group (2026-12-28)
- Decision: Q-314 option 1 (auto-picked, no answer in 15 min). backend.multistart.outside_group_record measures the largest atom distance between the answer and symmetry.symmetrize(answer); above 1e-4 A the run prints a warning ("the answer is outside the point group its fit was held to ... accepted none of its N steps, so it is the start as given, not a fit. Give a start in G."), report.md/html carry it, report_payload.json keeps it for rebuilds (best.outside_group), and quantize uncertainty adds it to its bundle (outside_group, warnings). No answer, default, exit status or start changes.
- Why: B14 runs reported the given start, 0.04-0.28 A outside the stated group, as converged; the RMS (10^4-10^5 x sigma) was the only sign.
- Alternatives considered: projecting start 1 (B14's fix; reverses D-277 for stated groups: the user's call, still open); a non-zero exit (changes behaviour scripts rely on: not taken).
- Source: auto-picked, no answer in 15 min
- Revisit if: B14's fix lands (the warning then fires only if a projected start also fails).

### D-459 · T-223 outcome: a wrong stated-group frame changes no answer; stated subgroups of symmetric and spherical tops fail under the default preset (2026-12-28)
- Decision: Q-315 option 1 (auto-picked, no answer in 15 min). Measurement only; no code or default changes. A stated label is placed by the principal axes of the unweighted coordinate spread (_orient_to_standard; 'inertia frame' in T-223's first wording, corrected by the T-224 verifier) and matched at 0.5 A; "auto" keeps the detection frame. Full groups build right in 20/20 orientations (every shipped stated config; NH3, CH3F, BF3, benzene, water, SO2, H2CO, CO2, OCS). A stated subgroup whose elements lie along a direction the inertia tensor leaves free is mostly refused, else built in a frame the start is 0.05-0.25 A off: CH4 C3v 16 right/24 wrong/160 refused of 200; CH4 C2v and Cs 0 right; NH3 Cs refused 20/20; CH3F Cs, BF3 C2v 4 and 2 wrong of 20, the rest refused.
- CH4 fits (HF/cc-pVDZ, synthetic rigid CH3D, CH2D2, 13CH3D, CHD3): a wrong frame alone changes no answer (seed 9, 0.060 A off, and seed 34, right frame, same structure: 0.01 mA without corrections, 0.06 mA with); every wrong-frame fit accepted steps (no B14 trap). Which H the C3 axis passes through moves the answer (0.01-0.7 mA without corrections, auto included; 1.8-10 mA with Hessian corrections on rigid data). Under BALANCED (the default) all 6 stated-group runs failed with the raw "Atom permutation detection failed" traceback (each start rebuilds the stated group from its own geometry); auto ran. Spherical tops cannot state their own group (Td, Oh unsupported). dev/stated_subgroup_frames.py reproduces.
- Why: B4(r) asked whether the wrong frame reaches an answer; it does not, but the refusals do reach the user, as crashes.
- Alternatives considered: none (measurement).
- Source: recommended (Q-315) and auto-picked, no answer in 15 min
- Revisit if: Td/Oh support lands, or stated groups are placed in the detection frame.

### D-460 · T-224: a stated group that cannot be placed says why (2026-12-28)
- Decision: Q-316 option 1 (auto-picked, no answer in 15 min). create_symmetry's stated branch turns the permutation-matching ValueError into StatedGroupPlacementError (a ValueError) with a message naming the two causes, the 1-based unmatched atoms, the geometry's detected group and the fix (`symmetry: auto`); `run` and `uncertainty` print it without a traceback and exit 1, as the traceback did; `uncertainty` also writes its bundle (symmetry_error). Placement itself is unchanged.
- Why: D-459: under BALANCED every CH4 stated-group run failed with a traceback advising "increase tol", which no config can do.
- Alternatives considered: placing stated groups in the detection frame (fixes the failures, moves answers of runs that work today: the user's call); exit 2 as a config error (changes the status scripts see: not taken).
- Source: auto-picked, no answer in 15 min
- Revisit if: stated groups are placed in the detection frame (the message's second cause then goes).


### D-461 · T-225: projecting start 1 moves no benchmark answer; the detected frame can be tilted (2026-12-28)
- Decision: Q-317 option 1 (auto-picked, no answer in 15 min). Measurement only (dev/start_group_offsets.py); no code, default or answer change. Result: the B14 fix cannot move a benchmark row, since scripts/accuracy_upgrades_benchmark.py and scripts/monofluoro_benchmark.py build MolecularOptimizer directly (no run_multistart, so symmetrize_starts never runs), and the four shipped configs that give coordinates are exactly symmetric. Projecting a cached theory minimum before the fit moves the answer 0.0007 mA (formaldehyde HF), 0.0001 (cyclopropanone HF), 0.074 (ketene B3LYP, a different path). Found on the way: detect_symmetry takes the first candidate frame that passes at 0.05 A, and an on-axis atom's noise can set the in-plane direction (formaldehyde HF: O 4e-5 A off the C2 axis gives x 0.88 deg out of the plane). 4 of 54 cached starts have frames 0.5-0.9 deg from the best; the projection then distorts them 0.10-0.24 mA, against <= 0.03 in the best frame. Fits in the detected vs best frame: formaldehyde HF 0.0007 mA, B3LYP 0.0001, ketene B3LYP 0.074 (18 iterations vs 11). The prior Kabsch-aligns its target, so a rotated group costs nothing once the fit moves.
- Why: Q-317 asked what the B14 fix would move before deciding it.
- Alternatives considered: running the full benchmark with projected starts (pointless: the harness never projects); fixing the frame choice (drop seeds shorter than a fraction of the tolerance, or keep the frame with the smallest residual): it moves answers of runs that work today, by <= 0.074 mA here, so it is the user's call and low value (B4(s)).
- Source: auto-picked, no answer in 15 min
- Revisit if: a molecule's fit with a tilted frame differs by more than its reference uncertainty, or the tilt is shown to cost iterations beyond ketene's one case.

### D-462 · T-226: pyridazine not added; it fails the held-out bar (2026-12-28)
- Decision: Q-318 option 1 (auto-picked, no answer in 15 min) stopped before any transcription. The records already settle it: D-226 found Owen et al. 2021's recommended r_e^SE misses the held-out bar (<= 0.5 mA at 1 sigma on every bond) and only a non-recommended subset (the full data set) passes; T-178 (D-366, commit 9a9d3f7) dropped it for the same reason. Taking the passing subset would pick the reference to fit the test. Nothing added; no code, default or answer change.
- Why: the deadline task said to stop if the data could not be used; the bar is what keeps the held-out set comparable (all 19 entries meet it).
- Alternatives considered: score pyridazine on its full-data-set structure, or with a looser bar for it alone (changes what counts as held out: the user's call); 1H-1,2,3-triazole (needs the AIP supplement, which the user could supply); glycolaldehyde (O-H r_e^SE differs 2.5 mA between methods).
- Source: auto-picked, no answer in 15 min
- Revisit if: the user loosens the bar or supplies triazole's supplement; a new r_e^SE inside the bar is published.

### D-463 · T-227: quantize validate places a stated group as the run will (2026-12-28)
- Decision: Q-319 option 1 (auto-picked, no answer in 15 min). runner/usability.stated_group_check, called only by `quantize validate` (validate_config, which every run calls, does not), for generalized configs with geometry.method coords: the run's "Symmetry error" and exit 1 when the group cannot be placed on the given coordinates; [config-warning] lines when the coordinates sit > 1e-4 A off the placed group (naming a wrong frame when a rotation places them on it), or when the group is refused or misplaced on any of 12 seeded rotations or 12 copies nudged as the run nudges its later starts (0.03 A, as built and projected). create_symmetry gains explain=False (no detect_symmetry) for the copies. Every tracked config validates with identical output; no run, answer or default changes.
- Why: validate said "Config OK" for stated groups the run then refused (T-224) or lost at a later start (D-459).
- Found on the way: nudged starts, not orientation, are what fail. Staggered ethane stated C3v, a random 24-atom C2v molecule and CH2F2 stated C2v (a full group of an asymmetric top) place in every rotation, yet every BALANCED run tried without held corrections failed at a later start (ethane 1/1 by the verifier, the 24-atom molecule 3/3, CH2F2 2/2). D-459's "full groups always place" holds for orientations, not for nudges.
- Alternatives considered: rotations only (missed those); check inside validate_config (would change every run's status: refused); test nudges only (rotations also catch the wrong-frame case and exact symmetric tops).
- Source: auto-picked, no answer in 15 min
- Revisit if: the run starts projecting nudged starts onto a stated group whatever the probe says (B14), which would remove the as-built failures.

### D-464 · T-228: a nudged start a stated group cannot be placed on is taken from its projection (2026-12-28)
- Decision: Q-320 option 1 (auto-picked, no answer in 15 min). Under a stated point group, a nudged start the group cannot be placed on as built (create_symmetry(label, elems, start), as every fit places it) is replaced, before any fit, dihedral probe or uncertainty build, by its projection onto the group placed on start 1 (multistart._place_stated_group_on_nudged_starts, called in run_multistart and run_from_config after _shared_start_symmetry); the held corrections' probe descends from that projection when it tries a nudged start (_probe_start). Every other start is left as built; nothing changes for detected groups, starts already projected (applied), or a refused start 1. A projection refused too is said so before the run stops (refused_after_projection). validate counts only projected nudged copies. Commits eb3c393, 8d5fd4d.
- Why: T-227 found stated groups (CH2F2 C2v, a full group; staggered ethane C3v; CH4 C3v/C2v; a 24-atom C2v molecule) refused on the run's nudged starts, ending every BALANCED run tried without held corrections with "Symmetry error". Under a stated group every fit is held to the group anyway, so projecting only a refused start loses no saddle escape (D-279's reason for as-built starts).
- Verified: those runs and quantize uncertainty now complete (CH4 survey, 200 orientations: C3v 41 -> 0 failing, C2v 17 -> 0, Cs 32 -> 25: refused projections); 20 working run pairs bit-identical old vs new (starts, finals, freq_rms, best, start_symmetry, [multistart] lines), pyscf HF/STO-3G applied runs identical; an oracle over 2160 nudged starts: a start changes iff its fit would have raised (0 mismatches); every tracked config's validate output identical. Benchmarks untouched (the harness never runs multistart).
- Alternatives considered: project every nudged start under a stated group (moves working runs: the user's call, Q-320 option 2); place stated groups in the detection frame (the user's call); cap the projection's move (a wrong-frame CH4 C3v start moves 0.32 A, but a cap only restores the failure; the move is printed).
- Source: auto-picked, no answer in 15 min
- Revisit if: B14 (projecting start 1) or detection-frame placement lands, or a refused projection (CH4 Cs) turns up in a real config.

### D-465 · T-229: the legacy water runner warns when its answer is outside its point group (2026-12-28)
- Decision: Q-321 option 1 (auto-picked, no answer in 15 min). molecule_runners/run_water.py prints "[water] warning: " + outside_group_note(best["outside_group"]) after selecting its answer, as quantize run does (T-222, D-458). Selected answer only. No answer, default or exit status changes.
- Why: B10: the runner recorded the flag per start (run_multistart) and printed nothing.
- Verified: dev/tests/test_run_water_outside_group.py (main() with recorded results); 5 mutants killed. Not run end to end (needs ORCA).
- Alternatives considered: zero-centred BOB default (D-391) and projecting every nudged start: the user's calls.
- Source: auto-picked, no answer in 15 min
- Revisit if: the legacy runners are retired.

### D-466 · T-230: opt-in zero-centred built-in BOB, use_builtin_bob: zero_centred (2026-12-28)
- Decision: Q-322 option 1 (auto-picked, no answer in 15 min). rovibrational_corrections.use_builtin_bob takes true (default, unchanged), false (unchanged) or zero_centred (with _, - or spaces; centred or centered): get_builtin_bob_params(zero_centred=True) marks built-in element entries (_zero_centred) and bob_delta_b adds their sigma, including the unknown-axis bound, and no value: D-391's arm C. User bob_params keep their shift. Any other text is refused with ConfigError in validate and in the run (it used to count as true, so a quoted "false" or a typo ran the shifted default silently); non-text values keep their old truth value.
- Why: D-391 measured arm C as the best of three (held-out ten 0.6879 -> 0.6237 mA, z rms 1.043 -> 0.919, 17 of 19 better) but it existed only as a harness patch; the default stays the user's call (B12).
- Verified: harness replay on the current engine (t165/qeng15.py, QBOBZC=1): ketene and pyridine equal T-187's stored arm-C outputs bit for bit; the opt-in equals the QBOB0 patch on ketene. Furan could not replay (the current engine's path differs from wt163's there; fresh Hessians hit the 1700 s limit). Verifier on 3767ea5: 0 differing rows in 6362 (1363 random scenarios) against the patch without user params; default and false identical old vs new in 270 cases and end to end; the marker breaks no reader; 34 mutants, 28 killed, 5 equivalent, 1 test gap (closed). Fixes 33c4a47 and cd8ff2d: 9 mutants of the text check, all killed. Full suite 2867 passed at 3767ea5.
- Alternatives considered: zero-centred as the default (D-391 option; a default change, the user's call); reading "false" text as false (changes what an existing config does without telling; refusing names it instead).
- Limits: D-391's numbers come from the harness's best setup (B3LYP/6-31G(d), computed g, the ldiff weighting prototype not in the engine); the gain under the engine's own weighting is unmeasured. A config that lists the placeholders in bob_params itself (configs/example_water_semi_experimental.yaml) is not changed by zero_centred.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks a BOB default (B12), or measured u-values replace the placeholders.

### D-467 · T-231 reading rule: the BOB settings under the engine's default setup (2026-12-28, before any result)
- Source of the task: Q-323 option 1, auto-picked, no answer in 15 min (deadline 15:34 UTC).
- Arms, all on the engine at 66bfb74 (worktree wt231), harness t165/qeng16.py mode meas (model_error correlated_weighting true, correlated_floor "measurement" = the engine default; rho 0.99 default; no electronic term; BALANCED; harmonic and anharmonic corrections from the Hessian; B3LYP/6-31G(d) start and prior as every T-15x+ run): A = use_builtin_bob default (true); B = false; C = zero_centred (the T-230 opt-in). Tags _t231a/_t231b/_t231c. One quantum cache per molecule shared by the three arms (geometry-only results), seeded from every stored cache of that molecule.
- Control first: water A run twice (_t231a, _t231actl) must give identical bond_err_ma; else the difference sets the noise and the 0.005 mA bars below are raised to 2x it.
- Engagement: every C log prints "Zero-centred"; no B log prints a "[BOB]" built-in notice; every A log prints one and no "Zero-centred". A failed check voids that molecule's arms.
- Population and metrics as D-387: the 19 (held-out ten: aziridine, acrolein, pyridine, oxazole, furan, cyclopropanone, triazole_124, pyrimidine, thiazole, thiophene; plus the nine pool members); mean per-molecule bond rms over the held-out ten and over all 19; pooled bond z rms, |z| > 3 count, max |z| over the 19. Benzene, maleic anhydride, HN3 reported separately.
- Outcome cases (dC = C - A):
  - H (D-391 holds under the default): dC(held-out ten) <= -0.005 mA AND dC(all 19) <= +0.002 AND C's z rms in 0.6..1.2 AND C's |z| > 3 count <= A's.
  - T trade: the two accuracy clauses hold, a z clause fails. Flagged.
  - N no measurable effect: |dC(held-out ten)| < 0.005 AND |dC(all 19)| < 0.005.
  - W hurts: dC(held-out ten) >= +0.005.
  - Anything else: reported as measured, no recommendation.
  - Also reported: B against A by D-387's H clauses, dC-B (|dC-B| < 0.005 = equally accurate), per molecule, OOS three.
- Each clause can fail at n = 10 / 19.
- No default changes in any case; making C (or B) the default stays the user's call, never Recommended.
- Cost limit: if the 19 x 3 project past 5 h on 2 lanes x 2 threads, the held-out ten (queued first) give the verdict on their clauses alone and the rest is reported when done.
- Source: assumption, unconfirmed (rule written by me under Q-323's auto-pick, committed before any result)
- Revisit if: the control does not reproduce, or an engagement check fails.

### D-468 · Q-324: keep T-231 running past its cost estimate (2026-12-28)
- Decision: option 1 (auto-picked, no answer in 15 min, deadline 19:27 UTC). The held-out ten run to completion (~20 h on 2 lanes, fresh fits for arms A and B; C replays B), then the pool nine and the out-of-sample three; checks every 2 h by a background wait; verdict by D-467 when the held-out ten are done.
- Why: D-467's cost clause already says the held-out ten give the verdict past 5 h; the overrun came from my estimate (T-187's cached replays, not fresh fits). Pausing trades evidence for time and is the user's call.
- Alternatives considered: pause now with the quantum cache kept and report partial (never auto-picked).
- Source: auto-picked, no answer in 15 min
- Revisit if: the user asks to pause or redirect.


### D-469 · T-231 outcome: under the engine default the BOB setting has no measurable effect; zero_centred acts as false (2026-12-29)
- Result (D-467 rule, held-out ten only under its cost clause; harness t165/qeng16.py mode meas on 66bfb74; scorer t231/score.py): mean per-molecule bond rms A (default, BOB on) 1.8656, B (false) 1.8624, C (zero_centred) 1.8624 mA; dC-A = dB-A = -0.0032 (bar 0.005), dC-B 0.0000. Verdict N: no measurable effect on the held-out ten. C better than A on 7 of 11 (with water); per molecule |dC-A| <= 0.018 (thiophene). z over the ten: rms 0.467 / 0.466 / 0.466, none > 3, max 1.37 (thiazole). Median bond widths equal to 4 digits (e.g. pyridine 3.5149 / 3.5146).
- Checks: control water A twice, max |d bond_err| 8.9e-10 mA; engagement passed on all 11 (none voided). Arm A reproduces the stored old-engine meas fits (t155/out6, t163/out) to 1e-4 mA on every bond.
- Why C = B: under correlated_floor "measurement" the 0.1% relative floor sets each row's independent sigma; hypot(measurement part, BOB width) is at most 0.099 of it on every row of the 22 molecules (t231/bobsize2.py), so the BOB width never reaches a weight. C equals B to 16 digits (max|z|) on 7 of 10 and to 3e-7 or better on oxazole, furan and thiazole. D-391's gain (-9% held out, z rms 0.92) lived in the harness's ldiff weighting, whose independent part has no floor.
- Also seen: under the engine default the held-out ten sit at 1.87 mA with z rms 0.47 (widths about twice the errors), against 0.69 mA and z rms 1.04 for the harness's best setup (D-387 arm A). The gap is the weighting (B1), not BOB.
- No default change. Making false or zero_centred the default stays the user's call (B12); under the engine default either is a no-op on accuracy and widths.
- The pool nine and the out-of-sample three keep running (D-468) and are reported when done; they cannot reverse the held-out verdict, only add the all-19 clause.
- All 19 (scored 06:42 UTC 2026-12-29): A 1.3940, B 1.3938, C 1.3938 mA; dC-A -0.0002, dC-B 0.0000; z over 19 rms 0.464 for all three, none > 3, max 1.37. Verdict N holds on both clauses. Pool nine per molecule |dC-A| <= 0.015 (formaldehyde +0.015, thioformaldehyde +0.014); C better than A on 11 of 19. B by D-387's H clauses: fails (no measurable gain). Out-of-sample three (benzene, maleic anhydride, HN3) still running.
- Source: measured (rule D-467, auto-picked task Q-323)
- Revisit if: the default weighting changes (B1), when BOB's width would reach the weights again.
- Final (2026-12-29, 66 of 66 arms, t231/score.py): unchanged. Out of sample (default / false / zero_centred, bond mA): benzene 0.367 / 0.349 / 0.349, maleic anhydride 1.108 / 1.104 / 1.104, hydrazoic acid 3.684 / 3.687 / 3.687; held-out ten 1.8656 / 1.8624 / 1.8624, all 19 1.394 for each, z rms 0.464, |z|>3 none. Verdict N (no measurable effect under the engine default).

### D-470 · Q-325: let T-231's remaining runs finish; consolidate the records meanwhile (2026-12-29)
- Decision: option 1 (auto-picked, no answer in 15 min, deadline 05:02 UTC). The pool nine and the out-of-sample three run on in the background (D-468's 2-hourly waits); the all-19 numbers are reported when done. Meanwhile learnings.md, lessons.md and graph.md are consolidated (past their size limits). No engine change.
- Why: D-467 covers the 19 and the three; the remaining runs finish the agreed measurement. Options 2 (the level-difference weighting as an opt-in: a trade, B1) and 3 (the BOB default, B12) are the user's call.
- Alternatives considered: the level-difference opt-in; a BOB default change; done for now.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user picks option 2 or 3.

### D-471 · Q-326: B3(c)+(d), validate agrees with run on the bond-offset tilt; an opt-in disk cache for the MP2 reference minimum (2026-12-29)
- Decision: option 1 (auto-picked, no answer in 15 min, deadline 07:01 UTC). (c) One shared check (runner) of whether the bond-offset tilt can apply, called by validate_config and by translate_config on the same config, so quantize validate (and the run's own validate_config step, before its run directory is made) refuses what translate refused: bond_offsets: true at a level with no table, spectral-only, harmonic_from_hessian false, a separate correction level, corrections_at_theory_minimum false, and bond_targets: mp2 through orca/psi4. Same messages as the run. (d) output.cache_dir (opt-in; absent or null = no cache, as today): the bond_targets: mp2 reference minimum is stored there and reused when every input is bit-identical (reference level and backend settings, software version, elements, the symmetrised start, its Hessian, the symmetry projector, the search settings); converged results only; verified on read; atomic writes. Used by quantize run and quantize uncertainty.
- Why: B3(c) (t149 verify matrix: validate ok, run refuses) and B3(d) (MP2 minimum recomputed every run, up to ~1 h on a ring; quantize uncertainty recomputes it again). Neither changes an answer.
- Alternatives considered: caching by default under output.root (a default change: the user's call); a key rounded to 1e-9 A (more hits, answers equal only to ~1e-9 A); Options 2 (level-difference weighting opt-in, B1) and 3 (BOB default, B12): the user's call.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user wants the cache on by default, or the held corrections (hours) cached too.

### D-472 · T-232 outcome: validate and run share the bond-offset tilt check; output.cache_dir reuses the MP2 reference minimum (2026-12-29)
- Built: (c) runner/usability.bond_offsets_check, called at the end of validate_config (ConfigError, the run's message + ".") and by translate_config (ValueError; prints level and reason from it). (d) output.cache_dir (opt-in): backend/spectral/reference_minimum_cache.py (sha256 key over every search input exactly: make_reference_backend's level tag, the search's and the backend's module files, pyscf/numpy versions, elements, symmetrised start, its Hessian, the projector, the search settings; each file carries a sha256 of its result; verified on read; converged only; atomic writes); a cache that cannot be written warns and keeps the search; the run line and report say "when computed; read from the cache". validate also refuses an output.root / run_dir / cache_dir whose ~user has no home directory (it was a run-time traceback).
- Measured: matrix (t232/matrix.py, 2520 configs): validate-ok-run-refuses 441 -> 0; validate-stricter rows (450) unchanged; 28 shipped configs: verdicts unchanged. Verifier's 16208-config matrix: no validate-ok-run-refuses, translate outcomes identical to 456326d, every newly refused config refused by the old run with the same message. Water B3LYP/6-31G(d), bond_targets: mp2, quantize run twice: the second run read the minimum (an exact-key hit across processes), all ten exports byte-identical; quantize uncertainty read it too.
- Verifier (b1bca9f): 4 defects confirmed and fixed in a1cc6f0 (a helper edit, _rigid_free_basis, was not in the key and returned the old minimum; a file as cache_dir aborted the run after the search; ~unknownuser a traceback; edited stored numbers read as a hit); 52 mutants, 37 killed, 3 equivalent, 12 survived, each closed by a test; 7 mutants of the fixes, all killed. Full suite at b1bca9f: 2924 passed, 10 skipped; at a1cc6f0: 2939 passed, 10 skipped.
- No answer or default changes: without output.cache_dir nothing is read or written (the verifier found tilt, info and stdout identical to 456326d).
- Source: measured (task auto-picked under Q-326, D-471)
- Revisit if: the user wants the cache on by default, or the held corrections (the hours quantize uncertainty repeats after quantize run) cached too.

### D-473 · Q-327: extend output.cache_dir to the quantum Hessians and gradients (2026-12-29)
- Decision: option 1, auto-picked at the 08:02 UTC deadline (no answer). With output.cache_dir set, the real fit-level and correction-level pyscf backends are wrapped (inside the bond-offset tilt) so each run_hessian, run_hessians and run_gradient result is stored on disk and read back for an exact repeat; nothing changes without the key.
- Design (assumption, unconfirmed; revised while building, see D-474): key = sha256 over the call type, the exact geometry bytes, every backend attribute that is not declared state (any setting that cannot be written as JSON disables caching rather than being left out), the backend's code files and library versions, and the state the backend carries at the start of the call. A hit restores the state the call left. Backends that declare no state (ORCA, psi4) are not cached. The minimum searches' own internal gradients (optimise) are not cached.
- Why: quantize uncertainty after quantize run repeats the held corrections (minimum, Hessian, cubic field) and the whole multistart; a re-run repeats everything. Hours on a ring at B3LYP (D-472 Revisit).
- Alternatives considered: cache the held-correction table as a whole (covers the minimum search but not the fits, and its key would span every optimizer kwarg); round the geometry like hessian_cache.py (would serve a neighbouring point's Hessian; refused, exactness kept); cache Hessians only (a hit leaves the gradient at the same point to a fresh SCF, which differs at SCF tolerance and the path diverges).
- Source: auto-picked, no answer in 15 min (Q-327 option 1)
- Revisit if: the user wants caching on by default, ORCA or psi4 cached, or the optimise searches cached too.

### D-474 · T-233 design: the carried state is part of the key, and a held mean field is rebuilt, not reused (2026-12-29)
- Decision: pyscf's cache_state() is the SCF guess (the density and the mo_coeff/mo_occ pyscf tags it with) plus, while a mean field is held, its origin (geometry, the guess its SCF started from, the tight flag). The key includes it; a hit restores it (restore_cache_state), and the next call at the held geometry rebuilds the mean field by the same SCF from the same guess (_replay in _mean_field), which is the one an uncached run would hold.
- Why: measured on water. The guess restored without its orbital tags moved the next gradient by 2e-15 Ha/bohr, no guess by 1e-7; a guess-only key let a revisited geometry (A, B, A) or another backend's entry serve a result computed from another guess. With state in the key and the rebuild, six departing call patterns (b3lyp/6-31g(d), hf/6-31g, mp2/sto-3g) matched an uncached backend bit for bit (t233/smoke2.py).
- Alternatives considered: restore the density only and accept agreement to SCF convergence (the codebase accepts that for hessian_workers; refused because a cache should not move a bit); store the mean field (not serialisable).
- Source: measured (within D-473's auto-picked task)
- Revisit if: entries get too large on big bases (each holds two densities and two orbital sets).

### D-475 · T-233 verifier fixes: the machine and threads in the key; batches read whole; bit for bit is a one-thread claim (2026-12-29)
- Decision: the cache key's software record also carries the environment: the processor (model, instruction flags), usable CPUs, OMP/OPENBLAS/MKL thread variables, the loaded maths libraries' threads and kernels (threadpoolctl when installed; it is not required), and pyscf's OpenMP threads (a batch: each worker's, from the same _worker_split the computation uses) and configuration (MAX_MEMORY and the rest). A run_hessians batch is read only when all of it is stored; any miss computes the whole batch. A failed SCF keeps the pending rebuild of the held mean field. The run log says when a backend is not cached (ORCA, psi4). The README and module say the file check guards against accidents, not deliberate rewrites.
- Why: the verifier showed a cache filled at 2 threads served at 1 thread (water exports differed; Hessian by up to 1.25e-12); a batch's misses alone run on other worker threads. Measured here: on one thread pyscf repeats itself bit for bit; on two, three uncached repeats differed (sequential and one-worker batches). So bit for bit holds on one thread, the README's advice for parallel runs; on more a hit is one run's answer among those that already differ, and a result from another thread count is never read. End to end (t233/e2e3): filled at 2 threads, read at 1: all computed, exports identical to uncached at 1; its repeat read 7 of 7 in 5 s.
- Alternatives considered: compute a partial batch's misses on the full batch's thread split (needs a new backend argument; partial batches do not arise in a repeated run); sign entries with a key (a secret to manage; the folder's trust is the config's); key on the hostname (cloud sessions change it every time).
- Source: measured (verifier finding, within D-473's auto-picked task)
- Revisit if: pyscf becomes deterministic on several threads (then multi-thread hits could be claimed exact), or a run is seen near MAX_MEMORY (block sizes then follow free memory; not keyed).

### D-476 · Q-328: cache the correction level's minimum search too (2026-12-29)
- Decision: under the same opt-in output.cache_dir, the cache wrapper also keeps a backend's own minimum search (optimise): key = the start geometry, the search's arguments (bound from its signature; any non-JSON argument skips the cache), settings, software, environment and carried state; the file holds the answer, the last_optimise record and what the search printed (its convergence warnings), and a hit restores the state, sets last_optimise and prints the same lines. Then measure quantize run followed by quantize uncertainty on pyridine at HF/6-31G with and without the cache.
- Why: Q-328's recommended option. After T-233 an uncertainty run after a run still repeats the held corrections' minimum search (a series of gradients); the rest is read.
- Alternatives considered: leave it (the remaining cost on rings); recompute the warnings from the record (duplicates pyscf's text in the generic cache).
- Source: auto-picked, no answer in 15 min (deadline 10:53 UTC)
- Revisit if: a search's result is not JSON, or a backend's search depends on state the cache does not see.

### D-477 · T-234 outcome: the held corrections' minimum search is cached (2026-12-29)
- Decision: shipped D-476 as designed (e9800c5, 2ec2d00, 9ce0d63). A hit restores the backend's state, sets last_optimise (stored as ordered [key, value] pairs, since the header is written with sorted keys) and prints what the search printed; an argument or record that JSON would change (a numpy value, a tuple) leaves the search uncached; the wrapper offers optimise only when the backend has one; the run log names minimum searches.
- Why: measured. Water (B3LYP, HF, MP2 at sto-3g, and a search stopped after 2 steps): the search, the Hessian and gradient after it, the record, the printed lines and the end state equal an uncached backend bit for bit on the run that stores and on the run that reads. Pyridine HF/6-31G (8 isotopologues, BALANCED, one thread): quantize run uncached 2789 s, cached and storing 2765 s, cached and reading 10 s, all 11 exports byte-identical; quantize uncertainty after the run 2932 s uncached, 123 s cached, every output file identical but for timings, timestamps and paths. Cache 12 MB. Mutation pass: 14 mutants, all killed after three tests were added (D-477 survivors: a tuple argument, a tuple in the record, the environment left out of the search's key).
- Side finding (not this change's): both bootstrap refits were refused on both runs (0.4 and 0.597 posterior widths from their own optimum, limit 0.0756), so pyridine's uncertainty run gives no bootstrap interval: backlog B15.
- Alternatives considered: as D-476.
- Source: recommended and auto-picked (D-476); outcome measured
- Revisit if: a backend's search reads state the cache does not see, or ORCA/psi4 gain a search worth caching.

### D-478 · Q-329: diagnose B15, pyridine's bootstrap refits stopping short (2026-12-29)
- Decision: T-235 measures why pyridine HF/6-31G's error-model bootstrap refits end 0.4-0.6 posterior widths from their own optimum after the polish passes (how each loop ended, trust radius, step directions, polish passes, Gauss-Newton vs exact distance), how often it happens with more samples, and whether one or two other rings do the same. Measure only; no default or code change without the user.
- Why: Q-329's recommended option. The uncertainty interval is one of the engine's two goals and rings give none; with output.cache_dir an uncertainty run costs ~2 min instead of 49.
- Alternatives considered: caching by default (a default change, the user's call); done for now.
- Source: auto-picked, no answer in 15 min (deadline 13:20 UTC)
- Revisit if: the cause is the T-61 one (plateau stop with the step along the softest direction), already proposed in Q-92: then the proposal is the user's to decide.

### D-479 · T-235 finding: a stated point group plus a species that breaks it stops fits short of their optimum (2026-12-29)
- Decision: recorded as a confirmed defect; the fix is gated on the user (N4). No engine change yet.
- Why: measured (t235/drive.py, pyridine HF/6-31G from its cache; water HF/cc-pVDZ). The joint step (MolecularOptimizer.run) is solved over every internal direction, then the trial geometry is symmetrised (internal mode) or the step projected (Cartesian), so its fixed point is where the projected full step vanishes, not where the gradient in the symmetric subspace does; the two differ whenever a species breaks the stated group (pyridine's [2-13C], [3-13C], [2-2H], [3-2H]; water's HDO), since those species' data couple symmetric and asymmetric directions. Evidence: pyridine 16 of 16 bootstrap refits refused (0.19-0.89 widths), every polish pass a plateau stop at 11 iterations; the leftover gradient is spectral; the posterior's own Newton step (5-15 mA) lowers the objective and leaves 0.003-0.018 widths, so the gate is right; the projected full-space step is ~0 where the constrained one is 0.3-0.9. Water C2v: 0 of 16 refused without HDO, 10 of 16 with it. Main fits carry the bias too, smaller: pyridine 0.027 widths, water+HDO 0.058.
- Fix candidates (measured as prototypes only): (a) solve the step inside the symmetric subspace (the root cause; moves every stated-symmetry fit that has a symmetry-breaking species to its optimum, so main answers move: the user's call); (b) bootstrap only: polish each refit with constrained Newton steps on its posterior model (pyridine 32 of 32 usable, bootstrap/analytic width ratio median 0.95, 0.84-1.30 at 32 samples; water+HDO 128 of 128, ratios 1.106 / 0.952 against 1.105 / 0.950 for the same water without HDO, where the polish never fires).
- Alternatives considered: widen the gate (would accept refits that are 0.2-0.9 widths from their optimum: no); more polish passes (each pass reproduces the same fixed point: distances unchanged over 3 passes).
- Source: measured; fix pending the user
- Revisit if: a molecule shows refusals with no symmetry-breaking species.

### D-480 · Q-330: build fix (a) as an opt-in: solve the joint step in the stated group's symmetric subspace (2026-12-29)
- Decision: T-236 adds an opt-in setting (default off, so no answer changes without it) under which the joint step is solved inside the symmetric subspace of the stated or detected point group, instead of over every direction and then symmetrised; verify on pyridine, furan, pyrimidine (HF/6-31G) and water+HDO: bootstrap refits usable, widths against the analytic ones, main-fit shifts against the T-235 polish; independent verifier with a mutation pass.
- Why: Q-330's recommended option; D-479's root cause. Opt-in keeps every default answer unchanged until the user decides.
- Alternatives considered: (b) bootstrap-only polish; turning (a) on by default (changes answers: the user's call); done for now.
- Source: auto-picked, no answer in 15 min (deadline 14:32 UTC)
- Revisit if: the restricted step changes the objective (the quantum weight calibration must stay the unrestricted one), or a split-objective run needs the same.
- Outcome (T-236, 2026-12-29): shipped off by default (c37cb99, tests 5c79db5, README dd4be31). On, HF/6-31G: pyridine, furan, pyrimidine keep 32 of 32 refits (0 before), each within 7e-6 widths of its optimum, sd/analytic median 0.949 / 0.955 / 0.902, main bonds move up to 0.22 / 0.61 / 0.66 mA; water+HDO HF/cc-pVDZ 32 of 32 (6 of 16 before), O-H +0.025 mA. Default results bit-identical to the parent (verifier, 13 fits + bootstrap). Full suite 3029 passed, 10 skipped. Turning it on by default stays the user's call (it moves answers, and the benchmark rows carry the bias too: symmetry auto).

### D-481 · Q-331: measure symmetric_subspace_step on the T-231 held-out set; decision rule written first (2026-12-29)
- Decision: T-237 runs the T-231 harness (t165/qeng17.py = qeng16 + QSYMSTEP=1, mode meas, B3LYP, the T-231 caches) at engine 579772b in two arms: A2 the default (control: must reproduce T-231's arm A to 1e-6 mA, else no verdict) and S with the setting on. Planar-Cs molecules (acrolein, oxazole, triazole_124, thiazole, formic acid, vinyl fluoride, hydrazoic acid) cannot have a group-breaking species, so S differs only by rounding there; the cheap ones are run as spot checks, the rest take A2's numbers marked "inferred". Rule (t237/score.py, written before results): bar 0.005 mA; dS = held-out-ten mean(S) - mean(A2), dSall over 19; B better if dS <= -bar, dSall <= 0.002 and z rms in [0.6, 1.2] with |z|>3 no more than A2; T trade if the accuracy clauses hold and z fails; N if both |d| < bar; W if either d >= bar. Under any verdict the default stays unchanged: turning it on is the user's call.
- Why: Q-331's recommended option; the benchmark fits use symmetry auto, so they carry the D-479 stop-short; the user's default decision needs the accuracy effect.
- Alternatives considered: the refusal message (option 2); turning it on by default (option 3, never auto-picked); done for now.
- Source: auto-picked, no answer in 15 min (deadline 15:23 UTC)
- Revisit if: the control fails (the engine default moved since 66bfb74), or a planar-Cs spot check moves by more than 1e-4 mA.
- Amended 15:33 UTC, before any S result: runs do not repeat bit for bit across engine commits (water's A2 differs from A by 8e-11 mA after iteration 2's round-off, so every later quantum call misses the exact-coordinate cache; T-231's own same-engine control differed by 8.9e-10), so an A2 arm costs a full recompute (~13 h for all). The control is water (done: 8e-11 mA) and aziridine (running); S is compared with R = A2 where run, else T-231's A. Acrolein's S is not run (planar Cs, inferred with oxazole, triazole_124, thiazole); the spot checks are formic acid and vinyl fluoride; hydrazoic acid, benzene and maleic anhydride run last.
- Amended 17:08 UTC, before any counting S result: aziridine's A2 differs from A by 5.4e-5 mA, over the 1e-6 limit. The first difference in the logs is the harmonic corrections of the two group-breaking species (CDc, CDt; 2.5e-3 MHz of 222), computed from the Hessian before the optimiser takes a step, and the default code path is unchanged from 66bfb74 to 579772b (T-232..T-234 caches are opt-in; T-236 is off by default). So this is the quantum noise floor (the SCF guess path differs once the harness cache misses), not a moved default. The 1e-6 limit assumed a bit repeat, which 15:33 already showed false; the control limit is now BAR/10 = 5e-4 mA (score_v1.py keeps the old script). A planar-Cs spot check above 1e-4 mA is diagnosed the same way (first log difference before or after the optimiser starts).
- Amended 18:44 UTC, before any out-of-sample S result: the out-of-sample three (hydrazoic acid, benzene, maleic anhydride) are not run, to free the CPUs for T-238's rebuild (D-484); the verdict uses the held-out ten and all 19 as written.

### D-482 · Q-332: a short literature novelty check before any paper proposal (2026-12-29)
- Decision: check whether a joint fit of isotopologue rotational constants with a quantum energy surface (gradient and Hessian) as the prior is already published, beyond mixed estimation (Demaison, Vogt) and semi-experimental structures; a few web searches and a one-page summary, no subagent fan-out. T-237 keeps running.
- Why: the user asked whether a research paper is feasible; novelty is the first thing a paper needs and the one gap not checked yet.
- Alternatives considered: draft a one-page proposal (option 2); neither (option 3).
- Source: auto-picked, no answer in 15 min (deadline 18:03 UTC)
- Revisit if: the user wants the proposal drafted first, or the check finds the method already published.
- Outcome 18:04 UTC: seven searches (abstracts only). Closest work: mixed estimation and SARACEN (theory as parameter restraints with set weights) and Ryde's quantum refinement in crystallography (QM energy in the refinement target). No search found the energy surface used as the prior in a rotational-constant fit; that is the likely novel claim, to be framed against mixed estimation (a quadratic energy prior acts like a Hessian-correlated predicate set). Summary: scratchpad/paper/novelty_check.md. Not a full review.

### D-483 · Q-333: draft a one-page paper proposal, no new runs (2026-12-29)
- Decision: draft scratchpad/paper/proposal.md: working title (quantum refinement for rotational spectroscopy), the claim, the method in one paragraph, evidence from the README tables and T-231, seven gaps ranked, a plan, journals, risks.
- Why: the user asked whether a paper is feasible; D-482 found the likely novel claim; a proposal shows what a paper needs.
- Alternatives considered: a deeper literature review with subagents (option 2); done with the paper thread (option 3).
- Source: auto-picked, no answer in 15 min (deadline 18:20 UTC)
- Revisit if: the user wants a different framing or venue, or wants the gaps started.
- Outcome 18:21 UTC: drafted. Top gaps: one frozen version and one rebuild of every table (about 1-2 days of computing), a fair mixed-estimation baseline, and the ablation of the energy-surface prior against the same information as predicates.

### D-484 · Do the five paper gaps now, then report simply (2026-12-29)
- Decision: the user's instruction after the paper-feasibility answer: (1) a full novelty review; (2) one frozen code version and one clean rerun of every table; (3) a broader test set (a flexible or larger molecule); (4) accuracy against cost with timings; (5) honest limits (offsets calibrated; MP2 targets need no calibration). Then a /simple report. Built as T-238: scripts/paper_benchmark.py (theory, hybrid with theory+offsets / ME legs, hybrid_mp2 with MP2-alone / ME legs; commit, versions, threads, wall and CPU seconds per run; no caches) and scripts/paper_cost_ladder.py (timed CCSD(T)(fc)/cc-pVTZ minima on small molecules). ME fits the hybrid run's own corrected constants (its best start's spectral snapshot), predicate widths as scripts/mixed_estimation_baseline.
- Why: stated by the user ("Do all of these right now then report /simple once done"); it supersedes Q-334.
- Alternatives considered: reuse T-231's B3LYP hybrid numbers (the default path is unchanged since 66bfb74, noise floor 5e-5 mA) instead of rerunning; not taken, the user asked for one clean rerun at one commit.
- Source: stated by user
- Revisit if: the rebuild's cost runs far past two days, or the verifier finds the ME baseline unfair.

### D-485 · T-238: dimethyl ether joins the held-out set; hexatriene waits on the bar (2026-12-29)
- Decision: add dimethyl ether (C2v, 9 atoms, two methyl rotors; the held-out set's first molecule with internal rotors, first sp3 C-O and methyl C-H) as a validation entry: Vogt et al. 2014 MP2-corrected r_e^SE via Piccardo et al. 2015 Table 4, 0.2 mA read at 1-sigma (level unstated, as aziridine), 17 of 17 species scored. Its B corrections reach 1.52% (the source's own correction column gives the same), so the rigid-constants test allows 1.6% for it alone; a new test checks the 1.6% line is needed and not used up, the dihedrals, and that a misplaced methyl D misses by over 5%. cis-1,3,5-hexatriene (14 atoms) is transcribed and checked (scratchpad paper/newmol) but not added: its 0.87 mA (central C=C, level unstated) fails the 0.5 mA bar at 1-sigma, as pyridazine did (D-462); whether to score it beside the set is the user's call (Q-335).
- Why: the user asked for a flexible or larger case (D-484); dimethyl ether passes every check; hexatriene follows D-462.
- Alternatives considered: fluorocyclohexane and proline (publisher pages blocked; an archive fetch was refused by the session's permission check and not retried); propane (open access, two rotors) not built; SE100's larger molecules (hydrogens fixed to computed values).
- Source: assumption, unconfirmed (within D-484's request)
- Revisit if: the primary (Vogt 2014) states 2-sigma, or Niide & Hayashi's constants turn out to be torsional-substate specific in a way that biases B0.

### D-486 · T-237 paused for T-238's rebuild (2026-12-29)
- Decision: T-237's lanes died in a machine restart at about 18:29 UTC (my 18:44 check read the log, not the processes, and wrongly recorded them as running). Rather than relaunch, T-237 is paused (B15) and the four CPUs go to the rebuild the user asked for; it resumes after, from wt237 and t237/lane.sh unchanged.
- Why: the user's explicit request (D-484) comes before an auto-picked measurement (D-481); both need the CPUs for about a day.
- Alternatives considered: relaunch T-237 on two lanes beside the rebuild (both slower; T-237's pyridine S alone is 3 h+).
- Source: assumption, unconfirmed
- Revisit if: the user wants T-237's verdict first.

### D-487 · Q-335: cis-hexatriene left out (2026-12-29)
- Decision: option 1. Hexatriene stays out of the set and the rebuild; dimethyl ether is the new flexible case; the transcription is kept in docs/paper/candidates/ and the reason in docs/paper/test_set.md.
- Why: its 0.87 mA reference fails the 0.5 mA bar at 1-sigma, as pyridazine did (D-462); scoring it with a looser bar is the user's call.
- Alternatives considered: score it beside the set (never auto-picked); add propane.
- Source: auto-picked, no answer in 15 min
- Revisit if: the user wants a larger case, or the 2013 primary states 2-sigma.

### D-488 · Q-308b: delete /t215v and /probes_colarge.log (2026-12-29)
- Decision: the user said yes. The removal was refused by the harness's built-in safety check (a top-level directory needs a person's approval at the prompt); not worked around. Left for the user: `rm -r /t215v /probes_colarge.log`.
- Why: stated by the user ("Sure delete those").
- Alternatives considered: none (the check is not to be bypassed).
- Source: stated by user
- Revisit if: -

### D-489 · T-238: the rebuild's frozen commit and run settings (2026-12-29)
- Decision: every paper table comes from commit 25f3e23, run from worktree wt238, one thread per job, four jobs at a time, no caches, each run in its own directory; 28 molecules x 2 levels x 3 arms plus the CCSD(T)(fc)/cc-pVTZ minimum of nine small molecules. Mixed estimation is reported two ways: per-constant sigmas (as published) and with the hybrid's own correlated data term (so hybrid against it isolates the prior).
- Why: D-484 (one frozen version, one clean rerun); the verifier's two rounds (D-484 revisit condition: the ME baseline's fairness) found the per-constant ME weighted differently from the hybrid.
- Alternatives considered: two threads per job (faster wall, less clean CPU accounting); reusing T-231's runs.
- Source: assumption, unconfirmed (within D-484)
- Revisit if: a defect is found in the frozen scripts (rerun the affected arm), or the run outlasts two days.

### D-490 · Q-336: all the prep work while the rebuild runs (2026-12-29)
- Decision: both options: draft the paper (outline, introduction, results plan, limits, statements; methods from the code by a helper) and build the fixed-quadratic ablation (B16). Later in the turn: the draft goes into Google Docs.
- Why: the user's words ("Do all the possible work possible while we wait"; "Use the Google Docs connector for the draft paper").
- Alternatives considered: waiting.
- Source: stated by user
- Revisit if: -

### D-491 · The ablation's fixed quadratic: what it is and where it is switched (2026-12-29)
- Decision: `prior_surface: harmonic` (opt-in; default "real" changes nothing) replaces every energy, gradient and Hessian the FIT reads with the tilted surface's quadratic expansion at the tilted minimum (one real Hessian there; the untilted case uses the held minimum and its Hessian), evaluated in that minimum's Eckart frame (mass-weighted Kabsch; the smallest rotation for a linear reference), derivatives of the placement by central differences. The corrections stay held on the real surface; the optimizer's _real_backend() unwraps the bowl and _real_surface_hessian refuses under it, so a second setting cannot change silently. Ablation runs happen after the rebuild at the new commit into their own folder, with reruns of the default as controls that must match the frozen runs.
- Why: the clean question is the real surface against its harmonic expansion with the same centre, data, corrections and tilt. Centring at the real minimum instead would also move the prior's centre (the tilt's anharmonic part), a second change; a Cartesian bowl without the Eckart placement penalises rotation (the old 1c74dad bowl also changed ozone's width, D-192).
- Alternatives considered: a bowl in internal coordinates (needs second derivatives of the engine's internals; differs at third order only); turning quantum updates off by config (expands about each start, including the nudged ones).
- Source: assumption, unconfirmed (within D-484 and D-490)
- Revisit if: the controls do not reproduce the frozen runs, or a reviewer asks for the internal-coordinate bowl.

### D-492 · The class offsets are measured against non-equilibrium structures (2026-12-29)
- Decision: report it as a limit of the paper now; leave the shipped offsets table alone. Changing it is a default change and needs a rerun of the hybrid arm: the user's call.
- Why: bond_offsets.measure_offsets uses each molecule's primary geometry, r_s or effective for eight of the nine calibration molecules. Recomputed from the cached theory minima against r_e only (molecules without one dropped; the primary column reproduces the shipped table exactly), the offsets move, B3LYP: C-C +1.8, C-H +1.3, C-F -2.1, C-Cl -2.6, C-N -0.6, O-O -0.5 mA; HF: C-N +14.4, C-F +2.8, C-Cl -2.6, others about 1 or less. The shifts mix the change of reference with the change of pool. C-O (9 of the 19 held-out molecules) and H-N have no r_e member.
- Alternatives considered: rebuild against r_e where it exists; find r_e structures for the five molecules without one (B5).
- Source: assumption, unconfirmed (reporting only)
- Revisit if: the user wants the table rebuilt.

### D-493 · Refit the class offsets on equilibrium references only: the pool rule, fixed before any score (2026-12-29)
- Decision: rebuild both level tables from a pool set by this rule and nothing else:
  1. A bond counts only against an r_e or r_e^SE length whose own printed uncertainty is 0.5 mA or less (the existing bar, D-35, now read per bond).
  2. In: the pool's existing r_e members (vinyl fluoride, chlorofluoromethane, water and ozone through their r_e geometry; the nine calibration-only entries as they are), plus EVERY neutral closed-shell molecule of Piccardo et al., J. Phys. Chem. A 119, 2058 (2015), Table 1 (CCSD(T) column) and Table 4 (literature column), all its bonds that pass (1).
  3. Out: any held-out molecule and its other conformers (cis-acrolein, cis-formic acid); molecules with only r_s / effective references (acetyl fluoride, fluoroacetylene, fluoroethane, formyl fluoride, isocyanic acid).
  4. Unchanged: element-pair classes, the class mean over named bonds, the conformer check (0.10 A).
- Adoption: the new table becomes the default only if the held-out molecules' mean target error (theory minus offset, against r_e) is not worse at either level; otherwise the choice goes back to the user. The bond-order rule (page item 23) stays the user's and is not used here.
- Known beforehand and disclosed: D-232 found that adding five of these molecules' C-C bonds under element-pair classes made twelve held-out molecules slightly worse (HF 3.54 -> 3.86, B3LYP 1.870 -> 1.898 mA), and D-43 kept a second C-Cl reference out after seeing scores. Taking everything that qualifies removes both choices.
- Why: D-492; a reviewer would object to equilibrium offsets measured on r_s structures.
- Alternatives considered: only swap and drop (leaves C-O and H-N empty and C-C on one C=C bond); refill only the two empty classes.
- Source: stated by user (2026-12-29, "maybe refit the bond offsets", after I asked twice); the rule is my design, unconfirmed.
- Revisit if: the adoption test fails, or the user wants bond-order classes.

### D-494 · Partial isotopologue sets join the paper's benchmark (design fixed before any run, 2026-12-29)
- Decision: besides the full data, every held-out molecule is fitted at both levels to two smaller sets:
  - natural: the parent and every species with exactly one substituted heavy atom and no deuterium (what a lab can measure without making enriched samples); 3 to 7 species;
  - parent: the parent alone, 3 constants.
  Same arms (offsets and MP2 targets), same mixed-estimation baselines on the same constants, same settings. No setting is changed for thin data.
- Main number, fixed now: held-out mean bond RMS per level and set, hybrid against mixed estimation with the hybrid's data term and against theory plus targets. Also reported: X-H and heavy-atom bonds apart, z rms, and how many molecules each side wins. Reported whichever way it goes.
- Left out: benzene (no parent constants; all seven of its species are deuterated). Sulfur dioxide's natural set is its full set.
- Cost: the subsets share a molecule's quantum work through the opt-in output.cache_dir, so their CPU times are not reported.
- Why: every table so far uses the full sets (up to 44 species), where the data nearly fix the structure and the prior matters least; the paper's claim is about scarce data. The only earlier evidence is five molecules at an old commit (README, "When the data cannot pin the structure down").
- Alternatives considered: random subsets (no lab has them); parent only.
- Source: stated by user (2026-12-29, "should we compute that as well"); the two sets are my choice, unconfirmed.
- Revisit if: the user wants another subset, or the cost is too high.
- Clarified before any run (22:05 UTC): "theory plus targets" for the MP2 arm is the MP2 target lengths themselves (targets_mp2), because a run that reads the MP2 minimum from the shared cache has no search to score. Win counts are given against both baselines.

### D-495 · Two C-S references enter the offsets pool on a different reading of the 0.5 mA rule; kept and disclosed (2026-12-29)
- Finding (independent verifier): thiadiazole_124 and isothiocyanic_acid are printed at 0.6 and 0.7 mA as 95% half-widths and pass after division by 1.96; the Piccardo values are used as printed, undivided. Dividing them too would admit about 24 more bonds, mostly ring C-N and C-C.
- Decision: no change. D-493 took the nine calibration-only entries as they are and fixed the reading of the new source as printed, before any score. Changing either now, with scores about to be read, would be a choice made late. It touches only the C-S class. State it in the paper's limits.
- Source: recommended, not yet confirmed by the user.
- Revisit if: the uncertainty convention of the 2015 paper is confirmed as 95%, or a reviewer asks.

### D-496 · Why the hybrid lost to mixed estimation on formaldehyde with thin data; no change, prediction recorded before the runs (2026-12-29)
- Observed (HF, smoke runs, dirty tree): parent alone, hybrid 1.97 mA against 0.27 for mixed estimation (offsets, same data term); natural set 1.64 against 0.28. The hybrid leaves C-H 2.4 mA short and moves H-C-O by 0.22 deg; mixed estimation moves the angle by 0.004.
- Mechanism: three constants (two independent) cannot fix two lengths and an angle, so the prior's shape splits the misfit. The HF surface lets the angle move 0.112 deg per mA of C=O; mixed estimation allows 0.075, and less in effect here because it states two linked angles (H-C-O and H-C-H). With the same centres and noise-free data the quantum shape alone gives C-H -3.6 mA and the looser single-angle version of mixed estimation -2.4.
- Is the quantum shape wrong? Not on the evidence: on the 23 offset references (none held out), theory's angle errors per mA of offset-corrected bond error are 0.204 deg (rms) / 0.111 (medians) at HF and 0.175 / 0.176 at B3LYP (74 bonds, 205 angles, 23 molecules, both; redone after the bent-ring and twisted-CH2 fixes, D-497; the first figures were 0.221 / 0.111 and 0.211 / 0.188). Formaldehyde's HF angles are off by only 0.15 deg, unusually good, which rewards a tight angle.
- Decision: no engine change. Prediction, written before any thin-data run: over the 18 molecules the hybrid's mean thin-data bond error is not worse than mixed estimation's. The runs decide; report either way.
- Limits of the check: the quantum ratio was computed for formaldehyde only; reference angles carry their own errors; unlike-for-like classes are pooled.
- Source: my analysis (scratch: shape/formaldehyde.py, shape/ratio.py), unconfirmed by the user.
- Revisit if: the thin-data runs go against the prediction; then the prior's shape for angles is the first thing to examine.

### D-497 · The refitted offsets are the default, and the paper's rebuild restarts from one new commit (2026-12-29)
- Result of D-493's test: mean held-out bond-target error (theory minus offset against r_e^SE, 19 molecules, no fit) HF 17.35 -> 14.42 mA (change -2.92, standard error 0.98), B3LYP 4.94 -> 4.41 (-0.53, 0.22); better on 13 of 19 at each. Not worse at either level, so the new table is the default, by the rule and as the user was told.
- Worse: at HF acrolein, formaldehyde, formic acid, ketene; at B3LYP thiazole, formic acid, ketene, maleic anhydride. At HF formic acid loses most (+2.81 mA), then ketene (+2.61) and formaldehyde (+2.38); at B3LYP ketene (+1.6). SO2 is unchanged at both levels (no O-S class), so 13 better means 5 worse and 1 unchanged. Independently recomputed (N17). C=O and C-O share a class, as do C-N of every order.
- A fault fixed after the scores were first read: the builder left ring H atoms free to leave the plane (one printed angle each), so pyrrole's reference stood 0.3 A out of plane and the conformer check dropped it. Bond lengths were right. With pyrrole out: HF 14.58, B3LYP 4.39; with it in: 14.42, 4.41. Passes either way; the rule always admitted pyrrole.
- The independent check (N17) found the same kind of fault in oxirane (CH2 groups twisted; angles only) and cyclobutene (0.0005 A). The builder now keeps the start's whole point group, and a test pins every reference's. No offset, count or score changed.
- The theory minima of pyrrole, pyrazole and imidazole were found from the bent starting shapes; they converged to flat minima (thickness under 3e-4 A) and were not rerun.
- Rebuild: restarted in full from the new commit instead of mixing it with 25f3e23 (18 of 177 results done; about 6 CPU hours lost). All of the paper's tables, the ablation and the thin-data runs then share one commit. The 18 old results are kept (t238/out_25f3e23): theory and MP2-target runs of the same molecules must repeat bit for bit.
- Use of the held-out set: the offsets never saw it, but this one yes-or-no choice did, so the held-out rows with class offsets are not perfectly blind. Disclosed in the paper's limits; the MP2-target rows are unaffected.
- Benchmark groups: the five molecules with no equilibrium reference left the pool; they are reported as their own group, not as calibration.
- Source: rule recorded in D-493 and told to the user before the result; the restart is my choice, unconfirmed.
- Revisit if: the rebuilt hybrid is worse with the new table than the dimethyl ether and water runs with the old one suggest.

### D-498 · The paper's review loop and its stopping rule, fixed before the first round (2026-12-29)
- Decision: each round: I write or revise; a fresh swarm of reviewers (no memory of earlier rounds, each with one lens: spectroscopy, statistics, quantum chemistry, numbers against the repository, novelty against the literature, clarity, and a hostile editor) reads the paper; findings are checked against the evidence before anything changes; confirmed ones are fixed. Findings are major (would change a claim, a number or a decision to publish) or minor.
- Stop: two rounds in a row with no confirmed new major finding, or 6 rounds in a phase; then report what is still open. This is a point where fresh readers stop finding major faults, not a proof of a best possible paper.
- Two phases: A now, on everything that does not need the tables; B when the frozen tables, the ablation and the thin-data runs are in, since the results decide the claims.
- Never in a round: changing a number or a rule to look better, dropping an unfavourable result, or writing results before the runs. A finding that calls for a change of method goes to the user.
- Source: the loop was asked for by the user ("run a loop on the paper with a write then a swarm of agent reviewers ... until a global minima is achieved"); lenses, stopping rule and phases are mine.
- Revisit if: reviewers keep returning the same dispute (then it is the user's or an expert's call).

### D-499 · The paper's main comparison and what counts as a win, fixed before the frozen results are in (2026-12-29)
- Seen when this was written: both levels of water, formaldehyde and dimethyl ether, and development-era tables of other molecules. Not seen: the other 16 held-out molecules at any frozen commit, any thin-data table, the ablation.
- Main comparison: the hybrid against mixed estimation with the hybrid's own data term (me_w), same bond targets, over every held-out molecule valid at that level. Class offsets are the main arm (the engine's default); MP2 targets are the second arm. Both levels, always reported together.
- Measure: the mean over molecules of the paired difference in bond RMS (mA), with a 95% interval: at each end the wider of the paired t interval and a paired bootstrap over molecules (20,000 resamples, fixed seed); first written as the bootstrap alone, widened the same evening, still before any result, because it undercovers at n = 18. Beside it, the geometric mean of the ratio with its interval, and the count of molecules where each is better.
- Words allowed: "more accurate" at a level only if the interval of the mean difference lies wholly below zero; "less accurate" if wholly above; otherwise "not distinguishable on this set", whatever the means say. A result that hangs on one molecule is said to (the difference is repeated with the most influential molecule left out).
- The same rule for the thin-data sets, for the ablation, and for hybrid against classic mixed estimation (me, me_raw).
- Four intervals (two levels, two arms) are not corrected for multiplicity; the paper says so.
- Source: mine, before the results; unconfirmed by the user.
- Revisit if: fewer than 12 held-out molecules are valid at a level.

### D-500 · The prior's shape checked against theory's real errors, before any held-out score (2026-12-29)
- Finding: with alpha set from sigma_x, the energy prior's own sd for valence angles is 0.95 deg rms at B3LYP (19 molecules, 154 angles) and 2.71 at HF (18, 131), i.e. 0.136 and 0.135 deg per mA of sigma_x; bonds 4.3-9.0 and 12.6-26.7 mA. Theory's errors on the 23 offset references are 0.175 and 0.204 deg per mA (rms; medians 0.176 / 0.111); mixed estimation's rule is 0.075. The surface's shape is therefore about right, and its scale 2-3 times too wide after the offsets (rms bond error 2.8 / 7.2 mA against sigma_x 7 / 20).
- The mixed-estimation baseline's absolute angle widths (0.525 / 1.5 deg) equal the measured angle errors (0.49 / 1.48), so the baseline is fair.
- As a temperature, 1/alpha is about 22 K at B3LYP and 200 K at HF (medians).
- Method: stored Hessians only (scratch shape/widths2.py; each accepted only if it annihilates the molecule's rotations). No reference structure of a held-out molecule was read. The paper marks these values for a rerun with a released script on the reference pool itself, after the rebuild (needs Hessians at both levels for 23 molecules).
- No engine change; sigma_x stays (B1 is the user's).
- Source: my analysis, unconfirmed by the user
- Revisit if: the rerun on the pool disagrees.

### D-501 · Review round 1: what was confirmed and what happens to it (2026-12-29)
- Seven fresh reviewers (spectroscopy, statistics, quantum chemistry, numbers, novelty, clarity, editor): 41 major and 28 minor findings, many the same. Checked by me before acting (scratch r1check/); distinct confirmed majors:
  1. The 0.1% floor, independent per constant, blurs the differences between isotopologues: the constants alone fix a held-out bond to a median 15.4 mA (87 bonds, own calculation; 0.15 mA at a 0.001% floor). "0.7 mA" and "nearly fix" were wrong. Text rewritten; floor scan added (D-502). The floor itself stays; the other placement tried (D-297) scored far better on the 13 then held out and was dropped for dishonest widths elsewhere (D-299), so its present form does not flatter the held-out set.
  2. The hybrid and me_w differ in more than the prior's shape: angle centres (tilted against theory minimum) and, for n equivalent bonds, a prior about sqrt(n) tighter than sigma_x in the symmetric directions the fit can use (own check at HF: water O-H 14.4, H2CO C-H 15.8 mA against 20). Text corrected; a matched baseline added (D-502). Changing Eq. (5) is a method change: the user's call.
  3. The default step stops short of the optimum when a species breaks the symmetry (D-479; 12 of the 19 held-out molecules). The paper said it did not. Turning the opt-in on for the paper's runs is the user's call (asked as Q-341).
  4. The held-out history was wrong: maleic anhydride (2 Dec) and benzene (4 Dec) were in the set when the class offsets (17 Dec) and correlated weights (18 Dec) became defaults; furan, cyclopropanone, 1,2,4-triazole and oxazole came on 24 Dec, hydrazoic acid on 25 Dec, dimethyl ether on 29 Dec. The offsets refit was adopted on all 19 (D-497). Text gets the dates.
  5. sigma_x: the numbers never moved, but D-170 changed what they mean after a look at six held-out molecules, and a narrower width was tried and dropped partly on held-out scores (D-318). Text says so.
  6. "Fixed before the results existed": D-499 itself lists what had been seen. Text quotes it.
  7. The class-offset targets come from a least-squares geometry that also holds the theory angles (0.02 A per degree), so in strained rings they miss "theory minus offset" (reviewer: up to 20 mA in HF thiophene and thiazole). Text describes it; targets listed per bond in the SI from the side files.
  8. Sulfur dioxide has no tilt in the class-offset arm, so at most 18 molecules enter the comparisons and 17 the reduced ones.
  9. The tilt is a known device: Fogarasi, Zhou, Taylor, Pulay 1992 ("empirical correction by offset forces"); used in a joint crystal-energy fit by Sigfridsson and Ryde 2002. Element-pair-corrected DFT bonds are used as predicates by Ceselin et al. 2021. The novelty claim narrows to the inverse-Hessian covariance (and the surface) as the prior of a rotational-constant fit.
  10. No plain fit without a prior, and no mixed estimation as practised (MP2 angles, few-mA widths): both added (D-502).
  11. fc-CCSD(T)/cc-pVTZ is a cost marker, not an accuracy one. Text.
  12. AI-use statement: AIP and ACS ask for model, version, purpose and parts. The user's to complete.
- Not accepted as stated: a double-hybrid level, a new application molecule, corrections at the tilted minimum: new work outside this version, listed as limits.
- Source: reviewers' findings, my checks.

### D-502 · Analyses added after review round 1, fixed before their results (2026-12-29, 23:4x UTC)
- Seen when this was written: at the old commits, water, formaldehyde and dimethyl ether (HF; B3LYP theory). No result of commit 6531649 has been read. No reduced-data table exists.
- All of them are least-squares fits to what the runs save (the *_inputs.npz files); none reruns quantum work, none replaces D-499's main comparison, and the paper calls them "added after review".
- (a) Matched diagonal prior: predicates on every distinct bond and valence angle, centred on the tilted minimum, widths proportional to the surface's own marginal widths, with one factor for bonds and one for angles so that the prior's rms bond and rms angle sd over the symmetric directions equal the surface's. The hybrid against this isolates the correlations. Same words and interval rule as D-499.
- (b) No prior: the same constants and covariance alone, over the symmetric directions; with it the data-only sd of each bond.
- (c) Mixed estimation as practised: MP2/cc-pVTZ bonds and angles, 3 mA and 0.3 deg, the same covariance. Second arm only.
- (d) Floor scan: 0.1, 0.03 and 0.01%, for the hybrid (its surface taken as quadratic about its answer), me_w's prior, (a) and (b). Descriptive: no floor is chosen from it.
- (e) Share of the structure that comes from the data: tr[(F + aH)^-1 F] over the symmetric directions, F the constants' information; full and reduced sets.
- (f) The other reading of Eq. (5): the width applied to each distinct bond over the symmetric directions. Descriptive.
- (g) Direct test of the covariance on the reference pool, with no rotational data: for each reference molecule d = reference minus tilted minimum (class offsets from the other molecules, quadratic model) over the symmetric directions; log-likelihood under c H^-1 against (a)'s matched diagonal, one fitted scale c each over all molecules. The surface is "supported" if its log-likelihood is higher and a parametric simulation under the diagonal model gives p < 0.05; "contradicted" if the reverse; else "undecided".
- Reduced data: the single-substitution set joins the full set as a primary comparison (class offsets, both levels). With D-499's MP2 arm on full data that makes six intervals; the paper gives each verdict also at the Bonferroni level (99.17%).
- A tie: if the 95% interval lies within +-0.5 mA the methods are called equivalent to 0.5 mA (the uncertainty limit asked of the references); a wider interval through zero is "not distinguishable", and its half-width is quoted as the difference this set can resolve.
- Clarified before any pool Hessian exists (23:5x UTC): in (g) c is one scale for all molecules on 1/H itself, not on 1/(alpha H); the diagonal prior is matched to 1/H molecule by molecule, so it carries the same relative widths. The tilt is the exact constrained minimum of the quadratic surface with each distinct classed bond at theory minus its class mean over the other molecules. A difference in log-likelihood under 1e-6 is a tie. Script: scripts/paper_prior_shape.py table.
- Source: mine, before the results; unconfirmed by the user.
- Revisit if: the side files cannot reproduce a run's own me_w to 0.01 mA (then none of these are used).

### D-503 · The baseline can leave the point group; the main comparison stays as run (2026-12-29)
- Found while testing the added analyses on two molecules whose results were already known: the benchmark's mixed estimation (me_w) is fitted in free Cartesian coordinates, and its angle predicates let a planar molecule pucker. HF formaldehyde: 28-32 mA out of plane, bond RMS 0.174 mA; held in its point group, 0.386 (hybrid 0.384 as run, 0.397 with the exact step).
- Decision: D-499's main comparison keeps me_w exactly as run. The version held in the point group is reported beside it for every molecule and set, with the out-of-plane distance. The paper says that holding the symmetry made the baseline worse on the one molecule seen when this was decided, so the reader can see which way the choice cuts.
- Why: the held version is the more physical fit, but adopting it now would be a change of rule, after seeing a number, in the hybrid's favour.
- Also added in the same script, with the same standing: me and me_raw held in the point group (classic, classic_theory).
- The check D-502 asks for holds: refitted free from the side files, me_w comes back to 0.00 mA (formaldehyde HF, water HF MP2 arm).
- Source: mine, unconfirmed by the user.
- Revisit if: the two versions give different verdicts; then the paper gives both verdicts with equal prominence.

### D-504 · T-238: analyses added after review round 2, fixed before their results (2026-12-30)
- State of knowledge: at 00:10 UTC on 30 December only acrolein, oxazole (HF) and earlier formaldehyde runs of the paper's version had been seen, hybrid scores only for the first two; no *_controls.json of the pool exists; the prior-shape run has not been made. The main comparison (D-499) and the six primary intervals (D-502) do not change.
- (h) Shared-error weights. The 0.1% floor of Eq. (7) is independent for every constant, so species that differ by one atom act almost as repeats (reviewer's linear estimate, single substitution at 7 mA: 2.24 of 7.9 directions fixed, against 2.05 for the parent repeated). Real correction errors are mostly common to the species of a molecule (Mueller et al. 2019, H2CS, B3LYP against CCSD(T): 0.06-0.10% of each constant, varying by about 0.0002% between species). Second error model, the same for every method: a relative error of 0.1% common to all species, fixed to the parent's principal axes (so that a species whose axes are turned shares the right part), plus the stated uncertainty and an independent 0.01%, added in squares. The numbers are taken once from that paper's one table and are not adjusted. Fits: hybrid_quadratic, same_weights, matched, none; full, single-substitution and parent sets. Secondary; reported beside the primary intervals, and question 4 (what few isotopologues give) is discussed with both.
- (i) Electronic term. The constants corrected with the g tensors computed earlier for all 19 (t174/gb), the same fits, Eq. (7) weights. A sensitivity: the change of each method's error, and of hybrid minus mixed estimation.
- (j) Question 1 gets a direction only if the as-run baseline and the symmetry-held one agree at the level used; otherwise it is undecided and both are given.
- (k) The primary comparisons repeated without the molecules whose own source prints two structures from the same constants, with corrections of two methods, that differ by more than 0.5 mA in a bond. Checked at 00:07 UTC against every entry's second structure: aziridine 1.27 mA, formic acid 1.10, dimethyl ether 1.00, maleic anhydride 0.80, thioformaldehyde 0.66, acrolein 0.60. (Oxazole's second column differs by 0.60 but is the same method at a superseded geometry, so it stays; the other ten with a second structure differ by 0.35 or less, and five print none.)
- (l) What the matched-prior comparison can show (paper_controls.py power) is printed beside it. Question 2 is answered first by the likelihood test on the reference molecules; for the matched comparison "equivalent" is not used where the largest difference the simulation expects lies inside the margin, because it would come out whatever is true.
- (m) Verdict words only for the six primary intervals. Every other comparison is given as a difference with its 95% interval.
- (n) The likelihood test uses the surface the method uses: the minimum of E' with the class offsets taken from the other molecules, and the Hessian of E' there; angle errors are quoted at that point. Also given without the molecule with the largest share. This replaces the linear response of D-502 (g), which has not been run.
- (o) A quadratic built from one Hessian at the uncorrected theory minimum, its minimum moved to the targets by linear response: if it matches the hybrid, the method is mixed estimation with a frequency calculation as covariance, and the paper says so. One Hessian per molecule and level, after the main runs.
- (r) A third covariance in the likelihood test (novelty reviewer): the leftover error as a random force along each bond, H^-1 (sum over bonds of dr dr' + delta I) H^-1 over the symmetric displacements, delta = 1% of the mean eigenvalue of the first term, one scale for all molecules. Reported as its log-likelihood beside the two others, without a verdict word.
- (p) Targets by family of bond (X-H; C-C, C-N, C-O; S and halogens; O-O; and C=O alone) for class offsets and MP2.
- (q) Where a source prints computed corrections of a high level for its species, the full, single-substitution and parent fits repeated with them (hybrid, symmetry-held mixed estimation, matched), stated uncertainty plus an independent 0.001% and a common 0.01%. Which molecules: every held-out one whose open source prints them, decided before any fit. Circular in one respect, to be said: the reference used the same corrections.
- Source: assumption, unconfirmed (my choice after reviewers' findings I could confirm; no engine or default change)
- Revisit if: a side file cannot return the run's own baselines, or the user prefers fewer analyses.

### D-505 · T-238: stricter verdicts and a repaired covariance test, fixed before their results (2026-12-30)
- State of knowledge as in D-504. Two reviewers of round 2 (statistics, editor) estimated independently, with model force fields, that the difference between the hybrid and the matched diagonal prior would be a few hundredths of a milliangstrom even if the inverse Hessian were exactly right, and that the main comparison would lean to the hybrid almost as often if it were wrong. paper_controls.py power repeats this with the real Hessians and constants, without reading a score.
- One verdict per primary comparison, from the interval corrected for six (99.17%); the 95% interval is printed beside it. This is stricter than D-499 and D-502, which used the 95% interval.
- Equivalence: the corrected interval inside +-10% of the baseline's mean error, instead of +-0.5 mA at both levels. Stricter for every baseline error below 5 mA. An interval that excludes zero and lies inside the margin is "more accurate, by less than 10%".
- Otherwise "undecided", with the interval itself; the half-width is not called what the set can resolve.
- The covariance test (D-502 g, D-504 n, r): the prior of each molecule has the lambda of its own Eq. (5), lambda H / c with one c for all; the residual is taken in the distinct bonds and angles themselves (nonlinear), not to first order in Cartesians; a further candidate is the benchmark baseline's own prior (one width per bond, 75 deg/A); each candidate gets an absolute check: with its best c, the whitened residuals along its own eigenvectors should be standard normal, tested by the sum of fourth powers against 2000 simulations (one-sided, large); the outcome is worded "preferred to the diagonal prior", "the diagonal prior preferred" or "undecided", and "neither describes the errors" is added when both fail the absolute check at 5%. Its power with the real Hessians is printed.
- Uncertainties: the band of the group's rms z for a perfectly calibrated posterior, and the value expected from the target errors of Table 1, are computed from the saved inputs before z is read. The widths are called too wide if the group's rms z is below the band, too narrow if above.
- Main baseline: as D-504 (j). The draft no longer says which method holding the symmetry favours.
- Source: assumption, unconfirmed (my choice; every change makes a favourable verdict harder)
- Revisit if: the power calculation with real Hessians contradicts the reviewers' estimate.

### D-506 · T-238: outcome of review round 2 (2026-12-30)
- Seven lenses reported (clarity, editor, quantum, numbers, spectroscopy, novelty, statistics; the code verifier apart): 32 findings called major, many of them the same point. Reports in the scratchpad, review/r2.
- Accepted and done in the draft: the 0.1% floor stated in the abstract and explained in Sec. 3.3; question 1 no longer credited to the Hessian's correlations; the omitted decisions listed with their numbers (D-217, D-228, D-275, D-283, D-317, D-363, D-469, D-496); errors split by kind of bond (HF C=O overshoots by 7-9 mA); closest prior work credited (DYNAMITE, SEMTEX, Hess2FF, Habeck 2006, Jack-Levitt, Krasnoshchekov 2006); Sec. 4.4 numbers corrected (HF 8.7, not 7.2: dioxirane's O-O bond had been dropped without a word); title true under either outcome; stricter verdict rules (D-505).
- Accepted, still to run or build: D-504 o and q; benzene's C6H6 constant stays out (one constant); clean install at the final commits.
- Not accepted: none of the major findings was refuted. No change of method was made; Eq. (5) and the 0.1% floor stay as the program has them (user's call).
- Round 2 does not count as clean. Round 3 needs fresh reviewers.
- Source: assumption, unconfirmed

### D-507 · T-238: the practical case becomes primary, and what "undecided" concludes (2026-12-30)
- State of knowledge: scores of the hybrid itself have scrolled past in the run log for a few HF molecules; no comparison of the final runs has been read. The thin runs of the final version have not started. Known from development: thin formaldehyde at HF favours mixed estimation under Eq. (7) (D-496).
- (s) Two primary comparisons are added, at both levels: single-substitution data, class offsets, shared-error weights (D-504 h). Nothing is removed: the single-substitution comparison under Eq. (7) stays primary. The family is now eight, and the intervals 99.375%.
- (t) For it the "as run" baseline is the benchmark's own free mixed-estimation fit repeated with those weights, so that the agreement rule (D-504 j) applies as elsewhere.
- (u) An undecided comparison is reported as a bound: the ends of the corrected interval, in mA and as a share of the baseline's error. The introduction names three outcomes (better, equivalent, undecided with a bound).
- (v) The design simulation covers every primary comparison, from the saved inputs of that data set, and is printed before the scores.
- (w) The rival covariance "random forces along the bonds" is singular without a small term in the other directions; it is shown with 0.1%, 1% and 10% of the mean eigenvalue. The gain is quoted at 1%.
- (x) After the main runs: the covariance test repeated at one level people do use for structures, PBE0/def2-TZVP, on the same 23 reference molecules with offsets from its own minima over the pool. Secondary; reported whatever it shows.
- (y) A small blind set: molecules never run in any version, chosen from the literature by availability of published ground-state constants and an equilibrium structure, list fixed before the first run, scored once at commit 6531649 and reported apart. To be put to the user (extra computing).
- Source: assumption, unconfirmed (from round 3, editor)
- Revisit if: (x) needs more than about 12 CPU-hours.

### D-508 · T-238: question 2 tested on correlation alone; verdicts reduced to a direction and a bound (2026-12-30)
- State of knowledge as in D-507: no comparison of the final runs read, the covariance test never run on the pool. From two reviewers of round 3, who simulated with model Hessians.
- (a) Fault: with errors that are independent but differ in size by kind of bond (Table 2), the test of D-502 g / D-505 calls the surface "preferred" in 41-55% of simulated data sets, because both candidates give all kinds similar widths. It tested widths as much as correlation.
- (b) New test: both candidates get the same freedom in widths. Coordinates fall into five kinds: bonds to H; other bonds among C, N, O; bonds to other elements; valence angles with an H end; other angles. Each candidate's force constants in the bonds and angles are multiplied by s_i s_j, one factor per kind, as in scaled quantum-mechanical force fields; the matched diagonal prior is the same thing with its off-diagonal constants zero. Each candidate's five factors are fitted by maximum likelihood over the 23 molecules, and refitted in every simulated data set.
- (c) Question 2 is answered yes only if (1) the surface's likelihood is higher and the simulated diagonal model reaches the gain in fewer than 5% of cases, and (2) the surface passes its own absolute check at 5%. No if the reverse holds for the diagonal prior. Otherwise undecided. False-preference rates are printed beside the power: under independent errors of the Table 2 sizes, and under errors uniform within a kind.
- (d) The one-scale comparison of the priors as used in the fits (with the baseline's predicates and the random forces) is kept as a description, without a verdict.
- (e) Primary comparisons: a verdict is a direction, given only if the corrected interval (eight, 99.375%) excludes zero for the baseline as run and as held in symmetry. The label "equivalent" and the 10% margin of D-505 are dropped (the design can hardly reach them). Every comparison, whatever the verdict, is reported as a bound: the interval as a share of the baseline's error.
- (f) A direction that is lost without the most influential molecule or without the disputed references is reported as depending on them; one that reverses is withdrawn.
- (g) Verdicts are about bond lengths; the paired angle difference and its interval stand beside each.
- (h) Shared-error weights: the electronic term (computed g tensors) is part of them; the independent error is 0.01% for species without deuterium and 0.03% with it (Muller 2019, Table 6: B3LYP minus CCSD(T) differs from the parent's by up to 0.0005% for heavy atoms, 0.01-0.03% for HDCS and D2CS). Repeated with 0.001% for species without deuterium.
- (i) Published corrections: common 0.01%, independent 0.001% without deuterium and 0.005% with it; the electronic term always from our computed g tensors, per species (the H2CS source scales it by one fraction for all species, which is wrong for HDCS and D2CS). Chi-squared of the constants alone printed for each.
- (j) The simulation uses the baseline's named predicates and its theory-centred angles.
- (k) rms z: one statistic everywhere, pooled over the distinct bonds; expectations given with and without error in the constants.
- Source: assumption, unconfirmed (my choice; (a) to (c) make a favourable answer to question 2 harder)
- Revisit if: the simulated false-preference rate of (c) with real Hessians is above 10%.

### D-509 · T-238: the omitted electronic term, and the critical value of the correlation test (2026-12-30)
- State of knowledge as in D-508 (no comparison read; the correlation test run only on made-up errors with model Hessians).
- (a) Finding (two reviewers of round 3, checked): the electronic term left out of Eq. (6) is up to 0.30% (A of thioformaldehyde, g_aa -5.445 in docs/paper/electronic_g.json), not 0.16%. In synthetic fits its omission alone puckers the free baseline by 22-29 mA (formaldehyde) and 37-47 mA (thioformaldehyde), so it does not act on every method alike.
- (b) Every primary comparison is repeated with the computed electronic term added to the constants, the free baseline included. A direction that is lost with it is reported as depending on it; one that reverses is withdrawn. Never auto-picked: putting the term into the main fits (a change of method; the user's call).
- (c) The correlation test's 5% point is the highest over three simulated cases without correlation: the fitted diagonal prior, independent errors of the Table 2 sizes, and independent errors of one size for all bonds. With the 23 reference molecules and model Hessians, the fitted case alone gave false preferences of 14-15% and 8-11% in the other two.
- (d) Power of the correlation test on the same model: about 25% at either level, if either candidate is right. So question 2 is likely to stay undecided, and the draft says so before the results.
- (e) The absolute check of the preferred prior stays at 5%.
- Source: assumption, unconfirmed (my choice; every part makes a favourable verdict harder)
- Revisit if: the user chooses to put the electronic term in the main fits.

### D-510 · T-238: outcome of review round 3 (2026-12-30)
- Five fresh lenses (reader, editor, spectroscopy, statistics, quantum) and the code verifier: 8 findings called major, about 35 minor. Reports in the scratchpad, review/r3. All were checked against the data or the code; none was refuted.
- Wrong statements of mine, corrected: the HF class errors do not change sign with bond order for C-O (all nine are positive); the electronic term is up to 0.30%, not 0.16%; an exact vibrational correction does not remove the negative inertial defect; Table 2's last row is the acceptance quantity, not a check; development gains with measured g tensors came from another data weighting.
- Changed in the draft: new title and abstract; outcomes and bounds stated in Secs. 1 and 3.9; offsets shown by kind of bond with C-S apart (after offsets as large as sigma_x); question 3 answered by the shared-error comparison; question 2's test on correlation alone, with its odds (about 16% for a right yes, 35% for a right no) said beforehand; history moved to S6; about 900 words shorter in all.
- With model Hessians and 300 simulated sets the stricter 5% point gives false preferences of 1-5% (aim 5%); 185 independent errors at both levels.
- Rules D-507 to D-509 stand. The run of the shared code found no comparison read.
- Round 3 does not count as clean. Round 4 needs fresh reviewers.
- Source: assumption, unconfirmed (no change of method or default)

### D-511 · T-238: corrections of the runs against the published ones, a new S2 table (2026-12-30)
- Decision: `paper_controls.py corrections` splits each run's difference from the published CCSD(T) corrections into a part common to a molecule's species and a rest, and lists inertial defects (ground state, run, run with the electronic term, published with it). It reads no score. The shared-error weights (0.1%, 0.01%, 0.03% with deuterium) were fixed before (D-508 h) and are not changed by what it shows; the paper prints both.
- First numbers (HF, four molecules with CCSD(T) corrections): common part 0.03-0.07% apart from HN3's A constant (0.6%); rest 0.001-0.03% without deuterium. So 0.01% is about right at HF, not cautious, as the draft says from H2CS alone.
- Published corrections with our electronic term leave inertial defects of 0.001-0.006 uA^2, against 0.004-0.020 for the runs' own.
- The design simulation now also prints exact constants: with constants as noisy as Eq. (7), the hybrid is expected to give slightly larger errors than the matched diagonal prior even if the surface's covariance is right (six molecules, HF).
- Source: assumption, unconfirmed (an added description, no rule or default changes)


### D-512 · T-238: outcome of review round 4 (2026-12-30)
- State of knowledge: no comparison of the final runs read; the correlation test never run on the pool; the hybrid's own errors for a few HF molecules seen in the log.
- Five fresh lenses: 11 majors, about 36 minors. Reports in the scratchpad, review/r4. All majors confirmed by my own check; none refuted.
- (a) Random forces: errors H+ F H+ with independent forces in bonds and angles are correlated through the same Hessian, and the rule of D-508 answered "yes" for them in 57-88% of the reviewer's simulated cases. They are now a full third candidate with their own free sizes. "Yes" needs the surface to beat both rivals and pass its check; "correlated" is a new answer; with model Hessians a false "yes" is now 0-2%. The chances printed are those of the whole rule.
- (b) A verdict with the Eq. (7) weights must also hold with the shared-error weights; one with MP2 targets must also hold against a baseline with MP2's angles.
- (c) The matched diagonal prior becomes question 1(b), reported with an interval and no verdict (it was added after review).
- (d) "Undecided" now has a stated meaning (Sec. 3.9): expected effect 7-10%, expected largest difference not excluded about twice that. A bound is called small below 0.5 mA, the uncertainty accepted for a reference bond; set now, before any result. It is a reading aid, not a verdict.
- (e) What the intervals refer to: the mean over a hypothetical population of similar molecules, coverage not guaranteed. The old wording (they describe these molecules only) contradicted itself.
- (f) Widths against correlations: the prior ranks bonds the wrong way round (bonds to H loosest, 20-24 mA, though their targets are good to 3.8 mA). Table 3 shows the prior's widths beside the errors, and Sec. 4.2 says it.
- (g) At least 18 of 19 test references include the electronic term; the draft said the opposite was unclear. s2_molecules.csv has a column. Whether the main fits include it is Q-343, never auto-picked.
- (h) Formaldehyde, hydrazoic acid and SO2 references miss their own constants by 0.17, 0.12 and 0.07% in A; the published-correction averages are given with and without references above 0.05% (seen before the limit was set; no molecule lies between 0.03 and 0.07%).
- (i) S6 holds every earlier result of the main comparison and the corrected account of the data weights dropped on 18 Dec.
- (j) The cost figure shows the improved bond lengths without a fit; refits cover the test molecules only (isocyanic acid's nearly linear angle would have stopped them).
- Changes of method: none. Not taken: a real-surface rerun for the shared-error fits (costs quantum runs; planned for the two molecules that move most, after the lanes).
- Round 4 does not count as clean. Round 5 needs fresh reviewers.
- Source: assumption, unconfirmed (rules made stricter by me; no default changes)
- Revisit if: the user chooses to put the electronic term in the main fits (Q-343).

### D-513 · T-238: the user's answers to Q-341, Q-342 and Q-343 (2026-12-30, 01:36 UTC)
- Decision (user: "111"): (Q-343) the paper's main fits include the electronic term; (Q-341) the stopping fault is fixed for the paper's runs only (PAPER_EXACT_STEP=1), Eq. (5) stays and is described; (Q-342) a blind test on five or six molecules never run, list fixed first, scored once.
- How the term enters: PAPER_ELECTRONIC=1 in scripts/paper_benchmark.py hands docs/paper/electronic_g.json to the optimiser's own option (correction_elec, correction_g_tensor), per species. A run config can state only one tensor for all species, so a plain `quantize run` cannot repeat this; the paper says so. Engine code and defaults are unchanged.
- Its width is set to zero: where g is measured, the computed one is off by at most 0.01% of a constant, a tenth of the 0.1% floor, which would hide any smaller width. So Eq. (7) does not change.
- Everything is rerun at one new commit, the theory runs too (26 CPU-minutes), so every table still comes from one version. The runs without the term (76 of 117 done) are kept in the scratchpad, t238/out_6531649, unread except the log lines.
- Six molecules had no g tensor (dimethyl ether and the five without an equilibrium reference); scripts/paper_electronic_g.py computes them and repeats water as a check.
- Job order: theory, HF, CCSD(T), B3LYP, and last the five molecules without an equilibrium reference.
- Source: stated by user (the three answers); the zero width, the rerun of the theory and the order are mine.

### D-514 · T-238: outcome of review round 5, and simpler rules (2026-12-30)
- State of knowledge: the final runs (commit 9a72b86) had three theory results and no fit when this was written; no comparison read; the correlation test never run on the pool.
- Five fresh lenses: 11 majors, about 33 minors. Reports in the scratchpad, review/r5. The majors point the same way: the rules had grown until text, code and simulation disagreed, and some could not give the answers promised. So this round removes rules.
- (a) One rule for "more accurate" (replaces D-507 v, D-508, D-509, D-512 b): both data weights (Eq. 7 and shared-error) and every version of the separate predicates (as run; in symmetry; class offsets: with the pool's own widths by kind of bond; MP2 targets: with MP2's angles, as run and in symmetry) must have the adjusted interval on the same side of zero. Six comparisons (full/class offsets, full/MP2, single substitution/class offsets; two levels), 99.2% intervals. Repeats carry no verdict: without the electronic term, planar molecules without C, without the most influential molecule, without the disputed references, formaldehyde against its experimental structure. The separate Eq. (7) single-substitution comparison is gone.
- (b) Said in advance: with full data this rule almost never gives a direction (the statistician's simulation: at most 0.1% of studies), so question 1 will be answered by a bound. power() now simulates this exact rule.
- (c) A stronger rival: separate predicates with the widths the reference pool gives (HF 3.8, 10.6, 7.1, 20.9 mA by kind, angles 1.48 deg; B3LYP 1.9, 3.6, 5.8, 7.9, 0.49 deg). It uses the pool only, as the offsets do. The hybrid must beat it too.
- (d) Question 2 is now one estimated number per level: t, the strength of the surface's correlations in the real errors of the shifted minimum (0 none, 1 as the inverse Hessian says), with a 95% interval from inverted likelihood-ratio tests. One free width factor per kind of coordinate; the ratio's distribution does not depend on them, so the simulated p values are exact. Main version without ammonia and dioxirane, the pool's two known outliers, named before the run; repeats with them, with another choice of angles, with one width per kind, and with PBE0/def2-TZVP. The four answers and the random-forces rival are gone. Expected precision with model Hessians: about 0.35 at t = 0 and 0.25 at t = 1 (one standard deviation).
- (e) Part of t is there by construction: the angles of the shifted minimum follow the surface when the bonds are moved. The script prints what t would be if only that were true.
- (f) Question 4 has no yes or no: z by kind of bond beside 1, with the values known from earlier runs (0.51 HF, 0.46 B3LYP) stated.
- (g) Formaldehyde: the main reference stays (chosen before), its experimental r_e (0.05% from the constants instead of 0.17%) is a repeat.
- Not taken: replacing formaldehyde's main reference now; a third data weighting.
- Changes of the method (the hybrid fit itself): none.
- Round 5 does not count as clean. Round 6 is the last of phase A (D-498).
- Source: assumption, unconfirmed (rules simplified and made stricter by me; no default changes)

### D-515 · T-238: one scale for the three cases of question 2 (2026-12-30)
- State of knowledge: as for D-514; the test has still never been run on the pool's real errors. No comparison read.
- What was wrong with D-514 (d): t ran from 0 to 1, (1-t) 1 + t R. With model force fields the estimate was 1.00 (95% range 1.00 to 1.00) both when only the angles follow the surface and when independent forces make the errors. So t = 1 could not have been read as "the inverse Hessian is right", and that case had no place on the scale.
- Decision: the correlations are those of R to the power t, with R the inverse Hessian's correlation matrix: 0 independent errors, 1 the inverse Hessian, 2 errors made by equal independent forces. Grid 0 to 3 in steps of 0.1. Still one number per level with an exact 95% interval; p values for 0, 1 and 2. Everything else in D-514 (d) stays (main version without ammonia and dioxirane, factors by kind, repeats).
- Expected with model force fields (23 molecules): 95% range 0 to 0.7 if the truth is 0, 0.4 to 1.7 if 1, 1.4 to 2.6 if 2; each case rules out each other in 88 to 100% of studies; if only the angles follow the surface, 1.7 (1.0 to 2.2).
- What the paper may say: whether the interval holds 0, 1 or 2. An interval with 1 supports the prior's correlations; it does not say where they come from.
- Source: assumption, unconfirmed (analysis of the paper only; no change to the program)

### D-516 · T-238: the list of the blind test, fixed before any run (2026-12-30)
- State of knowledge: none of these molecules appears anywhere in the project (names searched in every .py, .md, .json, .txt and .csv); no calculation of any kind has been made on them.
- Source of candidates: a search by an AI helper, told only to look for equilibrium structures and constants in free sources (13 passed, 24 near misses; scratchpad blind/candidates.json).
- Rule: every candidate whose published equilibrium structure is complete, that is, has every distinct bond fitted, bonds to hydrogen included, with corrections from MP2 or better, and all of whose constants are free to read. No draw, because the rule leaves six and six were agreed (Q-342).
- In: cyclopentadiene, cyclopropenone, methacrylonitrile, peroxyformic acid, propadienylidene, pyruvic acid.
- Out by the rule: cyclobutenone, 2- and 3-fluoropyridine, uracil (no deuterated species, or H atoms held at computed positions), 2-thiouracil (two species), vinyl cyanide and vinylacetylene (part of the constants not free).
- Known weak points, written now: the references are less certain than those of the 19 (cyclopropenone 1.2 mA and propadienylidene 1.0 mA stated, pyruvic acid none printed where it was read, peroxyformic acid's O-H differs by 4 mA between two columns); methacrylonitrile and pyruvic acid have a methyl rotor; peroxyformic acid has an O-O bond, for which the class offset is known to make matters worse; three references do not mention the electronic term.
- How: both levels, class offsets and MP2 targets, full data, the same settings as the main runs (engine files unchanged from 9a72b86), after the main queue, in their own folder. Scored once with every method of Table 6. Means and paired differences of the six with 95% intervals, no verdict, never averaged with the 19. If a molecule fails to run, that is reported and it is not replaced.
- Transcribed by one helper, re-read against the sources by another before any run.
- Source: Q-342 (stated by the user: a blind test, list first, scored once); the rule is mine

### D-517 · T-238: how the correlation test is repeated at PBE0/def2-TZVP (2026-12-30)
- Fixes the details of D-507 (x) before any calculation at that level: offsets from the level's own minima of the whole pool the shipped offsets use (37 molecules, same code, same conformer rule), each reference molecule left out of its own; tilt, coordinates, scale of t, outliers and repeats as D-515. sigma_x is set to 7 mA for the printed widths only; t does not depend on it.
- Secondary: a third number beside the two levels of the paper, no verdict, reported whatever it shows.
- After the main queue: `paper_prior_shape.py minima pbe0`, then `run pbe0`. Dropped, and said so, if the first molecules show it needs more than about 12 CPU-hours.
- Source: mine, unconfirmed by the user

### D-518 · T-238: outcome of review round 6, and the last rules before the results (2026-12-30)
- Round 6 (reader, quantum, referee, spectroscopy, statistics; fresh readers) was not clean: six major points confirmed. No comparison from the final runs has been read. Phase A ends here (6 rounds, D-498); phase B starts when the tables are in. The rules below stand unless a result cannot be computed by them.
- (a) The quoted limit was undefined. Two numbers: the largest difference the adjusted interval allows in the main version (Eq. (7), predicates in symmetry), and the largest any version allows. Means in the abstract are the main version's.
- (b) A loss to one version with both weightings is named ("undecided; less accurate than ..."); a win still needs every version.
- (c) Advice per outcome fixed now; 1 mA is the smallest difference that matters (published structures of one molecule differ by 0.6-1.3 mA). This replaces the 0.5 mA of round 4, whose removal in round 5 had not been recorded.
- (d) Correlation test: one free common error per kind of angle (a common error of half a standard deviation moved t from 2 to about 1.2 in simulations). Repeats added: without it, without allene, without bonds of an uncertain reference. An interval with 1 "is compatible with", and supports only if it excludes 0.
- (e) Question 1(b) also with both priors at the size of the pool's errors (10.4 / 3.8 mA); class widths also with the angle width without ammonia (0.98 / 0.48 deg).
- (f) The bond targets as used differ from offset-corrected lengths: the step that closes the rings (0.02 A/deg) moves thiophene and thiazole at HF by up to 20 mA. Stated, tabulated, repeated without it. Changing the step is the user's call (backlog).
- (g) Fits with published corrections: a reference is judged by the largest bond change when the constants alone are fitted (limit 0.5 mA), not by a miss in A (0.05%). Changed after both tables of values were seen, before any such fit on final data; only triazole fails now, against three before.
- (h) Blind test: the real rule and a table of the six are written; means also without cyclopropenone and propadienylidene; peroxyformic acid at HF is expected to fail.
- (i) S6 completed with eight missing items; "every" replaced by a statement of what is left out.
- Independent check of 1bc640a (rules and correlation test): no wrong verdict; nine defects, eight fixed in 66037cf (the ninth is cosmetic; the crash with a shared MP2 cache cannot occur in the main runs). Refits now carry a hash of the scripts.
- Source: rules and thresholds are mine, unconfirmed by the user, except where a rule says otherwise; no change of the method, no default change.

### D-519 · T-238: how the blind test's molecules were entered (2026-12-30)
- Decision (all before any run on them): (a) constants a source held fixed are left out (A0 of cyclopropenone's 18O species); (b) the two methacrylonitrile species its source left out of its own structure are not used (32 of 34), as for the main set; (c) every other printed constant is kept, including propadienylidene's A0 at its printed uncertainty; (d) stated uncertainties are compared at 1 sigma (methacrylonitrile's 0.8 mA is 2 sigma, so 0.4); (e) the means are also given without cyclopropenone and propadienylidene, the two whose stated uncertainty is 1 mA or more; (f) the six are in no group, no pool and no main table.
- Check: a second reader typed all numbers again from page images; no difference in the 12 files. Not checked: the original papers behind the constants of peroxyformic acid and pyruvic acid (only the 2015 compilation was read).
- Registered in commit 0b1e802. The runs need the six g tensors first (a quantum job each), so they start after the main queue.
- Source: details mine, unconfirmed by the user; the test itself is Q-342, D-516.

### D-520 · T-238: class widths did not follow their own rule for N-N bonds (2026-12-30)
- Found by the second independent check of the analysis scripts, before any result of the final runs was read. D-514 and the paper say a bond without an offset keeps sigma_x. The code asked whether the run had a target for the bond, and a shifted surface has one for every bond, so the N-N bonds of hydrazoic acid and 1,2,4-triazole got the O-O error (42.3 mA at HF, 8.0 mA at B3LYP).
- Decision: the code now follows the registered rule (paper_controls.with_offset: does the pair of elements have a class offset). A correction of the code, not of the rule. The same question now decides which bonds count in "only bonds with an offset" of Table 2 and Table 3's columns for the test molecules.
- Also fixed: two commands of S4 failed under `python -I`; S1's list left the reason empty for molecules that are in no average, and accepted refits of an older script version; the curvature table counted negative or unsteady curvatures as used; the breakdown term is now subtracted when the corrections are rebuilt (limit back to 2e-5).
- Table 2, final theory minima: only bonds with an offset 7.9 / 2.5 mA (it said 7.8 / 2.5), after the ring step 7.9 / 2.6. "Slightly worse on average" was not true at HF (7.925 before, 7.920 after); the draft now says less than 0.1 mA.
- Check: 22 faults put back one at a time, 20 caught at once, the other two closed with a test.
- Source: mine; follows D-514, unconfirmed by the user

### D-521 · T-238: fixes after the first independent check of the analysis scripts; what happens without a matched prior (2026-12-30)
- Found before any comparison of the final runs was read (check of commit 3a545ae: nine defects, 45 of its 72 planted faults not noticed by the tests).
- Decision (a), a rule for a case nobody had thought of: a molecule whose nearly linear angle (over 175 degrees) has a displacement of its own has no matched diagonal prior. Only that comparison goes without it; the tables name the molecule and give the smaller n. It is one of the blind six, methacrylonitrile (C-C-N 178 degrees), and none of the 19. Before, one such molecule stopped every refit.
- Decision (b), a correction of Table 4: question 1(b) at the size of the errors is asked with class offsets only. MP2 targets have no reference pool, and the 5 mA of the simulation is an assumption. No script ever computed it for them.
- Decision (c): the cost of the electronic term counts in every fit of the constants, as Sec. 3.11 says: the g tensors' own time and, for HF fits, the B3LYP minimum they need. The table keeps the seconds (`_seconds`); they are measured for all molecules after the queue, and the repeat checks the stored tensors.
- Also fixed: the reduced-data table takes the test of the references from the main runs' folder (it stopped before); the blind table has every row of Table 6, angle errors, the reason for each missing molecule, the commits, and refuses other settings or a valid run without its refits; the file of the references' misses gives the level of each source's corrections; the round numbers of Sec. 4.2 are printed for the 21 molecules they are about.
- Alternatives considered for (a): a signed in-plane coordinate for nearly linear angles. More code and one more choice, for one molecule.
- Check: the missed faults and new ones in the new code put back one at a time (80: 78 caught at once, the other two after two tests were made sharper).
- Later the same day: the checker's own end-to-end scripts, rerun on the fixed code, found one more: the blind table stopped at the row of the class offsets alone, which has bond lengths and no angles. The made-up runs of my tests had angles there; they now look like real result files. After that every number of the blind table, the verdict table and the repeats agreed with the checker's own calculation (made-up runs).
- Source: mine; follows D-514, D-516 and D-518, unconfirmed by the user

### D-522 · T-238: the HF results were read early, because the user asked (2026-12-30)
- At 13:20 UTC the user asked for the results so far. Read then: the benchmark table of all finished runs (HF fits, theory minima, CCSD(T)), bond errors per molecule, and the paired differences of the hybrid from separate predicates as run (HF, both targets, both weightings). Not read: anything from the B3LYP fits (none finished), the refits (versions in symmetry, class widths, MP2's angles, matched prior), reduced data, blind runs, the correlation test.
- State of the rules: all fixed before (D-513 to D-521, commit bafa0a3). From here no rule, threshold, version, molecule list or repeat changes because of a result; if a script needs a repair, the repair and this reading are both stated.
- power() was to run before any score was read (N26). It uses no score, so its numbers are not affected, but the paper must not say it was run first.
- HF, 18 molecules, mean bond error in mA: class offsets alone 8.35, separate predicates 4.72 (Eq. 7) and 5.40 (own weights), hybrid 3.83; MP2 alone 4.23, separate predicates 3.40 and 4.00, hybrid 2.66. Hybrid minus separate predicates, Eq. (7): -0.89 (99.2% -2.36 to 0.57) with class offsets, 18 molecules; -0.69 (-1.86 to 0.48) with MP2 targets, 19 molecules. Both intervals hold zero, as D-514 (b) said to expect.
- Source: the reading was asked for by the user; the rest is mine

### D-523 · T-238: title, author and a clean draft (2026-12-31)
- Decision: the paper is called "Equilibrium structures from rotational constants with the energy surface of an inexpensive quantum calculation as the prior"; the author is Nathan Ward; the affiliation is "Independent researcher" for now (stated by user, 2026-12-31). The HF numbers of D-522 are filled in. All working notes left the draft for docs/paper/open_items.md, and what is missing carries one kind of mark (pending). The user's Google Doc now holds this draft in place of the old outline.
- Why: the user asked for the title, the name, the data that exist, and a clean, well formatted paper. The title says what is done and claims no advantage, since the HF comparison is undecided.
- The abstract quotes separate predicates as run and says that the intervals include zero; Sec. 3.9 names the version held in symmetry as the main one, so those two numbers change when the refits exist. No rule changed.
- Alternatives considered: waiting for B3LYP before filling anything (the user asked for the data now).
- Source: name, clean-up and filling in stated by user; the wording of the title is mine, to be confirmed by the user
- Revisit if: the user prefers another title, or the results at both levels change what the paper is about.

### D-524 · T-238: what the user's outside literature review changes (2026-12-31)
- What it was: a review text the user had made elsewhere and pasted. Checked before use, claim by claim.
- Holds: the paper is a test plus a measurement, not a new method (the draft said nearly that; now it says so in those words, and the measurement of question 2 is named first); Barone 2026 (J. Chem. Phys. 165, 144201) exists, and its abstract names predicate-width scans, for one molecule (PubMed and Crossref records); a prior H+FH+ would be a choice made after results, so it stays out and Sec. 5.3 says so.
- Does not hold: "at HF you have t = 1.80 (1.00 to 2.50), p = 0.002". The correlation test has not been run on real errors; that value is in none of our files, only in the pasted text. It is not used. Nor would it make the inverse Hessian "least likely": independent bond errors that the angles follow give 1.7 (Table 5). "The scan of sigma_x already exists": only old scans on a few molecules with earlier code.
- Not checked: Demaison 2007, Sec. 4.5 (no readable copy). Not cited until read; Theil and Goldberger 1961 already carry the point.
- Decision: a curve over sigma_x (0.25 to 4 times, both priors, both weightings) joins the refits as `width_curve`, labelled as added after the HF results, no verdict. sigma_x, the rules and the main comparisons stay as they are (D-522).
- Source: the review was given by the user; the assessment and the additions are mine
- Amended the same day: the first rewrite had dropped the application (a rotational-constant fit with the surface as prior) from what the paper offers; the user pointed out that it is an application as well as a test. Sec. 1 now names three things: application, measurement, test.
- Revisit if: the user has a run of the correlation test of their own, or reads Demaison 2007.

### D-525 · T-238: the sparse-data runs come next, before the molecules without a reference (2026-12-31)
- Why: the user asked why nothing had been computed on sparse data, the engine's stated purpose (README, first lines). They are right about the order: the full sets came first and the sparse runs last, although D-494 itself says the prior matters least with full data. What existed: five molecules with one to three species at an old commit (README), and one formaldehyde test at HF that the hybrid lost (D-496).
- Decision: as each main lane finishes the B3LYP fits, a sparse lane starts: 18 held-out molecules, parent and single substitution, class offsets and MP2 targets, HF then B3LYP, at the frozen commit 9a72b86. The 20 runs of the five molecules without an equilibrium reference go last.
- Unchanged: the sets, versions, rules, intervals and the prediction (D-494, D-496, D-519). Only the order of the runs moves, so nothing is chosen by a result (D-522).
- Open for the user: whether sparse data becomes the paper's main question and enters the title. To be asked when the HF sparse table exists; whichever way it comes out, it is reported.
- Correction of my own: on 31 December I told the user that hiding one species and predicting it had not been tried. `scripts/holdout_validation.py` does that (README: better than theory on 5 of 5 molecules at B3LYP, old code). A study over all molecules has not been done.
- Source: order change mine, following the user's question; reversible (jobs_all.txt, jobs_noref.txt)
- Revisit if: the user wants another order.

### D-526 · T-238: sparse data is the paper's main question; new title (2026-12-31)
- Decision: title "Quantum refinement of equilibrium structures from sparse rotational data through a joint objective". Question 1 is now the hybrid against separate predicates with the parent alone or with its singly substituted species; the full data (old question 1) is question 2 and a check. Old 2 is 3; 4 stays. Results: 4.1 sparse (Tables 6, 7, Figure 2), 4.2 full (Tables 8, 9, Figure 3), 4.3 correlations (Table 10). "Reduced data" is called "sparse data".
- Known when decided: the HF results with the full data (undecided), the formaldehyde test the hybrid lost (D-496). No sparse-data run of the final version had started (checked 03:08 UTC: no lane, no file). The paper says this in Sec. 3.8 and S6.
- Unchanged: sets, versions, rule, six comparisons, thresholds, prediction (D-494, D-496, D-519, D-522). One line added to Table 4 without a verdict: single substitution with MP2 targets, which the runs include anyway.
- "Quantum refinement" is the crystallographers' term and is credited as such (Ryde 2002); no claim to be first with it in the gas phase.
- Why: it is the engine's stated purpose, and full data is where the prior matters least.
- Source: stated by user (2026-12-31, "yeah make that change please", to the question about focus and title)
- Revisit if: never because of the results; they are reported whichever way they come out.

### D-527 · T-238: the B3LYP results with the full data (2026-12-31)
- Read at 05:36 UTC, after all 46 fits had finished (no failure), because the user asked for a report then. Of the sparse runs only HF theory minima existed, no fit.
- B3LYP, 18 molecules, mean bond error in mA: minimum 7.33, class offsets alone 2.90, separate predicates 2.05 (Eq. 7) and 2.21 (own weights), hybrid 1.59; MP2 alone 4.23, separate predicates 2.28 and 2.27, hybrid 2.66. Angles in degrees: 0.47; 0.30, 0.27, 0.15; 0.23; 0.31, 0.28, 0.19.
- Hybrid minus separate predicates as run, Eq. (7): class offsets -0.46 (95% -0.86 to -0.06; 99.2% -1.03 to 0.11; closer on 10 of 18); MP2 targets +0.39 (95% -0.22 to 0.99; 99.2% -0.47 to 1.24; closer on 6 of 18). With D-522 all four adjusted intervals hold zero: no comparison with the full data is decided so far. The refits (in symmetry, class widths, MP2's angles, shared-error weights) are still to come.
- Also: the hybrid with MP2 targets has the same mean error at both levels (2.665 and 2.662) by coincidence; the molecules differ (pyrimidine 4.13 and 0.76). At B3LYP it is worse than with class offsets by 1.08 (95% 0.35 to 1.80).
- rms z, B3LYP: 0.49 (class offsets), 0.81 (MP2). Median CPU seconds: minimum 208, hybrid 5740, MP2 search 490, hybrid with MP2 targets 6256.
- State of the rules: unchanged (D-522). Filled into the draft, S6 and the Google Doc.
- Source: the reading was asked for by the user; the rest is mine

### D-528 · T-238: the HF results with sparse data (2026-12-31)
- Read at 08:23 UTC, after all 90 HF files had finished (no failure); no B3LYP sparse run had finished. 17 molecules (no sulfur dioxide, no benzene), weights of Eq. (7), against separate predicates as run. Mean bond error in mA:
  - single substitution: class offsets 6.54, hybrid 5.66 (targets alone 8.72); MP2 targets 4.31, hybrid 3.69 (targets alone 4.39);
  - parent alone: class offsets 7.80, hybrid 6.87; MP2 targets 4.51, hybrid 4.25.
- Differences (95%; 99.2%; closer on): single, offsets -0.88 (-1.94 to 0.18; -2.38 to 0.63; 11 of 17), the one comparison here the rule can decide: not decided. Single, MP2 -0.63 (-1.69 to 0.44; 7 of 17). Parent, offsets -0.93 (-2.19 to 0.33; 11 of 17). Parent, MP2 -0.26 (-1.62 to 1.10; 7 of 17).
- The prediction of D-496 (hybrid's mean not worse) held in all four, against this one version. Formaldehyde still loses (single 0.76 against 0.13; parent 0.88 against 0.17); thioformaldehyde loses most (6.7 against 2.6).
- Unfavourable to both fits and in the paper: with MP2 targets and the parent alone neither fit improves on the targets by a measurable amount, and both make MP2's bonds to hydrogen (0.80) worse (1.4 hybrid, 2.6 separate predicates).
- State of the rules: unchanged (D-522). Still to come: B3LYP, shared-error weights (to be shown first in Sec. 4.1), the versions held in symmetry, with class widths and with MP2's angles, published corrections.
- Source: the report was promised to the user; the rest is mine

### D-529 · T-238: the paper cut and filled out; one comparison added, 20 runs dropped (2027-01-02)
- Decided before any number of the new comparison was computed on a real run (only counts of molecules that can have it were read: 17 of 17 with single substitution, 18 of 18 with the full data, 10 of 17 with the parent alone).
- Added comparison, no verdict: fits with some parameters held at computed values. "Bonds and angles with hydrogen held" (held_hydrogen): every distinct bond or angle that involves hydrogen stays at the value the separate predicates are centred on (bond target where there is one, else the level's own minimum; angles at that minimum), and the constants alone give the rest. "The same, all other angles held too" (held_angles). Weights: Eq. (7), shared-error, and each constant on its own. Only molecules whose constants then fix every bond to better than 0.1 A; the hybrid is averaged over the same ones. It changes neither the rule nor the six comparisons (D-522).
- Dropped: the 20 runs on five molecules without an equilibrium reference (acetyl fluoride, fluoroacetylene, fluoroethane, formyl fluoride, isocyanic acid). They could not be scored and none had been run. The theory minima of three of them stay as markers of cost (CCSD(T)).
- Moved to S5, not deleted: the simulation results behind "What to expect", the table "what follows from each outcome", old Table 5 (what the correlation test can tell apart) and its text. Sec. 4.4 goes into 4.1, 2.5 into 3.7. The warning that scores were known is given once, in Sec. 3.6, and in one sentence of the abstract.
- New: Table 5 (one molecule from start to finish), Chart 1 (the test molecules), Figure 2 (error against the data set), Figure 3 (bond error of each molecule). The worked molecule is picked by a rule: the one whose difference between the hybrid and separate predicates is the median one in the main sparse comparison (HF, single substitution, class offsets).
- Tables 2, 3, 1 become 1, 2, 3; Secs. 4.5 and 4.6 become 4.4 and 4.5.
- Known when decided: every result of D-522, D-527 and D-528.
- Source: the cuts and additions are stated by the user (2027-01-02, "yes make those cuts and additions"); the definitions are mine
- Revisit if: a reader asks for another kind of held parameter.

### D-530 · T-238: the refits run to their true minimum; the comparison fit of the frozen runs stops short for dimethyl ether (2027-01-02)
- Found while the held-parameter fits (D-529) were checked: `paper_controls.Inputs.fit` stopped at its limit of 2000 evaluations for furan with single substitution and shared-error weights (HF, all priors; the hybrid's own sum of squares 72.9 against 66.9 at the minimum, a bond 11.5 mA off). No refit had been used in any table yet. And `paper_benchmark.me_fit`, the separate predicates "as run", stops at 4000 evaluations for dimethyl ether at HF with single substitution, in a long flat valley: bond error 6.36 mA where it stops, still moving (6.42 and rising after 200 more Newton steps, sum 8.627 to 8.619).
- Decision (a): every refit is finished by Newton steps with exact second derivatives and refused if the step left is above 1e-6 A. Checked on all 170 finished runs with Eq. (7) and shared-error weights, hybrid and separate predicates: only furan's fits change (by up to 26 mA against a 300-step stop); everything else agrees to 1e-3 mA.
- Decision (b): the frozen runs are not changed. Their numbers "as run" stay, with the stop stated. The main version of separate predicates, held in symmetry, was fixed on 29 and 30 December (D-512 to D-518); it is a refit, so it is computed with the repaired solver, and the text, Tables 6 and 8 and the abstract give it first as soon as it exists.
- Held parameters are kept exactly, not by narrow predicates: dependent angles and two-point derivatives moved bonds by up to 2.8 mA on made-up constants.
- Known when this was written: for six molecules (HF, single substitution, class offsets) the version in symmetry had been seen while the cause was sought: formaldehyde 0.13, formic acid 4.19, aziridine 7.80, ketene 5.63, dimethyl ether 5.33 (6.36 as run). That makes the hybrid's lead smaller. No average of that version had been read. The repair does not depend on any score.
- Alternatives considered: raising the limit (dimethyl ether is not done after 4000 steps and 44 s); loosening the baseline's symmetry rows (a change of the frozen program).
- Check: 89 tests of paper_controls; planted faults in the new solver caught, except a changed starting point, which gives the same answer, as it should.
- Source: mine, a repair as D-522 allows; unconfirmed by the user
- Revisit if: a B3LYP run with sparse data is refused by the solver.

### D-531 · T-238: the main version of separate predicates, both weightings, and the other versions (2027-01-02)
- Read at 07:18 UTC (HF, single substitution) and 07:54 UTC (HF parent, HF and B3LYP full), after D-530 had been pushed (fc1f66e). 148 refits, none refused. Hybrid minus predicates in mA (95%; 99.2%):
  - single, HF, class offsets (decidable): in symmetry -0.88 (-1.87 to 0.12; -2.29 to 0.54), shared-error -0.12 (-1.43 to 1.19); class widths -0.11 and +1.00. Undecided.
  - full, HF: class offsets -0.92 (-2.38 to 0.53 adjusted), shared +0.05; MP2 targets -0.80 (-2.03 to 0.42), shared -0.04. Undecided.
  - full, B3LYP: class offsets -0.30 (-0.59 to -0.01; -0.71 to 0.11), shared -0.06; MP2 targets +0.64 (0.12 to 1.17; -0.10 to 1.38), shared +0.29. Undecided.
  - with MP2's angles too (Eq. 7): parent +1.51 (0.67 to 2.36; 0.31 to 2.71; hybrid closer on 1 of 17), single +1.25 (0.47 to 2.03; 0.14 to 2.36), full HF +0.81 (0.28 to 1.34; 0.06 to 1.56), full B3LYP +0.42 (0.09 to 0.75; -0.04 to 0.88). Shared-error: parent +1.57, single +0.50 (-0.30 to 1.33), full -0.03 and +0.13. So no version is named by the rule (it needs both weightings; the sparse MP2 lines carry no verdict).
  - matched diagonal prior (2b): between -0.25 and +0.04 with Eq. (7), no 95% interval beyond 0.5; excludes zero at B3LYP with class offsets (-0.30 to -0.07; adjusted -0.34 to -0.02).
  - held parameters (no verdict): worst of all fits nearly everywhere (single, HF 10.2 and 12.3 against 5.7; full, HF 13.1 and 13.6 against 3.8; full, B3LYP 4.6 and 5.7 against 1.6).
- Meaning: no verdict changes. The hybrid's lead at HF is mostly a matter of the predicates' widths, and an analyst with an MP2 minimum is better served by separate predicates on its bonds and angles. Data weights change the error more than the choice of prior does. The paper and its abstract say so.
- With shared-error weights furan and oxazole are 10 to 26 mA off with single substitution in every class-offset fit; the look without them was taken afterwards and is marked so.
- Filled a gap after reading the rest: runs for the parent alone do not store the MP2 minimum, so the version with MP2's angles did not exist there; it is now read from the same molecule's single-substitution run (`with_mp2_minimum`, refused if targets or commit differ).
- Tables 6 and 8 get the shared-error columns first; the B3LYP columns of Table 6 wait for the runs. As run against in symmetry: Table S5.2; held parameters: Table S5.4. Tables S5.2 to S5.5 move to S5.3, S5.5, S5.6, S5.7.
- Not done, the user's call: a hybrid moved to MP2's angles as well. It would be a change of the method made after seeing this result (D-522), and so belongs to later work or to molecules not yet scored.
- Source: mine; the results are reported whichever way they come out (D-526)
- Revisit if: the versions as run with shared-error weights and MP2's angles, still to come, contradict these.
