"""The fit's weights on corrected rows are the constants' error model (D-292, T-153).

A vibrational correction's error is shared by one constant type across
isotopologues (one force field; rho = systematic_isotopologue_correlation,
0.99). On rows a correction with a stated sigma was applied to, stacked
whitens the rotational rows with the Cholesky factor of

    Sigma_w = diag(sigma_meas^2) + S R S

-- the covariance the reported widths already propagated -- so the reported
covariance's sandwich term vanishes there. Rows without a correction keep
their own weight (sigma_eff), and robust or component weights keep the
independent weighting.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import solve_triangular

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
from backend.quantize import MolecularOptimizer  # noqa: E402
from backend.spectral.spectral import SpectralEngine  # noqa: E402

MASSES = {"H2-16O": [15.9949146196, 1.00782503207, 1.00782503207],
          "D2-16O": [15.9949146196, 2.0141017778, 2.0141017778],
          "HD-16O": [15.9949146196, 1.00782503207, 2.0141017778]}
B0 = {"H2-16O": [835840.29, 435351.72, 278138.70],
      "D2-16O": [462324.0, 218038.0, 145258.0],
      "HD-16O": [701931.0, 272912.0, 192055.0]}
CORR = [30.0, 20.0, 10.0]    # MHz, a correction's sigma per component
RHO = 0.99


def _coords(r=0.95785, deg=104.508):
    th = np.radians(deg)
    return np.array([[0.0, 0.0, 0.0],
                     [r * np.sin(th / 2), r * np.cos(th / 2), 0.0],
                     [-r * np.sin(th / 2), r * np.cos(th / 2), 0.0]])


def _isos(corrected=("H2-16O", "D2-16O", "HD-16O"), names=("H2-16O", "D2-16O", "HD-16O"),
          systematic=False):
    out = []
    for n in names:
        d = {"name": n, "masses": MASSES[n], "obs_constants": list(B0[n]),
             "component_indices": [0, 1, 2], "sigma_constants": [0.2, 0.2, 0.2]}
        if n in corrected:
            d["sigma_correction_constants"] = list(CORR)
        if systematic:
            d["sigma_systematic_constants"] = list(0.01 * np.asarray(B0[n]))
        out.append(d)
    return out


def _engine(isos, **kw):
    """The D-292 placement (floor on the measurement part); _total below
    is the default since D-297."""
    eng = SpectralEngine(copy.deepcopy(isos), **kw)
    eng.correlated_weighting = (RHO, None)
    eng.correlated_floor = "measurement"
    return eng


def _by_hand(eng):
    """Sigma_w from its definition, row by row."""
    p = eng.constant_error_parts()
    s, meas, sig = p["s_corr"], p["sig_meas"], p["sig_eff"]
    n = s.size
    S = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            if a == b:
                S[a, a] = meas[a] ** 2 + s[a] ** 2 if s[a] > 0 else sig[a] ** 2
            elif p["comp"][a] == p["comp"][b]:
                S[a, b] = (1.0 if p["iso"][a] == p["iso"][b] else RHO) * s[a] * s[b]
    return S


# ── The engine ───────────────────────────────────────────────────────────────

def test_corrected_rows_are_whitened_by_the_error_model():
    eng = _engine(_isos())
    x = _coords(0.96, 104.0)
    Sig, _parts = eng.weighting_covariance()
    np.testing.assert_allclose(Sig, _by_hand(eng), rtol=1e-14, atol=0.0)
    # Off the diagonal: one constant type across isotopologues, nothing else.
    assert Sig[0, 3] == pytest.approx(RHO * 30.0 * 30.0) and Sig[0, 1] == 0.0
    L = np.linalg.cholesky(Sig)
    J, r = eng.stacked(x)
    Ju, ru = eng.stacked_unweighted(x)
    np.testing.assert_allclose(r, solve_triangular(L, ru, lower=True), rtol=1e-10)
    np.testing.assert_allclose(J, solve_triangular(L, Ju, lower=True), rtol=1e-10,
                               atol=1e-12 * np.abs(J).max())
    # The residuals alone are the same rows.
    _n, r_only = eng.stacked(x, want_jacobian=False)
    np.testing.assert_array_equal(r_only, r)
    # And the chi-square is the error model's.
    assert float(r @ r) == pytest.approx(float(ru @ np.linalg.solve(Sig, ru)), rel=1e-10)
    W = eng.row_weight_matrix(x)
    np.testing.assert_allclose(W @ Sig @ W.T, np.eye(Sig.shape[0]), atol=1e-10)


@pytest.mark.parametrize("why", ["no correction", "off", "robust", "component weight"])
def test_otherwise_every_row_is_weighted_on_its_own(why):
    isos = _isos(corrected=() if why == "no correction" else ("H2-16O", "D2-16O", "HD-16O"))
    kw = {"robust_loss": "huber"} if why == "robust" else (
        {"component_weight_map": {0: 0.5}} if why == "component weight" else {})
    eng = _engine(isos, **kw)
    if why == "off":
        eng.correlated_weighting = None
    ref = SpectralEngine(copy.deepcopy(isos), **kw)          # never correlated
    x = _coords(0.96, 104.0)
    assert not eng.whitening_active()
    for a, b in zip(eng.stacked(x, return_row_scale=True), ref.stacked(x, return_row_scale=True)):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(eng.row_weight_matrix(x),
                                  np.diag(ref.stacked(x, return_row_scale=True)[2]))


def test_a_row_without_a_correction_keeps_its_own_weight():
    eng = _engine(_isos(corrected=("H2-16O",)))
    Sig, parts = eng.weighting_covariance()
    np.testing.assert_allclose(Sig, _by_hand(eng), rtol=1e-14, atol=0.0)
    unc = parts["iso"] != 0
    np.testing.assert_array_equal(np.diag(Sig)[unc], parts["sig_eff"][unc] ** 2)
    assert not np.any(Sig[np.ix_(unc, ~unc)]) and not np.any(Sig[np.ix_(~unc, unc)])


def test_the_factor_is_rebuilt_when_a_sigma_changes():
    eng = _engine(_isos())
    L1 = eng._weighting_factor()
    assert eng._weighting_factor() is L1
    eng.set_adaptive_controls(sigma_floor_mhz=5000.0)
    L2 = eng._weighting_factor()
    assert L2 is not L1 and not np.allclose(L1, L2)


def test_rho_zero_with_measurement_only_floors_is_the_diagonal_model():
    """rho = 0: each row's variance is sigma_meas^2 + s^2 -- the independent
    model, which equals today's sigma_eff^2 where no floor separates them."""
    isos = _isos()
    eng = SpectralEngine(copy.deepcopy(isos), sigma_floor_rel=0.0)
    eng.correlated_weighting = (0.0, None)
    ref = SpectralEngine(copy.deepcopy(isos), sigma_floor_rel=0.0)
    x = _coords(0.96, 104.0)
    np.testing.assert_allclose(eng.stacked(x)[1], ref.stacked(x)[1], rtol=1e-12)


# ── The optimizer ────────────────────────────────────────────────────────────

def _fit(isos, **kw):
    base = dict(elems=["O", "H", "H"], coords=_coords(), isotopologues=isos,
                quantum_backend="analytic_water", use_autoconfig=False,
                max_iter=3, quantum_prior_sigma_ang=0.02, auto_systematic_sigma=False)
    base.update(kw)
    with contextlib.redirect_stdout(io.StringIO()):
        opt = MolecularOptimizer(**base)
        opt.run()
    return opt


def _pieces(opt):
    x = opt.coords
    cov, _ = opt.laplace_approximation(coords=x, check_gauss_newton=False)
    cov, _B, _n = opt.physical_covariance(cov, coords=x)
    J, _r, scale = opt.spectral.stacked(x, return_row_scale=True)
    return cov, J, scale, opt._systematic_covariance(J, cov, coords=x, row_scale=scale)


def test_the_fit_weights_corrected_rows_with_the_error_model():
    on = _fit(_isos())
    off = _fit(_isos(), correlated_data_weighting=False)
    assert on.spectral.correlated_weighting == (0.99, None)
    assert off.spectral.correlated_weighting is None
    assert on.spectral.whitening_active() and not off.spectral.whitening_active()
    # The fit moves: the shared part of the correction error no longer
    # counts once per isotopologue.
    assert np.max(np.abs(on.coords - off.coords)) > 1e-6
    assert on.internal_coordinate_posterior()["correlated_data_weighting"] is True
    assert off.internal_coordinate_posterior()["correlated_data_weighting"] is False


def test_where_the_weights_are_the_model_nothing_is_added():
    opt = _fit(_isos())
    cov, J, scale, extra = _pieces(opt)
    np.testing.assert_array_equal(extra, np.zeros_like(cov))
    # ... because the weighting covariance is the constants' error model.
    np.testing.assert_allclose(opt.constant_error_covariance(),
                               opt.spectral.weighting_covariance()[0], rtol=1e-12)


def test_where_they_are_not_the_difference_is_propagated():
    """One isotopologue uncorrected, its flat model error stated: the weights
    leave that out, and the report adds A (W Sigma W^T - I) A^T."""
    opt = _fit(_isos(corrected=("H2-16O", "D2-16O"), systematic=True))
    cov, J, scale, extra = _pieces(opt)
    Sig = opt.constant_error_covariance()
    Sig_w = opt.spectral.weighting_covariance()[0]
    assert not np.allclose(Sig, Sig_w)
    W = np.linalg.inv(np.linalg.cholesky(Sig_w))
    n = Sig.shape[0]
    A = cov @ J[:n].T
    want = A @ (W @ Sig @ W.T - np.eye(n)) @ A.T
    np.testing.assert_allclose(extra, 0.5 * (want + want.T), rtol=1e-8,
                               atol=1e-10 * np.abs(want).max())
    assert np.abs(extra).max() > 0.0


def test_the_legacy_bootstrap_target_uses_the_whitening():
    """The independent quoted-sigma target: a shift e in the constants moves
    the whitened rows by W e, not by a per-row scale."""
    from backend.internal.internal_fit import InternalCoordinateSet
    from backend.uncertainty_v2.bootstrap import BootstrapEngine
    from backend.uncertainty_v2.models import BootstrapConfig
    from backend.uncertainty_v2.posterior import reported_covariance
    opt = _fit(_isos())
    eng = BootstrapEngine(opt, BootstrapConfig(strategy="isotopologue-gaussian", n_samples=2))
    with contextlib.redirect_stdout(io.StringIO()):
        got = eng.analytic_reference()
    x = opt.coords
    _c_total, cov = reported_covariance(opt, x, regularization=eng.laplace_regularization)
    J, _r = opt.spectral.stacked(x)
    sig = np.concatenate([np.asarray(i["sigma_constants"], float) for i in opt.spectral.isotopologues])
    AW = cov @ J[:sig.size].T @ opt.spectral.row_weight_matrix(x)
    target = (AW * sig ** 2) @ AW.T
    cs = InternalCoordinateSet(x, opt.elems, opt._ic_use_dihedrals)
    B = np.asarray(cs.active_B_matrix(x), dtype=float)
    conv = np.array([1.0 if k == "bond" else np.degrees(1.0) for k in got["kinds"]])
    np.testing.assert_allclose(got["target_std"], np.sqrt(np.diag(B @ target @ B.T)) * conv,
                               rtol=1e-8)


# ── The config ───────────────────────────────────────────────────────────────

def test_the_config_key_is_validated_and_reaches_the_optimizer():
    from runner.run_from_config import build_optimizer_from_config
    from runner.usability import ConfigError, load_config, validate_config
    cfg = load_config(_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml")
    bad = copy.deepcopy(cfg)
    bad["model_error"] = {"correlated_weighting": "no"}
    with pytest.raises(ConfigError, match="correlated_weighting"):
        validate_config(bad)
    for flag in (False, True):
        c = copy.deepcopy(cfg)
        c["model_error"] = {"correlated_weighting": flag}
        validate_config(c)
        with contextlib.redirect_stdout(io.StringIO()):
            opt = build_optimizer_from_config(c, verbose=False, multistart=False)
        assert opt.correlated_data_weighting is flag
        assert (opt.spectral.correlated_weighting is not None) is flag


def test_a_held_correction_turns_it_on_through_the_pipeline():
    """The real path: corrections built from the Hessian are folded into the
    targets (apply_corrections_to_isotopologues), their sigma moves to
    sigma_systematic_constants, and the rows are marked -- which is what the
    weighting reads (a test that only set sigma_correction_constants missed
    that the pipeline never leaves one)."""
    from runner.run_from_config import build_optimizer_from_config
    from runner.usability import load_config
    cfg = load_config(_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml")
    with contextlib.redirect_stdout(io.StringIO()):
        opt = build_optimizer_from_config(cfg, verbose=False, multistart=False)
        assert not opt.spectral.whitening_active()      # nothing applied yet
        opt.run()
    for iso in opt.spectral.isotopologues:
        assert np.all(np.asarray(iso["vibrational_correction_rows"], dtype=bool))
    parts = opt.spectral.constant_error_parts()
    np.testing.assert_array_equal(parts["s_corr"], parts["s_model"])
    assert np.all(parts["s_corr"] > 0.0) and opt.spectral.whitening_active()
    cov, J, scale, extra = _pieces(opt)
    np.testing.assert_array_equal(extra, np.zeros_like(cov))


def test_the_apply_step_marks_only_vibrationally_corrected_rows():
    from backend.spectral.correction_models import parse_correction_table
    from backend.spectral.rovib_corrections import (
        apply_corrections_to_isotopologues, resolve_corrections)
    isos = [{"name": "p", "masses": MASSES["H2-16O"], "obs_constants": list(B0["H2-16O"]),
             "component_indices": [0, 1, 2], "sigma_constants": [0.2] * 3}]
    ctbl = parse_correction_table({"p": {"A": {"alpha_sum_mhz": 20.0, "sigma_mhz": 2.0},
                                         "B": {"alpha_sum_mhz": 10.0}}})
    targets = resolve_corrections(isos, correction_table=ctbl, mode="user_only",
                                  sigma_vib_fraction=0.0)
    new = apply_corrections_to_isotopologues(isos, targets)[0]
    # A stated sigma marks the row; a correction of unstated quality does not.
    assert new["vibrational_correction_rows"] == [True, False, False]


# ── Verify follow-ups (T-153) ────────────────────────────────────────────────

QC = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.4], [0.2, 0.4, 1.0]])


def test_the_component_correlation_couples_constant_types():
    """Q[comp_a, comp_b] scales every pair; within an isotopologue fully, across
    isotopologues times rho."""
    eng = _engine(_isos())
    eng.correlated_weighting = (RHO, QC)
    Sig, _parts = eng.weighting_covariance()
    s = np.tile(CORR, 3)
    # Row 0 is H2-16O's A, row 1 its B, row 4 D2-16O's B.
    assert Sig[0, 1] == pytest.approx(0.5 * s[0] * s[1])
    assert Sig[0, 4] == pytest.approx(0.5 * RHO * s[0] * s[1])
    assert Sig[1, 5] == pytest.approx(0.4 * RHO * s[1] * s[2])
    L = np.linalg.cholesky(Sig)
    x = _coords(0.96, 104.0)
    _J, r = eng.stacked(x)
    _Ju, ru = eng.stacked_unweighted(x)
    np.testing.assert_allclose(r, solve_triangular(L, ru, lower=True), rtol=1e-10)


def test_the_optimizer_hands_its_correlations_to_the_weights():
    opt = _fit(_isos(), systematic_isotopologue_correlation=0.5,
               systematic_component_correlation=QC.tolist())
    rho, Q = opt.spectral.correlated_weighting
    assert rho == 0.5
    np.testing.assert_array_equal(np.asarray(Q, dtype=float), QC)
    Sig, _p = opt.spectral.weighting_covariance()
    assert Sig[0, 3] == pytest.approx(0.5 * 30.0 * 30.0)          # A, across species
    assert Sig[0, 1] == pytest.approx(0.5 * 30.0 * 20.0)          # A-B, one species


def test_a_user_table_turns_it_on_at_construction():
    """A correction table given to the optimizer is applied before the engine
    is built: the mark has to pass the sanitizer and the engine's own copy."""
    isos = [{"name": n, "masses": MASSES[n], "obs_constants": list(B0[n]),
             "component_indices": [0, 1, 2], "sigma_constants": [0.2] * 3} for n in MASSES]
    table = {n: {"A": {"alpha_sum_mhz": 2000.0, "sigma_mhz": 300.0},
                 "B": {"alpha_sum_mhz": 900.0, "sigma_mhz": 150.0},
                 "C": {"alpha_sum_mhz": 600.0}} for n in MASSES}
    with contextlib.redirect_stdout(io.StringIO()):
        opt = MolecularOptimizer(elems=["O", "H", "H"], coords=_coords(), isotopologues=isos,
                                 quantum_backend="analytic_water", use_autoconfig=False,
                                 max_iter=3, quantum_prior_sigma_ang=0.02,
                                 correction_table=table, correction_mode="user_only",
                                 correction_sigma_vib_fraction=0.0)
    for iso in opt.spectral.isotopologues:
        assert list(iso["vibrational_correction_rows"]) == [True, True, False]
    parts = opt.spectral.constant_error_parts()
    np.testing.assert_allclose(parts["s_corr"], np.tile([300.0, 150.0, 0.0], 3))
    assert opt.spectral.whitening_active()


def test_an_uncorrected_row_keeps_the_gap_its_sigma_includes():
    """A species whose stated sigma includes the model error keeps all of it on
    its diagonal (sigma_eff), not its measurement part alone."""
    isos = _isos(corrected=("H2-16O",))
    for d in isos[1:]:
        d["sigma_measurement_constants"] = [0.2, 0.2, 0.2]
        d["sigma_constants"] = [5000.0, 3000.0, 2000.0]
    eng = _engine(isos, sigma_floor_rel=0.0)
    Sig, parts = eng.weighting_covariance()
    unc = parts["iso"] != 0
    assert np.all(parts["sig_eff"][unc] > 100.0 * parts["sig_meas"][unc])
    np.testing.assert_array_equal(np.diag(Sig)[unc], parts["sig_eff"][unc] ** 2)


def _marked(meas=0.2, sys_sig=(30.0, 20.0, 10.0)):
    out = []
    for n in MASSES:
        d = {"name": n, "masses": MASSES[n], "obs_constants": list(B0[n]),
             "component_indices": [0, 1, 2],
             "sigma_measurement_constants": [meas] * 3,
             "sigma_systematic_constants": list(sys_sig),
             "sigma_constants": list(np.hypot(meas, sys_sig)),
             "vibrational_correction_rows": [True, True, True]}
        out.append(d)
    return out


@pytest.mark.parametrize("source", ["marked", "stated", "rovib"])
def test_a_widening_rescale_scales_the_whole_weighting_covariance(source):
    """Under correlated weighting the chi-square rescale widens a corrected
    row's measurement part and its correction's sigma together (a Birge
    scale of Sigma_w); widening the measurement part alone left the shared
    part fixed, and the differences between isotopologues -- most of the
    chi-square -- widened by (f^2 - rho)/(1 - rho): chi2/nu 7.1 -> 0.06."""
    from backend.spectral.correction_models import RovibCorrection
    if source == "marked":
        isos = _marked()
    else:
        isos = _isos()
        if source == "rovib":
            for d in isos:
                d.pop("sigma_correction_constants")
                d["rovib_correction"] = RovibCorrection(
                    isotopologue=d["name"], sigma_delta_A=30.0, sigma_delta_B=20.0,
                    sigma_delta_C=10.0)
    eng = _engine(isos, sigma_floor_rel=0.0)
    before, _p = eng.weighting_covariance()
    eng.scale_sigma(2.5)
    after, _p = eng.weighting_covariance()
    np.testing.assert_allclose(after, 6.25 * before, rtol=1e-12)
    parts = eng.constant_error_parts()
    np.testing.assert_allclose(parts["s_corr"], 2.5 * np.tile(CORR, 3), rtol=1e-12)
    if source == "marked":
        for iso in eng.isotopologues:
            np.testing.assert_allclose(iso["sigma_constants"], np.hypot(
                iso["sigma_measurement_constants"], iso["sigma_systematic_constants"]), rtol=1e-12)


def test_a_tightening_rescale_never_lowers_a_correction_s_sigma():
    eng = _engine(_marked(meas=5.0), sigma_floor_rel=0.0)
    s0 = eng.constant_error_parts()["s_corr"].copy()
    eng.scale_sigma(0.5)
    parts = eng.constant_error_parts()
    np.testing.assert_array_equal(parts["s_corr"], s0)
    np.testing.assert_allclose(parts["sig_meas"], 2.5, rtol=1e-12)
    for iso in eng.isotopologues:
        np.testing.assert_allclose(iso["sigma_constants"], np.hypot(2.5, CORR), rtol=1e-12)


def test_off_the_rescale_is_the_old_rule():
    """Without whitening a widening goes to the measurement part, as before."""
    eng = SpectralEngine(copy.deepcopy(_marked()), sigma_floor_rel=0.0)
    eng.scale_sigma(2.0)
    for iso in eng.isotopologues:
        np.testing.assert_allclose(iso["sigma_systematic_constants"], CORR)
        np.testing.assert_allclose(
            iso["sigma_measurement_constants"],
            np.sqrt(4.0 * (0.2 ** 2 + np.square(CORR)) - np.square(CORR)), rtol=1e-12)


def test_the_rescaled_fit_lands_in_the_band():
    """The verifier's case: three species, corrections with stated sigmas
    (15000/7500/5000 MHz), measurement 0.2 MHz, one rescale pass."""
    names = tuple(MASSES)
    isos = [{"name": n, "masses": MASSES[n], "obs_constants": list(B0[n]),
             "component_indices": [0, 1, 2], "sigma_constants": [0.2] * 3} for n in names]
    table = {n: {"A": {"alpha_sum_mhz": 2000.0, "sigma_mhz": 15000.0},
                 "B": {"alpha_sum_mhz": 900.0, "sigma_mhz": 7500.0},
                 "C": {"alpha_sum_mhz": 600.0, "sigma_mhz": 5000.0}} for n in names}
    kw = dict(correction_table=table, correction_mode="user_only",
              correction_sigma_vib_fraction=0.0, sigma_floor_rel=0.0,
              chi2_rescale_max_passes=1, max_iter=30)
    base = _fit(copy.deepcopy(isos), **kw)
    first = base.reduced_chi_square()
    assert base.spectral.whitening_active() and first > 4.0
    opt = _fit(copy.deepcopy(isos), chi2_rescale=True, **kw)
    (check,) = opt.chi2_rescale_checks
    assert check["outcome"] == "refit"
    assert 0.5 < opt.reduced_chi_square() < 2.0


def test_a_mark_carried_in_with_the_input_is_dropped():
    """vibrational_correction_rows records what this fit applied; one fed back
    in with a previous fit's isotopologues does not turn the weighting on."""
    isos = _marked()
    opt = _fit(isos)
    assert not opt.spectral.whitening_active()
    assert all("vibrational_correction_rows" not in iso for iso in opt.spectral.isotopologues)


def test_each_start_records_its_own_weighted_jacobian(tmp_path, monkeypatch):
    """For the report's identifiability table: the fit's weighting at its
    answer, which an engine rebuilt from the snapshot does not have."""
    import backend.multistart as MS
    from runner.run_generic import build_run_inputs
    from runner.usability import load_config
    cfg = load_config(_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml")
    with contextlib.redirect_stdout(io.StringIO()):
        inputs = build_run_inputs(cfg, verbose=False)
    seen = []

    class Spy(MolecularOptimizer):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen.append(self)
    monkeypatch.setattr(MS, "MolecularOptimizer", Spy)
    payload = {"idx": 1, "coords": inputs["starts"][0], "elems": inputs["elems"],
               "isotopologues": inputs["isotopologues"],
               "optimizer_kwargs": {**inputs["optimizer_kwargs"], "base_workdir": str(tmp_path)},
               "refresh_hessian": False}
    with contextlib.redirect_stdout(io.StringIO()):
        res = MS._run_one_start(payload)
    (opt,) = seen
    assert opt.spectral.whitening_active()
    J, _r = opt.spectral.stacked(res["coords"])
    np.testing.assert_array_equal(res["spectral_jacobian_at_answer"], J)


# ── The floor on the total (correlated_floor "total", T-155) ────────────────

def _total(isos, **kw):
    eng = _engine(isos, **kw)
    eng.correlated_floor = "total"
    return eng


@pytest.mark.parametrize("source", ["marked", "stated"])
def test_with_the_floor_on_the_total_the_diagonal_is_sigma_eff(source):
    """Water's constants are 145-836 GHz, so the 0.1% floor (145-836 MHz)
    binds over the 10-30 MHz corrections: "measurement" weighs each row at
    floor^2 + s^2 and the isotopologue differences at floor^2 + (1 - rho) s^2;
    "total" at floor^2 and floor^2 - rho s^2. The shared part is the same."""
    isos = _marked() if source == "marked" else _isos()
    meas_mode = _engine(isos)
    tot = _total(isos)
    Sm, pm = meas_mode.weighting_covariance()
    St, pt = tot.weighting_covariance()
    s = pt["s_corr"]
    assert np.all(s > 0.0) and np.all(pt["sig_eff"] > 1.5 * s)   # the floor binds
    np.testing.assert_allclose(np.diag(St), pt["sig_eff"] ** 2, rtol=1e-12)
    np.testing.assert_allclose(np.diag(Sm), pm["sig_meas"] ** 2 + s ** 2, rtol=1e-12)
    off = ~np.eye(s.size, dtype=bool)
    np.testing.assert_array_equal(St[off], Sm[off])
    np.testing.assert_allclose(St, _by_hand(tot), rtol=1e-12)
    # Same constant type, two isotopologues: the difference's variance.
    a, b = 0, 3
    var_t = St[a, a] + St[b, b] - 2 * St[a, b]
    assert var_t == pytest.approx(pt["sig_eff"][a] ** 2 + pt["sig_eff"][b] ** 2
                                  - 2 * RHO * s[a] * s[b], rel=1e-12)
    assert var_t < Sm[a, a] + Sm[b, b] - 2 * Sm[a, b]


def test_where_no_floor_binds_the_two_placements_agree():
    """sigma_eff = hypot(meas, s) there, so what the total leaves over s is
    the measurement part itself."""
    isos = _marked()
    Sm, _ = _engine(isos, sigma_floor_rel=0.0).weighting_covariance()
    St, _ = _total(isos, sigma_floor_rel=0.0).weighting_covariance()
    np.testing.assert_allclose(St, Sm, rtol=1e-12)


def test_the_floor_placement_needs_correlated_weighting():
    """Without correlated weighting the parts -- and the reported
    covariance built from them -- are the old ones."""
    isos = _marked()
    ref = SpectralEngine(copy.deepcopy(isos)).constant_error_parts()
    eng = SpectralEngine(copy.deepcopy(isos))
    eng.correlated_floor = "total"
    got = eng.constant_error_parts()
    for k in ref:
        np.testing.assert_array_equal(got[k], ref[k])


@pytest.mark.parametrize("source", ["marked", "stated", "rovib"])
def test_with_the_floor_on_the_total_a_widening_scales_the_covariance(source):
    """With the floor binding, scaling the stated measurement part leaves the
    row at the floor while s grows by f, so the differences' variance
    sig_eff^2 - rho s^2 would shrink under a widening. The row's whole sigma
    goes to f sig_eff instead: Sigma -> f^2 Sigma."""
    from backend.spectral.correction_models import RovibCorrection
    if source == "marked":
        isos = _marked()
    else:
        isos = _isos()
        if source == "rovib":
            for d in isos:
                d.pop("sigma_correction_constants")
                d["rovib_correction"] = RovibCorrection(
                    isotopologue=d["name"], sigma_delta_A=30.0, sigma_delta_B=20.0,
                    sigma_delta_C=10.0)
    eng = _total(isos)
    before, p0 = eng.weighting_covariance()
    assert np.all(p0["sig_eff"] > 1.5 * p0["s_corr"])               # the floor binds
    eng.scale_sigma(2.5)
    after, p1 = eng.weighting_covariance()
    np.testing.assert_allclose(after, 6.25 * before, rtol=1e-12)
    np.testing.assert_allclose(p1["s_corr"], 2.5 * p0["s_corr"], rtol=1e-12)
    np.testing.assert_allclose(p1["sig_meas"], 2.5 * p0["sig_meas"], rtol=1e-12)


def test_with_the_floor_on_the_total_a_tightening_stops_at_the_floor():
    eng = _total(_marked(meas=5.0))
    before, p0 = eng.weighting_covariance()
    eng.scale_sigma(0.5)
    after, p1 = eng.weighting_covariance()
    np.testing.assert_array_equal(p1["s_corr"], p0["s_corr"])
    np.testing.assert_allclose(np.diag(after), np.diag(before), rtol=1e-12)
    floor = 1e-3 * np.concatenate([np.abs(B0[n]) for n in MASSES])
    np.testing.assert_allclose(p1["sig_eff"], floor, rtol=1e-12)


def test_the_optimizer_takes_the_floor_placement():
    meas = _fit(_isos())
    tot = _fit(_isos(), correlated_floor="total")
    assert meas.spectral.correlated_floor == "measurement"               # the default (D-299)
    assert tot.spectral.correlated_floor == "total"
    assert SpectralEngine(copy.deepcopy(_isos())).correlated_floor == "measurement"
    assert np.max(np.abs(tot.coords - meas.coords)) > 1e-8
    # The weights are still the reported error model: nothing is added.
    cov, J, scale, extra = _pieces(tot)
    np.testing.assert_array_equal(extra, np.zeros_like(cov))
    np.testing.assert_allclose(tot.constant_error_covariance(),
                               tot.spectral.weighting_covariance()[0], rtol=1e-12)
    with pytest.raises(ValueError, match="correlated_floor"):
        _fit(_isos(), correlated_floor="both")


def test_the_floor_config_key_is_validated_and_reaches_the_optimizer():
    from runner.run_from_config import build_optimizer_from_config
    from runner.usability import ConfigError, load_config, validate_config
    cfg = load_config(_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml")
    bad = copy.deepcopy(cfg)
    bad["model_error"] = {"correlated_floor": "independent"}
    with pytest.raises(ConfigError, match="correlated_floor"):
        validate_config(bad)
    for place in ("measurement", "total"):
        c = copy.deepcopy(cfg)
        c["model_error"] = {"correlated_floor": place}
        validate_config(c)
        with contextlib.redirect_stdout(io.StringIO()):
            opt = build_optimizer_from_config(c, verbose=False, multistart=False)
        assert opt.spectral.correlated_floor == place


# ── The plateau test watches what the step minimises (T-155) ─────────────────

def _hist(wrms, freq):
    return [{"wrms": float(w), "freq_rms": float(f)} for w, f in zip(wrms, freq)]


def test_under_whitening_the_plateau_is_judged_on_the_weighted_rms():
    """Pyrimidine's arm-1 stop: the MHz RMS flat to well inside conv_freq
    while the weighted RMS still falls ~3% per 10 iterations."""
    opt = _fit(_isos())
    assert opt.spectral.whitening_active()
    freq_flat = 43.0 + 0.01 * np.arange(10)
    falling = 47.6 * 0.997 ** np.arange(10)
    assert not opt._plateau_flat(_hist(falling, freq_flat))
    settled = 0.6444 * (1.0 + 0.0009 * np.linspace(1.0, 0.0, 10))
    assert opt._plateau_flat(_hist(settled, 1e3 * np.arange(10)))   # MHz not read
    edge = 0.5 * (1.0 + np.r_[opt.conv_wrms_rel, np.zeros(9)])
    assert opt._plateau_flat(_hist(edge, freq_flat))
    over = 0.5 * (1.0 + np.r_[1.01 * opt.conv_wrms_rel, np.zeros(9)])
    assert not opt._plateau_flat(_hist(over, freq_flat))
    assert opt._plateau_flat(_hist(np.zeros(10), freq_flat))           # an exact fit


def test_rows_weighted_on_their_own_keep_the_mhz_plateau():
    opt = _fit(_isos(), correlated_data_weighting=False)
    assert not opt.spectral.whitening_active()
    falling = 47.6 * 0.97 ** np.arange(10)
    assert opt._plateau_flat(_hist(falling, 43.0 + 0.09 * np.arange(10)))
    assert not opt._plateau_flat(_hist(np.ones(10), 43.0 + 0.2 * np.arange(10)))


# ── Gaps the T-155 mutation pass found ───────────────────────────────────────

def test_with_the_floor_on_the_total_an_uncorrected_row_keeps_its_parts():
    """A row without a correction carries its model error (here the 1%
    systematic in its weight) as before: only corrected rows change."""
    isos = _isos(corrected=("H2-16O",), systematic=True)
    ref = _engine(isos, systematic_in_weighting=True).constant_error_parts()
    got = _total(isos, systematic_in_weighting=True).constant_error_parts()
    unc = ref["s_corr"] == 0.0
    assert unc.any() and np.all(ref["sig_eff"][unc] > 2.0 * ref["sig_meas"][unc])
    np.testing.assert_array_equal(got["sig_meas"][unc], ref["sig_meas"][unc])
    assert np.all(got["sig_meas"][~unc] < ref["sig_meas"][~unc])


def test_with_the_floor_on_the_total_a_row_keeps_its_stated_measurement_sigma():
    """resolve_corrections can leave sigma_constants equal to the correction's
    sigma on a measurement-only input, below hypot(measurement, s): what the
    total leaves over s is then 0, and with rho = 1 the covariance was
    singular. The stated measurement sigma is kept instead -- the
    measurement placement's answer where no floor binds."""
    isos = _marked()
    for d in isos:
        d["sigma_constants"] = list(CORR)                      # == s, below hypot(0.2, s)
    m = _engine(isos, sigma_floor_rel=0.0)
    t = _total(isos, sigma_floor_rel=0.0)
    np.testing.assert_allclose(t.constant_error_parts()["sig_meas"], 0.2, rtol=1e-12)
    np.testing.assert_allclose(t.weighting_covariance()[0], m.weighting_covariance()[0], rtol=1e-12)
    for eng in (_total(isos, sigma_floor_rel=0.0), _total(_isos(), sigma_floor_rel=0.0,
                                                          sigma_cap_mhz=15.0)):
        eng.correlated_weighting = (1.0, None)
        assert np.all(np.isfinite(eng._weighting_factor()))


@pytest.mark.parametrize("why", ["robust", "component weight"])
def test_where_the_weights_cannot_be_correlated_the_floor_placement_does_nothing(why):
    kw = {"robust_loss": "huber"} if why == "robust" else {"component_weight_map": {0: 0.5}}
    ref = _engine(_isos(), **kw).constant_error_parts()
    got = _total(_isos(), **kw).constant_error_parts()
    for k in ref:
        np.testing.assert_array_equal(got[k], ref[k])


def test_with_the_floor_on_the_total_a_tightening_goes_to_the_measurement_part():
    """No floor binding: the measurement part tightens, s stays, as under
    the measurement placement."""
    eng = _total(_marked(meas=5.0), sigma_floor_rel=0.0)
    eng.scale_sigma(0.5)
    parts = eng.constant_error_parts()
    np.testing.assert_allclose(parts["sig_meas"], 2.5, rtol=1e-12)
    np.testing.assert_allclose(parts["s_corr"], np.tile(CORR, 3), rtol=1e-12)
    for iso in eng.isotopologues:
        np.testing.assert_allclose(iso["sigma_constants"], np.hypot(2.5, CORR), rtol=1e-12)


def test_with_the_floor_on_the_total_a_widening_then_a_tightening_compose():
    eng = _total(_marked())
    S0, p0 = eng.weighting_covariance()
    ind, s = p0["sig_meas"], p0["s_corr"]
    eng.scale_sigma(2.5)
    eng.scale_sigma(0.5)
    S2, p2 = eng.weighting_covariance()
    np.testing.assert_allclose(p2["s_corr"], 2.5 * s, rtol=1e-12)
    np.testing.assert_allclose(np.diag(S2), (1.25 * ind) ** 2 + (2.5 * s) ** 2, rtol=1e-12)


def test_the_measurement_placement_widening_is_unchanged():
    """Measurement placement, floor binding: the floored measurement part
    stays at the floor and s widens -- the D-292 rule, pinned."""
    eng = _engine(_marked())
    _S0, p0 = eng.weighting_covariance()
    eng.scale_sigma(2.5)
    S1, p1 = eng.weighting_covariance()
    floor = 1e-3 * np.concatenate([np.abs(B0[n]) for n in MASSES])
    np.testing.assert_allclose(p1["sig_meas"], floor, rtol=1e-12)
    np.testing.assert_allclose(np.diag(S1), floor ** 2 + (2.5 * p0["s_corr"]) ** 2, rtol=1e-12)


def test_a_robust_fit_keeps_the_mhz_plateau():
    opt = _fit(_isos(), robust_loss="huber")
    assert opt.spectral.correlated_weighting is not None and not opt.spectral.whitening_active()
    falling = 47.6 * 0.97 ** np.arange(10)
    assert opt._plateau_flat(_hist(falling, 43.0 + 0.09 * np.arange(10)))


@pytest.mark.parametrize("bad", [-1e-3, float("nan"), float("inf")])
def test_the_weighted_plateau_tolerance_is_checked(bad):
    with pytest.raises(ValueError, match="conv_wrms_rel"):
        _fit(_isos(), conv_wrms_rel=bad)


# ── correlated_floor "spread" (T-158) ───────────────────────────────────────

# Vibrational corrections applied per isotopologue (MHz), A/B/C. Their
# population sd across the three isotopologues: A 40.82, B 8.165, C 2.625.
DELTA = {"H2-16O": [-400.0, 100.0, 50.0], "D2-16O": [-300.0, 120.0, 55.0],
         "HD-16O": [-350.0, 110.0, 49.0]}
SPREAD = np.array([np.std([DELTA[n][c] for n in MASSES]) for c in range(3)])


def _spread(isos, **kw):
    eng = _engine(isos, **kw)
    eng.correlated_floor = "spread"
    return eng


def _with_deltas(source):
    from backend.spectral.correction_models import RovibCorrection
    if source == "marked":
        isos = _marked()
        for d in isos:
            d["vibrational_correction_mhz"] = list(DELTA[d["name"]])
    else:
        isos = _isos()
        for d in isos:
            if source == "rovib":
                d.pop("sigma_correction_constants")
                a, b, c = DELTA[d["name"]]
                d["rovib_correction"] = RovibCorrection(
                    isotopologue=d["name"], delta_vib_A=a, delta_vib_B=b, delta_vib_C=c,
                    sigma_delta_A=30.0, sigma_delta_B=20.0, sigma_delta_C=10.0)
            else:
                d["delta_total_constants"] = list(DELTA[d["name"]])
    return isos


@pytest.mark.parametrize("source", ["marked", "stated", "rovib"])
def test_spread_sizes_the_independent_part_from_the_corrections(source):
    """With no floor binding, "total" leaves the measurement sigma (0.2 MHz)
    independent; "spread" raises a corrected row's independent part to the
    sd across isotopologues of the corrections applied to its constant type.
    The shared part, s R s, is untouched."""
    isos = _with_deltas(source)
    tot, spr = _total(isos, sigma_floor_rel=0.0), _spread(isos, sigma_floor_rel=0.0)
    St, pt = tot.weighting_covariance()
    Ss, ps = spr.weighting_covariance()
    np.testing.assert_allclose(pt["sig_meas"], 0.2, rtol=1e-12)
    np.testing.assert_allclose(ps["sig_meas"], np.tile(SPREAD, 3), rtol=1e-12)
    np.testing.assert_allclose(np.diag(Ss), np.tile(SPREAD, 3) ** 2 + ps["s_corr"] ** 2, rtol=1e-12)
    off = ~np.eye(St.shape[0], dtype=bool)
    np.testing.assert_array_equal(Ss[off], St[off])
    np.testing.assert_allclose(Ss, _by_hand(spr), rtol=1e-12)
    for k in ("sig_eff", "s_corr", "comp", "iso"):
        np.testing.assert_array_equal(ps[k], pt[k])


def test_spread_never_goes_below_total():
    """Water's 0.1% floor (145-836 MHz) is far above these spreads, so what
    the total leaves over s already exceeds them: "spread" is "total"."""
    isos = _with_deltas("marked")
    St, pt = _total(isos).weighting_covariance()
    Ss, ps = _spread(isos).weighting_covariance()
    assert np.all(pt["sig_meas"] > np.tile(SPREAD, 3))
    np.testing.assert_array_equal(Ss, St)


def test_spread_needs_two_corrected_isotopologues_of_a_type():
    """One isotopologue carries no spread; an uncorrected row or an unknown
    correction joins no group."""
    one = [d for d in _with_deltas("marked") if d["name"] == "H2-16O"]
    np.testing.assert_array_equal(_spread(one, sigma_floor_rel=0.0).weighting_covariance()[0],
                                  _total(one, sigma_floor_rel=0.0).weighting_covariance()[0])
    isos = _with_deltas("marked")
    isos[2]["vibrational_correction_mhz"] = [np.nan] * 3          # HD: correction value unknown
    ps = _spread(isos, sigma_floor_rel=0.0).weighting_covariance()[1]
    two = np.array([np.std([DELTA[n][c] for n in ("H2-16O", "D2-16O")]) for c in range(3)])
    np.testing.assert_allclose(ps["sig_meas"], np.tile(two, 3), rtol=1e-12)   # HD still corrected


def test_spread_needs_correlated_weighting_and_plain_weights():
    isos = _with_deltas("marked")
    ref = SpectralEngine(copy.deepcopy(isos), sigma_floor_rel=0.0).constant_error_parts()
    eng = SpectralEngine(copy.deepcopy(isos), sigma_floor_rel=0.0)
    eng.correlated_floor = "spread"
    got = eng.constant_error_parts()
    for k in ref:
        np.testing.assert_array_equal(got[k], ref[k])
    rob = _spread(isos, sigma_floor_rel=0.0, robust_loss="huber")
    assert rob.weighting_covariance() is None
    np.testing.assert_allclose(rob.constant_error_parts()["sig_meas"], 0.2, rtol=1e-12)


@pytest.mark.parametrize("source", ["marked", "stated", "rovib"])
def test_under_spread_a_widening_scales_the_covariance(source):
    isos = _with_deltas(source)
    if source == "marked":
        for d in isos:
            d["sigma_measurement_constants"] = [0.2] * 3
    eng = _spread(isos, sigma_floor_rel=0.0)
    before, p0 = eng.weighting_covariance()
    assert np.all(p0["sig_meas"] > 1.0)                                 # the spread binds
    eng.scale_sigma(2.5)
    after, p1 = eng.weighting_covariance()
    np.testing.assert_allclose(after, 6.25 * before, rtol=1e-12)


def test_under_spread_a_tightening_never_lowers_the_spread():
    eng = _spread(_with_deltas("marked"), sigma_floor_rel=0.0)
    _b, p0 = eng.weighting_covariance()
    eng.scale_sigma(0.5)
    _a, p1 = eng.weighting_covariance()
    np.testing.assert_allclose(p1["sig_meas"], p0["sig_meas"], rtol=1e-12)
    np.testing.assert_allclose(p1["s_corr"], p0["s_corr"], rtol=1e-12)


def test_the_apply_step_records_the_vibrational_correction_per_row():
    from backend.spectral.correction_models import parse_correction_table
    from backend.spectral.rovib_corrections import (
        _is_vibrational, apply_corrections_to_isotopologues, resolve_corrections)
    isos = [{"name": "p", "masses": MASSES["H2-16O"], "obs_constants": list(B0["H2-16O"]),
             "component_indices": [0, 1, 2], "sigma_constants": [0.2] * 3}]
    ctbl = parse_correction_table({"p": {"A": {"alpha_sum_mhz": 20.0, "sigma_mhz": 2.0},
                                         "B": {"alpha_sum_mhz": 10.0}}})
    targets = resolve_corrections(isos, correction_table=ctbl, mode="user_only",
                                  sigma_vib_fraction=0.0)
    new = apply_corrections_to_isotopologues(isos, targets)[0]
    t_a = next(t for t in targets if t.component_index == 0)
    want_a = sum(r.delta_mhz for r in t_a.correction_records if _is_vibrational(r))
    assert want_a != 0.0
    got = np.asarray(new["vibrational_correction_mhz"], dtype=float)
    assert got[0] == pytest.approx(want_a)
    assert got[0] == pytest.approx(new["obs_constants"][0] - B0["H2-16O"][0])
    assert np.isnan(got[1]) and np.isnan(got[2])                    # unmarked rows


def test_the_optimizer_and_config_take_spread():
    opt = _fit(_isos(), correlated_floor="spread")
    assert opt.spectral.correlated_floor == "spread"
    from runner.run_from_config import build_optimizer_from_config
    from runner.usability import load_config, validate_config
    cfg = load_config(_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml")
    cfg["model_error"] = {"correlated_floor": "spread"}
    validate_config(cfg)
    with contextlib.redirect_stdout(io.StringIO()):
        o = build_optimizer_from_config(cfg, verbose=False, multistart=False)
    assert o.spectral.correlated_floor == "spread"


def test_a_recorded_correction_carried_in_with_the_input_is_dropped():
    """Like the row marks: the values are this fit's own record."""
    isos = _isos()
    for d in isos:
        d["vibrational_correction_mhz"] = [1e6, 1e6, 1e6]
    opt = _fit(isos, correlated_floor="spread")
    assert all("vibrational_correction_mhz" not in d for d in opt.spectral.isotopologues)


# ── "spread" through the optimizer, and the verify's surviving mutants ──────

WATER_TABLE = {n: {"A": {"alpha_sum_mhz": 2000.0 + 300 * i, "sigma_mhz": 300.0},
                   "B": {"alpha_sum_mhz": 900.0 - 50 * i, "sigma_mhz": 150.0}}
               for i, n in enumerate(MASSES)}


def _table_fit(floor):
    return _fit(_isos(corrected=()), correction_table=WATER_TABLE, correction_mode="user_only",
                correction_sigma_vib_fraction=0.0, sigma_floor_rel=0.0, correlated_floor=floor)


def test_spread_reaches_the_corrections_on_the_optimizer_path():
    """The optimizer attaches a RovibCorrection to every isotopologue, and
    after the apply step its alpha is zero: read first, it gave every
    isotopologue a correction of 0 and "spread" was "total" (T-158 verify)."""
    tot, spr = _table_fit("total"), _table_fit("spread")
    sp = spr.spectral
    rec = np.array([np.asarray(i["vibrational_correction_mhz"], dtype=float) for i in sp.isotopologues])
    assert np.all(np.isfinite(rec[:, :2])) and np.all(np.isnan(rec[:, 2]))
    for i in sp.isotopologues:
        np.testing.assert_array_equal(sp._correction_delta(i, 3)[:2],
                                      np.asarray(i["vibrational_correction_mhz"])[:2])
    sd = np.std(rec[:, :2], axis=0)
    assert np.all(sd > 10.0)
    ps, pt = sp.constant_error_parts(), tot.spectral.constant_error_parts()
    for c in (0, 1):
        on = (ps["comp"] == c) & (ps["s_corr"] > 0.0)
        assert on.sum() == 3
        np.testing.assert_allclose(ps["sig_meas"][on], np.maximum(pt["sig_meas"][on], sd[c]), rtol=1e-12)
    assert not np.array_equal(sp.weighting_covariance()[0], tot.spectral.weighting_covariance()[0])


def _harmonic_three(floor):
    from runner.run_from_config import build_optimizer_from_config
    from runner.usability import load_config, validate_config
    cfg = load_config(_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml")
    h2o = cfg["isotopologues"][0]
    cfg["isotopologues"] = [h2o] + [dict(h2o, name=n, masses=MASSES[n], obs_b0_mhz=B0[n])
                                    for n in ("D2-16O", "HD-16O")]
    cfg["model_error"] = {"correlated_floor": floor, "correlated_weighting": True}
    validate_config(cfg)
    with contextlib.redirect_stdout(io.StringIO()):
        opt = build_optimizer_from_config(cfg, verbose=False, multistart=False)
        opt.run()
    return opt


def test_spread_on_the_harmonic_config_path_and_its_reapply():
    tot, spr = _harmonic_three("total"), _harmonic_three("spread")
    sp = spr.spectral
    ps, pt = sp.constant_error_parts(), tot.spectral.constant_error_parts()
    rec = np.concatenate([np.asarray(i["vibrational_correction_mhz"], dtype=float)
                          for i in sp.isotopologues])
    raised = False
    for c in range(3):
        on = (ps["comp"] == c) & (ps["s_corr"] > 0.0)
        known = on & np.isfinite(rec)
        if known.sum() < 2:
            continue
        want = np.maximum(pt["sig_meas"][on], np.std(rec[known]))
        np.testing.assert_allclose(ps["sig_meas"][on], want, rtol=1e-9)
        raised |= bool(np.any(want > pt["sig_meas"][on]))
    assert raised
    # Re-applying the corrections rewrites the record and drops a widening's.
    for i in sp.isotopologues:
        i["correction_spread_scale"] = 3.0
        i["vibrational_correction_mhz"] = np.full(3, 1e9)
    with contextlib.redirect_stdout(io.StringIO()):
        spr._apply_harmonic_alpha_corrections()
    for i in sp.isotopologues:
        assert "correction_spread_scale" not in i
        assert np.nanmax(np.abs(np.asarray(i["vibrational_correction_mhz"], dtype=float))) < 1e8


def test_the_optimizer_drops_a_carried_in_spread_scale():
    isos = _isos()
    for d in isos:
        d["correction_spread_scale"] = 7.0
    opt = _fit(isos, correlated_floor="spread")
    assert all("correction_spread_scale" not in d for d in opt.spectral.isotopologues)


def test_an_uncorrected_isotopologue_joins_no_spread_group():
    isos = _with_deltas("marked")
    isos[2]["vibrational_correction_rows"] = [False] * 3                 # HD: no correction applied
    isos[2]["sigma_systematic_constants"] = [0.0] * 3
    ps = _spread(isos, sigma_floor_rel=0.0).weighting_covariance()[1]
    two = np.array([np.std([DELTA[n][c] for n in ("H2-16O", "D2-16O")]) for c in range(3)])
    np.testing.assert_allclose(ps["sig_meas"][:6], np.tile(two, 2), rtol=1e-12)
    assert np.all(ps["s_corr"][6:] == 0.0)
    assert np.all(ps["sig_meas"][6:] < 1.0)


def test_an_infinite_correction_is_unknown():
    isos = _with_deltas("marked")
    isos[2]["vibrational_correction_mhz"] = [np.inf, -np.inf, np.inf]
    ps = _spread(isos, sigma_floor_rel=0.0).weighting_covariance()[1]
    two = np.array([np.std([DELTA[n][c] for n in ("H2-16O", "D2-16O")]) for c in range(3)])
    assert np.all(np.isfinite(ps["sig_meas"]))
    np.testing.assert_allclose(ps["sig_meas"], np.tile(two, 3), rtol=1e-12)


@pytest.mark.parametrize("source", ["marked", "stated", "rovib"])
def test_under_spread_widenings_compound(source):
    isos = _with_deltas(source)
    eng = _spread(isos, sigma_floor_rel=0.0)
    before, p0 = eng.weighting_covariance()
    assert np.all(p0["sig_meas"] > 1.0)
    eng.scale_sigma(2.0)
    eng.scale_sigma(1.5)
    after, _p = eng.weighting_covariance()
    np.testing.assert_allclose(after, 9.0 * before, rtol=1e-12)


def test_the_recorded_correction_comes_before_the_other_sources():
    from backend.spectral.correction_models import RovibCorrection
    isos = _with_deltas("marked")
    for d in isos:
        d["delta_total_constants"] = [0.0, 0.0, 0.0]
        d["rovib_correction"] = RovibCorrection(isotopologue=d["name"], alpha_A=0.0, alpha_B=0.0,
                                                alpha_C=0.0)
    ps = _spread(isos, sigma_floor_rel=0.0).weighting_covariance()[1]
    np.testing.assert_allclose(ps["sig_meas"], np.tile(SPREAD, 3), rtol=1e-12)


def test_a_rovib_correction_gives_its_vibrational_part_only():
    from backend.spectral.correction_models import RovibCorrection
    isos = _with_deltas("rovib")
    for i, d in enumerate(isos):
        d["rovib_correction"] = dataclasses.replace(
            d["rovib_correction"], delta_elec_A=100.0 * i, delta_bob_B=-40.0 * i)
    ps = _spread(isos, sigma_floor_rel=0.0).weighting_covariance()[1]
    np.testing.assert_allclose(ps["sig_meas"], np.tile(SPREAD, 3), rtol=1e-12)
    assert isinstance(isos[0]["rovib_correction"], RovibCorrection)


def test_a_record_of_the_wrong_length_is_ignored():
    isos = _with_deltas("marked")
    isos[0]["vibrational_correction_mhz"] = [1.0, 2.0]
    eng = _spread(isos, sigma_floor_rel=0.0)
    ps = eng.weighting_covariance()[1]
    two = np.array([np.std([DELTA[n][c] for n in ("D2-16O", "HD-16O")]) for c in range(3)])
    np.testing.assert_allclose(ps["sig_meas"], np.tile(two, 3), rtol=1e-12)


def test_the_engine_slices_the_record_with_the_components():
    """A reordered subset of components: the record is sliced like any
    per-row field (checked against sigma_systematic_constants given the
    same values)."""
    d = {"name": "p", "masses": MASSES["H2-16O"], "obs_constants": [B0["H2-16O"][2], B0["H2-16O"][1]],
         "component_indices": [2, 1], "sigma_constants": [0.2, 0.2],
         "vibrational_correction_mhz": [55.0, 120.0], "sigma_systematic_constants": [55.0, 120.0]}
    eng = SpectralEngine([d])
    got = eng.isotopologues[0]
    np.testing.assert_array_equal(np.asarray(got["vibrational_correction_mhz"], dtype=float),
                                  np.asarray(got["sigma_systematic_constants"], dtype=float))


def test_the_apply_step_records_only_the_vibrational_records():
    from backend.spectral.rovib_corrections import (
        CorrectedSpectralTarget, CorrectionRecord, apply_corrections_to_isotopologues)
    isos = [{"name": "p", "masses": MASSES["H2-16O"], "obs_constants": list(B0["H2-16O"]),
             "component_indices": [0, 1, 2], "sigma_constants": [0.2] * 3}]
    recs = [CorrectionRecord("p", "A", 10.0, 1.0, "user", "VPT2"),
            CorrectionRecord("p", "A", 5.0, 0.5, "user", "elec")]
    t = CorrectedSpectralTarget("p", "A", 0, B0["H2-16O"][0], 0.2, B0["H2-16O"][0] + 15.0, 1.2, recs)
    new = apply_corrections_to_isotopologues(isos, [t])[0]
    assert new["vibrational_correction_mhz"][0] == pytest.approx(10.0)


def test_the_config_rejects_an_unknown_placement():
    from runner.usability import ConfigError, load_config, validate_config
    cfg = load_config(_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml")
    cfg["model_error"] = {"correlated_floor": "spred"}
    with pytest.raises(ConfigError, match="correlated_floor"):
        validate_config(cfg)


def test_delta_vib_comes_before_delta_total():
    """delta_total_constants carries the electronic and BOB terms too."""
    isos = _isos()
    for i, d in enumerate(isos):
        d["delta_vib_constants"] = list(DELTA[d["name"]])
        d["delta_total_constants"] = list(np.asarray(DELTA[d["name"]]) + [90.0 * i, -35.0 * i, 12.0 * i])
    ps = _spread(isos, sigma_floor_rel=0.0).weighting_covariance()[1]
    np.testing.assert_allclose(ps["sig_meas"], np.tile(SPREAD, 3), rtol=1e-12)
