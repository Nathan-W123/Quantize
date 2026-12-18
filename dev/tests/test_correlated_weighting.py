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
    eng = SpectralEngine(copy.deepcopy(isos), **kw)
    eng.correlated_weighting = (RHO, None)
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
