"""Centrifugal-distortion rows: their sign, the default path, the bootstrap.

Measured before (water on the analytic surface, H2O + D2O, observed
distortion constants 5% off the model's own prediction, 2% sigma, CD
fitting on):

* With the default sanitizer the cd_observed blocks were dropped, so the
  fit had no distortion rows at all and fit_cd_constants did nothing --
  silently, since the "no cd_observed" warning reads the raw isotopologues.
* With the sanitizer off the rows were stacked as predicted minus observed
  against J = d(predicted)/dx, so -J^T r was the gradient of -1/2 |r_cd|^2
  (cosine -1.0000 against finite differences): the fit was pushed away from
  the observed constants (weighted residual 7.25 -> 7.71), stopped 1.29
  widths from its own optimum, and 35 of 40 error-model refits were refused.
* The error-model and rto draws left the observed distortion constants
  alone while the analytic target counted their precision.

After: rows on the default path, cosine +1.0000, the fit 7e-5 widths from
its optimum (residual 7.25 -> 7.07), 40 of 40 refits usable.
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
from copy import deepcopy
import pytest

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
from backend.quantize import MolecularOptimizer  # noqa: E402
from backend.spectral.centrifugal_distortion import CD_NAMES, compute_cd_constants  # noqa: E402
from backend.uncertainty_v2.bootstrap import BootstrapEngine  # noqa: E402
from backend.uncertainty_v2.models import BootstrapConfig  # noqa: E402
from backend.uncertainty_v2.resampling import resample_cd_observed  # noqa: E402

M_O, M_H, M_D = 15.9949146196, 1.00782503207, 2.0141017778
SPEC = (("H2-16O", [M_O, M_H, M_H], [835840.29, 435351.72, 278138.70]),
        ("D2-16O", [M_O, M_D, M_D], [462324.0, 218038.0, 145258.0]))


def _x0(r=0.95785, deg=104.508):
    th = np.radians(deg)
    return np.array([[0.0, 0.0, 0.0], [r * np.sin(th / 2), r * np.cos(th / 2), 0.0],
                     [-r * np.sin(th / 2), r * np.cos(th / 2), 0.0]])


def _isos(cd=None):
    out = []
    for name, m, b in SPEC:
        d = {"name": name, "masses": m, "obs_constants": list(b), "sigma_constants": [0.2] * 3,
             "sigma_systematic_constants": list(0.024 * np.asarray(b))}
        if cd:
            d["cd_observed"] = cd[name]
            d["cd_sigma"] = {k: 0.02 * abs(v) for k, v in cd[name].items()}
        out.append(d)
    return out


def _make(cd, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return MolecularOptimizer(
            elems=["O", "H", "H"], coords=_x0(), isotopologues=_isos(cd),
            quantum_backend="analytic_water", use_autoconfig=False, max_iter=60,
            auto_systematic_sigma=False, fit_cd_constants=bool(cd),
            cd_weight=1.0 if cd else 0.0, **kw)


@pytest.fixture(scope="module")
def observed_cd():
    base = _make(None)
    with contextlib.redirect_stdout(io.StringIO()):
        base.run()
    hb = np.asarray(base.quantum._hessian_bohr, float)
    cd = {}
    for name, m, _b in SPEC:
        pred = compute_cd_constants(hb, base.coords, m)
        cd[name] = {k: 1.05 * float(v) for k, v in pred.as_dict().items()
                    if k in ("DJ", "DJK", "DK", "delta_J", "delta_K")}
    return cd


@pytest.fixture(scope="module")
def cd_fit(observed_cd):
    opt = _make(observed_cd)                      # the default sanitizer
    with contextlib.redirect_stdout(io.StringIO()):
        opt.run()
    return opt


def _n_rot(opt):
    return sum(len(i["obs_constants"]) for i in opt.spectral.isotopologues)


def test_the_default_path_keeps_the_observed_distortion_constants(cd_fit):
    J, _r = cd_fit.spectral.stacked(cd_fit.coords)
    assert J.shape[0] - _n_rot(cd_fit) == 6, "DJ, DJK, DK on each of two isotopologues"
    # delta_J and delta_K are observed here but not fitted (no validation;
    # water's predicted delta_K has the wrong sign).
    assert "delta_K" in cd_fit.spectral.isotopologues[0]["cd_observed"]


def test_the_distortion_rows_point_the_gradient_downhill(cd_fit):
    """-J^T r must be the gradient of 1/2 |r|^2 on the distortion rows as on
    the rotational ones."""
    sp, x, n = cd_fit.spectral, np.asarray(cd_fit.coords, float), _n_rot(cd_fit)
    J, r = sp.stacked(x)
    g = -(J[n:].T @ r[n:])

    def half(xx):
        _, q = sp.stacked(xx.reshape(-1, 3), want_jacobian=False)
        return 0.5 * float(np.sum(q[n:] ** 2))

    fd = np.zeros(x.size)
    for k in range(x.size):
        a, b = x.ravel().copy(), x.ravel().copy()
        a[k] += 1e-5
        b[k] -= 1e-5
        fd[k] = (half(a) - half(b)) / 2e-5
    cos = float(g @ fd / (np.linalg.norm(g) * np.linalg.norm(fd)))
    assert cos > 0.999


def test_a_fit_with_distortion_rows_reaches_its_own_optimum(cd_fit):
    """And the rows pull toward the observed constants: the fit that has them
    ends with a smaller distortion residual than the same fit without them
    (with the old sign it ended with a larger one)."""
    n = _n_rot(cd_fit)
    assert cd_fit.distance_to_mode() < 0.01
    plain = _make(None)
    with contextlib.redirect_stdout(io.StringIO()):
        plain.run()
    sp = cd_fit.spectral
    _J, r_with = sp.stacked(cd_fit.coords, want_jacobian=False)
    _J, r_without = sp.stacked(plain.coords, want_jacobian=False)
    assert np.linalg.norm(r_with[n:]) < np.linalg.norm(r_without[n:])


def test_the_distortion_draws_carry_the_rows_weights(cd_fit):
    """Each drawn constant moves its weighted residual by a unit normal."""
    sp = cd_fit.spectral
    sig = sp.cd_row_sigmas(cd_fit.coords)
    assert all(sig), "premise: both isotopologues have rows"
    rng = np.random.default_rng(1)
    z = []
    for _ in range(4000):
        p = resample_cd_observed(sp.isotopologues, sig, rng)
        z.append([(p[i]["cd_observed"][k] - sp.isotopologues[i]["cd_observed"][k]) / sig[i][k]
                  for i in range(len(p)) for k in CD_NAMES if k in sig[i]])
    z = np.array(z)
    np.testing.assert_allclose(z.std(axis=0), 1.0, atol=0.05)
    # and the weight is what stacked applies: sqrt(cd_weight) / sigma, with
    # sigma the given 2% and the model's 40% in quadrature
    keys0 = [k for k in CD_NAMES if k in sig[0]]
    obs0 = sp.isotopologues[0]["cd_observed"]
    sig_cd = np.array([max(np.hypot(0.02 * abs(obs0[k]), 0.40 * abs(obs0[k])), 0.01) for k in keys0])
    np.testing.assert_allclose([sig[0][k] for k in keys0], sig_cd / np.sqrt(sp.cd_weight))


def test_an_error_model_bootstrap_with_distortion_rows_is_usable(cd_fit, tmp_path):
    with contextlib.redirect_stdout(io.StringIO()):
        s = BootstrapEngine(cd_fit, BootstrapConfig(n_samples=12, max_workers=2, seed=7,
                                                    strategy="error-model",
                                                    persist_samples=False)).run(str(tmp_path))
    assert s.usable_samples == 12
    assert all(r.mode_distance < 0.01 for r in s.sample_results)


# ── Round 2 ──────────────────────────────────────────────────────────────────

def _isos_no_sigma(cd):
    out = _isos(None)
    for d in out:
        d["cd_observed"] = cd[d["name"]]
    return out


def test_harmonic_cd_corrections_do_not_freeze_the_rows(observed_cd):
    """harmonic_cd_from_hessian attached a fixed prediction that the rows
    then used, so their Jacobian was zero (|J_cd| 0.000 against 974): the
    rows constrained nothing and added a constant to the residual."""
    fits = {}
    for harm in (False, True):
        opt = _make(observed_cd, harmonic_cd_from_hessian=harm)
        with contextlib.redirect_stdout(io.StringIO()):
            opt.run()
        J, _r = opt.spectral.stacked(opt.coords)
        fits[harm] = (np.asarray(opt.coords, float), np.linalg.norm(J[_n_rot(opt):]))
    assert fits[True][1] > 0.5 * fits[False][1] > 0.0
    np.testing.assert_allclose(fits[True][0], fits[False][0], atol=1e-9)


def test_the_default_cd_sigma_is_a_constant_of_the_objective(observed_cd):
    """Without a cd_sigma block the weight was 40% of the PREDICTED value,
    which moves with the geometry while its derivative is not in J: at
    cd_weight 1e4 and a 20% offset the fit stopped 4.2 widths from its own
    optimum. Now 40% of the observed value, fixed when the engine is built."""
    cd = {n: {k: 1.20 / 1.05 * v for k, v in block.items()} for n, block in observed_cd.items()}
    with contextlib.redirect_stdout(io.StringIO()):
        opt = MolecularOptimizer(
            elems=["O", "H", "H"], coords=_x0(), isotopologues=_isos_no_sigma(cd),
            quantum_backend="analytic_water", use_autoconfig=False, max_iter=60,
            auto_systematic_sigma=False, fit_cd_constants=True, cd_weight=1e4)
        opt.run()
    iso = opt.spectral.isotopologues[0]
    rows = opt.spectral.cd_row_sigmas(opt.coords)[0]
    for k, v in rows.items():
        assert iso["cd_model_sigma"][k] == pytest.approx(max(0.40 * abs(iso["cd_observed"][k]), 0.01))
        assert v == pytest.approx(iso["cd_model_sigma"][k] / np.sqrt(1e4))
    assert opt.distance_to_mode() < 0.01


def test_the_cd_draws_carry_their_share_of_the_target(observed_cd, tmp_path):
    """Where the distortion rows matter (cd_weight 8e6 with the model's 40%
    in their sigma: a material share of the target variance here; 4e6 sat on
    the 0.92 premise line once the constants gained their tau_abab terms,
    T-111), the
    error-model draws' linear prediction has the target's covariance only
    with the distortion constants drawn too."""
    from backend.internal.internal_fit import InternalCoordinateSet
    from backend.uncertainty_v2.resampling import resample_error_model
    with contextlib.redirect_stdout(io.StringIO()):
        opt = MolecularOptimizer(
            elems=["O", "H", "H"], coords=_x0(), isotopologues=_isos(observed_cd),
            quantum_backend="analytic_water", use_autoconfig=False, max_iter=60,
            auto_systematic_sigma=False, fit_cd_constants=True, cd_weight=8e6)
        opt.run()
    x = np.asarray(opt.coords, float)
    cov, _ = opt.laplace_approximation(coords=x, check_gauss_newton=False)
    cov, _b, _n = opt.physical_covariance(cov, coords=x)
    J, _r, scale = opt.spectral.stacked(x, return_row_scale=True)
    n = scale.size
    _hs, h_prior, _p = opt._posterior_blocks(x)
    c_sys = opt._systematic_covariance(J, cov, coords=x, row_scale=scale)
    target = cov + c_sys - cov @ h_prior @ cov
    cs = InternalCoordinateSet(x, opt.elems, opt._ic_use_dihedrals)
    Bq = np.asarray(cs.active_B_matrix(x), float)
    Sigma = opt.constant_error_covariance()
    sig = opt.spectral.cd_row_sigmas(x)
    isos = opt.spectral.isotopologues
    b0 = np.concatenate([np.asarray(i["obs_constants"], float) for i in isos])
    rng = np.random.default_rng(2)
    with_cd, without = [], []
    for _ in range(4000):
        p = resample_error_model(isos, Sigma, rng)
        p = resample_cd_observed(p, sig, rng)
        e = np.concatenate([np.asarray(i["obs_constants"], float) for i in p]) - b0
        z = np.concatenate([[(p[i]["cd_observed"][k] - isos[i]["cd_observed"][k]) / sig[i][k]
                             for k in CD_NAMES if k in sig[i]] for i in range(len(p))])
        d_rot = cov @ (J[:n].T @ (scale * e))
        with_cd.append(Bq @ (d_rot + cov @ (J[n:].T @ z)))
        without.append(Bq @ d_rot)
    t = np.sqrt(np.diag(Bq @ target @ Bq.T))
    ratio = np.array(with_cd).std(axis=0) / t
    short = np.array(without).std(axis=0) / t
    assert np.all(np.abs(ratio - 1.0) < 0.04), ratio
    assert np.any(short < 0.92), "premise: the distortion rows' share is material"


def test_a_config_can_supply_observed_distortion_constants(observed_cd):
    """run_generic._build_isotopologue copied obs/sigma/alpha/delta only, so
    no config could carry cd_observed."""
    from runner.run_from_config import build_optimizer_from_config
    from runner.usability import load_config
    cfg = load_config(_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml")
    iso = cfg["isotopologues"][0]
    name = iso.get("name", "H2-16O")
    iso["cd_observed"] = dict(observed_cd.get(name, observed_cd["H2-16O"]))
    cfg.setdefault("rovibrational_corrections", {})
    cfg["rovibrational_corrections"]["fit_cd_constants"] = True
    cfg["rovibrational_corrections"]["cd_weight"] = 1.0
    with contextlib.redirect_stdout(io.StringIO()):
        opt = build_optimizer_from_config(cfg, multistart=False, verbose=False)
        opt.run()
    assert opt.spectral.isotopologues[0].get("cd_observed")
    J, _r = opt.spectral.stacked(opt.coords)
    assert J.shape[0] > _n_rot(opt)


# ── Round 3 ──────────────────────────────────────────────────────────────────

EXP_H2O = {"DJ": 37.59, "DJK": -172.9, "DK": 973.3, "delta_J": 15.26, "delta_K": 41.05}


def _water_cd(cd_sigma=None, cd_weight=1.0, **kw):
    isos = _isos(None)
    isos[0]["cd_observed"] = dict(EXP_H2O)
    if cd_sigma is not None:
        isos[0]["cd_sigma"] = cd_sigma
    with contextlib.redirect_stdout(io.StringIO()):
        opt = MolecularOptimizer(elems=["O", "H", "H"], coords=_x0(), isotopologues=isos,
                                 quantum_backend="analytic_water", use_autoconfig=False,
                                 max_iter=80, auto_systematic_sigma=False,
                                 fit_cd_constants=True, cd_weight=cd_weight, **kw)
        opt.run()
    return opt


def test_a_given_cd_sigma_is_the_measurement_part():
    """A literature-precision sigma (1%) used alone treated the harmonic
    model as exact: pulls up to 31 on DJK, the geometry moved 0.4-0.6
    widths. The model's 40% now goes in quadrature."""
    opt = _water_cd({k: 0.01 * abs(v) for k, v in EXP_H2O.items()})
    sig = opt.spectral.cd_row_sigmas(opt.coords)[0]
    for k, v in sig.items():
        assert v == pytest.approx(np.hypot(0.01, 0.40) * abs(EXP_H2O[k]), rel=1e-12)
    keys, obs, pred, sg = opt.spectral._cd_rows(opt.spectral.isotopologues[0], opt.coords)
    assert np.all(np.abs((obs - pred) / sg) < 2.0), "pulls at the model's accuracy"


def test_a_partial_cd_sigma_block_gives_the_rest_the_model_error():
    """A key missing from a given block used to get 5% of its value, 8x
    tighter than an absent block's 40%."""
    opt = _water_cd({"DJ": 0.01 * EXP_H2O["DJ"]})
    sig = opt.spectral.cd_row_sigmas(opt.coords)[0]
    assert sig["DJK"] == pytest.approx(0.40 * abs(EXP_H2O["DJK"]), rel=1e-12)
    assert sig["DK"] == pytest.approx(0.40 * abs(EXP_H2O["DK"]), rel=1e-12)


def test_unvalidated_distortion_constants_are_named_and_not_fitted(capsys, monkeypatch):
    """Named once per process (an engine is built per fit, start and worker,
    and the repeats buried the first), and kept in the posterior's warnings,
    which the report prints: the print alone was lost from every record."""
    import backend.spectral.spectral as SP
    monkeypatch.setattr(SP, "_CD_PRINTED", set())
    isos = _isos(None)
    isos[0]["cd_observed"] = dict(EXP_H2O)
    SP.SpectralEngine(deepcopy(isos), cd_weight=1.0, fit_cd_constants=True)
    SP.SpectralEngine(deepcopy(isos), cd_weight=1.0, fit_cd_constants=True)
    out = capsys.readouterr().out
    assert out.count("delta_J, delta_K not fitted") == 1
    post = _water_cd().internal_coordinate_posterior()
    assert any("delta_J, delta_K not fitted" in w for w in post["warnings"])


def test_a_supplied_fixed_prediction_is_said_to_be_unused(capsys):
    isos = _isos(None)
    isos[0]["cd_observed"] = dict(EXP_H2O)
    from backend.spectral.centrifugal_distortion import CDConstants
    isos[0]["pred_cd"] = CDConstants(DJ=38.0, DJK=-200.0, DK=900.0)
    MolecularOptimizer(elems=["O", "H", "H"], coords=_x0(), isotopologues=isos,
                       quantum_backend="analytic_water", use_autoconfig=False, max_iter=2,
                       fit_cd_constants=True, cd_weight=1.0)
    assert "pred_cd on H2-16O is not used for fitting" in capsys.readouterr().out



def test_the_posterior_lists_the_distortion_rows_it_counts(cd_fit):
    """The rows drive the fit and its chi-square; the report could not show
    them because the posterior did not carry them."""
    post = cd_fit.internal_coordinate_posterior()
    rows = post["distortion_rows"]
    assert post["n_distortion_rows"] == len(rows) == 6
    assert post["n_rotational_rows"] + post["n_distortion_rows"] == post["n_observations"]
    r, sg, labels = cd_fit.spectral.cd_residuals_mhz(cd_fit.coords)
    np.testing.assert_allclose([x["residual_mhz"] for x in rows], r, rtol=0, atol=1e-12)
    w = np.sqrt(cd_fit.spectral.cd_weight)
    np.testing.assert_allclose([x["z"] for x in rows], r / (sg / w), rtol=1e-12)


def test_the_report_counts_the_rows_behind_its_chi_square():
    from runner.usability import generate_uncertainty_report_section
    result = {"uncertainty_rows": [{"name": "bond 1-2", "value": 0.96, "std_err": 0.006,
                                    "ci_lo": 0.948, "ci_hi": 0.972}],
              "uncertainty_meta": {"chi2_per_observation": 0.05, "n_observations": 6,
                                   "n_rotational_rows": 3, "n_distortion_rows": 3,
                                   "blocks": ["spectral data"]}}
    txt = generate_uncertainty_report_section(result)
    assert "over 6 rows (3 rotational + 3 distortion)" in txt
    result["uncertainty_meta"]["n_distortion_rows"] = 0
    assert "rotational +" not in generate_uncertainty_report_section(result)


def test_the_cli_prints_the_distortion_rows(observed_cd, tmp_path, monkeypatch):
    import yaml
    import cli
    from runner.usability import load_config
    cfg = load_config(_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml")
    cfg["isotopologues"][0]["cd_observed"] = dict(observed_cd["H2-16O"])
    cfg.setdefault("rovibrational_corrections", {})
    cfg["rovibrational_corrections"].update({"fit_cd_constants": True, "cd_weight": 1.0})
    path = tmp_path / "water_cd.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["uncertainty", str(path), "--mode", "bootstrap", "--samples", "4",
                         "--workers", "1", "--seed", "3", "--no-bootstrap-persist",
                         "--no-laplace-persist"])
    assert code == 0, err.getvalue()[-2000:]
    assert "Centrifugal-distortion rows (fitted)" in out.getvalue()
    assert "rotational-constant residuals" in out.getvalue()


def test_the_fit_s_predictions_skip_the_reduction_residual(cd_fit, monkeypatch):
    """The residual is a diagnostic of the reduction and feeds no constant;
    computing it was half of every prediction, and a distortion fit makes
    hundreds (water: 1.43 -> 0.70 s per fit, bit-identical)."""
    import backend.spectral.centrifugal_distortion as CDm
    hb = cd_fit.spectral._hess_bohr_for_cd
    x = np.asarray(cd_fit.coords, float)
    m = cd_fit.spectral.isotopologues[0]["masses"]
    full = CDm.compute_cd_constants(hb, x, m)
    fast = CDm.compute_cd_constants(hb, x, m, with_residual=False)
    assert fast.as_dict() == full.as_dict()
    assert np.isnan(fast.reduction_residual_mhz) and np.isfinite(full.reduction_residual_mhz)
    calls = []
    real = CDm.reduction_residual_mhz
    monkeypatch.setattr(CDm, "reduction_residual_mhz", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    opt = deepcopy(cd_fit)
    opt.spectral.stacked(opt.coords)
    assert calls == []


# ── Round 4 ──────────────────────────────────────────────────────────────────

def test_a_stated_or_carried_model_sigma_is_kept():
    """The engine recomputed cd_model_sigma from cd_observed on every build,
    so an engine rebuilt from drawn constants moved the rows' weights with
    the draw (a 30% draw on DK moved its sigma 30%). A model sigma that
    arrives with the entry -- stated in the config, or carried from another
    engine -- is kept; keys it does not name get the model's 40%."""
    from backend.spectral.spectral import SpectralEngine
    isos = _isos(None)
    isos[0]["cd_observed"] = dict(EXP_H2O)
    isos[0]["cd_model_sigma"] = {"DJ": 1.5}
    eng = SpectralEngine(deepcopy(isos), cd_weight=1.0, fit_cd_constants=True)
    ms = eng.isotopologues[0]["cd_model_sigma"]
    assert ms["DJ"] == 1.5 and ms["DK"] == pytest.approx(0.40 * EXP_H2O["DK"])
    drawn = deepcopy(eng.isotopologues)
    drawn[0]["cd_observed"] = {k: 1.3 * v for k, v in drawn[0]["cd_observed"].items()}
    again = SpectralEngine(drawn, cd_weight=1.0, fit_cd_constants=True)
    assert again.isotopologues[0]["cd_model_sigma"] == ms
    with contextlib.redirect_stdout(io.StringIO()):
        opt = MolecularOptimizer(elems=["O", "H", "H"], coords=_x0(), isotopologues=deepcopy(isos),
                                 quantum_backend="analytic_water", use_autoconfig=False,
                                 max_iter=2, fit_cd_constants=True, cd_weight=1.0)
    assert opt.spectral.isotopologues[0]["cd_model_sigma"]["DJ"] == 1.5, "through the sanitizer"


def test_the_reduction_is_pinned_for_the_fit(monkeypatch):
    """DJ, DJK and DK are reduction-specific (A - S = -2, +12, -10 x d2: on
    water -3.8%, +3.7%, -0.8%). 'auto' was re-decided at every prediction,
    so a fit whose kappa crossed 0.9 stepped its rows mid-fit; and nothing
    said which reduction the observed block was compared in."""
    import backend.spectral.spectral as SP
    calls = []
    real = SP.reduction_for_asymmetry
    monkeypatch.setattr(SP, "reduction_for_asymmetry", lambda abc: (calls.append(1), real(abc))[1])
    opt = _water_cd()
    iso = opt.spectral.isotopologues[0]
    assert iso["cd_reduction"] == "A" and iso["cd_reduction_source"].startswith("auto (kappa -0.4")
    assert len(calls) == 1, "decided once, at the first prediction"
    rows = opt.distortion_rows()
    assert {r["reduction"] for r in rows} == {"A"}
    # Stated: predicted in that reduction from the start.
    isos = _isos(None)
    isos[0]["cd_observed"] = dict(EXP_H2O)
    isos[0]["cd_reduction"] = "s"
    with contextlib.redirect_stdout(io.StringIO()):
        opt_s = MolecularOptimizer(elems=["O", "H", "H"], coords=opt.coords, isotopologues=isos,
                                   quantum_backend="analytic_water", use_autoconfig=False,
                                   max_iter=2, fit_cd_constants=True, cd_weight=1.0)
    opt_s.spectral.set_hessian_for_cd(opt.spectral._hess_bohr_for_cd)
    iso_s = opt_s.spectral.isotopologues[0]
    assert iso_s["cd_reduction"] == "S" and iso_s["cd_reduction_source"] == "stated"
    hb = opt.spectral._hess_bohr_for_cd
    want = compute_cd_constants(hb, opt.coords, iso_s["masses"], reduction="S").as_dict()
    got = opt_s.spectral._predict_cd_for_iso(iso_s, opt.coords).as_dict()
    for k in ("DJ", "DJK", "DK"):
        assert got[k] == pytest.approx(want[k], rel=1e-12)
    isos[0]["cd_reduction"] = "Ir"
    from backend.spectral.spectral import SpectralEngine
    with pytest.raises(ValueError, match="'A' or 'S'"):
        SpectralEngine(isos, cd_weight=1.0, fit_cd_constants=True)


def test_cd_weight_is_said_to_scale_the_model_error():
    """Each row's noise is sigma / sqrt(cd_weight): only 1 keeps the stated
    model sigma. The warning quotes each row's own model share: it said
    '40% enters as 20%' for rows whose model part was 30% (cd_sigma_fraction
    0.6 at cd_weight 4) or 2.8% (a stated cd_model_sigma), and nothing at
    cd_weight 1 when cd_sigma_fraction put the model part at 60%."""
    assert not any("distortion rows" in w for w in _water_cd().internal_coordinate_posterior()["warnings"])
    w4 = _water_cd(cd_weight=4.0).internal_coordinate_posterior()["warnings"]
    assert any("cd_weight 4" in w and "enters as DJ 20%, DJK 20%, DK 20%" in w for w in w4)
    f6 = _water_cd(cd_weight=4.0, cd_sigma_fraction=0.6).internal_coordinate_posterior()["warnings"]
    assert any("enters as DJ 30% (cd_sigma_fraction), DJK 30% (cd_sigma_fraction), "
               "DK 30% (cd_sigma_fraction)" in w for w in f6)
    f6w1 = _water_cd(cd_sigma_fraction=0.6).internal_coordinate_posterior()["warnings"]
    assert any("model error is DJ 60% (cd_sigma_fraction)" in w for w in f6w1)


def test_a_config_can_state_the_reduction_and_the_model_sigma():
    from runner.run_generic import _build_isotopologue
    iso = {"name": "H2-16O", "masses": [M_O, M_H, M_H], "obs_b0_mhz": [278138.70],
           "sigma_mhz": [0.2], "components": ["C"],
           "cd_observed": dict(EXP_H2O), "cd_model_sigma": {"DJ": 1.5}, "cd_reduction": "A"}
    out = _build_isotopologue(iso)
    assert out["cd_model_sigma"] == {"DJ": 1.5} and out["cd_reduction"] == "A"


def test_the_report_names_each_row_s_reduction(tmp_path):
    from runner.usability import write_markdown_report
    row = {"isotopologue": "H2-16O", "constant": "DJ", "observed_mhz": 37.59,
           "predicted_mhz": 38.2, "residual_mhz": -0.61, "sigma_mhz": 15.0, "z": -0.04,
           "reduction": "A", "reduction_source": "auto (kappa -0.436 at the start)"}
    result = {"name": "w", "elems": ["O"], "best": {"coords": [[0.0, 0.0, 0.0]]},
              "residual_rows": [], "uncertainty_meta": {"distortion_rows": [row]}}
    path = tmp_path / "report.md"
    write_markdown_report(path, result)
    assert "| H2-16O | DJ | A (auto (kappa -0.436 at the start)) |" in path.read_text(encoding="utf-8")


def _report_result(tmp_path):
    coords = np.array([[0.0, 0.0, 0.1174], [0.0, 0.7572, -0.4696], [0.0, -0.7572, -0.4696]])
    cd = [{"isotopologue": "H2-16O", "constant": k, "observed_mhz": o, "predicted_mhz": p,
           "residual_mhz": o - p, "sigma_mhz": s, "z": (o - p) / s, "reduction": "A",
           "reduction_source": "auto (kappa -0.433 at the start)"}
          for k, o, p, s in (("DJ", 37.59, 36.91, 15.05), ("DJK", -172.9, -203.3, 69.2),
                             ("DK", 973.3, 858.9, 389.8))]
    return {
        "name": "w", "run_dir": str(tmp_path), "elems": ["O", "H", "H"],
        "best": {"idx": 1, "coords": coords, "freq_rms": 1.2, "energy": -76.0,
                 "history": [{"iteration": 1, "freq_rms": 1.2, "step_norm": 1e-3}],
                 "spectral_isotopologues_snapshot": [{
                     "name": "H2-16O", "masses": [M_O, M_H, M_H],
                     "obs_constants": [835840.3, 435351.7, 278138.7], "sigma_constants": [0.2] * 3,
                     "alpha_constants": [0.0] * 3, "component_indices": [0, 1, 2]}]},
        "score": {"score": 75.0, "constrained_rank": 3, "internal_dof": 3},
        "uncertainty_rows": [{"name": "bond 1-2", "value": 0.96, "std_err": 0.006,
                              "ci_lo": 0.948, "ci_hi": 0.972}],
        "uncertainty_meta": {"chi2_per_observation": 0.05, "n_observations": 6,
                             "n_rotational_rows": 3, "n_distortion_rows": 3,
                             "blocks": ["spectral data"], "distortion_rows": cd, "warnings": []},
    }


def test_a_rebuilt_report_keeps_the_distortion_rows(tmp_path):
    """`quantize report <run_dir>` rebuilt report.md without them (39 lines
    against 89): the payload carried no uncertainty block and the residual
    table skips the distortion rows. The payload now carries the block, and
    a payload written before it still gives the rows from residual_rows."""
    import json
    from runner.usability import rebuild_report_from_run_dir, write_outputs
    write_outputs(_report_result(tmp_path))
    first = (tmp_path / "report.md").read_text(encoding="utf-8")
    rebuilt = rebuild_report_from_run_dir(tmp_path)["report_md"].read_text(encoding="utf-8")
    assert "Centrifugal distortion (fitted rows)" in rebuilt
    assert "over 6 rows (3 rotational + 3 distortion)" in rebuilt

    def section(md, head):
        tail = md.split(head, 1)[1]
        return head + tail.split("\n## ", 1)[0]
    for head in ("## Parameter Uncertainty", "### Centrifugal distortion (fitted rows)"):
        assert section(rebuilt, head) == section(first, head)
    payload_path = tmp_path / "report_payload.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    for k in ("uncertainty_meta", "uncertainty_rows"):
        payload.pop(k)
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    old = rebuild_report_from_run_dir(tmp_path)["report_md"].read_text(encoding="utf-8")
    assert "| H2-16O | DK | A (auto (kappa -0.433 at the start)) | 973.3 |" in old


def test_the_csv_html_and_plots_keep_the_two_kinds_apart(tmp_path, monkeypatch):
    """The HTML listed DJ/DJK/DK in the rotational table, the plots in MHz
    drew 37 MHz on the axes of 836,000, and the CSV had no kind column."""
    import csv
    from runner.usability import write_outputs
    pytest.importorskip("matplotlib")
    import matplotlib.axes
    counts = {}
    real_bar, real_scatter = matplotlib.axes.Axes.bar, matplotlib.axes.Axes.scatter
    monkeypatch.setattr(matplotlib.axes.Axes, "bar", lambda self, x, h, *a, **k: (
        counts.setdefault("bar", []).append(len(h)), real_bar(self, x, h, *a, **k))[1])
    monkeypatch.setattr(matplotlib.axes.Axes, "scatter", lambda self, x, y, *a, **k: (
        counts.setdefault("scatter", []).append(len(x)), real_scatter(self, x, y, *a, **k))[1])
    artifacts = write_outputs(_report_result(tmp_path))
    with artifacts["residuals_csv"].open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [(r["component"], r["kind"]) for r in rows] == [
        ("A", "rotational"), ("B", "rotational"), ("C", "rotational"),
        ("DJ", "distortion"), ("DJK", "distortion"), ("DK", "distortion")]
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    main, _, cd = html.partition("Centrifugal distortion (fitted rows)")
    assert "<td>DJ</td>" not in main and "<td>DJ</td>" in cd
    assert counts["bar"] == [3, 6], "MHz residuals: rotational; pulls: both kinds"
    assert counts["scatter"] == [3]



def test_a_moved_run_rebuilds_with_its_own_covariance_and_the_html_warns(tmp_path):
    """The payload stored the covariance's absolute path, so a copied run's
    rebuilt report linked the original's; report.html had none of the
    uncertainty warnings report.md prints."""
    import shutil
    from runner.usability import rebuild_report_from_run_dir, write_outputs
    run = tmp_path / "run"
    run.mkdir()
    result = _report_result(run)
    cov = run / "start_01" / "uncertainty_covariance.npy"
    cov.parent.mkdir()
    np.save(cov, np.eye(3))
    result["uncertainty_covariance_npy"] = str(cov)
    result["uncertainty_meta"]["warnings"] = ["observed delta_J, delta_K not fitted"]
    write_outputs(result)
    html = (run / "report.html").read_text(encoding="utf-8")
    assert "Uncertainty warnings" in html and "delta_J, delta_K not fitted" in html
    moved = tmp_path / "moved"
    shutil.copytree(run, moved)
    rebuilt = rebuild_report_from_run_dir(moved)["report_md"].read_text(encoding="utf-8")
    assert str(moved / "start_01" / "uncertainty_covariance.npy") in rebuilt
    assert str(cov) not in rebuilt



@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), float("inf"), "abc"])
def test_a_stated_model_sigma_must_be_a_positive_number(bad):
    """Zero, negative and NaN fell back to 40% without a word, inf dropped
    the row from the fit while the report still listed it, and a string
    raised without naming the key."""
    from backend.spectral.spectral import SpectralEngine
    isos = _isos(None)
    isos[0]["cd_observed"] = dict(EXP_H2O)
    isos[0]["cd_model_sigma"] = {"DJ": bad}
    with pytest.raises(ValueError, match=r"cd_model_sigma\['DJ'\] on H2-16O"):
        SpectralEngine(isos, cd_weight=1.0, fit_cd_constants=True)


def test_a_model_sigma_for_an_unobserved_constant_is_said_to_be_ignored(capsys, monkeypatch):
    import backend.spectral.spectral as SP
    monkeypatch.setattr(SP, "_CD_PRINTED", set())
    isos = _isos(None)
    isos[0]["cd_observed"] = {"DJ": EXP_H2O["DJ"]}
    isos[0]["cd_model_sigma"] = {"DJ": 2.0, "DK": 50.0}
    eng = SP.SpectralEngine(isos, cd_weight=1.0, fit_cd_constants=True)
    assert eng.isotopologues[0]["cd_model_sigma"] == {"DJ": 2.0}
    assert "names DK, which has no observed value: ignored" in capsys.readouterr().out


def test_auto_takes_the_reduction_from_the_observed_constants():
    """'auto' was decided from the start geometry: water started at 150
    degrees pinned S (kappa -0.99) against the observed constants' -0.44,
    and each multistart start could pin its own. The observed A, B, C decide
    it now -- the isotopologue's own, or the parent's when it has fewer."""
    isos = _isos(None)
    isos[0]["cd_observed"] = dict(EXP_H2O)
    with contextlib.redirect_stdout(io.StringIO()):
        opt = MolecularOptimizer(elems=["O", "H", "H"], coords=_x0(deg=150.0), isotopologues=isos,
                                 quantum_backend="analytic_water", use_autoconfig=False,
                                 max_iter=2, auto_systematic_sigma=False,
                                 fit_cd_constants=True, cd_weight=1.0)
        opt.run()
    iso = opt.spectral.isotopologues[0]
    assert iso["cd_reduction"] == "A"
    assert iso["cd_reduction_source"] == "auto (kappa -0.436 of the observed constants)"
    from backend.spectral.spectral import SpectralEngine
    two = _isos(None)
    two[1]["cd_observed"] = {"DJ": 13.0}
    two[1]["obs_constants"] = [two[1]["obs_constants"][2]]
    two[1]["sigma_constants"] = [0.2]
    two[1]["sigma_systematic_constants"] = [two[1]["sigma_systematic_constants"][2]]
    two[1]["component_indices"] = [2]
    eng = SpectralEngine(two, cd_weight=1.0, fit_cd_constants=True)
    d2o = eng.isotopologues[1]
    eng._cd_reduction(d2o, _x0())
    assert d2o["cd_reduction_source"].endswith("of H2-16O's observed constants)")



def test_the_cli_takes_auto_from_the_observed_constants_not_the_corrected_targets(tmp_path, monkeypatch):
    """Through `quantize run` (multistart, B0 -> Be corrections from the
    Hessian) a 150-degree start still pinned S: the corrections at that
    start replace obs_constants with targets whose A is negative (kappa
    -1.61), and the label called them observed. The engine now keeps the
    observed A, B, C it was built with."""
    import json
    import cli
    monkeypatch.chdir(tmp_path)
    cfg = _ROOT / "dev" / "configs" / "water_cd_start150.yaml"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        assert cli.main(["run", str(cfg)]) == 0
    payload = json.loads(next(tmp_path.rglob("report_payload.json")).read_text(encoding="utf-8"))
    rows = [r for r in payload["residual_rows"] if r.get("kind") == "distortion"]
    assert rows and {r["reduction"] for r in rows} == {"A"}
    assert all(r["reduction_source"] == "auto (kappa -0.436 of the observed constants)" for r in rows)


def test_auto_ignores_constants_that_are_not_an_asymmetric_top_s():
    from backend.spectral.spectral import SpectralEngine
    isos = _isos(None)
    isos[0]["cd_observed"] = dict(EXP_H2O)
    eng = SpectralEngine(deepcopy(isos), cd_weight=1.0, fit_cd_constants=True)
    iso = eng.isotopologues[0]
    iso["obs_constants"] = np.array([-222116.6, 438343.7, 284001.8])     # corrected later, A < 0
    assert eng._cd_reduction(iso, _x0()) == "A"
    assert iso["cd_reduction_source"] == "auto (kappa -0.436 of the observed constants)"
    bad = deepcopy(isos)
    bad[0]["obs_constants"] = [278138.70, 435351.72, 835840.29]           # A < B < C as given
    bad[1]["cd_observed"] = None
    eng = SpectralEngine(bad, cd_weight=1.0, fit_cd_constants=True)
    assert eng.isotopologues[0]["cd_abc_observed"] is None
    eng._cd_reduction(eng.isotopologues[0], _x0())
    assert eng.isotopologues[0]["cd_reduction_source"].endswith("of D2-16O's observed constants)")


@pytest.mark.parametrize("bad", [None, "abc", 0, -1.0, ".inf"])
def test_a_config_s_model_sigma_is_checked_before_the_run(bad):
    from runner.usability import ConfigError, load_config, validate_config
    cfg = load_config(_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml")
    cfg["isotopologues"][0]["cd_observed"] = dict(EXP_H2O)
    cfg["isotopologues"][0]["cd_model_sigma"] = {"DJ": float("inf") if bad == ".inf" else bad}
    with pytest.raises(ConfigError, match=r"cd_model_sigma\.DJ"):
        validate_config(cfg)
    cfg["isotopologues"][0]["cd_model_sigma"] = {"DJ": 2.0}
    cfg["isotopologues"][0]["cd_reduction"] = "Ir"
    with pytest.raises(ConfigError, match="cd_reduction"):
        validate_config(cfg)


def test_the_model_share_note_names_the_floor_it_comes_from():
    """Kilohertz-size constants get the 0.01 MHz floor, not 40%; the note
    blamed cd_sigma_fraction or cd_model_sigma, which nobody had set."""
    small = {"DJ": 0.0013, "DJK": -0.0204, "DK": 0.524}
    isos = _isos(None)
    isos[0]["cd_observed"] = dict(small)
    with contextlib.redirect_stdout(io.StringIO()):
        opt = MolecularOptimizer(elems=["O", "H", "H"], coords=_x0(), isotopologues=isos,
                                 quantum_backend="analytic_water", use_autoconfig=False,
                                 max_iter=2, fit_cd_constants=True, cd_weight=1.0)
        opt.run()
    note = [w for w in opt.distortion_warnings() if "model error" in w]
    assert note and "DJ 769% (the 0.01 MHz floor)" in note[0] and "DJK 49% (the 0.01 MHz floor)" in note[0]
    assert "DK 40%," not in note[0] and "cd_sigma_fraction" not in note[0]


def test_an_old_payload_s_absolute_paths_follow_the_run(tmp_path):
    """An old payload's absolute covariance path pointed at the original
    run after a copy; a Windows path was read relative on POSIX; a missing
    file was linked without a word."""
    from runner.usability import _rebuilt_path
    new = tmp_path / "new"
    (new / "s").mkdir(parents=True)
    np.save(new / "s" / "cov.npy", np.eye(2))
    assert _rebuilt_path("/old/run/s/cov.npy", "/old/run", new) == (str(new / "s" / "cov.npy"), True)
    assert _rebuilt_path("C:\\runs\\R\\s\\cov.npy", "C:\\runs\\R", new) == (str(new / "s" / "cov.npy"), True)
    # Windows paths compare without case, not only the drive letter.
    assert _rebuilt_path("c:/RUNS/r/s/cov.npy", "C:\\runs\\R", new) == (str(new / "s" / "cov.npy"), True)
    assert _rebuilt_path("s/cov.npy", "/old/run", new) == (str(new / "s" / "cov.npy"), True)
    assert _rebuilt_path("s/gone.npy", "/old/run", new)[1] is False
    from runner.usability import generate_uncertainty_report_section
    txt = generate_uncertainty_report_section({
        "uncertainty_rows": [{"name": "bond 1-2", "value": 0.96, "std_err": 0.006,
                              "ci_lo": 0.948, "ci_hi": 0.972}],
        "uncertainty_meta": {"blocks": ["spectral data"]},
        "uncertainty_covariance_npy": "x.npy", "uncertainty_covariance_missing": True})
    assert "(not found when this report was rebuilt)" in txt



def test_a_b_c_only_config_still_takes_auto_from_the_observed_constants():
    """internal_rotor_bc drops A before the engine is built, so 'auto' fell
    back to each start's geometry (kappa -0.422 / -0.448 / -0.456)."""
    from runner.run_generic import _build_isotopologue
    iso = {"name": "H2-16O", "masses": [M_O, M_H, M_H], "components": ["A", "B", "C"],
           "obs_b0_mhz": [835840.29, 435351.72, 278138.70], "sigma_mhz": [0.2] * 3,
           "alpha_mhz": [0.0] * 3, "cd_observed": {"DJ": 37.59}}
    out = _build_isotopologue(iso, spectral_model="internal_rotor_bc")
    assert out["component_indices"] == [1, 2]
    assert out["cd_abc_observed"] == [835840.29, 435351.72, 278138.70]


def test_the_validator_names_the_constant_and_accepts_auto():
    from runner.usability import ConfigError, load_config, validate_config
    cfg = load_config(_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml")
    cfg["isotopologues"][0]["cd_observed"] = dict(EXP_H2O)
    cfg["isotopologues"][0]["cd_model_sigma"] = {"dj": 5.0}
    with pytest.raises(ConfigError, match="names no distortion constant"):
        validate_config(cfg)
    cfg["isotopologues"][0]["cd_model_sigma"] = {"DJ": 5.0}
    cfg["isotopologues"][0]["cd_reduction"] = "auto"
    validate_config(cfg)
    cfg["isotopologues"][0]["cd_reduction"] = "X"
    with pytest.raises(ConfigError, match=r"\(H2-16O\)\.cd_reduction"):
        validate_config(cfg)
    from backend.spectral.spectral import SpectralEngine
    isos = _isos(None)
    isos[0]["cd_observed"] = dict(EXP_H2O)
    isos[0]["cd_reduction"] = "auto"
    eng = SpectralEngine(isos, cd_weight=1.0, fit_cd_constants=True)
    assert "cd_reduction" not in eng.isotopologues[0]


def test_a_windows_path_maps_whatever_the_drive_letter_s_case(tmp_path):
    from runner.usability import _rebuilt_path
    (tmp_path / "s").mkdir()
    np.save(tmp_path / "s" / "cov.npy", np.eye(2))
    assert _rebuilt_path("c:\\runs\\R\\s\\cov.npy", "C:\\runs\\R", tmp_path) == (str(tmp_path / "s" / "cov.npy"), True)


def test_an_empty_jacobian_has_rank_zero():
    from backend.spectral.SVD import SubspaceOptimizer
    U, s, Vt, rank = SubspaceOptimizer().decompose(np.zeros((0, 9)))
    assert rank == 0 and s.size == 0


def _water_cfg():
    from runner.usability import load_config
    return load_config(_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml")


def _fit_cfg(cfg):
    import contextlib
    import io
    from runner.run_from_config import build_optimizer_from_config
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        opt = build_optimizer_from_config(cfg, multistart=False, verbose=False)
        opt.run()
    return opt, buf.getvalue()


def test_a_config_can_state_its_model_error_and_one_without_says_so():
    """No config key reached sigma_systematic_constants, so a config fitting
    raw B0 (no corrections) reported measurement precision only -- 0.28 mA
    on analytic water against 6.9 with the corrections' sigma -- while every
    config run, corrected or not, printed that its intervals covered
    measurement precision ONLY."""
    from runner.usability import validate_config
    shipped, log = _fit_cfg(_water_cfg())
    assert "measurement precision ONLY" not in log
    assert set(shipped.model_error_sources().values()) == {"corrections"}
    assert not shipped.model_error_warnings()
    # Raw B0 and nothing stated: the engine's estimate, the default since
    # D-165, and no "no model-error term" warning.
    raw = _water_cfg()
    raw["rovibrational_corrections"] = {"mode": "none"}
    default, _ = _fit_cfg(raw)
    assert set(default.model_error_sources().values()) == {"estimated"}
    assert "no model-error term" not in " ".join(
        default.internal_coordinate_posterior()["warnings"])
    # model_error: {auto: false} asks for measurement precision only, and the
    # report says that is what the widths are.
    off = _water_cfg()
    off["rovibrational_corrections"] = {"mode": "none"}
    off["model_error"] = {"auto": False}
    validate_config(off)
    bare, _ = _fit_cfg(off)
    assert set(bare.model_error_sources().values()) == {None}
    msg = " ".join(bare.internal_coordinate_posterior()["warnings"])
    assert "no model-error term" in msg
    w_bare = bare.internal_coordinate_posterior()["std_err"][0]
    assert default.internal_coordinate_posterior()["std_err"][0] > 5.0 * w_bare
    stated = _water_cfg()
    stated["rovibrational_corrections"] = {"mode": "none"}
    obs = stated["isotopologues"][0]["obs_b0_mhz"]
    stated["isotopologues"][0]["sigma_systematic_mhz"] = [0.01 * float(b) for b in obs]
    validate_config(stated)
    with_sys, _ = _fit_cfg(stated)
    assert set(with_sys.model_error_sources().values()) == {"stated"}
    assert not with_sys.model_error_warnings()
    assert with_sys.internal_coordinate_posterior()["std_err"][0] > 5.0 * w_bare
    auto = _water_cfg()
    auto["rovibrational_corrections"] = {"mode": "none"}
    auto["model_error"] = {"auto": True, "isotopologue_correlation": 0.5}
    validate_config(auto)
    est, _ = _fit_cfg(auto)
    assert set(est.model_error_sources().values()) == {"estimated"}
    assert est.systematic_isotopologue_correlation == 0.5


@pytest.mark.parametrize("edit,said", [
    (lambda c: c["isotopologues"][0].__setitem__("sigma_systematic_mhz", [1.0]), "values for"),
    (lambda c: c["isotopologues"][0].__setitem__("sigma_systematic_mhz", [1.0, -1.0, 1.0]), ">= 0"),
    (lambda c: c["isotopologues"][0].__setitem__("sigma_systematic_mhz", 5.0), "must be a list"),
    (lambda c: c["isotopologues"][0].__setitem__("sigma_includes_systematic", "yes"), "true or false"),
    (lambda c: c.__setitem__("model_error", {"auto": "yes"}), "model_error.auto"),
    (lambda c: c.__setitem__("model_error", {"isotopologue_correlation": 1.5}), r"\[0, 1\]"),
    (lambda c: c.__setitem__("model_error", {"isotopologue_corelation": 0.5}), "unknown key"),
    # Alone the flag did nothing, and the report then said the widths carry
    # no model error though sigma_mhz holds it. Still refused with the
    # estimate on by default (D-165): only a stated value or an explicit
    # auto: true says how much of sigma_mhz is model error.
    (lambda c: c["isotopologues"][0].__setitem__("sigma_includes_systematic", True),
     "nothing says how much"),
    (lambda c: (c["isotopologues"][0].__setitem__("sigma_includes_systematic", True),
                c.__setitem__("model_error", {"auto": False})),
     "nothing says how much"),
])
def test_model_error_keys_are_validated(edit, said):
    from runner.usability import ConfigError, validate_config
    cfg = _water_cfg()
    edit(cfg)
    with pytest.raises(ConfigError, match=said):
        validate_config(cfg)


@pytest.mark.parametrize("edit", [
    lambda c: c["isotopologues"][0].__setitem__("sigma_systematic_mhz", [1.0, 1.0, 1.0]),
    lambda c: c.__setitem__("model_error", {"auto": True}),
])
def test_the_includes_flag_with_something_to_act_on_validates(edit):
    from runner.usability import validate_config
    cfg = _water_cfg()
    cfg["isotopologues"][0]["sigma_includes_systematic"] = True
    edit(cfg)
    validate_config(cfg)


def test_a_stated_model_error_a_correction_replaces_is_named():
    """A correction's sigma replaces a stated gap on its rows (the gap is
    corrected; its sigma is the error left), but it did so without a word:
    a stated 1% or 10% left corrected water's widths unchanged and the label
    read "corrections" as if nothing had been stated."""
    plain, _ = _fit_cfg(_water_cfg())
    stated = _water_cfg()
    obs = stated["isotopologues"][0]["obs_b0_mhz"]
    stated["isotopologues"][0]["sigma_systematic_mhz"] = [0.10 * float(b) for b in obs]
    opt, _ = _fit_cfg(stated)
    assert set(opt.model_error_sources().values()) == {"corrections (stated replaced)"}
    msg = " ".join(opt.model_error_warnings())
    assert "stated model error is not used" in msg and "H2-16O (A, B, C)" in msg
    np.testing.assert_allclose(opt.internal_coordinate_posterior()["std_err"],
                               plain.internal_coordinate_posterior()["std_err"], rtol=1e-9)
    assert not plain.model_error_warnings()


def test_a_dropped_component_keeps_the_stated_label():
    """The given values were matched by position, so once the sanitizer
    dropped a component (A of a near-linear start) no row matched and the
    stated rows were labelled "corrections"."""
    cfg = _water_cfg()
    cfg["rovibrational_corrections"] = {"mode": "none"}
    obs = cfg["isotopologues"][0]["obs_b0_mhz"]
    cfg["isotopologues"][0]["sigma_systematic_mhz"] = [0.01 * float(b) for b in obs]
    import contextlib
    import io
    from runner.run_from_config import build_optimizer_from_config
    with contextlib.redirect_stdout(io.StringIO()):
        opt = build_optimizer_from_config(cfg, multistart=False, verbose=False)
    assert set(opt.model_error_sources().values()) == {"stated"}
    iso = opt.spectral.isotopologues[0]
    for key in ("obs_constants", "sigma_constants", "alpha_constants", "sigma_systematic_constants"):
        if iso.get(key) is not None:   # sliced as sanitize_isotopologues slices them
            iso[key] = list(np.asarray(iso[key], dtype=float).ravel()[1:])
    iso["component_indices"] = [1, 2]
    assert set(opt.model_error_sources().values()) == {"stated"}


def test_per_component_lists_follow_the_internal_rotor_filter():
    """Under internal_rotor_bc the observations kept B and C, but the
    per-component lists (delta_*, sigma_correction_mhz) kept all three and
    the engine dropped them for not matching."""
    from runner.run_generic import _build_isotopologue
    iso = {"name": "x", "masses": [16.0, 1.0, 1.0], "components": ["A", "B", "C"],
           "obs_b0_mhz": [800000.0, 430000.0, 270000.0], "sigma_mhz": [0.1, 0.1, 0.1],
           "sigma_systematic_mhz": [9.0, 4.0, 3.0], "delta_vib_mhz": [1.0, 2.0, 3.0],
           "sigma_includes_systematic": True}
    out = _build_isotopologue(iso, spectral_model="internal_rotor_bc")
    assert out["component_indices"] == [1, 2]
    assert out["sigma_systematic_constants"] == [4.0, 3.0]
    assert out["delta_vib_constants"] == [2.0, 3.0]
    assert out["sigma_constants_include_systematic"] is True


def test_residual_only_skips_the_distortion_jacobian(cd_fit, monkeypatch):
    """want_jacobian=False exists to skip the Jacobian, and the distortion
    rows' finite-difference block is its costliest part; the residual-only
    test's fixture has no distortion rows, so a build of that block there
    went unseen (mutation: always building it left that file passing)."""
    sp = cd_fit.spectral
    assert sp._cd_rows_active(), "premise: the fit has distortion rows"
    calls = []
    real = sp._cd_jacobian

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(sp, "_cd_jacobian", counting)
    J, r_full = sp.stacked(cd_fit.coords)
    assert J is not None and calls, "premise: the full call builds the block"
    del calls[:]
    J, r = sp.stacked(cd_fit.coords, want_jacobian=False)
    assert J is None and not calls
    np.testing.assert_array_equal(r, r_full)


def test_observed_keys_the_rows_do_not_know_are_named_not_dropped():
    """The S reduction's d1 and d2 (or a typo) in cd_observed were filtered
    out before the 'not fitted' warning was built, so they vanished without a
    word (T-112). They are now named with the other unfitted keys."""
    from backend.spectral.spectral import SpectralEngine
    m = [15.9949146196, 1.00782503207, 1.00782503207]
    iso = {"name": "H2O", "masses": m, "obs_constants": [835840.3, 435351.7, 278138.7],
           "sigma_constants": [1.0, 1.0, 1.0],
           "cd_observed": {"DJ": 37.59, "DJK": -172.9, "d1": -15.0, "d2": -0.4, "DJx": 1.0},
           "cd_reduction": "S"}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        eng = SpectralEngine([iso], cd_weight=1.0, fit_cd_constants=True)
    assert {"d1", "d2", "DJx"} <= set(eng.cd_unfitted_keys)
    assert "DJ" not in eng.cd_unfitted_keys and "DJK" not in eng.cd_unfitted_keys
