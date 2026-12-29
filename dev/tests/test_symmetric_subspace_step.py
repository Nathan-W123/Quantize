"""The joint step solved inside the imposed group's symmetric directions
(symmetric_subspace_step, D-480).

Solve-then-symmetrise stops where the symmetric part of M^-1 b vanishes, not
where the symmetric part of the gradient does; an isotopologue that breaks
the group (HDO under C2v) separates the two (D-479). Measured here on the
analytic water surface with H2O, D2O and HDO: off, the fit stops 0.94
posterior widths from its own optimum and the bootstrap refuses 8 of 8
refits; on, 2e-11 widths (Cartesian), 6e-6 (internal), and 8 of 8 usable.
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / ".github"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
from backend.quantize import MolecularOptimizer  # noqa: E402
from backend.spectral.SVD import SubspaceOptimizer  # noqa: E402

M_H2O = [15.9949146196, 1.00782503207, 1.00782503207]
M_D2O = [15.9949146196, 2.0141017778, 2.0141017778]
M_HDO = [15.99491461956, 1.00782503207, 2.01410177785]


def _iso(name, masses, b0, sigma):
    return {"name": name, "masses": masses, "obs_constants": list(b0), "sigma_constants": list(sigma)}


SYMMETRIC = [_iso("H2O", M_H2O, [835840.29, 435351.72, 278138.70], [0.2] * 3),
             _iso("D2O", M_D2O, [462324.0, 218038.0, 145258.0], [0.2] * 3)]
WITH_HDO = SYMMETRIC + [_iso("HDO", M_HDO, [701932.3, 272913.3, 192055.2], [0.3, 0.2, 0.2])]


def _coords(r=0.97, deg=103.0):
    th = np.radians(deg)
    return np.array([[0.0, 0.0, 0.0],
                     [r * np.sin(th / 2), r * np.cos(th / 2), 0.0],
                     [-r * np.sin(th / 2), r * np.cos(th / 2), 0.0]])


def _fit(on, isotopologues=WITH_HDO, mode="cartesian", symmetry="C2v", log=None):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        opt = MolecularOptimizer(
            elems=["O", "H", "H"], coords=_coords(), isotopologues=isotopologues,
            quantum_backend="analytic_water", use_autoconfig=False, max_iter=200,
            quantum_prior_sigma_ang=0.02, auto_systematic_sigma=False, symmetry=symmetry,
            coordinate_mode=mode, symmetric_subspace_step=on)
        x = opt.run()
    if log is not None:
        log.append(buf.getvalue())
    return opt, np.asarray(x, dtype=float)


# ── The solve ───────────────────────────────────────────────────────────────

def _problem(seed=3, n=6, m=9):
    rng = np.random.default_rng(seed)
    J = rng.normal(size=(m, n))
    r = rng.normal(size=m)
    L = rng.normal(size=(n, n))
    H = L @ L.T + 0.1 * np.eye(n)
    g = rng.normal(size=n)
    return J, r, g, H


_L = np.random.default_rng(11).normal(size=(6, 6))


@pytest.mark.parametrize("terms", ["damping only", "curvature correction", "isotropic prior"])
def test_the_restricted_step_minimises_the_step_s_own_model_over_the_subspace(terms):
    """dp = S y with S^T (M dp - b) = 0, M and b the full step's system, with
    each term the full system carries. M is read back from full solves
    (dp(g) = M^-1 (J^T r - a g) is linear in g), so the check does not
    repeat the restricted code."""
    J, r, g, H = _problem()
    n, a = g.size, 0.7
    ctor, kw = {}, {}
    if terms == "curvature correction":
        kw["curvature_correction"] = 5.0 * (_L @ _L.T)
    elif terms == "isotropic prior":
        ctor["isotropic_prior_sigma_ang"] = 0.05
        kw["prior_displacement"] = np.random.default_rng(12).normal(size=n) * 0.01
    opt = SubspaceOptimizer(objective_mode="joint", lambda_damp=1e-3, **ctor)
    full = lambda gg: opt._joint_step(J, r, gg, H, a, **kw)  # noqa: E731
    base = full(np.zeros(n))
    Minv = np.column_stack([(base - full(e)) / a for e in np.eye(n)])
    M = np.linalg.inv(Minv)
    b = M @ full(g)
    S = np.linalg.qr(np.random.default_rng(8).normal(size=(n, 3)))[0]
    dp = opt._joint_step(J, r, g, H, a, subspace=S, **kw)
    np.testing.assert_allclose(S @ (S.T @ dp), dp, atol=1e-12)          # in the subspace
    np.testing.assert_allclose(S.T @ (M @ dp - b), 0.0, atol=1e-9 * np.abs(b).max())
    if terms != "damping only":
        return
    # The whole space restricts nothing; an empty subspace allows no step.
    np.testing.assert_allclose(opt._joint_step(J, r, g, H, a, subspace=np.eye(n)), full(g),
                               rtol=1e-10, atol=1e-13)
    assert not np.any(opt._joint_step(J, r, g, H, a, subspace=np.zeros((n, 0))))
    with pytest.raises(ValueError, match="rows"):
        opt._joint_step(J, r, g, H, a, subspace=np.eye(n + 1))


def test_the_split_step_refuses_a_subspace():
    J, r, g, H = _problem()
    opt = SubspaceOptimizer(objective_mode="split")
    with pytest.raises(ValueError, match="joint objective only"):
        opt.step(J, r, g, H, subspace=np.eye(g.size))
    with pytest.raises(ValueError, match="joint objective only"):
        with contextlib.redirect_stdout(io.StringIO()):
            MolecularOptimizer(elems=["O", "H", "H"], coords=_coords(), isotopologues=SYMMETRIC,
                               quantum_backend="analytic_water", use_autoconfig=False,
                               objective_mode="split", symmetric_subspace_step=True)


# ── The fit ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["cartesian", "internal"])
def test_with_a_symmetry_breaking_species_the_fit_reaches_its_own_optimum(mode):
    """Off: 0.94-0.95 widths short (the D-479 bias). On: at the mode, and the
    bond moves by the stop-short (0.07 mA here)."""
    log = []
    off, x_off = _fit(False, mode=mode)
    on, x_on = _fit(True, mode=mode, log=log)
    assert off.distance_to_mode(x_off) > 0.5
    assert on.distance_to_mode(x_on) < 1e-4
    r = lambda x: np.linalg.norm(x[1] - x[0])  # noqa: E731
    assert r(x_on) - r(x_off) == pytest.approx(6.8e-5, abs=1.5e-5)
    assert r(x_on) == pytest.approx(np.linalg.norm(x_on[2] - x_on[0]), abs=1e-9)   # still C2v
    assert "joint steps solved inside the C2v-symmetric directions" in log[0]


@pytest.mark.parametrize("mode", ["cartesian", "internal"])
def _forced_fallback_fit(monkeypatch, on):
    """Internal mode; the first internal step reads as not realised and is
    refused, so the Cartesian fallback takes over for the rest of the pass
    (as test_dihedral_step_wrap forces it)."""
    import backend.quantize as Q
    real_bt, real_ratio = Q.apply_internal_step, Q.MolecularOptimizer._joint_step_ratio
    n = {"bt": 0, "r": 0}

    def bt(*a, **k):
        t, e = real_bt(*a, **k)
        n["bt"] += 1
        return t, (1.0 if n["bt"] == 1 else e)

    def ratio(self, *a, **k):
        n["r"] += 1
        ok, rho = real_ratio(self, *a, **k)
        return (False, rho) if n["r"] == 1 else (ok, rho)

    monkeypatch.setattr(Q, "apply_internal_step", bt)
    monkeypatch.setattr(Q.MolecularOptimizer, "_joint_step_ratio", ratio)
    return _fit(on, mode="internal")


@pytest.mark.parametrize("on", [False, True])
def test_the_cartesian_fallback_steps_in_the_symmetric_directions_too(monkeypatch, on):
    """Off it stops short as the internal step does; on it reaches the mode."""
    opt, x = _forced_fallback_fit(monkeypatch, on)
    assert opt._ic_fallback_steps > 0
    assert sum(bool(h["cartesian_fallback"]) for h in opt.history) > 1
    if on:
        assert opt.distance_to_mode(x) < 1e-4
    else:
        assert opt.distance_to_mode(x) > 0.5


@pytest.mark.parametrize("mode", ["cartesian", "internal"])
def test_without_one_both_steps_reach_the_same_optimum(mode):
    """Where every species keeps the group the old step was right: the two
    agree to the fit's own tolerance."""
    off, x_off = _fit(False, isotopologues=SYMMETRIC, mode=mode)
    on, x_on = _fit(True, isotopologues=SYMMETRIC, mode=mode)
    assert off.distance_to_mode(x_off) < 1e-3
    assert on.distance_to_mode(x_on) < 1e-3
    assert np.abs(x_on - x_off).max() < 2e-6


def test_with_no_group_imposed_the_setting_changes_nothing():
    log = []
    _, x_off = _fit(False, symmetry=None)
    on, x_on = _fit(True, symmetry=None, log=log)
    assert on._step_subspace() is None
    np.testing.assert_array_equal(x_on, x_off)
    assert "symmetric directions" not in log[0]


def test_off_is_the_default():
    with contextlib.redirect_stdout(io.StringIO()):
        opt = MolecularOptimizer(elems=["O", "H", "H"], coords=_coords(), isotopologues=WITH_HDO,
                                 quantum_backend="analytic_water", use_autoconfig=False,
                                 symmetry="C2v")
    assert opt._symmetric_subspace_step is False
    assert opt._step_subspace() is None


def test_the_subspace_is_the_group_s_symmetric_directions():
    """Cartesian: an orthonormal basis of the projector's range. Internal:
    its image under B, orthonormal, with the symmetric rigid motions (which
    B sends to zero) dropped."""
    on, x = _fit(True, mode="cartesian")
    S = on._step_subspace()
    P = on.symmetry.projection
    np.testing.assert_allclose(S.T @ S, np.eye(S.shape[1]), atol=1e-12)
    np.testing.assert_allclose(S @ S.T, P, atol=1e-12)
    from backend.internal.internal_fit import InternalCoordinateSet
    B = InternalCoordinateSet(x, on.elems).active_B_matrix(x)
    Sq = on._step_subspace(Bq=B)
    np.testing.assert_allclose(Sq.T @ Sq, np.eye(Sq.shape[1]), atol=1e-10)
    # Water under C2v: two symmetric internal motions (symmetric stretch, bend).
    assert Sq.shape[1] == 2
    proj = Sq @ (Sq.T @ (B @ S))
    np.testing.assert_allclose(proj, B @ S, atol=1e-10)


# ── The bootstrap ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["cartesian", "internal"])
def test_the_bootstrap_keeps_its_refits(mode, tmp_path):
    from backend.uncertainty_v2.bootstrap import BootstrapEngine
    from backend.uncertainty_v2.models import BootstrapConfig
    usable = {}
    for on in (False, True):
        opt, _ = _fit(on, mode=mode)
        cfg = BootstrapConfig(n_samples=8, max_workers=1, seed=5, persist_samples=False)
        with contextlib.redirect_stdout(io.StringIO()):
            usable[on] = BootstrapEngine(opt, cfg).run(base_workdir=str(tmp_path)).usable_samples
    assert usable == {False: 0, True: 8}


# ── The config ──────────────────────────────────────────────────────────────

def test_the_config_key_reaches_the_optimiser_and_split_refuses_it():
    from runner.run_generic import build_run_inputs
    from runner.usability import ConfigError, load_config, validate_config
    cfg = load_config(ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml")
    cfg["optimizer"] = {"symmetric_subspace_step": True}
    validate_config(cfg)
    with contextlib.redirect_stdout(io.StringIO()):
        kw = build_run_inputs(cfg, verbose=False)["optimizer_kwargs"]
    assert kw["symmetric_subspace_step"] is True
    cfg["optimizer"] = {"symmetric_subspace_step": "yes"}
    with pytest.raises(ConfigError, match="true or false"):
        validate_config(cfg)
    cfg["optimizer"] = {"symmetric_subspace_step": True, "objective_mode": "split"}
    with pytest.raises(ConfigError, match="joint objective"):
        validate_config(cfg)
    cfg["optimizer"] = {}
    with contextlib.redirect_stdout(io.StringIO()):
        kw = build_run_inputs(cfg, verbose=False)["optimizer_kwargs"]
    assert "symmetric_subspace_step" not in kw
