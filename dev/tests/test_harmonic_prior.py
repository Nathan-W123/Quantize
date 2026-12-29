"""prior_surface: harmonic -- a fixed quadratic in place of the fit's surface.

backend.spectral.harmonic_prior replaces every energy, gradient and Hessian the
fit reads with the tilted surface's quadratic expansion at its minimum, in that
minimum's Eckart frame, for the paper's ablation (backlog B16). These tests
pin: the bowl's derivatives and its invariance to rigid motion, that it agrees
with the surface at the expansion point, that only the fit reads it (the
corrections and the tilt stay on the real surface), that the fit makes no
quantum call, and that the default ("real") is untouched. No quantum
chemistry: the analytic water surfaces stand in.
"""
from __future__ import annotations

import contextlib
import copy
import io
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
from backend.quantum import ANG_TO_BOHR  # noqa: E402
from backend.registry import get_backend  # noqa: E402
from backend.spectral import bond_offset_tilt as T  # noqa: E402
from backend.spectral import harmonic_prior as HP  # noqa: E402

WATER = np.array([[0.0, 0.0, 0.0], [0.0, 0.7572, 0.5865], [0.0, -0.7572, 0.5865]])
ELEMS = ["O", "H", "H"]
CONFIG = _ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml"

PYRAMID = np.array([[0.0, 0.0, 0.12], [0.94, 0.0, -0.27], [-0.47, 0.81, -0.27], [-0.47, -0.81, -0.27]])
PLANAR = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.21], [0.0, 0.94, -0.58], [0.0, -0.94, -0.58]])
LINEAR = np.array([[0.0, 0.0, -1.06], [0.0, 0.0, 0.0], [0.0, 0.0, 1.15]])
SHAPES = {"pyramid": (PYRAMID, [14.0, 1.0, 1.0, 1.0]), "planar": (PLANAR, [12.0, 16.0, 1.0, 1.0]),
          "linear": (LINEAR, [1.0, 12.0, 14.0])}


def _rotation(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def _bowl(x0, masses, seed=0, g_scale=0.0):
    rng = np.random.default_rng(seed)
    n = x0.size
    A = rng.normal(size=(n, n))
    H = 0.3 * A.T @ A / n + 0.1 * np.eye(n)
    g = g_scale * rng.normal(size=n)
    return HP.Bowl.from_surface(x0, -76.0, g, H, masses)


def _fd_gradient(bowl, x, h=1e-6):
    flat = x.ravel()
    out = np.empty(flat.size)
    for k in range(flat.size):
        e = np.zeros(flat.size)
        e[k] = h
        out[k] = (bowl.energy_at((flat + e).reshape(x.shape))
                  - bowl.energy_at((flat - e).reshape(x.shape))) / (2 * h * ANG_TO_BOHR)
    return out


# ---- the bowl itself ---------------------------------------------------------

@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_eckart_place_undoes_any_rigid_motion(shape):
    x0, m = SHAPES[shape]
    rng = np.random.default_rng(1)
    x = x0 + (0.0 if shape == "linear" else 0.02) * rng.normal(size=x0.shape)
    if shape == "linear":
        x = x0.copy()
        x[:, 2] += 0.02 * rng.normal(size=len(x0))
    moved = x @ _rotation(2).T + np.array([0.3, -1.1, 0.7])
    assert np.allclose(HP.eckart_place(moved, x0, m), HP.eckart_place(x, x0, m), atol=1e-12)
    assert np.allclose(HP.eckart_place(x0 @ _rotation(3).T + 2.0, x0, m), x0, atol=1e-12)


def test_a_planar_reference_never_gets_a_mirror_image():
    """The overlay on a planar reference is as good with a reflection; only a
    proper rotation keeps a displaced, non-planar geometry the same molecule."""
    x = PLANAR + 0.02 * np.random.default_rng(1).normal(size=PLANAR.shape)
    m = SHAPES["planar"][1]
    ref = HP.eckart_place(x, PLANAR, m)
    for s in range(40):
        assert np.allclose(HP.eckart_place(x @ _rotation(s).T + 0.5, PLANAR, m), ref, atol=1e-10)


def test_the_placement_meets_the_mass_weighted_eckart_conditions():
    """sum m_i x0_i x (x_i - x0_i) = 0 and equal centres of mass, with the
    masses: an unweighted overlay fails both."""
    m = np.array(SHAPES["pyramid"][1])
    x = PYRAMID + 0.05 * np.random.default_rng(3).normal(size=PYRAMID.shape)
    a = HP.eckart_place(x @ _rotation(5).T + 1.0, PYRAMID, m)
    c0 = m @ PYRAMID / m.sum()
    assert np.allclose(m @ a / m.sum(), c0, atol=1e-12)
    assert np.allclose((m[:, None] * np.cross(PYRAMID - c0, a - c0)).sum(axis=0), 0.0, atol=1e-10)
    b = HP.eckart_place(x, PYRAMID, np.ones(4))
    assert np.abs((m[:, None] * np.cross(PYRAMID - c0, b - m @ b / m.sum())).sum(axis=0)).max() > 1e-3


@pytest.mark.parametrize("off", [0.0, 3e-8, 1e-6, 1e-5, 1e-4])
def test_a_linear_minimum_with_noise_keeps_both_bends(off):
    """A linear molecule's minimum found by a search sits slightly off its
    axis. Both degenerate bends must stay, and turning the molecule must not
    change the energy."""
    m = SHAPES["linear"][1]
    x0 = LINEAR.copy()
    x0[1, 0] += off
    k = np.array([1.0, -2.0, 1.0])
    H = np.zeros((9, 9))
    for ax, f in ((0, 0.05), (1, 0.05), (2, 0.0)):
        v = np.zeros((3, 3))
        v[:, ax] = k
        H += f * np.outer(v.ravel(), v.ravel())
    s = np.zeros((3, 3))
    s[:, 2] = [1.0, 0.0, -1.0]
    H += 0.4 * np.outer(s.ravel(), s.ravel())
    b = HP.Bowl.from_surface(x0, 0.0, np.zeros(9), H, m)
    bend = []
    for ax in (0, 1):
        x = LINEAR.copy()
        x[1, ax] += 0.01
        bend.append(b.energy_at(x))
        assert b.energy_at(x @ _rotation(7).T) == pytest.approx(b.energy_at(x), rel=1e-6)
    assert min(bend) > 1e-6 and bend[0] == pytest.approx(bend[1], rel=0.05)
    # The curvature at the centre has the stretch and two equal bends.
    ev = np.sort(np.linalg.eigvalsh(b.hessian_bohr))[::-1]
    assert ev[0] == pytest.approx(0.8, rel=0.2) and ev[1] > 0.05 and ev[2] > 0.05
    assert ev[1] == pytest.approx(ev[2], rel=1e-3)


def test_only_the_linear_reference_molecules_count_as_linear():
    from dev.monofluoro_references import CALIBRATION_ONLY, ISOCYANIC_ACID, MOLECULES, MOLECULES_SET2, OZONE
    from dev.validation_references import VALIDATION_SET
    linear = set()
    for mol in [*MOLECULES, *MOLECULES_SET2, *CALIBRATION_ONLY, *VALIDATION_SET, ISOCYANIC_ACID, OZONE]:
        x = np.asarray(mol.geometry, dtype=float)
        if HP._is_linear(x - x.mean(axis=0), np.ones(len(x))):
            linear.add(mol.key)
    assert linear == {"fluoroacetylene", "hydrogen_cyanide"}


def test_the_uncertainty_command_refuses_the_harmonic_surface():
    """It would otherwise report widths of a different fit, silently."""
    from runner.run_from_config import build_optimizer_from_config
    from runner.usability import ConfigError
    cfg = copy.deepcopy(yaml.safe_load(CONFIG.read_text()))
    cfg["prior_surface"] = "harmonic"
    with pytest.raises(ConfigError, match="only for quantize run"):
        build_optimizer_from_config(cfg, verbose=False)


def test_every_result_says_which_surface_it_used():
    """run_multistart's serial and parallel paths both hand over surface_info."""
    from backend import multistart as MS
    rows = [{}, {}]
    MS._attach_offsets(rows, None, None, {"surface": "harmonic"})
    assert all(r["prior_surface"] == {"surface": "harmonic"} for r in rows)
    import inspect
    src = inspect.getsource(MS.run_multistart)
    assert src.count("_attach_offsets(") == src.count("_attach_offsets(results, offsets_info, start_symmetry, surface_info)") == 2


@pytest.mark.parametrize("shape", ["pyramid", "planar"])
def test_energy_and_gradient_follow_the_molecule_under_rigid_motion(shape):
    x0, m = SHAPES[shape]
    bowl = _bowl(x0, m, g_scale=1e-3)
    x = x0 + 0.01 * np.random.default_rng(4).normal(size=x0.shape)
    R = _rotation(5)
    moved = x @ R.T + np.array([0.5, 0.2, -0.4])
    assert bowl.energy_at(moved) == pytest.approx(bowl.energy_at(x), abs=1e-12)
    g, gm = bowl.gradient_at(x).reshape(-1, 3), bowl.gradient_at(moved).reshape(-1, 3)
    assert np.allclose(gm, g @ R.T, atol=1e-9)


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_gradient_is_the_energys_derivative_and_has_no_rigid_part(shape):
    x0, m = SHAPES[shape]
    bowl = _bowl(x0, m, seed=6, g_scale=1e-3)
    x = x0 + 0.01 * np.random.default_rng(7).normal(size=x0.shape)
    if shape == "linear":
        x = x0.copy()
        x[:, 2] += 0.01 * np.random.default_rng(7).normal(size=len(x0))
    g = bowl.gradient_at(x)
    assert np.allclose(g, _fd_gradient(bowl, x), atol=1e-8)
    gg = g.reshape(-1, 3)
    assert np.allclose(gg.sum(axis=0), 0.0, atol=1e-9)                  # no net force
    c = x - x.mean(axis=0)
    assert np.allclose(np.cross(c, gg).sum(axis=0), 0.0, atol=1e-9)     # no net torque


@pytest.mark.parametrize("shape", ["pyramid", "planar"])
def test_at_the_centre_the_bowl_is_the_surfaces_expansion(shape):
    x0, m = SHAPES[shape]
    bowl = _bowl(x0, m, seed=8, g_scale=1e-3)
    assert np.allclose(bowl.gradient_at(x0), bowl.gradient_bohr, atol=1e-10)
    flat = _bowl(x0, m, seed=8, g_scale=0.0)
    assert np.allclose(flat.hessian_at(x0), flat.hessian_bohr, atol=1e-6)
    # A rigid part handed in is not kept: a real surface has none.
    P = HP.rigid_free_projector(x0)
    assert np.allclose(P @ bowl.hessian_bohr @ P, bowl.hessian_bohr, atol=1e-12)
    assert np.allclose(P @ bowl.gradient_bohr, bowl.gradient_bohr, atol=1e-14)


def test_hessian_is_the_gradients_derivative_away_from_the_centre():
    x0, m = SHAPES["pyramid"]
    bowl = _bowl(x0, m, seed=9, g_scale=1e-3)
    x = x0 + 0.02 * np.random.default_rng(10).normal(size=x0.shape)
    H = bowl.hessian_at(x)
    h = 3e-4
    flat = x.ravel()
    for k in (0, 4, 11):
        e = np.zeros(flat.size)
        e[k] = h
        col = (bowl.gradient_at((flat + e).reshape(x.shape))
               - bowl.gradient_at((flat - e).reshape(x.shape))) / (2 * h * ANG_TO_BOHR)
        assert np.allclose(H[:, k], col, atol=1e-6)
    assert np.allclose(H, H.T)


def test_the_bowl_round_trips_through_a_dict():
    x0, m = SHAPES["planar"]
    b = _bowl(x0, m, seed=11, g_scale=1e-3)
    c = HP.Bowl.from_dict(b.as_dict())
    x = x0 + 0.01
    assert c.energy_at(x) == b.energy_at(x) and np.array_equal(c.gradient_at(x), b.gradient_at(x))


def test_resolve_surface_and_the_config_check():
    from runner.usability import ConfigError, validate_config
    assert HP.resolve_surface(None) == "real" and HP.resolve_surface(" Harmonic ") == "harmonic"
    with pytest.raises(ValueError, match="prior_surface"):
        HP.resolve_surface("quadratic")
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["prior_surface"] = "bowl"
    with pytest.raises(ConfigError, match="prior_surface"):
        validate_config(cfg)


# ---- the backend and the optimizer -----------------------------------------

class _NoQuantum:
    method, basis = "m", "b"

    def run_gradient(self, coords_ang):
        raise AssertionError("the fit called the real surface")

    run_hessian = run_gradient

    def run_rovib(self, coords_ang, isotopologues=None):
        return "rovib"

    def optimise(self, coords_ang):
        raise AssertionError("never")

    def run_hessians(self, coords_list, workers=2):
        raise AssertionError("never")


def test_the_backend_reads_only_the_bowl():
    x0, m = SHAPES["pyramid"]
    be = HP.HarmonicBackend(_NoQuantum(), _bowl(x0, m))
    x = x0 + 0.003
    r = be.run_hessian(x)
    assert r.hessian_bohr.shape == (12, 12) and be.run_gradient(x).energy == pytest.approx(r.energy)
    assert be.run_rovib(x) == "rovib" and be.method == "m"
    for name in ("optimise", "run_hessians"):
        assert not hasattr(be, name)
    assert be.calls == {"gradient": 1, "hessian": 1}


def _iso():
    return {"name": "H2-16O", "masses": [15.99491461956, 1.00782503207, 1.00782503207],
            "obs_constants": [835840.3, 435351.7, 278138.7], "sigma_constants": [0.2, 0.2, 0.2],
            "alpha_constants": [0.0, 0.0, 0.0], "component_indices": [0, 1, 2]}


def test_only_the_fit_reads_the_bowl_and_the_default_has_none():
    from backend.quantize import MolecularOptimizer
    tilt = {"pairs": [[0, 1], [0, 2]], "tau_ha_per_bohr": [0.01, 0.01], "level": "x/y"}
    bowl = HP.Bowl.from_surface(WATER, -76.0, np.zeros(9), np.eye(9), [16.0, 1.0, 1.0])
    with contextlib.redirect_stdout(io.StringIO()):
        opt = MolecularOptimizer(elems=ELEMS, coords=WATER, isotopologues=[_iso()],
                                 quantum_backend="analytic_water", harmonic_from_hessian=True,
                                 coordinate_mode="cartesian", quantum_tilt=tilt, quantum_bowl=bowl.as_dict())
        plain = MolecularOptimizer(elems=ELEMS, coords=WATER, isotopologues=[_iso()],
                                   quantum_backend="analytic_water", harmonic_from_hessian=True,
                                   coordinate_mode="cartesian", quantum_tilt=tilt)
    assert isinstance(opt._backend, HP.HarmonicBackend)
    assert isinstance(opt._backend._inner, T.TiltedBackend)
    real = opt._real_backend()
    assert not isinstance(real, (HP.HarmonicBackend, T.TiltedBackend)) and real is opt._backend._inner._inner
    assert not isinstance(opt._corr_backend, (HP.HarmonicBackend, T.TiltedBackend))
    with pytest.raises(RuntimeError, match="prior_surface: harmonic"):
        opt._real_surface_hessian(np.eye(9), WATER)
    assert plain.quantum_bowl is None and not isinstance(plain._backend, HP.HarmonicBackend)
    with pytest.raises(ValueError, match="geometry"):
        with contextlib.redirect_stdout(io.StringIO()):
            MolecularOptimizer(elems=ELEMS, coords=WATER, isotopologues=[_iso()], quantum_backend="analytic_water",
                               quantum_bowl=HP.Bowl.from_surface(PYRAMID, 0.0, np.zeros(12), np.eye(12),
                                                                 [1.0] * 4))


# ---- the run's shared bowl -----------------------------------------------------

def _surface_min(name):
    from scipy.optimize import minimize
    be = get_backend(name)(elems=ELEMS)

    def f(flat):
        r = be.run_gradient(flat.reshape(-1, 3))
        return float(r.energy), np.ravel(r.gradient_bohr) * ANG_TO_BOHR

    x = minimize(f, WATER.ravel(), jac=True, method="BFGS", options={"gtol": 1e-11}).x.reshape(-1, 3)
    return be, x, np.asarray(be.run_hessian(x).hessian_bohr, dtype=float)


class _Counting:
    def __init__(self, inner):
        self.inner, self.n = inner, {"gradient": 0, "hessian": 0}

    def run_gradient(self, x):
        self.n["gradient"] += 1
        return self.inner.run_gradient(x)

    def run_hessian(self, x):
        self.n["hessian"] += 1
        return self.inner.run_hessian(x)


def test_the_shared_bowl_is_the_tilted_surfaces_expansion_at_its_minimum(monkeypatch):
    from backend import multistart as MS
    be, x_fit, H_fit = _surface_min("analytic_water_detuned")
    monkeypatch.setattr(T, "make_reference_backend", lambda kw, el: get_backend("analytic_water")(elems=el))
    kw = {"quantum_backend": "analytic_water_detuned", "orca_method": "x", "orca_basis": "y"}
    capture = {"backend": be, "corr_at_fit_level": True, "min_coords": x_fit, "min_hessian_bohr": H_fit}
    with contextlib.redirect_stdout(io.StringIO()):
        kw2, info = MS._shared_bond_offset_tilt(ELEMS, kw, "auto", capture, targets="mp2")
    assert info["applied"] and len(info["minimum_ang"]) == 3
    counting = _Counting(be)
    with contextlib.redirect_stdout(io.StringIO()):
        kw3, binfo = MS._shared_harmonic_prior(ELEMS, kw2, dict(capture, backend=counting), info)
    bowl = HP.Bowl.from_dict(kw3["quantum_bowl"])
    x_t = np.asarray(info["minimum_ang"])
    assert np.array_equal(bowl.coords_ang, x_t) and counting.n == {"gradient": 0, "hessian": 1}
    tb = T.TiltedBackend(be, kw2["quantum_tilt"]["pairs"], kw2["quantum_tilt"]["tau_ha_per_bohr"])
    ref = tb.run_hessian(x_t)
    P = HP.rigid_free_projector(x_t)
    assert np.allclose(bowl.hessian_at(x_t), P @ ref.hessian_bohr @ P, atol=1e-5)
    assert np.allclose(bowl.gradient_at(x_t), P @ np.ravel(ref.gradient_bohr), atol=1e-9)
    assert bowl.energy_at(x_t) == pytest.approx(ref.energy, abs=1e-12)
    assert binfo["real_hessians"] == 1 and binfo["leftover_gradient_ha_per_bohr"] < 2e-4
    # Untilted: the real surface's own minimum, its held Hessian, no Hessian call.
    counting = _Counting(be)
    with contextlib.redirect_stdout(io.StringIO()):
        kw4, binfo = MS._shared_harmonic_prior(ELEMS, kw, dict(capture, backend=counting), {"applied": False})
    assert counting.n == {"gradient": 1, "hessian": 0} and binfo["real_hessians"] == 0
    assert np.array_equal(HP.Bowl.from_dict(kw4["quantum_bowl"]).coords_ang, x_fit)
    for bad_kw, bad_cap, bad_info, why in [
            ({**kw, "spectral_only": True}, capture, {}, "spectral-only"),
            (kw, {}, {}, "held at the fit level"),
            (kw, dict(capture, corr_at_fit_level=False), {}, "held at the fit level"),
            (kw2, capture, {"applied": True}, "tilted minimum")]:
        with pytest.raises(ValueError, match=why):
            MS._shared_harmonic_prior(ELEMS, bad_kw, bad_cap, bad_info)


def _run(monkeypatch, surface):
    """water_analytic_endtoend on the detuned surface with MP2-style targets
    from the analytic one (a real tilt), three starts in this process."""
    from backend import multistart as MS
    from backend.quantize import MolecularOptimizer
    from runner.run_generic import main as run_generic
    cls = get_backend("analytic_water_detuned")
    monkeypatch.setattr(cls, "supports_parallel", False)
    monkeypatch.setattr(T, "make_reference_backend", lambda kw, el: get_backend("analytic_water")(elems=el))
    # The analytic surfaces have no frozen-core MP2; the analytic one stands in.
    monkeypatch.setattr(T, "reference_backend_problem", lambda name: None)
    calls = {"n": 0, "at_build": None}
    g0, h0 = cls.run_gradient, cls.run_hessian

    def g(self, x):
        calls["n"] += 1
        return g0(self, x)

    def h(self, x):
        calls["n"] += 1
        return h0(self, x)
    monkeypatch.setattr(cls, "run_gradient", g)
    monkeypatch.setattr(cls, "run_hessian", h)
    share0 = MS._shared_harmonic_prior

    def share(*a, **k):
        out = share0(*a, **k)
        calls["at_build"] = calls["n"]
        return out
    monkeypatch.setattr(MS, "_shared_harmonic_prior", share)
    opts = []
    init0 = MolecularOptimizer.__init__

    def init(self, *a, **k):
        init0(self, *a, **k)
        opts.append(self)
    monkeypatch.setattr(MolecularOptimizer, "__init__", init)
    cfg = copy.deepcopy(yaml.safe_load(CONFIG.read_text()))
    cfg["quantum"]["backend"] = "analytic_water_detuned"
    cfg["bond_targets"] = "mp2"
    cfg["preset"] = "BALANCED"
    cfg["output"] = {"artifacts": False}
    if surface is not None:
        cfg["prior_surface"] = surface
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        res = run_generic(cfg, refresh_hessian=True)
    best = res["best"]
    opt = [o for o in opts if getattr(o, "history", None) is best.get("history")][-1]
    return res, opt, calls, buf.getvalue()


@pytest.fixture(scope="module")
def two_runs():
    mp = pytest.MonkeyPatch()
    try:
        real = _run(mp, None)
    finally:
        mp.undo()
    mp = pytest.MonkeyPatch()
    try:
        bowl = _run(mp, "harmonic")
    finally:
        mp.undo()
    return real, bowl


def test_the_harmonic_run_fits_the_same_data_without_quantum_calls(two_runs):
    (res_r, opt_r, calls_r, log_r), (res_b, opt_b, calls_b, log_b) = two_runs
    assert "prior_surface" not in res_r["best"] and "[prior] fixed quadratic" not in log_r
    assert res_b["best"]["prior_surface"]["surface"] == "harmonic" and "[prior] fixed quadratic" in log_b
    assert isinstance(opt_b._backend, HP.HarmonicBackend) and not isinstance(opt_r._backend, HP.HarmonicBackend)
    # Not one real-surface call after the bowl was built: every start, its
    # Hessian refresh and its posterior read the bowl.
    assert calls_b["at_build"] is not None and calls_b["n"] == calls_b["at_build"]
    assert calls_r["n"] > calls_b["n"]
    # The same data term: corrections, sigmas and weighting are the real
    # surface's in both runs (rows equal at any geometry).
    c = np.asarray(res_r["best"]["coords"], dtype=float) + 0.001
    rows_r = opt_r.spectral.stacked(c, want_jacobian=False)[1]
    rows_b = opt_b.spectral.stacked(c, want_jacobian=False)[1]
    assert np.allclose(rows_r, rows_b, rtol=0, atol=1e-10)
    # Close to the real surface's answer: the tilted analytic surface is
    # nearly harmonic over the fit's few-mA move.
    xr, xb = (np.asarray(r["best"]["coords"], dtype=float) for r in (res_r, res_b))
    assert abs(np.linalg.norm(xr[1] - xr[0]) - np.linalg.norm(xb[1] - xb[0])) < 1e-3
    assert not np.allclose(xr, xb, atol=1e-9)        # but not the same fit


def test_the_default_run_is_the_real_surface(two_runs, monkeypatch):
    (res_r, *_), _ = two_runs
    mp = pytest.MonkeyPatch()
    try:
        explicit = _run(mp, "real")
    finally:
        mp.undo()
    assert np.array_equal(np.asarray(explicit[0]["best"]["coords"]), np.asarray(res_r["best"]["coords"]))
