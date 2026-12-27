"""A step cut short by its trust radius has not settled (T-203).

The plateau rule stops a fit when the residual is flat and the last step is
under 1e-3 A. Eclipsed CH3OH's Hessian-refresh passes took every step at the
trust radius (2.1154e-3; the null part 2.1148e-3 of it, 0.12 deg of HCOH,
0.78 mA Cartesian) with |g_n| 28x conv_grad_null, so each pass "converged"
at iteration 11, 1.3 deg on, and three passes left the torsion mid-crawl.
An accepted step within 1% of its cap now keeps the plateau rule from firing;
such a pass ends on the 40-flat fallback (or converges, or runs out).

The test reads the step's dihedral parts wrapped to [-pi, pi): a symmetrised
internal step is re-read as q_trial - q_curr, where a dihedral at +-180 deg that
barely moved reads 2 pi (eclipsed ethane: |dx_n| 8.886 = 2 pi sqrt 2 for a
6e-15 A step), which the test would have called capped.

The fits here are H-O-O-H (and H-C-C-F) on valence force fields, no quantum
chemistry.
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent / ".github"))
sys.path.insert(0, str(_HERE.parent.parent))

import backend.quantize as Q  # noqa: E402
import backend.spectral.spectral as SP  # noqa: E402
from backend.base_backend import GradientResult, HessianResult, QuantumBackend  # noqa: E402
from backend.registry import register_backend  # noqa: E402
import test_alpha_mode_set as HOOH  # noqa: E402

BOHR = 0.529177210903
AJ = 1 / 4.3597447222071
CAP = Q.MolecularOptimizer._step_at_trust_cap


# ── The test itself ─────────────────────────────────────────────────────────

def test_the_ch3oh_step_is_capped():
    # The history of eclipsed CH3OH's last refresh pass (T-201 run, joint step).
    assert CAP(True, 4.85e-5, 2.1148e-3, 2.1154e-3)


def test_a_joint_step_has_no_null_cap():
    # The joint step is cut as a whole only: its null part past half the
    # radius is not a cut (T-203 verifier: read as one, it held a plateau stop).
    assert not CAP(True, 0.0, 0.6e-3, 1e-3)
    assert not CAP(True, 0.0, 0.6e-3, 1e-3, None)
    assert CAP(True, 0.0, 0.6e-3, 1e-3, 0.5e-3)          # a split step's null part is


@pytest.mark.parametrize("accepted, r, n, tr, ntr, want", [
    (True, 0.0, 0.0, 2e-3, 2e-3, False),             # no step
    (True, 1e-5, 1e-5, 2e-3, 2e-3, False),           # a settled step
    (False, 0.0, 2e-3, 2e-3, 2e-3, False),           # refused: it moved nothing
    (True, 1.98e-3, 0.0, 2e-3, 5e-3, True),          # whole step at 0.99 of its radius
    (True, 1.97e-3, 0.0, 2e-3, 5e-3, False),         # ... and just under
    (True, 1.2e-3, 1.6e-3, 2e-3, 5e-3, True),        # whole step is the norm of both parts (2e-3)
    (True, 1.2e-3, 1.55e-3, 2e-3, 5e-3, False),      # ... 1.96e-3
    (True, 0.0, 0.99e-3, 4e-3, 1e-3, True),          # split: the null part at its own cap
    (True, 0.0, 0.98e-3, 4e-3, 1e-3, False),         # ... just under
    (True, 0.0, 0.99e-3, 1e-3, 4e-3, True),          # the null cap is never above the whole one
    (True, 0.0, 2.5e-3, 4e-3, 2e-3, True),           # the null part past its cap counts as at it
])
def test_a_step_is_capped_when_it_reaches_either_radius(accepted, r, n, tr, ntr, want):
    assert CAP(accepted, r, n, tr, ntr) is want


class _IC:
    def __init__(self, kind):
        self.kind = kind


class _CoordSet:
    def __init__(self, kinds):
        self._c = [_IC(k) for k in kinds]

    def active_coords(self):
        return self._c


def test_a_dihedral_that_read_two_pi_is_wrapped():
    tau = 2 * np.pi
    dq = np.array([1e-3, tau + 2e-4, 3e-4, -tau - 5e-4, 2 * tau + 1e-4, 7e-4])
    kinds = ["bond", "dihedral", "angle", "dihedral", "dihedral", "dihedral"]
    out = Q.MolecularOptimizer._dihedral_steps_wrapped(dq, _CoordSet(kinds))
    assert np.allclose(out, [1e-3, 2e-4, 3e-4, -5e-4, 1e-4, 7e-4], rtol=0, atol=1e-12)
    assert dq[1] == tau + 2e-4                     # a copy: the step itself is left alone
    small = np.array([0.1234567891234, -3.14159, 3.14159])
    assert np.array_equal(Q.MolecularOptimizer._dihedral_steps_wrapped(small, _CoordSet(["dihedral"] * 3)), small)


def test_only_dihedrals_are_wrapped():
    dq = np.array([4.0, -4.0, 7.0])
    out = Q.MolecularOptimizer._dihedral_steps_wrapped(dq, _CoordSet(["bond", "angle", "out_of_plane"]))
    assert np.array_equal(out, dq)


# ── Wired into the fit ──────────────────────────────────────────────────────

def _energy(x):
    return HOOH._energy_aj(np.asarray(x, float).reshape(4, 3)) * AJ


def _grad(x, h=1e-5):
    f = np.asarray(x, float).ravel()
    g = np.zeros(12)
    for i in range(12):
        p, m = f.copy(), f.copy()
        p[i] += h
        m[i] -= h
        g[i] = (_energy(p) - _energy(m)) / (2 * h)
    return g


def _hess(x, h=1e-4):
    f = np.asarray(x, float).ravel()
    out = np.zeros((12, 12))
    for i in range(12):
        p, m = f.copy(), f.copy()
        p[i] += h
        m[i] -= h
        out[:, i] = (_grad(p) - _grad(m)) / (2 * h)
    return 0.5 * (out + out.T)


@register_backend
class _ValenceHOOH(QuantumBackend):
    name = "test_valence_hooh"

    def __init__(self, elems=None, **_):
        pass

    def run_hessian(self, x):
        return HessianResult(energy=_energy(x), gradient_bohr=_grad(x) * BOHR, hessian_bohr=_hess(x) * BOHR ** 2)

    def run_gradient(self, x):
        return GradientResult(energy=_energy(x), gradient_bohr=_grad(x) * BOHR)


START = HOOH._geometry(60.0, dr=0.0)
ISOS = []
for _iso in HOOH.ISOS:
    _m = np.asarray(_iso["masses"], float)
    _abc = SP._rotational_constants(START, _m)
    ISOS.append(dict(name=_iso["name"], masses=list(_m), obs_constants=[float(_abc[1]), float(_abc[2])],
                     sigma_constants=[0.05, 0.05], alpha_constants=[0.0, 0.0], component_indices=[1, 2]))


def _fit(monkeypatch=None, capped=None, spy=None):
    if monkeypatch is not None:
        real = Q.MolecularOptimizer.__dict__["_step_at_trust_cap"].__func__

        def patched(*a):
            if spy is not None:
                spy.append(a)
            return real(*a) if capped is None else capped
        monkeypatch.setattr(Q.MolecularOptimizer, "_step_at_trust_cap", staticmethod(patched))
    with contextlib.redirect_stdout(io.StringIO()):
        opt = Q.MolecularOptimizer(elems=["H", "O", "O", "H"], coords=START, isotopologues=ISOS,
                                   quantum_backend="test_valence_hooh", max_iter=200,
                                   coordinate_mode="internal")
        opt.run()
    return opt


@pytest.fixture(scope="module")
def plain():
    return _fit()


def test_the_model_fit_stops_on_the_plateau_at_the_first_chance(plain):
    assert plain.termination == {"reason": "plateau", "iterations": 11}


def test_a_capped_step_holds_the_plateau_rule(monkeypatch, plain):
    # Every step reported capped: the plateau rule does not fire at 11; this
    # fit's residual does not move at all, so the stall guard (20 iterations
    # with no spectral progress) ends it. CH3OH's residual moved 0.03-0.07
    # MHz a step, so there the 40-flat fallback would.
    held = _fit(monkeypatch, capped=True)
    assert held.termination == {"reason": "stall", "iterations": 22}


def test_where_no_step_is_capped_the_fit_is_unchanged(monkeypatch, plain):
    off = _fit(monkeypatch, capped=False)
    assert off.termination == plain.termination
    assert np.array_equal(off.coords, plain.coords)
    assert [e["freq_rms"] for e in off.history] == [e["freq_rms"] for e in plain.history]


def _spy(monkeypatch):
    calls = []
    real = Q.MolecularOptimizer.__dict__["_step_at_trust_cap"].__func__
    monkeypatch.setattr(Q.MolecularOptimizer, "_step_at_trust_cap",
                        staticmethod(lambda *a: calls.append(a) or real(*a)))
    return calls


def _check_own_numbers(calls, opt, split):
    assert len(calls) == len(opt.history)
    assert any(e["dx_null_norm"] > 0 for e in opt.history)
    for (accepted, r, n, tr, ntr), e in zip(calls, opt.history):
        # premise: no dihedral read 2 pi here, so the wrapped step is the step
        assert max(e["dx_range_norm"], e["dx_null_norm"]) < np.pi
        assert accepted == e["accepted"]
        assert (r, n) == (e["dx_range_norm"], e["dx_null_norm"])
        assert tr == e["trust_radius"]
        assert ntr == (e["null_trust_radius"] if split else None)


def test_the_fit_asks_about_each_step_with_its_own_numbers(monkeypatch):
    calls = []
    opt = _fit(monkeypatch, spy=calls)
    _check_own_numbers(calls, opt, split=False)


@pytest.mark.parametrize("mode", ["internal", "cartesian"])
@pytest.mark.parametrize("objective", ["joint", "split"])
def test_each_mode_hands_the_test_its_own_radii(monkeypatch, mode, objective):
    calls = _spy(monkeypatch)
    with contextlib.redirect_stdout(io.StringIO()):
        opt = Q.MolecularOptimizer(elems=["H", "O", "O", "H"], coords=START, isotopologues=ISOS,
                                   quantum_backend="test_valence_hooh", max_iter=60,
                                   coordinate_mode=mode, objective_mode=objective)
        opt.run()
    _check_own_numbers(calls, opt, split=(objective == "split"))


def test_a_preconditioned_split_step_has_no_null_cap(monkeypatch):
    # The preconditioner reshapes the step after the null part's cut.
    calls = _spy(monkeypatch)
    with contextlib.redirect_stdout(io.StringIO()):
        opt = Q.MolecularOptimizer(elems=["H", "O", "O", "H"], coords=START, isotopologues=ISOS,
                                   quantum_backend="test_valence_hooh", max_iter=30, coordinate_mode="cartesian",
                                   objective_mode="split", use_internal_preconditioner=True)
        opt.run()
    assert calls and all(c[4] is None for c in calls)


def test_the_test_reads_the_wrapped_step(monkeypatch):
    # The fit hands the cap test what the wrap returns, not the raw step.
    seen, calls = [], []
    monkeypatch.setattr(Q.MolecularOptimizer, "_dihedral_steps_wrapped",
                        staticmethod(lambda dq, cs: seen.append(np.array(dq, float)) or np.zeros(np.size(dq))))
    opt = _fit(monkeypatch, spy=calls)
    assert seen and len(calls) == len(opt.history)
    assert all(r == 0.0 and n == 0.0 for _, r, n, _, _ in calls)
    assert any(e["dx_null_norm"] > 0 or e["dx_range_norm"] > 0 for e in opt.history)


@pytest.mark.parametrize("autoconfig", [False, True])
def test_after_a_cartesian_fallback_the_test_reads_the_fallback_step(monkeypatch, autoconfig):
    # The fallback cuts its step to the radius it reads, which autoconfig may
    # have moved after the iteration's own step (13 seeds: ratio 0.92-2.0 to
    # the radius the history records; T-203 verifier).
    import test_ic_cartesian_fallback as FB
    calls = _spy(monkeypatch)
    fbs = {}
    real_fb = Q.MolecularOptimizer._cartesian_fallback_step

    def fb(self, *a, **k):
        live = float(self.optimizer.trust_radius)
        out = real_fb(self, *a, **k)
        assert out is None or out["trust_radius"] == live      # the radius it read
        fbs[len(self.history)] = out
        return out
    monkeypatch.setattr(Q.MolecularOptimizer, "_cartesian_fallback_step", fb)
    start = FB.TRUE + np.random.default_rng(2).normal(0, 0.03, FB.TRUE.shape)
    with contextlib.redirect_stdout(io.StringIO()):
        opt = Q.MolecularOptimizer(elems=["H", "C", "C", "F"], coords=start, isotopologues=FB.isos,
                                   quantum_backend="test_linear_tetratomic", use_autoconfig=autoconfig,
                                   max_iter=80, hess_recalc_every=10, coordinate_mode="internal",
                                   ic_cartesian_fallback=True)
        opt.run()
    rows = [(c, e, fbs[i]) for i, (c, e) in enumerate(zip(calls, opt.history)) if e.get("cartesian_fallback")]
    assert rows and len(calls) == len(opt.history)
    moved = 0
    for (accepted, r, n, tr, ntr), e, f in rows:
        assert (r, n) == (e["dx_range_norm"], e["dx_null_norm"])
        assert tr == f["trust_radius"] and ntr is None
        assert np.linalg.norm(f["dx"]) <= f["trust_radius"] * (1 + 1e-12)
        moved += tr != e["trust_radius"]
    if autoconfig:
        assert moved, "premise: autoconfig moved the radius before a fallback"


def test_a_dihedral_at_180_read_as_two_pi_is_not_a_capped_step(monkeypatch):
    # Trans H-O-O-H (C2h) with dihedrals: q_trial - q_curr reads 2 pi for the
    # 180 deg dihedral on accepted ~1e-5 A steps (T-203 verifier).
    calls = _spy(monkeypatch)
    real = Q.MolecularOptimizer.__dict__["_step_at_trust_cap"].__func__
    geo = HOOH._geometry(180.0, dr=0.0)
    isos = []
    for iso in HOOH.ISOS:
        m = np.asarray(iso["masses"], float)
        abc = SP._rotational_constants(geo, m)
        isos.append(dict(name=iso["name"], masses=list(m), obs_constants=[float(abc[1]), float(abc[2])],
                         sigma_constants=[0.05, 0.05], alpha_constants=[0.0, 0.0], component_indices=[1, 2]))
    with contextlib.redirect_stdout(io.StringIO()):
        opt = Q.MolecularOptimizer(elems=["H", "O", "O", "H"], coords=HOOH._geometry(180.0, dr=0.004),
                                   isotopologues=isos, quantum_backend="test_valence_hooh", max_iter=60,
                                   coordinate_mode="internal", ic_use_dihedrals=True)
        opt.run()
    assert opt.symmetry is not None
    raw = [i for i, e in enumerate(opt.history) if e["accepted"] and e["dx_null_norm"] > 6.0]
    assert raw, "premise: the history reads 2 pi on an accepted step"
    for i in raw:
        accepted, r, n, tr, ntr = calls[i]
        assert np.hypot(r, n) < 1e-3 and not real(accepted, r, n, tr, ntr)
        assert real(accepted, opt.history[i]["dx_range_norm"], opt.history[i]["dx_null_norm"], tr, ntr)
