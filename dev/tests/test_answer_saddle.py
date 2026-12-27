"""An answer that is not a minimum of the fit (B4(i), T-198; B4(j), T-199).

Planar NH3 is the inversion saddle at HF/STO-3G. The B and C it fits are even
in the inversion and the gradient along it is zero by symmetry, so a run of
one start (FAST_DEBUG) from the planar geometry stayed planar and reported
the saddle as its answer with no warning (h 0.0, N-H 0.9719 under auto). The
fit's own objective curves downward along the inversion (-0.15 of the
quantum prior's largest curvature); a run of one start now steps off it
downhill once and refits (h 0.409, the pyramid), and an answer still on a
saddle -- held there by a stated group -- is reported.

The quantum surface is not the test: an answer the data hold off the quantum
minimum is not stationary on it, and its Cartesian Hessian curves downward
across a bond the data hold short (H2O2 with O-H 0.035 A short: -0.012) where
the fit's objective curves upward (+0.16). Read alone it sent a one-start
H2O2 fit off a minimum to a worse one (freq_rms 10845 -> 15264 MHz). And the
data can make a saddle where the quantum surface has none: planar H2CO
fitted to data from a 35 deg pyramid (+0.049 on the quantum surface along
the wag, -0.30 on the objective), so the objective is read along every mode.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[2]
for p in (_ROOT, _ROOT / ".github"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.multistart import _stated_group, _step_off_saddle  # noqa: E402
from backend.quantum import ANG_TO_BOHR  # noqa: E402
from backend.symmetry import detect_symmetry  # noqa: E402
from dev.tests.test_linear_start import _optimizer, _water  # noqa: E402
from dev.tests.test_start_symmetry import _nh3_cfg, _pyramid_height, _run  # noqa: E402


# --- reading the curvature at the answer -----------------------------------------------

def _internal_basis(opt):
    masses = np.asarray(opt._rigid_ref_masses if opt._rigid_ref_masses is not None
                        else np.ones(3), dtype=float)
    P = opt._rigid_mode_projector(opt.coords, masses)
    w, v = np.linalg.eigh(P)
    return v[:, w > 0.5], P


def _at_saddle(eig, along=0.0, alpha=2.0, deg=104.5, at=None, cubic=0.0, quartic=0.0, kink=0.0):
    """An optimizer at water holding a quantum Hessian (Ha/bohr^2) with
    internal eigenvalues ``eig``, and a stand-in objective: the quantum prior
    at weight ``alpha`` (whatever Hessian the optimizer holds when it is
    read), plus data curvature ``along`` the mode of eigenvalue index ``at``
    (default: the lowest), and ``cubic``, ``quartic`` and ``kink`` (|t|)
    terms along that mode (same units)."""
    opt, _ = _optimizer(_water(deg), None)
    Q, _P = _internal_basis(opt)
    H = Q @ np.diag(eig) @ Q.T
    v = Q[:, int(np.argmin(eig)) if at is None else int(at)]
    x0, calls = opt.coords.copy(), []

    def log_probability(x, use_proxy=True):
        calls.append(np.asarray(x, dtype=float))
        d = (np.asarray(x, dtype=float) - x0).ravel()
        t = float(v @ d)
        held = np.asarray(opt.quantum._hessian_bohr, dtype=float)
        return -alpha * ANG_TO_BOHR ** 2 * (0.5 * float(d @ held @ d) + 0.5 * along * t * t
                                             + cubic * t ** 3 + quartic * t ** 4 + kink * abs(t))

    opt._hessian_ref_coords = x0.copy()
    opt.quantum = types.SimpleNamespace(_hessian_bohr=H)
    opt.log_probability = log_probability
    opt.quantum_prior_weight = lambda *a, **k: alpha
    return opt, H, calls


def test_a_minimum_of_the_quantum_surface_and_the_fit_is_no_saddle():
    opt, _, calls = _at_saddle([0.5, 0.3, 0.1])
    got = opt.answer_saddle()
    assert got["saddle"] is False and got["lowest_curvature_rel"] == pytest.approx(0.2)
    assert got["objective_curvature_rel"] == pytest.approx(0.2, rel=1e-6)
    assert len(calls) == 1 + 4 * 3                       # the answer, then +-h and +-2h per mode


def test_downward_curvature_the_data_do_not_hold_is_a_saddle_and_names_its_direction():
    opt, H, _ = _at_saddle([0.5, 0.3, -0.1])
    got = opt.answer_saddle()
    assert got["saddle"] is True and got["lowest_curvature_rel"] == pytest.approx(-0.2)
    assert got["objective_curvature_rel"] == pytest.approx(-0.2, rel=1e-6)
    v = got["mode"].reshape(-1)
    assert np.linalg.norm(v) == pytest.approx(1.0) and v @ H @ v == pytest.approx(-0.1)
    step = opt.saddle_step(got)
    assert np.sqrt(np.mean(step ** 2)) == pytest.approx(opt.SADDLE_STEP_RMS_ANG)


def test_downward_quantum_curvature_the_data_hold_is_no_saddle():
    """The data's curvature along the direction outweighs the quantum prior's."""
    opt, _, _ = _at_saddle([0.5, 0.3, -0.1], along=0.3)
    got = opt.answer_saddle()
    assert got["lowest_curvature_rel"] == pytest.approx(-0.2)
    assert got["objective_curvature_rel"] == pytest.approx(0.4, rel=1e-6)
    assert got["saddle"] is False


@pytest.mark.parametrize("at, curv", [(None, 0.1), (1, 0.3), (0, 0.5)])
def test_a_saddle_the_data_make_at_a_quantum_minimum_is_caught_along_its_own_mode(at, curv):
    """The quantum surface curves upward along every mode; the data curve the
    objective downward along one of them, the softest or not."""
    opt, H, _ = _at_saddle([0.5, 0.3, 0.1], along=-0.6, at=at)
    got = opt.answer_saddle()
    assert got["lowest_curvature_rel"] == pytest.approx(0.2)
    assert got["saddle"] is True
    assert got["objective_curvature_rel"] == pytest.approx((curv - 0.6) / 0.5, rel=1e-6)
    v = got["mode"].reshape(-1)
    assert v @ H @ v == pytest.approx(curv)              # the data's mode, not the softest


def test_a_kink_is_no_curvature():
    """A symmetric top's sorted constants have a kink along a mode that splits
    them: a second difference there grows as 1/step. Where the quantum
    surface curves upward it is skipped, downward or not, and the other modes
    decide (BF3 and CH3F fitted to B and C kink downward within round-off)."""
    for kink in (-50.0, 50.0):
        opt, _, _ = _at_saddle([0.5, 0.3, 0.1], kink=kink)
        got = opt.answer_saddle()
        assert got["saddle"] is False
        assert got["objective_curvature_rel"] == pytest.approx(0.6, rel=1e-6)   # the 0.3 mode


@pytest.mark.parametrize("kink, saddle", [
    (-50.0, True), (-1.0, True), (-1e-3, True), (1e-5, True),   # still downward over 1e-3 A
    (1e-4, False), (1e-3, False),
])
def test_a_kink_where_the_quantum_surface_curves_downward_is_read(kink, saddle):
    """Planar ClF3 is the quantum surface's second-order saddle along e', and
    fitted to the T-shape's constants its objective kinks downward along e'
    (-7.3e4): read over SADDLE_PROBE_ANG, as T-198 read it, it is a saddle."""
    opt, H, _ = _at_saddle([0.5, 0.3, -0.1], kink=kink)
    got = opt.answer_saddle()
    assert got["saddle"] is saddle
    h = opt.SADDLE_PROBE_ANG
    if saddle:
        assert got["objective_curvature_rel"] == pytest.approx((-0.1 + 2 * kink / h) / 0.5,
                                                               rel=1e-6)
        v = got["mode"].reshape(-1)
        assert v @ H @ v == pytest.approx(-0.1)


@pytest.mark.parametrize("eig, saddle", [
    ([0.5, 0.3, -5e-4], True),                 # quantum -1e-3 of its largest: read
    ([0.5, 0.3, -2.5e-5], False),              # quantum -5e-5: round-off, not read
])
def test_a_kink_is_read_where_the_quantum_surface_curves_downward_past_round_off(eig, saddle):
    opt, _, _ = _at_saddle(eig, kink=-1.0)
    got = opt.answer_saddle()
    assert got["saddle"] is saddle
    if not saddle:
        assert got["objective_curvature_rel"] == pytest.approx(0.6, rel=1e-6)


def test_a_kink_a_hair_past_round_off_is_still_a_kink():
    """Over 1e-3 A it reads -1.8e-4, over 2e-3 A -0.9e-4: not a curvature."""
    opt, _, _ = _at_saddle([0.5, 0.3, 0.0], kink=-4.5e-8)          # along the flat mode
    got = opt.answer_saddle()
    assert got["saddle"] is False
    assert got["objective_curvature_rel"] == pytest.approx(0.6, rel=1e-6)


@pytest.mark.parametrize("quartic, kept", [(870.0, True), (1923.0, False)])
def test_two_steps_agree_within_five_percent_of_the_larger(quartic, kept):
    """A quartic term q t^4 reads 0.1 + 2 q h^2 over h and 0.1 + 8 q h^2 over
    2h: 4.9% apart of the larger (5.1% of the smaller) is kept, 10% is not."""
    opt, _, _ = _at_saddle([0.5, 0.3, 0.1], quartic=quartic)
    got = opt.answer_saddle()
    h = opt.SADDLE_PROBE_ANG
    want = (0.1 + 2 * quartic * h * h) / 0.5 if kept else 0.6
    assert got["objective_curvature_rel"] == pytest.approx(want, rel=1e-6)


def test_a_mode_that_reads_no_number_is_skipped_and_the_rest_are_read():
    opt, H, _ = _at_saddle([0.5, 0.3, -0.1])
    Q, _P = _internal_basis(opt)
    real = opt.log_probability
    x0 = opt.coords.copy()
    v0 = Q[:, 2]                                         # the -0.1 mode, read first

    def log_probability(x, use_proxy=True):
        d = (np.asarray(x, dtype=float) - x0).ravel()
        if abs(float(v0 @ d)) > 1e-6:
            return float("nan")
        return real(x)

    opt.log_probability = log_probability
    got = opt.answer_saddle()
    assert got["saddle"] is False and got["objective_curvature_rel"] == pytest.approx(0.6, rel=1e-6)


def test_a_failing_probe_leaves_the_quantum_weight_as_it_found_it():
    opt, _, _ = _at_saddle([0.5, 0.3, -0.1])
    opt._quantum_prior_weight_cache = "held"

    def log_probability(x, use_proxy=True):
        opt._quantum_prior_weight_cache = "filled"
        raise RuntimeError("probe failed")

    opt.log_probability = log_probability
    with pytest.raises(RuntimeError, match="probe failed"):
        opt.answer_saddle()
    assert opt._quantum_prior_weight_cache == "held"


def test_the_reading_is_the_smaller_steps_and_a_flat_mode_reads_flat():
    """A quartic term adds 2 q h^2 to a second difference over h (8 q h^2 over
    2h): the reading is over SADDLE_PROBE_ANG. Along a flat mode the two
    differ by more than 5% of themselves, yet both are round-off small: that
    mode reads flat rather than being skipped as a kink."""
    h = 1e-3
    opt, _, _ = _at_saddle([0.5, 0.3, -0.1], quartic=200.0)
    got = opt.answer_saddle()
    assert got["objective_curvature_rel"] == pytest.approx((-0.1 + 2 * 200.0 * h * h) / 0.5,
                                                           abs=1e-6)
    opt, _, _ = _at_saddle([0.5, 0.3, 0.0], quartic=0.05)
    got = opt.answer_saddle()
    assert got["saddle"] is False
    assert got["objective_curvature_rel"] == pytest.approx(2 * 0.05 * h * h / 0.5, abs=1e-9)


def test_no_smooth_mode_reads_nothing_and_keeps_the_softest():
    opt, H, _ = _at_saddle([0.5, 0.3, 0.1])
    x0 = opt.coords.copy()
    opt.log_probability = lambda x, use_proxy=True: -50.0 * float(np.sum(np.abs(
        (np.asarray(x, dtype=float) - x0).ravel())))   # a kink along every mode
    got = opt.answer_saddle()
    assert got["saddle"] is False and got["objective_curvature_rel"] is None
    v = got["mode"].reshape(-1)
    assert v @ H @ v == pytest.approx(0.1)


def test_the_objective_is_read_by_small_central_differences_at_the_answer_asked():
    """A cubic term cancels in a central difference and a quartic one is
    negligible over 1e-3 A; one-sided, or over a long step, they would not.
    The probe sits at the coordinates asked for."""
    opt, _, calls = _at_saddle([0.5, 0.3, -0.1], cubic=100.0, quartic=1.0)
    got = opt.answer_saddle()
    assert got["objective_curvature_rel"] == pytest.approx(-0.2, abs=1e-4)
    x1 = opt.coords + 1e-4 * got["mode"]
    calls.clear()
    opt.answer_saddle(x1)
    assert np.allclose(calls[0], x1, atol=1e-12)
    h = opt.SADDLE_PROBE_ANG
    assert sorted({round(float(np.linalg.norm(c - x1)) / h, 9) for c in calls[1:]}) == [1.0, 2.0]


def test_no_quantum_weight_tells_nothing():
    opt, _, _ = _at_saddle([0.5, 0.3, -0.1], alpha=0.0)
    assert opt.answer_saddle() is None


@pytest.mark.parametrize("eig, along, saddle", [
    ([0.5, 0.3, -5e-4], 0.0, True),            # objective -1e-3
    ([0.5, 0.3, -0.1], 0.0995, True),          # quantum -0.2, objective -1e-3
    ([0.5, 0.3, 5e-4], -1e-3, True),           # quantum +1e-3, objective -1e-3
    ([0.5, 0.3, -1e-6], 0.0, False),           # objective -2e-6: round-off
    ([0.5, 0.3, -2.5e-5], 0.0, False),         # objective -5e-5
    ([0.5, 0.3, -0.1], 0.1 - 1e-6, False),     # objective -2e-6: round-off
])
def test_the_objective_must_fall_below_one_part_in_ten_thousand(eig, along, saddle):
    opt, _, _ = _at_saddle(eig, along=along)
    assert opt.answer_saddle()["saddle"] is saddle


def test_a_hessian_away_from_the_answer_tells_nothing():
    opt, _, _ = _at_saddle([0.5, 0.3, -0.1])
    far = opt.coords + 2.0 * float(opt.orca_update_thresh)
    assert opt.answer_saddle() is not None and opt.answer_saddle(far) is None
    opt._hessian_ref_coords = far
    assert opt.answer_saddle() is None


def test_a_target_centred_prior_tells_nothing(monkeypatch):
    opt, _, _ = _at_saddle([0.5, 0.3, -0.1])
    monkeypatch.setattr(type(opt), "_target_prior_active", lambda self: True)
    assert opt.answer_saddle() is None


def test_rigid_motions_are_not_a_saddle():
    """Negative curvature only along translations and rotations is no saddle."""
    opt, _, _ = _at_saddle([0.5, 0.3, 0.1])
    Q, P = _internal_basis(opt)
    H = Q @ np.diag([0.5, 0.3, 0.1]) @ Q.T - 5.0 * (np.eye(9) - P)
    opt.quantum._hessian_bohr = H
    got = opt.answer_saddle()
    assert got["saddle"] is False and got["lowest_curvature_rel"] == pytest.approx(0.2)


def test_an_unsymmetric_hessian_is_read_as_its_symmetric_part():
    opt, H, _ = _at_saddle([0.5, 0.3, -0.1])
    want = opt.answer_saddle()
    A = np.triu(np.full((9, 9), 0.3), 1)
    opt.quantum._hessian_bohr = H + A - A.T
    got = opt.answer_saddle()
    assert got["lowest_curvature_rel"] == pytest.approx(want["lowest_curvature_rel"])
    assert np.allclose(got["mode"], want["mode"])


@pytest.mark.parametrize("seed", range(8))
def test_the_step_direction_has_a_fixed_sign(seed):
    """Its first largest component is positive, whatever sign eigh returns."""
    opt, _, _ = _at_saddle([0.5, 0.3, -0.1])
    Q, _P = _internal_basis(opt)
    R = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))[0]
    opt.quantum._hessian_bohr = (Q @ R) @ np.diag([0.5, 0.3, -0.1]) @ (Q @ R).T
    m = opt.answer_saddle()["mode"].ravel()
    lead = int(np.flatnonzero(np.abs(m) >= np.abs(m).max() - 1e-9)[0])
    assert m[lead] > 0.0


def test_a_symmetric_direction_keeps_its_sign_under_round_off():
    """Water's hydrogens moving apart along x (a symmetric internal motion,
    O at rest) has equal and opposite largest components, so round-off in the
    Hessian must not pick the sign (cis-planar H2O2 flipped its step in 3 of
    12 draws at 1e-12)."""
    opt, _, _ = _at_saddle([0.5, 0.3, 0.1])
    Q, P = _internal_basis(opt)
    u = np.zeros_like(opt.coords)
    u[1, 0], u[2, 0] = 1.0, -1.0
    v = P @ u.ravel()
    v /= np.linalg.norm(v)
    top = np.argsort(-np.abs(v))[:2]
    assert abs(abs(v[top[0]]) - abs(v[top[1]])) < 1e-12 and v[top[0]] * v[top[1]] < 0
    base = Q @ Q.T - 1.5 * np.outer(v, v)
    signs = set()
    for seed in range(12):
        S = np.random.default_rng(seed).normal(size=(9, 9))
        opt.quantum._hessian_bohr = base + 1e-12 * (P @ (S + S.T) @ P)
        m = opt.answer_saddle()["mode"].ravel()
        assert abs(m @ v) == pytest.approx(1.0)
        signs.add(int(np.sign(m @ v)))
    assert signs == {1} or signs == {-1}


def test_the_fits_objective_at_a_stated_weight():
    """fit_objective is -log_probability at the fit's own weight, and moves by
    the model energy times the change in weight at another."""
    opt, _ = _optimizer(_water(104.5), None)
    with contextlib.redirect_stdout(io.StringIO()):
        opt.run()
    own, e = opt.quantum_prior_weight(), opt.quantum_prior_energy(opt.coords)
    assert own > 0.0 and np.isfinite(e)
    assert opt.fit_objective() == pytest.approx(-opt.log_probability(opt.coords), rel=1e-12)
    assert opt.fit_objective(2.0 * own) - opt.fit_objective() == pytest.approx(own * e, rel=1e-9)
    x = opt.coords.copy()
    x[1, 0] += 0.01                                  # a stretch, not a rigid motion
    assert opt.fit_objective(coords=x) == pytest.approx(-opt.log_probability(x), rel=1e-12)
    assert opt.fit_objective(coords=x) - opt.fit_objective() > 1e-3


# --- the step off, by itself ------------------------------------------------------------

class _Fit:
    """A fit with an objective ``rest + weight * energy`` at its answer."""

    def __init__(self, coords, rest=0.0, energy=-1.0, weight=1.0, saddle=False, fail=False,
                 reading=True):
        self.coords = np.asarray(coords, dtype=float)
        self.rest, self.energy, self.weight = rest, energy, weight
        self._saddle, self._fail, self._reading, self.refreshed, self.runs = (
            saddle, fail, reading, 0, 0)

    def run(self):
        self.runs += 1
        if self._fail:
            raise RuntimeError("SCF not converged")
        return self.coords

    def refresh_hessian_at_answer(self):
        self.refreshed += 1
        return {"passes": 1}

    def answer_saddle(self, coords=None):
        if not self._reading:
            return None
        return {"saddle": self._saddle, "lowest_curvature_rel": -0.1 if self._saddle else 0.05,
                "objective_curvature_rel": -0.2 if self._saddle else None,
                "mode": np.ones_like(self.coords) / np.sqrt(self.coords.size)}

    def saddle_step(self, saddle):
        return 0.1 * np.asarray(saddle["mode"])

    def quantum_prior_weight(self):
        return self.weight

    def fit_objective(self, weight=None, coords=None):
        return self.rest + (self.weight if weight is None else weight) * self.energy


_SADDLE = {"saddle": True, "lowest_curvature_rel": -0.1, "objective_curvature_rel": -0.2,
           "mode": np.ones((3, 3)) / 3.0}


_NO_LOWER = "rejected: its answer is no lower in the fit's objective"


@pytest.mark.parametrize("off, refresh, taken, why, saddle_after, change", [
    (dict(rest=-1.0), True, True, "taken", False, -1.0),
    (dict(rest=-1.0), False, True, "taken", False, -1.0),
    (dict(rest=-1.0, saddle=True), True, True, "taken", True, -1.0),    # lower, still a saddle
    (dict(rest=-1.0, reading=False), True, True, "taken", None, -1.0),  # no reading: unknown
    (dict(rest=0.0), True, False, _NO_LOWER, True, 0.0),
    (dict(rest=0.5), True, False, _NO_LOWER, True, 0.5),
    # lower only at the step-off's own weight (3.0): compared at the fit's (1.0)
    (dict(rest=0.5, energy=-1.2, weight=3.0), True, False, _NO_LOWER, True, 0.3),
    (dict(fail=True), True, False, "failed (RuntimeError: SCF not converged)", True, None),
])
def test_the_step_off_is_kept_only_when_it_lowers_the_fits_objective(off, refresh, taken, why,
                                                                    saddle_after, change):
    first = _Fit(np.zeros((3, 3)), rest=0.0, energy=-1.0, weight=1.0, saddle=True)
    built = []

    def build(at):
        built.append(_Fit(at, **off))
        return built[-1]

    with contextlib.redirect_stdout(io.StringIO()) as out:
        got, record, ref = _step_off_saddle(first, _SADDLE, build, refresh=refresh, prefix="[t]")
    assert np.allclose(built[0].coords, first.coords + first.saddle_step(_SADDLE))
    assert built[0].runs == 1 and first.runs == 0
    assert record["step_off"] == why and record["saddle"] is saddle_after
    assert (got is built[0]) is taken and (got is first) is not taken
    if taken:
        assert record["stepped_off_from"] == {"lowest_curvature_rel": -0.1,
                                              "objective_curvature_rel": -0.2}
        assert got.refreshed == int(refresh) and (ref is not None) is refresh
    else:
        assert record["stepped_off_from"] is None and ref is None
        assert "keeping the saddle" in out.getvalue()
    if change is None:
        assert "objective_change" not in record
    else:
        assert record["objective_change"] == pytest.approx(change)


def test_no_stated_group_for_auto_none_or_c1():
    assert not any(_stated_group(s) for s in (None, "", "auto", " AUTO ", "C1", "c1"))
    assert all(_stated_group(s) for s in ("D3h", "C3v", "Cs", "C2v"))


class _Rebuild:
    def __init__(self, single_fit=True, stated_group=False):
        self.single_fit, self.stated_group, self.built = single_fit, stated_group, 0

    def __call__(self, at):
        self.built += 1
        return _Fit(at, rest=-1.0)


@pytest.mark.parametrize("single_fit, stated_group, steps", [
    (True, False, True), (False, False, False), (True, True, False)])
def test_quantize_uncertainty_steps_off_only_a_single_fit_without_a_stated_group(
        single_fit, stated_group, steps):
    from runner.run_from_config import step_off_saddle
    first = _Fit(np.zeros((3, 3)), saddle=True)
    first._config_rebuild = rb = _Rebuild(single_fit, stated_group)
    with contextlib.redirect_stdout(io.StringIO()):
        got, record = step_off_saddle(first, refresh=True)
    assert (rb.built == 1) is steps and (got is not first) is steps
    assert record["step_off"] == ("taken" if steps else None)
    if steps:
        assert got._config_rebuild is rb and record["step_off_hessian_refresh"] == {"passes": 1}


class _DecidingRebuild(_Rebuild):
    """A rebuild with its own refit off a saddle (runner.run_from_config._ConfigRebuild)."""

    def __init__(self):
        super().__init__()
        self.off, self.settled = 0, []

    def step_off(self, at):
        self.off += 1
        return _Fit(at, rest=-1.0)

    def as_built(self, opt):
        self.settled.append(opt)
        return "settled"


def test_quantize_uncertainty_refits_off_a_saddle_with_the_rebuild_made_for_it():
    from runner.run_from_config import step_off_saddle
    first = _Fit(np.zeros((3, 3)), saddle=True)
    first._config_rebuild = rb = _DecidingRebuild()
    with contextlib.redirect_stdout(io.StringIO()):
        got, record = step_off_saddle(first, refresh=True)
    assert record["step_off"] == "taken" and (rb.off, rb.built) == (1, 0)
    assert rb.settled == [got] and got._config_rebuild == "settled"


def test_quantize_uncertainty_without_a_curvature_reading_changes_nothing():
    from runner.run_from_config import step_off_saddle
    first = _Fit(np.zeros((3, 3)), saddle=True, reading=False)
    first._config_rebuild = rb = _Rebuild()
    assert step_off_saddle(first) == (first, None) and rb.built == 0


@pytest.mark.parametrize("preset, symmetry, single_fit, stated", [
    ("FAST_DEBUG", None, True, False), ("FAST_DEBUG", "C2v", True, True),
    ("FAST_DEBUG", "C1", True, False), ("BALANCED", "auto", False, False)])
def test_a_config_built_fit_knows_whether_it_may_step_off(tmp_path, monkeypatch, preset,
                                                          symmetry, single_fit, stated):
    from dev.tests.test_linear_start import _single_fit_cfg
    from runner.run_from_config import build_optimizer_from_config
    monkeypatch.chdir(tmp_path)
    cfg = _single_fit_cfg(tmp_path, _water(104.5).tolist(), preset=preset, symmetry=symmetry)
    with contextlib.redirect_stdout(io.StringIO()):
        opt = build_optimizer_from_config(cfg, verbose=False, refresh_hessian=False)
    rb = opt._config_rebuild
    assert rb.single_fit is single_fit and rb.stated_group is stated


# --- through quantize run and quantize uncertainty --------------------------------------

def _planar(tmp_path, preset="FAST_DEBUG", symmetry="auto", cfg=None):
    pytest.importorskip("pyscf")
    cfg = _nh3_cfg() if cfg is None else cfg
    cfg["preset"], cfg["symmetry"] = preset, symmetry
    path = tmp_path / "nh3.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return cfg, path


def _spy_refresh(monkeypatch, refreshes):
    from backend.quantize import MolecularOptimizer as MO
    real = MO.refresh_hessian_at_answer

    def spy(self, *a, **k):
        got = real(self, *a, **k)
        refreshes.append(got)
        return got
    monkeypatch.setattr(MO, "refresh_hessian_at_answer", spy)


@pytest.mark.parametrize("symmetry", ["auto", None, "C1"])
def test_a_one_start_run_from_the_planar_saddle_steps_off_to_the_pyramid(tmp_path, monkeypatch, symmetry):
    cfg, path = _planar(tmp_path, symmetry=symmetry)
    refreshes = []
    _spy_refresh(monkeypatch, refreshes)
    summary, fitted, printed = _run(cfg, tmp_path, monkeypatch, config_path=path)
    best = summary["best"]
    x = np.asarray(best["coords"], dtype=float)
    assert _pyramid_height(fitted[0]) == 0.0
    assert detect_symmetry(cfg["elements"], x)[0] == "C3v" and _pyramid_height(x) > 0.3
    s = best["answer_saddle"]
    assert s["step_off"] == "taken" and s["saddle"] is False and s["objective_change"] < -1.0
    assert s["stepped_off_from"]["lowest_curvature_rel"] < -0.05
    assert s["stepped_off_from"]["objective_curvature_rel"] < -0.05
    assert best["hessian_refresh"] == refreshes[-1]                  # the step-off's own refresh
    assert len(refreshes) == 2 and refreshes[0] != refreshes[-1]
    assert (f"it stepped off downhill and the refit's answer is {-s['objective_change']:.3g} "
            f"lower in the fit's objective") in printed
    assert "warning: the selected answer is not a minimum" not in printed


def test_corrections_held_at_a_saddle_of_their_level_say_so(tmp_path, monkeypatch):
    """With one start at a separate correction level the table is built at
    that level's saddle (no other start to probe): the report names it."""
    cfg = _nh3_cfg()
    cfg["rovibrational_corrections"].update({"correction_method": "hf", "correction_basis": "6-31g"})
    cfg, path = _planar(tmp_path, cfg=cfg)
    summary, _, printed = _run(cfg, tmp_path, monkeypatch, config_path=path)
    assert "at a stationary point that is a saddle, not a minimum" in printed
    assert "at its minimum (" not in printed
    assert summary["best"]["answer_saddle"]["step_off"] == "taken"


def test_a_one_start_run_at_a_minimum_never_steps_off(tmp_path, monkeypatch):
    from backend.quantize import MolecularOptimizer as MO
    cfg, path = _planar(tmp_path, cfg=_nh3_cfg(0.38))
    runs, real = [], MO.run
    monkeypatch.setattr(MO, "run", lambda self, *a, **k: (runs.append(1), real(self, *a, **k))[1])
    summary, _, printed = _run(cfg, tmp_path, monkeypatch, config_path=path)
    s = summary["best"]["answer_saddle"]
    assert s["saddle"] is False and s["lowest_curvature_rel"] > 0.05
    assert s["objective_curvature_rel"] > 0.05 and s["step_off"] is None
    assert len(runs) == 1 and "stepping off" not in printed and "saddle" not in printed


def test_a_failed_curvature_reading_keeps_the_fit(tmp_path, monkeypatch):
    from backend.quantize import MolecularOptimizer as MO
    cfg, path = _planar(tmp_path)

    def boom(self, coords=None):
        raise RuntimeError("no Hessian")
    monkeypatch.setattr(MO, "answer_saddle", boom)
    summary, _, printed = _run(cfg, tmp_path, monkeypatch, config_path=path)
    assert summary["best"]["answer_saddle"] is None
    assert _pyramid_height(summary["best"]["coords"]) == 0.0 and "stepping off" not in printed


def test_a_stated_planar_group_keeps_the_saddle_and_says_so(tmp_path, monkeypatch):
    cfg, path = _planar(tmp_path, symmetry="D3h")
    summary, _, printed = _run(cfg, tmp_path, monkeypatch, config_path=path)
    best = summary["best"]
    assert _pyramid_height(best["coords"]) < 1e-6
    assert best["answer_saddle"]["saddle"] is True and best["answer_saddle"]["step_off"] is None
    assert best["answer_saddle"]["objective_curvature_rel"] < -0.05
    assert "warning: the selected answer is not a minimum of the fit" in printed
    assert "the stated symmetry holds it there" in printed and "more starts" not in printed
    assert "along a mode of the quantum Hessian (" in printed and "softest" not in printed


def test_a_run_of_several_starts_never_steps_off(tmp_path, monkeypatch):
    cfg, path = _planar(tmp_path, preset="BALANCED")
    summary, _, printed = _run(cfg, tmp_path, monkeypatch, config_path=path)
    assert all((r.get("answer_saddle") or {}).get("step_off") is None for r in summary["results"])
    assert any((r.get("answer_saddle") or {}).get("saddle") for r in summary["results"])
    assert summary["best"]["answer_saddle"]["saddle"] is False
    assert "stepping off" not in printed and "warning: the selected answer is not" not in printed


def test_a_run_of_several_starts_ending_off_a_minimum_suggests_nothing_more(tmp_path,
                                                                           monkeypatch):
    """The 'more starts' hint is for a run of one start."""
    from backend.quantize import MolecularOptimizer as MO
    cfg, path = _planar(tmp_path, preset="BALANCED")
    monkeypatch.setattr(MO, "answer_saddle", lambda self, coords=None: {
        "saddle": True, "lowest_curvature_rel": -0.1, "objective_curvature_rel": -0.1,
        "mode": np.zeros_like(self.coords)})
    summary, _, printed = _run(cfg, tmp_path, monkeypatch, config_path=path)
    assert len(summary["results"]) > 1 and summary["best"]["answer_saddle"]["saddle"] is True
    assert "warning: the selected answer is not a minimum of the fit" in printed
    assert "more starts" not in printed and "stepping off" not in printed


def test_a_failed_step_off_keeps_the_saddle_and_says_why(tmp_path, monkeypatch):
    from backend.quantize import MolecularOptimizer as MO
    cfg, path = _planar(tmp_path)
    runs, real = [], MO.run

    def run(self, *a, **k):
        runs.append(1)
        if len(runs) == 2:
            raise RuntimeError("SCF not converged")
        return real(self, *a, **k)
    monkeypatch.setattr(MO, "run", run)
    summary, _, printed = _run(cfg, tmp_path, monkeypatch, config_path=path)
    s = summary["best"]["answer_saddle"]
    assert s["saddle"] is True and s["step_off"] == "failed (RuntimeError: SCF not converged)"
    assert _pyramid_height(summary["best"]["coords"]) == 0.0
    assert "start 1: the step off a saddle failed (RuntimeError: SCF not converged)" in printed
    assert "more starts (a preset with n_starts > 1) can leave it" in printed


#: H2O2 at HF/STO-3G fitted to A, B and C of four isotopologues computed at a
#: geometry with O-H 0.035 A shorter than the HF minimum (verifier, T-198).
_H2O2_SHORT_OH = {
    "name": "h2o2_short_oh", "coordinate_mode": "internal", "elements": ["H", "O", "O", "H"],
    "geometry": {"method": "coords", "coords_angstrom": [
        [-0.20729907978559875, 0.9556651734995595, -0.0050114329767883955],
        [0.010287292425278087, 0.02257628738035166, 0.0020402388620329366],
        [1.3870686659252862, -0.0157387017267054, 0.01476816340929725],
        [1.6239561121397035, -0.5579202782655183, 0.7798401824348579]]},
    "symmetry": "auto",
    "isotopologues": [
        {"name": n, "masses": m, "components": ["A", "B", "C"], "obs_b0_mhz": b,
         "alpha_mhz": [0.0, 0.0, 0.0], "sigma_mhz": [0.2, 0.2, 0.2]}
        for n, m, b in [
            ("H2O2", [1.00782503207, 15.99491461956, 15.99491461956, 1.00782503207],
             [306848.0567898596, 28596.729896684337, 27181.573431865487]),
            ("D2O2", [2.01410177812, 15.99491461956, 15.99491461956, 2.01410177812],
             [169150.9303237922, 25302.364316444346, 23408.23380577254]),
            ("H218O2", [1.00782503207, 17.99915961286, 17.99915961286, 1.00782503207],
             [303567.6240829799, 25767.184559070414, 24597.03429794183]),
            ("HOOD", [1.00782503207, 15.99491461956, 15.99491461956, 2.01410177812],
             [216997.688001612, 27014.230362851504, 25120.73033230632])]],
    "quantum": {"backend": "pyscf_hf", "method": "hf", "basis": "sto-3g"},
    "rovibrational_corrections": {
        "mode": "user_only", "harmonic_from_hessian": True, "harmonic_sigma_fraction": 0.02,
        "anharmonic_from_hessian": False, "nonconvergent_policy": "warn"},
    "preset": "FAST_DEBUG", "rng_seed": 17,
}


def test_an_answer_the_data_hold_off_the_quantum_minimum_is_no_saddle(tmp_path, monkeypatch):
    """The quantum surface curves downward at the answer (-0.012) but the fit's
    objective curves upward (+0.16): a minimum of the fit, kept as fitted
    (b1579ea stepped off it to freq_rms 15264 MHz from 10845)."""
    import copy
    from backend.quantize import MolecularOptimizer as MO
    cfg, path = _planar(tmp_path, symmetry="auto", cfg=copy.deepcopy(_H2O2_SHORT_OH))
    runs, real = [], MO.run
    monkeypatch.setattr(MO, "run", lambda self, *a, **k: (runs.append(1), real(self, *a, **k))[1])
    summary, _, printed = _run(cfg, tmp_path, monkeypatch, config_path=path)
    best = summary["best"]
    s = best["answer_saddle"]
    assert s["lowest_curvature_rel"] < -1e-3 and s["objective_curvature_rel"] > 0.05
    assert s["saddle"] is False and s["step_off"] is None and len(runs) == 1
    assert best["freq_rms"] == pytest.approx(10844.69, abs=1.0)
    assert "stepping off" not in printed and "not a minimum" not in printed


#: H2CO at HF/STO-3G fitted to A, B and C of four isotopologues computed at a
#: geometry pyramidalised by 35 deg, from the planar HF minimum (re-verifier,
#: T-198): planar is a minimum of the quantum surface and a saddle of the fit.
_H2CO_PYRAMID_DATA = {
    "name": "h2co_pyr35", "coordinate_mode": "internal", "elements": ["C", "O", "H", "H"],
    "geometry": {"method": "coords", "coords_angstrom": [[0.0, 0.0, 0.0], [-6.920735467046913e-21, 4.062866439225482e-20, 1.216720851043649], [4.9086531920521185e-06, 0.9264313224120744, -0.5956224214065015], [4.908653192044545e-06, -0.9264430642986144, -0.5956107386994413]]},
    "symmetry": "auto",
    "isotopologues": [
        {"name": n, "masses": m, "components": ["A", "B", "C"], "obs_b0_mhz": b,
         "alpha_mhz": [0.0, 0.0, 0.0], "sigma_mhz": [0.2, 0.2, 0.2]}
        for n, m, b in [('H2CO', [12.0, 15.99491461956, 1.00782503207, 1.00782503207], [288908.6117498054, 37346.6133291173, 35830.90798339243]), ('H213CO', [13.00335483507, 15.99491461956, 1.00782503207, 1.00782503207], [286944.631315221, 36353.12523557921, 34944.34117090611]), ('D2CO', [12.0, 15.99491461956, 2.01410177812, 2.01410177812], [156165.38955674318, 30658.259481144425, 28252.522856009706]), ('H2C18O', [12.0, 17.99915961286, 1.00782503207, 1.00782503207], [288699.7393594167, 35554.673089079304, 34181.174639970784])]],
    "quantum": {"backend": "pyscf_hf", "method": "hf", "basis": "sto-3g"},
    "rovibrational_corrections": {
        "mode": "user_only", "harmonic_from_hessian": True, "harmonic_sigma_fraction": 0.02,
        "anharmonic_from_hessian": False, "nonconvergent_policy": "warn"},
    "preset": "FAST_DEBUG", "rng_seed": 17,
}


def test_a_saddle_the_data_make_at_a_quantum_minimum_is_stepped_off(tmp_path, monkeypatch):
    """Planar H2CO is a minimum of the quantum surface (+0.049 along the wag)
    and a saddle of the fit (-0.30 along it): one start steps off to the Cs
    minimum the data describe (freq_rms 48327 -> 15721 MHz)."""
    import copy
    cfg, path = _planar(tmp_path, symmetry="auto", cfg=copy.deepcopy(_H2CO_PYRAMID_DATA))
    summary, fitted, printed = _run(cfg, tmp_path, monkeypatch, config_path=path)
    best = summary["best"]
    s = best["answer_saddle"]
    assert detect_symmetry(cfg["elements"], np.asarray(fitted[0]))[0] == "C2v"
    assert detect_symmetry(cfg["elements"], np.asarray(best["coords"]))[0] == "Cs"
    assert s["step_off"] == "taken" and s["saddle"] is False and s["objective_change"] < -10.0
    assert s["stepped_off_from"]["lowest_curvature_rel"] > 0.01
    assert s["stepped_off_from"]["objective_curvature_rel"] < -0.1
    assert best["freq_rms"] == pytest.approx(15720.9, abs=1.0)
    assert "not a minimum" in printed


def test_the_probe_leaves_the_quantum_weight_as_it_found_it():
    opt, _ = _optimizer(_water(104.5), None)
    with contextlib.redirect_stdout(io.StringIO()):
        opt.run()
    opt._quantum_prior_weight_cache = None
    got = opt.answer_saddle()
    assert got is not None and got["objective_curvature_rel"] is not None
    assert opt._quantum_prior_weight_cache is None
    w = opt.quantum_prior_weight()
    opt.answer_saddle()
    assert opt._quantum_prior_weight_cache == w


#: Ethane at HF/STO-3G started eclipsed (D3h, the torsion's saddle) and fitted
#: to A, B and C computed there, which do not change with the torsion
#: (T-198 verifier): only the quantum prior tells eclipsed from staggered.
_ETHANE_ECLIPSED = {
    "name": "ethane_ecl", "coordinate_mode": "internal",
    "elements": ["C", "C", "H", "H", "H", "H", "H", "H"],
    "geometry": {"method": "coords", "coords_angstrom": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.5376398234400923], [1.0157155146143693, 0.0, -0.3844402660049234], [-0.5078577573071844, 0.879635438674028, -0.3844402660049234], [-0.5078577573071851, -0.8796354386740277, -0.3844402660049234], [1.0157155146143693, 0.0, 1.9220800894450156], [-0.5078577573071844, 0.879635438674028, 1.9220800894450156], [-0.5078577573071851, -0.8796354386740277, 1.9220800894450156]]},
    "symmetry": "auto",
    "isotopologues": [
        {"name": n, "masses": m, "components": ["A", "B", "C"], "obs_b0_mhz": b,
         "alpha_mhz": [0.0, 0.0, 0.0], "sigma_mhz": [0.2, 0.2, 0.2]}
        for n, m, b in [('C2H6', [12.0, 12.0, 1.00782503207, 1.00782503207, 1.00782503207, 1.00782503207, 1.00782503207, 1.00782503207], [81009.62750753721, 19937.810617400726, 19937.810617400726]), ('13CCH6', [13.00335483507, 12.0, 1.00782503207, 1.00782503207, 1.00782503207, 1.00782503207, 1.00782503207, 1.00782503207], [81009.62750753721, 19496.389824413844, 19496.38982441384]), ('C2D6', [12.0, 12.0, 2.01410177812, 2.01410177812, 2.01410177812, 2.01410177812, 2.01410177812, 2.01410177812], [40535.95072885047, 13848.894351439416, 13848.894351439414]), ('CH3CD3', [12.0, 12.0, 1.00782503207, 1.00782503207, 1.00782503207, 2.01410177812, 2.01410177812, 2.01410177812], [54034.08855929854, 16540.78746299008, 16540.787462990076])]],
    "quantum": {"backend": "pyscf_hf", "method": "hf", "basis": "sto-3g"},
    "rovibrational_corrections": {
        "mode": "user_only", "harmonic_from_hessian": True, "harmonic_sigma_fraction": 0.02,
        "anharmonic_from_hessian": False, "nonconvergent_policy": "warn"},
    "preset": "FAST_DEBUG", "rng_seed": 17,
}


def _hcch(x):
    """Ethane's three H-C-C-H dihedrals from the first carbon's first H (deg)."""
    x = np.asarray(x, dtype=float)

    def dih(a, b, c, d):
        b1 = (x[c] - x[b]) / np.linalg.norm(x[c] - x[b])
        v = (x[a] - x[b]) - ((x[a] - x[b]) @ b1) * b1
        w = (x[d] - x[c]) - ((x[d] - x[c]) @ b1) * b1
        return float(np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w)))
    near = [h for h in range(2, 8) if np.linalg.norm(x[h] - x[1]) < 1.3]
    return sorted(abs(dih(2, 0, 1, h)) for h in near)


@pytest.mark.parametrize("kwargs, auto, want", [
    ({"ic_use_dihedrals": False}, True, "auto"),           # resolved at the start: decide again
    ({"ic_use_dihedrals": True}, True, True),              # dihedrals already chosen
    ({"ic_use_dihedrals": False}, False, False),           # stated: kept
    ({}, True, None),                                      # nothing resolved: left as given
])
def test_the_refit_off_a_saddle_decides_its_dihedrals_again(kwargs, auto, want):
    from backend.multistart import _step_off_kwargs
    got = _step_off_kwargs({"symmetry": "auto", **kwargs}, auto)
    assert got.get("ic_use_dihedrals") == want and got["symmetry"] == "auto"


@pytest.mark.parametrize("kwargs, auto", [
    ({}, True), ({"ic_use_dihedrals": "auto"}, True), ({"ic_use_dihedrals": " AUTO "}, True),
    ({"ic_use_dihedrals": False}, False), ({"ic_use_dihedrals": True}, False),
    ({"coordinate_mode": "cartesian"}, False), ({"coordinate_mode": " Internal "}, True),
])
def test_whether_a_fit_decides_its_dihedrals(kwargs, auto):
    from backend.multistart import _dihedrals_auto
    assert _dihedrals_auto(kwargs) is auto


def test_a_one_start_run_from_eclipsed_ethane_turns_to_staggered(tmp_path, monkeypatch):
    """Eclipsed ethane (D3h) reaches every direction its group lets it move
    in bonds and angles, so it takes no dihedrals; stepped off along the
    torsion, the refit decides again and turns to staggered (it stopped 11 deg
    from eclipsed, steps of 1e-16 A, without them)."""
    import copy
    cfg, path = _planar(tmp_path, cfg=copy.deepcopy(_ETHANE_ECLIPSED))
    summary, fitted, printed = _run(cfg, tmp_path, monkeypatch, config_path=path)
    best = summary["best"]
    s = best["answer_saddle"]
    assert detect_symmetry(cfg["elements"], np.asarray(fitted[0]))[0] == "D3h"
    assert s["step_off"] == "taken" and s["saddle"] is False and s["objective_change"] < -5.0
    assert _hcch(best["coords"]) == pytest.approx([60.0, 60.0, 180.0], abs=0.5)
    assert "[internal] dihedrals added" in printed


def test_a_config_built_refit_off_a_saddle_decides_its_dihedrals_again(tmp_path, monkeypatch):
    import copy
    from runner.run_from_config import build_optimizer_from_config
    from runner.usability import prepare_run_directory, validate_config
    pytest.importorskip("pyscf")
    monkeypatch.chdir(tmp_path)
    twisted = np.asarray(_ETHANE_ECLIPSED["geometry"]["coords_angstrom"], dtype=float)
    c, s_ = np.cos(np.radians(20.0)), np.sin(np.radians(20.0))
    twisted[5:] = twisted[5:] @ np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]).T
    got = {}
    for stated in ("auto", False):
        cfg = copy.deepcopy(_ETHANE_ECLIPSED)
        cfg["internal_coordinates"] = {"use_dihedrals": stated}
        cfg["output"] = {"root": str(tmp_path / "runs"), "artifacts": False}
        path = tmp_path / "ethane.yaml"
        path.write_text(yaml.safe_dump(cfg))
        validate_config(cfg)
        prepare_run_directory(cfg, path)
        with contextlib.redirect_stdout(io.StringIO()):
            opt = build_optimizer_from_config(cfg, verbose=False, refresh_hessian=False)
            rb = opt._config_rebuild
            got[stated] = (opt._ic_use_dihedrals, rb.dihedrals_auto,
                           rb(twisted)._ic_use_dihedrals, rb.step_off(twisted))
    assert got["auto"][:3] == (False, True, False)
    assert got["auto"][3]._ic_use_dihedrals is True
    assert got[False][:2] == (False, False) and got[False][3]._ic_use_dihedrals is False


def test_a_stepped_off_fit_rebuilds_with_the_coordinate_set_it_settled_on():
    from runner.run_from_config import _ConfigRebuild
    rb = _ConfigRebuild(["O", "H", "H"], [], {"ic_use_dihedrals": False, "symmetry": None})
    rb.single_fit, rb.stated_group, rb.dihedrals_auto = False, True, True
    out = rb.as_built(types.SimpleNamespace(_ic_use_dihedrals=True))
    assert out.kwargs == {"ic_use_dihedrals": True, "symmetry": None}
    assert rb.kwargs["ic_use_dihedrals"] is False
    assert (out.single_fit, out.stated_group, out.dihedrals_auto) == (False, True, False)
    stated = _ConfigRebuild(["O", "H", "H"], [], {"ic_use_dihedrals": False})
    assert stated.as_built(types.SimpleNamespace(_ic_use_dihedrals=True)) is stated


def _uncertainty(tmp_path, monkeypatch, symmetry, refreshes=None, cfg=None, extra=()):
    import cli
    if refreshes is not None:
        _spy_refresh(monkeypatch, refreshes)
    cfg, path = _planar(tmp_path, symmetry=symmetry, cfg=cfg)
    cfg["output"] = {"root": str(tmp_path / "runs"), "artifacts": False}
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(tmp_path)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["uncertainty", str(path), "--mode", "bootstrap", "--samples", "4",
                         "--workers", "1", "--seed", "3", "--no-bootstrap-persist",
                         "--no-laplace-persist", *extra])
    hits = list(tmp_path.rglob("uncertainty_run_summary.json"))
    assert len(hits) == 1, (code, err.getvalue()[-2000:])
    return code, json.loads(hits[0].read_text(encoding="utf-8")), out.getvalue(), err.getvalue()


def test_quantize_uncertainty_with_one_start_steps_off_the_saddle(tmp_path, monkeypatch):
    refreshes = []
    code, bundle, out, _ = _uncertainty(tmp_path, monkeypatch, "auto", refreshes)
    assert code == 0 and bundle["answer_saddle"]["step_off"] == "taken"
    assert len(refreshes) == 2                                       # the fit's, then the step-off's
    assert bundle["hessian_refresh"]["moved_ma"] == pytest.approx(1e3 * refreshes[-1]["moved_ang"])
    assert bundle["hessian_refresh"]["moved_ma"] != pytest.approx(1e3 * refreshes[0]["moved_ang"])
    assert bundle["answer_saddle"]["saddle"] is False
    x = np.asarray(bundle["posterior_state"]["coords"], dtype=float).reshape(-1, 3)
    assert _pyramid_height(x) > 0.3                                  # the widths describe the pyramid
    assert not any("saddle" in w for w in bundle["warnings"])
    assert "[uncertainty] the answer is not a minimum of the fit" in out


def test_quantize_uncertainty_without_a_refresh_steps_off_and_cannot_tell_the_new_answer(
        tmp_path, monkeypatch):
    """At N-H 0.9719 the fit's own Hessian lies within reach of its planar
    answer, so the saddle is read without a refresh; the step-off then has no
    Hessian at its answer (saddle unknown), runs no refresh, and the fit-end
    reported is the step-off's own."""
    from backend.quantize import MolecularOptimizer as MO
    cfg = _nh3_cfg()
    r = 0.9719
    cfg["geometry"]["coords_angstrom"] = [[0, 0, 0], [r, 0, 0], [-r / 2, r * 3 ** 0.5 / 2, 0],
                                          [-r / 2, -r * 3 ** 0.5 / 2, 0]]
    refreshes, runs, real = [], [], MO.run

    def run(self, *a, **k):
        got = real(self, *a, **k)
        runs.append(1)
        if len(runs) == 1:                     # the first fit reads as stopped at max_iter
            self.termination = {**(getattr(self, "termination", None) or {}), "reason": "max_iter"}
        return got
    monkeypatch.setattr(MO, "run", run)
    code, bundle, _, _ = _uncertainty(tmp_path, monkeypatch, "auto", refreshes, cfg=cfg,
                                      extra=["--no-hessian-refresh"])
    s = bundle["answer_saddle"]
    assert code == 0 and s["step_off"] == "taken" and refreshes == []
    assert len(runs) == 2 + 4                  # the fit, the step-off, 4 bootstrap refits
    assert s["saddle"] is None and s["lowest_curvature_rel"] is None
    x = np.asarray(bundle["posterior_state"]["coords"], dtype=float).reshape(-1, 3)
    assert _pyramid_height(x) > 0.3
    assert not any("max_iter" in w for w in bundle["warnings"])


def test_quantize_uncertainty_reports_a_saddle_a_stated_group_holds(tmp_path, monkeypatch):
    code, bundle, _, err = _uncertainty(tmp_path, monkeypatch, "D3h")
    assert code == 0 and bundle["answer_saddle"]["saddle"] is True
    assert bundle["answer_saddle"]["step_off"] is None
    assert any("is not a minimum of the fit" in w for w in bundle["warnings"])
    assert "is not a minimum of the fit" in err
    assert "along a mode of the quantum Hessian, " in err and "softest" not in err


def test_quantize_uncertainty_steps_off_a_saddle_the_data_make(tmp_path, monkeypatch):
    import copy
    code, bundle, _, _ = _uncertainty(tmp_path, monkeypatch, "auto",
                                      cfg=copy.deepcopy(_H2CO_PYRAMID_DATA))
    s = bundle["answer_saddle"]
    assert code == 0 and s["step_off"] == "taken" and s["saddle"] is False
    assert s["stepped_off_from"]["lowest_curvature_rel"] > 0.01
    x = np.asarray(bundle["posterior_state"]["coords"], dtype=float).reshape(-1, 3)
    assert detect_symmetry(["C", "O", "H", "H"], x)[0] == "Cs"
