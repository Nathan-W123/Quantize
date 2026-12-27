"""An answer that sits on a saddle of the quantum surface (B4(i), T-198).

Planar NH3 is the inversion saddle at HF/STO-3G. The B and C it fits are even
in the inversion and the gradient along it is zero by symmetry, so a run of
one start (FAST_DEBUG) from the planar geometry stayed planar and reported
the saddle as its answer with no warning (h 0.0, N-H 0.9719 under auto). The
quantum Hessian the fit refreshes at its answer shows the saddle (lowest
internal curvature -0.11 of the largest); a run of one start now steps off it
downhill once and refits (h 0.409, the pyramid), and an answer still on a
saddle -- held there by a stated group -- is reported.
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

from backend.multistart import _step_off_saddle  # noqa: E402
from backend.symmetry import detect_symmetry  # noqa: E402
from dev.tests.test_linear_start import _optimizer, _water  # noqa: E402
from dev.tests.test_start_symmetry import _nh3_cfg, _pyramid_height, _run  # noqa: E402


# --- reading the curvature at the answer -----------------------------------------------

def _with_hessian(hess, at=None):
    """An optimizer holding a given quantum Hessian at its geometry (the
    quantum object stands in for the one a fit creates)."""
    opt, _ = _optimizer(_water(104.5), None)
    opt._hessian_ref_coords = np.asarray(opt.coords if at is None else at, dtype=float).copy()
    opt.quantum = types.SimpleNamespace(_hessian_bohr=np.asarray(hess, dtype=float))
    return opt


def _internal_hessian(opt, eig):
    """A Hessian whose internal (non-rigid) eigenvalues are ``eig``."""
    P = opt._rigid_mode_projector(opt.coords, np.asarray(opt._rigid_ref_masses
                                                         if opt._rigid_ref_masses is not None
                                                         else np.ones(3), dtype=float))
    w, v = np.linalg.eigh(P)
    internal = v[:, w > 0.5]
    return internal @ np.diag(eig) @ internal.T


def test_a_positive_curvature_is_no_saddle():
    opt = _with_hessian(np.zeros((9, 9)))
    opt.quantum._hessian_bohr = _internal_hessian(opt, [0.5, 0.3, 0.1])
    got = opt.answer_saddle()
    assert got["saddle"] is False and got["lowest_curvature_rel"] == pytest.approx(0.2)


def test_a_negative_internal_curvature_is_a_saddle_and_names_its_direction():
    opt = _with_hessian(np.zeros((9, 9)))
    H = _internal_hessian(opt, [0.5, 0.3, -0.1])
    opt.quantum._hessian_bohr = H
    got = opt.answer_saddle()
    assert got["saddle"] is True and got["lowest_curvature_rel"] == pytest.approx(-0.2)
    v = got["mode"].reshape(-1)
    assert np.linalg.norm(v) == pytest.approx(1.0) and v @ H @ v == pytest.approx(-0.1)
    step = opt.saddle_step(got)
    assert np.sqrt(np.mean(step ** 2)) == pytest.approx(opt.SADDLE_STEP_RMS_ANG)


def test_round_off_below_the_tolerance_is_no_saddle():
    opt = _with_hessian(np.zeros((9, 9)))
    opt.quantum._hessian_bohr = _internal_hessian(opt, [0.5, 0.3, -1e-6])
    assert opt.answer_saddle()["saddle"] is False


def test_a_hessian_away_from_the_answer_tells_nothing():
    opt = _with_hessian(np.zeros((9, 9)))
    opt.quantum._hessian_bohr = _internal_hessian(opt, [0.5, 0.3, -0.1])
    opt._hessian_ref_coords = opt.coords + 2.0 * float(opt.orca_update_thresh)
    assert opt.answer_saddle() is None


def test_a_target_centred_prior_tells_nothing(monkeypatch):
    opt = _with_hessian(np.zeros((9, 9)))
    opt.quantum._hessian_bohr = _internal_hessian(opt, [0.5, 0.3, -0.1])
    monkeypatch.setattr(type(opt), "_target_prior_active", lambda self: True)
    assert opt.answer_saddle() is None


def test_rigid_motions_are_not_a_saddle():
    """Negative curvature only along translations and rotations is no saddle."""
    opt = _with_hessian(np.zeros((9, 9)))
    masses = np.asarray(opt._rigid_ref_masses if opt._rigid_ref_masses is not None else np.ones(3))
    P = opt._rigid_mode_projector(opt.coords, masses)
    rigid = np.eye(9) - P
    opt.quantum._hessian_bohr = _internal_hessian(opt, [0.5, 0.3, 0.1]) - 5.0 * rigid
    assert opt.answer_saddle()["saddle"] is False


# --- the step off, by itself ------------------------------------------------------------

class _Fit:
    def __init__(self, coords, energy=None, saddle=False, fail=False):
        self.coords = np.asarray(coords, dtype=float)
        self.history = [] if energy is None else [{"energy": energy}]
        self._saddle, self._fail, self.refreshed = saddle, fail, 0

    def run(self):
        if self._fail:
            raise RuntimeError("SCF not converged")
        return self.coords

    def refresh_hessian_at_answer(self):
        self.refreshed += 1
        return {"passes": 1}

    def answer_saddle(self, coords=None):
        return {"saddle": self._saddle, "lowest_curvature_rel": -0.1 if self._saddle else 0.05,
                "mode": np.ones_like(self.coords) / np.sqrt(self.coords.size)}

    def saddle_step(self, saddle):
        return 0.1 * np.asarray(saddle["mode"])


_SADDLE = {"saddle": True, "lowest_curvature_rel": -0.1, "mode": np.ones((3, 3)) / 3.0}


@pytest.mark.parametrize("off, refresh, taken, why", [
    (dict(energy=-2.0), True, True, "taken"),
    (dict(energy=-2.0), False, True, "taken"),
    (dict(energy=None), True, True, "taken"),                     # energies unknown: curvature decides
    (dict(energy=-2.0, saddle=True), True, False, "rejected: it ended on a saddle again"),
    (dict(energy=-0.5), True, False, "rejected: it ended higher in energy"),
    (dict(energy=-1.0), True, False, "rejected: it ended higher in energy"),   # not lower
    (dict(fail=True), True, False, "failed (RuntimeError: SCF not converged)"),
])
def test_the_step_off_is_kept_only_downhill_off_a_saddle(off, refresh, taken, why):
    first = _Fit(np.zeros((3, 3)), energy=-1.0, saddle=True)
    built = []

    def build(at):
        built.append(np.asarray(at, dtype=float))
        return _Fit(at, **off)

    with contextlib.redirect_stdout(io.StringIO()) as out:
        got, record, ref = _step_off_saddle(first, _SADDLE, build, refresh=refresh, prefix="[t]")
    assert np.allclose(built[0], first.coords + first.saddle_step(_SADDLE))
    assert record["step_off"] == why
    assert (got is not first) is taken
    if taken:
        assert record["saddle"] is False and record["stepped_off_from"] == {"lowest_curvature_rel": -0.1}
        assert got.refreshed == int(refresh) and (ref is not None) is refresh
    else:
        assert record["saddle"] is True and record["stepped_off_from"] is None and ref is None
        assert "keeping the saddle" in out.getvalue()


class _Rebuild:
    def __init__(self, single_fit=True, stated_group=False):
        self.single_fit, self.stated_group, self.built = single_fit, stated_group, 0

    def __call__(self, at):
        self.built += 1
        return _Fit(at, energy=-2.0)


@pytest.mark.parametrize("single_fit, stated_group, steps", [
    (True, False, True), (False, False, False), (True, True, False)])
def test_quantize_uncertainty_steps_off_only_a_single_fit_without_a_stated_group(
        single_fit, stated_group, steps):
    from runner.run_from_config import step_off_saddle
    first = _Fit(np.zeros((3, 3)), energy=-1.0, saddle=True)
    first._config_rebuild = rb = _Rebuild(single_fit, stated_group)
    with contextlib.redirect_stdout(io.StringIO()):
        got, record = step_off_saddle(first, refresh=True)
    assert (rb.built == 1) is steps and (got is not first) is steps
    assert record["step_off"] == ("taken" if steps else None)
    if steps:
        assert got._config_rebuild is rb and record["step_off_hessian_refresh"] == {"passes": 1}


def test_quantize_uncertainty_without_a_curvature_reading_changes_nothing():
    from runner.run_from_config import step_off_saddle
    first = _Fit(np.zeros((3, 3)), energy=-1.0, saddle=True)
    first.answer_saddle = lambda coords=None: None
    first._config_rebuild = rb = _Rebuild()
    assert step_off_saddle(first) == (first, None) and rb.built == 0


# --- through quantize run and quantize uncertainty --------------------------------------

def _planar(tmp_path, preset="FAST_DEBUG", symmetry="auto"):
    pytest.importorskip("pyscf")
    cfg = _nh3_cfg()
    cfg["preset"], cfg["symmetry"] = preset, symmetry
    path = tmp_path / "nh3.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return cfg, path


@pytest.mark.parametrize("symmetry", ["auto", None])
def test_a_one_start_run_from_the_planar_saddle_steps_off_to_the_pyramid(tmp_path, monkeypatch, symmetry):
    from backend.quantize import MolecularOptimizer as MO
    cfg, path = _planar(tmp_path, symmetry=symmetry)
    refreshes, real = [], MO.refresh_hessian_at_answer

    def spy(self, *a, **k):
        got = real(self, *a, **k)
        refreshes.append(got)
        return got
    monkeypatch.setattr(MO, "refresh_hessian_at_answer", spy)
    summary, fitted, printed = _run(cfg, tmp_path, monkeypatch, config_path=path)
    best = summary["best"]
    x = np.asarray(best["coords"], dtype=float)
    assert _pyramid_height(fitted[0]) == 0.0
    assert detect_symmetry(cfg["elements"], x)[0] == "C3v" and _pyramid_height(x) > 0.3
    s = best["answer_saddle"]
    assert s["step_off"] == "taken" and s["saddle"] is False
    assert s["stepped_off_from"]["lowest_curvature_rel"] < -0.05
    assert best["hessian_refresh"] == refreshes[-1]                  # the step-off's own refresh
    assert len(refreshes) == 2 and refreshes[0] != refreshes[-1]
    assert "stepped off downhill and was refitted to a minimum" in printed
    assert "warning: the selected answer sits on a saddle" not in printed


def test_a_stated_planar_group_keeps_the_saddle_and_says_so(tmp_path, monkeypatch):
    cfg, path = _planar(tmp_path, symmetry="D3h")
    summary, _, printed = _run(cfg, tmp_path, monkeypatch, config_path=path)
    best = summary["best"]
    assert _pyramid_height(best["coords"]) < 1e-6
    assert best["answer_saddle"]["saddle"] is True and best["answer_saddle"]["step_off"] is None
    assert "warning: the selected answer sits on a saddle of the quantum surface" in printed
    assert "the stated symmetry holds it there" in printed


def test_a_run_of_several_starts_never_steps_off(tmp_path, monkeypatch):
    cfg, path = _planar(tmp_path, preset="BALANCED")
    summary, _, printed = _run(cfg, tmp_path, monkeypatch, config_path=path)
    assert all((r.get("answer_saddle") or {}).get("step_off") is None for r in summary["results"])
    assert any((r.get("answer_saddle") or {}).get("saddle") for r in summary["results"])
    assert summary["best"]["answer_saddle"]["saddle"] is False
    assert "stepping off" not in printed and "warning: the selected answer sits" not in printed


def _uncertainty(tmp_path, monkeypatch, symmetry, refreshes=None):
    import cli
    from backend.quantize import MolecularOptimizer as MO
    if refreshes is not None:
        real = MO.refresh_hessian_at_answer

        def spy(self, *a, **k):
            got = real(self, *a, **k)
            refreshes.append(got)
            return got
        monkeypatch.setattr(MO, "refresh_hessian_at_answer", spy)
    cfg, path = _planar(tmp_path, symmetry=symmetry)
    cfg["output"] = {"root": str(tmp_path / "runs"), "artifacts": False}
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(tmp_path)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["uncertainty", str(path), "--mode", "bootstrap", "--samples", "4",
                         "--workers", "1", "--seed", "3", "--no-bootstrap-persist",
                         "--no-laplace-persist"])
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
    assert isinstance(bundle["hessian_refresh"], dict)               # the step-off's own refresh
    assert not any("saddle" in w for w in bundle["warnings"])
    assert "[uncertainty] the answer sits on a saddle" in out


def test_quantize_uncertainty_reports_a_saddle_a_stated_group_holds(tmp_path, monkeypatch):
    code, bundle, _, err = _uncertainty(tmp_path, monkeypatch, "D3h")
    assert code == 0 and bundle["answer_saddle"]["saddle"] is True
    assert bundle["answer_saddle"]["step_off"] is None
    assert any("sits on a saddle of the quantum surface" in w for w in bundle["warnings"])
    assert "sits on a saddle of the quantum surface" in err
