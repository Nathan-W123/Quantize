"""A nudged start a stated point group cannot be placed on is fitted from its
projection onto start 1's group (T-228).

quantize run fits its first start as given and the others from copies nudged
by N(0, 0.03 A) per coordinate. Each fit places a stated group afresh on its
own start, by the principal axes of the coordinate spread, and a nudged start
can be refused where start 1 was not: staggered ethane stated C3v (every
nudged copy), CH2F2 stated C2v (a full group), CH4 C3v and a 24-atom C2v
molecule ended BALANCED runs with "Symmetry error" at a later start (T-227).
run_multistart now replaces such a start, before any fit, by its projection
onto the group placed on start 1. Every other start is left as built, so a
run that worked is unchanged.
"""
from __future__ import annotations

import contextlib
import copy
import io
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

import backend.multistart as ms  # noqa: E402
import backend.symmetry as symmetry  # noqa: E402
from backend.multistart import _place_stated_group_on_nudged_starts as place_nudged  # noqa: E402
from backend.symmetry import StatedGroupPlacementError, create_symmetry  # noqa: E402
from dev.tests.test_validate_stated_group import staggered_ethane  # noqa: E402

ETHANE = ["C", "C"] + ["H"] * 6
WATER = ["O", "H", "H"]
WATER_X = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])


def _run_starts(x, seed, n=3):
    """The starts run_generic builds: the geometry, then copies nudged by
    N(0, 0.03 A) per coordinate with atom 0 anchored."""
    rng = np.random.default_rng(seed)
    starts = [x.copy()]
    for _ in range(n - 1):
        jitter = rng.normal(0.0, 0.03, size=x.shape)
        jitter[0] = 0.0
        starts.append(x + jitter)
    return starts


def _refused(label, elems, x):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            create_symmetry(label, elems, x, explain=False)
    except StatedGroupPlacementError:
        return True
    return False


def _call(starts, elems, setting, info=None):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        got = place_nudged(starts, elems, setting, info)
    return (*got, out.getvalue())


def _ethane_starts(seed=17, n=3):
    starts = _run_starts(staggered_ethane(), seed, n)
    assert not _refused("C3v", ETHANE, starts[0])
    assert all(_refused("C3v", ETHANE, s) for s in starts[1:]), "premise: every nudged start refused"
    return starts


def test_a_refused_nudged_start_is_fitted_from_its_projection_onto_start_1s_group():
    starts = _ethane_starts()
    out, info, printed = _call(starts, ETHANE, "C3v")
    with contextlib.redirect_stdout(io.StringIO()):
        sym = create_symmetry("C3v", ETHANE, starts[0])
    assert np.array_equal(out[0], starts[0])
    for k in (1, 2):
        assert np.allclose(out[k], sym.symmetrize(starts[k]), atol=1e-12)
        assert not _refused("C3v", ETHANE, out[k])      # its fit can place the group now
        assert np.max(np.linalg.norm(sym.symmetrize(out[k]) - out[k], axis=1)) < 1e-9
    moved = max(float(np.max(np.linalg.norm(out[k] - starts[k], axis=1))) for k in (1, 2))
    assert info == {"applied": False, "projected_starts": [2, 3], "point_group": "C3v",
                    "max_move_ang": moved}
    assert printed == (f"[multistart] the stated point group C3v could not be placed on nudged "
                       f"starts 2, 3 as built, so those are taken from their projection onto "
                       f"start 1's C3v instead (largest move {moved:.3f} A).\n")


def test_only_the_refused_starts_move():
    """Start 3 is placed as built and is left exactly as built."""
    starts = _ethane_starts()
    starts[2] = np.asarray(create_symmetry("C3v", ETHANE, starts[0]).symmetrize(starts[2]))
    starts[2] = starts[2] + 1e-6 * np.arange(starts[2].size).reshape(starts[2].shape)
    assert not _refused("C3v", ETHANE, starts[2]), "premise"
    given = {"applied": False, "reason": "why"}
    out, info, printed = _call(starts, ETHANE, "C3v", given)
    assert np.array_equal(out[2], starts[2]) and not np.array_equal(out[1], starts[1])
    assert info["projected_starts"] == [2] and info["reason"] == "why"
    assert given == {"applied": False, "reason": "why"}          # the caller's dict is kept
    assert ("nudged start 2 as built, so it is taken from its projection onto start 1's C3v "
            "instead") in printed
    assert "refused_after_projection" not in info


def test_starts_the_group_places_on_are_returned_untouched():
    starts = _run_starts(WATER_X, 42)
    assert not any(_refused("C2v", WATER, s) for s in starts), "premise"
    info = {"applied": False, "reason": "why"}
    out, got, printed = _call(starts, WATER, "C2v", info)
    assert out is starts and got is info and printed == ""
    out, got, printed = _call(starts, WATER, "C2v", None)
    assert out is starts and got is None and printed == ""


def _refuse_everything(monkeypatch):
    calls = []

    def fake(label, elements, coords, tol=0.5, auto_orient=True, explain=True):
        calls.append(label)
        raise StatedGroupPlacementError("scripted")
    monkeypatch.setattr(symmetry, "create_symmetry", fake)
    return calls


@pytest.mark.parametrize("setting", [None, "", "auto", " Auto ", "C1", "c1"])
def test_a_detected_or_no_group_is_left_alone(setting, monkeypatch):
    calls = _refuse_everything(monkeypatch)
    starts = _ethane_starts()
    out, info, printed = _call(starts, ETHANE, setting, None)
    assert out is starts and info is None and printed == "" and calls == []


def test_starts_already_projected_are_left_alone(monkeypatch):
    calls = _refuse_everything(monkeypatch)
    starts = _ethane_starts()
    info = {"applied": True, "point_group": "C3v"}
    out, got, _ = _call(starts, ETHANE, "C3v", info)
    assert out is starts and got is info and calls == []


def test_one_start_is_left_alone(monkeypatch):
    calls = _refuse_everything(monkeypatch)
    starts = [staggered_ethane()]
    out, info, _ = _call(starts, ETHANE, "C3v")
    assert out is starts and calls == []


def test_a_start_1_the_group_cannot_be_placed_on_is_left_to_its_fit(monkeypatch):
    """Its fit raises the full message, as before."""
    calls = _refuse_everything(monkeypatch)
    starts = _ethane_starts()
    out, info, printed = _call(starts, ETHANE, "C3v")
    assert out is starts and info is None and printed == ""
    assert calls == ["C3v"] * 3                      # starts 2 and 3, then start 1


def test_a_start_that_fails_otherwise_is_left_to_its_fit(monkeypatch):
    real = symmetry.create_symmetry
    starts = _ethane_starts()

    def fake(label, elements, coords, tol=0.5, auto_orient=True, explain=True):
        if np.array_equal(coords, starts[1]):
            raise RuntimeError("scripted")
        return real(label, elements, coords, tol=tol, auto_orient=auto_orient, explain=explain)
    monkeypatch.setattr(symmetry, "create_symmetry", fake)
    out, info, _ = _call(starts, ETHANE, "C3v")
    assert np.array_equal(out[1], starts[1]) and info["projected_starts"] == [3]


@pytest.mark.parametrize("dihedrals", [False, "default"])
def test_the_run_completes_where_it_ended_with_a_symmetry_error(dihedrals, tmp_path, monkeypatch):
    """quantize run (BALANCED, no quantum backend) on staggered ethane stated
    C3v: T-227's runs exited 1 at start 2; every start is now fitted, the
    refused ones from their projection, and the summary says which."""
    import runner.run_generic as rg
    from runner.usability import prepare_run_directory, validate_config
    import yaml
    cfg = {
        "name": "ethane_stated_c3v", "preset": "BALANCED", "rng_seed": 17, "symmetry": "C3v",
        "elements": ETHANE, "coordinate_mode": "internal",
        "geometry": {"method": "coords", "coords_angstrom": staggered_ethane().tolist()},
        "isotopologues": [{"name": "parent", "masses": [12.0, 12.0] + [1.00782503207] * 6,
                           "components": ["B"], "obs_b0_mhz": [19913.0], "alpha_mhz": [0.0],
                           "sigma_mhz": [0.5]}],
        "quantum": {"backend": "none"}, "rovibrational_corrections": {"mode": "none"},
        "output": {"root": str(tmp_path / "runs"), "artifacts": False},
    }
    if dihedrals is False:                       # the default ("auto") probes every start
        cfg["internal_coordinates"] = {"use_dihedrals": False}
    path = tmp_path / "ethane.yaml"
    path.write_text(yaml.safe_dump(cfg))
    real_ms, real_one = rg.run_multistart, ms._run_one_start
    fitted = []

    def one(payload):
        fitted.append(np.asarray(payload["coords"], dtype=float).copy())
        return real_one(payload)
    monkeypatch.setattr(ms, "_run_one_start", one)
    monkeypatch.setattr(rg, "run_multistart", lambda *a, **k: real_ms(*a, **{**k, "max_workers": 1}))
    validate_config(cfg)
    prepare_run_directory(cfg, path)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        summary = rg.main(cfg)
    assert len(fitted) == 3
    assert not any(_refused("C3v", ETHANE, s) for s in fitted)
    info = summary["start_symmetry"]
    assert info["projected_starts"] and info["point_group"] == "C3v"
    assert "could not be placed on nudged start" in out.getvalue()
    assert "either" not in out.getvalue()


def test_a_projection_the_group_refuses_too_is_said_so(monkeypatch):
    """CH4 stated Cs is refused on most projections too: the run still stops
    at that start, and says why first."""
    starts = _ethane_starts()
    monkeypatch.setattr(ms, "_stated_group_refuses",
                        lambda start, elems, setting: not np.array_equal(start, starts[0]))
    out, info, printed = _call(starts, ETHANE, "C3v")
    assert info["projected_starts"] == [2, 3] and info["refused_after_projection"] == [2, 3]
    assert printed.splitlines()[1] == (
        "[multistart] C3v could not be placed on the projection of starts 2, 3 either: a fit "
        "from it stops with a Symmetry error. `symmetry: auto`, or a preset with one start "
        "(FAST_DEBUG), avoids that.")
    monkeypatch.setattr(ms, "_stated_group_refuses",
                        lambda start, elems, setting: np.array_equal(start, starts[1]))
    _, info, printed = _call(starts, ETHANE, "C3v")
    assert "refused_after_projection" not in info and "either" not in printed


# --- the held corrections' probe ---------------------------------------------

def test_the_probe_descends_from_a_refused_starts_projection():
    starts = _ethane_starts()
    with contextlib.redirect_stdout(io.StringIO()) as out:
        got = ms._probe_start(starts, 1, ETHANE, "C3v")
    sym = create_symmetry("C3v", ETHANE, starts[0])
    assert np.allclose(got, sym.symmetrize(starts[1]), atol=1e-12)
    assert out.getvalue() == ("[multistart] the held-corrections probe from start 2 descends from "
                              "its projection onto start 1's C3v (the stated group could not be "
                              "placed on start 2 as built).\n")


@pytest.mark.parametrize("k, setting", [(0, "C3v"), (1, "auto"), (1, None), (1, "C1")])
def test_the_probe_takes_start_1_and_unstated_groups_as_built(k, setting):
    starts = _ethane_starts()
    with contextlib.redirect_stdout(io.StringIO()) as out:
        got = ms._probe_start(starts, k, ETHANE, setting)
    assert np.array_equal(got, starts[k]) and out.getvalue() == ""


def test_the_probe_takes_a_placed_start_or_a_refused_start_1_as_built(monkeypatch):
    starts = _run_starts(WATER_X, 42)
    assert np.array_equal(ms._probe_start(starts, 1, WATER, "C2v"), starts[1])
    _refuse_everything(monkeypatch)
    starts = _run_starts(staggered_ethane(), 17)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        got = ms._probe_start(starts, 1, ETHANE, "C3v")
    assert np.array_equal(got, starts[1]) and out.getvalue() == ""


def test_the_held_corrections_probe_builds_from_it(tmp_path, monkeypatch):
    """When start 1 reaches no minimum the probe tries start 2; under a stated
    group it used to build start 2 as built and stop the run (T-228
    verifier)."""
    starts = _ethane_starts()
    built = []

    class Stop(Exception):
        pass

    class Probe:
        def __init__(self, coords, elems, isotopologues, **kw):
            built.append(np.asarray(coords, dtype=float).copy())
            self._corr_backend = object()

        def _correction_level_table(self):
            if len(built) == 1:
                return None
            raise Stop
    monkeypatch.setattr(ms, "MolecularOptimizer", Probe)
    kw = {"symmetry": "C3v", "harmonic_from_hessian": True, "base_workdir": str(tmp_path)}
    with contextlib.redirect_stdout(io.StringIO()), pytest.raises(Stop):
        ms._shared_held_corrections(starts, ETHANE, [], kw)
    sym = create_symmetry("C3v", ETHANE, starts[0])
    assert np.array_equal(built[0], starts[0])
    assert np.allclose(built[1], sym.symmetrize(starts[1]), atol=1e-12)


# --- quantize uncertainty's builder ------------------------------------------

def test_the_uncertainty_builder_takes_the_projection_before_the_dihedral_choice(tmp_path):
    """build_optimizer_from_config decides the dihedrals over every start
    before any fit; with use_dihedrals left at "auto" that built a refused
    nudged start and stopped quantize uncertainty (T-228 verifier)."""
    from runner.run_from_config import build_optimizer_from_config
    cfg = {
        "name": "ethane_stated_c3v", "preset": "BALANCED", "rng_seed": 17, "symmetry": "C3v",
        "elements": ETHANE, "coordinate_mode": "internal",
        "geometry": {"method": "coords", "coords_angstrom": staggered_ethane().tolist()},
        "isotopologues": [{"name": "parent", "masses": [12.0, 12.0] + [1.00782503207] * 6,
                           "components": ["B"], "obs_b0_mhz": [19913.0], "alpha_mhz": [0.0],
                           "sigma_mhz": [0.5]}],
        "quantum": {"backend": "none"}, "rovibrational_corrections": {"mode": "none"},
        "output": {"root": str(tmp_path / "runs"), "artifacts": False},
    }
    with contextlib.redirect_stdout(io.StringIO()) as out:
        opt = build_optimizer_from_config(cfg, multistart=False, verbose=False)
    assert np.allclose(opt.coords, staggered_ethane())
    assert "could not be placed on nudged starts 2, 3 as built" in out.getvalue()

