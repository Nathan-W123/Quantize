"""A stated point group that cannot be placed says why, without a traceback (T-224).

A stated group is oriented by the principal axes of inertia, which do not fix
the direction of a group smaller than a symmetric or spherical top's own
(dev/stated_subgroup_frames.py, D-459): any stated group of CH4 is refused in
most orientations, and under BALANCED every CH4 stated-group run failed. The
refusal was a raw permutation traceback advising "increase tol". It is now a
StatedGroupPlacementError (a ValueError) naming the cause and the fix, and
quantize run and quantize uncertainty print it with the exit status the
traceback had (1). Groups that place are built exactly as before.
"""
import contextlib
import copy
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
import cli  # noqa: E402
from backend.symmetry import (PointGroupSymmetry, StatedGroupPlacementError,  # noqa: E402
                              create_symmetry)
from dev.stated_subgroup_frames import oriented, td  # noqa: E402

CH4 = ["C", "H", "H", "H", "H"]
WATER = np.array([[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]])


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


# ── the error ───────────────────────────────────────────────────────────────

def test_a_ch4_subgroup_that_cannot_be_placed_says_why():
    x = oriented(td(1.10), 0)          # refused in this orientation (T-223)
    with pytest.raises(StatedGroupPlacementError) as info:
        _quiet(create_symmetry, "C3v", CH4, x)
    msg = str(info.value)
    assert isinstance(info.value, ValueError)
    assert msg.startswith("the stated point group C3v could not be placed on this geometry")
    assert "atoms 2, 3, 4, 5 (counting from 1)" in msg
    assert "spherical top" in msg and "a later start" in msg
    assert "The geometry being placed reads as C3v." in msg
    assert msg.endswith("Use `symmetry: auto`, which keeps the frame detection finds.")
    assert "increase tol" not in msg
    assert isinstance(info.value.__cause__, ValueError)


def test_a_geometry_without_the_stated_symmetry_says_so():
    with pytest.raises(StatedGroupPlacementError) as info:
        _quiet(create_symmetry, "C3v", ["O", "H", "H"], WATER)
    msg = str(info.value)
    assert "atoms 2, 3 (counting from 1)" in msg
    assert "Either the geometry does not have C3v symmetry" in msg
    assert "reads as C2v" in msg


def test_a_given_frame_is_named_as_given():
    with pytest.raises(StatedGroupPlacementError) as info:
        _quiet(create_symmetry, "C3v", ["O", "H", "H"], WATER, auto_orient=False)
    msg = str(info.value)
    assert "in the frame it was given (not re-oriented)" in msg
    assert "principal axes" not in msg


def test_an_unsupported_label_is_still_its_own_error():
    with pytest.raises(ValueError) as info:
        _quiet(create_symmetry, "Q9z", ["O", "H", "H"], WATER)
    assert not isinstance(info.value, StatedGroupPlacementError)
    assert "Unsupported point group" in str(info.value)


def test_auto_and_full_groups_are_never_refused():
    for s in range(20):
        _quiet(create_symmetry, "auto", CH4, oriented(td(1.10), s))
        _quiet(create_symmetry, "C2v", ["O", "H", "H"], oriented(WATER, s))


def test_a_group_that_places_is_built_as_before():
    for s in (0, 3, 11):
        x = oriented(WATER, s)
        new = _quiet(create_symmetry, "C2v", ["O", "H", "H"], x)
        old = _quiet(PointGroupSymmetry, "C2v", ["O", "H", "H"], x, tol=0.5, auto_orient=True)
        assert new.point_group == old.point_group
        np.testing.assert_array_equal(new.symmetrize(x + 0.01), old.symmetrize(x + 0.01))


def test_other_failures_while_placing_are_not_relabelled(monkeypatch):
    import backend.symmetry as symmetry

    def boom(*a, **k):
        raise ValueError("something else")
    monkeypatch.setattr(symmetry, "_find_permutations", boom)
    with pytest.raises(ValueError) as info:
        _quiet(create_symmetry, "C2v", ["O", "H", "H"], WATER)
    assert not isinstance(info.value, StatedGroupPlacementError)
    assert str(info.value) == "something else"


# ── quantize run and quantize uncertainty ────────────────────────────────────

def _config(tmp_path, name="wc3v"):
    cfg = yaml.safe_load((_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml").read_text())
    cfg = copy.deepcopy(cfg)
    cfg.update(name=name, preset="FAST_DEBUG", symmetry="C3v",
               output={"root": str(tmp_path / "runs"), "artifacts": True})
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def _main(argv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = cli.main(argv)
    return code, out.getvalue()


def test_run_prints_the_reason_with_the_old_exit_status(tmp_path, monkeypatch):
    code, out = _main(["run", str(_config(tmp_path))], tmp_path, monkeypatch)
    assert code == 1
    assert "Symmetry error: the stated point group C3v could not be placed" in out
    assert "Use `symmetry: auto`" in out
    assert "Traceback" not in out


def test_uncertainty_prints_the_reason_and_writes_its_bundle(tmp_path, monkeypatch):
    code, out = _main(["uncertainty", str(_config(tmp_path, "wunc")), "--mode", "bootstrap",
                       "--samples", "2", "--workers", "1", "--seed", "3"], tmp_path, monkeypatch)
    assert code == 1
    assert "Symmetry error: the stated point group C3v could not be placed" in out
    assert "Traceback" not in out
    hits = list((tmp_path / "runs").rglob("uncertainty_run_summary.json"))
    assert len(hits) == 1
    bundle = json.loads(hits[0].read_text(encoding="utf-8"))
    assert bundle["exit_status"] == 1
    assert bundle["symmetry_error"].startswith("the stated point group C3v could not be placed")
