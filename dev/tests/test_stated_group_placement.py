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
import re
import runpy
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

def _refused_ch4():
    """The first of 200 orientations whose stated C3v is refused (most are,
    T-223), so the test does not hang on one random-rotation seed."""
    for seed in range(200):
        x = oriented(td(1.10), seed)
        try:
            _quiet(create_symmetry, "C3v", CH4, x)
        except StatedGroupPlacementError as exc:
            return exc
    raise AssertionError("no orientation refused")


def test_a_ch4_subgroup_that_cannot_be_placed_says_why():
    exc = _refused_ch4()
    msg = str(exc)
    assert isinstance(exc, ValueError)
    assert msg.startswith("the stated point group C3v could not be placed on this geometry")
    assert "in the orientation built for a stated group (from the spread of the atoms' coordinates)" in msg
    atoms = [int(a) for a in re.search(r"atoms? ([\d, ]+) \(counting from 1\)", msg).group(1).split(", ")]
    assert atoms and min(atoms) >= 1 and max(atoms) <= 5
    assert "the orientation rule does not find C3v's axes on this molecule" in msg
    assert "spherical top" in msg and "a later start" in msg
    assert "The geometry being placed reads as C3v." in msg
    assert msg.endswith("Use `symmetry: auto`, which keeps the frame detection finds.")
    assert "increase tol" not in msg
    assert isinstance(exc.__cause__, ValueError)
    assert str(exc.__cause__).startswith("Atom permutation detection failed")


def test_a_full_group_the_rule_misses_names_the_rule():
    # T-224 verifier: ethylene reads as D2h and its stated D2h is refused in
    # its own frame (and in every random orientation tried).
    eth = np.array([[0, 0, 0.667], [0, 0, -0.667], [0, 0.923, 1.232], [0, -0.923, 1.232],
                    [0, 0.923, -1.232], [0, -0.923, -1.232]])
    el = ["C", "C", "H", "H", "H", "H"]
    assert _quiet(create_symmetry, "auto", el, eth).point_group == "D2h"      # premise
    with pytest.raises(StatedGroupPlacementError) as info:
        _quiet(create_symmetry, "D2h", el, eth)
    msg = str(info.value)
    assert "the orientation rule does not find D2h's axes on this molecule" in msg
    assert "ethylene D2h" in msg and "reads as D2h" in msg


def test_one_unmatched_atom_is_singular():
    from backend.symmetry import _placement_message
    exc = ValueError("Atom permutation detection failed under operation\nUnmatched atom indices: [2]  (tol = 0.500 A).")
    msg = _placement_message("Cs", ["O", "H", "H"], WATER, exc)
    assert "atom 3 (counting from 1) has no partner" in msg


def test_the_label_is_named_as_normalized():
    with pytest.raises(StatedGroupPlacementError) as info:
        _quiet(create_symmetry, "c3v", ["O", "H", "H"], WATER)
    assert str(info.value).startswith("the stated point group C3v could not be placed")


def test_a_detection_that_fails_leaves_out_what_the_geometry_reads_as(monkeypatch):
    import backend.symmetry as symmetry

    def boom(*a, **k):
        raise RuntimeError("detection failed")
    monkeypatch.setattr(symmetry, "detect_symmetry", boom)
    with pytest.raises(StatedGroupPlacementError) as info:
        _quiet(create_symmetry, "C3v", ["O", "H", "H"], WATER)
    msg = str(info.value)
    assert "reads as" not in msg
    assert msg.endswith("Use `symmetry: auto`, which keeps the frame detection finds.")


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
    assert "the geometry is turned away from the frame's C3v elements" in msg
    assert "spread of the atoms" not in msg and "orientation rule" not in msg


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
    """(exit code, stdout, stderr)."""
    monkeypatch.chdir(tmp_path)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


def test_run_prints_the_reason_with_the_old_exit_status(tmp_path, monkeypatch):
    code, out, err = _main(["run", str(_config(tmp_path))], tmp_path, monkeypatch)
    assert code == 1
    assert "Symmetry error: the stated point group C3v could not be placed" in err
    assert "Use `symmetry: auto`" in err
    assert "Traceback" not in out + err


def test_run_leaves_other_failures_alone(tmp_path, monkeypatch):
    def boom():
        raise ValueError("a failure inside a fit")
    monkeypatch.setattr(cli, "run_from_config_main", boom)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="a failure inside a fit"):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            cli.main(["run", str(_config(tmp_path))])


def test_the_compatibility_runner_prints_the_reason(tmp_path, monkeypatch):
    path = _config(tmp_path, "wlegacy")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_from_config.py", str(path)])
    err = io.StringIO()
    with pytest.raises(SystemExit) as info:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            runpy.run_path(str(_ROOT / "runner" / "run_from_config.py"), run_name="__main__")
    assert str(info.value.code).startswith("Symmetry error: the stated point group C3v could not be placed")
    assert "Traceback" not in err.getvalue()


def test_uncertainty_prints_the_reason_and_writes_its_bundle(tmp_path, monkeypatch):
    code, out, err = _main(["uncertainty", str(_config(tmp_path, "wunc")), "--mode", "bootstrap",
                            "--samples", "2", "--workers", "1", "--seed", "3"], tmp_path, monkeypatch)
    assert code == 1
    assert "Symmetry error: the stated point group C3v could not be placed" in err
    assert "Traceback" not in out + err
    hits = list((tmp_path / "runs").rglob("uncertainty_run_summary.json"))
    assert len(hits) == 1
    bundle = json.loads(hits[0].read_text(encoding="utf-8"))
    assert bundle["exit_status"] == 1
    assert bundle["symmetry_error"].startswith("the stated point group C3v could not be placed")


def _refused_or_none(seed):
    try:
        _quiet(create_symmetry, "C3v", CH4, oriented(td(1.10), seed))
    except StatedGroupPlacementError as exc:
        return exc
    return None


def test_explain_false_refuses_without_building_the_message(monkeypatch):
    """quantize validate counts refusals on many copies (T-227): explain=False
    raises the same type with the matcher's text and never runs detection."""
    import backend.symmetry as symmetry
    x = next(oriented(td(1.10), s) for s in range(200)
             if isinstance(_refused_or_none(s), StatedGroupPlacementError))
    calls = []
    real = symmetry.detect_symmetry
    monkeypatch.setattr(symmetry, "detect_symmetry", lambda *a, **k: calls.append(1) or real(*a, **k))
    with pytest.raises(StatedGroupPlacementError) as info:
        _quiet(create_symmetry, "C3v", CH4, x, explain=False)
    assert str(info.value).startswith("Atom permutation detection failed")
    assert str(info.value) == str(info.value.__cause__)
    assert calls == []

