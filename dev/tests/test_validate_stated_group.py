"""`quantize validate` places a stated point group on the config's own
coordinates, as `quantize run` will (T-227).

Before T-227 validate checked only the label and said "Config OK" for a
stated group the run then refused (T-224), or placed only in some
orientations, so that a later multistart start failed (D-459).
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

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / ".github")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cli  # noqa: E402
import backend.multistart as multistart  # noqa: E402
import backend.symmetry as symmetry  # noqa: E402
import runner.usability as usability  # noqa: E402
from backend.symmetry import StatedGroupPlacementError, create_symmetry  # noqa: E402
from dev.stated_subgroup_frames import oriented, td  # noqa: E402
from runner.usability import stated_group_check, validate_config  # noqa: E402

BASE = yaml.safe_load((_ROOT / "configs" / "example_water_semi_experimental.yaml").read_text())
CH4 = ["C", "H", "H", "H", "H"]


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def _water(coords=None, sym="C2v", **geometry):
    cfg = copy.deepcopy(BASE)
    if coords is not None:
        cfg["geometry"]["coords_angstrom"] = np.asarray(coords, float).tolist()
    cfg["geometry"].update(geometry)
    if sym is None:
        cfg.pop("symmetry", None)
    else:
        cfg["symmetry"] = sym
    return cfg


def _methane(coords, sym="C3v"):
    cfg = copy.deepcopy(BASE)
    cfg.update(name="methane", elements=list(CH4), symmetry=sym)
    cfg["geometry"] = {"method": "coords", "coords_angstrom": np.asarray(coords, float).tolist()}
    m = [12.0] + [1.00782503207] * 4
    cfg["isotopologues"] = [{"name": "CH4", "masses": m, "components": ["B"],
                             "obs_b0_mhz": [157122.6], "alpha_mhz": [0.0], "sigma_mhz": [0.5]}]
    return cfg


def _ch4(kind):
    """The first oriented CH4 (T-223's td/oriented) whose C3v placement is
    refused, placed right (start in the group) or placed wrong (start off)."""
    for seed in range(400):
        x = oriented(td(1.10), seed)
        try:
            g = _quiet(create_symmetry, "C3v", CH4, x)
        except StatedGroupPlacementError:
            if kind == "refused":
                return seed, x
            continue
        off = float(np.max(np.linalg.norm(g.symmetrize(x) - x, axis=1)))
        if (kind == "right" and off < 1e-6) or (kind == "wrong" and off > 0.01):
            return seed, x
    raise AssertionError(f"no {kind} orientation in 400")


def _validate(cfg, tmp_path, monkeypatch, name="c"):
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["validate", str(path)])
    return code, out.getvalue(), err.getvalue()


def test_a_group_the_coordinates_have_validates_silently(tmp_path, monkeypatch):
    code, out, err = _validate(_water(), tmp_path, monkeypatch)
    assert code == 0 and "Config OK" in out and err == ""
    assert "stated" not in out and "rotations" not in out
    assert stated_group_check(_water()) == (None, [])


def test_a_refused_group_fails_with_the_runs_message_and_status(tmp_path, monkeypatch):
    _, x = _ch4("refused")
    code, out, err = _validate(_methane(x), tmp_path, monkeypatch)
    with pytest.raises(StatedGroupPlacementError) as info:
        _quiet(create_symmetry, "C3v", CH4, x)
    assert code == 1
    assert err.strip() == f"Symmetry error: {info.value}"
    assert "Config OK" not in out and "Traceback" not in out + err


def test_a_group_placed_in_only_some_orientations_warns(tmp_path, monkeypatch):
    _, x = _ch4("right")
    code, out, err = _validate(_methane(x), tmp_path, monkeypatch)
    assert code == 0 and "Config OK" in out and err == ""
    line = next(s for s in out.splitlines() if "rotations of them" in s)
    assert line.startswith("[config-warning] C3v was placed on the given coordinates, but of 12 "
                           "rotations of them it was refused in ")
    assert "each multistart start is placed afresh" in line
    assert line.endswith("`symmetry: auto` keeps the frame detection finds.")
    assert "The coordinates sit" not in out          # the start itself is in C3v


def test_a_misplacing_rotation_is_named_with_its_distance(monkeypatch):
    """A rotation whose copy C3v is placed on in a frame the copy sits off
    (T-223's "wrong" frames). Found by trying rotations of the right start
    itself: a spherical top's free directions follow 1e-16 noise, so a
    rotated copy is not placed the way another orientation was."""
    from scipy.spatial.transform import Rotation
    _, x = _ch4("right")
    c = x - x.mean(axis=0)
    for seed in range(400):
        rot = Rotation.random(random_state=1000 + seed).as_matrix()
        y = c @ rot.T
        try:
            g = _quiet(create_symmetry, "C3v", CH4, y)
        except StatedGroupPlacementError:
            continue
        off = float(np.max(np.linalg.norm(g.symmetrize(y) - y, axis=1)))
        if off > 0.01:
            break
    else:
        raise AssertionError("no misplacing rotation in 400")
    monkeypatch.setattr(usability, "_rotations", lambda n: [rot])
    error, warnings = stated_group_check(_methane(x))
    assert error is None and len(warnings) == 1
    assert (f"it was placed in a frame the coordinates sit up to {off:.3g} A off in 1. "
            in warnings[0])
    assert "refused in" not in warnings[0]


def test_coordinates_off_their_group_warn_with_the_distance(tmp_path, monkeypatch):
    w = np.array(BASE["geometry"]["coords_angstrom"], float)
    w[1, 1] += 0.01                                  # one H 0.01 A along the H...H line
    code, out, _ = _validate(_water(w), tmp_path, monkeypatch)
    assert code == 0 and "Config OK" in out
    line = next(s for s in out.splitlines() if "The coordinates sit" in s)
    off = float(line.split("sit ")[1].split(" A")[0])
    assert 0.004 < off < 0.01                        # about half the move: the centre and
                                                     # the frame follow the moved atom
    assert "Start 1 is fitted as given, not projected onto C2v" in line
    assert "rotations of them" not in out            # an honest start is not "misplaced"


def test_the_off_group_tolerance_is_the_runs(monkeypatch):
    w = np.array(BASE["geometry"]["coords_angstrom"], float)
    small, large = w.copy(), w.copy()
    small[1, 1] += 1.0e-4                            # 5e-5 A off: under 1e-4
    large[1, 1] += 4.0e-4                            # 2e-4 A off: over it
    assert stated_group_check(_water(small)) == (None, [])
    assert len(stated_group_check(_water(large))[1]) == 1
    monkeypatch.setattr(multistart, "OUTSIDE_GROUP_TOL_ANG", 1e-3)
    assert stated_group_check(_water(large)) == (None, [])


@pytest.mark.parametrize("cfg", [
    _water(sym="auto"), _water(sym="AUTO"), _water(sym=None), _water(sym=""),
    _water(smiles="O"), _water(method="bonds", bonds=[[0, 1], [0, 2]]),
    _water(method="pubchem", identifier="water"),
], ids=["auto", "AUTO", "absent", "blank", "smiles", "bonds", "pubchem"])
def test_auto_and_geometries_built_at_run_time_are_not_checked(cfg, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("create_symmetry called")
    monkeypatch.setattr(symmetry, "create_symmetry", boom)
    assert stated_group_check(cfg) == (None, [])


def test_a_legacy_molecule_config_is_not_checked(monkeypatch):
    monkeypatch.setattr(symmetry, "create_symmetry", lambda *a, **k: 1 / 0)
    cfg = {"molecule": "water", "symmetry": "C2v",
           "geometry": {"method": "coords", "coords_angstrom": [[0, 0, 0]]}}
    assert stated_group_check(cfg) == (None, [])


def test_a_check_that_breaks_is_a_warning_not_a_crash(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("unexpected")
    monkeypatch.setattr(symmetry, "create_symmetry", boom)
    code, out, err = _validate(_water(), tmp_path, monkeypatch)
    assert code == 0 and "Config OK" in out and err == ""
    assert ("[config-warning] The stated point group C2v could not be checked on the "
            "coordinates (RuntimeError: unexpected).") in out


def test_a_label_is_reported_normalized(tmp_path, monkeypatch):
    w = np.array(BASE["geometry"]["coords_angstrom"], float)
    w[1, 1] += 0.01
    _, warnings = stated_group_check(_water(w, sym="c2v"))
    assert "the stated C2v allows" in warnings[0]


def test_run_does_not_call_it(tmp_path, monkeypatch):
    """validate_config, which every run calls, leaves the check to validate,
    so no run changes (status, output) with T-227."""
    def boom(*a, **k):
        raise AssertionError("stated_group_check called")
    monkeypatch.setattr(usability, "stated_group_check", boom)
    monkeypatch.setattr(cli, "stated_group_check", boom)
    _, x = _ch4("refused")
    _quiet(validate_config, _methane(x))             # no placement, no raise
    monkeypatch.setattr(cli, "run_from_config_main", lambda: None)
    path = tmp_path / "r.yaml"
    path.write_text(yaml.safe_dump(_methane(x)), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        assert cli.main(["run", str(path)]) == 0


def test_the_rotations_are_fixed_and_proper():
    a, b = usability._rotations(12), usability._rotations(12)
    assert len(a) == 12
    for q, r in zip(a, b):
        assert np.array_equal(q, r)
        assert np.allclose(q @ q.T, np.eye(3)) and np.isclose(np.linalg.det(q), 1.0)
    assert len({np.round(q, 6).tobytes() for q in a}) == 12
