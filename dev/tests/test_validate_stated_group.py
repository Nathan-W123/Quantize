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
    assert ("each multistart start is placed afresh, so a later start can be held to a "
            "misplaced C3v, or fail where C3v cannot be placed on it nor on its projection onto "
            "start 1's C3v.") in line
    assert line.endswith("`symmetry: auto` keeps the frame detection finds.")
    assert "The coordinates sit" not in out          # the start itself is in C3v
    assert "although they are in" not in out


def test_coordinates_off_their_group_warn_with_the_distance(tmp_path, monkeypatch):
    w = np.array(BASE["geometry"]["coords_angstrom"], float)
    w[1, 1] += 0.01                                  # one H 0.01 A along the H...H line
    code, out, _ = _validate(_water(w), tmp_path, monkeypatch)
    assert code == 0 and "Config OK" in out
    line = next(s for s in out.splitlines() if "The coordinates sit" in s)
    off = float(line.split("sit ")[1].split(" A")[0])
    assert 0.004 < off < 0.01                        # about half the move: the centre and
                                                     # the frame follow the moved atom
    assert ("allows in the frame the placement found: either they are not in C2v, or the "
            "placement put C2v in a wrong frame.") in line
    assert "Start 1 is fitted as given, not projected onto C2v" in line
    assert line.endswith("Use `symmetry: auto`, or give coordinates in C2v.")
    assert "rotations of them" not in out and "nudged" not in out


def test_the_off_group_tolerance_is_the_runs(monkeypatch):
    w = np.array(BASE["geometry"]["coords_angstrom"], float)
    small, large = w.copy(), w.copy()
    small[1, 1] += 1.0e-4                            # 5e-5 A off: under 1e-4
    large[1, 1] += 4.0e-4                            # 2e-4 A off: over it
    assert stated_group_check(_water(small)) == (None, [])
    assert len(stated_group_check(_water(large))[1]) == 1
    monkeypatch.setattr(multistart, "OUTSIDE_GROUP_TOL_ANG", 1e-3)
    assert stated_group_check(_water(large)) == (None, [])


def _no_method(**geometry):
    cfg = _water(**geometry)
    cfg["geometry"].pop("method")
    return cfg


@pytest.mark.parametrize("cfg", [
    _water(sym="auto"), _water(sym="AUTO"), _water(sym=" Auto "), _water(sym=None), _water(sym=""),
    _water(smiles="O"), _water(method="bonds", bonds=[[0, 1], [0, 2]]),
    _water(method="pubchem", identifier="water"), _no_method(bonds=[[0, 1], [0, 2]]),
], ids=["auto", "AUTO", "spaced-auto", "absent", "blank", "smiles", "bonds", "pubchem",
        "no-method"])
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


# --- read as the run reads the config ---------------------------------------

def test_symbols_method_and_smiles_are_read_as_the_run_reads_them(tmp_path, monkeypatch):
    """The run strips element symbols, strips and lower-cases the method and
    ignores a blank SMILES (run_generic._build_geometry)."""
    cfg = _water()
    cfg["elements"] = ["O", "H ", " H"]
    code, out, err = _validate(cfg, tmp_path, monkeypatch)
    assert code == 0 and "Config OK" in out and err == ""
    w = np.array(BASE["geometry"]["coords_angstrom"], float)
    w[1, 1] += 0.01
    for geometry in ({"method": " Coords "}, {"smiles": "  "}):
        _, warnings = stated_group_check(_water(w, **geometry))
        assert any("The coordinates sit" in line for line in warnings), geometry


# --- the run's nudged starts -------------------------------------------------

def staggered_ethane():
    """Staggered ethane (D3d), C-C along z."""
    import math
    cc, ch, ang = 1.535, 1.094, math.radians(111.2)
    r, z = ch * math.sin(ang), cc / 2 + ch * math.cos(math.pi - ang)
    ring = lambda zz, ph: [[r * math.cos(ph + 2 * math.pi * k / 3),
                            r * math.sin(ph + 2 * math.pi * k / 3), zz] for k in range(3)]
    return np.array([[0, 0, cc / 2], [0, 0, -cc / 2]] + ring(z, 0.0) + ring(-z, math.pi / 3))


def test_a_group_refused_only_on_nudged_starts_as_built_validates_silently(tmp_path, monkeypatch):
    """Staggered ethane stated C3v: placed in every rotation, refused on every
    start nudged as the run nudges them, placed on every projection of those.
    The run fits such a start from its projection onto start 1's C3v (T-228),
    so there is nothing to warn about (T-227 warned; the run then failed)."""
    cfg = copy.deepcopy(BASE)
    cfg.update(name="ethane", elements=["C", "C"] + ["H"] * 6, symmetry="C3v")
    cfg["geometry"] = {"method": "coords", "coords_angstrom": staggered_ethane().tolist()}
    m = [12.0, 12.0] + [1.00782503207] * 6
    cfg["isotopologues"] = [{"name": "C2H6", "masses": m, "components": ["B"],
                             "obs_b0_mhz": [19913.0], "alpha_mhz": [0.0], "sigma_mhz": [0.5]}]
    x = staggered_ethane()
    refused = 0
    for d in usability._nudges(12, x.shape):
        try:
            _quiet(symmetry.create_symmetry, "C3v", cfg["elements"], x + d, explain=False)
        except StatedGroupPlacementError:
            refused += 1
    assert refused == 12                             # the case the run now handles
    code, out, err = _validate(cfg, tmp_path, monkeypatch)
    assert code == 0 and "Config OK" in out and err == ""
    assert "config-warning" not in out


def test_the_nudges_are_the_runs_size_and_fixed():
    a, b = usability._nudges(12, (5, 3)), usability._nudges(12, (5, 3))
    assert all(np.array_equal(p, q) for p, q in zip(a, b))
    sd = float(np.std(np.concatenate([d.ravel() for d in a])))
    assert usability.STATED_GROUP_NUDGE_ANG == 0.03 and 0.024 < sd < 0.036


# --- the wrong-frame case (exact coordinates, misplaced group) ----------------

def test_coordinates_in_the_group_placed_in_a_wrong_frame_are_told_so():
    """Exact-Td CH4 stated C3v in an orientation where the rule misplaces C3v:
    the coordinates are in C3v, so the advice is not to give them in C3v."""
    _, x = _ch4("wrong")
    error, warnings = stated_group_check(_methane(x))
    assert error is None
    first = warnings[0]
    assert first.startswith("[config-warning] C3v was placed on the given coordinates in a frame "
                            "they sit ")
    assert "although they are in C3v (in " in first and "Give coordinates" not in first
    assert not any("The coordinates sit" in w for w in warnings)


# --- the counting rules, with scripted placements ----------------------------

class _Placed:
    def __init__(self, off):
        self.off = off
        self.point_group = "C2v"

    def symmetrize(self, coords):
        out = np.array(coords, dtype=float)
        out[0, 0] += self.off
        return out


def _script(monkeypatch, given, rotations=(), projected=()):
    """create_symmetry answers in order: the given coordinates, the 12
    rotations, then the 12 nudged copies projected (copies as built are not
    placed: the run projects those it cannot place, T-228). Each answer is an
    offset (placed, the copy sits that far off), "refuse" or "boom"."""
    pad = lambda seq: list(seq) + [0.0] * (12 - len(seq))
    plan = [given] + pad(rotations) + pad(projected)
    calls = []

    def fake(label, elements, coords, tol=0.5, auto_orient=True, explain=True):
        calls.append(explain)
        what = plan[len(calls) - 1]
        if what == "refuse":
            raise StatedGroupPlacementError("Atom permutation detection failed (scripted)")
        if what == "boom":
            raise RuntimeError("scripted")
        return _Placed(what)
    monkeypatch.setattr(symmetry, "create_symmetry", fake)
    return calls


def test_only_the_given_coordinates_build_the_full_message(monkeypatch):
    calls = _script(monkeypatch, 0.0)
    assert stated_group_check(_water()) == (None, [])
    assert calls == [True] + [False] * 24


def test_a_copy_is_misplaced_beyond_twice_the_starts_own_offset(monkeypatch):
    _script(monkeypatch, 0.01, rotations=[0.015] * 12)          # under 2 x 0.01 + 1e-4
    _, warnings = stated_group_check(_water())
    assert len(warnings) == 1 and "The coordinates sit 0.01 A" in warnings[0]
    _script(monkeypatch, 0.01, rotations=[0.0202])               # over it
    _, warnings = stated_group_check(_water())
    assert ("it was placed in a frame the copy sits up to 0.0202 A off in 1. "
            in warnings[1])


def test_a_copy_off_by_more_than_the_tolerance_is_misplaced(monkeypatch):
    _script(monkeypatch, 0.0, rotations=[5e-4])
    _, warnings = stated_group_check(_water())
    assert warnings == [
        "[config-warning] C2v was placed on the given coordinates, but of 12 rotations of them it "
        "was placed in a frame the copy sits up to 5.00e-04 A off in 1. The placement follows the "
        "spread of the coordinates, which leaves a direction free here, and each multistart start "
        "is placed afresh, so a later start can be held to a misplaced C2v, or fail where C2v "
        "cannot be placed on it nor on its projection onto start 1's C2v. "
        "`symmetry: auto` keeps the frame detection finds."]
    _script(monkeypatch, 0.0, rotations=[5e-5])
    assert stated_group_check(_water()) == (None, [])


def test_the_counts_and_the_largest_offset_are_reported(monkeypatch):
    _script(monkeypatch, 0.0, rotations=["refuse", 0.03, "refuse", 0.05, 0.02, "refuse"])
    _, warnings = stated_group_check(_water())
    assert ("it was refused in 3 and placed in a frame the copy sits up to 0.05 A off in 3. "
            in warnings[0])


def test_a_copy_that_breaks_otherwise_is_not_counted(monkeypatch):
    _script(monkeypatch, 0.0, rotations=["boom"], projected=["boom"])
    assert stated_group_check(_water()) == (None, [])


def test_nudged_copies_count_refusals_and_misplacement_of_their_projections(monkeypatch):
    _script(monkeypatch, 0.0, projected=["refuse", "refuse", 0.04])
    _, warnings = stated_group_check(_water())
    assert warnings == [
        "[config-warning] Of 12 copies of the coordinates nudged as the run nudges its later "
        "starts (0.03 A per coordinate) and projected onto the C2v placed on the coordinates, it "
        "was refused in 2 and placed in a frame the copy sits up to 0.04 A off in 1. A run with "
        "more than one start (the BALANCED and STRICT presets) fits a nudged start from such a "
        "projection when its correction probe finds start 1 leads to a minimum in C2v, or when "
        "C2v cannot be placed on the start as built, and places C2v on it afresh, so a later "
        "start can fail or be held to a misplaced C2v. `symmetry: auto` keeps the frame "
        "detection finds."]


def test_a_wrong_frame_needs_a_rotation_that_places_on_the_group(monkeypatch):
    _script(monkeypatch, 0.06, rotations=[0.0] + [0.06] * 11)
    _, warnings = stated_group_check(_water())
    assert warnings[0] == (
        "[config-warning] C2v was placed on the given coordinates in a frame they sit 0.06 A off, "
        "although they are in C2v (in 1 of 12 rotations of them it was placed with them on it): "
        "the placement put the group in a wrong frame, and start 1, fitted as given, then starts "
        "outside the group its fit is held to. `symmetry: auto` keeps the frame detection finds.")
    _script(monkeypatch, 0.06, rotations=[2e-4] + [0.06] * 11)    # not on it: over 1e-4
    _, warnings = stated_group_check(_water())
    assert warnings[0].startswith("[config-warning] The coordinates sit 0.06 A")


def test_small_distances_print_in_exponent_form():
    assert usability._ang(1.25e-4) == "1.25e-04" and usability._ang(0.0599) == "0.0599"
    assert usability._ang(1e-3) == "0.001"



def test_a_wrong_frame_is_named_just_over_the_tolerance(monkeypatch):
    _script(monkeypatch, 5e-4, rotations=[0.0] + [5e-4] * 11)
    _, warnings = stated_group_check(_water())
    assert warnings[0].startswith("[config-warning] C2v was placed on the given coordinates in a "
                                  "frame they sit 5.00e-04 A off, although they are in C2v")


def test_one_refused_projection_warns(monkeypatch):
    _script(monkeypatch, 0.0, projected=["refuse"])
    _, warnings = stated_group_check(_water())
    assert len(warnings) == 1
    assert ("(0.03 A per coordinate) and projected onto the C2v placed on the coordinates, it "
            "was refused in 1. ") in warnings[0]


def test_misplaced_projections_alone_warn(monkeypatch):
    _script(monkeypatch, 0.0, projected=[0.04, 0.02])
    _, warnings = stated_group_check(_water())
    assert len(warnings) == 1
    assert ("projected onto the C2v placed on the coordinates, it was placed in a frame the copy "
            "sits up to 0.04 A off in 2. ") in warnings[0]

