"""Every quantize run start is fitted in the first start's point group (page
item 25, D-277).

quantize run fits its first start from the given geometry and the others from
copies with every atom nudged by N(0, 0.03 A) per coordinate. Each fit detects
its point group from its own start at a 0.05 A tolerance, so a nudged start
often lost part of the molecule's symmetry and was fitted under fewer
constraints (28 of 44 default runs, T-141; HF benzene's nudged starts came out
C1 and Cs). backend.multistart.symmetrize_starts reads the group once, from
the first start, and projects every later start onto it.

A run does that only once the held corrections' probe has found that the first
start descends to a minimum in its own point group (_shared_start_symmetry). A
first start on or near a symmetric saddle (planar NH3, or NH3 0.02 A off
planar, which still reads D3h) would otherwise hold every start to the
saddle's group, where a nudged start that lost it is the run's way off.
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
import dev.monofluoro_references as REF  # noqa: E402
from backend.multistart import _shared_start_symmetry, symmetrize_starts  # noqa: E402
from backend.quantize import MolecularOptimizer  # noqa: E402
from backend.symmetry import detect_symmetry  # noqa: E402
from dev.validation_references import VALIDATION_SET  # noqa: E402

CONFIG = _ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml"

_MOLS = {m.key: m for m in [*REF.MOLECULES, *REF.MOLECULES_SET2, *REF.MOLECULES_SET3,
                            *REF.CALIBRATION_ONLY, *VALIDATION_SET]}


def _geometry(mol):
    eq = getattr(mol, "equilibrium_geometry", None)
    return np.asarray(eq if eq is not None else mol.geometry, dtype=float)


def _default_starts(x, seed, n=3):
    """The starts run_generic builds before this change: the geometry, then
    copies nudged by N(0, 0.03 A) per coordinate with atom 0 anchored."""
    rng = np.random.default_rng(seed)
    starts = [x.copy()]
    for _ in range(n - 1):
        jitter = rng.normal(0.0, 0.03, size=x.shape)
        jitter[0] = 0.0
        starts.append(x + jitter)
    return starts


@pytest.mark.parametrize("key", sorted(_MOLS))
def test_every_start_takes_the_first_starts_point_group(key):
    mol = _MOLS[key]
    elems = list(mol.elems)
    # A theory minimum is symmetric to about 1e-5 A, not exactly.
    x = _geometry(mol) + np.random.default_rng(0).normal(0.0, 1e-5, size=_geometry(mol).shape)
    group = detect_symmetry(elems, x)[0]
    for seed in (17, 42, 1, 2, 3):
        starts = _default_starts(x, seed)
        out, info = symmetrize_starts(starts, elems, "auto")
        assert np.array_equal(out[0], starts[0]), "the first start is returned as given"
        assert [detect_symmetry(elems, s)[0] for s in out] == [group] * 3, (key, seed)
        if group == "C1":
            assert info is None
            assert all(np.array_equal(a, b) for a, b in zip(out, starts))
        else:
            assert info["point_group"] == group
            # A start keeps the part of its nudge the symmetry allows: the
            # projection is orthogonal, so over all atoms together it moves by
            # no more than the nudge itself (one atom alone can move more).
            for a, b in zip(out[1:], starts[1:]):
                assert np.linalg.norm(a - b) <= np.linalg.norm(b - x) + 1e-6
            assert info["max_move_ang"] == pytest.approx(
                max(float(np.max(np.linalg.norm(a - b, axis=1))) for a, b in zip(out[1:], starts[1:])))


def test_the_benzene_starts_that_lost_symmetry_now_keep_it():
    """The case T-141 found: HF benzene's nudged starts detected C1 and Cs."""
    mol = _MOLS["benzene"]
    elems = list(mol.elems)
    x = _geometry(mol)
    starts = _default_starts(x, 42)
    assert detect_symmetry(elems, starts[0])[0] == "D6h"
    assert {detect_symmetry(elems, s)[0] for s in starts[1:]} != {"D6h"}
    out, info = symmetrize_starts(starts, elems, "auto")
    assert info["point_group"] == "D6h"
    assert [detect_symmetry(elems, s)[0] for s in out] == ["D6h"] * 3


def test_a_start_already_in_the_group_is_left_where_it_is():
    """Projection moves only the symmetry-breaking part: a start that is a
    symmetric distortion of the first (here every bond 1% longer) stays put."""
    mol = _MOLS["benzene"]
    elems = list(mol.elems)
    x = _geometry(mol)
    c = x.mean(axis=0)
    stretched = c + 1.01 * (x - c)
    out, _ = symmetrize_starts([x, stretched], elems, "auto")
    assert np.max(np.abs(out[1] - stretched)) < 1e-10


def test_no_symmetry_leaves_the_starts_alone():
    mol = _MOLS["benzene"]
    elems = list(mol.elems)
    starts = _default_starts(_geometry(mol), 42)
    out, info = symmetrize_starts(starts, elems, None)
    assert info is None
    assert all(np.array_equal(a, b) for a, b in zip(out, starts))


def test_one_start_is_returned_as_given():
    mol = _MOLS["benzene"]
    x = _geometry(mol)
    out, info = symmetrize_starts([x], list(mol.elems), "auto")
    assert info is None and len(out) == 1 and np.array_equal(out[0], x)


def test_a_stated_group_is_imposed_on_every_start():
    mol = _MOLS["formaldehyde"]
    elems = list(mol.elems)
    starts = _default_starts(_geometry(mol), 42)
    out, info = symmetrize_starts(starts, elems, "C2v")
    assert info["point_group"] == "C2v"
    assert [detect_symmetry(elems, s)[0] for s in out] == ["C2v"] * 3


def _run_helper(starts, elems, capture, **kw):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        got = _shared_start_symmetry(starts, elems, {"symmetry": "auto", **kw}, capture)
    return (*got, out.getvalue())


def _formaldehyde_starts():
    mol = _MOLS["formaldehyde"]
    x = _geometry(mol)
    starts = _default_starts(x, 17)
    elems = list(mol.elems)
    assert {detect_symmetry(elems, s)[0] for s in starts[1:]} != {"C2v"}, "premise"
    return starts, elems


def _reached(x, **over):
    """What the probe records when it reached the minimum x from start 1."""
    return {"from_start": 1, "min_is_saddle": False, "min_coords": np.asarray(x, dtype=float), **over}


def test_the_starts_take_the_group_when_start_1_reached_the_minimum():
    starts, elems = _formaldehyde_starts()
    out, info, printed = _run_helper(starts, elems, _reached(starts[0]))
    assert info["applied"] and info["point_group"] == "C2v"
    assert np.array_equal(out[0], starts[0])
    assert [detect_symmetry(elems, s)[0] for s in out] == ["C2v"] * 3
    assert "every start in C2v" in printed


def test_a_first_start_on_a_saddle_keeps_the_nudged_starts():
    """The probe reached a minimum only from start 2: start 1's group may be
    a saddle's, and the nudged starts are how the run leaves it."""
    starts, elems = _formaldehyde_starts()
    out, info, printed = _run_helper(starts, elems, {"from_start": 2})
    assert info["applied"] is False and "start 1 reached no minimum" in info["reason"]
    assert all(np.array_equal(a, b) for a, b in zip(out, starts))
    assert "fitted as built" in printed


def test_a_minimum_reached_elsewhere_in_the_frame_still_counts():
    """The probe's minimum may come back rotated and shifted: it is aligned
    to start 1 before its symmetry is read."""
    starts, elems = _formaldehyde_starts()
    c, s_ = np.cos(0.7), np.sin(0.7)
    rot = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    moved = (rot @ (starts[0] - starts[0].mean(axis=0)).T).T + [3.0, -1.0, 2.0]
    _, info, _ = _run_helper(starts, elems, _reached(moved))
    assert info["applied"] and info["point_group"] == "C2v"


def test_a_minimum_outside_start_1s_group_keeps_the_nudged_starts():
    """Start 1 reads C2v but descends to a point off C2v: it sat near a
    saddle, and the minimum lies where the nudged starts can go."""
    starts, elems = _formaldehyde_starts()
    off = starts[0].copy()
    off[2, 2] += 0.3  # one H well out of the molecular plane (NH3's pyramid: ~0.3 A)
    out, info, printed = _run_helper(starts, elems, _reached(off))
    assert info["applied"] is False and "off its point group C2v" in info["reason"]
    assert all(np.array_equal(a, b) for a, b in zip(out[1:], starts[1:]))
    # start 1 is fitted from the minimum its descent reached (B4(a), T-194): from
    # where it began its own C2v would hold it to the saddle's plane
    assert info["seeded_start"] == 1 and np.array_equal(out[0], off)
    assert "near a saddle" in printed and "start 1 is fitted from the minimum" in printed


def _off_plane(starts):
    off = starts[0].copy()
    off[2, 2] += 0.3
    return off


def test_a_later_start_whose_descent_reached_the_minimum_is_fitted_from_it():
    starts, elems = _formaldehyde_starts()
    off = _off_plane(starts)
    out, info, printed = _run_helper(starts, elems, _reached(off, from_start=2))
    assert info["seeded_start"] == 2 and np.array_equal(out[1], off)
    assert np.array_equal(out[0], starts[0]) and np.array_equal(out[2], starts[2])
    assert "start 2 is fitted from the minimum" in printed


@pytest.mark.parametrize("setting", ["auto", "", "AUTO", " auto "])
def test_seeding_follows_a_detected_group(setting):
    starts, elems = _formaldehyde_starts()
    with contextlib.redirect_stdout(io.StringIO()):
        out, info = _shared_start_symmetry(starts, elems, {"symmetry": setting}, _reached(_off_plane(starts)))
    assert info["seeded_start"] == 1


def test_a_stated_group_is_never_seeded():
    starts, elems = _formaldehyde_starts()
    out, info, printed = _run_helper(starts, elems, _reached(_off_plane(starts)), symmetry="C2v")
    assert info["applied"] is False and "seeded_start" not in info
    assert all(np.array_equal(a, b) for a, b in zip(out, starts))
    assert "fitted from the minimum" not in printed


def test_a_saddle_the_probe_stopped_on_is_never_seeded():
    starts, elems = _formaldehyde_starts()
    out, info, _ = _run_helper(starts, elems, _reached(_off_plane(starts), from_start=2, min_is_saddle=True))
    assert "seeded_start" not in info
    assert all(np.array_equal(a, b) for a, b in zip(out, starts))


def test_a_minimum_of_the_wrong_shape_is_never_seeded():
    starts, elems = _formaldehyde_starts()
    out, info, _ = _run_helper(starts, elems, _reached(np.zeros((2, 3)), from_start=2))
    assert "seeded_start" not in info
    assert all(np.array_equal(a, b) for a, b in zip(out, starts))


def test_a_c1_start_is_never_seeded():
    """Nothing holds a C1 start to a saddle's symmetry: its fits are left alone."""
    starts, elems = _formaldehyde_starts()
    c1 = [s + np.random.default_rng(3).normal(0.0, 0.2, size=s.shape) for s in starts]
    assert detect_symmetry(elems, c1[0])[0] == "C1", "premise"
    # start 1 reached a minimum elsewhere: in C1 nothing held it, so it is not replaced
    out, info, _ = _run_helper(c1, elems, _reached(_off_plane(starts)))
    assert info == {"applied": False, "reason": "the point group is C1"}
    assert all(np.array_equal(a, b) for a, b in zip(out, c1))


def test_a_minimum_in_start_1s_group_is_imposed_not_seeded():
    starts, elems = _formaldehyde_starts()
    out, info, _ = _run_helper(starts, elems, _reached(starts[0]))
    assert info["applied"] is True and "seeded_start" not in info
    assert np.array_equal(out[0], starts[0])


def test_a_minimum_off_its_group_by_optimiser_noise_still_counts():
    """Optimised minima sit slightly off their group (the cached B3LYP ketene
    minimum 0.015 A off C2v): the group is read at the engine's detection
    tolerance, not exactly."""
    starts, elems = _formaldehyde_starts()
    noisy = starts[0] + np.random.default_rng(5).normal(0.0, 0.012, size=starts[0].shape)
    assert detect_symmetry(elems, noisy)[0] == "C2v", "premise"  # 0.018 A off C2v
    _, info, _ = _run_helper(starts, elems, _reached(noisy))
    assert info["applied"] and info["point_group"] == "C2v"


def test_a_saddle_at_a_separate_correction_level_keeps_the_nudged_starts():
    starts, elems = _formaldehyde_starts()
    out, info, _ = _run_helper(starts, elems, _reached(starts[0], min_is_saddle=True))
    assert info["applied"] is False and "is a saddle" in info["reason"]
    assert all(np.array_equal(a, b) for a, b in zip(out, starts))


def test_an_unrecorded_minimum_keeps_the_nudged_starts():
    starts, elems = _formaldehyde_starts()
    out, info, _ = _run_helper(starts, elems, {"from_start": 1})
    assert info["applied"] is False and "not recorded" in info["reason"]
    assert all(np.array_equal(a, b) for a, b in zip(out, starts))


def test_with_no_probe_the_nudged_starts_are_kept():
    """Corrections not built from Hessians: nothing says start 1 is a minimum."""
    starts, elems = _formaldehyde_starts()
    out, info, _ = _run_helper(starts, elems, {})
    assert info["applied"] is False and "no start was confirmed a minimum" in info["reason"]
    assert all(np.array_equal(a, b) for a, b in zip(out, starts))


def test_a_table_built_by_the_caller_leaves_the_starts_to_the_caller():
    """quantize uncertainty builds the table, and the starts, before it calls
    run_multistart; run_multistart then takes the starts as given."""
    starts, elems = _formaldehyde_starts()
    out, info, _ = _run_helper(starts, elems, {}, held_correction_table=object())
    assert info is None
    assert all(np.array_equal(a, b) for a, b in zip(out, starts))


@pytest.mark.parametrize("setting", [None, "object"])
def test_no_symmetry_or_a_symmetry_object_leaves_the_starts_alone(setting):
    starts, elems = _formaldehyde_starts()
    if setting == "object":
        from backend.symmetry import create_symmetry
        setting = create_symmetry("auto", elems, starts[0])
    out, info, _ = _run_helper(starts, elems, _reached(starts[0]), symmetry=setting)
    assert all(np.array_equal(a, b) for a, b in zip(out, starts))
    assert info is None if setting is None else info["applied"] is False


def _water_cfg(**over):
    cfg = copy.deepcopy(yaml.safe_load(CONFIG.read_text()))
    cfg.update(over)
    return cfg


def _run(cfg, tmp_path, monkeypatch, config_path=CONFIG):
    """quantize run on the analytic water surface, in process, recording the
    coordinates every start was fitted from."""
    import backend.multistart as ms
    import runner.run_generic as rg
    from runner.usability import prepare_run_directory, validate_config
    real_ms, real_one = rg.run_multistart, ms._run_one_start
    fitted = []

    def one(payload):
        fitted.append(np.asarray(payload["coords"], dtype=float).copy())
        return real_one(payload)
    monkeypatch.setattr(ms, "_run_one_start", one)
    monkeypatch.setattr(rg, "run_multistart", lambda *a, **k: real_ms(*a, **{**k, "max_workers": 1}))
    cfg["output"] = {"root": str(tmp_path / "runs"), "artifacts": False}
    validate_config(cfg)
    prepare_run_directory(cfg, config_path)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        summary = rg.main(cfg, refresh_hessian=True)
    return summary, fitted, out.getvalue()


def _nudged(cfg):
    x = np.asarray(cfg["geometry"]["coords_angstrom"], dtype=float)
    return _default_starts(x, int(cfg.get("rng_seed", 42)))


@pytest.mark.parametrize("setting", ["auto", "C2v"])
def test_the_run_fits_every_start_in_the_group_and_says_so(setting, tmp_path, monkeypatch):
    cfg = _water_cfg(symmetry=setting)
    summary, fitted, printed = _run(cfg, tmp_path, monkeypatch)
    elems = list(cfg["elements"])
    assert len(fitted) == 3
    assert [detect_symmetry(elems, s)[0] for s in fitted] == ["C2v"] * 3
    assert summary["start_symmetry"]["applied"] and summary["start_symmetry"]["point_group"] == "C2v"
    assert "every start in C2v" in printed


def test_the_run_keeps_the_nudged_starts_when_start_1_is_a_saddle(tmp_path, monkeypatch):
    """The probe stops on a saddle from start 1 (as planar NH3 does at
    HF/STO-3G) and reaches the minimum from start 2: the starts are fitted as
    nudged, so a start that lost start 1's group can leave it."""
    real = MolecularOptimizer._stationary_point_is_saddle
    seen = []

    def first_is_saddle(self, geom, hess):
        seen.append(1)
        return True if len(seen) == 1 else real(self, geom, hess)
    monkeypatch.setattr(MolecularOptimizer, "_stationary_point_is_saddle", first_is_saddle)
    cfg = _water_cfg()
    summary, fitted, printed = _run(cfg, tmp_path, monkeypatch)
    assert "trying start 2" in printed
    info = summary["start_symmetry"]
    assert info["applied"] is False and "start 1 reached no minimum (start 2 did)" in info["reason"]
    assert len(fitted) == 3
    assert all(np.array_equal(a, b) for a, b in zip(fitted, _nudged(cfg)))


def test_the_run_without_symmetry_keeps_the_nudged_starts(tmp_path, monkeypatch):
    """symmetry: null means no group is imposed, so the starts are the nudged
    copies exactly as before."""
    cfg = _water_cfg(symmetry=None)
    summary, fitted, printed = _run(cfg, tmp_path, monkeypatch)
    assert summary["start_symmetry"] is None
    assert "every start in" not in printed
    assert all(np.array_equal(a, b) for a, b in zip(fitted, _nudged(cfg)))


def test_quantize_run_builds_the_nudged_starts_unchanged():
    """The starts leave build_run_inputs as nudged; the group is imposed in
    run_multistart, after the probe."""
    from runner.run_generic import translate_config
    cfg = _water_cfg(symmetry="auto")
    with contextlib.redirect_stdout(io.StringIO()):
        inputs = translate_config(cfg)
    assert "start_symmetry" not in inputs
    assert all(np.array_equal(a, b) for a, b in zip(inputs["starts"], _nudged(cfg)))


# A real saddle: NH3 at HF/STO-3G. Planar NH3 is the inversion saddle (D3h);
# the minimum is pyramidal (C3v).
_NH3_PLANAR = [[0.0, 0.0, 0.0], [1.01, 0.0, 0.0], [-0.505, 0.874686, 0.0], [-0.505, -0.874686, 0.0]]


def _pyramid_height(x):
    """Distance of N from the plane of the three H (A)."""
    x = np.asarray(x, dtype=float)
    n = np.cross(x[2] - x[1], x[3] - x[1])
    return abs(float((x[0] - x[1]) @ (n / np.linalg.norm(n))))


def _nh3_cfg(dz=0.0, **quantum):
    xyz = [list(r) for r in _NH3_PLANAR]
    for r in xyz[1:]:
        r[2] -= dz
    return {
        "name": "nh3_start_symmetry", "coordinate_mode": "internal",
        "elements": ["N", "H", "H", "H"],
        "geometry": {"method": "coords", "coords_angstrom": xyz},
        "symmetry": "auto",
        "isotopologues": [{
            "name": "14NH3", "masses": [14.00307400443, 1.00782503207, 1.00782503207, 1.00782503207],
            "components": ["B", "C"], "obs_b0_mhz": [298117.0, 186726.0],
            "alpha_mhz": [0.0, 0.0], "sigma_mhz": [0.20, 0.20]}],
        "quantum": {"backend": "pyscf_hf", "method": "hf", "basis": "sto-3g", **quantum},
        "rovibrational_corrections": {
            "mode": "user_only", "harmonic_from_hessian": True, "harmonic_sigma_fraction": 0.02,
            "anharmonic_from_hessian": False, "nonconvergent_policy": "warn"},
        "preset": "BALANCED", "rng_seed": 17,
    }


def _probe(cfg, tmp_path):
    """The held corrections' probe and the start-symmetry step, as a run does them."""
    from backend.multistart import _shared_held_corrections
    from runner.run_generic import build_run_inputs
    with contextlib.redirect_stdout(io.StringIO()):
        inputs = build_run_inputs(cfg, verbose=False)
    kw = {**inputs["optimizer_kwargs"], "base_workdir": str(tmp_path), "job_name": "nh3"}
    capture = {}
    with contextlib.redirect_stdout(io.StringIO()) as out:
        kw = _shared_held_corrections(inputs["starts"], inputs["elems"], inputs["isotopologues"],
                                      kw, capture=capture)
        got, info = _shared_start_symmetry(inputs["starts"], inputs["elems"], kw, capture)
    return inputs, capture, got, info, out.getvalue()


def test_a_run_from_the_planar_nh3_saddle_keeps_its_way_off(tmp_path, monkeypatch):
    """Start 1 is the D3h saddle: the probe reaches the minimum only from a
    nudged start, and the starts are not held to D3h. Each nudged start reads
    its own group at the 0.05 A detection tolerance, here Cs and C3h, both
    holding the molecular plane, so the start whose descent reached the
    pyramid is fitted from the pyramid (B4(a), T-194)."""
    pytest.importorskip("pyscf")
    cfg = _nh3_cfg()
    path = tmp_path / "nh3.yaml"
    path.write_text(yaml.safe_dump(cfg))
    summary, fitted, printed = _run(cfg, tmp_path, monkeypatch, config_path=path)
    assert "no minimum reached from start 1" in printed
    info = summary["start_symmetry"]
    assert info["applied"] is False and "start 1 reached no minimum" in info["reason"]
    # start 2, whose descent reached the pyramid, is fitted from there (B4(a), T-194);
    # the others as built. Before, each nudged start read a group holding the
    # molecular plane (Cs, C3h) and every start ended planar.
    nudged = _nudged(cfg)
    assert info["seeded_start"] == 2
    assert np.array_equal(fitted[0], nudged[0]) and np.array_equal(fitted[2], nudged[2])
    assert detect_symmetry(cfg["elements"], fitted[1])[0] == "C3v"
    assert {detect_symmetry(cfg["elements"], x)[0] for x in fitted[1:]} != {"D3h"}
    best = np.asarray(summary["best"]["coords"], dtype=float)
    assert detect_symmetry(cfg["elements"], best)[0] == "C3v" and _pyramid_height(best) > 0.3


def test_a_start_near_the_nh3_saddle_keeps_the_nudged_starts(tmp_path):
    """0.02 A off planar still reads D3h, and the probe descends from it to
    the pyramid: start 1's group is not the minimum's."""
    pytest.importorskip("pyscf")
    inputs, capture, got, info, printed = _probe(_nh3_cfg(dz=0.02), tmp_path)
    assert detect_symmetry(inputs["elems"], inputs["starts"][0])[0] == "D3h", "premise"
    assert capture["from_start"] == 1 and not capture["min_is_saddle"]
    assert info["applied"] is False and "off its point group D3h" in info["reason"]
    assert all(np.array_equal(a, b) for a, b in zip(got[1:], inputs["starts"][1:]))
    assert info["seeded_start"] == 1 and np.array_equal(got[0], capture["min_coords"])
    assert detect_symmetry(inputs["elems"], got[0])[0] == "C3v"


def test_the_planar_nh3_saddle_at_a_separate_correction_level_is_caught(tmp_path):
    """At a separate correction level the probe stops on the planar saddle
    from start 1. Before B4(c) it built the held corrections there and the run
    stayed planar; now the saddle is the fallback and start 2 is tried, which
    reaches the pyramid, and start 2 is fitted from it (T-196)."""
    pytest.importorskip("pyscf")
    cfg = _nh3_cfg()
    cfg["rovibrational_corrections"].update({"correction_method": "hf", "correction_basis": "6-31g"})
    inputs, capture, got, info, printed = _probe(cfg, tmp_path)
    assert "from start 1 for the held corrections is a saddle; trying start 2" in printed
    assert capture["from_start"] == 2 and not capture["min_is_saddle"]
    assert detect_symmetry(inputs["elems"], capture["min_coords"])[0] == "C3v"
    assert info["applied"] is False and info["seeded_start"] == 2
    assert np.array_equal(got[1], capture["min_coords"])
    assert np.array_equal(got[0], inputs["starts"][0]) and np.array_equal(got[2], inputs["starts"][2])


def test_a_run_from_the_planar_nh3_saddle_at_a_separate_correction_level_reaches_the_pyramid(
        tmp_path, monkeypatch):
    pytest.importorskip("pyscf")
    cfg = _nh3_cfg()
    cfg["rovibrational_corrections"].update({"correction_method": "hf", "correction_basis": "6-31g"})
    path = tmp_path / "nh3.yaml"
    path.write_text(yaml.safe_dump(cfg))
    summary, _, _ = _run(cfg, tmp_path, monkeypatch, config_path=path)
    best = np.asarray(summary["best"]["coords"], dtype=float)
    assert detect_symmetry(cfg["elements"], best)[0] == "C3v" and _pyramid_height(best) > 0.3


def test_a_single_fit_from_the_planar_nh3_saddle_starts_at_the_probes_minimum(tmp_path, monkeypatch):
    """quantize uncertainty with multistart=False fitted start 1, the planar
    saddle, though the probe found the minimum from start 2 (B4(g), T-197)."""
    pytest.importorskip("pyscf")
    from runner.run_from_config import build_optimizer_from_config
    from runner.usability import prepare_run_directory, validate_config
    monkeypatch.chdir(tmp_path)
    cfg = _nh3_cfg()
    cfg["rovibrational_corrections"].update({"correction_method": "hf", "correction_basis": "6-31g"})
    cfg["output"] = {"root": str(tmp_path / "runs"), "artifacts": False}
    path = tmp_path / "nh3.yaml"
    path.write_text(yaml.safe_dump(cfg))
    validate_config(cfg)
    prepare_run_directory(cfg, path)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        opt = build_optimizer_from_config(cfg, multistart=False, verbose=True, refresh_hessian=False)
        x0 = np.asarray(opt.coords, dtype=float).copy()
        opt.run()
    assert "seeding from the minimum reached from start 2" in out.getvalue()
    assert detect_symmetry(cfg["elements"], x0)[0] == "C3v" and _pyramid_height(x0) > 0.1
    assert detect_symmetry(cfg["elements"], opt.coords)[0] == "C3v" and _pyramid_height(opt.coords) > 0.3


class _FakeProbe:
    """Stands in for MolecularOptimizer in _shared_held_corrections: start k
    reaches what ``plan[k]`` says ("min", "saddle" or None for nothing)."""
    plan, built = [], []

    def __init__(self, coords, **_):
        self.k = len(_FakeProbe.built)
        _FakeProbe.built.append(np.asarray(coords, dtype=float))
        self._corr_backend = object()
        self._corr_at_fit_level = False
        self._corr_min_hessian_bohr = None

    def _correction_level_table(self):
        what = _FakeProbe.plan[self.k]
        if what == "raise":
            raise RuntimeError("SCF not converged")
        if what is None:
            return None
        self._corr_min_is_saddle = what == "saddle"
        self._corr_table = (_FakeProbe.built[self.k] + 0.1 * (self.k + 1), f"table {self.k + 1}")
        return self._corr_table


def _held_with(plan, monkeypatch):
    import backend.multistart as MS
    _FakeProbe.plan, _FakeProbe.built = list(plan), []
    monkeypatch.setattr(MS, "MolecularOptimizer", _FakeProbe)
    starts = [np.full((2, 3), float(i)) for i in range(len(plan))]
    capture = {}
    with contextlib.redirect_stdout(io.StringIO()) as out:
        kw = MS._shared_held_corrections(starts, ["O", "O"], [], {"harmonic_from_hessian": True,
                                                              "base_workdir": "unused-probe-dir"},
                                         capture=capture)
    return kw, capture, out.getvalue()


@pytest.fixture
def _in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.mark.usefixtures("_in_tmp")
@pytest.mark.parametrize("plan, table, from_start, saddle", [
    (["min", "min", "min"], "table 1", 1, False),          # the ordinary run: start 1, nothing else probed
    (["saddle", "min", "min"], "table 2", 2, False),       # a saddle is passed over
    ([None, "saddle", "min"], "table 3", 3, False),
    (["saddle", "saddle", "saddle"], "table 1", 1, True),  # no minimum anywhere: the first saddle
    ([None, "saddle", None], "table 2", 2, True),
])
def test_the_probe_prefers_a_minimum_to_a_saddle(plan, table, from_start, saddle, monkeypatch):
    kw, capture, printed = _held_with(plan, monkeypatch)
    assert kw["held_correction_table"][1] == table
    assert capture["from_start"] == from_start and capture["min_is_saddle"] is saddle
    assert np.array_equal(capture["min_coords"], kw["held_correction_table"][0])
    stop = next((i for i, w in enumerate(plan) if w == "min"), len(plan) - 1)
    assert len(_FakeProbe.built) == stop + 1               # no start probed past the first minimum
    assert printed.count("is a saddle; trying start") == sum(w == "saddle" for w in plan[:stop])


@pytest.mark.usefixtures("_in_tmp")
def test_a_failed_probe_after_a_saddle_keeps_the_saddle(monkeypatch):
    kw, capture, printed = _held_with(["saddle", "raise", "min"], monkeypatch)
    assert kw["held_correction_table"][1] == "table 1"
    assert capture["from_start"] == 1 and capture["min_is_saddle"] is True
    assert "probe from start 2 failed (RuntimeError: SCF not converged); keeping the saddle" in printed


@pytest.mark.usefixtures("_in_tmp")
def test_a_failed_probe_with_no_saddle_behind_it_still_raises(monkeypatch):
    with pytest.raises(RuntimeError, match="SCF not converged"):
        _held_with(["raise", "min"], monkeypatch)


@pytest.mark.usefixtures("_in_tmp")
def test_no_stationary_point_anywhere_builds_no_table(monkeypatch):
    kw, capture, _ = _held_with([None, None], monkeypatch)
    assert "held_correction_table" not in kw and kw["corrections_at_theory_minimum"] is False
    assert capture == {}


def test_a_start_at_the_nh3_minimum_takes_its_group(tmp_path):
    """The control: from the pyramid itself the group (C3v) is imposed."""
    pytest.importorskip("pyscf")
    _, capture, _, _, _ = _probe(_nh3_cfg(dz=0.02), tmp_path / "a")
    cfg = _nh3_cfg()
    cfg["geometry"]["coords_angstrom"] = np.asarray(capture["min_coords"]).tolist()
    inputs, capture2, got, info, _ = _probe(cfg, tmp_path / "b")
    assert capture2["from_start"] == 1
    assert info["applied"] and info["point_group"] == "C3v"
    assert [detect_symmetry(inputs["elems"], s)[0] for s in got] == ["C3v"] * 3
