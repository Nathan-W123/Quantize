"""A linear start for a bent molecule, fitted with the Hessian-built (held) corrections (B4(b), T-191)
and under symmetry auto (B4(d), T-192).

At a linear geometry A is infinite, so the sanitizer drops it from the fit's
copy of the isotopologue (B and C kept). Rebuilding the held corrections then
wrote the raw isotopologue's three corrected constants over that copy, and the
next residual put three targets against two computed constants: water started
at 180 degrees stopped with "operands could not be broadcast together with
shapes (3,) (2,)" (B4(b), N78). The rebuilt vectors now follow the fit's own
components.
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
for p in (_ROOT, _ROOT / ".github"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
from backend.quantize import MolecularOptimizer  # noqa: E402

CONFIG = _ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml"
LINEAR = [[0.0, 0.0, 0.0], [0.0, 0.97, 0.0], [0.0, -0.97, 0.0]]


# --- the alignment itself -------------------------------------------------------------

def _iso(idx, n=None):
    n = len(idx) if n is None else n
    return {"name": "w", "obs_constants": np.arange(10.0, 10.0 + n), "component_indices": list(idx)}


def test_a_trimmed_copy_takes_only_its_own_components():
    assert MolecularOptimizer._component_positions(_iso([0, 1, 2]), _iso([1, 2])) == [1, 2]


def test_the_copys_order_is_kept():
    assert MolecularOptimizer._component_positions(_iso([0, 1, 2]), _iso([2, 0])) == [2, 0]


def test_an_untrimmed_copy_is_the_identity():
    assert MolecularOptimizer._component_positions(_iso([0, 1, 2]), _iso([0, 1, 2])) == [0, 1, 2]


def test_a_rebuild_with_a_subset_of_components_maps_by_component_not_position():
    # the rebuild observes B and C only (positions 0, 1); the copy holds C alone
    assert MolecularOptimizer._component_positions(_iso([1, 2]), _iso([2])) == [1]


def test_missing_component_indices_mean_every_constant_in_order():
    new = {"name": "w", "obs_constants": np.zeros(3)}
    assert MolecularOptimizer._component_positions(new, {"name": "w"}) == [0, 1, 2]


def test_a_component_the_rebuild_lacks_is_refused():
    with pytest.raises(ValueError, match="do not cover"):
        MolecularOptimizer._component_positions(_iso([1, 2]), _iso([0, 1]))


def test_a_rebuild_whose_indices_disagree_with_its_constants_is_refused():
    with pytest.raises(ValueError, match="3 corrected constants for 2 component indices"):
        MolecularOptimizer._component_positions(_iso([0, 1], n=3), _iso([0, 1]))


# --- through quantize run on the analytic water surface -------------------------------

def _run(tmp_path, monkeypatch, coords, symmetry, preset=None):
    import runner.run_generic as rg
    from runner.usability import prepare_run_directory, validate_config
    cfg = copy.deepcopy(yaml.safe_load(CONFIG.read_text()))
    cfg["rovibrational_corrections"]["harmonic_from_hessian"] = True
    cfg["rovibrational_corrections"]["anharmonic_from_hessian"] = True
    cfg["symmetry"] = symmetry
    if preset is not None:
        cfg["preset"] = preset
    if coords is not None:
        cfg["geometry"]["coords_angstrom"] = coords
    real_ms = rg.run_multistart
    monkeypatch.setattr(rg, "run_multistart", lambda *a, **k: real_ms(*a, **{**k, "max_workers": 1}))
    cfg["output"] = {"root": str(tmp_path / "runs"), "artifacts": False}
    validate_config(cfg)
    prepare_run_directory(cfg, CONFIG)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        summary = rg.main(cfg, refresh_hessian=True)
    return summary, out.getvalue()


def _geometry(summary):
    x = np.asarray(summary["best"]["coords"], dtype=float)
    v1, v2 = x[1] - x[0], x[2] - x[0]
    r = sorted([float(np.linalg.norm(v1)), float(np.linalg.norm(v2))])
    ang = float(np.degrees(np.arccos(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)))))
    return r, ang


@pytest.fixture(scope="module")
def bent_answer(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    try:
        summary, _ = _run(tmp_path_factory.mktemp("bent"), mp, None, None)
    finally:
        mp.undo()
    return _geometry(summary)


def test_a_linear_start_without_symmetry_fits_to_the_bent_answer(tmp_path, monkeypatch, bent_answer):
    summary, printed = _run(tmp_path, monkeypatch, LINEAR, None)
    assert "dropped unstable components A" in printed   # the trimmed path is the one exercised
    assert "Rovibrational corrections (harmonic from Hessian)" in printed   # and the rebuild ran on it
    (r1, r2), ang = _geometry(summary)
    (b1, b2), bang = bent_answer
    assert abs(r1 - b1) < 2e-3 and abs(r2 - b2) < 2e-3
    assert abs(ang - bang) < 0.5


_REBUILT_KEYS = ("obs_constants", "alpha_constants", "sigma_constants",
                 "sigma_measurement_constants", "sigma_systematic_constants",
                 "vibrational_correction_rows", "vibrational_correction_mhz")


def test_every_rebuilt_vector_follows_the_fits_components(tmp_path, monkeypatch):
    """After each rebuild, every vector the rebuild writes is as long as the
    fit's component list and holds the rebuild's values at those components.
    A 3-long sigma split or correction-row vector beside two components is not
    an error downstream (its readers drop a vector of the wrong size), so only
    a check here sees it (T-191 verifier)."""
    from backend.spectral.rovib_corrections import apply_corrections_to_isotopologues
    real = MolecularOptimizer._apply_harmonic_alpha_corrections
    problems, trimmed_keys = [], set()

    def checked(self):
        out = real(self)
        if self._corrected_targets is None:
            return out
        rebuilt = {str(i.get("name", "iso")): i for i in
                   apply_corrections_to_isotopologues(self._raw_isotopologues, self._corrected_targets)}
        for iso in self.spectral.isotopologues:
            idx = [int(c) for c in iso["component_indices"]]
            new = rebuilt[str(iso.get("name", "iso"))]
            n_new = np.asarray(new["obs_constants"]).size
            new_idx = [int(c) for c in new.get("component_indices", range(n_new))]
            for key in _REBUILT_KEYS:
                if key not in iso:
                    continue
                have = np.asarray(iso[key])
                if have.shape != (len(idx),):
                    problems.append((key, have.shape, idx))
                    continue
                if key in new and np.asarray(new[key]).size == n_new:
                    want = np.asarray(new[key])[[new_idx.index(c) for c in idx]]
                    if not np.array_equal(have, want.astype(have.dtype)):
                        problems.append((key, have.tolist(), want.tolist()))
                if len(idx) < n_new:
                    trimmed_keys.add(key)
        return out

    monkeypatch.setattr(MolecularOptimizer, "_apply_harmonic_alpha_corrections", checked)
    _run(tmp_path, monkeypatch, LINEAR, None)
    assert not problems, problems
    assert trimmed_keys == set(_REBUILT_KEYS)   # every key was checked on a trimmed copy


def test_a_linear_start_with_auto_symmetry_fits_to_the_bent_answer(tmp_path, monkeypatch, bent_answer):
    """B4(d): each nudged start (176 deg) read as Cinf_v within the detection
    tolerance; imposing it fixed the bend and every step overshot the trust
    radius, so the run ended near-linear. Water observes A, so no linear group
    is imposed and the starts bend to the answer."""
    summary, printed = _run(tmp_path, monkeypatch, LINEAR, "auto")
    assert "the molecule is not linear: no point group imposed" in printed
    (r1, r2), ang = _geometry(summary)
    (b1, b2), bang = bent_answer
    assert abs(r1 - b1) < 2e-3 and abs(r2 - b2) < 2e-3
    assert abs(ang - bang) < 0.5


# --- an exactly linear start on an axis (B4(h), T-212) --------------------------------

def _sanitized(coords):
    from backend.spectral.spectral import sanitize_isotopologues
    iso = {"name": "w", "masses": [15.99491461956, 1.00782503207, 1.00782503207],
           "obs_constants": [835840.29, 435351.72, 278138.70],
           "component_indices": [0, 1, 2], "sigma_constants": [1.0] * 3}
    cleaned, _notes = sanitize_isotopologues([iso], np.asarray(coords, dtype=float))
    return cleaned[0]["component_indices"]


def test_a_linear_start_on_an_axis_drops_a_like_any_other_linear_start():
    # On the y axis A's row is zero by symmetry and A was kept against a
    # computed 0; 1e-9 A off the line it was dropped.
    off = [[0.0, 0.0, 1e-9], [0.0, 0.97, 0.0], [0.0, -0.97, 0.0]]
    assert list(_sanitized(off)) == [1, 2]                                  # premise
    assert list(_sanitized(LINEAR)) == [1, 2]
    assert list(_sanitized(_water(104.5))) == [0, 1, 2]


def test_a_one_start_run_from_an_exact_linear_start_bends(tmp_path, monkeypatch):
    # FAST_DEBUG fits one start: from LINEAR it stayed at 180 degrees
    # (A held at a computed 0, rms 4.9e5).
    bent, _ = _run(tmp_path / "bent", monkeypatch, None, None, preset="FAST_DEBUG")
    summary, printed = _run(tmp_path / "lin", monkeypatch, LINEAR, None, preset="FAST_DEBUG")
    assert "n_starts     : 1" in printed                                    # premise
    assert "dropped unstable components A" in printed
    (r1, r2), ang = _geometry(summary)
    (b1, b2), bang = _geometry(bent)
    assert abs(r1 - b1) < 2e-3 and abs(r2 - b2) < 2e-3
    assert abs(ang - bang) < 0.5


# --- a linear start with a stated C2v (B4(e) leftover, T-214) -------------------------

# One of BALANCED's jittered starts from LINEAR (seed 17): 176 degrees, bonds
# 0.914 and 0.996 A. The apex-to-base vector is mostly along the line here.
JITTERED = [[0.0, 0.0, 0.0], [-3.78073e-02, 9.13161e-01, 5.59149e-04],
            [-2.43170e-02, -9.96165e-01, -6.65909e-03]]


def _groups(sym):
    return sorted(sorted(int(i) for i in g) for g in sym._equiv)


def test_a_near_linear_start_with_a_stated_c2v_gets_its_bend_axis():
    import backend.symmetry as SY
    z = SY._topological_axis(["O", "H", "H"], np.asarray(JITTERED) - np.mean(JITTERED, axis=0))
    line = np.asarray(JITTERED[1]) - np.asarray(JITTERED[2])
    assert abs(z @ line) / np.linalg.norm(line) > 0.5                       # premise: along the line
    sym = SY.create_symmetry("C2v", ["O", "H", "H"], np.asarray(JITTERED))
    assert _groups(sym) == [[0], [1, 2]]                                    # the two H exchanged


def test_an_exact_linear_start_with_a_stated_c2v_has_its_axis_across_the_line():
    # Along the line every atom sits on the axis and is its own image, so
    # the projection kept the molecule straight.
    import backend.symmetry as SY
    sym = SY.create_symmetry("C2v", ["O", "H", "H"], np.asarray(LINEAR))
    assert _groups(sym) == [[0], [1, 2]]
    bent = SY.create_symmetry("C2v", ["O", "H", "H"], _water(104.5))
    assert _groups(bent) == [[0], [1, 2]]
    assert SY._across_the_line(_water(104.5), "C2v") is None                # bent: the usual axis
    assert SY._across_the_line(_water(179.9), "C2v") is None                # near-linear: the usual axis
    assert SY._across_the_line(np.asarray(LINEAR), "C2h") is None           # planar groups: as before


def test_a_linear_molecule_whose_group_exchanges_nothing_across_the_line_is_as_before():
    # Across the line nothing maps (HCN stated C2v, linear water stated C3v):
    # the usual axis, along the line, as before (verifier, T-214).
    import backend.symmetry as SY
    hcn = np.array([[0.0, 0.0, -1.066], [0.0, 0.0, 0.0], [0.0, 0.0, 1.156]])
    assert _groups(SY.create_symmetry("C2v", ["H", "C", "N"], hcn)) == [[0], [1], [2]]
    assert _groups(SY.create_symmetry("C3v", ["O", "H", "H"], np.asarray(LINEAR))) == [[0], [1], [2]]


@pytest.mark.parametrize("deg,d", [(104.5, 0.2), (104.5, 0.24), (150.0, 0.1), (150.0, 0.2),
                                   (155.0, 0.1)])
def test_a_bent_start_the_group_does_not_fit_is_still_refused(deg, d):
    # The retry is for near-linear starts (about 157 deg and up): these were
    # refused before T-214 and are not projected onto C2v.
    import backend.symmetry as SY
    # Since T-224 the refusal says why (StatedGroupPlacementError, a
    # ValueError); the permutation failure is its cause.
    with pytest.raises(SY.StatedGroupPlacementError) as info:
        SY.create_symmetry("C2v", ["O", "H", "H"], _water(deg, r1=0.958 - d, r2=0.958 + d))
    assert str(info.value.__cause__).startswith("Atom permutation detection failed")


# A jittered start (seed 53 of the sweep below): 179.5 deg, bonds 0.961 and
# 0.908 A. The usual axis is close enough to the line that C2 maps every atom
# onto itself, and the projection held it straight (B4(o), T-215).
HELD = [[0.00314, -0.024196, 0.026759], [-0.027857, 0.93593, 0.015404],
        [0.039572, -0.931725, 0.040668]]


def test_a_near_linear_start_held_on_the_axis_gets_its_bend_axis():
    import backend.symmetry as SY
    x = np.asarray(HELD)
    assert _angle(x) > 179.0                                                # premise
    sym = SY.create_symmetry("C2v", ["O", "H", "H"], x)
    assert _groups(sym) == [[0], [1, 2]]
    assert _angle(sym.symmetrize(x)) < 179.9                                # the bend kept


@pytest.mark.parametrize("which", ["seed 11821", "157 deg"])
def test_the_near_linear_edge_is_fitted(which):
    # The tail of a run's own jitter (1 in 20000 at 0.03 A, 158.5 deg):
    # spread ratio 0.012.
    import backend.symmetry as SY
    x = (np.asarray(LINEAR) + np.random.default_rng(11821).normal(0, 0.03, size=(3, 3))
         if which == "seed 11821" else _water(157.0, r1=0.858, r2=1.058))
    assert _groups(SY.create_symmetry("C2v", ["O", "H", "H"], x)) == [[0], [1, 2]]


def test_a_start_the_usual_axis_fits_does_not_try_the_bend_axis(monkeypatch):
    # Seed 1 of the sweep: fitted and not held by the usual axis, so its
    # projection is the one it had before T-214.
    import backend.symmetry as SY
    calls = []
    real = SY._bend_axis
    monkeypatch.setattr(SY, "_bend_axis", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    x = np.asarray(LINEAR) + np.random.default_rng(1).normal(0, 0.03, size=(3, 3))
    assert _groups(SY.create_symmetry("C2v", ["O", "H", "H"], x)) == [[0], [1, 2]]
    assert calls == []


@pytest.mark.parametrize("seed", [15, 18, 53])
def test_a_jittered_linear_start_under_a_group_that_fits_no_bend_is_as_before(seed):
    # Under C3v nothing is exchanged across the line: the bend frame fails,
    # is caught, and the usual (held) frame is kept.
    import backend.symmetry as SY
    x = np.asarray(LINEAR) + np.random.default_rng(seed).normal(0, 0.03, size=(3, 3))
    assert _groups(SY.create_symmetry("C3v", ["O", "H", "H"], x)) == [[0], [1], [2]]


def test_a_near_linear_molecule_with_no_apex_pairs_its_ends():
    # HCCH (two of each element) has no apex to take the bend from; the
    # second spread instead. Held straight before T-215; HCN, whose ends the
    # group cannot exchange, as before.
    import backend.symmetry as SY
    base = np.array([[0.0, 0.0, -1.66], [0.0, 0.0, -0.6], [0.0, 0.0, 0.6], [0.0, 0.0, 1.66]])
    for seed in range(50):
        x = base + np.random.default_rng(seed).normal(0, 0.03, size=(4, 3))
        for pg in ("C2v", "C2"):
            assert _groups(SY.create_symmetry(pg, ["H", "C", "C", "H"], x)) == [[0, 3], [1, 2]], (seed, pg)
    hcn = np.array([[0.01, 0.0, -1.066], [0.0, 0.003, 0.0], [0.0, 0.0, 1.156]])
    assert _groups(SY.create_symmetry("C2v", ["H", "C", "N"], hcn)) == [[0], [1], [2]]


def test_a_near_linear_molecule_with_no_apex_keeps_its_own_bend():
    # Cis-bent HCCH, both H 0.1 A to one side, in a plane: the bend is the
    # second spread. About the plane's normal (the smallest) the C2 maps each
    # H onto the other's mirror image and averages the bend away.
    import backend.symmetry as SY
    x = np.array([[-1.66, 0.1, 0.0], [-0.6, 0.0, 0.0], [0.6, 0.0, 0.0], [1.66, 0.1, 0.0]])
    sym = SY.create_symmetry("C2v", ["H", "C", "C", "H"], x)
    assert _groups(sym) == [[0, 3], [1, 2]]
    y = sym.symmetrize(x)
    assert abs((y[0] - y[1])[1] - 0.1) < 0.01 and abs((y[3] - y[2])[1] - 0.1) < 0.01


def test_every_jittered_start_from_a_linear_one_keeps_its_bend_under_c2v():
    # As a run's starts are made (LINEAR + N(0, 0.03 A)): 164-180 deg, bonds
    # up to 0.12 A apart. Before T-214 1384 of 2000 raised; after it 446
    # still raised (a gate on the apex-to-base direction) and 71 were held
    # straight.
    import backend.symmetry as SY
    for seed in range(300):
        x = np.asarray(LINEAR) + np.random.default_rng(seed).normal(0, 0.03, size=(3, 3))
        sym = SY.create_symmetry("C2v", ["O", "H", "H"], x)
        assert _groups(sym) == [[0], [1, 2]], seed
        assert _angle(sym.symmetrize(x)) < 179.999, seed
        assert abs(_angle(sym.symmetrize(x)) - _angle(x)) < 1.0, seed        # the start's own bend


def test_a_mirror_that_fixes_every_atom_is_not_an_axis():
    # A planar molecule's own plane fixes every atom; only a rotation that
    # does puts them all on a line.
    import backend.symmetry as SY
    ops = SY._GROUP_OPS["C2v"]
    x, _ = SY._orient_to_standard(["O", "H", "H"], _water(104.5), "C2v")
    perms = SY._find_permutations(ops, x, ["O", "H", "H"], 0.5)
    assert any(list(p) == [0, 1, 2] for R, p in zip(ops, perms)
               if np.linalg.det(R) < 0)                                     # premise
    assert not SY._on_a_rotation_axis(ops, perms)
    held, _ = SY._orient_to_standard(["O", "H", "H"], np.asarray(HELD), "C2v")
    assert SY._on_a_rotation_axis(ops, SY._find_permutations(ops, held, ["O", "H", "H"], 0.5))


def test_a_one_start_run_from_a_start_held_on_the_axis_bends(tmp_path, monkeypatch, bent_answer):
    summary, _ = _run(tmp_path, monkeypatch, HELD, "C2v", preset="FAST_DEBUG")
    assert [list(i["component_indices"]) for i in
            summary["best"]["spectral_isotopologues_snapshot"]] == [[0, 1, 2]]
    (r1, r2), ang = _geometry(summary)
    (b1, b2), bang = bent_answer
    assert abs(r1 - b1) < 2e-3 and abs(r2 - b2) < 2e-3
    assert abs(ang - bang) < 0.5


def test_a_three_start_run_from_a_linear_start_with_a_stated_c2v_fits(tmp_path, monkeypatch, bent_answer):
    # It stopped in create_symmetry on a jittered start ("Atom permutation
    # detection failed").
    summary, printed = _run(tmp_path, monkeypatch, LINEAR, "C2v")
    assert "symmetry     : C2v" in printed                                  # premise
    assert [list(i["component_indices"]) for i in
            summary["best"]["spectral_isotopologues_snapshot"]] == [[0, 1, 2]]   # A fitted
    (r1, r2), ang = _geometry(summary)
    (b1, b2), bang = bent_answer
    assert abs(r1 - b1) < 2e-3 and abs(r2 - b2) < 2e-3
    assert abs(ang - bang) < 0.5


def test_a_one_start_run_from_a_linear_start_with_a_stated_c2v_regains_a(tmp_path, monkeypatch):
    # Its first fit ends still linear (nothing regained); the Hessian
    # refresh bends it, and it was reported fitted without A.
    bent, _ = _run(tmp_path / "bent", monkeypatch, None, "C2v", preset="FAST_DEBUG")
    summary, printed = _run(tmp_path / "lin", monkeypatch, LINEAR, "C2v", preset="FAST_DEBUG")
    assert "after the Hessian refresh the answer observes components dropped" in printed
    best = summary["best"]
    assert [list(i["component_indices"]) for i in
            best["spectral_isotopologues_snapshot"]] == [[0, 1, 2]]             # the refit is kept
    assert best["components_regained"] == {"H2-16O": ["A"]}
    refresh = best["hessian_refresh"]                                        # the refit's own refresh
    assert refresh["settled"] and refresh["moved_ang"] < 1e-3
    (r1, r2), ang = _geometry(summary)
    (b1, b2), bang = _geometry(bent)
    assert abs(r1 - b1) < 2e-3 and abs(r2 - b2) < 2e-3
    assert abs(ang - bang) < 0.5


# --- which group a start gets under symmetry auto -------------------------------------

MASSES_H2O = [15.9949146196, 1.00782503207, 1.00782503207]
B0_H2O = [835840.29, 435351.72, 278138.70]


def _water(deg, r1=0.958, r2=0.958):
    th = np.radians(deg)
    return np.array([[0.0, 0.0, 0.0],
                     [r1 * np.sin(th / 2), r1 * np.cos(th / 2), 0.0],
                     [-r2 * np.sin(th / 2), r2 * np.cos(th / 2), 0.0]])


def _optimizer(coords, symmetry, components=(0, 1, 2)):
    iso = {"name": "H2-16O", "masses": MASSES_H2O,
           "obs_constants": [B0_H2O[c] for c in components],
           "component_indices": list(components), "sigma_constants": [0.2] * len(components)}
    with contextlib.redirect_stdout(io.StringIO()) as out:
        opt = MolecularOptimizer(elems=["O", "H", "H"], coords=coords, isotopologues=[iso],
                                 quantum_backend="analytic_water", use_autoconfig=False,
                                 max_iter=1, quantum_prior_sigma_ang=0.02, symmetry=symmetry)
    return opt, out.getvalue()


def test_a_near_linear_start_of_a_molecule_observing_a_gets_no_group():
    # the T-191 nudged start: 176.2 deg, O-H 0.914 / 0.996; detection alone gives Cinf_v
    from backend.symmetry import detect_symmetry
    x = _water(176.2, 0.914, 0.996)
    assert detect_symmetry(["O", "H", "H"], x)[0] == "Cinf_v"
    opt, printed = _optimizer(x, "auto")
    assert opt.point_group == "C1" and opt.symmetry is None
    assert "Cinf_v detected at the start geometry" in printed


@pytest.mark.parametrize("setting", ["auto", "AUTO", "", " auto "])
def test_an_exactly_linear_start_of_a_molecule_observing_a_gets_no_group(setting):
    # "" asks for detection too (create_symmetry), so it gets the same check
    opt, _ = _optimizer(_water(180.0), setting)
    assert opt.point_group == "C1" and opt.symmetry is None


def test_a_bent_start_keeps_its_detected_group():
    opt, printed = _optimizer(_water(104.5), "auto")
    assert opt.point_group == "C2v" and opt.symmetry is not None
    assert "no point group imposed" not in printed


def test_a_linear_molecule_without_a_keeps_its_linear_group():
    # B and C only, as a linear molecule's data are: nothing says it is bent
    opt, _ = _optimizer(_water(180.0), "auto", components=(1, 2))
    assert opt.point_group == "Dinf_h" and opt.symmetry is not None


def test_a_stated_linear_group_is_imposed_as_stated():
    opt, printed = _optimizer(_water(180.0), "Dinf_h")
    assert opt.point_group == "Dinf_h" and opt.symmetry is not None
    assert "no point group imposed" not in printed


@pytest.mark.parametrize("iso, expected", [
    ({"obs_constants": [1.0, 2.0, 3.0]}, True),                                   # positional A
    ({"obs_constants": [2.0, 3.0], "component_indices": [1, 2]}, False),          # B, C only
    ({"obs_constants": [3.0, 1.0], "component_indices": [2, 0]}, True),           # A second
    ({"obs_constants": [np.inf, 2.0], "component_indices": [0, 1]}, False),       # infinite A
    ({"obs_constants": [0.0, 2.0], "component_indices": [0, 1]}, False),          # zero A
    ({"obs_constants": [np.nan, 2.0], "component_indices": [0, 1]}, False),       # missing A
    ({"obs_constants": [2.0], "component_indices": [1]}, False),
])
def test_which_data_observe_a(iso, expected):
    assert MolecularOptimizer._data_observe_a([iso]) is expected


def test_any_isotopologue_observing_a_is_enough():
    isos = [{"obs_constants": [2.0], "component_indices": [1]},
            {"obs_constants": [5.0, 2.0], "component_indices": [0, 1]}]
    assert MolecularOptimizer._data_observe_a(isos) is True
    assert MolecularOptimizer._data_observe_a([]) is False


# --- the shared start symmetry (multistart) gets the same rule (B4(f), T-193) ----------

def _shared(setting, components=(0, 1, 2), with_isos=True, capture=None, **kw):
    from backend.multistart import _shared_start_symmetry
    x1 = _water(180.0, 0.97, 0.97)
    rng = np.random.default_rng(5)
    starts = [x1, x1 + rng.normal(0.0, 0.03, x1.shape), x1 + rng.normal(0.0, 0.03, x1.shape)]
    # the probe reached a minimum from start 1 that sits on start 1's linear group,
    # so before the rule every nudged start was projected onto the line
    if capture is None:
        capture = {"from_start": 1, "min_is_saddle": False, "min_coords": x1.copy()}
    isos = [{"name": "H2-16O", "obs_constants": [B0_H2O[c] for c in components],
             "component_indices": list(components)}]
    with contextlib.redirect_stdout(io.StringIO()) as out:
        got, info = _shared_start_symmetry(starts, ["O", "H", "H"], {"symmetry": setting, **kw}, capture,
                                           **({"isotopologues": isos} if with_isos else {}))
    return starts, got, info, out.getvalue()


def _bend_deg(x):
    v1, v2 = x[1] - x[0], x[2] - x[0]
    return float(np.degrees(np.arccos(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)))))


@pytest.mark.parametrize("setting", ["auto", ""])
def test_the_shared_start_symmetry_keeps_the_nudges_when_the_data_observe_a(setting):
    starts, got, info, printed = _shared(setting)
    assert info["applied"] is False and "not linear" in info["reason"]
    assert "observe A" in printed
    assert all(np.array_equal(a, b) for a, b in zip(starts, got))
    assert all(_bend_deg(x) < 179.0 for x in got[1:])   # the nudges, the way off the line, kept


def test_the_shared_start_symmetry_still_holds_a_linear_molecule_linear():
    _, got, info, _ = _shared("auto", components=(1, 2))
    assert info["applied"] is True and info["point_group"] == "Dinf_h"
    assert all(_bend_deg(x) > 179.99 for x in got)


def test_the_shared_start_symmetry_imposes_a_stated_linear_group():
    _, got, info, _ = _shared("Dinf_h")
    assert info["applied"] is True and info["point_group"] == "Dinf_h"


def test_the_shared_start_symmetry_without_isotopologues_is_unchanged():
    # callers that pass none see the rule as before: nothing says the data observe A
    _, _, info, _ = _shared("auto", with_isos=False)
    assert info["applied"] is True and info["point_group"] == "Dinf_h"


@pytest.mark.parametrize("setting, group, comps, expected", [
    ("auto", "Dinf_h", (0, 1, 2), True), ("", "Cinf_v", (0, 1, 2), True),
    ("AUTO", "Cinf_v", (0, 1, 2), True), (" auto ", "Dinf_h", (0, 1, 2), True),
    ("auto", "C2v", (0, 1, 2), False),
    ("auto", "Dinf_h", (1, 2), False), ("Dinf_h", "Dinf_h", (0, 1, 2), False),
    (None, "Dinf_h", (0, 1, 2), False),
])
def test_when_a_linear_group_is_ruled_out(setting, group, comps, expected):
    isos = [{"obs_constants": [B0_H2O[c] for c in comps], "component_indices": list(comps)}]
    assert MolecularOptimizer._linear_group_ruled_out(setting, group, isos) is expected


def test_the_probe_checks_come_first():
    # start 1 reached no minimum: that reason, as before the rule, and nothing imposed
    _, _, info, _ = _shared("auto", capture={"from_start": 2})
    assert info == {"applied": False, "reason": "start 1 reached no minimum (start 2 did)"}
    # a held table the caller built: the caller decided, nothing said (quantize uncertainty's
    # second pass through run_multistart)
    _, got, info, printed = _shared("auto", capture={}, held_correction_table=object())
    assert info is None and printed == ""


def test_the_linear_rule_comes_before_the_distance_to_the_group():
    # the probe minimum is bent (0.4 A off the line): the reason is the data, not a saddle,
    # and start 1 is fitted from that bent minimum (B4(a), T-194)
    bent = _water(104.5, 0.97, 0.97)
    starts, got, info, _ = _shared("auto", capture={"from_start": 1, "min_is_saddle": False,
                                                    "min_coords": bent})
    assert "observe A" in info["reason"] and "saddle" not in info["reason"]
    assert info["seeded_start"] == 1 and np.array_equal(got[0], bent)
    assert all(np.array_equal(a, b) for a, b in zip(got[1:], starts[1:]))


def test_a_linear_minimum_is_never_seeded():
    # the probe minimum is itself on the line: seeding would put start 1 where the bend
    # gradient is zero, so the starts stay as built (T-194 verifier)
    starts, got, info, _ = _shared("auto")   # min_coords = start 1, exactly linear
    assert "observe A" in info["reason"] and "seeded_start" not in info
    assert all(np.array_equal(a, b) for a, b in zip(got, starts))


# --- both callers hand the shared step their isotopologues ----------------------------

def _spy_shared(monkeypatch):
    import backend.multistart as MS
    real, seen = MS._shared_start_symmetry, []

    def spy(starts, elems, kwargs, capture, **kw):
        out = real(starts, elems, kwargs, capture, **kw)
        seen.append({"isotopologues": kw.get("isotopologues"), "info": out[1]})
        return out

    monkeypatch.setattr(MS, "_shared_start_symmetry", spy)
    return seen


NEAR_LINEAR = _water(177.0, 0.97, 0.97).tolist()


def test_quantize_run_hands_the_shared_step_its_isotopologues(tmp_path, monkeypatch):
    seen = _spy_shared(monkeypatch)
    _, printed = _run(tmp_path, monkeypatch, NEAR_LINEAR, "auto")
    assert len(seen) == 1 and seen[0]["isotopologues"]
    assert seen[0]["info"]["applied"] is False and "observe A" in seen[0]["info"]["reason"]
    assert "start 1 reads as Dinf_h, but the isotopologues observe A" in printed


def test_quantize_uncertainty_hands_the_shared_step_its_isotopologues(tmp_path, monkeypatch):
    from runner.run_from_config import build_optimizer_from_config
    from runner.usability import prepare_run_directory, validate_config
    import backend.multistart as MS
    seen = _spy_shared(monkeypatch)
    real_ms = MS.run_multistart
    monkeypatch.setattr(MS, "run_multistart", lambda *a, **k: real_ms(*a, **{**k, "max_workers": 1}))
    cfg = copy.deepcopy(yaml.safe_load(CONFIG.read_text()))
    cfg["rovibrational_corrections"]["harmonic_from_hessian"] = True
    cfg["rovibrational_corrections"]["anharmonic_from_hessian"] = True
    cfg["symmetry"] = "auto"
    cfg["geometry"]["coords_angstrom"] = NEAR_LINEAR
    cfg["output"] = {"root": str(tmp_path / "runs"), "artifacts": False}
    validate_config(cfg)
    prepare_run_directory(cfg, CONFIG)
    with contextlib.redirect_stdout(io.StringIO()):
        build_optimizer_from_config(cfg, multistart=True, verbose=False, refresh_hessian=False)
    assert seen and all(c["isotopologues"] for c in seen)
    assert seen[0]["info"]["applied"] is False and "observe A" in seen[0]["info"]["reason"]


# --- a start that dropped A at a linear geometry is refitted with it (B4(e), T-195) -----

def _near_line():
    # 1e-6 A off the line: A's Jacobian row is ~3e12, past the sanitizer's 1e9, so A is
    # dropped (exactly on the line the constants routine gives A = 0 with a zero row and
    # keeps it; a run's own coordinates carry rounding noise and drop it)
    x = np.asarray(LINEAR, dtype=float).copy()
    x[1, 2] += 1e-6
    return x


def test_the_components_a_linear_start_dropped_are_regained_once_it_bends():
    with contextlib.redirect_stdout(io.StringIO()):
        opt, _ = _optimizer(_near_line(), None)
    assert [[int(c) for c in i["component_indices"]] for i in opt.spectral.isotopologues] == [[1, 2]]
    assert opt.components_regained(_water(104.5)) == {"H2-16O": ["A"]}
    assert opt.components_regained() == {}            # still linear: nothing to regain
    assert opt.components_regained(_near_line()) == {}


def test_a_start_that_dropped_nothing_regains_nothing():
    opt, _ = _optimizer(_water(104.5), None)
    assert opt.components_regained(_near_line()) == {}
    assert opt.components_regained(_water(110.0)) == {}


def test_components_the_data_never_had_are_not_regained():
    with contextlib.redirect_stdout(io.StringIO()):
        opt, _ = _optimizer(_near_line(), None, components=(1, 2))
    assert opt.components_regained(_water(104.5)) == {}


def test_no_sanitizer_no_regained_components():
    iso = {"name": "H2-16O", "masses": MASSES_H2O, "obs_constants": list(B0_H2O),
           "component_indices": [0, 1, 2], "sigma_constants": [0.2] * 3}
    with contextlib.redirect_stdout(io.StringIO()):
        opt = MolecularOptimizer(elems=["O", "H", "H"], coords=_water(104.5), isotopologues=[iso],
                                 quantum_backend="analytic_water", use_autoconfig=False, max_iter=1,
                                 quantum_prior_sigma_ang=0.02, auto_sanitize_spectral=False)
    assert opt.components_regained(_water(110.0)) == {}


@pytest.mark.parametrize("symmetry", [None, "auto"])
def test_a_linear_start_reaches_the_bent_answer_itself(tmp_path, monkeypatch, bent_answer, symmetry):
    """Before, the starts that dropped A ended at 105.016 deg (B and C only) and won the
    ranking over the start that fitted A, B and C (105.092): fewer data held them less.
    Refitted with A, every start that bends fits the same data as a bent start."""
    summary, printed = _run(tmp_path, monkeypatch, LINEAR, symmetry)
    (r1, r2), ang = _geometry(summary)
    (b1, b2), bang = bent_answer
    assert abs(r1 - b1) < 2e-5 and abs(r2 - b2) < 2e-5 and abs(ang - bang) < 0.005
    regained = [r for r in summary["results"] if r.get("components_regained")]
    assert regained and all(r["components_regained"] == {"H2-16O": ["A"]} for r in regained)
    assert "refitted from their answers with components dropped" in printed


def test_a_bent_start_is_never_refitted(tmp_path, monkeypatch):
    summary, printed = _run(tmp_path, monkeypatch, None, "auto")
    assert not any(r.get("components_regained") for r in summary["results"])
    assert "refitted from their answers" not in printed


def _angle(x):
    x = np.asarray(x, dtype=float)
    v1, v2 = x[1] - x[0], x[2] - x[0]
    return float(np.degrees(np.arccos(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)))))


def test_a_refitted_start_reports_the_refit(tmp_path, monkeypatch):
    """What a refitted start reports is the refit's (T-195 verifier): its constants,
    its RMS, its last iteration; its start is still the start it was given; and the
    refit is built with the first fit's kwargs, held correction table included."""
    import backend.multistart as MS
    real, built = MS.MolecularOptimizer, []

    class Spy(real):
        def __init__(self, *a, **k):
            built.append({"coords": np.asarray(k["coords"], dtype=float).copy(),
                          "held": k.get("held_correction_table"), "keys": sorted(k)})
            super().__init__(*a, **k)

    monkeypatch.setattr(MS, "MolecularOptimizer", Spy)
    summary, _ = _run(tmp_path, monkeypatch, LINEAR, None)
    refitted = [r for r in summary["results"] if r.get("components_regained")]
    assert refitted
    for r in refitted:
        assert [list(map(int, i["component_indices"])) for i in r["spectral_isotopologues_snapshot"]] == [[0, 1, 2]]
        assert r["freq_rms"] == r["history"][-1]["freq_rms"] > 400.0       # over A, B and C
        assert _angle(r["start_coords"]) > 170.0                          # the given start
        assert abs(_angle(r["coords"]) - 105.092) < 0.001
        assert r["components_regained_error"] is None
    refits = [b for b in built if _angle(b["coords"]) < 170.0 and b["held"] is not None]
    firsts = [b for b in built if _angle(b["coords"]) > 170.0 and b["held"] is not None]
    assert len(refits) == len(refitted) and firsts
    assert all(b["held"] is firsts[0]["held"] and b["keys"] == firsts[0]["keys"] for b in refits)


def test_a_failed_late_refit_keeps_the_fit_and_is_recorded(tmp_path, monkeypatch):
    # The refit after the Hessian refresh (a linear start, stated C2v, one start).
    import backend.multistart as MS
    real = MS.MolecularOptimizer

    class Fails(real):
        def __init__(self, *a, **k):
            if _angle(k["coords"]) < 170.0:    # only the refit starts bent here
                raise RuntimeError("late refit boom")
            super().__init__(*a, **k)

    monkeypatch.setattr(MS, "MolecularOptimizer", Fails)
    summary, printed = _run(tmp_path, monkeypatch, LINEAR, "C2v", preset="FAST_DEBUG")
    assert "after the Hessian refresh the answer observes components dropped" in printed
    (r,) = summary["results"]
    assert "late refit boom" in r["components_regained_error"]
    assert r["components_regained"] == {"H2-16O": ["A"]}     # as the first refit records it
    assert "could not be refitted" in printed


def test_a_failed_refit_keeps_the_fit(tmp_path, monkeypatch):
    import backend.multistart as MS
    real = MS.MolecularOptimizer

    class Fails(real):
        def __init__(self, *a, **k):
            if _angle(k["coords"]) < 170.0 and k.get("held_correction_table") is not None:
                raise RuntimeError("refit boom")
            super().__init__(*a, **k)

    monkeypatch.setattr(MS, "MolecularOptimizer", Fails)
    summary, printed = _run(tmp_path, monkeypatch, LINEAR, None)
    failed = [r for r in summary["results"] if r.get("components_regained_error")]
    assert failed and all("refit boom" in r["components_regained_error"] for r in failed)
    assert all(abs(_angle(r["coords"]) - 105.016) < 0.01 for r in failed)   # the B, C fit kept
    assert "could not be refitted" in printed


# --- quantize uncertainty with one fit (B4(g), T-197) ------------------------------------

def _single_fit_cfg(tmp_path, coords, preset="FAST_DEBUG", symmetry=None):
    from runner.usability import prepare_run_directory, validate_config
    cfg = copy.deepcopy(yaml.safe_load(CONFIG.read_text()))
    cfg["rovibrational_corrections"]["harmonic_from_hessian"] = True
    cfg["rovibrational_corrections"]["anharmonic_from_hessian"] = True
    cfg["symmetry"] = symmetry
    cfg["preset"] = preset
    cfg["geometry"]["coords_angstrom"] = [list(map(float, r)) for r in coords]
    cfg["output"] = {"root": str(tmp_path / "runs"), "artifacts": False}
    validate_config(cfg)
    prepare_run_directory(cfg, CONFIG)
    return cfg


def _single_fit(tmp_path, monkeypatch, coords, **kw):
    from runner.run_from_config import build_optimizer_from_config, refit_with_regained_components
    monkeypatch.chdir(tmp_path)
    cfg = _single_fit_cfg(tmp_path, coords, **kw)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        opt = build_optimizer_from_config(cfg, verbose=False, refresh_hessian=False)
        opt.run()
        got = refit_with_regained_components(opt)
    return opt, got, out.getvalue()


NEAR_178 = _water(178.0, 0.97, 0.97).tolist()


@pytest.mark.parametrize("symmetry", [None, "auto"])
def test_a_one_start_fit_from_near_linear_regains_a_and_reaches_the_bent_answer(
        tmp_path, monkeypatch, bent_answer, symmetry):
    first, (opt, regained, error), printed = _single_fit(tmp_path, monkeypatch, NEAR_178,
                                                         symmetry=symmetry)
    assert [list(map(int, i["component_indices"])) for i in first.spectral.isotopologues] == [[1, 2]]
    assert regained == {"H2-16O": ["A"]} and error is None and opt is not first
    assert [list(map(int, i["component_indices"])) for i in opt.spectral.isotopologues] == [[0, 1, 2]]
    assert opt._corr_table is first._corr_table                  # the held table, not rebuilt
    rs, deg = bent_answer
    v1, v2 = opt.coords[1] - opt.coords[0], opt.coords[2] - opt.coords[0]
    got = sorted([float(np.linalg.norm(v1)), float(np.linalg.norm(v2))])
    assert np.allclose(got, rs, atol=2e-5) and abs(_angle(opt.coords) - deg) < 0.002
    assert "refitting from the answer with them" in printed
    assert opt.components_regained() == {}                        # nothing left to regain


def test_a_config_built_optimizer_still_pickles(tmp_path, monkeypatch):
    """The bootstrap sends the optimizer to worker processes (T-197: a closure
    attached for the refit stopped every process-pool bootstrap)."""
    import pickle
    from runner.run_from_config import build_optimizer_from_config
    monkeypatch.chdir(tmp_path)
    cfg = _single_fit_cfg(tmp_path, _water(104.5))
    with contextlib.redirect_stdout(io.StringIO()):
        opt = build_optimizer_from_config(cfg, verbose=False, refresh_hessian=False)
    back = pickle.loads(pickle.dumps(opt))
    again = back._config_rebuild(_water(104.0))
    assert np.allclose(again.coords, _water(104.0)) and type(again) is type(opt)


def test_a_one_start_fit_from_a_bent_start_is_kept(tmp_path, monkeypatch):
    first, (opt, regained, error), printed = _single_fit(tmp_path, monkeypatch, _water(104.5))
    assert opt is first and regained == {} and error is None
    assert "refitting" not in printed


def test_an_optimizer_not_built_from_a_config_is_never_refitted():
    from runner.run_from_config import refit_with_regained_components
    opt, _ = _optimizer(_near_line(), None)
    assert opt.components_regained(_water(104.5)) == {"H2-16O": ["A"]}
    opt.coords = _water(104.5)
    assert refit_with_regained_components(opt) == (opt, {}, None)


def test_a_failed_one_start_refit_keeps_the_fit(tmp_path, monkeypatch):
    from runner.run_from_config import build_optimizer_from_config, refit_with_regained_components
    monkeypatch.chdir(tmp_path)
    cfg = _single_fit_cfg(tmp_path, NEAR_178)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        first = build_optimizer_from_config(cfg, verbose=False, refresh_hessian=False)
        first.run()
        x = first.coords.copy()

        def boom(at):
            raise RuntimeError("refit boom")
        first._config_rebuild = boom
        opt, regained, error = refit_with_regained_components(first)
    assert opt is first and regained == {"H2-16O": ["A"]} and "refit boom" in error
    assert np.array_equal(opt.coords, x)
    assert "the refit failed (RuntimeError: refit boom)" in out.getvalue()


def _uncertainty_cli(tmp_path, monkeypatch, coords, *extra, fail_refit=False):
    """quantize uncertainty on the analytic water config (1-start preset),
    recording every optimizer built from the config and every one the CLI
    computes the widths from."""
    import json
    import cli
    import runner.run_from_config as RFC
    from backend.quantize import MolecularOptimizer as MO
    monkeypatch.chdir(tmp_path)
    cfg = _single_fit_cfg(tmp_path, coords)
    for k in ("_run_dir", "output"):
        cfg.pop(k, None)
    cfg["output"] = {"root": str(tmp_path / "runs"), "artifacts": False}
    path = tmp_path / "w.yaml"
    path.write_text(yaml.safe_dump(cfg))
    built, refreshed = [], []
    real_call, real_refresh = RFC._ConfigRebuild.__call__, MO.refresh_hessian_at_answer

    def call(self, at):
        if fail_refit and built:
            raise RuntimeError("refit boom")
        opt = real_call(self, at)
        built.append({"opt": opt, "kwargs": dict(self.kwargs)})
        return opt

    def refresh(self, *a, **k):
        refreshed.append(self)
        return real_refresh(self, *a, **k)

    monkeypatch.setattr(RFC._ConfigRebuild, "__call__", call)
    monkeypatch.setattr(MO, "refresh_hessian_at_answer", refresh)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["uncertainty", str(path), "--mode", "bootstrap", "--samples", "4",
                         "--workers", "1", "--seed", "3", "--no-bootstrap-persist",
                         "--no-laplace-persist", *extra])
    hits = list(tmp_path.rglob("uncertainty_run_summary.json"))
    assert len(hits) == 1, (code, err.getvalue()[-2000:])
    bundle = json.loads(hits[0].read_text(encoding="utf-8"))
    return code, bundle, hits[0], built, refreshed, out.getvalue(), err.getvalue()


def _bundle_angle(bundle):
    return _angle(np.asarray(bundle["posterior_state"]["coords"], dtype=float).reshape(-1, 3))


def test_quantize_uncertainty_with_one_start_reports_the_refit(tmp_path, monkeypatch, bent_answer):
    code, bundle, where, built, refreshed, out, _ = _uncertainty_cli(tmp_path, monkeypatch, NEAR_178)
    assert code == 0 and bundle["components_regained"] == {"H2-16O": ["A"]}
    assert "components_regained_refit_error" not in bundle
    assert "[uncertainty] the answer observes components dropped at the start" in out
    first, refit = built[0], built[1]
    # The widths describe the refit: its answer, and its Hessian refreshed there.
    assert abs(_bundle_angle(bundle) - bent_answer[1]) < 0.002
    assert refreshed and all(o is refit["opt"] for o in refreshed)
    assert [list(map(int, i["component_indices"])) for i in refit["opt"].spectral.isotopologues] == [[0, 1, 2]]
    # Built exactly as the first fit was: the same kwargs, the same objects.
    assert first["kwargs"].keys() == refit["kwargs"].keys()
    assert all(first["kwargs"][k] is refit["kwargs"][k] for k in first["kwargs"])
    assert refit["opt"].workdir == first["opt"].workdir and str(where).startswith(str(first["opt"].workdir))


def test_quantize_uncertainty_keeps_the_fit_when_the_refit_fails(tmp_path, monkeypatch):
    code, bundle, _, built, _, _, err = _uncertainty_cli(tmp_path, monkeypatch, NEAR_178,
                                                         "--no-hessian-refresh", fail_refit=True)
    assert code == 0 and len(built) == 1
    assert bundle["components_regained_refit_error"] == "RuntimeError: refit boom"
    assert any("refit with the components the answer observes failed" in w for w in bundle["warnings"])
    assert "refit with the components the answer observes failed" in err
    kept = built[0]["opt"]                                             # the B, C fit kept
    assert [list(map(int, i["component_indices"])) for i in kept.spectral.isotopologues] == [[1, 2]]
    assert abs(_bundle_angle(bundle) - _angle(kept.coords)) < 1e-9
    assert abs(_bundle_angle(bundle) - 105.092) > 0.05


def test_the_multistart_path_seeds_from_the_selected_result(tmp_path, monkeypatch):
    """The probe's seeded start is for the single fit only: with multistart,
    the optimizer starts at the selected result whatever was seeded."""
    import backend.multistart as MS
    from runner.run_from_config import build_optimizer_from_config
    monkeypatch.chdir(tmp_path)
    cfg = _single_fit_cfg(tmp_path, _water(104.5), preset="BALANCED")
    marks = [_water(100.0 + 2 * k) for k in range(3)]
    best = _water(107.0)
    monkeypatch.setattr(MS, "_shared_start_symmetry",
                        lambda starts, *a, **k: ([m.copy() for m in marks],
                                                 {"applied": False, "seeded_start": 2}))
    monkeypatch.setattr(MS, "run_multistart", lambda **k: [{"coords": best.copy()}])
    monkeypatch.setattr(MS, "select_best_result", lambda results, **k: results[0])
    with contextlib.redirect_stdout(io.StringIO()):
        opt = build_optimizer_from_config(cfg, multistart=True, verbose=True, refresh_hessian=False)
    assert np.array_equal(opt.coords, best)


@pytest.mark.parametrize("seeded, use", [(2, 1), (3, 2), (1, 0), (None, 0), (4, 0), (0, 0)])
def test_a_single_fit_starts_where_the_probe_seeded(tmp_path, monkeypatch, seeded, use):
    """multistart=False with several starts fits from the start the shared step
    seeded, when that is not start 1 (start 1's descent reached a saddle;
    B4(g)); otherwise from start 1, as before."""
    import backend.multistart as MS
    from runner.run_from_config import build_optimizer_from_config
    monkeypatch.chdir(tmp_path)
    cfg = _single_fit_cfg(tmp_path, _water(104.5), preset="BALANCED")
    marks = [_water(100.0 + 2 * k) for k in range(3)]

    def fake(starts, elems, kwargs, capture, isotopologues=None):
        assert len(starts) == 3
        info = {"applied": False, "reason": "test"}
        if seeded is not None:
            info["seeded_start"] = seeded
        return [m.copy() for m in marks], info

    monkeypatch.setattr(MS, "_shared_start_symmetry", fake)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        opt = build_optimizer_from_config(cfg, multistart=False, verbose=True, refresh_hessian=False)
    assert np.array_equal(opt.coords, marks[use])
    if use:
        assert (f"seeding from the minimum reached from start {seeded} (the config geometry's "
                f"descent reached no minimum)") in out.getvalue()


# --- a flat AB3 start with a stated C3v (B4(p), T-216) ----------------------------------

def _nh3(h, r=1.0):
    rho = np.sqrt(r * r - h * h)
    return np.array([[0.0, 0.0, h]] + [[rho * np.cos(a), rho * np.sin(a), 0.0]
                                        for a in np.radians([0.0, 120.0, 240.0])])


def test_an_exactly_flat_ab3_with_a_stated_c3v_gets_its_axis_from_the_thinnest_direction():
    # The apex sits on the base's centroid: no apex-to-base vector, and the
    # fallback (the largest spread) lies in the plane, where nothing maps.
    import backend.symmetry as SY
    x = _nh3(0.0)
    for pg in ("C3v", "C3"):
        sym = SY.create_symmetry(pg, ["N", "H", "H", "H"], x)
        assert _groups(sym) == [[0], [1, 2, 3]]
        assert np.abs(sym.symmetrize(x) - x).max() < 1e-9                  # already symmetric


@pytest.mark.parametrize("h", [0.0, 0.05, 0.1, 0.2])
def test_jittered_nearly_flat_ab3_starts_with_a_stated_c3v_fit(h):
    # 950 of 1001 refused at h = 0 before (the apex-to-base vector is mostly
    # the jitter), 634 at 0.1, 195 at 0.2.
    import backend.symmetry as SY
    for seed in range(150):
        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))                       # anywhere, any way round
        x = (_nh3(h) + rng.normal(0, 0.03, size=(4, 3))) @ q.T + rng.normal(0, 3.0, size=3)
        for pg in ("C3v", "C3"):
            sym = SY.create_symmetry(pg, ["N", "H", "H", "H"], x)
            assert _groups(sym) == [[0], [1, 2, 3]], (seed, pg)


def test_the_thinnest_axis_is_only_for_non_planar_groups_with_a_three_fold_axis():
    import backend.symmetry as SY
    x = _nh3(0.1)
    assert SY._flat_axis(x, "C3v") is not None and SY._flat_axis(x, "C6v") is not None
    for pg in ("C2v", "C2", "Cs", "D3h", "C3h"):                          # 2-fold; planar
        assert SY._flat_axis(x, pg) is None, pg


def test_a_start_no_retry_fits_is_refused_with_its_first_error(monkeypatch):
    # Bent water under C3v: the usual axis fails, it is not near-linear, and
    # the thinnest axis (its plane's normal) fails too.
    import backend.symmetry as SY
    x = _water(104.5)
    with monkeypatch.context() as m:
        m.setattr(SY, "_bend_axis", lambda *a, **k: None)
        m.setattr(SY, "_flat_axis", lambda *a, **k: None)
        with pytest.raises(ValueError) as first:
            SY.create_symmetry("C3v", ["O", "H", "H"], x)
    assert SY._flat_axis(x, "C3v") is not None                              # premise: it is tried
    with pytest.raises(ValueError) as refused:
        SY.create_symmetry("C3v", ["O", "H", "H"], x)
    assert str(refused.value) == str(first.value)


def test_a_near_symmetric_top_gets_its_axis_from_the_pairing():
    # CH4 and P4 stated C3v (T-216 verifier): the thinnest direction is 5-15
    # deg off the 3-fold axis (the spreads nearly equal), and the projection
    # moved atoms 0.25 and 0.23 A; from the 3-fold rotation's own pairing
    # 0.054 and 0.031 (the starts' distance from the group: 0.04, 0.03).
    import backend.symmetry as SY
    ch4 = np.array([[0.216969, 0.618423, -0.556381], [-0.094351, 1.542955, -1.188625],
                    [0.032985, -0.211919, -1.121283], [-0.264787, 0.668242, 0.362983],
                    [1.324487, 0.718718, -0.428747]])
    p4 = np.array([[-0.972204, 0.232092, -0.943296], [0.66141, 0.799329, 0.575619],
                   [1.291467, 0.219553, -1.538831], [0.485569, -1.30085, -0.123094]])
    for el, x, groups in ((["C", "H", "H", "H", "H"], ch4, [[0], [1, 3, 4], [2]]),
                          (["P"] * 4, p4, [[0, 1, 2], [3]])):
        sym = SY.create_symmetry("C3v", el, x)
        assert _groups(sym) == groups
        assert np.linalg.norm(sym.symmetrize(x) - x, axis=1).max() < 0.08


def test_the_bend_retry_keeps_its_own_frame(monkeypatch):
    # The pairing refinement is for the thinnest-direction retry only: the
    # near-linear bend frames of T-214 / T-215 are left as they were.
    import backend.symmetry as SY
    calls = []
    real = SY._axis_from_pairing
    monkeypatch.setattr(SY, "_axis_from_pairing", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    assert _groups(SY.create_symmetry("C2v", ["O", "H", "H"], np.asarray(JITTERED))) == [[0], [1, 2]]
    assert calls == []


def test_a_stated_frame_is_never_re_oriented():
    # auto_orient=False (or a given orientation) is the caller's frame: a
    # flat NH3 turned away from it is refused, not re-oriented.
    import backend.symmetry as SY
    q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    x = _nh3(0.0) @ q.T
    assert _groups(SY.create_symmetry("C3v", ["N", "H", "H", "H"], x)) == [[0], [1, 2, 3]]   # premise
    with pytest.raises(SY.StatedGroupPlacementError) as info:
        SY.create_symmetry("C3v", ["N", "H", "H", "H"], x, auto_orient=False)
    assert str(info.value.__cause__).startswith("Atom permutation detection failed")
    assert "in the frame it was given (not re-oriented)" in str(info.value)


def test_a_near_linear_start_whose_bend_retry_fails_is_refused_with_its_first_error(monkeypatch):
    # T-216 verifier: before, the bend frame's own error was raised.
    import backend.symmetry as SY
    x = np.array([[-0.005529, 0.014049, -0.015156], [-0.867968, -0.466486, 0.731532],
                  [1.471776, 0.046437, -1.327917]])
    assert SY._bend_axis(["O", "H", "H"], x, "C2v") is not None                  # premise: tried
    with monkeypatch.context() as m:
        m.setattr(SY, "_bend_axis", lambda *a, **k: None)
        with pytest.raises(ValueError) as first:
            SY.create_symmetry("C2v", ["O", "H", "H"], x)
    with pytest.raises(ValueError) as refused:
        SY.create_symmetry("C2v", ["O", "H", "H"], x)
    assert str(refused.value) == str(first.value)

