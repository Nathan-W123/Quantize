"""A linear start for a bent molecule, fitted with the Hessian-built (held) corrections.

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

def _run(tmp_path, monkeypatch, coords, symmetry):
    import runner.run_generic as rg
    from runner.usability import prepare_run_directory, validate_config
    cfg = copy.deepcopy(yaml.safe_load(CONFIG.read_text()))
    cfg["rovibrational_corrections"]["harmonic_from_hessian"] = True
    cfg["rovibrational_corrections"]["anharmonic_from_hessian"] = True
    cfg["symmetry"] = symmetry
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


@pytest.mark.xfail(strict=True, reason="B4(d): with symmetry auto the nudged near-linear starts are "
                   "fitted as built, yet every step is rejected (0.066 A against a 0.005 A trust "
                   "radius), so no start leaves the linear region")
def test_a_linear_start_with_auto_symmetry_fits_to_the_bent_answer(tmp_path, monkeypatch, bent_answer):
    summary, _ = _run(tmp_path, monkeypatch, LINEAR, "auto")
    _, ang = _geometry(summary)
    assert abs(ang - bent_answer[1]) < 0.5
