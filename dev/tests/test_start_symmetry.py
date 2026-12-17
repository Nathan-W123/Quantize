"""Every quantize run start is fitted in the first start's point group (page
item 25, D-277).

quantize run fits its first start from the given geometry and the others from
copies with every atom nudged by N(0, 0.03 A) per coordinate. Each fit detects
its point group from its own start at a 0.05 A tolerance, so a nudged start
often lost part of the molecule's symmetry and was fitted under fewer
constraints (28 of 44 default runs, T-141; HF benzene's nudged starts came out
C1 and Cs). backend.multistart.symmetrize_starts reads the group once, from
the first start, and projects every later start onto it.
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
from backend.multistart import symmetrize_starts  # noqa: E402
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


def _water_cfg(**over):
    cfg = copy.deepcopy(yaml.safe_load(CONFIG.read_text()))
    cfg.update(over)
    return cfg


def _translate(cfg):
    from runner.run_generic import translate_config
    with contextlib.redirect_stdout(io.StringIO()) as out:
        inputs = translate_config(cfg)
    return inputs, out.getvalue()


@pytest.mark.parametrize("setting", ["auto", "C2v"])
def test_the_run_gives_every_start_the_point_group_and_says_so(setting):
    inputs, printed = _translate(_water_cfg(symmetry=setting))
    elems = inputs["elems"]
    starts = inputs["starts"]
    assert len(starts) == 3
    assert [detect_symmetry(elems, s)[0] for s in starts] == ["C2v"] * 3
    assert inputs["start_symmetry"]["point_group"] == "C2v"
    assert "every start in C2v" in printed


def test_the_run_without_symmetry_keeps_the_nudged_starts():
    """symmetry: null means no group is imposed, so the starts are the nudged
    copies exactly as before."""
    cfg = _water_cfg(symmetry=None)
    inputs, printed = _translate(cfg)
    starts = inputs["starts"]
    assert inputs["start_symmetry"] is None
    assert "every start in" not in printed
    expected = _default_starts(np.asarray(starts[0], dtype=float), int(cfg["rng_seed"]))
    assert all(np.array_equal(a, b) for a, b in zip(starts, expected))
