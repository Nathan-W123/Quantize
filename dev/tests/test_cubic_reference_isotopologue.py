"""The normal-mode cubic is sampled along the lightest isotopologue's modes,
whatever order the list is in (N52).

The derivative field is measured along one isotopologue's normal modes and
carried to the others by a change of basis, so its finite-difference error
depends on which isotopologue that is. It was the first in the list: swapping
H2O and D2O moved water's alpha_A from -8315 to -8330 MHz, a first entry
without masses sent the whole table to the Cartesian scheme, and with no
masses at all the 6N-Hessian Cartesian cubic was computed and then unused.
The linear-molecule branch now also reads the lightest isotopologue's masses;
at its default coefficient (0.0) it moves no number, so it is not tested here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
from backend.registry import get_backend  # noqa: E402
from backend.spectral.harmonic_alpha import build_correction_table_from_hessian  # noqa: E402

M_O, M_H, M_D = 15.99491461956, 1.00782503207, 2.01410177812
H2O = {"name": "H2O", "masses": [M_O, M_H, M_H]}
D2O = {"name": "D2O", "masses": [M_O, M_D, M_D]}
HDO = {"name": "HDO", "masses": [M_O, M_H, M_D]}
X0 = np.array([[0.0, 0.0, 0.0], [0.0, 0.7572, 0.5865], [0.0, -0.7572, 0.5865]])


@pytest.fixture(scope="module")
def surface():
    be = get_backend("analytic_water")(elems=["O", "H", "H"])
    calls = {"n": 0}

    def hfn(coords):
        calls["n"] += 1
        return be.run_hessian(coords).hessian_bohr

    return be.run_hessian(X0).hessian_bohr, hfn, calls


def _build(surface, isos, **kw):
    hess, hfn, _ = surface
    return build_correction_table_from_hessian(hess, X0, isos, hessian_fn=hfn, **kw)


def _values(table):
    return {name: {c: (e["alpha_sum_mhz"], e["sigma_mhz"]) for c, e in comps.items()}
            for name, comps in table.items()}


def _text(table):
    return {name: {c: (e["notes"], e["method"], e["source"]) for c, e in comps.items()}
            for name, comps in table.items()}


def _assert_same(a, b):
    assert _text(a) == _text(b)
    va, vb = _values(a), _values(b)
    for name in va:
        for comp in va[name]:
            assert vb[name][comp] == pytest.approx(va[name][comp], rel=1e-12, abs=1e-9), (name, comp)


def test_reordering_the_isotopologues_leaves_every_correction_unchanged(surface):
    forward, info_f = _build(surface, [H2O, D2O, HDO])
    backward, info_b = _build(surface, [HDO, D2O, H2O])
    _assert_same(forward, backward)
    assert sorted(info_f["anharmonic_statuses"]) == sorted(info_b["anharmonic_statuses"])
    assert set(info_f["anharmonic_statuses"]) == {"cubic_nm"}
    assert info_f["cubic_reference"] == info_b["cubic_reference"] == "H2O"


def test_equal_total_masses_are_ordered_by_the_mass_list(surface):
    dho = {"name": "DHO", "masses": [M_O, M_D, M_H]}
    a, info_a = _build(surface, [HDO, dho, D2O])
    b, info_b = _build(surface, [D2O, dho, HDO])
    _assert_same(a, b)
    assert info_a["cubic_reference"] == info_b["cubic_reference"] == "HDO"


def test_a_one_shot_iterator_is_not_used_up(surface):
    table, _ = _build(surface, (iso for iso in [H2O, D2O]))
    assert set(table) == {"H2O", "D2O"}


def test_a_first_entry_without_masses_keeps_the_normal_mode_scheme(surface):
    d2o_array = {"name": "D2O", "masses": np.array(D2O["masses"])}
    for first in ({"name": "nomass"}, {"name": "empty", "masses": []},
                  {"name": "none", "masses": None}, {"name": "arr", "masses": np.array([])}):
        table, info = _build(surface, [first, d2o_array])
        alone, _ = _build(surface, [D2O])
        assert info["anharmonic_statuses"] == ["cubic_nm"], first
        assert info["cubic_reference"] == "D2O"
        assert set(table) == {"D2O"}
        for comp, (a, s) in _values(alone)["D2O"].items():
            assert _values(table)["D2O"][comp] == pytest.approx((a, s), rel=1e-12)


@pytest.mark.parametrize("scheme", ["normal_mode", "cartesian"])
@pytest.mark.parametrize("isos", [[], [{"name": "nomass"}], [{"name": "x", "masses": None}]],
                         ids=["none", "no-masses", "masses-None"])
def test_no_isotopologue_masses_samples_no_cubic(surface, scheme, isos):
    _, _, calls = surface
    calls["n"] = 0
    table, info = _build(surface, isos, cubic_scheme=scheme)
    assert calls["n"] == 0
    assert table == {}
    assert info["cubic_reference"] is None


def test_the_cartesian_scheme_still_ignores_the_order(surface):
    forward, _ = _build(surface, [H2O, D2O], cubic_scheme="cartesian")
    backward, _ = _build(surface, [D2O, H2O], cubic_scheme="cartesian")
    f, b = _values(forward), _values(backward)
    for name in f:
        for comp in f[name]:
            assert b[name][comp] == pytest.approx(f[name][comp], rel=1e-12), (name, comp)
