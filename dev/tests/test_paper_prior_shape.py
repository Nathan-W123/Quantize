"""The prior-shape check (scripts/paper_prior_shape.py) against a surface whose answer is known."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(_ROOT / ".github"), str(_ROOT), str(_ROOT / "scripts")) if p not in sys.path]

import paper_prior_shape as ps  # noqa: E402

WATER = np.array([[0.0, 0.0, 0.0], [0.0, 0.7572, 0.5865], [0.0, -0.7572, 0.5865]])
PAIRS, TRI = [(0, 1), (0, 2)], [(1, 0, 2)]
KR, KA, KRR = 2.0, 0.15, 0.1          # Ha/A^2, Ha/rad^2, Ha/A^2


def _hessian(coupling=KRR):
    """A surface quadratic in the two bonds and the angle, in Ha/bohr^2."""
    B = np.array([ps.bond_row(WATER, *p) for p in PAIRS] + [np.radians(ps.angle_row(WATER, TRI[0]))])
    F = np.array([[KR, coupling, 0], [coupling, KR, 0], [0, 0, KA]])
    return B.T @ F @ B * ps.BOHR ** 2


def test_widths_are_the_inverse_force_constants():
    w = ps.prior_widths(WATER, _hessian(), PAIRS, TRI, 0.007)
    var = np.linalg.inv([[KR, KRR], [KRR, KR]])[0, 0]
    alpha = var / 0.007 ** 2
    assert w["bond_sd_ma"] == pytest.approx([7.0, 7.0], rel=1e-6)
    assert w["angle_sd_deg"] == pytest.approx([np.degrees(np.sqrt(1 / (KA * alpha)))], rel=1e-5)
    assert w["temperature_k"] == pytest.approx(ps.KELVIN_PER_HARTREE / alpha, rel=1e-6)


def test_the_width_scales_with_sigma_x_and_the_ratio_does_not():
    a, b = (ps.prior_widths(WATER, _hessian(), PAIRS, TRI, s) for s in (0.007, 0.021))
    assert np.array(b["angle_sd_deg"]) == pytest.approx(3 * np.array(a["angle_sd_deg"]), rel=1e-9)
    assert b["temperature_k"] == pytest.approx(9 * a["temperature_k"], rel=1e-9)


def test_turning_and_moving_the_molecule_changes_nothing():
    q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    big = np.kron(np.eye(3), q)
    a = ps.prior_widths(WATER, _hessian(), PAIRS, TRI, 0.007)
    b = ps.prior_widths(WATER @ q.T + 5.0, big @ _hessian() @ big.T, PAIRS, TRI, 0.007)
    for k in a:
        assert np.array(b[k]) == pytest.approx(np.array(a[k]), rel=1e-6), k


def test_a_saddle_is_refused():
    with pytest.raises(ValueError, match="not a minimum"):
        ps.prior_widths(WATER, _hessian(coupling=3.0), PAIRS, TRI, 0.007)


def test_linear_angles_are_left_out():
    line = np.array([[0, 0, 0], [0, 0, 1.0], [0, 0, 2.0]])
    assert ps.valence_angles([(0, 1), (1, 2)], line) == []
    assert ps.valence_angles(PAIRS, WATER) == [(1, 0, 2)]
    assert ps.valence_angles(PAIRS, WATER, line[[1, 0, 2]]) == []


def test_a_molecule_is_corrected_by_the_others_only():
    level = json.loads((_ROOT / ".github/backend/spectral/data/bond_offsets_by_level.json").read_text())["levels"]
    for lv, key in (("hf", "hf/6-31g"), ("b3lyp", "b3lyp/6-31g(d)")):
        errs = level[key]["classes"]["H-N"]["errors_ang"]
        got = ps.errors_after_offsets(lv, ["ammonia"])
        others = [e for m, v in errs.items() if m != "ammonia" for e in v]
        assert got == pytest.approx([1e3 * (errs["ammonia"][0] - np.mean(others))])


def test_the_summary_pools_over_bonds_and_angles():
    row = {"bond_sd_ma": [6.0, 8.0], "temperature_k": 20.0}
    rows = [{**row, "key": "ammonia", "angle_error_deg": [3.0, 4.0], "angle_sd_deg": [1.0, 1.0]},
            {**row, "key": "propene", "angle_error_deg": [0.0], "angle_sd_deg": [2.0]}]
    s = ps.summary(rows, "b3lyp")
    assert s["error_angle_deg"] == pytest.approx(np.sqrt(25 / 3)) and s["n_angles"] == 3
    assert s["prior_angle_deg"] == pytest.approx(np.sqrt(2.0))
    assert s["prior_ratio"] == pytest.approx(np.sqrt(2.0) / np.sqrt(50.0))
    assert s["worst"] == "ammonia" and s["error_angle_without_worst"] == 0.0
