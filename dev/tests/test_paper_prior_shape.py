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


def _molecules(n, seed, kind):
    """Residuals drawn from the surface's covariance or from its matched diagonal one."""
    rng = np.random.default_rng(seed)
    es, Hs, Ps = [], [], []
    rows = [((0, 1), np.array([1.0, 0, 0])), ((0, 2), np.array([0, 1.0, 0]))]
    ang = [((1, 0, 2), np.array([20.0, 10.0, 50.0]))]
    for _ in range(n):
        C = np.array([[1.0, 0.85, -0.5], [0.85, 1.0, -0.6], [-0.5, -0.6, 1.5]]) * rng.uniform(0.5, 2)
        P = ps.matched_diagonal(C, rows, ang)[1]
        cov = C if kind == "surface" else np.linalg.inv(P)
        es.append(np.linalg.cholesky(cov) @ rng.standard_normal(3) * 0.004)
        Hs.append(np.linalg.inv(C))
        Ps.append(P)
    return es, Hs, Ps


def test_the_covariance_test_tells_the_two_priors_apart():
    a = ps.compare(*_molecules(40, 1, "surface"), draws=400)
    b = ps.compare(*_molecules(40, 2, "diagonal"), draws=400)
    assert a["verdict"] == "supported" and a["loglik_gain"] > 0
    assert b["verdict"] == "contradicted" and b["loglik_gain"] < 0
    assert a["c_surface"] == pytest.approx(0.004 ** 2, rel=0.4)
    es, Hs, _ = _molecules(10, 5, "surface")
    same = ps.compare(es, Hs, [3.0 * H for H in Hs], draws=200)           # one prior against itself, rescaled
    assert same["verdict"] == "undecided" and same["loglik_gain"] == pytest.approx(0, abs=1e-9)


def test_the_likelihood_is_the_gaussian_one():
    from scipy.stats import multivariate_normal
    es, Hs, _ = _molecules(5, 3, "surface")
    got, c = ps.scaled_loglik(es, Hs)
    assert got == pytest.approx(sum(multivariate_normal(np.zeros(3), c * np.linalg.inv(H)).logpdf(e) for e, H in zip(es, Hs)))
    assert got > sum(multivariate_normal(np.zeros(3), 1.1 * c * np.linalg.inv(H)).logpdf(e) for e, H in zip(es, Hs))


def test_the_matched_prior_keeps_the_average_widths_and_drops_the_correlations():
    _, Hs, Ps = _molecules(1, 4, "surface")
    rows = [((0, 1), np.array([1.0, 0, 0])), ((0, 2), np.array([0, 1.0, 0]))]
    c, d = np.linalg.inv(Hs[0]), np.linalg.inv(Ps[0])
    rms = lambda m: np.sqrt(np.mean(ps.sd(m, rows) ** 2))  # noqa: E731
    assert rms(d) == pytest.approx(rms(c), rel=1e-6)
    corr = lambda m: m[0, 1] / np.sqrt(m[0, 0] * m[1, 1])  # noqa: E731
    assert abs(corr(d)) < 0.5 * abs(corr(c))


def test_the_displacement_ignores_how_the_reference_is_placed():
    ref = WATER * np.array([1, 1.01, 0.99])
    q, _ = np.linalg.qr(np.random.default_rng(9).normal(size=(3, 3)))
    V = ps.symmetric_space(["O", "H", "H"], WATER)
    assert V.shape == (9, 2)
    a, b = ps.displacement(WATER, ref, V), ps.displacement(WATER, ref @ q.T + 3.0, V)
    assert np.abs(b) == pytest.approx(np.abs(a), abs=1e-10)
    r = ps.distinct(PAIRS, V, WATER)
    assert len(r) == 1
    assert r[0][1] @ a == pytest.approx(ps.value(ref, (0, 1)) - ps.value(WATER, (0, 1)), abs=1e-4)


def test_the_tilt_puts_the_bond_at_theory_minus_the_offset_of_the_others(monkeypatch):
    npz = {"coords": WATER, "reference": WATER.copy(), "hessian_bohr": _hessian()}
    monkeypatch.setattr(ps, "pooled_errors", lambda level: {"H-O": {"errors_ang": {"me": [9.0], "a": [0.01], "b": [0.02, 0.03]}}})
    e, H, P = ps.residual("hf", "me", ["O", "H", "H"], PAIRS, TRI, npz)
    V = ps.symmetric_space(["O", "H", "H"], WATER)
    r = ps.distinct(PAIRS, V, WATER)[0][1]
    assert r @ e == pytest.approx(0.02)            # reference = theory, so the residual is minus the tilt
    a = ps.distinct(TRI, V, WATER)[0][1]
    assert abs(a @ e) < 1e-6                       # this surface does not couple the bond to the angle


def test_the_backend_the_script_asks_for_exists_for_both_levels():
    import paper_benchmark as pb
    pb._setup("hf")                                # what run() does first; it loads the PySCF backend
    from backend.registry import get_backend
    for method, basis in pb.LEVELS.values():
        b = get_backend("pyscf_hf")(elems=["O", "H", "H"], method=method, basis=basis)
        assert callable(b.run_hessian)


def _benzene():
    a = np.radians(60 * np.arange(6))
    ring = np.array([np.cos(a), np.sin(a), np.zeros(6)]).T
    return ["C"] * 6 + ["H"] * 6, np.vstack([1.39 * ring, 2.47 * ring])


def test_angles_fixed_by_symmetry_do_not_enter_the_matched_prior():
    elems, x = _benzene()
    pairs = [(i, (i + 1) % 6) for i in range(6)] + [(i, i + 6) for i in range(6)]
    V = ps.symmetric_space(elems, x)
    bonds, angles = ps.distinct(pairs, V, x), ps.distinct(ps.valence_angles(pairs, x), V, x)
    assert V.shape[1] >= 2 and len(bonds) >= 2
    if V.shape[1] == 2:                            # D6h in full: only the two lengths can change
        assert angles == [] and len(bonds) == 2
    rng = np.random.default_rng(0)
    for _ in range(5):
        a = rng.normal(size=(V.shape[1],) * 2)
        C = a @ a.T + np.eye(len(a))
        w, prec = ps.matched_diagonal(C, bonds, angles)
        got = np.sqrt(np.mean(ps.sd(np.linalg.inv(prec), bonds) ** 2))
        assert got == pytest.approx(np.sqrt(np.mean(ps.sd(C, bonds) ** 2)), rel=1e-6)
    print(V.shape[1], len(bonds), len(angles))
