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
    rows = [{**row, "key": "ammonia", "angle_error_deg": [3.0, 4.0], "angle_error_theory_deg": [1.0, 1.0], "angle_sd_deg": [1.0, 1.0]},
            {**row, "key": "propene", "angle_error_deg": [0.0], "angle_error_theory_deg": [2.0], "angle_sd_deg": [2.0]}]
    s = ps.summary(rows, "b3lyp")
    assert s["error_angle_deg"] == pytest.approx(np.sqrt(25 / 3)) and s["n_angles"] == 3
    assert s["prior_angle_deg"] == pytest.approx(np.sqrt(2.0))
    assert s["prior_ratio"] == pytest.approx(np.sqrt(2.0) / np.sqrt(50.0))
    assert s["error_angle_theory_deg"] == pytest.approx(np.sqrt(2.0))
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


def _toy(n, seed, truth, sizes=(1.0, 1.0, 1.0), couple=1.0):
    """n made-up molecules with a bond to H, another bond and an angle. ``truth``: "surface" (its
    correlations) or "none"; ``sizes``: true width over the surface's own, by kind."""
    rng = np.random.default_rng(seed)
    es, Hs, Ps, Js = [], [], [], []
    for _ in range(n):
        J = np.array([[1.0, 0, 0], [0, 1.0, 0], [20.0, 10.0, 50.0]]) * rng.uniform(0.8, 1.2, (3, 1))
        w = np.array([0.004, 0.004, 0.5]) * rng.uniform(0.7, 1.4, 3)
        R = np.eye(3) + couple * np.array([[0, 0.75, -0.6], [0.75, 0, -0.7], [-0.6, -0.7, 0]])
        A = np.linalg.inv(J)
        H, P = (np.linalg.inv(A @ (w[:, None] * r * w) @ A.T) for r in (R, np.eye(3)))
        s = w * np.array(sizes)
        q = np.linalg.cholesky(s[:, None] * (R if truth == "surface" else np.eye(3)) * s) @ rng.standard_normal(3)
        es.append(A @ q)
        Hs.append(H)
        Ps.append(P)
        Js.append(J)
    return es, Hs, Ps, Js, [np.array([0, 1, 3])] * n


def test_the_covariance_test_answers_on_correlation_alone():
    sizes = (0.4, 1.5, 2.0)                                                   # widths the surface has wrong by kind
    a, *more = [ps.correlation_test(*_toy(40, s, "surface", sizes), draws=40, seed=s) for s in range(1, 9)]
    b, *rest = [ps.correlation_test(*_toy(40, s, "none", sizes), draws=40, seed=s) for s in range(11, 19)]
    assert all(v["loglik_gain"] > 0 and v["p_if_diagonal"] < 0.05 for v in (a, *more))
    assert all(v["loglik_gain"] < 0 and v["p_if_surface"] < 0.05 for v in (b, *rest))
    # the check of the preferred prior itself refuses a right one in one case in twenty
    assert [v["answer"] for v in (a, *more)].count("yes") >= 6 and [v["answer"] for v in (b, *rest)].count("no") >= 6
    f = a["width_factors"]["surface"]
    assert [f[0], f[1], f[3]] == pytest.approx(sizes, rel=0.35) and f[2] == 1.0          # that kind is absent
    assert a["chances"]["surface"]["yes"] > 0.75 and a["chances"]["diagonal"]["no"] > 0.75 and sum(a["each"]) == pytest.approx(a["loglik_gain"], abs=1e-6)
    es, Hs, Ps, Js, kinds = _toy(10, 5, "surface")
    same = ps.correlation_test(es, Ps, Ps, Js, kinds, draws=60)               # one prior against itself
    assert same["answer"] == "undecided" and abs(same["loglik_gain"]) < 1e-6


def test_independent_errors_of_other_sizes_are_not_taken_for_correlation():
    """What the test of D-505 got wrong: 41 to 55% false preference in the reviewers' simulation."""
    sizes, hits, old = (0.3, 1.0, 3.0), 0, 0
    for seed in range(40):
        es, Hs, Ps, Js, kinds = _toy(12, 100 + seed, "none", sizes)
        a, b = ps.Scaled(Hs, Js, kinds), ps.Scaled(Ps, Js, kinds)
        data = [e[:, None] for e in es]
        hits += a.fit(a.moments(data)[0])[0] > b.fit(b.moments(data)[0])[0]
        old += ps.scaled_loglik(es, Hs)[0] > ps.scaled_loglik(es, Ps)[0]
    assert hits <= 6
    truth = [J.T @ np.diag(1 / np.array([0.0012, 0.004, 1.5]) ** 2) @ J for J in Js]
    out = ps.correlation_test(es, Hs, Ps, Js, kinds, {"t": truth}, draws=100)
    assert max(out["false_preference"].values()) <= 0.05 and len(out["false_preference"]) == 2
    assert out["p_if_diagonal"] == max(out["p_without_correlation"].values())


def test_errors_the_preferred_prior_cannot_describe_leave_the_question_open():
    es, Hs, Ps, Js, kinds = _toy(60, 7, "surface")
    rng = np.random.default_rng(8)
    burst = [e * (20.0 if i % 15 == 0 else 1.0) * rng.uniform(0.9, 1.1) for i, e in enumerate(es)]      # a few far too large
    out = ps.correlation_test(burst, Hs, Ps, Js, kinds, draws=100)
    assert out["p_fit"]["surface"] < 0.05 and out["p_fit"]["forces"] < 0.05 and out["answer"] == "undecided"
    assert ps.misfit(es, Hs, draws=300) > 0.05


def test_the_scaled_prior_is_the_one_it_says():
    es, Hs, Ps, Js, kinds = _toy(4, 11, "surface")
    c = ps.Scaled(Hs, Js, kinds)
    assert all(np.allclose(p, H, rtol=1e-9) for p, H in zip(c.precisions(np.ones(c.K)), Hs))
    s = np.array([2.0, 0.5, 1.0, 3.0])
    H = c.precisions(s)
    for h, H0, J in zip(H, Hs, Js):                                           # widths divided by the factor, correlations kept
        q, q0 = J @ np.linalg.inv(h) @ J.T, J @ np.linalg.inv(H0) @ J.T
        assert np.sqrt(np.diag(q)) == pytest.approx(np.sqrt(np.diag(q0)) / s[[0, 1, 3]], rel=1e-9)
        assert q[0, 1] / np.sqrt(q[0, 0] * q[1, 1]) == pytest.approx(q0[0, 1] / np.sqrt(q0[0, 0] * q0[1, 1]), rel=1e-9)
    M = c.moments([e[:, None] for e in es])[0]
    ll = lambda v: 0.5 * (sum(np.linalg.slogdet(h)[1] for h in c.precisions(v)) - v @ M @ v)  # noqa: E731
    assert s @ M @ s == pytest.approx(sum(e @ h @ e for e, h in zip(es, H)), rel=1e-9)
    best, at = c.fit(M)
    assert best == pytest.approx(ll(at), abs=1e-8)
    assert all(ll(at) >= ll(at * np.exp(d)) - 1e-9 for d in 0.05 * np.random.default_rng(0).normal(size=(20, 4)))


def test_the_kinds_of_coordinate():
    e = ["C", "H", "N", "S", "O"]
    assert [ps.kind(m, e) for m in ((0, 1), (0, 2), (0, 3), (1, 0, 2), (2, 0, 4), (2, 4))] == [0, 1, 2, 3, 4, 1]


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


def test_the_displacement_gives_the_reference_its_own_lengths_and_angles():
    elems, x = ["O", "H", "H"], WATER
    q, _ = np.linalg.qr(np.random.default_rng(9).normal(size=(3, 3)))
    V = ps.symmetric_space(elems, x)
    bonds, angles = ps.distinct(PAIRS, V, x), ps.distinct(TRI, V, x)
    assert V.shape == (9, 2) and len(bonds) == 1
    ref = _bent(ps.value(x, (0, 1)) + 0.0066, ps.angle(x, 1, 0, 2) - 9.0)          # as far as ammonia is at HF
    a, b = ps.displacement(x, ref, bonds, angles), ps.displacement(x, ref @ q.T + 3.0, bonds, angles)
    assert a == pytest.approx(b, abs=1e-10)
    assert bonds[0][1] @ a == pytest.approx(0.0066, abs=1e-9) and angles[0][1] @ a == pytest.approx(-9.0, abs=1e-6)


class _Water:
    """An anharmonic model of water: two Morse bonds, a harmonic angle and a coupling, with derivatives by differences."""
    D, A, R0, T0 = 0.2, 2.2, 0.95, 108.0

    def energy(self, x):
        r = [np.linalg.norm(x[j] - x[0]) for j in (1, 2)]
        a = np.radians(ps.angle(x, 1, 0, 2) - self.T0)
        y = [1 - np.exp(-self.A * (q - self.R0)) for q in r]
        return self.D * (y[0] ** 2 + y[1] ** 2) + 0.075 * a ** 2 + 0.12 * a * (sum(r) - 2 * self.R0)

    def _grad(self, x, h=1e-5):
        g = np.zeros(x.size)
        for i in range(x.size):
            d = np.zeros(x.size)
            d[i] = h
            d = d.reshape(x.shape)
            g[i] = (self.energy(x + d) - self.energy(x - d)) / (2 * h)
        return g

    def run_gradient(self, x):
        from types import SimpleNamespace
        x = np.asarray(x, float)
        return SimpleNamespace(energy=self.energy(x), gradient_bohr=self._grad(x) * ps.BOHR)

    def run_hessian(self, x, h=1e-4):
        from types import SimpleNamespace
        x, H = np.asarray(x, float), []
        for i in range(x.size):
            d = np.zeros(x.size)
            d[i] = h
            H.append((self._grad(x + d.reshape(x.shape)) - self._grad(x - d.reshape(x.shape))) / (2 * h))
        H = np.array(H) * ps.BOHR ** 2
        return SimpleNamespace(hessian_bohr=(H + H.T) / 2)


def _bent(r, deg):
    h = np.radians(deg / 2)
    return np.array([[0, 0, 0], [0, r * np.sin(h), r * np.cos(h)], [0, -r * np.sin(h), r * np.cos(h)]])


def test_the_tilted_surface_has_its_minimum_on_the_target_and_its_own_curvature():
    from scipy.optimize import minimize
    w, elems = _Water(), ["O", "H", "H"]
    x0 = _bent(w.R0, w.T0)
    y, H, miss = ps.tilted(w, elems, x0, w.run_hessian(x0).hessian_bohr, {"H-O": 0.02})
    r = np.linalg.norm(y[1] - y[0])
    assert r == pytest.approx(w.R0 - 0.02, abs=2e-5) and miss < 1e-4
    # E' is stationary there in the angle too: minimise E over the angle at that length
    best = minimize(lambda q: w.energy(_bent(r, q[0])), [w.T0], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-14})
    assert ps.angle(y, 1, 0, 2) == pytest.approx(best.x[0], abs=2e-3)
    # and the Hessian is E's at the new geometry with the tilt's own curvature: it lets the molecule turn freely
    turn = np.cross([1.0, 0, 0], y - y.mean(axis=0)).ravel()
    assert np.abs(H @ turn).max() < 1e-4 * np.abs(H).max()
    S = ps.symmetric_space(elems, y)
    r_row = ps.distinct(PAIRS, S, y)[0][1]
    k = 1 / (r_row @ np.linalg.inv(S.T @ H @ S) @ r_row)
    S0 = ps.symmetric_space(elems, x0)
    r0 = ps.distinct(PAIRS, S0, x0)[0][1]
    H0 = w.run_hessian(x0).hessian_bohr
    k0 = 1 / (r0 @ np.linalg.inv(S0.T @ H0 @ S0) @ r0)
    assert k > 1.05 * k0                                                # a shorter Morse bond is stiffer


def test_the_residual_and_its_priors():
    x = _bent(0.95, 108.0)
    e, P, J, kinds = ps.residual(["O", "H", "H"], PAIRS, TRI, {"coords": x, "reference": _bent(0.96, 108.0), "hessian_bohr": _hessian()}, 0.02)
    V = ps.symmetric_space(["O", "H", "H"], x)
    b, a = ps.distinct(PAIRS, V, x), ps.distinct(TRI, V, x)
    assert b[0][1] @ e == pytest.approx(0.01, abs=1e-6) and abs(a[0][1] @ e) < 1e-6
    assert set(P) == set(ps.CANDIDATES)
    # the surface's prior has Eq. (5)'s scale: the rms of the bond widths over all displacements is sigma_x
    w = ps.prior_widths(x, _hessian(), PAIRS, TRI, 0.02)
    H = V.T @ (_hessian() / ps.BOHR ** 2) @ V
    assert P["surface"] == pytest.approx(H * ps.KELVIN_PER_HARTREE / w["temperature_k"])
    # the baseline's: 20 mA for the bond and 1.5 deg for the angle, which do not overlap here
    c = np.linalg.inv(P["predicates"])
    assert ps.sd(c, b) == pytest.approx([0.02]) and ps.sd(c, a) == pytest.approx([1.5])


def test_a_molecules_offsets_come_from_the_others(monkeypatch):
    monkeypatch.setattr(ps, "pooled_errors", lambda level: {"H-O": {"errors_ang": {"me": [9.0], "a": [0.01], "b": [0.02, 0.03]}},
                                                            "O-O": {"errors_ang": {"me": [0.05]}}})
    assert ps.offsets_without("hf", "me") == {"H-O": pytest.approx(0.02)}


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


def test_random_forces_give_the_covariance_they_should():
    """Pushed's precision is the inverse covariance of H^-1 J' f, f independent with one size per kind; its
    likelihood is the Gaussian one, at its maximum; and it can be compared with Scaled's."""
    rng = np.random.default_rng(4)
    es, Hs, Ps, Js, kinds = _toy(30, 9, "none")
    c, s = ps.Pushed(Hs, Js, kinds), np.array([0.3, 2.0, 1.0, 0.01])
    H, J = Hs[0], Js[0]
    moves = np.linalg.solve(H, J.T @ (s[[0, 1, 3]][:, None] * rng.standard_normal((3, 400000))))
    assert np.linalg.inv(c.precisions(s)[0]) == pytest.approx(np.cov(moves), rel=0.02, abs=2e-3 * np.cov(moves).max())
    top, f = c.fit(c.moments([e[:, None] for e in es])[0])

    def loglik(precs):
        return sum(0.5 * (np.linalg.slogdet(P)[1] - e @ P @ e) for P, e in zip(precs, es))
    assert top == pytest.approx(loglik(c.precisions(f)), abs=1e-6)
    assert all(loglik(c.precisions(f * np.array(q))) < top for q in ((1.05, 1, 1, 1), (1, 0.95, 1, 1), (1, 1, 1, 1.05), (1, 1, 1, 0.95)))
    b = ps.Scaled(Hs, Js, kinds)
    v, g = b.fit(b.moments([e[:, None] for e in es])[0])
    assert v == pytest.approx(loglik(b.precisions(g)), abs=1e-6)              # both leave out the same constant


def test_the_whole_test_runs_and_repeats_without_the_outliers(tmp_path):
    """Made-up errors for five real reference molecules with a made-up surface, through the files the run writes."""
    from dev.offset_references import CALIBRATION_RE
    from backend.quantum import _detect_bonds
    rng, rows = np.random.default_rng(1), []
    for m in CALIBRATION_RE:
        if m.key not in ("ammonia", "dioxirane", "difluoromethane", "hydrogen_isocyanide", "vinyl_alcohol"):
            continue
        elems, ref = list(m.elems), np.asarray(m.geometry, float)
        pairs = [(int(i), int(j)) for i, j in _detect_bonds(ref, elems)]
        tri = ps.valence_angles(pairs, ref)
        V = ps.symmetric_space(elems, ref)
        x = ref + (V @ rng.normal(0, 0.003, V.shape[1])).reshape(-1, 3)
        q = np.array([ps.bond_row(x, *p) for p in pairs] + [ps.angle_row(x, a) / 30 for a in tri])
        H = (3.0 * q.T @ q + 0.3 * np.eye(x.size)) * ps.BOHR ** 2
        np.savez(tmp_path / f"hf_{m.key}_shape.npz", coords=x, reference=ref, hessian_bohr=H, coords_theory=x)
        rows.append({"key": m.key, "pairs": pairs, "angles": tri, "sigma_x_ang": 0.02, **ps.prior_widths(x, H, pairs, tri, 0.02)})
    assert len(rows) == 5
    out = ps.shape_test(rows, "hf", tmp_path, draws=40)
    assert set(out["repeats"]) == {"without the largest share", "without ammonia and dioxirane"}
    rest = ps.shape_test([r for r in rows if r["key"] not in ps.OUTLIERS], "hf", tmp_path, draws=40)
    got = out["repeats"]["without ammonia and dioxirane"]
    assert got["loglik_gain"] == pytest.approx(rest["loglik_gain"], abs=1e-6) and got["over_forces"] == pytest.approx(rest["over_forces"], abs=1e-6)
    assert out["directions"] > rest["directions"] and out["answer"] in ps.ANSWERS and "without ammonia and dioxirane" not in rest["repeats"]
    assert set(out["as_used"]) == {"surface", "predicates"} and all(0 < v["p_fit"] <= 1 for v in out["as_used"].values())
    assert set(out["false_preference"]) == {"the fitted diagonal prior", "independent, sizes of Table 3", "independent, one size for bonds"}
    assert abs(out["gain_in_radians"] - out["loglik_gain"]) < 5


def _pushed(n, couple, draws, seeds):
    """The answers for errors made by random forces through the toy's own Hessians."""
    Hs, Js = (_toy(n, 40, "surface", couple=couple)[i] for i in (1, 3))
    kinds, bonds = [np.array([0, 1, 3])] * n, [((0, 1), np.array([1.0, 0, 0])), ((0, 2), np.array([0, 1.0, 0]))]
    Ps = [ps.matched_diagonal(np.linalg.inv(H), bonds, [((1, 0, 2), J[2])])[1] for H, J in zip(Hs, Js)]
    truth = ps.Pushed(Hs, Js, kinds).precisions(np.array([200.0, 300.0, 1.0, 2.0]))
    for seed in seeds:
        es = [d[:, 0] for d in ps.draws_from(truth, 1.0, 1, np.random.default_rng(seed))]
        yield ps.correlation_test(es, Hs, Ps, Js, kinds, draws=draws, seed=seed)


def test_the_gain_in_radians_is_the_same_test_with_angles_in_radians():
    """The units matter only where an angle depends on the other coordinates, as in a ring."""
    es, Hs, Ps, Js, _ = _toy(12, 3, "surface")
    Js, kinds = [np.vstack([J, 18.0 * J[1] + 0.5 * J[2]]) for J in Js], [np.array([0, 1, 3, 4])] * 12
    a = ps.correlation_test(es, Hs, Ps, Js, kinds, draws=5)
    b = ps.correlation_test(es, Hs, Ps, [np.diag([1.0, 1.0, np.pi / 180, np.pi / 180]) @ J for J in Js], kinds, draws=5)
    assert a["gain_in_radians"] == pytest.approx(b["loglik_gain"], abs=1e-4) and abs(a["gain_in_radians"] - a["loglik_gain"]) > 2e-3


def test_errors_from_random_forces_are_not_taken_for_the_inverse_hessian():
    """D-512: they are correlated by the same Hessian, so they beat "no correlation"; "yes" needs more."""
    every = list(_pushed(60, 1.0, 40, range(4)))
    assert all(o["loglik_gain"] > 0 > o["over_forces"] and o["p_if_diagonal"] < 0.05 for o in every)
    answers = [o["answer"] for o in every]
    assert answers.count("correlated") >= 3 and "yes" not in answers
    c = every[-1]["chances"]
    assert set(c) == {"surface", "diagonal", "forces"} and all(sum(v.values()) == pytest.approx(1) and set(v) == set(ps.ANSWERS) for v in c.values())
    assert c["forces"]["yes"] <= 0.1 < 0.6 < c["forces"]["correlated"]
    # the chances use the same 5% points as the answer
    for o in every:
        at = o["five_percent"]
        assert (o["loglik_gain"] > at["diagonal"]) == (o["p_if_diagonal"] < 0.05) and o["over_forces"] < at["forces"] < 5.0 and at["forces"] > -200.0
    # weaker couplings: now the surface passes its own check too, and only the third competitor stands between it and "yes"
    weak = list(_pushed(60, 0.3, 30, (0, 2)))
    assert all(o["p_fit"]["surface"] >= 0.05 and o["p_if_diagonal"] < 0.05 and o["over_forces"] < 0 for o in weak)
    assert [o["answer"] for o in weak] == ["correlated"] * 2


def test_the_rows_of_table_3():
    assert [ps.table_3_kind(*p) for p in (("H", "C"), ("O", "H"), ("C", "C"), ("O", "C"), ("F", "C"), ("C", "Cl"), ("S", "C"), ("O", "O"), ("N", "N"))] == \
        ["to hydrogen"] * 2 + ["C-C, C-N, C-O"] * 2 + ["C-F, C-Cl"] * 2 + ["C-S", "other", "other"]


def test_the_width_column_is_the_priors_own_beside_the_offsets_error(tmp_path, monkeypatch):
    """Vinyl alcohol with stated force constants: each distinct bond once, its width over the
    symmetric displacements, and theory less offset less reference."""
    from dev.offset_references import CALIBRATION_RE
    m = next(m for m in CALIBRATION_RE if m.key == "vinyl_alcohol")
    name, elems, ref = m.key, list(m.elems), np.asarray(m.geometry, float)
    from backend.quantum import _detect_bonds
    pairs = [(int(i), int(j)) for i, j in _detect_bonds(ref, elems)]
    tri = ps.valence_angles(pairs, ref)
    k = {p: 2.0 + i for i, p in enumerate(pairs)}                                                          # Ha/A^2, all different
    H = sum(k[p] * np.outer(ps.bond_row(ref, *p), ps.bond_row(ref, *p)) for p in pairs) \
        + sum(1e-3 * np.outer(ps.angle_row(ref, a), ps.angle_row(ref, a)) for a in tri)
    n = np.cross(ref[1] - ref[0], ref[2] - ref[0])
    out = np.tile(n / np.linalg.norm(n), (len(ref), 1)) * np.array([1.0 if i == pairs[0][0] else -1 / 3 for i in range(len(ref))])[:, None]
    H = (H + 0.1 * np.outer(out.ravel(), out.ravel())) * ps.BOHR ** 2                                      # and out of the plane
    theory = ref.copy()
    theory[pairs[0][1]] += 0.013 * (ref[pairs[0][1]] - ref[pairs[0][0]]) / np.linalg.norm(ref[pairs[0][1]] - ref[pairs[0][0]])
    np.savez(tmp_path / f"hf_{name}_shape.npz", coords=ref, reference=ref, hessian_bohr=H, coords_theory=theory)
    row = {"key": name, "pairs": pairs, "temperature_k": 300.0}
    from backend.spectral.bond_offset_tilt import bond_class
    classes = sorted({bond_class(elems[i], elems[j]) for i, j in pairs})
    monkeypatch.setattr(ps, "offsets_without", lambda level, key: {c: 0.002 for c in classes[:2]})          # the third class has no other molecule
    got = ps.bond_widths([row], "hf", tmp_path)
    want = [p for p in pairs if bond_class(elems[p[0]], elems[p[1]]) in classes[:2]]
    assert len(got) == len(want) < len(pairs)
    for (what, width, err), p in zip(got, want):
        assert what == ps.table_3_kind(elems[p[0]], elems[p[1]])
        assert width == pytest.approx(1e3 * np.sqrt(300.0 / ps.KELVIN_PER_HARTREE / k[p]), rel=0.02)
        assert err == pytest.approx(1e3 * (np.linalg.norm(theory[p[0]] - theory[p[1]]) - np.linalg.norm(ref[p[0]] - ref[p[1]])) - 2.0, abs=1e-6)
    assert got[want.index(pairs[0])][2] == pytest.approx(11.0, abs=1e-6)
    lines = ps.width_lines([("to hydrogen", 3.0, -1.0), ("to hydrogen", 4.0, 7.0), ("C-S", 1.0, 9.0)])
    assert "to hydrogen (2) 3.5, 5.0; C-S (1) 1.0, 9.0" in lines[0] and lines[1].endswith("3 bonds: -0.50")
