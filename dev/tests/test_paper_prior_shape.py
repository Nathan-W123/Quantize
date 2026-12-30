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
    assert s["error_ratio"] == pytest.approx(s["error_angle_deg"] / s["error_bond_ma"]) != pytest.approx(1, abs=0.5)
    # Sec. 4.2's round numbers: the angles of the uncorrected minimum, with and without the two known outliers
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
    assert s["round"] == {"without ammonia and dioxirane": (pytest.approx(rms(ps.errors_after_offsets("b3lyp", ["propene"]))), 2.0),
                          "all": (pytest.approx(s["error_bond_ma"]), pytest.approx(np.sqrt(2.0)))}


def test_the_matched_prior_keeps_the_average_widths_and_drops_the_correlations():
    C = np.array([[1.0, 0.85, -0.5], [0.85, 1.0, -0.6], [-0.5, -0.6, 1.5]])
    rows = [((0, 1), np.array([1.0, 0, 0])), ((0, 2), np.array([0, 1.0, 0]))]
    d = np.linalg.inv(ps.matched_diagonal(C, rows, [((1, 0, 2), np.array([20.0, 10.0, 50.0]))])[1])
    rms = lambda m: np.sqrt(np.mean(ps.sd(m, rows) ** 2))  # noqa: E731
    assert rms(d) == pytest.approx(rms(C), rel=1e-6)
    corr = lambda m: m[0, 1] / np.sqrt(m[0, 0] * m[1, 1])  # noqa: E731
    assert abs(corr(d)) < 0.5 * abs(corr(C))


# -- the strength of the correlations (D-514) --------------------------------------------

def _toy(n, seed):
    """(widths, correlations, kinds) of n made-up molecules: a bond to H, two other bonds, an angle."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        a = rng.normal(size=(4, 4)) + 1.2 * np.array([[1, 1, 0, -1]] * 4)
        S = a.T @ a + 0.5 * np.eye(4)
        d = np.sqrt(np.diag(S))
        out.append((np.array([0.004, 0.004, 0.005, 0.5]) * rng.uniform(0.7, 1.4, 4), S / np.outer(d, d), np.array([0, 1, 1, 3])))
    return tuple(zip(*out))


def _errors(toy, t, factors, rng):
    w, R, k = toy
    return [np.linalg.cholesky(ps.powered(r, t)) @ rng.standard_normal(4) * v * np.array(factors)[q] for v, r, q in zip(w, R, k)]


def test_the_strength_is_found_whatever_the_widths():
    toy, factors = _toy(60, 1), (0.3, 1.0, 1.0, 4.0, 1.0)
    w, R, k = toy
    for t in (0.0, 1.0, 2.0):
        out = ps.strength(_errors(toy, t, factors, np.random.default_rng(3)), w, R, k, draws=100)
        assert abs(out["t"] - t) < 0.4 and out["interval"][0] <= t <= out["interval"][1] and out["interval"][1] - out["interval"][0] < 1.2
        assert [out["factors"][ps.KINDS[i]] for i in (0, 1, 3)] == pytest.approx([0.3, 1.0, 4.0], rel=0.3) and out["factors"][ps.KINDS[2]] == 1.0
        assert [n for n, p in out["p"].items() if p >= 0.05] == [list(out["p"])[int(t)]]
    assert out["coordinates"] == 240 and out["counts"] == {ps.KINDS[0]: 60, ps.KINDS[1]: 120, ps.KINDS[3]: 60}
    # with the truth known, the estimate sits near it and tells the two ends apart
    for t, (n, (low, mid, high)) in enumerate(out["if"].items()):
        assert abs(mid - t) < 0.2 and low <= mid <= high and min(out["rules_out"][n].values()) > 0.9 and n not in out["rules_out"][n]


def test_the_interval_is_cut_at_five_percent_under_each_t():
    """The printed interval against the same test written out: p at every t from draws at that very t."""
    toy = _toy(20, 4)
    w, R, k = toy
    e = _errors(toy, 1.0, np.ones(5), np.random.default_rng(8))
    out, model, rng = ps.strength(e, w, R, k, draws=200), ps.Strength(R, k, w), np.random.default_rng(20261230)
    ll = model.fit([(x / v)[:, None] for x, v in zip(e, w)])[0][0]
    p = []
    for i in range(len(model.T)):
        s = model.fit(model.draws(i, 200, rng))[0]
        p.append((1 + np.sum(s.max(axis=1) - s[:, i] >= ll.max() - ll[i] - 1e-9)) / 201)
    inside = model.T[np.array(p) >= 0.05]
    assert out["interval"] == (inside.min(), inside.max()) and [out["p"][n] for n in model.CASES] == pytest.approx([p[i] for i in model.CASES.values()])
    assert out["t"] == model.T[np.argmax(ll)] and out["factors"][ps.KINDS[0]] == pytest.approx(model.fit([(x / v)[:, None] for x, v in zip(e, w)])[1][0, np.argmax(ll), 0])


def test_only_bonds_with_a_certain_reference_can_be_asked_for():
    from dev.offset_references import CALIBRATION_RE
    m = next(m for m in CALIBRATION_RE if m.key == "imidazole")
    x, e = np.asarray(m.geometry), list(m.elems)
    from backend.quantum import _detect_bonds
    pairs = [(int(i), int(j)) for i, j in _detect_bonds(x, e)]
    tri = ps.valence_angles(pairs, x)
    q = np.array([ps.bond_row(x, *p) for p in pairs] + [ps.angle_row(x, a) / 30 for a in tri])
    npz = {"coords": x, "reference": x, "hessian_bohr": (3.0 * q.T @ q + 0.3 * np.eye(x.size)) * ps.BOHR ** 2}
    sure = ps.certain("imidazole")
    every, some = (ps.coordinates(e, pairs, tri, npz, 0.02, only=o) for o in (None, sure))
    bonds = lambda got: sum(got[3] < 3)  # noqa: E731
    assert bonds(every) == len(pairs) == 9 and bonds(some) == len(sure) == 2 and sum(some[3] > 2) == sum(every[3] > 2)
    assert some[2] == pytest.approx(some[2].T) and np.diag(some[2]) == pytest.approx(np.ones(len(some[2])))


def test_the_last_row_of_table_5_counts_what_its_own_truth_rules_out(monkeypatch):
    """With draws of a known case in its place, the row must be that case's."""
    toy = _toy(40, 1)
    w, R, k = toy
    monkeypatch.setattr(ps, "followed", lambda R, kinds, factors, n, rng: np.linalg.cholesky(ps.powered(R, 2)) @ rng.standard_normal((len(R), n)))
    got = ps.strength(_errors(toy, 1.0, np.ones(5), np.random.default_rng(3)), w, R, k, draws=200)["rules_out"]
    row, same = got["only the angles follow the surface"], got["independent forces"]
    assert row["independent forces"] < 0.12 and same["inverse Hessian"] > 0.5
    assert all(row[n] == pytest.approx(v, abs=0.1) for n, v in same.items())
    out = ps.strength(_errors(toy, 1.0, np.ones(5), np.random.default_rng(3)), w, R, k, draws=200)
    assert out["by_construction"] == pytest.approx(out["if"]["independent forces"], abs=0.31) and out["if"]["inverse Hessian"][1] < 1.4


def test_the_angles_that_follow_by_construction_do_so_with_the_fitted_factors(monkeypatch):
    toy, seen = _toy(40, 1), []
    w, R, k = toy
    real = ps.followed
    monkeypatch.setattr(ps, "followed", lambda R, kinds, factors, n, rng: seen.append(factors) or real(R, kinds, factors, n, rng))
    out = ps.strength(_errors(toy, 1.0, np.array([0.3, 2.0, 1.0, 0.7, 1.0]), np.random.default_rng(3)), w, R, k, draws=20)
    assert len(seen) == 40 and all(f == pytest.approx(list(out["factors"].values())) for f in seen) and max(seen[0]) > 2 * min(seen[0])


def test_each_repeat_changes_the_one_thing_it_names(tmp_path, monkeypatch):
    keys, rows = ("ammonia", "dioxirane", "allene", "imidazole", "pyrrole"), []
    for i, key in enumerate(keys):
        np.savez(tmp_path / f"hf_{key}_shape.npz", which=i)
        rows.append({"key": key, "pairs": [(0, 1)], "angles": [], "sigma_x_ang": 0.02})
    monkeypatch.setattr(ps, "coordinates", lambda elems, pairs, tri, npz, s, euclidean=False, only=None: (
        [(keys[int(npz["which"])], euclidean, only)], np.array([0.5]), np.eye(1), np.array([0])))
    monkeypatch.setattr(ps, "strength", lambda e, w, R, k, draws, common=True: {"got": [q[0] for q in e], "width": w[0][0], "common": common})
    out = ps.strength_test(rows, "hf", tmp_path)
    named = lambda ks, **kw: [(k, kw.get("euclidean", False), ps.certain(k) if kw.get("sure") else None) for k in ks]  # noqa: E731
    rest = keys[2:]
    same = {"molecules": 3, "got": named(rest), "width": 0.5, "common": True}
    assert {k: v for k, v in out.items() if k != "repeats"} == same
    assert out["repeats"] == {
        "with ammonia and dioxirane": {**same, "molecules": 5, "got": named(keys)}, "another choice of angles": {**same, "got": named(rest, euclidean=True)},
        "one width for each kind": {**same, "width": 1.0}, "no common error of the angles": {**same, "common": False},
        "without bonds of an uncertain reference": {**same, "got": named(rest, sure=True)}, "without allene": {**same, "molecules": 2, "got": named(rest[1:])}}
    assert ps.certain("imidazole") is not None


def test_a_common_error_of_the_angles_does_not_move_t():
    """D-518: angles of every kind off by the same amount. The test without the free common error is misled by it."""
    toy = _toy(60, 1)
    w, R, k = toy
    e = _errors(toy, 2.0, np.ones(5), np.random.default_rng(3))
    off = [x + np.array([0, 0, 0, 0.7]) for x in e]                          # degrees, more than the angles' own spread
    a, b, c = (ps.strength(x, w, R, k, draws=100, common=q) for x, q in ((e, True), (off, True), (off, False)))
    assert (a["t"], a["interval"], a["p"], a["factors"]) == (b["t"], b["interval"], b["p"], pytest.approx(b["factors"]))
    assert b["common_deg"][ps.KINDS[3]] - a["common_deg"][ps.KINDS[3]] == pytest.approx(0.7) and abs(a["common_deg"][ps.KINDS[3]]) < 0.2
    assert b["interval"][0] <= 2.0 <= b["interval"][1] and c["interval"][1] < 2.0 and c["common_deg"] == {}
    few = ps.Strength(R[:2], k[:2], w[:2])                                   # two angles cannot show an error in common
    assert few.shifted == [] and ps.Strength(R[:3], k[:3], w[:3]).shifted == [3]


def test_the_powers_of_the_correlations_are_the_three_cases():
    R = np.asarray(_toy(1, 3)[1][0])
    assert ps.powered(R, 0) == pytest.approx(np.eye(4), abs=1e-12) and ps.powered(R, 1) == pytest.approx(R, abs=1e-12)
    # 2: unit forces in each coordinate, in units of its width, move the minimum of z' R^-1 z / 2 by R f
    e = R @ np.random.default_rng(1).standard_normal((4, 200000))
    assert np.corrcoef(e) == pytest.approx(ps.powered(R, 2), abs=0.01)
    assert {n: ps.Strength.T[i] for n, i in ps.Strength.CASES.items()} == pytest.approx({"independent errors": 0, "inverse Hessian": 1, "independent forces": 2})


def test_the_interval_covers_the_truth_as_often_as_it_says_and_does_not_depend_on_the_widths():
    toy = _toy(12, 2)
    w, R, k = toy
    model, rng = ps.Strength(R, k, w), np.random.default_rng(5)
    null = np.sort(2 * (lambda ll: ll.max(axis=1) - ll[:, 8])(model.fit(model.draws(8, 2000, rng))[0]))
    cut = null[1900]
    sets = [d * np.array((0.2, 3.0, 1.0, 10.0, 1.0))[q][:, None] for d, q in zip(model.draws(8, 2000, np.random.default_rng(6)), k)]
    ll = model.fit(sets)[0]
    assert np.mean(2 * (ll.max(axis=1) - ll[:, 8]) <= cut) == pytest.approx(0.95, abs=0.015)
    es = [d[:, 0] * v for d, v in zip(sets, w)]
    a, b = (ps.strength(e, w, R, k, draws=30) for e in (es, [e * np.array((5.0, 5.0, 5.0, 0.1)) for e in es]))
    assert (a["t"], a["interval"], a["p"]) == (b["t"], b["interval"], b["p"])


def test_the_likelihood_is_the_gaussian_one_at_its_best_factors():
    from scipy.optimize import minimize
    w, R, k = _toy(6, 4)
    z = [np.random.default_rng(7 + i).standard_normal(4) for i in range(6)]
    model = ps.Strength(R, k, w)
    ll, f, m = model.fit([e[:, None] for e in z])

    def direct(i, factors, common):
        W = [np.diag(factors[np.searchsorted(model.use, q)]) for q in k]
        t = model.T[i]
        S = [v @ ps.powered(r, t) @ v for v, r in zip(W, R)]
        left = [e - np.array([0, 0, 0, common / v[3]]) for e, v in zip(z, w)]
        return -0.5 * sum(e @ np.linalg.solve(c, e) + np.linalg.slogdet(c)[1] for c, e in zip(S, left))
    both = [direct(i, f[0, i], m[0, i, 0]) for i in (0, 9, 30)]
    assert np.diff(both) == pytest.approx(np.diff(ll[0, [0, 9, 30]]), abs=1e-8)
    for i, top in zip((0, 9, 30), both):
        best = minimize(lambda v: -direct(i, np.exp(v[:3]), v[3]), np.zeros(4), method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 9000, "maxfev": 9000})
        assert -best.fun == pytest.approx(top, abs=1e-6)
    assert model.shifted == [3] and ps.Strength(R, k).fit([e[:, None] for e in z])[0].max() < ll.max()          # the common error is worth something


def test_angles_that_only_follow_the_surface_have_its_own_angle_errors():
    """Bonds off independently; then the angles of the minimum of z' R^-1 z / 2 - f'z at those bonds."""
    w, R, k = _toy(1, 9)
    R, k, f = R[0], k[0], np.array([0.5, 2.0, 1.0, 0.0, 1.0])
    e = ps.followed(R, k, f, 5, np.random.default_rng(1))                    # no forces of their own
    assert (np.linalg.inv(R) @ e)[3] == pytest.approx(np.zeros(5), abs=1e-12)
    many = ps.followed(R, k, np.ones(5), 200000, np.random.default_rng(2))
    assert np.cov(many)[:3, :3] == pytest.approx(np.eye(3), abs=0.02)
    # the angle's own scatter at given bonds is that of a unit force on a spring of its stiffness
    K = np.linalg.inv(R)
    left = many[3] + K[3, :3] @ many[:3] / K[3, 3]
    assert left.std() == pytest.approx(1 / np.sqrt(K[3, 3]), rel=0.02)
    assert np.array_equal(ps.followed(R[:2, :2], k[:2], np.ones(5), 3, np.random.default_rng(3)), np.random.default_rng(3).standard_normal((2, 3)))


def test_forces_through_the_hessian_keep_the_widths_and_raise_t():
    w, R, k = _toy(30, 9)
    mild = [0.6 * np.eye(4) + 0.4 * r for r in R]                            # couplings for which such forces exist
    e = ps.pushed(mild[0], 200000, np.random.default_rng(1))
    C = np.cov(e)
    assert np.diag(C) == pytest.approx(np.ones(4), rel=0.02)
    F = np.linalg.inv(mild[0]) @ C @ np.linalg.inv(mild[0])                  # the forces themselves are independent
    assert np.abs(F - np.diag(np.diag(F))).max() < 0.03 * np.diag(F).max()
    out = ps.strength([x[:, 0] for x in (ps.pushed(r, 1, np.random.default_rng(i)) for i, r in enumerate(mild))], [np.ones(4)] * 30, mild, k, draws=60)
    assert out["through_forces"][1] == pytest.approx(2, abs=0.35) and out["by_construction"][1] < out["through_forces"][1]


def test_the_chosen_bonds_and_angles_fix_every_displacement_once():
    C = np.diag([1.0, 1.0, 1.0, 4.0])
    rows = np.array([[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.01], [1, 1, 0, 0.1], [0, 0, 0.5, 2.0], [1, 0, 0, 1.0]])
    assert ps.independent(rows, 3, C) == [0, 1, 2, 4]                        # the angle the bonds settle least
    assert ps.independent(rows, 2, np.eye(4)) == [0, 1, 2, 4]
    assert ps.independent(np.vstack([rows[0], 2 * rows[0], rows[1:]]), 4, C) == [0, 2, 3, 5]      # a bond that repeats another
    with pytest.raises(ValueError, match="do not fix"):
        ps.independent(rows[:4, :], 3, np.diag([1.0, 1, 1, 1e-12]))


def test_the_errors_and_widths_of_the_chosen_coordinates():
    x, elems = _bent(0.95, 108.0), ["O", "H", "H"]
    npz = {"coords": x, "reference": _bent(0.96, 105.0), "hessian_bohr": _hessian()}
    e, w, R, k = ps.coordinates(elems, PAIRS, TRI, npz, 0.02)
    assert e == pytest.approx([-0.01, 3.0]) and list(k) == [0, 3]
    V = ps.symmetric_space(elems, x)
    lam = ps.KELVIN_PER_HARTREE / ps.prior_widths(x, _hessian(), PAIRS, TRI, 0.02)["temperature_k"]
    C = np.linalg.inv(lam * V.T @ (_hessian() / ps.BOHR ** 2) @ V)
    b, a = ps.distinct(PAIRS, V, x), ps.distinct(TRI, V, x)
    assert w == pytest.approx([*ps.sd(C, b), *ps.sd(C, a)])
    assert R[0, 1] == pytest.approx(b[0][1] @ C @ a[0][1] / w[0] / w[1]) and np.diag(R) == pytest.approx([1, 1])


def test_the_whole_test_runs_through_the_files_and_leaves_the_outliers_to_a_repeat(tmp_path):
    """Made-up errors for five real reference molecules with a made-up surface."""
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
    out = ps.strength_test(rows, "hf", tmp_path, draws=30)
    assert out["molecules"] == 3 and set(out["repeats"]) == {"with ammonia and dioxirane", "another choice of angles", "one width for each kind",
                                                              "no common error of the angles", "without allene", "without bonds of an uncertain reference"}
    assert out["repeats"]["no common error of the angles"]["common_deg"] == {} != out["common_deg"]
    everything = out["repeats"]["with ammonia and dioxirane"]
    assert everything["molecules"] == 5 and everything["coordinates"] == sum(ps.symmetric_space(list(m.elems), m.geometry).shape[1] for m in CALIBRATION_RE
                                                                             if m.key in [r["key"] for r in rows])
    assert out["repeats"]["one width for each kind"]["factors"] != out["factors"]
    assert 0 <= out["interval"][0] <= out["t"] <= out["interval"][1] <= 3


def test_the_class_widths_are_the_errors_the_offsets_leave(monkeypatch):
    monkeypatch.setattr(ps, "pooled_errors", lambda level: {"C-H": {"errors_ang": {"a": [0.01], "b": [0.02, 0.03]}}, "H-O": {"errors_ang": {"a": [0.01], "b": [0.04]}},
                                                            "O-O": {"errors_ang": {"a": [0.05]}}})
    want = np.array([0.01 - 0.025, 0.01, 0.02, -0.03, 0.03])
    assert ps.class_widths("hf") == {"to hydrogen": pytest.approx(np.sqrt(np.mean(want ** 2)))}


def test_the_kinds_of_coordinate():
    e = ["C", "H", "N", "S", "O"]
    assert [ps.kind(m, e) for m in ((0, 1), (0, 2), (0, 3), (1, 0, 2), (2, 0, 4), (2, 4))] == [0, 1, 2, 3, 4, 1]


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
    offset = [p for p in pairs if bond_class(elems[p[0]], elems[p[1]]) in classes[:2]]
    want = [p for p in offset if frozenset(p) in ps.certain(name)]            # C=C and a C-H are printed with more than 0.5 mA
    assert len(got) == len(want) < len(offset) < len(pairs)
    for (what, width, err), p in zip(got, want):
        assert what == ps.table_3_kind(elems[p[0]], elems[p[1]])
        assert width == pytest.approx(1e3 * np.sqrt(300.0 / ps.KELVIN_PER_HARTREE / k[p]), rel=0.02)
        assert err == pytest.approx(1e3 * (np.linalg.norm(theory[p[0]] - theory[p[1]]) - np.linalg.norm(ref[p[0]] - ref[p[1]])) - 2.0, abs=1e-6)
    monkeypatch.setattr(ps, "certain", lambda key: {frozenset(p) for p in pairs})
    assert ps.bond_widths([row], "hf", tmp_path)[offset.index(pairs[0])][2] == pytest.approx(11.0, abs=1e-6)
    lines = ps.width_lines([("to hydrogen", 3.0, -1.0), ("to hydrogen", 4.0, 7.0), ("C-S", 1.0, 9.0)])
    assert "to hydrogen (2) 3.5, 5.0; C-S (1) 1.0, 9.0" in lines[0] and lines[1].endswith("3 bonds: -0.50")


def test_a_level_without_shipped_offsets_builds_its_own_from_the_same_pool(tmp_path, monkeypatch):
    """At HF/6-31G under another name the pool's own classes must be the shipped ones: same molecules, same
    rule. The minima are the reference shapes with the shipped errors put into their bonds."""
    import paper_benchmark as pb
    from dev.validation_references import VALIDATION_SET
    monkeypatch.setattr(ps, "OTHER_LEVELS", {"alt": ("hf", "6-31g", 0.02)})
    monkeypatch.setattr(ps, "POOL", {})
    method, basis, sigma_x, _ = ps.setup("alt")
    assert (method, basis, sigma_x) == ("hf", "6-31g", 0.02) and "alt" not in pb.LEVELS
    mols = ps.pool()
    assert {m.key for m in mols} >= {"water", "ozone", "pyrrole"} and not {m.key for m in mols} & {m.key for m in VALIDATION_SET}
    for m in mols:
        ref = np.asarray(m.equilibrium_geometry if m.equilibrium_geometry is not None else m.geometry, float)
        (tmp_path / f"alt_{m.key}_minimum.json").write_text(json.dumps({"coords": (1.01 * ref).tolist()}))       # every bond 1% long
    got = ps.own_pool("alt", tmp_path)
    shipped = ps.pooled_errors("hf")
    assert ps.pooled_errors("alt") is got and set(got) >= set(shipped)
    water = next(m for m in mols if m.key == "water")
    r = np.asarray(water.equilibrium_geometry, float)
    assert got["H-O"]["errors_ang"]["water"] == pytest.approx([0.01 * np.linalg.norm(r[1] - r[0])], rel=1e-6)
    assert set(shipped["H-O"]["errors_ang"]) <= set(got["H-O"]["errors_ang"])
    assert {k: len(v) for k, v in shipped["C-C"]["errors_ang"].items()} == {k: len(v) for k, v in got["C-C"]["errors_ang"].items() if k in shipped["C-C"]["errors_ang"]}
    (tmp_path / "alt_ozone_minimum.json").unlink()
    with pytest.raises(SystemExit, match="no minimum yet of ozone"):
        ps.own_pool("alt", tmp_path)
