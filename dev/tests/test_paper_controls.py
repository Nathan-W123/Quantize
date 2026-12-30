"""The added analyses (D-502) against cases with a known answer."""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(_ROOT / ".github"), str(_ROOT), str(_ROOT / "scripts")) if p not in sys.path]

import paper_benchmark as pb  # noqa: E402
import paper_controls as pc  # noqa: E402
import paper_figures as pf  # noqa: E402
import paper_prior_shape as ps  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

MASS = {"C": 12.0, "O": 15.99491462, "H": 1.00782503, "D": 2.01410178, "13C": 13.00335484}
TRUE = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.205], [0.94, 0.0, -0.58], [-0.94, 0.0, -0.58]])


def _constants(x, masses):
    from backend.spectral.centrifugal_distortion import rotational_constants_mhz
    return np.array([rotational_constants_mhz(x, m) for m in masses])


def _surface(x):
    """A stiff symmetric quadratic: bonds, angles, a coupling between them, and the plane."""
    rows = [1.0 * ps.bond_row(x, *b) for b in ((0, 1), (0, 2), (0, 3))]
    rows += [0.01 * ps.angle_row(x, a) for a in ((1, 0, 2), (1, 0, 3), (2, 0, 3))]
    rows += [2.0 * ps.bond_row(x, 0, 1) + 0.015 * ps.angle_row(x, (2, 0, 3))]
    out = np.zeros(12)
    out[1::3] = (1.0, -0.4, -0.3, -0.3)
    return sum(np.outer(r, r) for r in rows) + np.outer(out, out) * 0.1


@pytest.fixture()
def saved(tmp_path):
    """A formaldehyde whose constants come from TRUE and whose surface is centred 5 mA away."""
    start = TRUE.copy()
    start[1, 2] += 0.005
    masses = np.array([[MASS[a] for a in ("C", "O", "H", "H")], [MASS[a] for a in ("13C", "O", "H", "H")],
                       [MASS[a] for a in ("C", "O", "D", "D")]])
    obs = _constants(TRUE, masses)
    sp, ax = np.divmod(np.arange(9), 3)
    b = obs.ravel()
    corr = 2e-3 * b
    R = np.array([[1, 0.2, 0.1], [0.2, 1, 0.9], [0.1, 0.9, 1]])
    ind = np.maximum(1e-6 * b, 1e-3 * b)
    cov = np.diag(ind ** 2) + np.outer(corr, corr) * R[np.ix_(ax, ax)] * np.where(sp[:, None] == sp[None], 1, 0.9)
    H = _surface(start) * ps.BOHR ** 2
    z = dict(coords_answer=start, coords_theory=start, coords_tilted_minimum=start, masses=masses, constant_species=sp,
             constant_axis=ax, observed_mhz=b, target_mhz=b, sigma_stated_mhz=1e-6 * b, sigma_independent_mhz=ind,
             sigma_correction_mhz=corr, sigma_effective_mhz=np.sqrt(ind ** 2 + corr ** 2), cov_mhz2=cov, rho=0.9,
             axis_correlation=R, alpha_per_ha=300.0, sigma_x_ang=0.02, coords_gradient=start,
             gradient_ha_per_bohr=np.zeros(12), coords_hessian=start, hessian_ha_per_bohr2=H,
             tilt_pairs=np.array([[0, 1]]), tilt_targets_ang=np.array([1.21]))
    np.savez(tmp_path / "x_inputs.npz", **z)
    return tmp_path / "x_inputs.npz"


def _inputs(path):
    with contextlib.redirect_stdout(io.StringIO()):
        return pc.Inputs(path, ["C", "O", "H", "H"])


def _lengths(x):
    return np.array([np.linalg.norm(x[0] - x[1]), np.linalg.norm(x[0] - x[2])])


def test_only_the_symmetric_displacements_move(saved):
    inp = _inputs(saved)
    assert inp.V.shape[1] == 3 and len(inp.bonds) == 2 and len(inp.angles) == 2
    x = inp.coords(np.array([0.01, -0.02, 0.015]))
    assert np.abs(x[:, 1]).max() < 1e-12                                   # planar
    assert np.linalg.norm(x[0] - x[2]) == pytest.approx(np.linalg.norm(x[0] - x[3]), abs=1e-12)


def test_the_constants_alone_return_the_structure_they_came_from(saved):
    inp = _inputs(saved)
    got = inp.fit(inp.data())
    assert _lengths(got) == pytest.approx(_lengths(TRUE), abs=1e-8)
    assert abs(_lengths(inp.x)[0] - _lengths(TRUE)[0]) > 4e-3


def test_the_covariance_is_the_saved_one_and_the_floor_only_lowers_its_independent_part(saved):
    inp = _inputs(saved)
    assert np.allclose(inp.covariance(), inp.z["cov_mhz2"], rtol=1e-12, atol=0)
    d = inp.covariance(1e-3) - inp.covariance(1e-4)
    b = inp.z["observed_mhz"]
    assert np.allclose(d, np.diag((1e-3 * b) ** 2 - (1e-4 * b) ** 2), rtol=1e-9, atol=1e-12 * b.max() ** 2)
    stated = inp.covariance(0.0)
    assert np.allclose(np.diag(stated), inp.z["sigma_stated_mhz"] ** 2 + inp.z["sigma_correction_mhz"] ** 2, rtol=1e-12)


def test_the_surface_prior_is_centred_on_its_own_minimum(saved):
    inp = _inputs(saved)
    assert np.abs(inp.surface()(inp.u0)).max() < 1e-12
    # move the point where the gradient was taken: the minimum must not move with it
    z = dict(np.load(saved))
    step = np.zeros((4, 3))
    step[1, 2] = 0.003
    z["coords_gradient"] = z["coords_answer"] + step
    z["gradient_ha_per_bohr"] = z["hessian_ha_per_bohr2"] @ step.ravel() / ps.BOHR
    np.savez(saved, **z)
    moved = _inputs(saved)
    assert _lengths(moved.coords(moved.u0)) == pytest.approx(_lengths(inp.coords(inp.u0)), abs=1e-9)


def test_the_matched_prior_has_the_surface_widths_and_no_shape_of_its_own(saved):
    inp = _inputs(saved)
    terms, prec = inp.matched_terms()
    cov, diag = np.linalg.inv(inp.alpha * inp.H), np.linalg.inv(prec)
    for group in (inp.bonds, inp.angles):
        rms = [np.sqrt(np.mean(ps.sd(c, group) ** 2)) for c in (cov, diag)]
        assert rms[1] == pytest.approx(rms[0], rel=1e-6)
    r = inp.predicates(terms)
    d = inp.V.shape[1]
    J = np.array([(r(1e-5 * e) - r(-1e-5 * e)) / 2e-5 for e in np.eye(d)]).T
    assert np.allclose(J.T @ J, prec, rtol=1e-5)                            # the rows are the precision it reports
    assert np.abs(r(np.zeros(d))).max() < 1e-9                              # centred on the tilted minimum


def test_the_width_per_distinct_bond_is_sigma_x(saved):
    inp = _inputs(saved)
    alt = np.mean(ps.sd(np.linalg.inv(inp.H), inp.bonds) ** 2) / inp.z["sigma_x_ang"] ** 2
    sd = ps.sd(np.linalg.inv(alt * inp.H), inp.bonds)
    assert np.sqrt(np.mean(sd ** 2)) == pytest.approx(0.02, rel=1e-9)


def test_in_the_simulation_the_right_prior_wins(saved, monkeypatch):
    """Drawn from one of the two priors at its own size, the structure is best recovered (in the
    mean square, which the posterior mean minimises) by that prior."""
    inp = _inputs(saved)
    weak = dict(np.load(saved))                                        # weak data, so that the prior matters
    weak["sigma_correction_mhz"] = 0.03 * weak["observed_mhz"]
    monkeypatch.setitem(inp.z, "sigma_correction_mhz", weak["sigma_correction_mhz"])
    mse = {}
    for truth in ("surface", "matched"):
        s = pc.simulated(inp, "hf", truth, 40000, np.random.default_rng(2), size_ma=0)
        mse[truth] = {k: float(np.mean(v ** 2)) for k, v in s.items() if k != "z"}
    assert mse["surface"]["surface"] < mse["surface"]["matched"]
    assert mse["matched"]["matched"] < mse["matched"]["surface"]
    # and its size is the posterior's own: the mean variance of the distinct bonds
    post = np.linalg.inv(inp.information() + inp.alpha * inp.H)
    assert mse["surface"]["surface"] == pytest.approx(1e6 * np.mean(ps.sd(post, inp.bonds) ** 2), rel=0.03)


def test_out_of_plane_is_the_height_above_the_best_plane():
    assert pc.out_of_plane(TRUE) < 1e-9
    x = TRUE.copy()
    x[0, 1] += 0.03
    assert 5 < pc.out_of_plane(x) < 30


def test_the_wording_follows_the_recorded_rule():
    rng = np.random.default_rng(0)
    e = rng.normal(0, 1, 18)
    e -= e.mean()
    assert pc.words(-2.0 + e, 4.0) == "more accurate" and pc.words(2.0 + e, 4.0) == "less accurate"
    assert pc.words(e, 4.0) == "undecided"
    assert pc.words(0.05 * e, 4.0) == "equivalent to within 10%"
    assert pc.words(0.05 * e, 0.1) == "undecided"                            # the margin is a share of the baseline's error
    assert pc.words(-0.2 + 0.05 * e, 4.0) == "more accurate, by less than 10%"
    # an interval clear of zero at 95% but not once six of them are allowed for carries no verdict
    shift = -pf.interval(e)[1] * 1.1
    assert pf.interval(e + shift)[1] < 0 and pc.words(e + shift, 4.0) == "undecided"


def test_the_simulated_rates_are_what_they_say():
    rng = np.random.default_rng(3)
    nothing = pc.rates(rng.normal(0, 1, (18, 20000)), np.full(20000, 10.0)).split(" | ")
    wrong = [float(v.strip("%")) for v in nothing[2:4]]
    assert sum(wrong) == pytest.approx(100 * 0.05 / pc.FAMILY, abs=0.3)       # false verdicts at the corrected rate
    sure = pc.rates(rng.normal(-3, 1, (18, 500)), np.full(500, 10.0)).split(" | ")
    assert sure[2] == "100.0%" and sure[4] == "0.0%"
    assert pc.rates(rng.normal(0, 0.1, (18, 500)), np.full(500, 10.0)).split(" | ")[4] == "100.0%"


def test_a_calibrated_posterior_has_unit_z_and_the_error_size_is_the_asked_one(saved):
    inp = _inputs(saved)
    s = pc.simulated(inp, "hf", "surface", 40000, np.random.default_rng(5), size_ma=0)
    assert float(np.mean(s["z"][0])) / s["z"][1] == pytest.approx(1.0, rel=0.02)
    # with no information from the data, what is left is the error the prior's centre has
    inp.information = lambda *a: np.zeros((inp.V.shape[1],) * 2)
    s = pc.simulated(inp, "hf", "matched", 40000, np.random.default_rng(6))
    assert np.sqrt(np.mean(s["surface"] ** 2)) == pytest.approx(pc.TARGET_ERROR_MA["hf"], rel=0.02)


def test_the_controls_files_are_not_taken_for_results(tmp_path):
    (tmp_path / "hf_x_hybrid_controls.json").write_text(json.dumps(
        {"key": "x", "level": "hf", "arm": "hybrid", "data": "full", "commit": "a"}))
    assert pb.load_results(tmp_path) == []
    with pytest.raises(SystemExit, match="no run of the same commit"):
        pc.load(tmp_path)


def test_the_shared_error_weights_let_a_common_error_cancel(saved):
    """An error common to the species costs what the first of SHARED says; one that differs costs the second."""
    inp = _inputs(saved)
    C = inp.covariance("shared")
    assert inp.axis_shares() == pytest.approx(np.eye(3)[inp.z["constant_axis"]], abs=1e-9)      # no axis turns here
    b = inp.z["observed_mhz"]
    common = 1e-3 * b * (inp.z["constant_axis"] == 1)                    # one part in a thousand on every B
    assert common @ np.linalg.solve(C, common) == pytest.approx(1.0, abs=0.02)
    alone = 1e-3 * b * (np.arange(9) == 4)                               # the same on one species only
    assert alone @ np.linalg.solve(C, alone) > 50
    # Eq. (7) sees no such difference: its floor is independent
    D = inp.covariance(1e-3)
    assert alone @ np.linalg.solve(D, alone) < 2


def test_a_turned_axis_shares_the_right_part_of_the_error(saved):
    inp = _inputs(saved)
    z = dict(inp.z)
    z["masses"] = np.array([[12.0, 16.0, 1.0, 1.0], [12.0, 16.0, 40.0, 1.0]])            # one heavy H turns a and b
    z["constant_species"], z["constant_axis"] = np.divmod(np.arange(6), 3)
    inp.z = z
    s = inp.axis_shares()
    assert s[:3] == pytest.approx(np.eye(3), abs=1e-9)
    assert s.sum(axis=1) == pytest.approx(1.0) and s[3, 1] > 0.1 and s[5] == pytest.approx([0, 0, 1], abs=1e-9)


def test_the_electronic_term_raises_the_constants_when_g_is_negative(saved, monkeypatch):
    inp = _inputs(saved)
    m = inp.z["masses"]
    monkeypatch.setattr(pb, "isotopologue_inputs", lambda mol: [{"name": n, "masses": list(v)} for n, v in zip("pqr", m)])
    add = inp.electronic_mhz(None, {"p": [-3.0, -0.2, -0.1], "q": [-3.0, -0.2, -0.1], "r": [-1.5, 0.2, 0.0]})
    b = inp.z["observed_mhz"]
    assert add[0] / b[0] == pytest.approx(3.0 / 1836.15, rel=1e-4)       # +0.163% on A, as for formaldehyde
    assert add[7] < 0 and add[8] == 0
    f, g = inp.data(1e-3), inp.data(1e-3, inp.z["target_mhz"] + add)
    u = np.zeros(inp.V.shape[1])
    L = np.linalg.cholesky(inp.covariance(1e-3))
    assert L @ (g(u) - f(u)) == pytest.approx(add, rel=1e-9)


def test_the_stored_g_tensors_cover_the_species_that_are_fitted():
    table, aub = pc.g_table(), pb._setup("hf")[2]
    pool = pb.molecule_pool(aub)
    assert set(pb.HELD_OUT) - set(table) <= {"dimethyl_ether"}
    for k in set(pb.HELD_OUT) & set(table):
        assert {i["name"] for i in pb.isotopologue_inputs(pool[k])} <= set(table[k]), k


def _controls(run, value, **checks):
    """A controls file for a made-up run: every fit scores ``value``."""
    names = [n for n, _, arms in pc.AGAINST if run["arm"] in arms] + ["hybrid_quadratic"]
    floors = [*map(pc.label, pc.FLOORS), "shared"]
    return {"key": run["key"], "level": run["level"], "arm": run["arm"], "data": run.get("data", "full"), "commit": "c0",
            "fits": {n: {f: {"bond_rms_ma": value} for f in floors} for n in names},
            "data_only": {f: {"bond_sd_ma": [1.0, None, 9.0], "determined": True} for f in floors},
            "data_share": {f: 0.5 for f in floors}, "free_baseline_out_of_plane_ma": 12.0,
            "checks": {"free_baseline_differs_ma": 0.0, "free_own_weights_differs_ma": 0.0, **checks}}


def _folder(tmp_path, keys=("furan", "ketene", "formaldehyde", "thiazole", "sulfur_dioxide"), **checks):
    from test_paper_figures import _rows, _write
    rows = [r for i, k in enumerate(keys) for r in _rows(k, "hf", 1.0 + i / 10)]
    for r in rows:
        if r["key"] == "sulfur_dioxide" and r["arm"] == "hybrid":
            r["tilt"] = {"applied": False, "reason": "no bond has an offset"}
    _write(tmp_path, rows)
    for r in rows:
        if r["arm"] != "theory":
            (tmp_path / f"hf_{r['key']}_{r['arm']}_controls.json").write_text(json.dumps(_controls(r, 3.0, **checks)))
    return tmp_path


def test_the_table_averages_the_molecules_the_main_tables_do(tmp_path):
    text = pc.table(_folder(tmp_path))
    assert "## hf, full data, hybrid: 4 molecules" in text and "## hf, full data, hybrid_mp2: 4 molecules" in text
    line = next(x for x in text.splitlines() if x.startswith("| matched diagonal prior |"))
    cells = [c.strip() for c in line.strip("|").split("|")]
    assert cells[1:5] == ["4", "1.150", "3.000", "-1.850"]
    assert "more accurate" not in line                                      # a verdict only for the primary six
    as_run = next(x for x in text.splitlines() if x.startswith("| mixed estimation, same data term, as run |"))
    assert "| 4.000 | -2.850 |" in as_run                                   # the run's own me_w, not a refit
    assert "| 0.1% | 4 | 3.000 | 3.000 | 3.000 | +0.000 (+0.000 to +0.000) |" in text and "| shared | 4 |" in text


def test_a_primary_verdict_needs_both_baselines_to_agree(tmp_path):
    line = lambda d: next(x for x in pc.table(d).splitlines() if x.startswith("| hf, full, class offsets |"))  # noqa: E731
    cells = [c.strip() for c in line(_folder(tmp_path / "a")).strip("|").split("|")]
    assert cells[1:3] == ["4", "-2.850"] and cells[5] == "more accurate"
    assert cells[6].startswith("-1.850") and cells[7].endswith("; 4)")       # none of these four is disputed
    d = _folder(tmp_path / "b")
    for p in d.glob("hf_*_hybrid_controls.json"):                             # the held baseline does as well as the hybrid
        c = json.loads(p.read_text())
        c["fits"]["same_weights"]["0.1%"]["bond_rms_ma"] = 1.0 + 0.3 * (c["key"] == "furan")
        p.write_text(json.dumps(c))
    assert "undecided: more accurate as run, undecided with the baseline held in symmetry" in line(d)


def test_the_table_refuses_what_it_cannot_trust(tmp_path):
    d = _folder(tmp_path / "a", free_own_weights_differs_ma=0.02)
    with pytest.raises(SystemExit, match="do not return the run's own baseline"):
        pc.table(d)
    d = _folder(tmp_path / "b")
    (d / "hf_furan_hybrid_controls.json").rename(d / "hf_furan_hybrid_controls.txt")
    with pytest.raises(SystemExit, match="no controls for furan"):
        pc.table(d)


def test_the_frequency_calculation_alone_gives_the_same_prior_on_a_quadratic_surface(saved):
    inp = _inputs(saved)
    H0 = inp.z["hessian_ha_per_bohr2"]
    x0 = inp.z["coords_theory"]
    r0 = ps.value(x0, (0, 1))
    # no shift asked: the prior is the surface's own, at Eq. (5)'s scale, however the molecule is placed
    rows, centre = pc.one_hessian(inp, x0, H0, {(0, 1): r0})
    assert np.abs(centre - x0).max() < 1e-12
    w = ps.prior_widths(x0, H0, [(0, 1), (0, 2), (0, 3)], [(1, 0, 2), (1, 0, 3), (2, 0, 3)], 0.02)
    lam = ps.KELVIN_PER_HARTREE / w["temperature_k"]
    u = np.array([0.002, -0.001, 0.0015])
    assert np.sum(rows(u) ** 2) == pytest.approx(lam * u @ inp.H @ u, rel=2e-3)
    q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    assert pc.aligned(x0 @ q.T + 2.0, x0) == pytest.approx(x0, abs=1e-12)
    flipped = pc.aligned(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, -1.0]]), np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]]))
    assert np.abs(flipped[3] - [0, 0, 1]).max() > 0.1                        # no reflection
    # a shift: the bond has its target and the rest relaxes as the surface says, to first order
    _, centre = pc.one_hessian(inp, x0, H0, {(0, 1): r0 + 0.01})
    assert ps.value(centre, (0, 1)) == pytest.approx(r0 + 0.01, abs=2e-6)
    row = next(g for m, g in inp.bonds if m == (0, 1))
    C = np.linalg.solve(inp.H, row)
    for m, g in inp.bonds + inp.angles:
        assert ps.value(centre, m) - ps.value(x0, m) == pytest.approx(0.01 * (g @ C) / (row @ C), abs=2e-2 if len(m) == 3 else 1e-4)


def test_a_frequency_calculation_of_another_minimum_is_refused(saved):
    run = {"key": "formaldehyde", "level": "hf", "arm": "hybrid", "data": "full", "provenance": {"commit": "a"}, "exact_step": True}
    z = np.load(saved)
    mol = pb.molecule_pool(pb._setup("hf")[2])["formaldehyde"]
    with pytest.raises(SystemExit, match="another theory minimum"):
        pc.fits(run, saved, mol, {"coords": z["coords_theory"] + 0.01, "hessian_bohr": z["hessian_ha_per_bohr2"]})


def test_published_corrections_replace_the_fits_own_and_missing_constants_are_left_out(saved, monkeypatch):
    inp = _inputs(saved)
    m, b = inp.z["masses"], inp.z["observed_mhz"]
    monkeypatch.setattr(pb, "isotopologue_inputs", lambda mol: [{"name": n, "masses": list(v)} for n, v in zip("pqr", m)])
    printed = {"p": {"vib_mhz": [10.0, 2.0, 3.0], "elec_mhz": [1.0, 0.5, None]}, "r": {"vib_mhz": [4.0, None, 5.0], "elec_mhz": None}}
    target, keep = inp.published(None, printed)
    assert keep.tolist() == [True, True, False, False, False, False, True, False, True]
    assert target[keep] - b[keep] == pytest.approx([11.0, 2.5, 4.0, 5.0])
    f = inp.data("published", target, keep)
    u = np.zeros(inp.V.shape[1])
    assert f(u).shape == (4,)
    C = inp.covariance("published")[np.ix_(keep, keep)]
    full = inp.z["target_mhz"] - np.linalg.cholesky(inp.covariance(1e-3)) @ inp.data(1e-3)(u)         # the model's constants
    d = target[keep] - full[keep]
    assert np.sum(f(u) ** 2) == pytest.approx(d @ np.linalg.solve(C, d), rel=1e-9)
    # ten times tighter than the shared-error weights, apart from the stated uncertainty
    own = np.diag(inp.z["sigma_stated_mhz"] ** 2)
    assert inp.covariance("published") - own == pytest.approx((inp.covariance("shared") - own) / 100, rel=1e-6, abs=1e-9)


def test_one_hessian_is_computed_once_per_molecule_and_level(saved, tmp_path, monkeypatch):
    import shutil
    from backend import registry
    calls = []

    class Fake:
        def __init__(self, elems, method, basis):
            calls.append((elems, method, basis))

        def run_hessian(self, x):
            return type("R", (), {"hessian_bohr": np.eye(np.size(x)) * x[0, 2]})()
    monkeypatch.setattr(registry, "get_backend", lambda name: Fake)
    d = tmp_path / "out"
    d.mkdir()
    for arm, data in (("hybrid", "full"), ("hybrid_mp2", "full"), ("hybrid", "parent")):
        stem = f"hf_formaldehyde_{arm}" + ("" if data == "full" else "_parent")
        shutil.copy(saved, d / f"{stem}_inputs.npz")
        (d / f"{stem}.json").write_text(json.dumps({"level": "hf", "key": "formaldehyde", "data": data}))
    pc.hessians(d)
    assert len(calls) == 1 and calls[0][1:] == pb._setup("hf")[:2]
    z = np.load(d / "hf_formaldehyde_theory_hessian.npz")
    assert z["coords"] == pytest.approx(np.load(saved)["coords_theory"]) and z["hessian_bohr"].shape == (12, 12)
    pc.hessians(d)
    assert len(calls) == 1 and sorted(p.name for p in d.glob("*tmp*")) == []
