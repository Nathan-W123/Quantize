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

MOL = pb.molecule_pool(pb._setup("hf")[2])["formaldehyde"]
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
        s = pc.simulated(inp, MOL, "hf", truth, 40000, np.random.default_rng(2), size_ma=0)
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
    assert pc.words(-2.0 + e) == "more accurate" and pc.words(2.0 + e) == "less accurate"
    assert pc.words(e) == pc.words(0.001 * e) == "undecided"                 # no result is called "equivalent"
    # an interval clear of zero at 95% but not once all eight are allowed for carries no verdict
    shift = -pf.interval(e)[1] * 1.1
    assert pf.interval(e + shift)[1] < 0 and pc.words(e + shift) == "undecided"


def test_what_the_repeats_leave_of_a_verdict():
    e = np.linspace(-1, 1, 12)
    more, none, less = e - 5, e, e + 5
    held = {"with symmetry held": "more accurate"}
    assert pc.final("more accurate", held, {"with a": more, "without b": more}) == "more accurate"
    assert pc.final("more accurate", held, {"with a": more, "without b": none}) == "more accurate, but undecided without b"
    assert pc.final("more accurate", held, {"with a": less, "without b": none}) == "withdrawn: more accurate, but the reverse with a"
    assert pc.final("undecided", {"with symmetry held": "undecided"}, {"with a": less}) == "undecided"
    assert pc.final("more accurate", {"with symmetry held": "less accurate"}, {}) == "undecided: more accurate as run, less accurate with symmetry held"
    assert pc.final("more accurate", {**held, "with better angles": "undecided"}, {}) == "undecided: more accurate as run, undecided with better angles"
    assert pc.final("less accurate", {"with symmetry held": "less accurate"}, {"with a": more[:2]}) == "less accurate"      # two molecules say nothing


def test_the_simulated_rates_are_what_they_say():
    rng = np.random.default_rng(3)
    nothing = pc.rates(rng.normal(0, 1, (18, 20000)), np.full(20000, 10.0)).split(" | ")
    assert sum(float(v.strip("%")) for v in nothing[3:5]) == pytest.approx(100 * 0.05 / pc.FAMILY, abs=0.3)       # at the corrected rate
    assert float(nothing[2].strip("%")) == pytest.approx(10 * float(nothing[1]), abs=0.51)                      # the half-width's share of 10 mA
    sure = pc.rates(rng.normal(-3, 1, (18, 500)), np.full(500, 10.0)).split(" | ")
    assert sure[3] == "100.0%" and sure[4] == "0.0%"
    half = float(sure[1])
    assert float(sure[5].strip("%")) == pytest.approx(10 * (3 + half), abs=2.0)                                 # what the interval still allows


def test_the_simulated_baseline_is_the_benchmarks_own(saved):
    """Its named predicates, its angles pulled towards the uncorrected theory; the linear fit is the real one."""
    inp = _inputs(saved)
    z = dict(inp.z)
    z["coords_theory"] = z["coords_answer"].copy()
    z["coords_theory"][2:, 2] += 0.01                                        # the theory's angles and C-H bonds differ
    z["tilt_pairs"], z["tilt_targets_ang"] = np.array([[0, 1], [0, 2], [0, 3]]), np.array([1.21, *(2 * [np.linalg.norm(inp.x[2])])])
    inp.z = z
    P, pull = pc.linear_priors(inp, MOL)["predicates"]
    got = np.linalg.solve(inp.information() + P, pull)                       # the constants are exact for the answer
    inp.z = {**z, "target_mhz": _constants(inp.x, z["masses"]).ravel()}
    centres, _ = pb.bond_centres(MOL, z["coords_theory"], {(0, 1): 1.21, (0, 2): z["tilt_targets_ang"][1], (0, 3): z["tilt_targets_ang"][2]})
    x = inp.fit(inp.data(), pc.benchmark_prior(inp, MOL, centres))
    assert np.abs(pull).max() > 0 and got == pytest.approx(inp.V.T @ (x - inp.x).ravel(), abs=3e-5)
    assert np.abs(got).max() > 1e-4
    assert all(np.abs(v[1]).max() == 0 for n, v in pc.linear_priors(inp, MOL).items() if n != "predicates")
    # in the simulation the pull is there whatever the draw; constants without error leave only the prior's own share
    sim = lambda size, **k: pc.simulated(inp, MOL, "hf", "surface", 4000, np.random.default_rng(1), size, **k)  # noqa: E731
    still = sim(1e-6, exact=True)
    lone = np.linalg.solve(inp.information() + P, pull)
    assert still["predicates"] == pytest.approx(1e3 * np.sqrt(np.mean([(r @ lone) ** 2 for _, r in inp.bonds])), rel=1e-3)
    assert still["surface"].max() < 1e-5 and sim(1e-6)["surface"].mean() > 0.1


def test_a_calibrated_posterior_has_unit_z_and_the_error_size_is_the_asked_one(saved):
    inp = _inputs(saved)
    s = pc.simulated(inp, MOL, "hf", "surface", 40000, np.random.default_rng(5), size_ma=0)
    assert float(np.mean(s["z"][0])) / s["z"][1] == pytest.approx(1.0, rel=0.02)
    # with no information from the data, what is left is the error the prior's centre has
    inp.information = lambda *a: np.zeros((inp.V.shape[1],) * 2)
    s = pc.simulated(inp, MOL, "hf", "matched", 40000, np.random.default_rng(6))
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
    assert pc.SHARED["shared"] == (1e-3, 1e-4, 3e-4)
    for name, (_, plain, heavy) in pc.SHARED.items():                             # the third species is the deuterated one
        d = np.sqrt(np.diag(inp.covariance(name)) - (pc.SHARED[name][0] * b) ** 2 - inp.z["sigma_stated_mhz"] ** 2) / b
        assert d == pytest.approx([plain] * 6 + [heavy] * 3, rel=1e-6)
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
    floors = [*map(pc.label, pc.FLOORS), "electronic", "shared", "shared, 0.001%"]
    fit = lambda v: {"bond_rms_ma": v, "angle_rms_deg": v / 10}  # noqa: E731
    return {"key": run["key"], "level": run["level"], "arm": run["arm"], "data": run.get("data", "full"), "commit": "c0",
            "electronic_term": True,
            "fits": {n: {f: fit(value - 1.5 * (n == "hybrid_quadratic")) for f in floors} for n in names},
            "data_only": {f: {"bond_sd_ma": [1.0, None, 9.0], "determined": True} for f in floors},
            "data_share": {f: 0.5 for f in floors}, "free_baseline_out_of_plane_ma": 12.0,
            "free_baseline": {f: fit(value + 1.0) for f in ("shared", "electronic", *(["mp2_angles"] if run["arm"] == "hybrid_mp2" else []))},
            "checks": {"free_baseline_differs_ma": 0.0, "free_own_weights_differs_ma": 0.0, "covariance_differs": 0.0, "same_rows": 0.0,
                       "hybrid_moves_ma": 0.0, **checks}}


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
    assert "more accurate" not in line                                      # a verdict only for the primary comparisons
    as_run = next(x for x in text.splitlines() if x.startswith("| mixed estimation, same data term, as run |"))
    assert "| 4.000 | -2.850 |" in as_run                                   # the run's own me_w, not a refit
    assert "| 0.1% | 4 | 1.500 | 3.000 | 3.000 | -1.500 (-1.500 to -1.500) |" in text and "| shared | 4 |" in text


def test_a_primary_verdict_needs_both_baselines_and_the_repeats(tmp_path):
    def line(d, targets="class offsets"):
        return [c.strip() for c in next(x for x in pc.table(d).splitlines() if x.startswith(f"| hf, full, {targets}, Eq. (7) |")).strip("|").split("|")]

    def change(d, edit, arm="hybrid", targets="class offsets"):
        for p in d.glob(f"hf_*_{arm}_controls.json"):
            c = json.loads(p.read_text())
            edit(c)
            p.write_text(json.dumps(c))
        return line(d, targets)[6]
    cells = line(_folder(tmp_path / "a"))
    assert cells[1:3] == ["4", "-2.850"] and cells[6] == "more accurate"
    low, high = (float(v) for v in cells[4].split(" to "))
    assert cells[5] == f"{low / 4:+.0%} to {high / 4:+.0%}"                   # the as-run baseline's mean error is 4 mA
    assert cells[7].startswith("-1.850") and cells[10].endswith("; 4")       # none of these four is disputed
    assert cells[8].startswith("-2.500") and "held -1.500" in cells[8] and cells[8].endswith("; 4")
    assert cells[9].startswith("-2.800") and cells[11].startswith("-0.285")
    assert cells[12].startswith("-2.500") and "held -1.500" in cells[12] and cells[12].endswith("; 4") and cells[13] == "-"

    def as_good(c):                                                           # the held baseline does as well as the hybrid
        c["fits"]["same_weights"]["0.1%"]["bond_rms_ma"] = 1.0 + 0.3 * (c["key"] == "furan")
    assert change(_folder(tmp_path / "b"), as_good) == "undecided: more accurate as run, undecided with the baseline held in symmetry"

    def electronic(v):
        def edit(c):
            c["free_baseline"]["electronic"]["bond_rms_ma"] = v + 0.3 * (c["key"] == "furan")
        return edit
    assert change(_folder(tmp_path / "c"), electronic(1.5)) == "more accurate, but undecided with the electronic term"
    assert change(_folder(tmp_path / "d"), electronic(0.2)) == "withdrawn: more accurate, but the reverse with the electronic term"

    # D-512: the shared-error weights are a repeat of every Eq. (7) comparison, with either baseline
    def shared(leg, v):
        def edit(c):
            (c["free_baseline"] if leg == "free" else c["fits"]["same_weights"])["shared"]["bond_rms_ma"] = v + 0.3 * (c["key"] == "furan")
        return edit
    assert change(_folder(tmp_path / "e"), shared("free", 1.5)) == "more accurate, but undecided with the shared-error weights"
    assert change(_folder(tmp_path / "f"), shared("held", 0.2)) == "withdrawn: more accurate, but the reverse with the shared-error weights and symmetry held"


def test_an_mp2_verdict_needs_the_baseline_that_takes_mp2s_angles_too(tmp_path):
    """D-512: a rival made with MP2's bonds but the cheap theory's angles is not what anyone would use."""
    own = []

    def cells(d, edit=lambda c, h: None):
        for p in d.glob("hf_*_hybrid_mp2_controls.json"):
            c = json.loads(p.read_text())
            run = json.loads(Path(str(p).replace("_controls", "_full")).read_text())
            own.append(run["hybrid_mp2"]["bond_rms_ma"])
            for fit in [c["free_baseline"][k] for k in c["free_baseline"]] + [c["fits"][n][f] for n in ("same_weights", "same_weights_mp2_angles") for f in ("0.1%", "shared", "electronic")]:
                fit["bond_rms_ma"] = own[-1] + 3.0                            # every rival clearly worse, the refits of the hybrid as the run
            for f in ("shared", "electronic"):
                c["fits"]["hybrid_quadratic"][f]["bond_rms_ma"] = own[-1]
            edit(c, own[-1])
            p.write_text(json.dumps(c))
        return [c.strip() for c in next(x for x in pc.table(d).splitlines() if x.startswith("| hf, full, MP2, Eq. (7) |")).strip("|").split("|")]
    row = cells(_folder(tmp_path / "a"))
    assert row[6].startswith("more accurate") and row[13].startswith("-3.000") and "held -3.000" in row[13] and row[13].endswith("; 4")

    def angles(leg):                                                         # as good as the hybrid with the better angles
        def edit(c, h):
            fit = c["free_baseline"]["mp2_angles"] if leg == "free" else c["fits"]["same_weights_mp2_angles"]["0.1%"]
            fit["bond_rms_ma"] = h + (0.3 if c["key"] == "furan" else -0.1)
        return edit
    assert cells(_folder(tmp_path / "b"), angles("free"))[6] == "undecided: more accurate as run, undecided with MP2's angles in the baseline"
    assert cells(_folder(tmp_path / "c"), angles("held"))[6] == \
        "undecided: more accurate as run, undecided with MP2's angles in the baseline and symmetry held"
    with pytest.raises(SystemExit, match="without the baseline that takes MP2's angles"):
        cells(_folder(tmp_path / "d"), lambda c, h: c["free_baseline"].pop("mp2_angles"))


def test_only_test_molecules_are_refitted_and_only_once(tmp_path, monkeypatch):
    """Isocyanic acid's nearly linear angle leaves its matched prior undefined; no table uses it (D-512)."""
    for key in ("furan", "isocyanic_acid", "ketene"):
        np.savez(tmp_path / f"hf_{key}_hybrid_inputs.npz", x=1)
        (tmp_path / f"hf_{key}_hybrid.json").write_text(json.dumps({"key": key, "level": "hf"}))
    (tmp_path / "hf_ketene_hybrid_controls.json").write_text("{}")
    seen = []
    monkeypatch.setattr(pc, "fits", lambda run, npz, mol, h: seen.append(run["key"]) or {"checks": {}})
    pc.fit_all(tmp_path)
    assert seen == ["furan"] and not (tmp_path / "hf_isocyanic_acid_hybrid_controls.json").exists()


def test_published_corrections_are_averaged_with_and_without_the_references_that_miss_their_constants(tmp_path):
    d, miss = _folder(tmp_path), {"furan": 1e-4, "ketene": -2e-4, "formaldehyde": 1.5e-3, "thiazole": None}
    for i, (key, v) in enumerate(miss.items()):
        p = d / f"hf_{key}_hybrid_controls.json"
        c = json.loads(p.read_text())
        if v is not None:
            c["published"] = {"constants": 9, "of": 9, "level": "CCSD(T)", "reference_misses": v}
            for n in ("hybrid_quadratic", "same_weights", "matched"):
                c["fits"][n]["published"] = {"bond_rms_ma": float(i + 1), "angle_rms_deg": 0.1}
        p.write_text(json.dumps(c))
    text = pc.table(d)
    row = lambda start: [q.strip() for q in next(x for x in text.splitlines() if x.startswith(start)).split("|")]  # noqa: E731
    assert row("formaldehyde (CCSD(T))")[2] == "+0.150" and row("mean of 3 |")[4:7] == ["2.000"] * 3
    assert row("mean of the 2 whose reference is within 0.05% of its constants")[4:8] == ["1.500"] * 3 + ["-"]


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
    b0 = 0.99 * b.reshape(3, 3)                                              # the measured ones; the saved are corrected already
    monkeypatch.setattr(pb, "isotopologue_inputs", lambda mol: [
        {"name": n, "masses": list(v), "components": ["C", "A", "B"], "obs_b0_mhz": [q[2], q[0], q[1]]} for n, v, q in zip("pqr", m, b0)])
    b = b0.ravel()
    assert inp.measured_mhz(None) == pytest.approx(b, rel=1e-12)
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
    # with the molecule's g tensors the electronic part is ours, and what else the source prints is added
    printed["p"]["other_mhz"] = [0.1, 0.2, 0.3]
    g = {n: [-3.0, -0.2, -0.1] for n in "pqr"}
    target, keep = inp.published(None, printed, g)
    ours = inp.electronic_mhz(None, g)
    assert keep.tolist() == [True] * 3 + [False] * 3 + [True, False, True]
    assert target[keep] - b[keep] == pytest.approx(np.array([10.1, 2.2, 3.3, 4.0, 5.0]) + ours[keep])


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


def test_the_shared_weights_comparison_uses_the_refits(tmp_path):
    """D-507 s: its hybrid, its free baseline and its symmetric one all come from the shared-error fits."""
    from test_paper_figures import _rows, _write
    keys = ("furan", "ketene", "formaldehyde", "thiazole")
    rows = [r for i, k in enumerate(keys) for d in (None, "natural", "parent") for r in _rows(k, "hf", 1.0 + i / 10, data=d)
            if d is None or r["arm"] != "theory"]
    _write(tmp_path, rows)
    for r in rows:
        if r["arm"] == "theory":
            continue
        c, i = _controls(r, 3.0), keys.index(r["key"])
        c["fits"]["hybrid_quadratic"]["shared"]["bond_rms_ma"] = 2.0 + i / 100
        c["fits"]["same_weights"]["shared"]["bond_rms_ma"] = 2.5
        (tmp_path / f"hf_{r['key']}_{r['arm']}_{r.get('data', 'full')}_controls.json").write_text(json.dumps(c))
    text = pc.table(tmp_path)
    line = next(x for x in text.splitlines() if x.startswith("| hf, natural, class offsets, shared |"))
    cells = [c.strip() for c in line.strip("|").split("|")]
    assert cells[1:3] == ["4", "-1.985"] and cells[7].startswith("-0.485") and cells[6] == "more accurate" and cells[8] == "in it already"
    assert "| hf, natural, class offsets, Eq. (7) |" in text                  # the one it was added to stays
    assert len(pc.PRIMARY) * 2 == pc.FAMILY == 8 and "corrected for 8" in text


def test_the_design_simulation_covers_every_primary_comparison(saved, tmp_path, monkeypatch):
    import shutil
    d = tmp_path / "out"
    d.mkdir()
    for k in ("formaldehyde", "ketene", "furan"):
        for end in ("hybrid", "hybrid_natural", "hybrid_mp2", "hybrid_parent"):
            shutil.copy(saved, d / f"hf_{k}_{end}_inputs.npz")
    pool = pb.molecule_pool(pb._setup("hf")[2])
    monkeypatch.setattr(pb, "molecule_pool", lambda aub: {k: pool["formaldehyde"] for k in ("formaldehyde", "ketene", "furan")})
    text = pc.power(d, draws=200)
    for what in ("hf, full, class offsets, Eq. (7)", "hf, natural, class offsets, Eq. (7)", "hf, natural, class offsets, shared", "hf, full, MP2, Eq. (7)"):
        for state in ("as uncertain as their weights say", "exact"):       # two truths, three rivals each
            assert sum(x.startswith(f"| {what} | 3 |") and f"| {state} |" in x for x in text.splitlines()) == 6, (what, state)
    assert "parent" not in text
    rows = {(x.split("|")[1].strip(), x.split("|")[5].strip()): x.split("|")[6:] for x in text.splitlines() if "| separate predicates | the surface's |" in x}
    noisy, exact = "as uncertain as their weights say", "exact"
    assert rows["hf, natural, class offsets, shared", noisy] != rows["hf, natural, class offsets, Eq. (7)", noisy]
    assert rows["hf, full, class offsets, Eq. (7)", noisy] != rows["hf, full, class offsets, Eq. (7)", exact]


def test_every_stored_fit_is_the_least_squares_answer(saved):
    """fits() against the same sums of squares written out here and minimised in the bond lengths
    and the angle, for a made-up run whose surface is not centred on its answer."""
    from scipy.optimize import least_squares
    from scripts.mixed_estimation_baseline import _ANGLE_SIGMA_PER_ANG
    z = dict(np.load(saved))
    z["coords_theory"] = _bent(1.190, 1.105, 121.0)
    z["coords_tilted_minimum"] = _bent(1.211, 1.095, 122.3)
    z["coords_answer"] = z["coords_gradient"] = _bent(1.206, 1.101, 121.7)
    H = z["hessian_ha_per_bohr2"] = _surface(z["coords_answer"]) * ps.BOHR ** 2
    z["gradient_ha_per_bohr"] = H @ (z["coords_answer"] - z["coords_tilted_minimum"]).ravel() / ps.BOHR
    every = [i for i in pb.isotopologue_inputs(MOL) if i["components"] == ["A", "B", "C"]]
    light = [i for i in every if max(i["masses"][2:]) < 1.5 or MOL.elems[2] != "H"]
    want = [*light[:2], next(i for i in every if i not in light)]
    z["masses"] = np.array([i["masses"] for i in want])
    b = _constants(TRUE, z["masses"]).ravel()
    z.update(observed_mhz=b, target_mhz=b * (1 + 4e-4 * np.cos(np.arange(9))), sigma_stated_mhz=1e-6 * b, sigma_correction_mhz=2e-3 * b)
    z["tilt_pairs"], z["tilt_targets_ang"] = np.array([[0, 1], [0, 2], [0, 3]]), np.array([1.211, 1.095, 1.095])
    np.savez(saved, **z)
    inp = _inputs(saved)
    z["cov_mhz2"] = inp.covariance()
    np.savez(saved, **z)
    s = 0.02
    centres, _ = pb.bond_centres(MOL, z["coords_theory"], {(0, 1): 1.211, (0, 2): 1.095, (0, 3): 1.095})
    sig = np.hypot(z["sigma_stated_mhz"], z["sigma_correction_mhz"])
    rows = [{"masses": z["masses"][q // 3], "component": q % 3, "value": z["target_mhz"][q], "sigma": sig[q]} for q in range(9)]
    L = np.linalg.cholesky(z["cov_mhz2"])
    free = lambda c: np.linalg.solve(L, z["target_mhz"] - _constants(c, z["masses"]).ravel())  # noqa: E731
    run = {"key": "formaldehyde", "level": "hf", "arm": "hybrid", "data": "full", "exact_step": True, "provenance": {"commit": "c0"},
           "hybrid": {"bond_rms_ma": 0.0}, "me_w": pb.score_coords(MOL, pb.me_fit(MOL, None, z["coords_theory"], s, centres=centres, data_rows=free)),
           "me": pb.score_coords(MOL, pb.me_fit(MOL, rows, z["coords_theory"], s, centres=centres))}
    with contextlib.redirect_stdout(io.StringIO()):
        out = pc.fits(run, saved, MOL)
    assert max(out["checks"][k] for k in ("free_baseline_differs_ma", "free_own_weights_differs_ma")) < 1e-3
    assert max(out["checks"][k] for k in ("covariance_differs", "same_rows")) < 1e-9 and out["electronic_term"]

    def best(cov, target, prior):
        W = np.linalg.cholesky(np.linalg.inv(cov)).T
        got = least_squares(lambda q: np.concatenate([W @ (target - _constants(_bent(*q), z["masses"]).ravel()), prior(q)]),
                            [1.205, 1.10, 121.5], x_scale=[1e-3, 1e-3, 0.1], xtol=1e-14, ftol=1e-14, gtol=1e-14).x
        return pb.score_coords(MOL, _bent(*got))
    theory, tilt = (1.190, 1.105, 121.0), (1.211, 1.095, 122.3)
    A = s * _ANGLE_SIGMA_PER_ANG
    hch = lambda q: 360 - 2 * q[2]  # noqa: E731
    angle_rows = lambda q, c: [((v(q) - v(c)) / A) for v in [_named_angle(MOL, a) for a in MOL.angles]]  # noqa: E731
    pred = lambda bonds, ang: lambda q: np.array([(q[0] - bonds[0]) / s, (q[1] - bonds[1]) / s, *angle_rows(q, ang)])  # noqa: E731
    H3 = H / ps.BOHR ** 2 * 300.0
    M = np.linalg.cholesky(H3 + 1e-9 * np.eye(12)).T

    def surface(q, k=1.0):
        x = pc.aligned(_bent(*q), z["coords_tilted_minimum"])
        return np.sqrt(k) * M @ (x - z["coords_tilted_minimum"]).ravel()
    C = np.linalg.inv(inp.V.T @ H3 @ inp.V)
    w, _ = ps.matched_diagonal(C, inp.bonds, inp.angles)
    val = {m: v for m, v in ((m, (lambda q, m=m: {2: lambda: q[0] if 1 in m else q[1], 3: lambda: q[2] if 1 in m else hch(q)}[len(m)]()))
                             for m, _ in inp.bonds + inp.angles)}
    matched = lambda q: np.array([(val[m](q) - val[m](tilt)) / v for (m, _), v in zip(inp.bonds + inp.angles, w)])  # noqa: E731
    k = np.mean([r @ C @ r for _, r in inp.bonds]) / s ** 2
    B = z["observed_mhz"]
    lower = z["cov_mhz2"] - np.diag((1e-3 * B) ** 2 - (1e-4 * B) ** 2)
    own = np.diag(sig ** 2)
    cases = {("classic", "0.1%"): (own, pred(tilt, theory)), ("classic_theory", "0.1%"): (own, pred(theory, theory)),
             ("same_weights", "0.1%"): (z["cov_mhz2"], pred(tilt, theory)), ("same_weights", "0.01%"): (lower, pred(tilt, theory)),
             ("matched", "0.1%"): (z["cov_mhz2"], matched), ("hybrid_quadratic", "0.1%"): (z["cov_mhz2"], surface),
             ("hybrid_quadratic", "0.01%"): (lower, surface), ("distinct_width", "0.1%"): (z["cov_mhz2"], lambda q: surface(q, k))}
    # with the electronic term, and the shared-error weights: common along a, b, c, the rest independent
    g = pc.g_table()["formaldehyde"]
    with_g = z["target_mhz"] - B * np.array([v for i in want for v in g[i["name"]]]) / 1836.15267
    heavy = np.repeat([any(q == "H" and w > 1.5 for q, w in zip(MOL.elems, i["masses"])) for i in want], 3)
    assert heavy.any() and not heavy.all()
    ax = np.tile(np.arange(3), 3)
    shared = np.outer(1e-3 * B, 1e-3 * B) * (ax[:, None] == ax) + np.diag((1e-6 * B) ** 2 + (np.where(heavy, 3e-4, 1e-4) * B) ** 2)
    cases |= {(n, "electronic"): (z["cov_mhz2"], q, with_g) for n, q in (("hybrid_quadratic", surface), ("matched", matched))}
    cases |= {(n, "shared"): (shared, q, with_g) for n, q in (("hybrid_quadratic", surface), ("same_weights", pred(tilt, theory)))}
    for name, cov in (("electronic", z["cov_mhz2"]), ("shared", shared)):
        W = np.linalg.cholesky(np.linalg.inv(cov)).T
        x = pb.me_fit(MOL, None, z["coords_theory"], s, centres=centres, data_rows=lambda c: W @ (with_g - _constants(c, z["masses"]).ravel()))
        assert out["free_baseline"][name]["bond_rms_ma"] == pytest.approx(pb.score_coords(MOL, x)["bond_rms_ma"], abs=0.02)
    for (name, floor), (cov, prior, *target) in cases.items():
        got, ref = out["fits"][name][floor], best(cov, *(target or [z["target_mhz"]]), prior)
        for b_ in ref["bond_err_ma"]:
            assert got["bond_err_ma"][b_] == pytest.approx(ref["bond_err_ma"][b_], abs=0.03), (name, floor, b_)
    assert len({round(v["0.1%"]["bond_rms_ma"], 2) for v in out["fits"].values()}) >= 5                     # not all one answer
    assert "same_weights_mp2_angles" not in out["fits"] and "mp2_angles" not in out["free_baseline"]       # not in a class-offset run

    # an MP2 run: the same predicates again with the angles of the MP2 minimum (D-512)
    mp2 = (1.215, 1.099, 121.9)
    run |= {"arm": "hybrid_mp2", "hybrid_mp2": run["hybrid"], "me_w_mp2": run["me_w"], "me_mp2": run["me"], "theory_mp2": {"coords": _bent(*mp2).tolist()}}
    with contextlib.redirect_stdout(io.StringIO()):
        out2 = pc.fits(run, saved, MOL)
    ref = best(z["cov_mhz2"], z["target_mhz"], pred(tilt, mp2))
    got = out2["fits"]["same_weights_mp2_angles"]["0.1%"]
    for b_ in ref["bond_err_ma"]:
        assert got["bond_err_ma"][b_] == pytest.approx(ref["bond_err_ma"][b_], abs=0.03), b_
        assert out2["free_baseline"]["mp2_angles"]["bond_err_ma"][b_] == pytest.approx(got["bond_err_ma"][b_], abs=0.05), b_
    assert abs(got["bond_rms_ma"] - out2["fits"]["same_weights"]["0.1%"]["bond_rms_ma"]) > 0.05              # the angles matter here


def _bent(co, ch, hco):
    a = np.radians(180 - hco)
    return np.array([[0.0, 0, 0], [0, 0, co], [ch * np.sin(a), 0, -ch * np.cos(a)], [-ch * np.sin(a), 0, -ch * np.cos(a)]])


def _named_angle(mol, name):
    """The named angle of this formaldehyde as a function of (CO, CH, HCO)."""
    at = lambda q: mol.internal_coordinates(_bent(*q))[name]  # noqa: E731
    return at


def test_nearly_equal_members_are_one_kind():
    """A minimum converged to 1e-6 A: its equal bonds and angles still count once (the verifier's case)."""
    x = _bent(1.2, 1.1, 121.9)
    V = ps.symmetric_space(["C", "O", "H", "H"], x)
    y = x + 2e-6 * np.random.default_rng(1).normal(size=x.shape)
    pairs, tri = [(0, 1), (0, 2), (0, 3)], [(1, 0, 2), (1, 0, 3), (2, 0, 3)]
    assert [len(ps.distinct(m, V, y)) for m in (pairs, tri)] == [2, 2]


def test_both_levels_in_one_folder_are_read(saved, tmp_path):
    import shutil
    d = tmp_path / "both"
    d.mkdir()
    for lv in ("hf", "b3lyp"):
        for k in ("formaldehyde", "ketene", "furan"):
            shutil.copy(saved, d / f"{lv}_{k}_hybrid_inputs.npz")
    assert pc.molecules()["formaldehyde"].key == "formaldehyde"
    assert "b3lyp, full, class offsets, Eq. (7)" in _power_of_formaldehydes(d)


def _power_of_formaldehydes(d):
    keep = pb.molecule_pool
    pb.molecule_pool = lambda aub: {k: MOL for k in ("formaldehyde", "ketene", "furan")}
    try:
        return pc.power(d, draws=50)
    finally:
        pb.molecule_pool = keep


def test_weights_that_are_not_the_runs_own_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="weights or data rows"):
        pc.table(_folder(tmp_path / "a", covariance_differs=0.8))
    assert "differs from the run's by at most 5.540 mA" in pc.table(_folder(tmp_path / "b", hybrid_moves_ma=5.54))


def test_the_published_corrections_fit_the_published_structures():
    """Each stored reference structure, taken as rigid, gives back its measured constants plus the
    printed corrections: a transcription error of any size would show here."""
    table, g = json.loads((_ROOT / "docs" / "paper" / "published_corrections.json").read_text()), pc.g_table()
    pool = pc.molecules()
    assert len(pc.published_table()) == 12 and set(pc.published_table()) < set(pb.HELD_OUT) and set(table) < set(pb.HELD_OUT)
    # part in 10^4, rms. The looser ones: the references of formaldehyde, sulfur dioxide and ketene, which
    # miss their constants for reasons of their own (their sources, sulfur dioxide's unread, include the
    # electronic term), another level's structure, and HN3, whose A constant no published structure reproduces.
    loose = {"formaldehyde": 9.0, "sulfur_dioxide": 5.0, "ketene": 5.5, "hydrazoic_acid": 6.0, "pyrimidine": 2.5, "dimethyl_ether": 2.5, "formic_acid": 1.5}
    for key, t in table.items():
        mol, dev = pool[key], []
        x, species = pb.reference_coords(mol), {i["name"]: i for i in pb.isotopologue_inputs(mol)}
        assert set(t["species"]) <= set(species), key
        for n, s in t["species"].items():
            i = species[n]
            model = _constants(x, [i["masses"]])[0]
            for c, b in zip(i["components"], i["obs_b0_mhz"]):
                a = "ABC".index(c)
                if t["high_level"]:
                    assert s["vib_mhz"][a] is not None, (key, n)
                elec = -g[key][n][a] * b / 1836.15267 if key in g else (s["elec_mhz"] or [0, 0, 0])[a]
                dev.append(1e4 * ((b + s["vib_mhz"][a] + elec + s.get("other_mhz", [0, 0, 0])[a]) / model[a] - 1))
        if t["high_level"]:
            assert set(t["species"]) == set(species), key
        assert np.sqrt(np.mean(np.square(dev))) < loose.get(key, 0.8), key


def test_which_references_miss_their_own_constants():
    """D-512, found by two reviewers apart: formaldehyde, HN3 and sulfur dioxide miss A by about 0.1%; the others do not."""
    table, g, pool = pc.published_table(), pc.g_table(), pc.molecules()
    worst = {}
    for key, t in table.items():
        got = pc.reference_misses(pool[key], t["species"], g.get(key))
        assert len(got) == sum(len(i["components"]) for i in pb.isotopologue_inputs(pool[key])), key
        parent = [v for n, a, v in got if n == next(iter(pb.isotopologue_inputs(pool[key])))["name"]]
        worst[key] = max((v for *_, v in got), key=abs)
        assert max(map(abs, parent)) <= abs(worst[key])
    assert {k for k, v in worst.items() if abs(v) > pc.MISS} == {"formaldehyde", "hydrazoic_acid", "sulfur_dioxide"}
    assert 0.0011 < abs(worst["formaldehyde"]) < 0.0018 and 0.0011 < abs(worst["hydrazoic_acid"]) < 0.0013
    # moving a reference bond by 1 part in 1000 shows
    mol = pool["thiophene"]
    held = pc.reference_misses(mol, table["thiophene"]["species"], g["thiophene"])
    assert all(abs(v) < pc.MISS for *_, v in held) and max(abs(v) for *_, v in held) > 0


def test_the_corrections_table_splits_common_from_independent(saved, tmp_path, monkeypatch):
    """A made-up run whose corrections are the published ones plus 0.1% of A, B and C in every species, and
    0.02% more for the last species without deuterium and 0.05% for the deuterated one."""
    z, name = dict(np.load(saved)), "formaldehyde"
    source = pc.published_table()[name]["species"]
    every = [i for i in pb.isotopologue_inputs(MOL) if i["components"] == ["A", "B", "C"]]
    light = [i for i in every if all(m < 1.5 for q, m in zip(MOL.elems, i["masses"]) if q == "H")][:3]
    want = [*light, next(i for i in every if i["name"] not in {x["name"] for x in light} and any(1.5 < m < 3 for m in i["masses"]))]
    extra = np.repeat([1e-3, 1e-3, 1.2e-3, 1.5e-3], 3)
    b0 = np.concatenate([i["obs_b0_mhz"] for i in want])
    vib = np.concatenate([np.array(source[i["name"]]["vib_mhz"]) + source[i["name"]].get("other_mhz", [0, 0, 0]) for i in want])
    z |= {"masses": np.array([i["masses"] for i in want]), "constant_axis": np.tile(np.arange(3), 4), "constant_species": np.repeat(np.arange(4), 3),
          "target_mhz": b0 + vib + extra * b0, "observed_mhz": b0 + vib + extra * b0,
          "sigma_stated_mhz": np.zeros(12), "sigma_correction_mhz": np.zeros(12)}
    np.savez(tmp_path / "hf_formaldehyde_hybrid_inputs.npz", **z)
    text = pc.corrections(tmp_path, tmp_path)
    row = [x.split("|") for x in text.splitlines() if x.startswith("| hf | CCSD(T)")][0]
    assert float(row[4].strip(" %")) == pytest.approx(100 * (1e-3 + 2e-4 / 3), abs=1e-3)
    assert float(row[5].strip(" %")) == pytest.approx(100 * np.std([0, 0, 2e-4], ddof=1), abs=1e-4)
    assert float(row[6].strip(" %")) == pytest.approx(100 * (5e-4 - 2e-4 / 3), abs=1e-4)
    import csv
    first = list(csv.reader(open(tmp_path / "s2_inertial_defects.csv")))[1]
    d = lambda B: 505379.0084 * (1 / B[2] - 1 / B[1] - 1 / B[0])  # noqa: E731
    assert float(first[3]) == pytest.approx(d(b0[:3]), abs=1e-4) and float(first[4]) == pytest.approx(d(z["target_mhz"][:3]), abs=1e-4)
    g = np.array(pc.g_table()[name][want[0]["name"]])
    # the printed constants are rounded to 1e-4; the electronic term is taken of the corrected constants
    assert float(first[6]) == pytest.approx(d((b0 + vib)[:3] - g * z["observed_mhz"][:3] / 1836.15267), abs=1e-4)
    assert abs(float(first[6])) < abs(float(first[3]))


def test_the_correlation_table_is_the_inverse_hessians(saved, tmp_path):
    """Formaldehyde has one distinct C=O, one C-H and one free angle: three coefficients, computed here
    from the full Cartesian Hessian's pseudo-inverse."""
    import shutil
    shutil.copy(saved, tmp_path / "hf_formaldehyde_hybrid_inputs.npz")
    z = dict(np.load(saved))
    x, H = z["coords_answer"], z["hessian_ha_per_bohr2"]
    V = ps.symmetric_space(MOL.elems, x)
    C = V @ np.linalg.inv(V.T @ H @ V) @ V.T
    rows = np.array([ps.bond_row(x, 0, 1), ps.bond_row(x, 0, 2), ps.angle_row(x, (1, 0, 2))])
    c = rows @ C @ rows.T
    c = np.abs(c / np.sqrt(np.outer(np.diag(c), np.diag(c))))
    text = pc.correlations(tmp_path).splitlines()
    row = [v.strip() for v in next(q for q in text if q.startswith("| hf | formaldehyde | surface")).split("|")]
    assert float(row[4]) == pytest.approx(c[0, 1], abs=0.006)
    assert c[:2, 2].max() > 0.05                                            # the made-up C=O to H-C-H coupling is seen
    assert float(row[6]) == pytest.approx(c[:2, 2].max(), abs=0.006)
    flat = [v.strip() for v in next(q for q in text if q.startswith("| hf | formaldehyde | matched")).split("|")]
    assert float(flat[4]) < 0.01 and float(flat[6]) < 0.01                  # no correlation where nothing is redundant
