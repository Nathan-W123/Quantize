"""The added analyses (D-502) against cases with a known answer."""
import contextlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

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
             tilt_pairs=np.array([[0, 1]]), tilt_targets_ang=np.array([1.21]), electronic_mhz=1e-3 * b)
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
        mse[truth] = {k[1]: float(np.mean(v ** 2)) for k, v in s.items() if k[0] == "0.1%"}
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
    # an interval clear of zero at 95% but not once all six are allowed for carries no verdict
    shift = -pf.interval(e)[1] * 1.1
    assert pf.interval(e + shift)[1] < 0 and pc.words(e + shift) == "undecided"


def test_a_direction_needs_every_version_of_the_comparison():
    e = np.linspace(-1, 1, 12)
    more, none, less = e - 5, e, e + 5
    said = lambda *d: pc.outcome({(w, v): x for (w, v), x in zip(((w, v) for w in pc.WEIGHTS for v in "ab"), d)})  # noqa: E731
    assert said(more, more - 1, more + 1, more) == "more accurate" and said(less, less, less, less) == "less accurate"
    assert said(more, more, more, none) == said(more, less, more, more) == said(none, none, none, none) == "undecided"
    # a clear loss to one rival with both weightings is named; a win over one rival is not (D-518)
    assert said(none, less, more, less) == "undecided; less accurate than the predicates 'b'" and said(none, less, none, none) == "undecided"
    assert said(none, more, none, more) == "undecided"


def test_the_family_is_what_can_end_in_a_direction():
    assert pc.FAMILY == 6 and pc.COMPARISONS == (("full", "hybrid"), ("full", "hybrid_mp2"), ("natural", "hybrid"))
    assert set(pc.VERSIONS) == {a for _, a in pc.COMPARISONS} and [len(v) for v in pc.VERSIONS.values()] == [3, 4]


@pytest.mark.parametrize("version,level", [("same_weights", None), ("class_widths", "hf")])
def test_the_simulated_baseline_is_the_benchmarks_own(saved, version, level):
    """Its named predicates, its angles pulled towards the uncorrected theory; the linear fit is the real one."""
    inp = _inputs(saved)
    z = dict(inp.z)
    z["coords_theory"] = z["coords_answer"].copy()
    z["coords_theory"][2:, 2] += 0.01                                        # the theory's angles and C-H bonds differ
    z["tilt_pairs"], z["tilt_targets_ang"] = np.array([[0, 1], [0, 2], [0, 3]]), np.array([1.21, *(2 * [np.linalg.norm(inp.x[2])])])
    inp.z = z
    P, pull = pc.linear_priors(inp, MOL, "hf")[version]
    got = np.linalg.solve(inp.information() + P, pull)                       # the constants are exact for the answer
    inp.z = {**z, "target_mhz": _constants(inp.x, z["masses"]).ravel()}
    centres, _ = pb.bond_centres(MOL, z["coords_theory"], {(0, 1): 1.21, (0, 2): z["tilt_targets_ang"][1], (0, 3): z["tilt_targets_ang"][2]})
    x = inp.fit(inp.data(), pc.benchmark_prior(inp, MOL, centres, level=level))
    assert np.abs(pull).max() > 0 and got == pytest.approx(inp.V.T @ (x - inp.x).ravel(), abs=3e-5)
    assert np.abs(got).max() > 1e-4
    assert all(np.abs(v[1]).max() == 0 for n, v in pc.linear_priors(inp, MOL, "hf").items() if n not in ("same_weights", "class_widths"))
    # in the simulation the pull is there whatever the draw; constants without error leave only the prior's own share
    sim = lambda size, **k: pc.simulated(inp, MOL, "hf", "surface", 4000, np.random.default_rng(1), size, **k)  # noqa: E731
    still = sim(1e-6, errors=None)
    lone = np.linalg.solve(inp.information() + P, pull)
    assert still["0.1%", version] == pytest.approx(1e3 * np.sqrt(np.mean([(r @ lone) ** 2 for _, r in inp.bonds])), rel=1e-3)
    assert still["0.1%", "surface"].max() < 1e-5 and sim(1e-6)["0.1%", "surface"].mean() > 0.1


def test_the_widths_of_the_separate_predicates(saved):
    inp = _inputs(saved)
    plain, own = dict(pc.predicate_widths(inp, MOL)), dict(pc.predicate_widths(inp, MOL, "hf"))
    assert {plain[n] for n in MOL.bonds} == {0.02} and {plain[n] for n in MOL.angles} == {1.5}
    w = ps.class_widths("hf")
    co = next(n for n, q in MOL.bonds.items() if tuple(sorted(q[0])) == (0, 1))
    assert own[co] == w["C-C, C-N, C-O"] and {own[n] for n in MOL.bonds if n != co} == {w["to hydrogen"]} and {own[n] for n in MOL.angles} == {1.48}
    twice = dict(pc.predicate_widths(inp, MOL, angle_times=2.0))
    assert {twice[n] for n in MOL.bonds} == {0.02} and {twice[n] for n in MOL.angles} == {3.0}


@pytest.mark.parametrize("level", ["hf", "b3lyp"])
def test_a_bond_without_an_offset_keeps_the_hybrids_width(saved, level):
    """The runs shift the surface for every bond, so ``tilt_pairs`` holds N-N too; its class has no offset, and O-O's error is not its own."""
    inp, w = _inputs(saved), ps.class_widths(level)
    for key, lone in (("hydrazoic_acid", 2), ("triazole_124", 1), ("furan", 0)):
        mol = pc.molecules()[key]
        inp.z = {**inp.z, "tilt_pairs": np.array(sorted({tuple(sorted(p)) for q in mol.bonds.values() for p in q}))}
        got = dict(pc.predicate_widths(inp, mol, level))
        nn = [n for n, q in mol.bonds.items() if {mol.elems[i] for i in q[0]} == {"N"}]
        assert len(nn) == lone and all(got[n] == 0.02 for n in nn) and 0.02 not in {got[n] for n in mol.bonds if n not in nn}
        assert w["other"] not in {got[n] for n in mol.bonds}
    assert pc.with_offset(level, "O", "O") and not pc.with_offset(level, "S", "O") and not pc.with_offset(level, "N", "N")


def test_the_commands_find_the_engine_by_themselves(tmp_path):
    """As S4 gives them: python -I, no path set. Without a run to read they must fail on the file, not on an import."""
    import subprocess
    run = lambda *a: subprocess.run([sys.executable, "-B", "-I", str(_ROOT / "scripts" / a[0]), *a[1:]], capture_output=True, text=True, cwd=tmp_path)  # noqa: E731
    r = run("paper_shifted_corrections.py", "run", str(tmp_path), "hf", "furan", str(tmp_path / "s"))
    assert r.returncode and "FileNotFoundError" in r.stderr and "ModuleNotFoundError" not in r.stderr, r.stderr[-300:]
    r = run("paper_controls.py", "hessians", str(tmp_path))
    assert r.returncode == 0, r.stderr[-300:]


def test_the_errors_of_the_simulated_constants_have_the_covariance_asked_for(saved):
    """With no prior to speak of the fit's error is the data's own: generalised least squares with either weights."""
    inp = _inputs(saved)
    J = np.array([(inp.model_mhz(1e-5 * e) - inp.model_mhz(-1e-5 * e)) / 2e-5 for e in np.eye(3)]).T
    C = {w: inp.covariance(1e-3 if w == "0.1%" else w) for w in pc.WEIGHTS}
    inp.H = inp.H * 1e-9
    bonds = np.array([r for _, r in inp.bonds])
    for errors in pc.WEIGHTS:
        s = pc.simulated(inp, MOL, "hf", "surface", 40000, np.random.default_rng(3), size_ma=1e-9, errors=errors)
        for w in pc.WEIGHTS:
            G = np.linalg.solve(J.T @ np.linalg.solve(C[w], J), np.linalg.solve(C[w], J).T)
            want = 1e6 * np.mean(np.diag(bonds @ G @ C[errors] @ G.T @ bonds.T))
            assert np.mean(s[w, "surface"] ** 2) == pytest.approx(want, rel=0.03), (errors, w)


def test_a_calibrated_posterior_has_unit_z_and_the_error_size_is_the_asked_one(saved):
    inp = _inputs(saved)
    s = pc.simulated(inp, MOL, "hf", "surface", 40000, np.random.default_rng(5), size_ma=0)
    assert s["z"].shape == (2, 40000) and float(np.mean(s["z"])) == pytest.approx(1.0, rel=0.02)
    # its band, for all bonds and by kind: the 95% range of the rms of one normal error for a kind with one bond
    text = pc.bands([inp, inp], [s["z"], s["z"][::-1]])
    assert text.startswith("all 4 bonds of 2 molecules ") and "to hydrogen (2 of 2)" in text and "C-C, C-N, C-O (2 of 2)" in text and "C-S" not in text
    low, high = map(float, pc.bands([inp], [s["z"]]).split("to hydrogen (1 of 1) ")[1].split(";")[0].split(" to "))
    assert low == pytest.approx(0.031, abs=0.012) and high == pytest.approx(2.24, abs=0.05)
    # constants that say nothing leave the error the prior's centre has
    keep = inp.covariance
    inp.covariance = lambda *a: 1e12 * keep(*a)
    s = pc.simulated(inp, MOL, "hf", "matched", 40000, np.random.default_rng(6), errors=None)
    assert np.sqrt(np.mean(s["0.1%", "surface"] ** 2)) == pytest.approx(pc.TARGET_ERROR_MA["hf"], rel=0.02)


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


def _controls(run, value, **checks):
    """A controls file for a made-up run: every fit scores ``value``, the hybrid's refits 1.5 less, the free baseline 1 more."""
    names = {n for n, _, arms in pc.AGAINST if run["arm"] in arms} | {"hybrid_quadratic"} | {n for q in pc.PAIRS for n in q[1:] if run["arm"] == "hybrid"}
    floors = [*map(pc.label, pc.FLOORS), "no electronic", "A and B", "shared", "shared, 0.001%"]
    fit = lambda v: {"bond_rms_ma": v, "angle_rms_deg": v / 10}  # noqa: E731
    free = ["same_weights"] + ["same_weights_mp2_angles"] * (run["arm"] == "hybrid_mp2")
    return {"key": run["key"], "level": run["level"], "arm": run["arm"], "data": run.get("data", "full"), "commit": "c0", "scripts": pc.SCRIPTS,
            "fits": {n: {f: fit(value - 1.5 * (n == "hybrid_quadratic")) for f in floors} for n in names},
            "data_only": {f: {"bond_sd_ma": [1.0, None, 9.0], "determined": True} for f in floors},
            "sigma_x_ang": 0.02, "width_curve": {w: {f"{k:g}": {f: fit(value) for f in pc.WEIGHTS} for k in pc.WIDTH_TIMES} for w in ("hybrid", "separate")},
            "matched_exists": True, "data_share": {f: 0.5 for f in floors}, "free_baseline_out_of_plane_ma": 12.0, "quadratic_centre_differs_ma": 0.1,
            "free_baseline": {n: {f: fit(value + 1.0) for f in ("0.1%", "shared", "no electronic")} for n in free},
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
    as_run = next(x for x in text.splitlines() if x.startswith("| separate predicates, as run |"))
    assert "| 4.000 | -2.850 |" in as_run                                   # the run's own me_w, not a refit
    assert "| 0.1% | 4 | 1.500 | 3.000 | 3.000 | -1.500 (-1.500 to -1.500) |" in text and "| shared | 4 |" in text
    assert next(x for x in text.splitlines() if x.startswith("| 0.1% | 4 |")).endswith("| 0.500 | 9.00 |")       # of 1, 9 and a bond the data do not fix


def _rows_of(d, what):
    """{(weights, version): cells} of one comparison, and its row of repeats."""
    text = pc.table(d).splitlines()
    cells = [[c.strip() for c in x.strip("|").split("|")] for x in text if x.startswith(f"| {what} |")]
    return {(c[1], c[2]): c for c in cells if len(c) == 12}, next(c for c in cells if len(c) == 7)


def _edit(d, arm, change):
    for p in d.glob("hf_*_controls.json"):
        c = json.loads(p.read_text())
        if c["arm"] != arm:
            continue
        run = next(r for q in d.glob(f"hf_{c['key']}_*.json") if "controls" not in q.name and arm in (r := json.loads(q.read_text())) and r["arm"] == arm)
        change(c, run[arm]["bond_rms_ma"])
        p.write_text(json.dumps(c))
    return d


def test_the_comparison_shows_every_version_and_one_outcome(tmp_path):
    d = _folder(tmp_path / "a")
    rows, repeats = _rows_of(d, "hf, full, class offsets")
    assert set(rows) == {(w, v[0]) for w in ("Eq. (7)", "shared") for v in pc.VERSIONS["hybrid"]}
    first = rows["Eq. (7)", "as run"]
    assert first[3:7] == ["4", "1.150", "4.000", "-2.850"] and first[11].split(";")[0] == "more accurate"
    assert [c[11] for k, c in rows.items() if k != ("Eq. (7)", "as run")] == [""] * 5
    low, high = (float(v) for v in first[8].split(" to "))
    assert first[9] == f"{low / 4:+.0%} to {high / 4:+.0%}" and first[10] == "-0.285"
    assert rows["Eq. (7)", "in symmetry"][6] == "-1.850"
    assert rows["shared", "as run"][4:7] == ["1.500", "4.000", "-2.500"] and rows["shared", "in symmetry"][6] == "-1.500"
    assert repeats[1].startswith("-1.850") and repeats[2].startswith("-1.500") and repeats[3].startswith("-1.500") and repeats[3].endswith("; 4")
    assert repeats[4].endswith("; 3") and repeats[5].endswith("; 4")                                             # none of these four is disputed
    mp2, _ = _rows_of(d, "hf, full, MP2")
    assert set(mp2) == {(w, v[0]) for w in ("Eq. (7)", "shared") for v in pc.VERSIONS["hybrid_mp2"]}


@pytest.mark.parametrize("arm,what", [("hybrid", "hf, full, class offsets"), ("hybrid_mp2", "hf, full, MP2")])
def test_every_version_can_undo_the_outcome(tmp_path, arm, what):
    """D-514: the same rule for all: both weights, every form of the separate predicates."""
    def clear(c, h):                                                         # every rival clearly worse
        for where in ("free_baseline", "fits"):
            for n in c[where]:
                for w in c[where][n]:
                    c[where][n][w]["bond_rms_ma"] = h + (0.0 if n == "hybrid_quadratic" else 3.0)
    assert _rows_of(_edit(_folder(tmp_path / "0"), arm, clear), what)[0]["Eq. (7)", "as run"][11].split(";")[0] == "more accurate"
    for i, (w, (_, where, name)) in enumerate(((w, v) for w in pc.WEIGHTS for v in pc.VERSIONS[arm])):
        if (w, where, name) == ("0.1%", "free_baseline", "same_weights"):
            continue                                                         # changing the run's own baseline is caught by load()

        def as_good(c, h):
            clear(c, h)
            c[where][name][w]["bond_rms_ma"] = h + (0.3 if c["key"] == "furan" else -0.1)
        assert _rows_of(_edit(_folder(tmp_path / str(i + 1)), arm, as_good), what)[0]["Eq. (7)", "as run"][11].split(";")[0] == "undecided", (w, where, name)

    def gone(c, h):
        clear(c, h)
        del c["free_baseline"]["same_weights"]["shared"]
    with pytest.raises(SystemExit, match="no fit 'as run' with the weights shared"):
        pc.table(_edit(_folder(tmp_path / "x"), arm, gone))


def test_the_repeats_never_change_the_outcome_and_formaldehydes_second_reference_is_one_of_them(tmp_path):
    def other(c, h):
        c["fits"]["same_weights"]["no electronic"]["bond_rms_ma"] = 0.1      # the reverse without the electronic term
        if c["key"] == "formaldehyde":
            c["fits"]["hybrid_quadratic"]["0.1%"]["second_bond_rms_ma"], c["fits"]["same_weights"]["0.1%"]["second_bond_rms_ma"] = 9.0, 1.0
        if c["key"] == "ketene":
            del c["fits"]["hybrid_quadratic"]["A and B"]
    rows, repeats = _rows_of(_edit(_folder(tmp_path), "hybrid", other), "hf, full, class offsets")
    assert rows["Eq. (7)", "as run"][11].split(";")[0] == "more accurate" and repeats[2].startswith("+1.400") and repeats[3].endswith("; 3")
    d = np.array([1.0, 1.1, 1.2, 1.3]) - 3.0                                 # furan, ketene, formaldehyde, thiazole
    d[2] = 8.0
    assert repeats[6].startswith(f"{d.mean():+.3f}")


def test_the_repeat_leaves_out_the_molecule_farthest_from_the_mean_and_the_disputed_ones(tmp_path):
    """Not the one with the largest difference (formaldehyde here), and not the one nearest the mean."""
    want = {"furan": -5.0, "ketene": -4.8, "formaldehyde": -5.1, "thiazole": -1.0, "acrolein": -4.9}

    def change(c, h):
        if c["key"] in want:
            c["fits"]["same_weights"]["0.1%"]["bond_rms_ma"] = h - want[c["key"]]
    d = _edit(_folder(tmp_path, (*want, "sulfur_dioxide")), "hybrid", change)
    _, repeats = _rows_of(d, "hf, full, class offsets")
    assert repeats[4].startswith(f"{np.mean([-5.0, -4.8, -5.1, -4.9]):+.3f}") and repeats[4].endswith("; 4")
    assert repeats[5].startswith(f"{np.mean([-5.0, -4.8, -5.1, -1.0]):+.3f}") and repeats[5].endswith("; 4")      # acrolein's source prints two structures
    assert set(pc.DISPUTED) == {"aziridine", "formic_acid", "dimethyl_ether", "maleic_anhydride", "thioformaldehyde", "acrolein"}


def test_the_refit_gets_the_molecules_own_frequency_calculation(tmp_path, monkeypatch):
    np.savez(tmp_path / "hf_furan_hybrid_inputs.npz", x=1)
    (tmp_path / "hf_furan_hybrid.json").write_text(json.dumps({"key": "furan", "level": "hf"}))
    seen = []
    monkeypatch.setattr(pc, "fits", lambda run, npz, mol, h: seen.append(h) or {"checks": {}})
    pc.fit_all(tmp_path)
    np.savez(tmp_path / "hf_furan_theory_hessian.npz", coords=np.ones((9, 3)))
    (tmp_path / "hf_furan_hybrid_controls.json").unlink()
    pc.fit_all(tmp_path)
    assert seen[0] is None and seen[1]["coords"].shape == (9, 3)


def test_refits_side_by_side_are_the_same_set_and_a_failed_one_stops_the_command(tmp_path, monkeypatch, capsys):
    for k in ("furan", "ketene", "thiazole", "benzene"):
        np.savez(tmp_path / f"hf_{k}_hybrid_inputs.npz", x=1)
        if k != "benzene":                                        # its run has not finished: the arrays are saved first
            (tmp_path / f"hf_{k}_hybrid.json").write_text(json.dumps({"key": k, "level": "hf"}))
    monkeypatch.setattr(pc, "fits", lambda run, npz, mol, h: {"checks": {}, "of": f"{run['key']} {mol.key} {npz.name}"})     # inherited by the processes
    pc.fit_all(tmp_path, processes=2)
    assert "hf_benzene_hybrid: no result file, not refitted" in capsys.readouterr().out
    assert {p.name: json.loads(p.read_text())["of"] for p in tmp_path.glob("*_controls.json")} == {
        f"hf_{k}_hybrid_controls.json": f"{k} {k} hf_{k}_hybrid_inputs.npz" for k in ("furan", "ketene", "thiazole")}
    (tmp_path / "hf_ketene_hybrid_controls.json").unlink()

    def fails(run, npz, mol, h):
        raise ValueError(f"{run['key']} failed")
    monkeypatch.setattr(pc, "fits", fails)
    with pytest.raises(ValueError, match="ketene failed"):         # and the two finished ones are not made again
        pc.fit_all(tmp_path, processes=2)


def _with_published(d, shift: dict, level="CCSD(T)"):
    """Published corrections for the class-offset refits of ``d``: the constants alone move a bond by shift[molecule]."""
    for p in d.glob("hf_*_hybrid*_controls.json"):
        c = json.loads(p.read_text())
        if c["arm"] == "hybrid" and c["key"] in shift:
            c["published"] = {"constants": 9, "of": 9, "level": level, "reference_misses": 1e-4}
            for n in ("hybrid_quadratic", "same_weights", "matched", "none"):
                c["fits"][n]["published"] = {"bond_rms_ma": 2.0, "angle_rms_deg": 0.1}
            c["fits"]["none"]["published"]["bond_err_ma"] = {"a": shift[c["key"]]}
            p.write_text(json.dumps(c))
    return d


def test_the_reduced_data_take_the_test_of_the_references_from_the_full_runs(tmp_path):
    """Their folder has no full runs. What the constants of one species alone do to a bond (here 5 mA) says nothing about the reference."""
    from test_paper_figures import _rows, _write
    keys = ("furan", "ketene", "formaldehyde", "thiazole")
    main, thin = _with_published(_folder(tmp_path / "main"), {"furan": 0.1, "ketene": 0.9, "formaldehyde": 0.2}), tmp_path / "thin"
    rows = [r for i, k in enumerate(keys) for d in ("natural", "parent") for r in _rows(k, "hf", 1.0 + i / 10, data=d)]
    _write(thin, rows)
    for r in rows:
        if r["arm"] != "theory":
            (thin / f"hf_{r['key']}_{r['arm']}_{r['data']}_controls.json").write_text(json.dumps(_controls(r, 3.0)))
    _with_published(thin, {"furan": 5.0, "ketene": 5.0, "formaldehyde": 5.0})
    with pytest.raises(SystemExit, match=r"no full-data refit of furan, formaldehyde, ketene here.*<main_dir>"):
        pc.table(thin)
    text = pc.table(thin, main)
    assert text.count("mean of the 2 whose reference moves by at most 0.5 mA") == 2 and "| 0.900 |" in text and "| 5.000 |" not in text
    assert "full data" not in text                                           # nothing of the main runs is averaged here
    other = tmp_path / "other"
    other.mkdir()
    for p in main.glob("*.json"):
        (other / p.name).write_text(p.read_text().replace('"c0"', '"c1"'))
    with pytest.raises(SystemExit, match="another commit"):
        pc.table(thin, other)


def test_only_test_molecules_are_refitted_and_only_once(tmp_path, monkeypatch):
    """Isocyanic acid's nearly linear angle leaves its matched prior undefined; no table uses it (D-512)."""
    for key in ("furan", "isocyanic_acid", "ketene"):
        np.savez(tmp_path / f"hf_{key}_hybrid_inputs.npz", x=1)
        (tmp_path / f"hf_{key}_hybrid.json").write_text(json.dumps({"key": key, "level": "hf"}))
    (tmp_path / "hf_ketene_hybrid_controls.json").write_text(json.dumps({"scripts": pc.SCRIPTS}))
    seen = []
    monkeypatch.setattr(pc, "fits", lambda run, npz, mol, h: seen.append(run["key"]) or {"checks": {}})
    pc.fit_all(tmp_path)
    assert seen == ["furan"] and not (tmp_path / "hf_isocyanic_acid_hybrid_controls.json").exists()


def test_published_corrections_are_averaged_with_and_without_the_references_the_constants_move(tmp_path):
    d, miss = _folder(tmp_path), {"furan": 1e-4, "ketene": -2e-4, "formaldehyde": 1.5e-3, "thiazole": None}
    for i, (key, v) in enumerate(miss.items()):
        p = d / f"hf_{key}_hybrid_controls.json"
        c = json.loads(p.read_text())
        if v is not None:
            c["published"] = {"constants": 9, "of": 9, "level": "CCSD(T)", "reference_misses": v}
            for n in ("hybrid_quadratic", "same_weights", "matched"):
                c["fits"][n]["published"] = {"bond_rms_ma": float(i + 1), "angle_rms_deg": 0.1}
            c["fits"]["none"]["published"] = {"bond_rms_ma": 0.2, "angle_rms_deg": 0.1, "bond_err_ma": {"a": 0.1, "b": {"furan": -0.3, "ketene": -0.71}.get(key, 0.5)}}
        p.write_text(json.dumps(c))
    text = pc.table(d)
    row = lambda start: [q.strip() for q in next(x for x in text.splitlines() if x.startswith(start)).split("|")]  # noqa: E731
    assert row("formaldehyde (CCSD(T))")[2] == "+0.150" and row("mean of 3 |")[5:8] == ["2.000"] * 3
    assert row("ketene (CCSD(T))")[2:4] == ["-0.020", "0.710"] and row("furan (CCSD(T))")[3] == "0.300"             # the size of the change, whatever its sign
    assert row("mean of the 2 whose reference moves by at most 0.5 mA")[5:9] == ["2.000"] * 3 + ["0.200"]           # furan and formaldehyde: a miss in A is no reason
    p = d / "hf_furan_hybrid_controls.json"                                  # constants that do not fix the structure say nothing about the reference
    c = json.loads(p.read_text())
    del c["fits"]["none"]["published"]
    p.write_text(json.dumps(c))
    text = pc.table(d)
    assert row("mean of the 1 whose reference moves by at most 0.5 mA")[5:8] == ["3.000"] * 3 and row("furan (CCSD(T))")[3] == "-"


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


def test_a_molecule_without_an_offset_keeps_its_minimum(saved):
    """Sulfur dioxide with class offsets has no target: the centre stays, and the prior is the surface's own."""
    inp = _inputs(saved)
    x0, H0 = inp.z["coords_theory"], inp.z["hessian_ha_per_bohr2"]
    rows, centre = pc.one_hessian(inp, x0, H0, {})
    assert np.array_equal(centre, x0) and np.sum(rows(np.array([0.001, 0.0, 0.0])) ** 2) > 0
    pool = pc.molecules()
    assert [k for k in pb.HELD_OUT if not pc.has_offset(pool[k], "hf")] == ["sulfur_dioxide"] == [k for k in pb.HELD_OUT if not pc.has_offset(pool[k], "b3lyp")]


def test_refits_of_other_scripts_are_refused_and_made_again(tmp_path, monkeypatch):
    d = _folder(tmp_path, keys=("furan", "ketene"))
    p = d / "hf_furan_hybrid_controls.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), "scripts": "old"}))
    with pytest.raises(SystemExit, match="another version of the scripts"):
        pc.table(d)
    for k in ("furan", "ketene"):
        (d / f"hf_{k}_hybrid_inputs.npz").write_bytes(b"")
        (d / f"hf_{k}_hybrid.json").write_text(json.dumps({"key": k, "level": "hf"}))
    made = []
    monkeypatch.setattr(pc, "fits", lambda run, *a: made.append(run["key"]) or {"checks": {}})
    pc.fit_all(d)
    assert made == ["furan"] and json.loads(p.read_text())["scripts"] == pc.SCRIPTS


def test_a_frequency_calculation_of_another_minimum_is_refused(saved):
    run = {"key": "formaldehyde", "level": "hf", "arm": "hybrid", "data": "full", "provenance": {"commit": "a"}, "exact_step": True, "electronic_term": True}
    z = np.load(saved)
    mol = pb.molecule_pool(pb._setup("hf")[2])["formaldehyde"]
    with pytest.raises(SystemExit, match="another theory minimum"):
        pc.fits(run, saved, mol, {"coords": z["coords_theory"] + 0.01, "hessian_bohr": z["hessian_ha_per_bohr2"]})
    with pytest.raises(SystemExit, match="without the electronic contribution"):
        pc.fits({**run, "electronic_term": False}, saved, mol)


def test_published_corrections_replace_the_fits_own_and_missing_constants_are_left_out(saved, monkeypatch):
    inp = _inputs(saved)
    m, b = inp.z["masses"], inp.z["observed_mhz"]
    b0 = 0.99 * b.reshape(3, 3)                                              # the measured ones; the saved are corrected already
    monkeypatch.setattr(pb, "isotopologue_inputs", lambda mol: [
        {"name": n, "masses": list(v), "components": ["C", "A", "B"], "obs_b0_mhz": [q[2], q[0], q[1]]} for n, v, q in zip("pqr", m, b0)])
    b = b0.ravel()
    assert inp.measured_mhz(None) == pytest.approx(b, rel=1e-12)
    printed = {"p": {"vib_mhz": [10.0, 2.0, 3.0], "elec_mhz": [99.0, 99.0, None], "other_mhz": [0.1, 0.2, 0.3]}, "r": {"vib_mhz": [4.0, None, 5.0]}}
    ours = inp.z["electronic_mhz"]                                           # the electronic part is the run's, not the source's
    target, keep = inp.published(None, printed)
    assert keep.tolist() == [True] * 3 + [False] * 3 + [True, False, True]
    assert target[keep] - b[keep] == pytest.approx(np.array([10.1, 2.2, 3.3, 4.0, 5.0]) + ours[keep]) and ours.min() > 0
    f = inp.data("published", target, keep)
    u = np.zeros(inp.V.shape[1])
    assert f(u).shape == (5,)
    C = inp.covariance("published")[np.ix_(keep, keep)]
    full = inp.z["target_mhz"] - np.linalg.cholesky(inp.covariance(1e-3)) @ inp.data(1e-3)(u)         # the model's constants
    d = target[keep] - full[keep]
    assert np.sum(f(u) ** 2) == pytest.approx(d @ np.linalg.solve(C, d), rel=1e-9)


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
    assert 0 <= float(z["cpu_seconds"]) < 60
    pc.hessians(d)
    assert len(calls) == 1 and sorted(p.name for p in d.glob("*tmp*")) == []


def test_the_corrections_cost_their_number_of_hessians(tmp_path):
    bent, line = np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]), np.array([[0, 0, 1.0], [0, 0, 2.1], [0, 0, 3.3]])
    for name, x, n in (("bent", bent, 7), ("line", line, 9)):                 # 2 per vibration, 3N-6 or 3N-5, and the one in the middle
        np.savez(tmp_path / f"{name}.npz", coords=x, cpu_seconds=2.5)
        assert pc.corrections_seconds(tmp_path / f"{name}.npz") == pytest.approx(2.5 * n)


def test_the_quoted_limits_are_the_main_versions_and_the_widest(tmp_path):
    """D-518: the end farthest from zero of the adjusted interval, of the version named in advance and of the one that allows most."""
    import paper_figures as pf
    e = np.array([-0.3, 0.1, 0.4, -0.2, 0.15])
    names = [("0.1%", "as run"), ("shared", "in symmetry"), ("0.1%", "in symmetry")]
    sets, bases = dict(zip(names, [e, e - 2.0, 3 * e + 0.1])), dict(zip(names, [np.full(5, 4.0), np.full(5, 8.0), np.full(5, 5.0)]))
    ends = [max(map(abs, pf.interval(d, 1 - 0.05 / pc.FAMILY))) for d in sets.values()]
    got = pc.limits(sets, bases)
    assert got[0] == pytest.approx((ends[2], ends[2] / 5.0)) and got[1] == pytest.approx((ends[1], ends[1] / 8.0)) and ends[1] == max(ends) > 2
    assert np.array(pc.limits({k: -d for k, d in sets.items()}, bases)) == pytest.approx(np.array(got))
    rows = _rows_of(_folder(tmp_path), "hf, full, class offsets")[0]
    at = {k: (-float(c[8].split(" to ")[0]), float(c[5])) for k, c in rows.items()}
    (own, base), (far, other) = at["Eq. (7)", "in symmetry"], max(at.values())
    assert rows["Eq. (7)", "as run"][11] == (f"more accurate; Eq. (7) in symmetry allows up to {own:.2f} mA ({own / base:.0%}), "
                                             f"no version more than {far:.2f} mA ({far / other:.0%})") and far > own > 1.85


def test_the_errors_over_widths_are_split_by_kind_of_bond():
    """One value per distinct bond: formaldehyde's two equal C-H bonds count once."""
    per = lambda *v: {"hybrid": {"per_bond": [{"bond": n, "pair": p, "err_ma": e, "sd_ma": s} for n, p, e, s in v]}}  # noqa: E731
    runs = [per(("CO", [0, 1], 3.0, 2.0), ("CH", [0, 2], -1.0, 2.0), ("CH", [0, 3], 1.0, 2.0)), per(("SO", [0, 1], 4.0, 1.0), ("x", [0, 2], 4.0, None))]
    text = pc.z_by_kind(["formaldehyde", "sulfur_dioxide"], runs, "hybrid")
    rms = np.sqrt((1.5 ** 2 + 0.5 ** 2 + 4.0 ** 2) / 3)
    assert text == f"all (3 of 2) {rms:.2f}; to hydrogen (1 of 1) 0.50; C-C, C-N, C-O (1 of 1) 1.50; other (1 of 1) 4.00"


def test_the_width_curve_is_averaged_over_the_same_molecules(tmp_path):
    def change(c, h):
        i = {"furan": 0.0, "ketene": 0.1, "formaldehyde": 0.2, "thiazole": 0.7}.get(c["key"], 99.0)          # sulfur dioxide is in no average
        for n, k in enumerate(pc.WIDTH_TIMES):
            c["width_curve"]["hybrid"][f"{k:g}"] = {"0.1%": {"bond_rms_ma": n + i}, "shared": {"bond_rms_ma": 20 + n + i}}
            c["width_curve"]["separate"][f"{k:g}"] = {"0.1%": {"bond_rms_ma": 40 + n + i}, "shared": {"bond_rms_ma": 60 + n + i}}
    text = pc.table(_edit(_folder(tmp_path), "hybrid", change))
    part = text[text.index("Every width times a factor"):].splitlines()[2:4 + len(pc.WIDTH_TIMES)]
    rows = [[q.strip() for q in x.strip("|").split("|")] for x in part[2:]]
    assert "no verdict" in text and [float(r[0]) for r in rows] == list(pc.WIDTH_TIMES) and rows[0][1] == "5.0" and rows[-1][1] == "80.0"
    assert rows[0][2:] == ["0.250", "40.250", "20.250", "60.250"] and rows[4][2:] == ["4.250", "44.250", "24.250", "64.250"]
    assert "hybrid, Eq. (7) | separate predicates, in symmetry, Eq. (7) | hybrid, shared | separate predicates, shared" in part[0]


def test_the_pairs_of_refits_are_taken_from_the_same_fits(tmp_path):
    def change(c, h):
        i = {"furan": 0.0, "ketene": 0.1, "formaldehyde": 0.2, "thiazole": 0.3}.get(c["key"], 9.0)
        c["fits"]["hybrid_pool_size"]["0.1%"]["bond_rms_ma"], c["fits"]["matched_pool_size"]["0.1%"]["bond_rms_ma"] = 2.0 + i, 2.5
        if c["key"] == "ketene":
            del c["fits"]["one_hessian_unadjusted"]
    text = pc.table(_edit(_folder(tmp_path), "hybrid", change)).splitlines()
    rows = {(c[0], c[1]): c[2:] for x in text if x.startswith("| ") and len(c := [q.strip() for q in x.strip("|").split("|")]) == 7 and c[1] in ("Eq. (7)", "shared") and c[0] not in pc.HELD.values()}
    assert len(rows) == 2 * len(pc.PAIRS) and not any("accurate" in x for r in rows.values() for x in r)
    assert rows[pc.PAIRS[0][0], "Eq. (7)"][:4] == ["4", "2.150", "2.500", "-0.350"] and rows[pc.PAIRS[0][0], "shared"][3] == "+0.000"
    assert rows[pc.PAIRS[1][0], "Eq. (7)"][3] == "-0.850" and rows[pc.PAIRS[2][0], "Eq. (7)"][0] == "3" and rows[pc.PAIRS[3][0], "Eq. (7)"][0] == "4"


def test_held_parameters_keep_their_values_and_the_constants_give_the_rest(saved):
    """Against the same fit in one unknown: C=O alone moves, C-H and the angles stay at the target and the theory's values."""
    from scipy.optimize import minimize_scalar
    z = dict(np.load(saved))
    z["coords_theory"] = _bent(1.190, 1.105, 121.0)
    np.savez(saved, **z)
    inp = _inputs(saved)
    for pairs, ch in (({(0, 1): 1.3}, 1.105), ({(0, 1): 1.3, (0, 2): 1.093, (0, 3): 1.093}, 1.093)):    # a free bond's target is not used
        for which in pc.HELD:                                     # both angles end in hydrogen, so the two fits are one here
            terms = inp.held_terms(pairs, which)
            assert sorted(len(m) for m, _ in terms) == [2, 3, 3] and not any(m == (0, 1) for m, _ in terms)
            for w in (1e-3, "shared"):
                got = inp.fit_held(inp.data(w), terms)
                e = lambda r: np.linalg.solve(np.linalg.cholesky(inp.covariance(w)), z["target_mhz"] - _constants(_bent(r, ch, 121.0), z["masses"]).ravel())  # noqa: E731
                best = minimize_scalar(lambda r: e(r) @ e(r), bracket=(1.19, 1.21), tol=1e-12).x
                assert _lengths(got) == pytest.approx([best, ch], abs=1e-8) and ps.value(got, (1, 0, 2)) == pytest.approx(121.0, abs=1e-9)


def _made_up(path, key, seed=0):
    """(inputs, theory, bond targets) of a test molecule with its own isotopologues, a made-up theory minimum and made-up
    targets: a run's arrays as far as the fits with held parameters read them."""
    from backend.quantum import _detect_bonds
    mol, rng = pc.molecules()[key], np.random.default_rng(seed)
    x, elems = np.asarray(pb.reference_coords(mol), float), list(mol.elems)
    V = ps.symmetric_space(elems, x)
    theory = x + (V @ rng.uniform(-0.01, 0.01, V.shape[1])).reshape(x.shape)
    masses = np.array([i["masses"] for i in pb.isotopologue_inputs(mol)], float)
    ax = np.tile(np.arange(3), len(masses))
    b = _constants(x, masses).ravel()
    np.savez(path, coords_answer=x, coords_gradient=x, coords_theory=theory, masses=masses, constant_species=np.repeat(np.arange(len(masses)), 3), constant_axis=ax,
             observed_mhz=b, target_mhz=b, sigma_stated_mhz=1e-6 * b, sigma_correction_mhz=1e-3 * b, rho=0.9, axis_correlation=np.eye(3), alpha_per_ha=1.0,
             hessian_ha_per_bohr2=np.eye(x.size), gradient_ha_per_bohr=np.zeros(x.size))
    kinds = {}                                                    # one target for the bonds the symmetry makes equal
    pairs = {(i, j): kinds.setdefault(round(float(np.linalg.norm(x[i] - x[j])), 4), float(np.linalg.norm(theory[i] - theory[j])) + rng.uniform(-0.02, 0.02))
             for i, j in (tuple(sorted(map(int, p))) for p in _detect_bonds(x, elems)) if "H" in (elems[i], elems[j])}
    with contextlib.redirect_stdout(io.StringIO()):
        return pc.Inputs(path, elems), theory, pairs


def _with_held_values(elems, x, pairs):
    """x with every hydrogen moved along its own bond to the target: no angle changes, so these are all the held values at once."""
    x = np.array(x)
    for (i, j), r in pairs.items():
        h, o = (i, j) if elems[i] == "H" else (j, i)
        x[h] = x[o] + (x[h] - x[o]) * r / np.linalg.norm(x[h] - x[o])
    return x


@pytest.mark.parametrize("key", pb.HELD_OUT)
def test_held_values_never_contradict_each_other_and_the_rest_is_found(key, tmp_path):
    """Rings, planar atoms and CH2 groups included, whose held angles depend on each other. The constants are those of the theory
    minimum made 0.4% larger, which keeps its angles, with the hydrogens at their targets: the fit must return it."""
    inp, theory, pairs = _made_up(tmp_path / "x.npz", key)
    for which in pc.HELD:
        terms = inp.held_terms(pairs, which)
        if terms is None:
            assert key == "sulfur_dioxide" and which == "held_hydrogen"
            continue
        start = _with_held_values(inp.elems, theory, pairs)
        assert max(abs(ps.value(start, m) - c) for m, c in terms) < 1e-9
        true = _with_held_values(inp.elems, 1.004 * theory, pairs)
        got = inp.fit_held(inp.data(target=_constants(true, inp.z["masses"]).ravel()), terms)
        assert max(abs(ps.value(got, m) - c) / (1 if len(m) == 2 else 75) for m, c in terms) < 2e-5
        assert max(abs(ps.value(got, m) - ps.value(true, m)) for m, _ in inp.bonds) < 2e-5


@pytest.mark.parametrize("key, weights", [("furan", "shared"), ("maleic_anhydride", "own"), ("cyclopropanone", 1e-3)])
def test_a_held_fit_of_constants_it_cannot_meet_is_still_the_least_squares_answer(key, weights, tmp_path):
    """Constants 0.1% off, so the rows stay large, and a theory minimum that is symmetric only to 0.01 mA, as the saved ones are: its
    held angles then disagree slightly. At the answer the sum of squares has no slope but along the held members' own rows."""
    inp, theory, pairs = _made_up(tmp_path / "x.npz", key)
    inp.z["coords_theory"] = theory + np.random.default_rng(3).uniform(-1e-5, 1e-5, theory.shape)
    b = inp.z["target_mhz"] = inp.z["target_mhz"] * (1 + 1e-3 * np.cos(1.7 * np.arange(inp.z["target_mhz"].size)))
    data, terms = inp.classic_data() if weights == "own" else inp.data(weights), inp.held_terms(pairs, "held_angles")
    x = inp.fit_held(data, terms)
    u, h = inp.V.T @ (x - inp.x).ravel(), 1e-5
    J = np.array([(data(u + h * e) - data(u - h * e)) / (2 * h) for e in np.eye(len(u))]).T
    R = np.array([(ps.bond_row(x, *m) if len(m) == 2 else ps.angle_row(x, m) / 75) @ inp.V for m, _ in terms])
    free = np.linalg.svd(R)[2][np.linalg.matrix_rank(R, tol=1e-5):].T
    assert free.shape[1] and data(u) @ data(u) > 5 and len(b) > len(u)
    step = free @ np.linalg.lstsq(J @ free, -data(u), rcond=None)[0]                                       # what a last Gauss-Newton step would still move
    assert max(abs(r @ step) for _, r in inp.bonds) < 1e-6
    assert 1e-7 < max(abs(ps.value(x, m) - c) / (1 if len(m) == 2 else 75) for m, c in terms) < 5e-5


def test_held_values_that_no_structure_has_are_refused(saved):
    """The angles of a planar atom add up to 360 degrees: off by 0.001 they are met as nearly as they can be, off by 1 there is no fit."""
    inp = _inputs(saved)
    terms = lambda extra: [((0, 2), 1.10), ((1, 0, 2), 121.0 + extra), ((2, 0, 3), 118.0)]  # noqa: E731
    got = inp.fit_held(inp.data(), terms(1e-3))
    assert [ps.value(got, m) for m in ((1, 0, 2), (2, 0, 3))] == pytest.approx([121.0002, 117.9996], abs=2e-5) and _lengths(got)[1] == pytest.approx(1.10, abs=1e-8)
    with pytest.raises(ValueError, match="together"):
        inp.fit_held(inp.data(), terms(1.0))


def test_a_refit_that_least_squares_leaves_short_is_finished(saved, monkeypatch):
    """D-530: least squares stopped 11 mA short for furan. Wherever it stops, the refit ends where the sum has no slope, or not at all."""
    inp = _inputs(saved)
    rows = (inp.data("shared"), inp.surface())
    total = lambda u: sum(float(r(u) @ r(u)) for r in rows)  # noqa: E731
    want = inp.fit(*rows)
    at = inp.V.T @ (want - inp.x).ravel()
    for e in 1e-5 * np.eye(len(at)):                              # the step still to be made along each displacement, in units of e
        up, down = total(at + e), total(at - e)
        assert abs(up - down) / (up + down - 2 * total(at)) / 2 < 2e-3
    stop = lambda far: lambda f, x0, **k: SimpleNamespace(x=x0 + far)  # noqa: E731
    for far in (0.0, 0.01):
        monkeypatch.setattr(pc, "least_squares", stop(far))
        assert np.abs(inp.fit(*rows) - want).max() < 1e-8


def test_the_minimum_is_reached_along_a_narrow_valley_and_where_the_rows_cannot_be_met():
    valley = lambda t: np.array([(t[0] - 20 * t[1] ** 2) / 1e-5, (t[1] - 0.05) / 1e-2])  # noqa: E731
    assert pc.minimum(valley, np.zeros(2)) == pytest.approx([0.05, 0.05], abs=1e-7)
    assert pc.minimum(lambda t: np.array([((t[0] - 0.01) ** 2 + 1e-4) / 1e-6]), [0.0]) == pytest.approx([0.01], abs=1e-7)     # the row has no slope there
    bowl = lambda c: lambda t: np.array([1.0 + 1e4 * (t @ t + c * t[0] * t[1])])  # noqa: E731
    assert pc.minimum(bowl(1.5), [1e-3, 5e-4]) == pytest.approx([0.0, 0.0], abs=1e-7)
    for f, n in ((bowl(4.0), 2), (lambda t: np.array([1.0 + 1e4 * t[0] * t[1]]), 2), (lambda t: np.array([1.0]), 1)):        # saddles; nothing to go by
        with pytest.raises(ValueError):
            pc.minimum(f, np.zeros(n))


def test_what_is_held_depends_on_the_kind_of_parameter():
    class Ring:                                                   # O-C-C-H: one skeleton angle, one with hydrogen
        elems, z = ["O", "C", "C", "H"], {"coords_theory": np.array([[0.0, 0, 0], [1.2, 0, 0], [2.0, 1.1, 0], [3.1, 1.1, 0]])}
        bonds, angles = [((0, 1), 0), ((1, 2), 0), ((2, 3), 0)], [((0, 1, 2), 0), ((1, 2, 3), 0)]
    held = lambda o, w: [m for m, *_ in pc.Inputs.held_terms(o, {}, w)]  # noqa: E731
    assert held(Ring, "held_hydrogen") == [(2, 3), (1, 2, 3)] and held(Ring, "held_angles") == [(2, 3), (0, 1, 2), (1, 2, 3)]

    class Bare(Ring):
        elems = ["O", "S", "O", "O"]
    assert pc.Inputs.held_terms(Bare, {}, "held_hydrogen") is None and held(Bare, "held_angles") == [(0, 1, 2), (1, 2, 3)]

    class Water(Ring):
        elems, bonds, angles = ["O", "H", "H"], [((0, 1), 0)], [((1, 0, 2), 0)]
    assert pc.Inputs.held_terms(Water, {}, "held_hydrogen") is None                             # nothing would be left to fit


def test_the_held_fits_are_compared_on_the_molecules_that_have_them(tmp_path):
    def change(c, h):
        i = {"furan": 0.0, "ketene": 0.1, "formaldehyde": 0.2, "thiazole": 0.3}.get(c["key"], 9.0)
        c["fits"]["hybrid_quadratic"]["0.1%"]["bond_rms_ma"], c["fits"]["hybrid_quadratic"]["shared"]["bond_rms_ma"] = 1.0 + i, 5.0 + i
        c["fits"]["held_hydrogen"] = {"0.1%": {"bond_rms_ma": 4.0}, "own": {"bond_rms_ma": 3.0 + 2 * i}}
        if c["key"] != "ketene":
            c["fits"]["held_hydrogen"]["shared"] = {"bond_rms_ma": 2.0}
    text = pc.table(_edit(_folder(tmp_path), "hybrid", change)).splitlines()
    first = next(i for i, x in enumerate(text) if x.startswith("Some parameters held"))
    rows = [[q.strip() for q in x.strip("|").split("|")] for x in text[first + 4:first + 4 + 3 * len(pc.HELD)]]
    assert "no verdict" in text[first] and [r[1] for r in rows[:3]] == ["Eq. (7)", "shared", "own"]
    assert rows[0][2:6] == ["4", "1.150", "4.000", "-2.850"] and rows[1][2:6] == ["3", "5.167", "2.000", "+3.167"]
    assert rows[2][2:6] == ["4", "1.150", "3.300", "-2.150"] and [r[2] for r in rows[3:]] == ["0"] * 3 and "too few" in rows[3][6]


def test_the_targets_before_the_ring_step_are_theory_less_offset():
    from backend.spectral.bond_offset_tilt import bond_targets, offsets_for_level
    pool = pc.molecules()
    moved = {}
    for key in ("formaldehyde", "thiophene"):
        x, off = pb.reference_coords(pool[key]), offsets_for_level(*pb.LEVELS["hf"])[0]
        raw = pc.targets_before_the_rings("hf", pool[key], x)
        pairs, used, rows = bond_targets(list(pool[key].elems), x, off)
        assert set(raw) == {tuple(sorted(p)) for p in pairs}
        for p, r in zip(pairs, rows):
            assert raw[tuple(sorted(p))] == pytest.approx(r["theory_ang"] - 1e-3 * r["offset_ma"], abs=1e-9)
        moved[key] = max(1e3 * abs(raw[tuple(sorted(p))] - t) for p, t in zip(pairs, used))
    assert moved["formaldehyde"] < 0.01 and 15 < moved["thiophene"] < 30


def test_single_substitution_data_have_their_own_comparison(tmp_path):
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
    got, _ = _rows_of(tmp_path, "hf, natural, class offsets")
    assert got["shared", "as run"][6] == "-1.985" and got["shared", "in symmetry"][6] == "-0.485" and got["Eq. (7)", "as run"][11].split(";")[0] == "more accurate"
    assert "hf, natural, MP2" not in pc.table(tmp_path) and "parent, class offsets" not in pc.table(tmp_path)


def test_the_design_simulation_covers_every_comparison_and_applies_the_whole_rule(saved, tmp_path, monkeypatch):
    import shutil
    d = tmp_path / "out"
    d.mkdir()
    for k in ("formaldehyde", "ketene", "furan"):
        for end in ("hybrid", "hybrid_natural", "hybrid_mp2", "hybrid_parent"):
            shutil.copy(saved, d / f"hf_{k}_{end}_inputs.npz")
    monkeypatch.setattr(pb, "molecule_pool", lambda aub: {k: MOL for k in ("formaldehyde", "ketene", "furan")})

    def cells(text):
        rows = [[q.strip() for q in x.strip("|").split("|")] for x in text.splitlines() if x.startswith("| hf")]
        return {(r[0], r[2], r[3]): r[4:] for r in rows}
    text = pc.power(d, draws=300)
    got = cells(text)
    assert len(got) == (3 + 2 + 3) * 3 and "parent" not in text
    assert ("hf, full, MP2", "independent, the pool's sizes", "none") not in got
    assert {k[0] for k in got} == {"hf, full, class offsets", "hf, full, MP2", "hf, natural, class offsets"}
    a, b = (got["hf, full, class offsets", "the surface's", e] for e in ("as Eq. (7) says", "none"))
    assert a != b and all(len(v) == 12 for v in got.values())
    assert all((v[1] == v[4] == "-") == ("MP2" in k[0]) for k, v in got.items())                    # the pool's widths are the offsets' own
    percent = lambda v: float(v.strip("%"))  # noqa: E731
    for v in got.values():                                                   # the widest version is never below the first
        assert float(v[11].split(";")[0]) >= float(v[10].split(";")[0]) - 0.005
    assert all((v[9] == "-") == ("MP2" in k[0]) for k, v in got.items()) and text.count("both priors of 2(b)") == 2 * 3 * 3
    for v in got.values():                                                   # the whole rule is met no more often than its first line is clear
        assert percent(v[7]) + percent(v[8]) <= percent(v[6]) + 1e-9
    # the half-widths are those of 99.2% intervals: the adjustment for six comparisons, from the spread over molecules
    from scipy.stats import t as student
    sims = [pc.simulated(pc.Inputs(d / f"hf_{k}_hybrid_inputs.npz", MOL.elems), MOL, "hf", "surface", 300, np.random.default_rng([20261230, j]), None, None)
            for j, k in enumerate(k for k in pb.HELD_OUT if k in ("formaldehyde", "ketene", "furan"))]
    v = np.array([x["0.1%", "surface"] - x["0.1%", "same_weights"] for x in sims])
    half = student.ppf(1 - 0.05 / 6 / 2, 2) * v.std(axis=0, ddof=1) / np.sqrt(3)
    assert got["hf, full, class offsets", "the surface's", "none"][0] == f"{v.mean():+.3f} ({half.mean():.3f})"
    # a rival that is far worse in every version is found out, one that equals the hybrid is not
    real = pc.simulated

    def fake(shift):
        def run(*a, **k):
            out = real(*a, **k)
            for w in pc.WEIGHTS:
                for q in ("same_weights", "class_widths"):
                    out[w, q] = out[w, "surface"] + shift * (1 if (w, q) != ("shared", "class_widths") else (abs(shift) > 5))
            return out
        return run
    for shift, full, mp2 in ((9.0, 100.0, 100.0), (1.0, 0.0, 100.0)):         # the class widths count where there are class offsets
        monkeypatch.setattr(pc, "simulated", fake(shift))
        got = cells(pc.power(d, draws=100))
        assert percent(got["hf, full, class offsets", "the surface's", "none"][7]) == full, shift
        assert percent(got["hf, full, MP2", "the surface's", "none"][7]) == mp2, shift
        assert percent(got["hf, full, class offsets", "the surface's", "none"][9]) == 0.0            # the hybrid is the better one here
    monkeypatch.setattr(pc, "simulated", fake(-9.0))
    got = cells(pc.power(d, draws=100))
    assert percent(got["hf, full, class offsets", "the surface's", "none"][9]) == percent(got["hf, full, class offsets", "the surface's", "none"][8]) == 100.0


def test_every_stored_fit_is_the_least_squares_answer(saved, monkeypatch):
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
    z["electronic_mhz"] = b * np.tile([1.6e-3, 1e-4, 5e-5], 3)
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
    run = {"key": "formaldehyde", "level": "hf", "arm": "hybrid", "data": "full", "exact_step": True, "electronic_term": True, "provenance": {"commit": "c0"},
           "hybrid": {"bond_rms_ma": 0.0}, "me_w": pb.score_coords(MOL, pb.me_fit(MOL, None, z["coords_theory"], s, centres=centres, data_rows=free)),
           "me": pb.score_coords(MOL, pb.me_fit(MOL, rows, z["coords_theory"], s, centres=centres))}
    theory_h = _surface(z["coords_theory"]) * ps.BOHR ** 2
    with contextlib.redirect_stdout(io.StringIO()):
        out = pc.fits(run, saved, MOL, {"coords": z["coords_theory"], "hessian_bohr": theory_h})
    assert max(out["checks"][k] for k in ("free_baseline_differs_ma", "free_own_weights_differs_ma")) < 1e-3
    assert max(out["checks"][k] for k in ("covariance_differs", "same_rows")) < 1e-9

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
    # without the electronic term, without C, with the widths of the reference pool, and with the shared-error weights:
    # common along a, b, c, the rest independent
    bare, big = z["target_mhz"] - z["electronic_mhz"], z["cov_mhz2"] + np.diag(np.tile([0, 0, 1e12], 3))
    heavy = np.repeat([any(q == "H" and w > 1.5 for q, w in zip(MOL.elems, i["masses"])) for i in want], 3)
    assert heavy.any() and not heavy.all()
    ax = np.tile(np.arange(3), 3)
    def axes(m, x=_bent(1.206, 1.101, 121.7)):
        y = x - m @ x / m.sum()
        return np.linalg.eigh(np.eye(3) * (m @ y ** 2).sum() - (m[:, None] * y).T @ y)[1]
    turned = 1e-3 * B[:, None] * np.vstack([(axes(m).T @ axes(z["masses"][0])) ** 2 for m in z["masses"]])         # HDCO's axes are 5 degrees from the parent's
    assert 5e-3 < turned[6, 1] / B[6] * 1e3 < 2e-2
    shared = turned @ turned.T + np.diag((1e-6 * B) ** 2 + (np.where(heavy, 3e-4, 1e-4) * B) ** 2)
    pool = ps.class_widths("hf")
    own_widths = lambda q: np.array([(q[0] - tilt[0]) / pool["C-C, C-N, C-O"], (q[1] - tilt[1]) / pool["to hydrogen"],  # noqa: E731
                                     *(A / ps.ANGLE_ERROR_DEG["hf"] * v for v in angle_rows(q, theory))])
    cases |= {(n, "no electronic"): (z["cov_mhz2"], q, bare) for n, q in (("hybrid_quadratic", surface), ("matched", matched))}
    cases |= {(n, "shared"): (shared, q) for n, q in (("hybrid_quadratic", surface), ("same_weights", pred(tilt, theory)), ("class_widths", own_widths))}
    cases |= {("class_widths", "0.1%"): (z["cov_mhz2"], own_widths), ("same_weights", "A and B"): (big, pred(tilt, theory))}
    part = 1e-3 * pc.TARGET_ERROR_MA["hf"] / s
    near = ps.ANGLE_ERROR_DEG["hf"] / ps.ANGLE_ERROR_LESS_AMMONIA_DEG["hf"]
    cases |= {("hybrid_pool_size", "0.1%"): (z["cov_mhz2"], lambda q: surface(q, part ** -2)), ("matched_pool_size", "shared"): (shared, lambda q: matched(q) / part),
              ("class_widths_less_ammonia", "0.1%"): (z["cov_mhz2"], lambda q: own_widths(q) * np.r_[1, 1, np.full(len(MOL.angles), near)])}
    turn = lambda t: lambda q: pred(tilt, theory)(q) * np.r_[1, 1, np.full(len(MOL.angles), 1 / t)]  # noqa: E731
    cases |= {("angles_half", "0.1%"): (z["cov_mhz2"], turn(0.5)), ("angles_double", "shared"): (shared, turn(2.0))}
    # held: C-H at its target, the angles at the theory's, C=O from the constants alone (D-529)
    held = lambda q: np.array([(q[1] - tilt[1]) / 1e-7, (q[2] - theory[2]) / (1e-7 * _ANGLE_SIGMA_PER_ANG)])  # noqa: E731
    cases |= {(n, w): (c, held) for n in pc.HELD for w, c in (("0.1%", z["cov_mhz2"]), ("shared", shared), ("own", own))}
    monkeypatch.setattr(pc, "UNDETERMINED_ANG", 1e-7)             # where the constants leave a bond open there is no such fit
    asked, real = [], pc.Inputs.held_terms                        # here the two fits are one: each must still be asked for by its own name
    monkeypatch.setattr(pc.Inputs, "held_terms", lambda self, targets, which: asked.append((which, len(targets))) or real(self, targets, which))
    with contextlib.redirect_stdout(io.StringIO()):
        assert not set(pc.HELD) & set(pc.fits(run, saved, MOL)["fits"])
    assert asked == [(n, 3) for n in pc.HELD]
    # before the step that closes the rings: theory less the offsets, not the targets of the run
    raw = pc.targets_before_the_rings("hf", MOL, z["coords_theory"])
    raw = (raw[0, 1], raw[0, 2], theory[2])
    assert min(abs(raw[0] - tilt[0]), abs(raw[1] - tilt[1])) > 2e-3
    x_raw = pc.one_hessian(inp, z["coords_theory"], theory_h, {(0, 1): raw[0], (0, 2): raw[1], (0, 3): raw[1]})[1]
    K = np.linalg.cholesky(ps.KELVIN_PER_HARTREE / ps.prior_widths(z["coords_theory"], theory_h, [(0, 1), (0, 2), (0, 3)], [(1, 0, 2), (1, 0, 3), (2, 0, 3)], s)["temperature_k"]
                           * theory_h / ps.BOHR ** 2 + 1e-9 * np.eye(12)).T
    cases |= {("same_weights_unadjusted", "0.1%"): (z["cov_mhz2"], pred(raw, theory)),
              ("one_hessian_unadjusted", "shared"): (shared, lambda q: K @ (pc.aligned(_bent(*q), x_raw) - x_raw).ravel())}
    assert out["targets_moved_ma"] == pytest.approx(1e3 * max(abs(raw[0] - tilt[0]), abs(raw[1] - tilt[1])), abs=1e-6)
    for name, cov, to in (("no electronic", z["cov_mhz2"], bare), ("shared", shared, z["target_mhz"])):
        W = np.linalg.cholesky(np.linalg.inv(cov)).T
        x = pb.me_fit(MOL, None, z["coords_theory"], s, centres=centres, data_rows=lambda c: W @ (to - _constants(c, z["masses"]).ravel()))
        assert out["free_baseline"]["same_weights"][name]["bond_rms_ma"] == pytest.approx(pb.score_coords(MOL, x)["bond_rms_ma"], abs=0.02)
    for (name, floor), (cov, prior, *target) in cases.items():
        got, ref = out["fits"][name][floor], best(cov, *(target or [z["target_mhz"]]), prior)
        for b_ in ref["bond_err_ma"]:
            assert got["bond_err_ma"][b_] == pytest.approx(ref["bond_err_ma"][b_], abs=1e-3 if name in pc.HELD else 0.03), (name, floor, b_)
    assert len({round(v["0.1%"]["bond_rms_ma"], 2) for v in out["fits"].values()}) >= 5                     # not all one answer
    # the width curve (D-524): both priors, bonds and angles alike, times one factor
    curve = out["width_curve"]
    assert out["sigma_x_ang"] == s and set(curve) == {"hybrid", "separate"} and all(len(v) == len(pc.WIDTH_TIMES) for v in curve.values())
    for who, t_, word, cov in (("hybrid", 0.5, "0.1%", z["cov_mhz2"]), ("hybrid", 4.0, "shared", shared), ("separate", 0.25, "shared", shared), ("separate", 2.0, "0.1%", z["cov_mhz2"])):
        prior = (lambda q: surface(q, t_ ** -2)) if who == "hybrid" else (lambda q: pred(tilt, theory)(q) / t_)
        got, ref = curve[who][f"{t_:g}"][word], best(cov, z["target_mhz"], prior)
        for b_ in ref["bond_err_ma"]:
            assert got["bond_err_ma"][b_] == pytest.approx(ref["bond_err_ma"][b_], abs=0.03), (who, t_, b_)
    for who, name in (("hybrid", "hybrid_quadratic"), ("separate", "same_weights")):
        assert all(curve[who]["1"][w]["bond_rms_ma"] == pytest.approx(out["fits"][name][w]["bond_rms_ma"], abs=1e-4) for w in ("0.1%", "shared"))
        assert abs(curve[who]["0.25"]["0.1%"]["bond_rms_ma"] - curve[who]["4"]["0.1%"]["bond_rms_ma"]) > 0.1
    # what the constants alone fix, and their share: the information matrix in the bond lengths and the angle, by differences
    step = np.array([1e-5, 1e-5, 1e-3])
    q0 = np.array([1.206, 1.101, 121.7])
    J = np.array([(_constants(_bent(*(q0 + h)), z["masses"]) - _constants(_bent(*(q0 - h)), z["masses"])).ravel() for h in np.diag(step)]).T / (2 * step)
    G = J.T @ np.linalg.solve(z["cov_mhz2"], J)
    dx = np.array([(_bent(*(q0 + h)) - _bent(*(q0 - h))).ravel() for h in np.diag(step)]).T / (2 * step)
    dx = inp.V @ (inp.V.T @ dx)                                              # the same displacements without translation
    assert out["data_share"]["0.1%"] == pytest.approx(np.trace(np.linalg.solve(G + dx.T @ H3 @ dx, G)) / 3, abs=2e-3)
    assert 0.02 < out["data_share"]["0.1%"] < 0.98
    alone = 1e3 * np.sqrt(np.diag(np.linalg.inv(G)))[:2]
    assert sorted(out["data_only"]["0.1%"]["bond_sd_ma"]) == pytest.approx(sorted(alone), rel=2e-3) and out["matched_exists"]
    assert "same_weights_mp2_angles" not in out["fits"] and "same_weights_mp2_angles" not in out["free_baseline"]       # not in a class-offset run
    got, ref = out["fits"]["same_weights"]["0.1%"], pc.second_reference("formaldehyde")                    # the same fit against the other reference
    fit = best(z["cov_mhz2"], z["target_mhz"], pred(tilt, theory))["bond_err_ma"]
    main = pb.reference_coords(MOL)
    want_2 = {n: fit[n] + 1e3 * (np.linalg.norm(main[i] - main[j]) - np.linalg.norm(ref[i] - ref[j])) for n, ((i, j), *_) in MOL.bonds.items()}
    assert got["second_bond_rms_ma"] == pytest.approx(np.sqrt(np.mean(np.square(list(want_2.values())))), abs=0.03) != got["bond_rms_ma"]
    assert pc.second_reference("furan") is None
    # this surface is quadratic, so its expansion at the answer has the shifted minimum
    assert out["quadratic_centre_differs_ma"] == pytest.approx(max(abs(1e3 * (ps.value(inp.coords(inp.u0), m) - ps.value(z["coords_tilted_minimum"], m))) for m, _ in inp.bonds))
    assert out["quadratic_centre_differs_ma"] < 0.5

    # an MP2 run: the same predicates again with the angles of the MP2 minimum (D-512)
    mp2 = (1.215, 1.099, 121.9)
    run |= {"arm": "hybrid_mp2", "hybrid_mp2": run["hybrid"], "me_w_mp2": run["me_w"], "me_mp2": run["me"], "theory_mp2": {"coords": _bent(*mp2).tolist()}}
    with contextlib.redirect_stdout(io.StringIO()):
        out2 = pc.fits(run, saved, MOL)
    ref = best(z["cov_mhz2"], z["target_mhz"], pred(tilt, mp2))
    got = out2["fits"]["same_weights_mp2_angles"]["0.1%"]
    for b_ in ref["bond_err_ma"]:
        assert got["bond_err_ma"][b_] == pytest.approx(ref["bond_err_ma"][b_], abs=0.03), b_
        assert out2["free_baseline"]["same_weights_mp2_angles"]["0.1%"]["bond_err_ma"][b_] == pytest.approx(got["bond_err_ma"][b_], abs=0.05), b_
    ref = best(z["cov_mhz2"], z["target_mhz"], lambda q: np.array([*[(q[0 if 1 in m else 1] - mp2[0 if 1 in m else 1]) / 0.003 for m, _ in inp.bonds],
                                                                    *[((q[2] if 1 in m else hch(q)) - (mp2[2] if 1 in m else hch(mp2))) / 0.3 for m, _ in inp.angles]]))
    for b_ in ref["bond_err_ma"]:
        assert out2["fits"]["practised"]["0.1%"]["bond_err_ma"][b_] == pytest.approx(ref["bond_err_ma"][b_], abs=0.03), b_
    assert out2["free_baseline"]["same_weights_mp2_angles"]["shared"]["bond_rms_ma"] == pytest.approx(out2["fits"]["same_weights_mp2_angles"]["shared"]["bond_rms_ma"], abs=0.05)
    assert "class_widths" not in out2["fits"]
    assert abs(got["bond_rms_ma"] - out2["fits"]["same_weights"]["0.1%"]["bond_rms_ma"]) > 0.05              # the angles matter here


def test_a_fit_at_b3lyp_uses_its_own_widths(saved, monkeypatch):
    """The errors of the B3LYP pool, not those of HF, and Hessian and data as they are."""
    inp = _inputs(saved)
    names = dict(pc.predicate_widths(inp, MOL, "b3lyp"))
    assert {names[a] for a in MOL.angles} == {ps.ANGLE_ERROR_DEG["b3lyp"]} != {ps.ANGLE_ERROR_DEG["hf"]}
    run = {"key": "formaldehyde", "level": "b3lyp", "arm": "hybrid", "data": "full", "exact_step": True, "electronic_term": True, "provenance": {"commit": "c0"},
           "hybrid": {"bond_rms_ma": 0.0}, "me_w": {"bond_rms_ma": 0.0}, "me": {"bond_rms_ma": 0.0}}
    asked = []
    real = pc.Inputs.surface
    monkeypatch.setattr(pc.Inputs, "surface", lambda self, *a: asked.append(a) or real(self, *a))
    with contextlib.redirect_stdout(io.StringIO()):
        out = pc.fits(run, saved, MOL)
    assert (pytest.approx(300.0 * (20 / pc.TARGET_ERROR_MA["b3lyp"]) ** 2),) in asked and "A and B" in out["fits"]["same_weights"]
    # a molecule that is not planar keeps its three constants
    monkeypatch.setattr(pc, "out_of_plane", lambda x: 5.0)
    with contextlib.redirect_stdout(io.StringIO()):
        out = pc.fits(run, saved, MOL)
    assert "A and B" not in out["fits"]["same_weights"] and out["free_baseline_out_of_plane_ma"] is None


def test_the_constants_alone_are_fitted_only_where_they_fix_every_bond(saved, monkeypatch):
    run = {"key": "formaldehyde", "level": "hf", "arm": "hybrid", "data": "parent", "exact_step": True, "electronic_term": True, "provenance": {"commit": "c0"},
           "hybrid": {"bond_rms_ma": 0.0}, "me_w": {"bond_rms_ma": 0.0}, "me": {"bond_rms_ma": 0.0}}
    fit = lambda: pc.fits(run, saved, MOL)  # noqa: E731
    with contextlib.redirect_stdout(io.StringIO()):
        out = fit()
        sd = out["data_only"]["0.1%"]["bond_sd_ma"]
        assert out["data_only"]["0.1%"]["determined"] and "0.1%" in out["fits"]["none"] and max(sd) > 1.2 * min(sd)
        monkeypatch.setattr(pc, "UNDETERMINED_ANG", 1e-3 * np.mean([max(sd), min(sd)]))             # between its best and its worst bond
        out = fit()
    assert not out["data_only"]["0.1%"]["determined"] and "0.1%" not in out["fits"].get("none", {})


def test_the_fit_with_published_corrections_counts_its_degrees_of_freedom(saved, monkeypatch):
    """Nine constants, three of them not printed, and three free displacements: six less three."""
    z = dict(np.load(saved))
    source = {"high_level": True, "level": "vib: CCSD(T)", "species": {}}
    monkeypatch.setattr(pc, "published_table", lambda: {"formaldehyde": source})
    keep = np.array([True] * 6 + [False] * 3)
    monkeypatch.setattr(pc.Inputs, "published", lambda self, mol, printed: (z["observed_mhz"], keep))
    monkeypatch.setattr(pc, "reference_misses", lambda mol, species: [("p", 0, 1e-4), ("p", 1, -7e-4), ("p", 2, 3e-4)])
    run = {"key": "formaldehyde", "level": "hf", "arm": "hybrid", "data": "full", "exact_step": True, "electronic_term": True, "provenance": {"commit": "c0"},
           "hybrid": {"bond_rms_ma": 0.0}, "me_w": {"bond_rms_ma": 0.0}, "me": {"bond_rms_ma": 0.0}}
    with contextlib.redirect_stdout(io.StringIO()):
        out = pc.fits(run, saved, MOL)
    assert out["published"]["constants"] == 6 and out["published"]["freedom"] == 6 - 3 and out["published"]["chi2"] < 1e-3       # they come from one structure
    assert out["published"]["reference_misses"] == -7e-4                     # the largest in size


def test_a_nearly_linear_angle_costs_a_molecule_its_matched_prior_alone(tmp_path, monkeypatch):
    """Methacrylonitrile's C-C-N, 178 degrees, is a displacement that no bond and no counted angle reaches (D-521)."""
    x = np.array([[0.0, 0, 0], [0.0, 0, 1.45], [0.04, 0, 2.61], [1.0, 0, -0.4]])                  # H-C-C-N, the last angle 178 degrees
    elems = ["C", "C", "N", "H"]
    V = ps.symmetric_space(elems, x)
    inp = pc.Inputs.__new__(pc.Inputs)
    inp.V, pairs = V, [(0, 1), (1, 2), (0, 3)]
    inp.bonds, inp.angles = ps.distinct(pairs, V, x), ps.distinct(ps.valence_angles(pairs, x), V, x)
    assert V.shape[1] == 5 and len(inp.bonds) + len(inp.angles) == 4 and not inp.spanned()
    with pytest.raises(SystemExit, match="do not span"):
        inp.matched_terms()
    inp.angles = inp.angles + [((0, 1, 2), ps.angle_row(x, (0, 1, 2)) @ V)]
    assert inp.spanned()


def test_the_refit_goes_on_without_a_matched_prior_and_the_table_says_so(saved, tmp_path, monkeypatch):
    run = {"key": "formaldehyde", "level": "hf", "arm": "hybrid", "data": "full", "exact_step": True, "electronic_term": True, "provenance": {"commit": "c0"},
           "hybrid": {"bond_rms_ma": 0.0}, "me_w": {"bond_rms_ma": 0.0}, "me": {"bond_rms_ma": 0.0}}
    monkeypatch.setattr(pc.Inputs, "spanned", lambda self: False)
    with contextlib.redirect_stdout(io.StringIO()):
        out = pc.fits(run, saved, MOL)
    assert out["matched_exists"] is False and not {"matched", "matched_pool_size"} & set(out["fits"]) and "hybrid_pool_size" in out["fits"]
    assert "surface_bond_ma" in out["widths"] and "matched_bond_ma" not in out["widths"]

    def without(c, h):
        if c["key"] == "ketene":
            c["matched_exists"] = False
            del c["fits"]["matched"], c["fits"]["matched_pool_size"]
    text = pc.table(_edit(_folder(tmp_path / "t"), "hybrid", without))
    assert text.count("no matched diagonal prior, because of a nearly linear angle, so not in its rows: ketene") == 1
    text = text[text.index("## hf, full data, hybrid: "):text.index("## hf, full data, hybrid_mp2: ")]
    assert "| matched diagonal prior | 3 |" in text and "| 0.1% | 4 | 1.500 | 3.000 | 3.000 | -1.500 (-1.500 to -1.500) | -1.500 (-1.500 to -1.500) |" in text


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
    assert "| b3lyp, full, class offsets | 3 |" in _power_of_formaldehydes(d)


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
    table, g = (json.loads((_ROOT / "docs" / "paper" / f).read_text()) for f in ("published_corrections.json", "electronic_g.json"))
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
                elec = -g[key][n][a] * b / 1836.15267
                dev.append(1e4 * ((b + s["vib_mhz"][a] + elec + s.get("other_mhz", [0, 0, 0])[a]) / model[a] - 1))
        if t["high_level"]:
            assert set(t["species"]) == set(species), key
        assert np.sqrt(np.mean(np.square(dev))) < loose.get(key, 0.8), key


def test_which_references_miss_their_own_constants():
    """D-512, found by two reviewers apart: formaldehyde, HN3 and sulfur dioxide miss A by about 0.1%; the others do not."""
    table, pool = pc.published_table(), pc.molecules()
    worst = {}
    for key, t in table.items():
        got = pc.reference_misses(pool[key], t["species"])
        assert len(got) == sum(len(i["components"]) for i in pb.isotopologue_inputs(pool[key])), key
        parent = [v for n, a, v in got if n == next(iter(pb.isotopologue_inputs(pool[key])))["name"]]
        worst[key] = max((v for *_, v in got), key=abs)
        assert max(map(abs, parent)) <= abs(worst[key])
    miss = 5e-4
    assert {k for k, v in worst.items() if abs(v) > miss} == {"formaldehyde", "hydrazoic_acid", "sulfur_dioxide"}
    assert 0.0011 < abs(worst["formaldehyde"]) < 0.0018 and 0.0011 < abs(worst["hydrazoic_acid"]) < 0.0013
    # formaldehyde's experimental structure misses the same constants by a third as much
    class Other:
        key, elems, equilibrium_geometry = "formaldehyde", MOL.elems, pc.second_reference("formaldehyde")
    keep = pb.isotopologue_inputs
    pb.isotopologue_inputs = lambda mol: keep(MOL)
    try:
        assert max(abs(v) for *_, v in pc.reference_misses(Other, table["formaldehyde"]["species"])) < miss
    finally:
        pb.isotopologue_inputs = keep
    # one constant by hand, with its sign: H2CO's A, corrected, against the rigid structure
    i = next(i for i in pb.isotopologue_inputs(MOL))
    s, g = table["formaldehyde"]["species"][i["name"]], json.loads((_ROOT / "docs" / "paper" / "electronic_g.json").read_text())["formaldehyde"][i["name"]]
    b, a = i["obs_b0_mhz"][0], _constants(pb.reference_coords(MOL), [i["masses"]])[0][0]
    want = (b + s["vib_mhz"][0] + (s.get("other_mhz") or [0.0])[0] - g[0] * b / 1836.15267) / a - 1
    got = next(v for n, ax, v in pc.reference_misses(MOL, table["formaldehyde"]["species"]) if (n, ax) == (i["name"], 0))
    assert i["components"][0] == "A" and got == pytest.approx(want, abs=1e-7) and got > 1e-4 and -g[0] > 1   # the term raises A
    # moving a reference bond by 1 part in 1000 shows
    mol = pool["thiophene"]
    held = pc.reference_misses(mol, table["thiophene"]["species"])
    assert all(abs(v) < miss for *_, v in held) and max(abs(v) for *_, v in held) > 0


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
          "electronic_mhz": 1e-3 * b0 * np.tile([1.6, 0.1, 0.05], 4), "observed_mhz": b0 + vib + extra * b0,
          "sigma_stated_mhz": np.zeros(12), "sigma_correction_mhz": np.zeros(12)}
    z["target_mhz"] = z["observed_mhz"] + z["electronic_mhz"]
    np.savez(tmp_path / "hf_formaldehyde_hybrid_inputs.npz", **z)
    text = pc.corrections(tmp_path, tmp_path)
    row = [x.split("|") for x in text.splitlines() if x.startswith("| hf | CCSD(T)")][0]
    assert float(row[4].strip(" %")) == pytest.approx(100 * (1e-3 + 2e-4 / 3), abs=1e-3)
    assert float(row[5].strip(" %")) == pytest.approx(100 * np.std([0, 0, 2e-4], ddof=1), abs=1e-4)
    assert float(row[6].strip(" %")) == pytest.approx(100 * (5e-4 - 2e-4 / 3), abs=1e-4)
    import csv
    # the constants one by one: the axis by its letter, the run's own correction before the published one
    head, *rows = csv.reader(open(tmp_path / "s2_corrections.csv"))
    assert head[5].startswith("correction of the run") and head[6].startswith("published") and len(rows) == 12
    for q, r in enumerate(rows):
        assert r[:4] == ["hf", name, want[q // 3]["name"], "ABC"[q % 3]]
        assert [float(v) for v in r[4:]] == pytest.approx([b0[q], vib[q] + extra[q] * b0[q], vib[q], z["electronic_mhz"][q]], abs=1e-3)
    # every miss of a reference: the level of the source's corrections, percent, the axis by its letter
    head, *rows = csv.reader(open(tmp_path / "s2_reference_misses.csv"))
    level = {r[0]: r[1] for r in rows}
    assert level["formaldehyde"] == "CCSD(T)/CVQZ" and level["pyrimidine"] == "B2PLYP/VTZ" and level["aziridine"].startswith("MP2") and "(%)" in head[4]
    miss = pc.reference_misses(MOL, source)
    assert [r[2:] for r in rows if r[0] == name] == [[n, "ABC"[a], f"{100 * v:+.4f}"] for n, a, v in miss] and max(abs(v) for *_, v in miss) > 1e-3
    first = list(csv.reader(open(tmp_path / "s2_inertial_defects.csv")))[1]
    d = lambda B: 505379.0084 * (1 / B[2] - 1 / B[1] - 1 / B[0])  # noqa: E731
    want_ = (b0, z["observed_mhz"], z["target_mhz"], b0 + vib + z["electronic_mhz"])                       # the printed constants are rounded to 1e-4
    assert [float(v) for v in first[3:7]] == pytest.approx([d(v[:3]) for v in want_], abs=1e-4)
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


def test_the_parent_run_takes_the_mp2_minimum_of_the_single_substitution_run(tmp_path):
    parent = {"level": "hf", "key": "furan", "arm": "hybrid_mp2", "data": "parent", "theory_mp2": None,
              "targets_mp2": {"bond_rms_ma": 2.0}, "provenance": {"commit": "a"}}
    with pytest.raises(SystemExit, match="missing"):
        pc.with_mp2_minimum(tmp_path, parent)
    twin = {**parent, "data": "natural", "theory_mp2": {"coords": [[0.0, 0.0, 1.0]]}}
    place = tmp_path / "hf_furan_hybrid_mp2_natural.json"
    place.write_text(json.dumps(twin))
    assert pc.with_mp2_minimum(tmp_path, parent)["theory_mp2"] == twin["theory_mp2"] and parent["theory_mp2"] is None
    for wrong in ({"targets_mp2": {"bond_rms_ma": 2.1}}, {"provenance": {"commit": "b"}}):
        place.write_text(json.dumps({**twin, **wrong}))
        with pytest.raises(SystemExit, match="other MP2 targets or another commit"):
            pc.with_mp2_minimum(tmp_path, parent)
    for untouched in ({**parent, "arm": "hybrid"}, {**parent, "data": "full"}, twin):
        assert pc.with_mp2_minimum(tmp_path / "none", untouched) is untouched
