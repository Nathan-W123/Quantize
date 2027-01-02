"""The worked molecule of the paper's Table 5 (scripts/paper_example.py), on made-up result files."""
import copy
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import least_squares

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(_ROOT / ".github"), str(_ROOT), str(_ROOT / "scripts")) if p not in sys.path]

import paper_benchmark as pb  # noqa: E402
import paper_controls as pc  # noqa: E402
import paper_example as pe  # noqa: E402
import paper_prior_shape as ps  # noqa: E402

KEY = "formic_acid"
PROV = {"provenance": {"commit": "c0", "dirty": False}, "provenance_end": {"commit": "c0", "dirty": False}}
#: hybrid minus separate predicates, single substitution, relative to formic acid's own: it is the median at HF and the last at B3LYP
GAP = {"hf": {"ketene": -1.0, "furan": 1.0}, "b3lyp": {"ketene": -2.0, "furan": -1.0}}
#: the same difference for the predicates as run, mA: another molecule is the median there
AS_RUN = {KEY: 9.0, "ketene": 1.0, "furan": 2.0}
VIBRATION, WRONG_ANGLE = 5e-3, 8.0
SEPARATE = "separate predicates"
#: what each row promises: (arm, leg, data set), written out here so that a wrong entry in the script's own list shows
PROMISED = {("", "theory minimum"): ("theory", "theory", "full"), ("", "bond targets"): ("hybrid", "theory_offsets", "natural"),
            ("Parent alone", SEPARATE): ("hybrid", "held", "parent"), ("Parent alone", "hybrid fit"): ("hybrid", "hybrid", "parent"),
            ("Single substitution", SEPARATE): ("hybrid", "held", "natural"), ("Single substitution", "hybrid fit"): ("hybrid", "hybrid", "natural"),
            ("Full data", SEPARATE): ("hybrid", "held", "full"), ("Full data", "hybrid fit"): ("hybrid", "hybrid", "full")}
HEADS = ["C–H, Å", "C=O, Å", "C–O, Å", "O–H, Å", "H–C=O, °", "O–C=O, °", "C–O–H, °", "bond error, mÅ"]


@pytest.fixture(scope="module")
def mols():
    return pc.molecules()


def _built(mol, x=None, **change):
    """Formic acid from its four bond lengths and three angles, which start at those of x (default: the reference)."""
    from dev.validation_molecules.formic_acid import formic_geometry_re
    q = mol.internal_coordinates(pb.reference_coords(mol) if x is None else x)
    return formic_geometry_re(*(q[n] + change.get(n, 0.0) for n in ("C-H", "C=O", "C-O", "O-H", "H-C=O", "O-C=O", "C-O-H")))


def _moved(mol, seed, size=4e-3):
    """The reference with every atom moved by a few mA in the plane."""
    ref = pb.reference_coords(mol)
    step = np.random.default_rng(seed).normal(0, size, ref.shape)
    step[:, 2] = 0
    return ref + step


def _scored(mol, x):
    return dict(pb.score_coords(mol, x), coords=np.asarray(x).tolist())


def _bare(v):
    return {"bond_rms_ma": v, "angle_rms_deg": v / 10, "bond_err_ma": {"C-O": v}}


def _without_coords(leg):
    return {k: v for k, v in leg.items() if k != "coords"}


def _rigid(x, masses):
    from backend.spectral.centrifugal_distortion import rotational_constants_mhz
    return np.array([rotational_constants_mhz(x, m) for m in masses]).ravel()


def _arrays(mol, x, theory, targets, species, vibration=None):
    """The saved arrays of a fit that ended at x. The constants are those of the reference structure, or the measured ones
    with ``vibration``, an electronic and the engine's Born-Oppenheimer term added."""
    from backend.spectral.correction_models import bob_delta_b, get_builtin_bob_params
    u = get_builtin_bob_params(list(mol.elems))
    m = np.array([it["masses"] for it in species], float)
    sp, ax = np.divmod(np.arange(3 * len(m)), 3)
    b0 = np.array([it["obs_b0_mhz"] for it in species], float).ravel()
    bo = np.array([bob_delta_b(list(mol.elems), list(m[s]), "ABC"[a], u, b) for s, a, b in zip(sp, ax, b0)])
    own = {it["name"]: s for it, s in zip(pb.isotopologue_inputs(mol), mol.species)}
    sigma = np.array([own[it["name"]].measured_sigma_mhz for it in species], float).ravel()
    used = _rigid(pb.reference_coords(mol), m) if vibration is None else b0 * (1 + vibration + 2e-4) + bo[:, 0]
    corr = 2e-3 * used
    cov = np.diag((1e-3 * used) ** 2) + np.outer(corr, corr) * np.where(ax[:, None] == ax[None], np.where(sp[:, None] == sp[None], 1, 0.5), 0)
    rows = [ps.bond_row(x, *p[0]) for p in mol.bonds.values()] + [0.01 * ps.angle_row(x, t[0]) for t in mol.angles.values()]
    up = np.kron(np.eye(len(x)), [0, 0, 1.0])
    H = (sum(np.outer(r, r) for r in rows) + 0.1 * up.T @ up) * ps.BOHR ** 2
    return dict(coords_answer=x, coords_theory=theory, coords_tilted_minimum=x, masses=m, constant_species=sp, constant_axis=ax, observed_mhz=used,
                target_mhz=used, electronic_mhz=2e-4 * b0, sigma_stated_mhz=np.hypot(sigma, bo[:, 1]), sigma_correction_mhz=corr,
                cov_mhz2=cov, rho=0.5, axis_correlation=np.eye(3), alpha_per_ha=2500.0, sigma_x_ang=0.02, coords_gradient=x,
                gradient_ha_per_bohr=np.zeros(x.size), coords_hessian=x, hessian_ha_per_bohr2=H,
                tilt_pairs=np.array([p[0] for p in mol.bonds.values()]), tilt_targets_ang=np.array([targets[b] for b in mol.bonds]))


def _posterior(mol, z):
    """The standard deviations of the fit, worked out in bond lengths and angles instead of atoms: there the made-up
    surface is diagonal (1 per A^2 for a bond, 1e-4 per square degree for an angle)."""
    names = [*mol.bonds, *mol.angles]
    step = {q: 1e-4 if q in mol.bonds else 1e-2 for q in names}
    J = np.array([(_rigid(_built(mol, z["coords_answer"], **{q: step[q]}), z["masses"]) - _rigid(_built(mol, z["coords_answer"], **{q: -step[q]}), z["masses"]))
                  / (2 * step[q]) for q in names]).T
    K = z["alpha_per_ha"] * np.diag([1.0 if q in mol.bonds else 1e-4 for q in names])
    return dict(zip(names, np.sqrt(np.diag(np.linalg.inv(K + J.T @ np.linalg.solve(z["cov_mhz2"], J))))))


def _separate(mol, z):
    """The separate predicates held in symmetry, fitted to these arrays over the bond lengths and angles instead of the atoms:
    bonds within 20 mA of their targets, angles within 1.5 degrees of the theory minimum."""
    from dev.validation_molecules.formic_acid import formic_geometry_re
    white, th = np.linalg.inv(np.linalg.cholesky(z["cov_mhz2"])), mol.internal_coordinates(z["coords_theory"])
    centre = np.array([*z["tilt_targets_ang"], *(th[a] for a in mol.angles)])
    width = np.array([0.02] * len(mol.bonds) + [1.5] * len(mol.angles))
    fit = least_squares(lambda q: np.concatenate([white @ (z["target_mhz"] - _rigid(formic_geometry_re(*q), z["masses"])), (q - centre) / width]),
                        centre, x_scale=width, jac="3-point", xtol=1e-14, ftol=1e-14, gtol=1e-14)
    return formic_geometry_re(*fit.x)


def _run(key, level, arm, data, legs, **more):
    out = {"key": key, "level": level, "arm": arm, **PROV, "theory_seconds": {"cpu": 1.0}, **legs}
    if arm != "theory":
        out |= {"data": data, "exact_step": True, "electronic_term": True, "xh_bonds": [], "me_n_constants": 9,
                "tilt": {"applied": True, "targets": "mp2" if arm == "hybrid_mp2" else None, "fallback_from": None}}
    return out | more


def _stem(r):
    return f"{r['level']}_{r['key']}_{r['arm']}" + ("" if r["arm"] == "theory" or r["data"] == "full" else f"_{r['data']}")


def _refits(run, held):
    """What paper_controls.py stores beside a run, with fits that are not the ones wanted."""
    wrong = {"bond_rms_ma": 77.0, "bond_err_ma": {"C-O": 77.0}, "angle_err_deg": {}}
    return {**{k: run[k] for k in ("key", "level", "arm", "data")}, "commit": "c0", "scripts": pc.SCRIPTS,
            "fits": {"same_weights": {"0.1%": held, "shared": wrong}, "angles_half": {"0.1%": wrong}, "classic": {"0.1%": wrong}}}


@pytest.fixture(scope="module")
def made(tmp_path_factory, mols):
    """(folder with full/ and sparse/, {(level, arm, data): the run of formic acid}) with three molecules at two levels. The
    theory's C-O-H angle is 8 degrees too wide, and the constants are those of the reference."""
    root, mol, runs = tmp_path_factory.mktemp("example"), mols[KEY], {}
    folder = {"full": root / "full", "natural": root / "sparse", "parent": root / "sparse"}
    for d in set(folder.values()):
        d.mkdir()
    leg = _without_coords(_scored(mol, _moved(mol, 7)))
    targets, ref = {k: leg[k] for k in ("bond_rms_ma", "bond_err_ma")}, mol.internal_coordinates(pb.reference_coords(mol))
    lengths = {b: ref[b] + 1e-3 * e for b, e in leg["bond_err_ma"].items()}
    for lv, level in enumerate(GAP):
        th = _built(mol, _moved(mol, 50 + lv), **{"C-O-H": WRONG_ANGLE})
        for i, data in enumerate(pb.DATA_SETS):
            iso = pb.data_subset(mol.elems, pb.isotopologue_inputs(mol), data)
            x, mp2 = _moved(mol, 10 * lv + i), {k: _bare(2.0) for k in ("theory_mp2", "targets_mp2", "me_mp2", "me_w_mp2", "hybrid_mp2")}
            z, stem = _arrays(mol, x, th, lengths, iso), f"{level}_{KEY}_hybrid{'' if data == 'full' else '_' + data}_inputs.npz"
            np.savez(folder[data] / stem, **z)
            sd = _posterior(mol, z)
            hybrid = dict(_scored(mol, x), per_bond=[{"bond": n, "pair": sorted(p), "err_ma": 0.0, "sd_ma": 1e3 * sd[n]} for n, pairs in mol.bonds.items() for p in pairs])
            held = _without_coords(_scored(mol, _separate(mol, z)))
            as_run = _without_coords(_scored(mol, _moved(mol, 100 + 10 * lv + i)))
            if data == "natural":
                f = (hybrid["bond_rms_ma"] - AS_RUN[KEY]) / as_run["bond_rms_ma"]
                as_run |= {"bond_rms_ma": f * as_run["bond_rms_ma"], "bond_err_ma": {b: f * e for b, e in as_run["bond_err_ma"].items()}}
            rows = [_run(KEY, level, "theory", data, {"theory": _scored(mol, th)}), _run(KEY, level, "hybrid_mp2", data, mp2),
                    _run(KEY, level, "hybrid", data, {"theory_offsets": targets, "me_raw": _bare(6.0), "me": _bare(5.0), "me_w": as_run, "hybrid": hybrid},
                         fit_inputs=stem, data_species=[s["name"] for s in iso], me_n_constants=3 * len(iso))]
            runs |= {(level, r["arm"], data): r for r in rows}
            runs[level, "refits", data] = _refits(rows[-1], held)
            for k, more in GAP[level].items():
                legs = {"theory_offsets": _bare(8.0), "me_raw": _bare(6.0), "me": _bare(5.0), "hybrid": _bare(50.0), "me_w": _bare(50.0 - AS_RUN[k])}
                other = _run(k, level, "hybrid", data, legs)
                (folder[data] / f"{_stem(other)}_controls.json").write_text(json.dumps(
                    _refits(other, _bare(50.0 - (hybrid["bond_rms_ma"] - held["bond_rms_ma"] + more)))))
                rows += [_run(k, level, "theory", data, {"theory": _bare(20.0)}), _run(k, level, "hybrid_mp2", data, mp2), other]
            for r in rows:
                (folder[data] / f"{_stem(r)}.json").write_text(json.dumps(r))
            (folder[data] / f"{level}_{KEY}_hybrid{'' if data == 'full' else '_' + data}_controls.json").write_text(json.dumps(runs[level, "refits", data]))
    return root, runs


def _leg(runs, level, arm, leg, data):
    return runs[level, "refits", data]["fits"]["same_weights"]["0.1%"] if leg == "held" else runs[level, arm, data][leg]


@pytest.fixture(scope="module")
def text(made):
    return {level: pe.example(made[0] / "full", made[0] / "sparse", level) for level in pb.LEVELS}


@pytest.fixture()
def saved(made, tmp_path):
    """(full folder, sparse folder, runs): a copy that a test may spoil."""
    shutil.copytree(made[0], tmp_path / "r")
    return tmp_path / "r" / "full", tmp_path / "r" / "sparse", made[1]


def _rows(mols, full, sparse, level="hf"):
    runs, _ = pe.load(full, sparse)
    assert pe.add_refits(runs, [(level, KEY, "hybrid", d) for d in pb.DATA_SETS]) == 0
    return pe.structures(runs, level, mols[KEY], {d: pe.inputs(runs, level, mols[KEY], d) for d in pb.DATA_SETS})


def _rewrite(folder, run):
    (folder / f"{_stem(run)}.json").write_text(json.dumps(run))


def _cells(text):
    """{(part, structure): {heading: cell}} of part (b)."""
    rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in text.split("(b)")[1].splitlines() if ln.startswith("|")]
    part, out = "", {}
    for r in rows[2:]:
        if r[0].startswith("**"):
            part = re.fullmatch(r"\*\*(.+) \(\d+ species\)\*\*", r[0])[1]
            assert not any(r[1:])
        else:
            out[part, r[0]] = dict(zip(rows[0][1:], r[1:], strict=True))
    return out


def _number(cell):
    return float(cell.partition("(")[0])


def test_the_median_case_is_the_middle_of_the_signed_differences():
    d = {"a": -5.0, "b": 0.1, "c": 4.0, "d": -0.6, "e": -3.0}
    assert pe.median_case(d) == "d"                                         # not "b", the smallest in size
    assert pe.median_case(dict(reversed(d.items()))) == "d"
    assert pe.median_case({k: -v for k, v in d.items()}) == "d"


def test_of_the_two_middle_ones_the_rule_takes_the_less_favourable_to_the_hybrid():
    d = {"a": -5.0, "b": 0.1, "c": 4.0, "d": -0.6}
    assert pe.median_case(d) == "b" and pe.median_case(dict(reversed(d.items()))) == "b"
    assert pe.median_case({"x": 1.0}) == "x"
    with pytest.raises(SystemExit):
        pe.median_case({})


def test_the_molecule_is_picked_at_hf_and_shown_at_either_level(made, text):
    runs = made[1]
    gap = runs["hf", "hybrid", "natural"]["hybrid"]["bond_rms_ma"] - _leg(runs, "hf", "hybrid", "held", "natural")["bond_rms_ma"]
    for level in pb.LEVELS:
        assert f"  2. formic acid {pe.signed(gap, 3)} <- the median" in text[level]
        held = _leg(runs, "hf", "hybrid", "held", "natural")["bond_rms_ma"]
        means = (held + 2 * 50 - 2 * gap - sum(GAP["hf"].values())) / 3, (held + gap + 2 * 50) / 3
        assert "mean bond RMS error {:.2f} (separate predicates) and {:.2f} (hybrid) mÅ".format(*means) in text[level]
        assert "With separate predicates as run the rule picks furan\n" in text[level] and "do not say which version" not in text[level]
        got = _number(_cells(text[level])["Single substitution", "hybrid fit"]["bond error, mÅ"])
        assert got == pytest.approx(runs[level, "hybrid", "natural"]["hybrid"]["bond_rms_ma"], abs=0.051)


def test_every_row_holds_its_own_numbers(made, text, mols):
    runs, mol, t = made[1], mols[KEY], _cells(text["hf"])
    ref = mol.internal_coordinates(pb.reference_coords(mol))
    assert list(t) == [("", "reference"), *PROMISED] and all(list(r) == HEADS for r in t.values())
    for row, (arm, leg, data) in PROMISED.items():
        r = _leg(runs, "hf", arm, leg, data)
        for b in mol.bonds:
            cell = t[row][f"{pe.printed(b)}, Å"]
            assert _number(cell) == pytest.approx(ref[b] + 1e-3 * r["bond_err_ma"][b], abs=5.1e-5) and ("(" in cell) == (leg == "hybrid")
        for a in mol.angles:
            cell = t[row][f"{pe.printed(a)}, °"]
            assert cell == "–" if leg == "theory_offsets" else _number(cell) == pytest.approx(ref[a] + r["angle_err_deg"][a], abs=5.1e-3)
            assert ("(" in cell) == (leg == "hybrid")
        assert float(t[row]["bond error, mÅ"]) == pytest.approx(r["bond_rms_ma"], abs=0.051)
    assert t["", "reference"] == dict(zip(HEADS, ["1.0920", "1.1980", "1.3406", "0.9662", "125.04", "124.83", "106.97", "–"]))
    assert [re.search(rf"\*\*{p} \((\d+) species", text["hf"])[1] for p in ("Parent alone", "Single substitution", "Full data")] == ["1", "4", "11"]
    assert "Single substitution, 12 constants: trans-HCOOH, H¹³COOH, HC¹⁸OOH, HCO¹⁸OH" in text["hf"]


def test_the_formula_returns_the_stored_deviations_of_the_bonds_and_gives_those_of_the_angles(made, text, mols):
    """Against the same posterior worked out in bond lengths and angles, and printed in units of the last digit."""
    root, runs = made
    loaded, _ = pe.load(root / "full", root / "sparse")
    for d, part in zip(pb.DATA_SETS, ("Full data", "Single substitution", "Parent alone")):
        inp = pe.inputs(loaded, "hf", mols[KEY], d)
        got, want = pe.deviations(inp, mols[KEY]), _posterior(mols[KEY], inp.z)
        assert list(got) == [*mols[KEY].bonds, *mols[KEY].angles] and got == pytest.approx(want, rel=1e-4)
        for b in runs["hf", "hybrid", d]["hybrid"]["per_bond"]:
            assert 1e3 * got[b["bond"]] == pytest.approx(b["sd_ma"], rel=1e-4)
        row = _cells(text["hf"])[part, "hybrid fit"]
        for q, v in want.items():
            shown = float(re.search(r"\((\d+)\)", row[f"{pe.printed(q)}, {'Å' if q in mols[KEY].bonds else '°'}"])[1])
            assert shown == pytest.approx(v * (1e4 if q in mols[KEY].bonds else 1e2), abs=0.51)


def test_a_swapped_row_or_column_is_caught(made, mols):
    mol = mols[KEY]
    rows = _rows(mols, made[0] / "full", made[0] / "sparse")
    lines = pe.structure_table(mol, rows)
    pe.check_table(lines, mol, rows)
    cells = [ln.strip("|").split("|") for ln in lines]
    last, line = len(cells[0]) - 1, lambda c: ["|" + "|".join(r) + "|" for r in c]  # noqa: E731
    shown = [n for n, r in enumerate(cells) if n > 1 and not r[0].strip().startswith("**")]
    kinds = {"whole row": range(last + 1), "all but the name": range(1, last + 1), "values alone": range(1, last), "name alone": [0], "error alone": [last]}
    for n, i in enumerate(shown):
        for j in shown[n + 1:]:
            for kind, where in kinds.items():
                if [cells[i][c] for c in where] == [cells[j][c] for c in where] or (
                        kind == "error alone" and "–" not in cells[i][last] + cells[j][last] and abs(float(cells[i][last]) - float(cells[j][last])) < 0.3):
                    continue                                                           # the same or nearly the same: no swap to see
                other = copy.deepcopy(cells)
                for c in where:
                    other[i][c], other[j][c] = other[j][c], other[i][c]
                with pytest.raises(SystemExit):
                    pe.check_table(line(other), mol, rows)
    for i in range(1, last + 1):
        for j in range(i + 1, last + 1):
            for where in ([0], range(1, len(cells)), range(len(cells))):               # the heading alone, all but the heading, the whole column
                other = copy.deepcopy(cells)
                for r in where:
                    other[r][i], other[r][j] = other[r][j], other[r][i]
                with pytest.raises(SystemExit):
                    pe.check_table(line(other), mol, rows)
    for n in shown[1:]:                                                                # a row left out, or given twice
        for spoiled in (cells[:n] + cells[n + 1:], cells[:n] + [cells[n]] + cells[n:]):
            with pytest.raises(SystemExit):
                pe.check_table(line(spoiled), mol, rows)


def test_results_that_do_not_belong_together_are_refused(saved, mols):
    full, sparse, runs = saved
    good, b = (runs["hf", "hybrid", d] for d in ("natural", "parent"))

    def refused(match, change):
        a = copy.deepcopy(good)
        change(a)
        _rewrite(sparse, a)
        with pytest.raises(SystemExit, match=match):
            _rows(mols, full, sparse)
    refused("another fit", lambda a: a["hybrid"].update(coords=b["hybrid"]["coords"]))
    refused("another fit", lambda a: a.update(fit_inputs=b["fit_inputs"]))
    refused("different bond targets", lambda a: a["theory_offsets"].update(bond_err_ma={k: v + 1 for k, v in a["theory_offsets"]["bond_err_ma"].items()}))
    refused("not that of its bonds", lambda a: a["hybrid"]["bond_err_ma"].update({"C=O": 20.0}))
    refused("coordinates do not give", lambda a: a["hybrid"]["angle_err_deg"].update({"C-O-H": 2.0}))
    refused("does not return the stored", lambda a: a["hybrid"]["per_bond"][1].update(sd_ma=1.01 * a["hybrid"]["per_bond"][1]["sd_ma"]))
    refused("is not the bond between atoms", lambda a: [a["hybrid"]["per_bond"][i].update(bond=n) for i, n in ((1, "C-O"), (2, "C=O"))])
    swapped = copy.deepcopy(good)
    swapped["hybrid"], swapped["me_w"] = swapped["me_w"], swapped["hybrid"]            # the hybrid and the fit as run exchanged
    _rewrite(sparse, swapped)
    with pytest.raises((SystemExit, KeyError)):
        pe.example(full, sparse)
    _rewrite(sparse, good)
    assert len(_rows(mols, full, sparse)) == len(PROMISED)


def test_the_refits_must_be_there_and_be_those_of_the_runs(saved, mols):
    """One file each for the rule's molecules and for every data set of the chosen one."""
    full, sparse, runs = saved

    def refused(match, folder, name, change):
        path = folder / f"{name}_controls.json"
        good = path.read_text()
        change(path, json.loads(good))
        with pytest.raises(SystemExit, match=match):
            pe.example(full, sparse)
        path.write_text(good)
    lost = lambda path, c: path.unlink()  # noqa: E731
    refused(r"1 of 3 files with the separate predicates held in symmetry are missing.*hf_furan_hybrid_natural_controls", sparse, "hf_furan_hybrid_natural", lost)
    refused(r"1 of 2 files .* are missing.*hf_formic_acid_hybrid_parent_controls", sparse, f"hf_{KEY}_hybrid_parent", lost)
    refused(r"1 of 2 files .* are missing.*hf_formic_acid_hybrid_controls", full, f"hf_{KEY}_hybrid", lost)
    written = lambda **new: lambda path, c: path.write_text(json.dumps({**c, **new}))  # noqa: E731
    refused("refits of another run", sparse, f"hf_{KEY}_hybrid_natural", written(commit="c1"))
    refused("refits of another run", sparse, f"hf_{KEY}_hybrid_natural", written(**runs["hf", "refits", "parent"]))
    refused("refits of another run", sparse, "hf_ketene_hybrid_natural", written(key="furan"))
    refused("another version of the scripts", sparse, "hf_ketene_hybrid_natural", written(scripts="0" * 16))
    bad = copy.deepcopy(runs["hf", "refits", "natural"])
    bad["fits"]["same_weights"]["0.1%"]["bond_err_ma"]["C=O"] += 5
    refused("not that of its bonds", sparse, f"hf_{KEY}_hybrid_natural", lambda path, c: path.write_text(json.dumps(bad)))
    path = sparse / "hf_ketene_hybrid_natural_controls.json"
    path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text()).items() if k != "scripts"}))
    loaded, keys = pe.load(full, sparse)
    assert pe.add_refits(loaded, [("hf", k, "hybrid", "natural") for k in keys]) == 1     # said in the output


def test_the_separate_predicates_fitted_again_must_be_the_stored_ones(made, mols):
    loaded, _ = pe.load(made[0] / "full", made[0] / "sparse")
    inp = pe.inputs(loaded, "hf", mols[KEY], "natural")
    for what, where in (("bond_err_ma", "C-O"), ("angle_err_deg", "C-O-H")):
        run = dict(made[1]["hf", "hybrid", "natural"], held=copy.deepcopy(_leg(made[1], "hf", "hybrid", "held", "natural")))
        run["held"][what][where] += 0.02
        with pytest.raises(SystemExit, match="do not give the stored errors"):
            pe.separate_again(inp, mols[KEY], run)


def test_the_predicate_that_spoils_the_fit_is_the_one_whose_removal_repairs_it(made, mols, text):
    """Constants of the reference, and a theory whose C-O-H angle alone is wrong, by 8 degrees with 1.5 allowed."""
    loaded, _ = pe.load(made[0] / "full", made[0] / "sparse")
    held = _leg(made[1], "hf", "hybrid", "held", "full")
    again = pe.separate_again(pe.inputs(loaded, "hf", mols[KEY], "full"), mols[KEY], dict(made[1]["hf", "hybrid", "full"], held=held))
    assert list(again) == [None, "H-C=O", "O-C=O", "C-O-H"]
    assert again[None]["bond_rms_ma"] == pytest.approx(held["bond_rms_ma"], abs=1e-3)
    assert again[None]["strain"]["C-O-H"] < -2 and max(abs(again[None]["strain"][a]) for a in ("H-C=O", "O-C=O")) < 1
    assert again["C-O-H"]["bond_rms_ma"] < 0.4 * again[None]["bond_rms_ma"] < 0.5 * min(again[a]["bond_rms_ma"] for a in ("H-C=O", "O-C=O"))
    assert abs(again["C-O-H"]["angle_err_deg"]["C-O-H"]) < 0.5
    th = mols[KEY].internal_coordinates(loaded["hf", KEY, "theory", "full"][0]["theory"]["coords"])["C-O-H"]
    at = mols[KEY].internal_coordinates(pb.reference_coords(mols[KEY]))["C-O-H"] + held["angle_err_deg"]["C-O-H"]
    assert again[None]["strain"]["C-O-H"] == pytest.approx((at - th) / 1.5, abs=1e-2)   # in widths, 1.5 degrees at HF
    assert f"Full data, without C–O–H: {again['C-O-H']['bond_rms_ma']:.2f};" in text["hf"]


def test_the_distinct_bonds_are_named_after_their_atoms(mols):
    for key in pb.HELD_OUT:                                                            # a name is the elements of its atoms, in order
        m = mols[key]
        for name, groups in [*m.bonds.items(), *(m.angles or {}).items()]:
            letters = re.findall(r"Cl|[CNOFSH]", re.sub(r"\(.*?\)|[a-z]+$", "", name))
            for g in groups:
                own = [m.elems[i] for i in g]
                assert letters[:len(own)] in (own, own[::-1]), (key, name, own)
    ref = mols[KEY].internal_coordinates(pb.reference_coords(mols[KEY]))
    assert ref["C=O"] < ref["C-O"] - 0.1                                               # the double bond is the short one


def test_equal_bonds_are_one_column(mols):
    mol = mols["formaldehyde"]
    row = {"part": "", "name": "fit", "values": pe.checked(mol, "fit", _scored(mol, pb.reference_coords(mol)), True), "sd": {"C-H": 0.0021}, "rms": 0.0}
    lines = pe.structure_table(mol, [row])
    pe.check_table(lines, mol, [row])
    assert lines[0].count("C–H, Å") == 1 and lines[0].count("Å |") == len(mol.bonds) + 1 and "(21)" in lines[-1]


def test_the_corrections_lead_from_the_measured_to_the_used_constant(made, mols, tmp_path):
    mol = mols[KEY]
    iso = pb.data_subset(mol.elems, pb.isotopologue_inputs(mol), "natural")
    x = pb.reference_coords(mol)
    np.savez(tmp_path / "z.npz", **_arrays(mol, x, x, mol.internal_coordinates(x), iso, vibration=VIBRATION))
    inp = pc.Inputs(tmp_path / "z.npz", mol.elems)
    rows = pe.constants(inp, mol)
    assert [r[0] for r in rows] == ["A", "B", "C"] and [r[1] for r in rows] == list(mol.species[0].abc_mhz)
    for _, b0, vib, el, bo, be, sd, parts in rows:
        assert vib == pytest.approx(VIBRATION * b0, rel=1e-6) and el == pytest.approx(2e-4 * b0) and bo < 0
        assert b0 + vib + el + bo == pytest.approx(be, abs=1e-6) and sd == pytest.approx(np.sqrt(5) * 1e-3 * be)
        assert parts == pytest.approx(2e-3 * be / 0.15)                                # Sec. 3.3: 15% of them
    inp.z["sigma_stated_mhz"] = inp.z["sigma_stated_mhz"] * 0.5                        # a run without this term would say so here
    with pytest.raises(SystemExit, match="Born-Oppenheimer"):
        pe.constants(inp, mol)


def test_a_planar_parent_fixes_two_directions_and_gets_no_bond_uncertainty(made, mols):
    runs, _ = pe.load(made[0] / "full", made[0] / "sparse")
    alone = {d: pe.constants_alone(pe.inputs(runs, "hf", mols[KEY], d), mols[KEY]) for d in pb.DATA_SETS}
    assert (alone["parent"]["fixed"], alone["parent"]["free"], alone["parent"]["sd"]) == (2, 7, {})
    assert alone["natural"]["fixed"] == alone["full"]["fixed"] == 7 and set(alone["full"]["sd"]) == set(mols[KEY].bonds)
    assert all(alone["full"]["sd"][b] < alone["natural"]["sd"][b] for b in mols[KEY].bonds)


def test_isotope_numbers_are_raised():
    assert pe.species(["HCO18OH", "D13COOD", "trans-HCOOH"]) == "HCO¹⁸OH, D¹³COOD, trans-HCOOH"
