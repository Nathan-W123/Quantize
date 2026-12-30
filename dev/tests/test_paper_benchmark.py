"""scripts/paper_benchmark.py and scripts/paper_cost_ladder.py (T-238, D-484).

The helpers are checked on their own, mixed estimation is checked against
scripts.mixed_estimation_baseline's fit, and water at HF/6-31G runs end to end
through all three arms (offline, about 20 s).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT / ".github", _ROOT, _ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import paper_benchmark as pb  # noqa: E402
import paper_cost_ladder as pcl  # noqa: E402

METHOD, BASIS, AUB = pb._setup("hf")
WATER = pb.molecule_pool(AUB)["water"]


def _theory():
    return pb.theory_minimum(AUB, WATER, METHOD, BASIS)


def test_setup_keeps_argv_and_refuses_a_second_level():
    argv = list(sys.argv)
    pb._setup("hf")
    assert sys.argv == argv
    with pytest.raises(RuntimeError, match="one level per process"):
        pb._setup("b3lyp")


def test_bond_centres_average_targets_and_name_the_untargeted():
    th = _theory()
    name = next(iter(WATER.bonds))
    pairs = WATER.bonds[name]
    targets = {tuple(sorted(p)): 1.0 + 0.01 * n for n, p in enumerate(pairs)}
    centres, missing = pb.bond_centres(WATER, th, targets)
    assert centres[name] == pytest.approx(np.mean(list(targets.values())))
    assert missing == []
    # Drop one pair: its theory length stands in, and the name is reported.
    first = tuple(sorted(pairs[0]))
    partial = {k: v for k, v in targets.items() if k != first}
    centres2, missing2 = pb.bond_centres(WATER, th, partial)
    a, b = first
    expect = np.mean([float(np.linalg.norm(th[b] - th[a]))] + list(partial.values()))
    assert centres2[name] == pytest.approx(expect)
    assert missing2 == [name]


def test_score_bond_centres_matches_score_coords_at_the_reference():
    ref = pb.reference_coords(WATER)
    centres = WATER.internal_coordinates(ref)
    assert pb.score_bond_centres(WATER, {k: centres[k] for k in WATER.bonds})["bond_rms_ma"] == pytest.approx(0.0, abs=1e-9)
    shifted = {k: centres[k] + 0.002 for k in WATER.bonds}
    assert pb.score_bond_centres(WATER, shifted)["bond_rms_ma"] == pytest.approx(2.0, rel=1e-9)


def _snapshot_targets():
    from scripts.mixed_estimation_baseline import corrected_targets
    from scripts.monofluoro_benchmark import build_isotopologues
    th = _theory()
    isos = build_isotopologues(WATER)
    return th, corrected_targets(WATER, isos, None, coords_ang=th)


def test_me_fit_without_centres_is_the_baseline_fit():
    from scripts.mixed_estimation_baseline import mixed_estimation_fit
    th, tg = _snapshot_targets()
    sig = float(AUB.SIGMA_X_ANG)
    ours = pb.me_fit(WATER, tg, th, sig)
    theirs, _ = mixed_estimation_fit(WATER, tg, th, sig)
    assert np.allclose(ours, theirs, atol=1e-9)


def test_me_fit_centres_pull_the_bonds():
    th, tg = _snapshot_targets()
    sig = float(AUB.SIGMA_X_ANG)
    base = WATER.internal_coordinates(pb.me_fit(WATER, tg, th, sig))
    name = next(iter(WATER.bonds))
    far = {name: WATER.internal_coordinates(th)[name] + 0.05}
    moved = WATER.internal_coordinates(pb.me_fit(WATER, tg, th, sig, centres=far))
    assert moved[name] > base[name] + 1e-4


def test_me_targets_read_the_snapshot():
    best = {"spectral_isotopologues_snapshot": [
        {"masses": [16.0, 1.0, 1.0], "component_indices": [0, 2], "obs_constants": [100.0, 50.0],
         "sigma_constants": [2.0, 0.0]}]}
    got = pb.me_targets(best)
    assert [(t["component"], t["value"], t["sigma"]) for t in got] == [(0, 100.0, 2.0), (2, 50.0, 1.0)]
    assert np.allclose(got[0]["masses"], [16.0, 1.0, 1.0])
    assert pb.me_targets({}) == []


def test_frozen_core_orbitals():
    assert pcl.frozen_core_orbitals(["H", "H"]) == 0
    assert pcl.frozen_core_orbitals(["O", "H", "H"]) == 1
    assert pcl.frozen_core_orbitals(["C", "O", "H", "H"]) == 2
    assert pcl.frozen_core_orbitals(["S", "O", "O"]) == 7
    assert pcl.frozen_core_orbitals(["Cl", "C", "H", "H", "F"]) == 7


def test_frozen_core_refuses_beyond_argon():
    with pytest.raises(ValueError, match="Z = 35"):
        pcl.frozen_core_orbitals(["Br", "H"])


def test_ccsdt_energy_is_frozen_core_ccsd_t_and_its_gradient_matches_finite_difference():
    # 6-31G HF has enough virtuals for a nonzero (T) (in STO-3G it is exactly 0).
    from pyscf import cc, gto, scf
    g = pcl.CCSDTGradients(["F", "H"], basis="6-31g")
    x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.92]])
    r = g.run_gradient(x)
    mol = gto.M(atom=[("F", (0, 0, 0)), ("H", (0, 0, 0.92))], basis="6-31g", unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    ref = cc.CCSD(mf, frozen=1).run(conv_tol=1e-9)
    e_t = ref.ccsd_t()
    assert abs(e_t) > 1e-5
    assert r.energy == pytest.approx(ref.e_tot + e_t, abs=1e-8)
    assert g.last_frozen == 1 and g.last_e_t == pytest.approx(e_t, abs=1e-9)
    h = 1e-4
    xp, xm = x.copy(), x.copy()
    xp[1, 2] += h
    xm[1, 2] -= h
    fd = (g.run_gradient(xp).energy - g.run_gradient(xm).energy) / (2 * h) * 0.529177210903   # Ha/bohr
    assert r.gradient_bohr[5] == pytest.approx(fd, rel=1e-4, abs=1e-6)
    assert g.calls == 3


def test_cost_ladder_run_keeps_the_point_group(tmp_path):
    # The same search as at cc-pVTZ, in a small basis: symmetrised, converged,
    # the two O-H bonds equal. Its own process: it starts at B3LYP, and this
    # module imported the benchmark at HF.
    import os
    import subprocess
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-I", "-B", str(_ROOT / "scripts" / "paper_cost_ladder.py"), "water",
                        str(tmp_path), "6-31g"], capture_output=True, text=True, env=env, cwd=tmp_path,
                       stdin=subprocess.DEVNULL, timeout=600, check=False)
    assert p.returncode == 0, p.stderr[-2000:]
    r = json.loads((tmp_path / "ccsdt_6-31g_water.json").read_text())
    c = r["ccsdt"]
    assert c["converged"] and c["point_group"] == "C2v"
    x = np.asarray(c["coords"])
    assert np.linalg.norm(x[1] - x[0]) == pytest.approx(np.linalg.norm(x[2] - x[0]), abs=1e-9)
    assert r["search_seconds"]["cpu"] > 0 and r["total_seconds"]["cpu"] >= r["search_seconds"]["cpu"]
    assert r["cc_basis"] == "6-31g"


def test_provenance_marks_a_dirty_tree(monkeypatch):
    monkeypatch.setattr(pb, "_git", lambda *a: " M scripts/x.py" if a[0] == "status" else "abc")
    assert pb.provenance()["dirty"] is True
    monkeypatch.setattr(pb, "_git", lambda *a: "" if a[0] == "status" else "abc")
    assert pb.provenance()["dirty"] is False


def test_score_uses_the_equilibrium_structure():
    pool = pb.molecule_pool(AUB)
    mol = next(m for m in pool.values() if getattr(m, "equilibrium_geometry", None) is not None
               and np.max(np.abs(np.asarray(m.equilibrium_geometry) - np.asarray(m.geometry))) > 1e-4)
    assert pb.score_coords(mol, np.asarray(mol.equilibrium_geometry))["bond_rms_ma"] == pytest.approx(0, abs=1e-9)


def test_isotopologue_inputs_carry_the_flat_model_error():
    isos = pb.isotopologue_inputs(WATER)
    assert all(i["sigma_includes_systematic"] for i in isos)
    assert all(len(i["sigma_systematic_mhz"]) == len(i["components"]) for i in isos)


def test_groups_split_on_the_shipped_offsets_pool():
    from dev.blind_references import BLIND_SET
    path = _ROOT / ".github" / "backend" / "spectral" / "data" / "bond_offsets_by_level.json"
    levels = json.loads(path.read_text())["levels"]
    known = set(pb.molecule_pool(AUB))
    for lv in ("hf/6-31g", "b3lyp/6-31g(d)"):
        in_pool = set(levels[lv]["pool"]) & known
        assert in_pool == set(pb.GROUPS["calibration"]), lv
        assert not in_pool & set(pb.HELD_OUT), lv
        assert not set(levels[lv]["pool"]) & {m.key for m in BLIND_SET}, lv
    assert set(sum(pb.GROUPS.values(), [])) == known - {m.key for m in BLIND_SET}      # those six are in no group and no average


# ---- table, on made-up results (fast) ----------------------------------------

def _row(key, level, arm, legs, commit="c0", dirty=False, **extra):
    r = {"key": key, "level": level, "arm": arm, "provenance": {"commit": commit, "dirty": dirty},
         "provenance_end": {"commit": commit, "dirty": dirty},
         "theory_seconds": {"wall": 1.0, "cpu": 1.0}, "fit_seconds": {"wall": 2.0, "cpu": 2.0}}
    r.update({k: {"bond_rms_ma": v, "angle_rms_deg": v / 10, "rms_z": 1.0, "seconds": {"cpu": 3.0}}
              for k, v in legs.items()})
    if arm != "theory":
        r["tilt"] = {"applied": True, "targets": "mp2" if arm == "hybrid_mp2" else None, "fallback_from": None}
    r.update(extra)
    return r


def _write(d, rows):
    for r in rows:
        (d / f"{r['level']}_{r['key']}_{r['arm']}.json").write_text(json.dumps(r))


def _full(key, base, **kw):
    return [_row(key, "hf", "theory", {"theory": base}, **kw),
            _row(key, "hf", "hybrid", {"theory_offsets": base / 2, "me_raw": base / 3, "me": base / 4,
                                       "me_w": base / 5, "hybrid": base / 6}, **kw),
            _row(key, "hf", "hybrid_mp2", {"theory_mp2": base / 7, "me_mp2": base / 8, "me_w_mp2": base / 9,
                                           "hybrid_mp2": base / 10}, **kw)]


def test_table_means_each_group_and_skips_other_json(tmp_path):
    _write(tmp_path, _full("aziridine", 6.0) + _full("pyridine", 12.0))
    (tmp_path / "ccsdt_water.json").write_text(json.dumps({"key": "water", "provenance": {"commit": "c0"},
                                                           "provenance_end": {"commit": "c0", "dirty": False},
                                                           "ccsdt": {"bond_rms_ma": 1.0, "angle_rms_deg": 0.1,
                                                                     "converged": True},
                                                           "total_seconds": {"cpu": 30.0}}))
    txt = pb.table(tmp_path)
    row = next(ln for ln in txt.splitlines() if ln.startswith("| held_out_ten | 2 |") and "bond" not in ln)
    cells = [float(c) for c in row.strip("|").split("|")[2:]]
    assert cells[0] == pytest.approx(9.0) and cells[-1] == pytest.approx(0.9)   # mean, not max
    assert "| water | 1.000 |" in txt


def test_the_costs_count_the_minimum_and_the_electronic_term(tmp_path, monkeypatch):
    root, out = tmp_path / "root", tmp_path / "out"
    (root / "docs" / "paper").mkdir(parents=True)
    out.mkdir()
    monkeypatch.setattr(pb, "ROOT", root)
    (root / "docs" / "paper" / "electronic_g.json").write_text(json.dumps({"_seconds": {"aziridine": 4.0, "pyridine": 8.0}}))
    rows = [{**r, "level": lv, "electronic_term": True, "theory_seconds": {"cpu": 10.0 if lv == "hf" else 20.0}}
            for lv in ("hf", "b3lyp") for r in _full("aziridine", 6.0) + _full("pyridine", 12.0)]
    _write(out, rows)
    (out / "ccsdt_aziridine.json").write_text(json.dumps({"key": "aziridine", "provenance": {"commit": "c0"}, "provenance_end": {"commit": "c0", "dirty": False},
                                                          "ccsdt": {"bond_rms_ma": 1.0, "angle_rms_deg": 0.1, "converged": True}, "total_seconds": {"cpu": 30.0}}))
    txt = pb.table(out)
    assert next(x for x in txt.splitlines() if x.startswith("| aziridine | 1.000 |")).endswith("| 30 | 1.000 | 26 |")      # 20 + 2 + 4
    last = {lv: next(x for x in txt.split(f"## {lv}: CPU seconds")[1].splitlines() if x.startswith("| held_out_ten")).split("|")[-2].strip() for lv in ("hf", "b3lyp")}
    assert last == {"hf": "26.0", "b3lyp": "6.0"}                             # at HF also the B3LYP minimum


def test_table_names_what_it_leaves_out(tmp_path):
    rows = _full("aziridine", 6.0) + _full("pyridine", 12.0)
    del rows[5]["theory_mp2"]                                       # pyridine's MP2 search failed
    rows[2]["tilt"]["fallback_from"] = {"targets": "mp2", "reason": "refinement did not converge"}
    _write(tmp_path, rows)
    txt = pb.table(tmp_path)
    import re
    assert not any(re.match(r"\| held_out_ten \| \d+ \|", ln) for ln in txt.splitlines())
    assert "aziridine: " in txt and "fell back to class offsets" in txt
    assert "pyridine: theory_mp2 (MP2 search did not converge)" in txt


def test_table_drops_offsets_legs_of_an_untilted_run(tmp_path):
    rows = _full("aziridine", 6.0)
    rows[1]["tilt"] = {"applied": False, "reason": "no offsets"}
    _write(tmp_path, rows)
    txt = pb.table(tmp_path)
    assert "theory_offsets (tilt not applied (no offsets))" in txt
    assert "me_raw (" not in txt   # classic ME needs no tilt
    assert "No results yet at hf: " in txt and "pyridine" in txt.split("No results yet at hf: ")[1]


@pytest.mark.parametrize("bad", ["dirty", "commit", "changed"])
def test_table_refuses_dirty_mixed_or_moving_commits(tmp_path, bad):
    rows = _full("aziridine", 6.0)
    if bad == "dirty":
        rows[0]["provenance"]["dirty"] = True
    elif bad == "commit":
        rows[0]["provenance"]["commit"] = rows[0]["provenance_end"]["commit"] = "c1"
    else:
        rows[0]["provenance_end"]["commit"] = "c1"
    _write(tmp_path, rows)
    with pytest.raises(SystemExit, match={"dirty": "dirty", "commit": "more than one commit",
                                          "changed": "changed during"}[bad]):
        pb.table(tmp_path)


def test_table_skips_small_basis_rungs_and_checks_their_commit(tmp_path):
    cc = {"key": "water", "cc_basis": "6-31g", "provenance": {"commit": "zz", "dirty": False},
          "provenance_end": {"commit": "zz", "dirty": False},
          "ccsdt": {"bond_rms_ma": 1.0, "angle_rms_deg": 0.1, "converged": True}, "total_seconds": {"cpu": 30.0}}
    (tmp_path / "ccsdt_6-31g_water.json").write_text(json.dumps(cc))
    _write(tmp_path, _full("aziridine", 6.0))
    assert "CCSD(T)" not in pb.table(tmp_path)          # the test rung is not the cc-pVTZ one
    cc["cc_basis"] = "cc-pvtz"
    (tmp_path / "ccsdt_water.json").write_text(json.dumps(cc))
    with pytest.raises(SystemExit, match="more than one commit"):
        pb.table(tmp_path)                                   # zz against the benchmark's c0


@pytest.mark.parametrize("bad", ["dirty_end", "changed"])
def test_ccsdt_rows_alone_are_still_checked(tmp_path, bad):
    cc = {"key": "water", "provenance": {"commit": "c0", "dirty": False},
          "provenance_end": {"commit": "c0", "dirty": bad == "dirty_end"},
          "ccsdt": {"bond_rms_ma": 1.0, "angle_rms_deg": 0.1, "converged": True}, "total_seconds": {"cpu": 30.0}}
    if bad == "changed":
        cc["provenance_end"]["commit"] = "c1"
    (tmp_path / "ccsdt_water.json").write_text(json.dumps(cc))
    with pytest.raises(SystemExit, match="dirty tree, or the commit changed"):
        pb.table(tmp_path)
    cc2 = dict(cc, key="ozone", provenance={"commit": "c9", "dirty": False},
               provenance_end={"commit": "c9", "dirty": False})
    cc["provenance_end"] = {"commit": "c0", "dirty": False}
    (tmp_path / "ccsdt_water.json").write_text(json.dumps(cc))
    (tmp_path / "ccsdt_ozone.json").write_text(json.dumps(cc2))
    with pytest.raises(SystemExit, match="more than one commit"):
        pb.table(tmp_path)


def test_mp2_legs_need_the_mp2_targets_applied(tmp_path):
    rows = _full("aziridine", 6.0)
    rows[2]["tilt"] = {"applied": True, "targets": None, "fallback_from": None}   # offsets, no fallback note
    _write(tmp_path, rows)
    txt = pb.table(tmp_path)
    assert "hybrid_mp2 (MP2 targets not applied" in txt
    # The z and CPU tables count the same molecules as the RMS tables: none here.
    assert "| held_out_ten | hybrid" not in txt and "CPU seconds" not in txt


def test_a_dirty_tree_at_the_end_or_no_commit_is_refused(tmp_path):
    rows = _full("aziridine", 6.0)
    rows[1]["provenance_end"]["dirty"] = True
    _write(tmp_path, rows)
    with pytest.raises(SystemExit, match="dirty"):
        pb.table(tmp_path)
    rows[1]["provenance_end"]["dirty"] = False
    for r in rows:
        r["provenance"]["commit"] = r["provenance_end"]["commit"] = "unknown"
    _write(tmp_path, rows)
    with pytest.raises(SystemExit, match="no commit recorded"):
        pb.table(tmp_path)


def test_end_provenance_reads_git_at_the_end(monkeypatch):
    monkeypatch.setattr(pb, "_git", lambda *a: "" if a[0] == "status" else "later")
    assert pb.end_provenance()["commit"] == "later"


def test_mp2_minimum_takes_the_last_converged_search():
    s = [{"converged": True, "n": 1}, {"converged": False, "n": 2}, {"converged": True, "n": 3},
         {"converged": False, "n": 4}]
    assert pb.mp2_minimum(s)["n"] == 3
    assert pb.mp2_minimum([{"converged": False}]) is None and pb.mp2_minimum([]) is None


def test_pick_optimizer_is_the_fit_that_is_best():
    class O:
        def __init__(self, wd):
            self.workdir, self.history = wd, []
    a, b, refit, c = O("x/start_01"), O("x/start_02"), O("x/start_02"), O("x/start_03")
    opts = [O("x/corrections"), a, b, refit, c]
    assert pb.pick_optimizer(opts, {"idx": 2, "history": b.history}) is b       # not the failed refit
    assert pb.pick_optimizer(opts, {"idx": 3, "history": c.history}) is c
    assert pb.pick_optimizer(opts, {"idx": 3, "history": []}) is None
    assert pb.pick_optimizer(opts, {"idx": 3}) is None


def test_me_fit_with_a_data_term_uses_it_unchanged():
    # The per-constant data term passed as data_rows gives the same fit.
    from backend.spectral.centrifugal_distortion import rotational_constants_mhz
    th, tg = _snapshot_targets()
    sig = float(AUB.SIGMA_X_ANG)

    def rows(c):
        return [(float(rotational_constants_mhz(c, t["masses"])[t["component"]]) - t["value"]) / t["sigma"] for t in tg]
    a = pb.me_fit(WATER, tg, th, sig)
    b = pb.me_fit(WATER, tg, th, sig, data_rows=rows)
    assert np.allclose(a, b, atol=1e-9)


def test_hybrid_data_rows_are_the_spectral_models_own():
    class Spec:
        def stacked(self, c, want_jacobian=True):
            assert want_jacobian is False
            return None, np.array([1.0, -2.0, 3.0])

    class Opt:
        spectral = Spec()
    assert np.array_equal(pb.hybrid_data_rows(Opt())(np.zeros((3, 3))), [1.0, -2.0, 3.0])


def test_timed_counts_only_its_own_cpu():
    _, s = pb._timed(sum, range(1000))
    assert s["cpu"] < 0.5 < pb._cpu_seconds()


def test_ccsd_that_does_not_converge_is_refused():
    g = pcl.CCSDTGradients(["F", "H"], basis="6-31g", cc_max_cycle=1)
    with pytest.raises(RuntimeError, match="CCSD did not converge"):
        g.run_gradient(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.92]]))


def _bowl_row(key, arm, bond, commit="c1", surface="harmonic", **kw):
    r = _row(key, "hf", arm, {arm: bond}, commit=commit, **kw)
    r["tilt"] = {"applied": True, "targets": "mp2" if arm == "hybrid_mp2_bowl" else None, "fallback_from": None}
    r["prior_surface"] = {"surface": surface}
    return r


def _coords(r, arm, shift=0.0):
    r[arm]["coords"] = (np.arange(9.0).reshape(3, 3) / 10 + shift).tolist()
    return r


def test_ablation_table_compares_like_with_like_and_checks_the_controls(tmp_path, monkeypatch):
    fz, ab = tmp_path / "frozen", tmp_path / "abl"
    fz.mkdir(), ab.mkdir()
    rows = _full("aziridine", 6.0) + _full("pyridine", 12.0) + _full("furan", 18.0)
    for r in rows:
        if r["arm"] in ("hybrid", "hybrid_mp2"):
            _coords(r, r["arm"])
    _write(fz, rows)
    bowls = [_bowl_row("aziridine", "hybrid_bowl", 1.5), _bowl_row("pyridine", "hybrid_bowl", 2.5),
             _bowl_row("furan", "hybrid_bowl", 9.0, surface="real"),          # the switch did not apply
             _bowl_row("aziridine", "hybrid_mp2_bowl", 0.7)]
    ctrl = _coords(_row("aziridine", "hf", "hybrid", {"hybrid": 1.0}, commit="c1"), "hybrid")
    ctrl["tilt"] = {"applied": True, "targets": None, "fallback_from": None}
    _write(ab, bowls + [ctrl])
    monkeypatch.setattr(pb, "_git", lambda *a: "runner/run_generic.py\n.github/backend/multistart.py")
    txt = pb.ablation_table(fz, ab)
    assert "Real surface: commit c0. Fixed quadratic: commit c1." in txt
    assert "Engine files changed between them: runner/run_generic.py, .github/backend/multistart.py" in txt
    assert "largest coordinate difference from the frozen runs is 0.0e+00 A" in txt and "WARNING" not in txt
    row = next(ln for ln in txt.splitlines() if ln.startswith("| held_out_ten | 2 |"))
    cells = [float(c) for c in row.strip("|").split("|")[2:]]
    # real hybrid means 1.0 and 2.0 (base / 6); fixed 1.5 and 2.5; largest change 0.5
    assert cells[:3] == pytest.approx([1.5, 2.0, 0.5])
    assert "- furan: the fixed quadratic was not used" in txt
    assert "## hf: hybrid_mp2, real surface against the fixed quadratic" in txt
    # A control that moved is named.
    ctrl["hybrid"]["coords"] = (np.arange(9.0).reshape(3, 3) / 10 + 1e-4).tolist()
    _write(ab, [ctrl])
    assert "WARNING: the later commit does not reproduce the default: hf/aziridine/hybrid 1.0e-04 A" \
        in pb.ablation_table(fz, ab)
    # Different tilts are not compared.
    bowls[0]["tilt"]["applied"] = False
    _write(ab, bowls[:1])
    assert "- aziridine: the two runs set up different tilts" in pb.ablation_table(fz, ab)


def test_ablation_table_names_unusable_controls_and_fills_its_own_columns(tmp_path, monkeypatch):
    fz, ab = tmp_path / "frozen", tmp_path / "abl"
    fz.mkdir(), ab.mkdir()
    rows = _full("aziridine", 6.0) + _full("pyridine", 12.0)
    for r in rows:
        if r["arm"] in ("hybrid", "hybrid_mp2"):
            _coords(r, r["arm"])
    _write(fz, rows)
    bowl = _bowl_row("aziridine", "hybrid_bowl", 1.5)
    bowl["hybrid_bowl"]["rms_z"] = 0.5
    bowl["fit_seconds"]["cpu"] = 7.0
    # Three controls: one failed at the later commit, one of another shape, one with no frozen run.
    failed = _row("aziridine", "hf", "hybrid", {}, commit="c1")
    failed["hybrid"] = None
    other = _row("pyridine", "hf", "hybrid", {"hybrid": 2.0}, commit="c1")
    other["hybrid"]["coords"] = np.zeros((4, 3)).tolist()
    extra = _coords(_row("furan", "hf", "hybrid", {"hybrid": 2.0}, commit="c1"), "hybrid")
    _write(ab, [bowl, failed, other, extra])
    monkeypatch.setattr(pb, "_git", lambda *a: "")
    txt = pb.ablation_table(fz, ab)
    assert "hf/aziridine/hybrid (failed at the later commit)" in txt
    assert "hf/furan/hybrid (no frozen run)" in txt
    assert "does not reproduce the default: hf/pyridine/hybrid inf A" in txt
    assert "- pyridine: not run" in txt                       # a frozen run without its bowl run
    row = next(ln for ln in txt.splitlines() if ln.startswith("| held_out_ten | 1 |"))
    cells = [float(c) for c in row.strip("|").split("|")[2:]]
    assert cells[3:] == pytest.approx([0.1, 0.15, 1.0, 0.5, 2.0, 7.0])   # angles, z, fit CPU: real, fixed


def test_bowl_legs_need_the_switch_and_follow_their_base_arms_rules():
    r = _bowl_row("water", "hybrid_mp2_bowl", 1.0)
    assert pb.leg_status(r, "hybrid_mp2_bowl") is None
    r["tilt"]["fallback_from"] = {"reason": "x"}
    assert "fell back" in pb.leg_status(r, "hybrid_mp2_bowl")
    assert pb.leg_status(_bowl_row("water", "hybrid_bowl", 1.0, surface=None), "hybrid_bowl") \
        == "the fixed quadratic was not used"
    assert pb.BOWL_OF == {"hybrid_bowl": "hybrid", "hybrid_mp2_bowl": "hybrid_mp2"}


# ---- water at HF/6-31G, end to end ---------------------------------------------

@pytest.fixture(scope="module")
def water_runs(tmp_path_factory):
    import os
    out = tmp_path_factory.mktemp("paper")
    old = os.environ.get("PAPER_RUN_ROOT")
    os.environ["PAPER_RUN_ROOT"] = str(out / "work")
    try:
        return out, {arm: pb.run("water", "hf", arm, out) for arm in pb.ARMS}
    finally:
        if old is None:
            os.environ.pop("PAPER_RUN_ROOT", None)
        else:
            os.environ["PAPER_RUN_ROOT"] = old


def test_water_end_to_end(water_runs):
    out, runs = water_runs
    th = runs["theory"]["theory"]
    hy, mp = runs["hybrid"], runs["hybrid_mp2"]
    # Theory alone at HF/6-31G is far off (8.1 mA); the hybrid comes to 0.52.
    assert th["bond_rms_ma"] > 5.0
    assert hy["hybrid"]["bond_rms_ma"] < 0.7 and mp["hybrid_mp2"]["bond_rms_ma"] < 0.7
    for leg in (hy["me"], hy["me_raw"], hy["me_w"], mp["me_mp2"], mp["me_w_mp2"]):
        assert leg["bond_rms_ma"] < 1.0
    # Water is one of three molecules behind the H-O offset: the targets miss its
    # reference by its own error less the class mean, no more.
    ho = json.loads((_ROOT / ".github" / "backend" / "spectral" / "data" / "bond_offsets_by_level.json")
                    .read_text())["levels"]["hf/6-31g"]["classes"]["H-O"]
    miss = 1e3 * abs(ho["errors_ang"]["water"][0] - ho["offset_ang"])
    assert ho["n"] == 3 and hy["theory_offsets"]["bond_rms_ma"] == pytest.approx(miss, abs=0.02)
    # Classic ME (centred on the minimum) differs from ME centred on the targets,
    # and both differ from ME with the hybrid's own data term.
    assert abs(hy["me_raw"]["bond_rms_ma"] - hy["me"]["bond_rms_ma"]) > 1e-3
    assert abs(hy["me_w"]["bond_rms_ma"] - hy["me"]["bond_rms_ma"]) > 1e-3
    assert hy["me_n_constants"] == 6 == mp["me_n_constants"] and hy["me_w_available"]
    assert hy["tilt"]["applied"] and hy["tilt"]["untargeted_bonds"] == [] and hy["tilt"]["fallback_from"] is None
    assert mp["tilt"]["targets"] == "mp2" and mp["tilt"]["fallback_from"] is None
    assert mp["theory_mp2"]["bond_rms_ma"] < 3.0 and mp["theory_mp2"]["seconds"]["cpu"] > 0
    assert len(mp["mp2_searches"]) >= 1
    # quantize run's default: three starts, the Hessian refreshed at the answer.
    assert hy["run"]["preset"] == "BALANCED" and hy["run"]["starts"] == ["start_01", "start_02", "start_03"]
    assert hy["run"]["hessian_refreshed"] and mp["run"]["hessian_refreshed"]
    # ME with the hybrid's data term: the rows are the fit's own (chi^2 at the
    # answer is small), and the ME and MP2-search CPU are their own, not the process's.
    assert 0 < hy["me_w_chi2_at_answer"] < 5.0
    assert hy["me_seconds"]["me_w"]["cpu"] < min(1.0, hy["fit_seconds"]["cpu"])
    assert mp["theory_mp2"]["seconds"]["cpu"] <= mp["fit_seconds"]["cpu"]
    assert hy["hybrid"]["rms_z"] is not None and hy["hybrid"]["rms_z"] > 0
    for r in runs.values():
        assert r["provenance"]["commit"] and r["provenance"]["pyscf"]
        assert r["provenance_end"]["commit"] == r["provenance"]["commit"]
        # Each phase's CPU is its own (not the process total), close to its wall time.
        assert r["theory_seconds"]["cpu"] <= 1.5 * r["theory_seconds"]["wall"] + 0.5
        assert r["total_seconds"]["cpu"] >= r["theory_seconds"]["cpu"]
    assert (out / "hf_water_hybrid.json").exists()
    # The fixed quadratic (the ablation's arms): the switch applied, one real
    # Hessian to build it, no ME legs, close to the real surface on water
    # (0.523 against 0.516 mA when written) and a cheaper fit.
    for bowl, real in pb.BOWL_OF.items():
        b = runs[bowl]
        assert b["prior_surface"]["surface"] == "harmonic" and b["prior_surface"]["real_hessians"] == 1
        assert pb.leg_status(b, bowl) is None and "me" not in b and "me_w" not in b
        assert abs(b[bowl]["bond_rms_ma"] - runs[real][real]["bond_rms_ma"]) < 0.1
        assert b["fit_seconds"]["cpu"] < runs[real]["fit_seconds"]["cpu"]
        assert b["tilt"]["applied"] and b["tilt"]["targets"] == runs[real]["tilt"]["targets"]
    assert len(runs["hybrid_mp2_bowl"]["mp2_searches"]) >= 1
    # Each run works in its own directory.
    assert len(list((out / "work").iterdir())) == 4


@pytest.mark.parametrize("arm", ["hybrid", "hybrid_mp2"])
def test_the_side_file_alone_reproduces_the_fits(water_runs, arm):
    """The saved arrays are the fit: the hybrid's optimum condition holds at its
    answer, mixed estimation from them lands on the stored answer, and the pieces
    of the weights rebuild the covariance."""
    from scipy.linalg import solve_triangular
    from backend.spectral.bond_offset_tilt import tilt_terms
    from backend.spectral.centrifugal_distortion import rotational_constants_mhz
    out, runs = water_runs
    r = runs[arm]
    z = dict(np.load(out / r["fit_inputs"]))
    mol = pb.molecule_pool(pb._setup("hf")[2])["water"]
    x = z["coords_answer"]
    assert np.array_equal(x, np.asarray(r[arm]["coords"]))
    calc = lambda c: np.array([rotational_constants_mhz(c, z["masses"][s])[a]  # noqa: E731
                               for s, a in zip(z["constant_species"], z["constant_axis"])])
    L = np.linalg.cholesky(z["cov_mhz2"])
    rows = lambda c: solve_triangular(L, z["target_mhz"] - calc(c), lower=True)  # noqa: E731
    assert float(np.sum(rows(x) ** 2)) == pytest.approx(r["me_w_chi2_at_answer"], rel=1e-9)
    # The data's pull and the energy's cancel at the answer.
    h, J = 1e-5, np.zeros((len(z["target_mhz"]), x.size))
    for k in range(x.size):
        d = np.zeros(x.size)
        d[k] = h
        J[:, k] = (rows(x + d.reshape(x.shape)) - rows(x - d.reshape(x.shape))) / (2 * h)
    step = (x - z["coords_gradient"]).ravel() / 0.529177210903
    g = z["gradient_ha_per_bohr"] + z["hessian_ha_per_bohr2"] @ step
    pull = float(z["alpha_per_ha"]) * g / 0.529177210903
    assert np.abs(J.T @ rows(x) + pull).max() < 1e-3 * np.abs(pull).max()
    # The tilted minimum carries the targets, and its tilt cancels the real gradient there.
    d = [np.linalg.norm(z["coords_tilted_minimum"][i] - z["coords_tilted_minimum"][j]) for i, j in z["tilt_pairs"]]
    want = r["targets_mp2" if arm == "hybrid_mp2" else "theory_offsets"]["bond_err_ma"]
    (bond, miss), = want.items()                       # water has one distinct bond
    ref = mol.internal_coordinates(pb.reference_coords(mol))
    assert 1e3 * (np.mean(d) - ref[bond]) == pytest.approx(miss, abs=2e-3)
    assert len(z["tilt_ha_per_bohr"]) == len(z["tilt_pairs"]) == 2
    assert np.allclose(d, z["tilt_targets_ang"], atol=1e-6)
    assert np.abs(tilt_terms(x, z["tilt_pairs"], z["tilt_ha_per_bohr"])[1]).max() > 1e-4
    # alpha: the mean variance of the bonds under the surface is sigma_x^2 (Eq. 5). The
    # engine first projects the rigid motions out of a Hessian taken off the minimum (6e-5 here).
    from backend.spectral.SVD import _CURVATURE_FLOOR_REL
    H = z["hessian_ha_per_bohr2"] / 0.529177210903 ** 2
    w, v = np.linalg.eigh((H + H.T) / 2)
    keep = w > _CURVATURE_FLOOR_REL * max(np.abs(w).max(), 1.0)
    p = z["prior_bond_rows"] @ v[:, keep]
    assert np.mean(np.sum(p * p / w[keep], axis=1)) / float(z["alpha_per_ha"]) == pytest.approx(
        float(z["sigma_x_ang"]) ** 2, rel=3e-4)
    # The weights from their parts.
    s, same = z["sigma_correction_mhz"], z["constant_species"][:, None] == z["constant_species"][None]
    R = z["axis_correlation"][np.ix_(z["constant_axis"], z["constant_axis"])] * np.where(same, 1.0, float(z["rho"]))
    assert bool(z["whitened"]) and np.all(s > 0)
    assert np.allclose(np.diag(z["sigma_independent_mhz"] ** 2) + s[:, None] * R * s[None], z["cov_mhz2"], rtol=1e-10)
    assert np.all(z["sigma_independent_mhz"] >= 0.999e-3 * z["observed_mhz"])          # the 0.1% floor
    assert np.all(z["sigma_stated_mhz"] < z["sigma_independent_mhz"])
    # Mixed estimation from the side file is the stored one.
    centres, _ = pb.bond_centres(mol, z["coords_theory"], {tuple(sorted(map(int, q))): t for q, t in zip(z["tilt_pairs"], d)})
    me = pb.me_fit(mol, None, z["coords_theory"], float(z["sigma_x_ang"]), centres=centres, data_rows=rows)
    leg = "me_w" + ("_mp2" if arm == "hybrid_mp2" else "")
    assert pb.score_coords(mol, me)["bond_rms_ma"] == pytest.approx(r[leg]["bond_rms_ma"], abs=2e-3)


def _symmetric_gradient(z, mol):
    """The objective's gradient at the saved answer, kept to the point group, relative
    to the data's own pull there."""
    from scipy.linalg import solve_triangular
    from backend.spectral.centrifugal_distortion import rotational_constants_mhz
    from backend.symmetry import create_symmetry
    x, L = z["coords_answer"], np.linalg.cholesky(z["cov_mhz2"])

    def rows(c):
        calc = [rotational_constants_mhz(c, z["masses"][s])[a] for s, a in zip(z["constant_species"], z["constant_axis"])]
        return solve_triangular(L, z["target_mhz"] - np.array(calc), lower=True)
    h, J = 1e-5, np.zeros((len(z["target_mhz"]), x.size))
    for k in range(x.size):
        d = np.zeros(x.size)
        d[k] = h
        J[:, k] = (rows(x + d.reshape(x.shape)) - rows(x - d.reshape(x.shape))) / (2 * h)
    step = (x - z["coords_gradient"]).ravel() / 0.529177210903
    pull = float(z["alpha_per_ha"]) * (z["gradient_ha_per_bohr"] + z["hessian_ha_per_bohr2"] @ step) / 0.529177210903
    P = np.asarray(create_symmetry("auto", list(mol.elems), x).projection, dtype=float)
    return float(np.abs(P @ (J.T @ rows(x) + pull)).max() / np.abs(P @ pull).max())


def test_the_exact_step_reaches_the_optimum(tmp_path, monkeypatch):
    """Formaldehyde's HDCO breaks C2v, so the default stops a little short; with
    PAPER_EXACT_STEP the gradient vanishes, and the record says which was used."""
    mol = pb.molecule_pool(pb._setup("hf")[2])["formaldehyde"]
    grad, rec = {}, {}
    for v in ("0", "1"):
        monkeypatch.setenv("PAPER_EXACT_STEP", v)
        rec[v] = pb.run("formaldehyde", "hf", "hybrid", tmp_path / v)
        grad[v] = _symmetric_gradient(dict(np.load(tmp_path / v / rec[v]["fit_inputs"])), mol)
    assert grad["1"] < 1e-3 and grad["1"] < 0.2 * grad["0"], grad
    assert [rec[v]["exact_step"] for v in ("0", "1")] == [False, True]
    assert abs(rec["1"]["hybrid"]["bond_rms_ma"] - rec["0"]["hybrid"]["bond_rms_ma"]) < 0.5


def test_a_mistyped_exact_step_is_refused_and_a_mix_too(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_EXACT_STEP", "yes")
    with pytest.raises(ValueError, match="PAPER_EXACT_STEP"):
        pb.exact_step()
    a, b = (_row(k, "hf", "hybrid", {"hybrid": 1.0}) for k in ("water", "ozone"))
    a["exact_step"], b["exact_step"] = True, False
    _write(tmp_path, [a, b])
    with pytest.raises(SystemExit, match="PAPER_EXACT_STEP"):
        pb.load_results(tmp_path)


def test_the_electronic_term_reaches_the_constants(tmp_path, monkeypatch):
    """PAPER_ELECTRONIC adds -(m_e/m_p) g B0 of each species to its constants and
    changes nothing else of the data; the record and the side file say so."""
    from backend.spectral.correction_models import M_E_OVER_M_P
    mol = pb.molecule_pool(pb._setup("hf")[2])["water"]
    z, rec = {}, {}
    for v in ("", "1"):
        monkeypatch.setenv("PAPER_ELECTRONIC", v)
        rec[v] = pb.run("water", "hf", "hybrid", tmp_path / f"e{v}")
        z[v] = dict(np.load(tmp_path / f"e{v}" / rec[v]["fit_inputs"]))
    assert [rec[v]["electronic_term"] for v in ("", "1")] == [False, True]
    table = json.loads((pb.ROOT / "docs" / "paper" / "electronic_g.json").read_text())["water"]
    want = [-M_E_OVER_M_P * table[i["name"]]["ABC".index(c)] * b
            for i in pb.isotopologue_inputs(mol) for c, b in zip(i["components"], i["obs_b0_mhz"])]
    assert min(np.abs(want)) > 1.0                                     # MHz: not lost in rounding
    np.testing.assert_allclose(z["1"]["electronic_mhz"], want, rtol=1e-9)
    assert not z[""]["electronic_mhz"].any()
    np.testing.assert_allclose(z["1"]["target_mhz"] - z[""]["target_mhz"], want, atol=0.02)
    for k in ("sigma_stated_mhz", "sigma_correction_mhz"):
        np.testing.assert_allclose(z["1"][k], z[""][k], rtol=1e-3)
    assert rec["1"]["hybrid"]["bond_rms_ma"] != rec[""]["hybrid"]["bond_rms_ma"]


def test_the_electronic_term_is_never_left_out_quietly(tmp_path, monkeypatch):
    mol = pb.molecule_pool(pb._setup("hf")[2])["water"]
    isos = pb.isotopologue_inputs(mol)
    monkeypatch.delenv("PAPER_ELECTRONIC", raising=False)
    assert pb.electronic_g(mol, isos) is None
    monkeypatch.setenv("PAPER_ELECTRONIC", "on")
    with pytest.raises(ValueError, match="PAPER_ELECTRONIC"):
        pb.electronic_g(mol, isos)
    monkeypatch.setenv("PAPER_ELECTRONIC", "1")
    assert set(pb.electronic_g(mol, isos)) == {i["name"] for i in isos}
    with pytest.raises(SystemExit, match="no g tensor for T2-16O"):
        pb.electronic_g(mol, isos + [dict(isos[0], name="T2-16O")])
    a, b = (_row(k, "hf", "hybrid", {"hybrid": 1.0}) for k in ("water", "ozone"))
    a.update(exact_step=True, electronic_term=True)
    b.update(exact_step=True)                                          # as the runs before the option
    _write(tmp_path, [a, b])
    with pytest.raises(SystemExit, match="PAPER_ELECTRONIC"):
        pb.load_results(tmp_path)


def test_every_scored_molecule_has_a_g_tensor(monkeypatch):
    monkeypatch.setenv("PAPER_ELECTRONIC", "1")
    pool = pb.molecule_pool(pb._setup("hf")[2])
    for key in [k for g in pb.GROUPS.values() for k in g]:
        mol = pool[key]
        g = pb.electronic_g(mol, pb.isotopologue_inputs(mol))
        assert all(abs(v) < 10 for row in g.values() for v in row.values()), key


def test_only_the_full_arms_leave_a_side_file(water_runs):
    out, runs = water_runs
    assert sorted(p.name for p in out.glob("*.npz")) == ["hf_water_hybrid_inputs.npz", "hf_water_hybrid_mp2_inputs.npz"]
    assert [a for a, r in runs.items() if "fit_inputs" in r] == [a for a in runs if a in ("hybrid", "hybrid_mp2")]


def test_table_on_the_water_runs(water_runs, tmp_path):
    out, _ = water_runs
    for p in out.glob("hf_water_*.json"):
        d = json.loads(p.read_text())
        d["provenance"]["dirty"] = d["provenance_end"]["dirty"] = False   # the test tree may be dirty
        (tmp_path / p.name).write_text(json.dumps(d))
    txt = pb.table(tmp_path)
    assert "| calibration | 1 |" in txt and "Left out" not in txt
    assert "| calibration | hybrid | 1 |" in txt and "CPU seconds" in txt


# ---- thin data (D-494) -------------------------------------------------------

def _iso(name, *masses):
    return {"name": name, "masses": list(masses)}


def test_data_subsets_are_what_a_lab_has_without_enriched_samples():
    elems = ["C", "O", "H", "H"]
    isos = [_iso("13C", 13.003, 15.995, 1.008, 1.008), _iso("parent", 12.0, 15.995, 1.008, 1.008),
            _iso("D", 12.0, 15.995, 2.014, 1.008), _iso("18O", 12.0, 17.999, 1.008, 1.008),
            _iso("13C18O", 13.003, 17.999, 1.008, 1.008), _iso("13CD", 13.003, 15.995, 2.014, 1.008)]
    names = lambda which: [i["name"] for i in pb.data_subset(elems, isos, which)]  # noqa: E731
    assert names("full") == [i["name"] for i in isos]
    assert names("natural") == ["13C", "parent", "18O"]
    assert names("parent") == ["parent"]
    for bad in (isos[2:], isos + isos[1:2]):            # no parent; the parent twice
        with pytest.raises(ValueError, match="needs the parent"):
            pb.data_subset(elems, bad, "natural")
    with pytest.raises(ValueError, match="must be one of"):
        pb.data_subset(elems, isos, "some")


def test_every_held_out_molecule_has_both_subsets_but_benzene():
    from dev.validation_references import VALIDATION_SET
    pool = {m.key: m for m in VALIDATION_SET}
    for key in pb.HELD_OUT:
        m = pool[key]
        isos = pb.isotopologue_inputs(m)
        if key == "benzene":
            with pytest.raises(ValueError, match="needs the parent"):
                pb.data_subset(m.elems, isos, "parent")
            continue
        assert len(pb.data_subset(m.elems, isos, "parent")) == 1
        n = len(pb.data_subset(m.elems, isos, "natural"))
        assert 3 <= n <= 7 and (n < len(isos) or key == "sulfur_dioxide"), key


def _thin(key, data, scale):
    """One molecule's two arms on one data set; bonds C-O (heavy) and C-H."""
    def leg(v, **kw):
        return dict({"bond_rms_ma": v, "angle_rms_deg": 0.1, "bond_err_ma": {"C-O": v, "C-H": -2 * v}}, **kw)
    out = []
    for arm, legs in (("hybrid", {"theory_offsets": 5.0, "me": 4.0, "me_w": 3.0, "hybrid": 1.0}),
                      ("hybrid_mp2", {"targets_mp2": 6.0, "me_mp2": 4.0, "me_w_mp2": 1.0, "hybrid_mp2": 2.0})):
        r = _row(key, "hf", arm, {}, data=data, xh_bonds=["C-H"], quantum_cache=True)
        r.update({k: leg(v * scale) for k, v in legs.items()})
        # every bond at z = scale / 2; ketene's two C-H bonds are one distinct bond and furan has only C-O
        r[arm]["per_bond"] = [{"bond": b, "pair": [0, i + 1], "err_ma": -scale, "sd_ma": 2.0}
                               for i, b in enumerate(["C-O"] if key == "furan" else ["C-O", "C-H", "C-H"])]
        out.append(r)
    return out


def _thin_write(d, rows):
    for r in rows:
        (d / f"{r['level']}_{r['key']}_{r['arm']}_{r.get('data', 'full')}.json").write_text(json.dumps(r))


def test_partial_table_compares_the_same_molecules_in_every_set(tmp_path):
    th = []
    for key in ("furan", "ketene", "oxazole"):
        r = _row(key, "hf", "theory", {})
        r["theory"] = {"bond_rms_ma": 9.0, "angle_rms_deg": 0.1, "bond_err_ma": {"C-O": 9.0, "C-H": 3.0}}
        th.append(r)
    rows = th + [x for k, s in (("furan", 1.0), ("ketene", 3.0)) for d, f in (("natural", 1.0), ("parent", 2.0))
                 for x in _thin(k, d, s * f)] + _thin("oxazole", "natural", 100.0)     # parent runs missing
    _thin_write(tmp_path, rows)
    txt = pb.partial_table(tmp_path)
    heavy = txt[txt.index("bonds between heavy atoms"):txt.index("bonds to H")].splitlines()
    cells = lambda lines, name: [float(c) for c in next(ln for ln in lines if ln.startswith(f"| {name} |"))  # noqa: E731
                                 .strip("|").split("|")[1:]]
    assert cells(heavy, "natural") == pytest.approx([2, 9.0, 10.0, 8.0, 6.0, 2.0, 12.0, 8.0, 2.0, 4.0])
    assert cells(heavy, "parent") == pytest.approx([2, 9.0, 20.0, 16.0, 12.0, 4.0, 24.0, 16.0, 4.0, 8.0])
    xh = txt[txt.index("bonds to H"):].splitlines()
    assert cells(xh, "natural")[5] == pytest.approx(4.0)
    assert "| natural | offsets | ME, hybrid's data term | 2 | 2 | -4.000 | 2.000 |" in txt
    assert "| natural | offsets | theory+offsets | 2 | 2 | -8.000 | 4.000 |" in txt
    assert "| natural | MP2 | ME, hybrid's data term | 2 | 0 | +2.000 | 1.000 |" in txt
    assert "| parent | MP2 | MP2 targets | 2 | 2 | -16.000 | 8.000 |" in txt
    assert "| natural | offsets | 3 | 1.26 |" in txt                          # rms of 0.5, 1.5, 1.5: over bonds, not molecules
    left = txt[txt.index("Left out at hf"):]
    assert "- oxazole: parent: theory_offsets (not run)" in left and "- furan:" not in left
    assert " s wall" not in txt and "CPU" not in txt


def test_partial_table_says_how_many_bonds_have_widths(tmp_path):
    rows = [x for k in ("furan", "ketene") for x in _thin(k, "parent", 1.0)]
    for r in rows:
        if r["key"] == "ketene":
            for b in r[r["arm"]]["per_bond"]:
                b["sd_ma"] = None
    th = [_row(k, "hf", "theory", {}, theory=dict(bond_rms_ma=9.0, bond_err_ma={"C-O": 9.0, "C-H": 3.0}))
          for k in ("furan", "ketene")]
    _thin_write(tmp_path, rows + th + [_row("water", "hf", "theory", {"theory": 1.0})])
    txt = pb.partial_table(tmp_path)
    assert "| parent | offsets | 1 | 0.50 |" in txt and "Not counted (not held out): water." in txt
    _thin_write(tmp_path, [_row("furan", "hf", "hybrid_bowl", {"hybrid_bowl": 1.0})])
    with pytest.raises(SystemExit, match="ablation runs"):
        pb.partial_table(tmp_path)


@pytest.mark.parametrize("thin", [dict(data="natural"), dict(quantum_cache=True)])
def test_the_full_tables_refuse_thin_or_cached_runs(tmp_path, thin):
    good, bad = tmp_path / "good", tmp_path / "bad"
    for d in (good, bad):
        d.mkdir()
        rows = _full("furan", 6.0)
        for r in rows:
            r[r["arm"]]["coords"] = [[0.0, 0.0, 0.0]]
        _write(d, rows)
    pb.table(good), pb.ablation_table(good, good)
    _thin_write(bad, [_row("furan", "hf", "hybrid", {"hybrid": 50.0}, **thin)])
    for f in (lambda: pb.table(bad), lambda: pb.ablation_table(bad, good), lambda: pb.ablation_table(good, bad)):
        with pytest.raises(SystemExit, match="partial"):
            f()


def test_only_the_fits_take_a_data_set(tmp_path):
    with pytest.raises(ValueError, match="does not take a data set"):
        pb.run("water", "hf", "theory", tmp_path, "parent")


@pytest.mark.parametrize("data,cache,suffix", [("full", False, ""), ("full", True, "_full"),
                                               ("natural", True, "_natural"), ("parent", False, "_parent")])
@pytest.mark.parametrize("arm", ["hybrid", "hybrid_mp2"])
def test_run_fits_and_files_the_data_set_it_was_asked_for(tmp_path, monkeypatch, arm, data, cache, suffix):
    """run() with the quantum work and the fits stubbed: what reaches the
    hybrid, what the record says, and the file it lands in."""
    from dev.validation_references import VALIDATION_SET
    mol = next(m for m in VALIDATION_SET if m.key == "formaldehyde")
    x = np.asarray(mol.geometry, dtype=float)
    seen = {}

    def fake_hybrid(m, method, basis, start, isos, mp2, run_dir, surface="real", cache_dir=None, g=None):
        seen.update(isos=isos, mp2=mp2, cache_dir=cache_dir, run_dir=run_dir, g=g)
        bonds = [{"pair": list(p), "target_ang": 1.25} for ps in mol.bonds.values() for p in ps]
        return {"res": {"best": {}, "bond_offsets": {"applied": True, "bonds": bonds}}, "coords": x, "searches": [],
                "log": "", "starts": [], "best_opt": None, "preset": "BALANCED"}
    monkeypatch.setattr(pb, "run_hybrid", fake_hybrid)
    monkeypatch.setattr(pb, "theory_minimum", lambda *a, **k: x)
    monkeypatch.delenv("PAPER_CACHE_DIR", raising=False)
    if cache:
        monkeypatch.setenv("PAPER_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PAPER_ELECTRONIC", "1" if cache else "")       # each setting once per arm and more
    pb.run("formaldehyde", "hf", arm, tmp_path / "out", data)
    names = [i["name"] for i in seen["isos"]]
    assert (seen["g"] and list(seen["g"])) == (names if cache else None)
    want = {"full": 6, "natural": 4, "parent": 1}[data]
    assert len(names) == want and names[0] == "H2C16O parent"
    assert not (data == "natural" and any("D" in n for n in names))
    assert seen["mp2"] == (arm == "hybrid_mp2")
    assert seen["cache_dir"] == (str(tmp_path / "cache") if cache else None)
    files = sorted(p.name for p in (tmp_path / "out").glob("*.json"))
    assert files == [f"hf_formaldehyde_{arm}{suffix}.json"]
    r = json.loads((tmp_path / "out" / files[0]).read_text())
    assert (r["data"], r["data_species"], r["quantum_cache"]) == (data, names, cache)
    assert r["xh_bonds"] == [n for n, ps in mol.bonds.items() if "H" in (mol.elems[ps[0][0]], mol.elems[ps[0][1]])]
    assert len(r["xh_bonds"]) == 1
    leg = r["targets_mp2" if arm == "hybrid_mp2" else "theory_offsets"]
    ref = mol.internal_coordinates(pb.reference_coords(mol))
    assert leg["bond_err_ma"] == pytest.approx({n: 1e3 * (1.25 - ref[n]) for n in mol.bonds})
