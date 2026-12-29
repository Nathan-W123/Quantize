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
    path = _ROOT / ".github" / "backend" / "spectral" / "data" / "bond_offsets_by_level.json"
    levels = json.loads(path.read_text())["levels"]
    known = set(pb.molecule_pool(AUB))
    for lv in ("hf/6-31g", "b3lyp/6-31g(d)"):
        in_pool = set(levels[lv]["pool"]) & known
        assert in_pool == set(pb.GROUPS["calibration"]), lv
        assert not in_pool & set(pb.HELD_OUT), lv
    assert set(sum(pb.GROUPS.values(), [])) == known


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
                                                           "ccsdt": {"bond_rms_ma": 1.0, "angle_rms_deg": 0.1},
                                                           "total_seconds": {"cpu": 30.0}}))
    txt = pb.table(tmp_path)
    row = next(ln for ln in txt.splitlines() if ln.startswith("| held_out_ten | 2 |") and "bond" not in ln)
    cells = [float(c) for c in row.strip("|").split("|")[2:]]
    assert cells[0] == pytest.approx(9.0) and cells[-1] == pytest.approx(0.9)   # mean, not max
    assert "| water | 1.000 |" in txt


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
    # Water is in the offsets pool: its offsets put the bonds on the reference.
    assert hy["theory_offsets"]["bond_rms_ma"] < 0.05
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
    assert hy["hybrid"]["rms_z"] is not None and hy["hybrid"]["rms_z"] > 0
    for r in runs.values():
        assert r["provenance"]["commit"] and r["provenance"]["pyscf"]
        assert r["provenance_end"]["commit"] == r["provenance"]["commit"]
        # Each phase's CPU is its own (not the process total), close to its wall time.
        assert r["theory_seconds"]["cpu"] <= 1.5 * r["theory_seconds"]["wall"] + 0.5
        assert r["total_seconds"]["cpu"] >= r["theory_seconds"]["cpu"]
    assert (out / "hf_water_hybrid.json").exists()
    # Each run works in its own directory.
    assert len(list((out / "work").iterdir())) == 2


def test_table_on_the_water_runs(water_runs, tmp_path):
    out, _ = water_runs
    for p in out.glob("hf_water_*.json"):
        d = json.loads(p.read_text())
        d["provenance"]["dirty"] = d["provenance_end"]["dirty"] = False   # the test tree may be dirty
        (tmp_path / p.name).write_text(json.dumps(d))
    txt = pb.table(tmp_path)
    assert "| calibration | 1 |" in txt and "Left out" not in txt
    assert "| calibration | hybrid | 1 |" in txt and "CPU seconds" in txt
