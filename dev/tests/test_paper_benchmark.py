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


def test_ccsdt_gradient_matches_finite_difference():
    # A small basis keeps it quick; the class is the same at cc-pVTZ.
    g = pcl.CCSDTGradients(["H", "F"], basis="sto-3g")
    x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.95]])
    r = g.run_gradient(x)
    h = 1e-4
    xp, xm = x.copy(), x.copy()
    xp[1, 2] += h
    xm[1, 2] -= h
    fd = (g.run_gradient(xp).energy - g.run_gradient(xm).energy) / (2 * h) * 0.529177210903   # Ha/bohr
    assert r.gradient_bohr[5] == pytest.approx(fd, rel=1e-4, abs=1e-6)
    assert g.calls == 3


@pytest.fixture(scope="module")
def water_runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("paper")
    import os
    os.environ["PAPER_RUN_ROOT"] = str(out)
    return out, {arm: pb.run("water", "hf", arm, out) for arm in pb.ARMS}


def test_water_end_to_end(water_runs):
    out, runs = water_runs
    th = runs["theory"]["theory"]
    hy, mp = runs["hybrid"], runs["hybrid_mp2"]
    # The three arms start from the same minimum.
    assert hy["theory_seconds"]["wall"] > 0 and mp["fit_seconds"]["cpu"] > 0
    # Theory alone at HF/6-31G is far off; every fitted leg is much closer.
    assert th["bond_rms_ma"] > 5.0
    for leg in (hy["hybrid"], hy["me"], hy["me_raw"], mp["hybrid_mp2"], mp["me_mp2"]):
        assert leg["bond_rms_ma"] < 2.0
    # The ME legs fit the constants the hybrid fitted: water's two species, three each.
    assert hy["me_n_constants"] == 6 == mp["me_n_constants"]
    assert hy["tilt"]["applied"] and hy["tilt"]["untargeted_bonds"] == []
    assert mp["theory_mp2"]["bond_rms_ma"] < 3.0 and mp["mp2_searches"] >= 1
    for r in runs.values():
        assert r["provenance"]["commit"] and r["provenance"]["pyscf"]
        assert r["total_seconds"]["cpu"] > 0
    assert (out / "hf_water_hybrid.json").exists()


def test_table_reads_the_runs_and_refuses_two_commits(water_runs):
    out, _ = water_runs
    txt = pb.table(out)
    assert "| pool_nine | 1 |" in txt
    p = out / "hf_water_theory.json"
    d = json.loads(p.read_text())
    d["provenance"]["commit"] = "another"
    (out / "hf_water_theory_copy.json").write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="more than one commit"):
        pb.table(out)
    (out / "hf_water_theory_copy.json").unlink()
