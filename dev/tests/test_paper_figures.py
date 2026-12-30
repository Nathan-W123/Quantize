"""The paper's figures, paired comparisons and per-molecule tables (scripts/paper_figures.py)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "scripts"))
import paper_benchmark as pb  # noqa: E402
import paper_figures as pf  # noqa: E402

KEYS = ["furan", "ketene", "formaldehyde", "thiazole", "benzene"]


def _leg(v, **kw):
    return dict({"bond_rms_ma": v, "angle_rms_deg": v / 10, "bond_err_ma": {"C-O": v, "C-H": -v}, "rms_z": 0.5}, **kw)


def _rows(key, level, scale, data=None):
    prov = {"provenance": {"commit": "c0", "dirty": False}, "provenance_end": {"commit": "c0", "dirty": False},
            "theory_seconds": {"cpu": 10.0}, "reference": "equilibrium_geometry"}
    per = [{"bond": "C-O", "pair": [0, 1], "err_ma": scale, "sd_ma": 2.0}, {"bond": "C-H", "pair": [0, 2], "err_ma": -scale, "sd_ma": 4.0},
           {"bond": "C-H", "pair": [0, 3], "err_ma": -scale, "sd_ma": 4.0}]
    legs = {"theory": {"theory": 20.0},
            "hybrid": {"theory_offsets": 8.0, "me_raw": 6.0, "me": 5.0, "me_w": 4.0, "hybrid": scale},
            "hybrid_mp2": {"theory_mp2": 7.0, "targets_mp2": 7.0, "me_mp2": 5.0, "me_w_mp2": 4.0, "hybrid_mp2": 2 * scale}}
    out = []
    for arm, ls in legs.items():
        r = {"key": key, "level": level, "arm": arm, **prov, "fit_seconds": {"cpu": 90.0}, "me_n_constants": 9,
             **{k: _leg(v) for k, v in ls.items()}}
        for k in {"theory_offsets", "targets_mp2"} & set(r):               # bond lengths only, as in a real result
            del r[k]["angle_rms_deg"]
        if arm == "hybrid_mp2":
            r["theory_mp2"]["seconds"] = {"cpu": 30.0}
        if arm != "theory":
            r["tilt"] = {"applied": True, "targets": "mp2" if arm == "hybrid_mp2" else None, "fallback_from": None}
            r[arm]["per_bond"] = per
            r["xh_bonds"] = ["C-H"]
            if data:
                r.update(data=data, quantum_cache=True)
        out.append(r)
    return out


def _write(d, rows):
    d.mkdir(exist_ok=True)
    for r in rows:
        (d / f"{r['level']}_{r['key']}_{r['arm']}_{r.get('data', 'full')}.json").write_text(json.dumps(r))
    return d


def test_paired_is_the_mean_difference_with_its_interval():
    a, b = np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.array([2.0, 3.5, 4.0, 4.5, 7.0])
    p = pf.paired(a, b)
    assert p["mean"] == pytest.approx(np.mean(a - b)) and p["better"] == 5 and p["n"] == 5
    assert p["low"] < p["mean"] < p["high"] < 0 and p["verdict"] == "more accurate"
    assert p["ratio"] == pytest.approx(np.exp(np.mean(np.log(a / b))))
    assert p["ratio_low"] < p["ratio"] < p["ratio_high"] < 1
    # the most influential one lies farthest from the mean; here it is not the largest difference
    q = pf.paired(np.array([1.0, 1.1, 0.9, 5.0]), np.array([6.0, 6.0, 6.0, 6.1]))
    assert q["influential"] == 3 and q["mean_without"] == pytest.approx(-5.0)
    back = pf.paired(b, a)
    assert back["verdict"] == "less accurate" and back["mean"] == pytest.approx(-p["mean"])
    assert back["better"] == 0
    # Same inputs, same interval: the resampling is seeded.
    assert pf.paired(a, b) == p


def test_paired_interval_matches_the_textbook_one_on_many_molecules():
    d = np.random.default_rng(3).normal(0.4, 1.0, 400)
    p = pf.paired(5 + d, np.full(400, 5.0))
    half = 1.966 * d.std(ddof=1) / 20
    assert p["low"] == pytest.approx(d.mean() - half, abs=0.02)
    assert p["high"] == pytest.approx(d.mean() + half, abs=0.02)


def test_the_interval_is_never_narrower_than_the_t_interval():
    from scipy.stats import t
    g = np.random.default_rng(7)
    for d in (g.normal(0, 1, 6), g.exponential(1, 12), -g.exponential(1, 12)):
        low, high = pf.interval(d)
        half = t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        assert low <= d.mean() - half + 1e-12 and high >= d.mean() + half - 1e-12


def test_a_result_that_crosses_zero_or_rests_on_one_molecule_says_so():
    assert pf.verdict(-0.1, 0.1) == "not distinguishable"
    assert pf.verdict(-0.1, 0.0) == "not distinguishable" and pf.verdict(0.0, 0.1) == "not distinguishable"
    # One molecule carries the whole gain.
    a, b = np.array([1.0, 1.1, 0.9, 1.0, 1.05, 1.0]), np.array([1.05, 1.0, 1.0, 0.9, 1.0, 30.0])
    p = pf.paired(a, b)
    assert p["influential"] == 5 and p["mean"] < -4 and abs(p["mean_without"]) < 0.1
    assert p["verdict_without"] == "not distinguishable"
    assert pf.paired([1.0, 2.0], [2.0, 3.0])["verdict"] == "too few molecules"


def test_paired_table_compares_each_arm_with_its_own_baselines(tmp_path):
    d = _write(tmp_path / "out", [r for i, k in enumerate(KEYS) for r in _rows(k, "hf", 1.0 + 0.1 * i)]
               + _rows("water", "hf", 100.0))          # a calibration molecule: never counted
    text = pf.paired_table(d)
    rows = [ln for ln in text.splitlines() if ln.startswith("| HF")]
    assert len(rows) == len(pf.PAIRS) and "B3LYP" not in text
    main = next(r for r in rows if "same data weights" in r and "class offsets" in r)
    assert "| 5 | 5 | -2.800 |" in main and "accurate" not in text           # mean(1.0..1.4) - 4
    mp2 = next(r for r in rows if "same data weights" in r and "MP2 targets" in r)
    assert "| 5 | 5 | -1.600 |" in mp2                                       # mean(2.0..2.8) - 4
    alone = next(r for r in rows if "MP2 minimum alone" in r)
    assert "| -4.600 |" in alone


def test_a_molecule_missing_one_leg_is_not_compared(tmp_path):
    rows = [r for i, k in enumerate(KEYS) for r in _rows(k, "hf", 1.0 + 0.1 * i)]
    for r in rows:
        if r["key"] == "benzene" and r["arm"] == "hybrid":
            r["tilt"]["applied"] = False
    text = pf.paired_table(_write(tmp_path / "out", rows))
    assert "| 4 | 4 | -2.850 |" in text


def test_all_writes_every_figure_and_table(tmp_path):
    rows = [r for lv in ("hf", "b3lyp") for i, k in enumerate(KEYS) for r in _rows(k, lv, 1.0 + 0.1 * i)]
    rows += _rows("water", "hf", 0.5)
    for r in rows:
        if r["arm"] == "hybrid_mp2":                                         # other widths than the class offsets' run
            r["hybrid_mp2"]["per_bond"] = [{**b, "sd_ma": 2 * b["sd_ma"]} for b in r["hybrid_mp2"]["per_bond"]]
    out, dest = _write(tmp_path / "out", rows), tmp_path / "dest"
    (out / "ccsdt_ketene.json").write_text(json.dumps(
        {"key": "ketene", "provenance": {"commit": "c0", "dirty": False}, "total_seconds": {"cpu": 5000.0},
         "provenance_end": {"commit": "c0", "dirty": False}, "ccsdt": dict(_leg(1.5), converged=True)}))
    pf.main(["x", "all", str(out), str(dest)])
    for name in ("fig_errors", "fig_cost", "fig_widths"):
        assert (dest / f"{name}.pdf").stat().st_size > 2000 and (dest / f"{name}.png").stat().st_size > 5000
    mol = list(csv.DictReader(open(dest / "si_molecules.csv")))
    assert len(mol) == 11 and {r["molecule"] for r in mol} == {*KEYS, "water"}
    furan = next(r for r in mol if r["molecule"] == "furan" and r["level"] == "HF/6-31G")
    assert furan["hybrid: bond RMS (mA)"] == "1.000" and furan["counted"] == "yes" and furan["group"] == "held_out_ten"
    bonds = [r for r in csv.DictReader(open(dest / "si_bonds.csv")) if r["molecule"] == "ketene"]
    assert {(r["level"], r["bond"]) for r in bonds} == {(lv, b) for lv in pf.LEVEL_NAME.values() for b in ("C-O", "C-H")}
    ch = next(r for r in bonds if r["bond"] == "C-H")
    assert ch["hybrid: error (mA)"] == "-1.100" and ch["hybrid width (mA)"] == "4.000" and ch["hybrid (MP2) width (mA)"] == "8.000"
    assert "carry no verdict" in (dest / "paired.txt").read_text()


def test_the_cost_figure_draws_separate_predicates_only_with_every_hessian_timed(tmp_path, monkeypatch):
    rows = [r for k in KEYS for r in _rows(k, "hf", 1.0)]
    for r in rows:
        r["me_seconds"] = {"me_w": {"cpu": 1.0}}
    by, ok, drawn = {(r["level"], r["key"], r["arm"]): r for r in rows}, {"hf": KEYS, "b3lyp": []}, []
    real = pf._mark
    monkeypatch.setattr(pf, "_mark", lambda ax, x, y, who, **kw: (drawn.append((who, list(x), list(y))), real(ax, x, y, who, **kw)))
    for k in KEYS[1:]:
        np.savez(tmp_path / f"hf_{k}_theory_hessian.npz", coords=np.eye(3), cpu_seconds=2.0)
    pf.fig_cost(by, ok, tmp_path, hessian_dir=tmp_path)
    assert "me_w" not in {w for w, _, _ in drawn}
    np.savez(tmp_path / f"hf_{KEYS[0]}_theory_hessian.npz", coords=np.eye(3), cpu_seconds=4.0)
    pf.fig_cost(by, ok, tmp_path, hessian_dir=tmp_path)
    (_, x, y), = [d for d in drawn if d[0] == "me_w"]
    assert x == pytest.approx([10 + 7 * 4 + 1] + [10 + 7 * 2 + 1] * 4) and y == [4.0] * 5
    # from nothing to the answer: the theory minimum (10) in every cost, MP2's own search (30) in its hollow mark
    cost = {(w, y[0]): x[0] for w, x, y in drawn}
    assert cost["theory", 20.0] == 10 and cost["hybrid", 1.0] == cost["hybrid_mp2", 2.0] == 100 and cost["hybrid", 8.0] == 10 and cost["hybrid_mp2", 7.0] == 40


def test_the_cost_of_every_fit_of_the_constants_includes_the_electronic_term(tmp_path, monkeypatch):
    """The g tensors' own time, and for HF runs the B3LYP minimum they need."""
    rows = [r for lv, t in (("hf", 10.0), ("b3lyp", 25.0)) for k in KEYS for r in _rows(k, lv, 1.0)]
    for r in rows:
        r.update(electronic_term=True, me_seconds={"me_w": {"cpu": 1.0}}, theory_seconds={"cpu": 10.0 if r["level"] == "hf" else 25.0})
    by, ok, drawn = {(r["level"], r["key"], r["arm"]): r for r in rows}, {"hf": KEYS, "b3lyp": KEYS}, []
    root = tmp_path / "root"
    (root / "docs" / "paper").mkdir(parents=True)
    table = root / "docs" / "paper" / "electronic_g.json"
    monkeypatch.setattr(pb, "ROOT", root)
    monkeypatch.setattr(pf, "_mark", lambda ax, x, y, who, **kw: drawn.append((who, list(x), list(y))) or ax.plot([1], [1], label=who))
    for lv in ("hf", "b3lyp"):
        for k in KEYS:
            np.savez(tmp_path / f"{lv}_{k}_theory_hessian.npz", coords=np.eye(3), cpu_seconds=2.0)
    table.write_text(json.dumps({"_seconds": {k: 3.0 for k in KEYS[1:]}}))
    with pytest.raises(SystemExit, match=f"no time of the electronic term for {KEYS[0]}:"):
        pf.fig_cost(by, ok, tmp_path, hessian_dir=tmp_path)
    table.write_text(json.dumps({"_seconds": {k: 3.0 for k in KEYS}}))
    drawn.clear()
    pf.fig_cost(by, ok, tmp_path, hessian_dir=tmp_path)
    got = [{(w, y[0]): x[0] for w, x, y in part} for part in (drawn[:len(drawn) // 2], drawn[len(drawn) // 2:])]
    for cost, theory, extra in zip(got, (10, 25), (3 + 25, 3)):
        assert cost["theory", 20.0] == cost["hybrid", 8.0] == theory and cost["hybrid_mp2", 7.0] == theory + 30
        assert cost["hybrid", 1.0] == cost["hybrid_mp2", 2.0] == theory + extra + 90 and cost["me_w", 4.0] == theory + extra + 7 * 2 + 1


def test_widths_plot_counts_each_kind_of_bond_once(tmp_path):
    by = {(r["level"], r["key"], r["arm"]): r for r in _rows("furan", "hf", 1.0)}
    assert pf.bond_z(by, ["furan"], "hf") == pytest.approx([0.25, 0.5])       # C-H 1/4 (two equal bonds), C-O 1/2


def test_the_comparison_on_reduced_data(tmp_path):
    rows = [r for d, s in (("natural", 1.0), ("parent", 3.0)) for i, k in enumerate(KEYS)
            for r in _rows(k, "hf", s + 0.1 * i, data=d)]
    d, dest = _write(tmp_path / "partial", rows), tmp_path / "dest"
    dest.mkdir()
    pf.main(["x", "partial", str(d), str(dest)])
    text = (dest / "paired_scarce.txt").read_text()
    assert "| HF/6-31G | natural | offsets | ME, hybrid's data term | 5 | 5 | -2.800 |" in text
    assert "| HF/6-31G | parent | offsets | ME, hybrid's data term | 5 | 5 | -0.800 |" in text


def _controls(run, shared):
    leg = lambda v: {"bond_err_ma": {"C-O": v, "C-H": -2 * v}}  # noqa: E731
    return {"commit": run["provenance"]["commit"], "fits": {n: {"0.1%": leg(v + 10), "shared": leg(v)} for n, v in shared.items()}}


def test_scarce_figure_takes_each_number_from_the_right_fit(tmp_path, monkeypatch):
    """Full data from one folder and reduced data from the other; one set of molecules; the runs' own
    numbers under Eq. (7), the refits' under the shared-error weights."""
    import paper_controls as pc
    full, thin, dest = tmp_path / "full", tmp_path / "thin", tmp_path / "dest"
    fit = {"same_weights": 3.0, "class_widths": 2.0, "hybrid_quadratic": 1.0}

    def load(d):
        out = {}
        for data in ("full",) if d == full else ("full", "natural", "parent"):
            for k in KEYS:
                r = next(x for x in _rows(k, "hf", 6.0) if x["arm"] == "hybrid")
                bump = {"full": 0.0 if d == full else 99.0, "natural": 1.0, "parent": 2.0}[data]      # a full run in the thin folder is not used
                out["hf", k, "hybrid", data] = (_controls(r, {n: v + bump for n, v in fit.items()}), r)
        return out
    use = {full: {("hf", "full"): KEYS}, thin: {("hf", "full"): KEYS[:2], ("hf", "natural"): KEYS[:4], ("hf", "parent"): KEYS[:4]}}
    monkeypatch.setattr(pc, "load", load)
    monkeypatch.setattr(pc, "compared", use.get)
    dest.mkdir()
    pf.main(["x", "scarce", str(full), str(thin), str(dest)])
    rows = {tuple(c.strip() for c in line.split("|")[2:4]): [c.strip() for c in line.split("|")[4:9]]
            for line in (dest / "scarce.txt").read_text().splitlines() if line.startswith("| HF")}
    k = np.sqrt(2.5)                                    # errors v and -2v
    say = lambda *v: [f"{a:.3f} ({b:.3f})" for a, b in v]  # noqa: E731
    assert rows["shared-error weights", "full set"] == ["4", *say((8, 8), (3 * k, 6), (2 * k, 4), (k, 2))]
    assert rows["shared-error weights", "parent only"] == ["4", *say((8, 8), (5 * k, 10), (4 * k, 8), (3 * k, 6))]
    assert rows["weights of Eq. (7)", "single substitution"] == ["4", *say((8, 8), (4, 4), (13 * k, 26), (6, 6))]
    assert (dest / "fig_scarce.pdf").stat().st_size > 2000


def test_scarce_figure_refuses_runs_of_two_commits(tmp_path, monkeypatch):
    import paper_controls as pc
    monkeypatch.setattr(pc, "load", lambda d: {("hf", "furan", "hybrid", d.name): ({"commit": d.name}, {})})
    monkeypatch.setattr(pc, "compared", lambda d: {})
    with pytest.raises(SystemExit, match="2 commits"):
        pf.scarce(Path("full"), Path("natural"), tmp_path)


def test_every_held_out_molecule_has_a_name_and_one_style_each():
    assert set(pf.MOLECULE_NAME) == set(pb.HELD_OUT)
    assert len({c for c, _, _ in pf.STYLE.values()}) == len({m for _, m, _ in pf.STYLE.values()}) == len(pf.STYLE)


def test_the_drawing_of_the_method_shows_what_the_equations_give(tmp_path):
    import numpy as np
    got = pf.fig_method(tmp_path)
    assert (tmp_path / "fig_method.pdf").stat().st_size > 1000
    assert got["minimum"] == pytest.approx(got["target"], abs=2e-3)         # the linear term puts the minimum there
    for x in got["answers"].values():                                       # both answers agree with the constants
        assert got["normal"] @ x == pytest.approx(got["offset"], abs=0.12)
    a, b = got["answers"]["me_w"], got["answers"]["hybrid"]
    assert np.linalg.norm(a - b) > 0.3                                      # and still differ
