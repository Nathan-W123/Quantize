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


def _refit(run, **values):
    """What paper_controls.py fit leaves beside a run, with bond errors {"<fit> <weights>": value}; the hybrid's with Eq. (7) is the run's."""
    import paper_controls as pc
    fits = {"hybrid_quadratic": {"0.1%": {"bond_rms_ma": run[run["arm"]]["bond_rms_ma"]}}}
    for name, v in {"same_weights 0.1%": 4.0, **values}.items():
        fit, weights = name.split()
        fits.setdefault(fit, {})[weights] = {"bond_rms_ma": v}
    return {**{x: run[x] for x in ("level", "key", "arm")}, "data": run.get("data", "full"), "commit": run["provenance"]["commit"], "fits": fits,
            "free_baseline": {"same_weights": {}}, "scripts": pc.SCRIPTS,
            "checks": dict.fromkeys(("free_baseline_differs_ma", "free_own_weights_differs_ma", "covariance_differs", "same_rows"), 0.0)}


def _write_refits(d, refits):
    for c in refits:
        (d / f"{c['level']}_{c['key']}_{c['arm']}_{c['data']}_controls.json").write_text(json.dumps(c))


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
    with pytest.raises(SystemExit, match="20 of 20 runs have no refit"):         # Figure 3 shows the refits held in symmetry
        pf.main(["x", "all", str(out), str(dest)])
    _write_refits(out, [_refit(r) for r in rows if r["arm"] != "theory"])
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
    assert rows["shared-error weights", "parent alone"] == ["4", *say((8, 8), (5 * k, 10), (4 * k, 8), (3 * k, 6))]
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
    assert {k: n for k, n in pf.MOLECULE_NAME.items() if n != k.replace("_", " ")} == {"triazole_124": "1,2,4-triazole"}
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


@pytest.fixture
def figures(monkeypatch, tmp_path):
    """Keeps every figure that is saved, by name, after checking that nothing sticks out of the page."""
    kept, real = {}, pf._save

    def save(fig, dest, name):
        fig.canvas.draw()
        box, (w, h) = fig.get_tightbbox(fig.canvas.get_renderer()), fig.get_size_inches()
        assert box.x0 > -0.02 and box.y0 > -0.02 and box.x1 < w + 0.02 and box.y1 < h + 0.02, f"{name} is clipped"
        kept[name] = fig
        real(fig, tmp_path / "figures", name)
    monkeypatch.setattr(pf, "_save", save)
    return kept


def _points(ax, who):
    """The x and y of one entity's marks in a panel: by colour, marker and name."""
    colour, marker, label = pf.STYLE[who]
    label = "separate predicates, held in symmetry" if who == "me_w" else label
    (line,), same = [x for x in ax.lines if x.get_marker() == marker], [x for x in ax.lines if x.get_color() == colour]
    assert line in same and line.get_label() == label
    return list(line.get_xdata()), list(line.get_ydata())


#: a different bond error for every level, molecule, leg and data set, so that no two can be confused
_LEGS = ["theory_offsets", "me_w", "hybrid", "theory_mp2", "targets_mp2", "me_w_mp2", "hybrid_mp2",
         *(f"{arm} {fit}" for arm in ("hybrid", "hybrid_mp2") for fit in ("same_weights 0.1%", "same_weights shared", "hybrid_quadratic shared"))]


def _value(level, key, leg, data="full"):
    i = pb.HELD_OUT.index(key)
    return round(1 + (i * 7 % 19) / 4 + 0.007 * (_LEGS.index(leg) * (i % 3 + 1)) + 0.9 * ("hf", "b3lyp").index(level)
                 + 2.3 * pb.DATA_SETS.index(data), 4)


def _distinct(key, level, data=None):
    rows = _rows(key, level, 1.0, data=data)
    for r in rows:
        for leg in set(_LEGS) & set(r):
            r[leg]["bond_rms_ma"] = _value(level, key, leg, data or "full")
    return rows


def _distinct_refits(rows):
    return [_refit(r, **{leg.split(" ", 1)[1]: _value(r["level"], r["key"], leg, r.get("data", "full")) for leg in _LEGS if leg.startswith(r["arm"] + " ")})
            for r in rows if r["arm"] != "theory"]


def test_the_figure_of_each_molecule_shows_its_own_errors_in_one_order(tmp_path, figures):
    rows = [r for lv in ("hf", "b3lyp") for k in pb.HELD_OUT for r in _distinct(k, lv)]
    for r in rows:
        if r["key"] == "sulfur_dioxide" and r["arm"] == "hybrid":                # no class offset: no targets, so no predicates about them
            r["tilt"] = {"applied": False}
            del r["me_w"]
    out = _write(tmp_path / "out", rows)
    _write_refits(out, [c for c in _distinct_refits(rows) if (c["key"], c["arm"]) != ("sulfur_dioxide", "hybrid")])
    pf.main(["x", "errors", str(out), str(tmp_path)])
    axes = figures["fig_errors"].axes
    assert [ax.get_title(loc="left") for ax in axes] == [f"{w},\n{pf.LEVEL_NAME[lv]}" for w in ("class offsets", "MP2 targets") for lv in ("hf", "b3lyp")]
    names = [t.get_text() for t in axes[0].get_yticklabels()]
    order = [next(k for k, n in pf.MOLECULE_NAME.items() if n == name) for name in names]
    assert sorted(order) == sorted(pb.HELD_OUT) and order[-1] == "sulfur_dioxide"
    gain = [_value("hf", k, "hybrid") - _value("hf", k, "hybrid same_weights 0.1%") for k in order[:-1]]
    assert gain == sorted(gain) and axes[0].get_ylim()[0] > axes[0].get_ylim()[1]           # the first name is on top
    for ax, (arm, lv) in zip(axes, [(arm, lv) for arm in ("hybrid", "hybrid_mp2") for lv in ("hf", "b3lyp")]):
        there = order if arm == "hybrid_mp2" else order[:-1]
        for who, leg in (("me_w", f"{arm} same_weights 0.1%"), (arm, arm)):
            x, y = _points(ax, who)
            assert dict(zip([order[int(i)] for i in y], x)) == {k: _value(lv, k, leg) for k in there}
            assert max(x) <= ax.get_xlim()[1] and ax.get_xlim()[0] <= 0
        assert [(t.get_text(), t.get_position()[1]) for t in ax.texts] == ([] if arm == "hybrid_mp2" else [("left out", 18)])
    one = {round(ax.bbox.width / np.ptp(ax.get_xlim()), 3) for ax in axes}
    assert max(one) - min(one) < 0.02 * max(one)                                 # a milliangstrom is as long in every panel


def test_the_figure_against_the_data_set_takes_every_point_from_its_own_runs(tmp_path, figures, monkeypatch):
    keys = ["furan", "ketene", "formaldehyde", "benzene", "thiazole", "sulfur_dioxide"]
    monkeypatch.setattr(pb, "HELD_OUT", keys)
    full = [r for lv in ("hf", "b3lyp") for k in keys for r in _distinct(k, lv)]
    thin = [r for lv in ("hf", "b3lyp") for k in keys if k != "benzene" for d in ("natural", "parent") for r in _distinct(k, lv, d)]
    for r in full + thin:
        if r["key"] == "sulfur_dioxide" and r["arm"] == "hybrid" or (r["level"], r["key"], r["arm"], r.get("data")) == ("hf", "thiazole", "hybrid_mp2", "parent"):
            r["tilt"]["applied"] = False                                         # a fit that is not valid costs its molecule every point of the level
        if r.get("data"):
            r.pop("theory_mp2", None)                                            # as in a run that read its targets from the cache
    used = {"hf": ["furan", "ketene", "formaldehyde"], "b3lyp": ["furan", "ketene", "formaldehyde", "thiazole"]}
    last = [r for r in thin if (r["level"], r["key"], r["arm"], r.get("data")) == ("b3lyp", "ketene", "hybrid", "parent")]
    out, some = _write(tmp_path / "out", full), _write(tmp_path / "thin", [r for r in thin if r not in last])
    (tmp_path / "dest").mkdir()
    _write_refits(out, _distinct_refits(full))
    _write_refits(some, [c for c in _distinct_refits(thin) if c["key"] != "sulfur_dioxide" and (c["level"] != "b3lyp" or c["key"] != "ketene")])
    sparse = ["x", "sparse", str(out), str(some), str(tmp_path / "dest")]

    def check(level, name):
        axes, text = np.array(figures[f"fig_sparse_sets{name}"].axes).reshape(2, 2), (tmp_path / "dest" / f"sparse{name}.txt").read_text()
        assert f"{pf.LEVEL_NAME[level]}, mean bond RMS over the same {len(used[level])} molecules" in text
        assert len({ax.get_ylim() for ax in axes.flat}) == 1 and axes[0][0].get_ylim()[0] == 0                        # one scale
        for row, (words, arm) in enumerate((("class offsets", "hybrid"), ("MP2 targets", "hybrid_mp2"))):
            for col, (w, weights) in enumerate((("0.1%", "weights of Eq. (7)"), ("shared", "shared-error weights"))):
                ax, mean = axes[row][col], {}
                assert ax.get_title(loc="left") == f"{pf.LEVEL_NAME[level]}, {words}, {weights}"
                bare = ("targets_mp2", "theory_mp2") if row else ("theory_offsets", "theory_offsets")                   # sparse runs, full runs
                legs = {"theory": None, "me_w": f"{arm} same_weights {w}", arm: arm if w == "0.1%" else f"{arm} hybrid_quadratic shared"}
                for who, leg in legs.items():
                    mean[who] = [np.mean([_value(level, k, leg or bare[d == "full"], d) for k in used[level]]) for d in ("parent", "natural", "full")]
                dashed, = [x for x in ax.lines if x.get_label() == "targets alone, no fit"]
                assert list(dashed.get_ydata()) == pytest.approx(mean["theory"]) and dashed.is_dashed()
                for who in ("me_w", arm):
                    x, y = _points(ax, who)
                    line, = [q for q in ax.lines if q.get_color() == pf.STYLE[who][0] and q.get_marker() == "None"]
                    assert x == [0, 1, 2] and y == pytest.approx(mean[who]) and list(line.get_ydata()) == y
                for i, d in enumerate(("parent alone", "single substitution", "full set")):
                    assert f"| {words} | {weights} | {d} | " + " | ".join(f"{v[i]:.3f}" for v in mean.values()) + " | " in text
        for ax in axes[1]:
            assert [t.get_text().replace("\n", " ") for t in ax.get_xticklabels()] == ["parent alone", "single substitution", "full set"]
    pf.main(sparse)
    check("hf", "")
    with pytest.raises(SystemExit, match=r"B3LYP/6-31G\(d\): 1 of the 43 runs the figure needs have no result file yet"):
        pf.main([*sparse, "b3lyp"])
    _write(some, last)
    with pytest.raises(SystemExit, match="4 of 16 runs have no refit .b3lyp ketene hybrid parent, .*paper_controls.py fit"):   # never the fit as run in its place
        pf.main([*sparse, "b3lyp"])
    _write_refits(some, _distinct_refits([r for r in thin if r["key"] == "ketene"]))
    pf.main([*sparse, "b3lyp"])
    check("b3lyp", "_b3lyp")


def test_a_refit_is_used_only_beside_its_own_run(tmp_path, capsys):
    runs = [r for k in KEYS[:2] for r in _rows(k, "hf", 1.0) if r["arm"] == "hybrid"]
    good = [_refit(r, **{"same_weights 0.1%": 2.0 + i}) for i, r in enumerate(runs)]

    def read(change=None):
        d = _write(tmp_path / "out", runs)
        _write_refits(d, good[:1] + [{**good[1], **(change or {})}])
        return pf.refits(d, runs)
    got = read()
    assert [got["hf", k, "hybrid", "full"]["same_weights"]["0.1%"]["bond_rms_ma"] for k in KEYS[:2]] == [2.0, 3.0] and not capsys.readouterr().out
    other = {"hybrid_quadratic": {"0.1%": {"bond_rms_ma": 1.02}}}
    for change in ({"commit": "c1"}, {"fits": {**good[1]["fits"], **other}}):
        with pytest.raises(SystemExit, match=f"hf {KEYS[1]} hybrid full does not belong to the run"):
            read(change)
    with pytest.raises(SystemExit, match="another version of the scripts"):             # the checks of paper_controls.load
        read({"scripts": "old"})
    read({"free_baseline": None, "scripts": None})
    assert "1 of 2 refits are interim" in capsys.readouterr().out


def test_the_figure_against_the_data_set_refuses_two_commits(tmp_path):
    other = [r for k in KEYS for r in _rows(k, "hf", 1.0, data="parent")]
    for r in other:
        r.update(provenance={"commit": "c1", "dirty": False}, provenance_end={"commit": "c1", "dirty": False})
    full = _write(tmp_path / "out", [r for k in KEYS for r in _rows(k, "hf", 1.0)])
    with pytest.raises(SystemExit, match="2 commits"):
        pf.fig_sparse_sets(full, _write(tmp_path / "thin", other), tmp_path)


@pytest.fixture(scope="module")
def mols():
    import paper_controls as pc
    return {k: m for k, m in pc.molecules().items() if k in pb.HELD_OUT}


def test_the_drawn_bonds_are_those_of_the_reference_and_every_valence_is_right(mols):
    assert sorted(pf.STRUCTURES) == sorted(pb.HELD_OUT)
    radius, valence = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05}, {"H": 1, "C": 4, "N": 3, "O": 2, "S": 2}
    for k, m in mols.items():
        x, orders, charge = pb.reference_coords(m), pf.bond_orders(k), pf.CHARGES.get(k, {})
        n = len(m.elems)
        near = {(i, j) for i in range(n) for j in range(i + 1, n) if np.linalg.norm(x[i] - x[j]) < 1.25 * (radius[m.elems[i]] + radius[m.elems[j]])}
        assert {tuple(sorted(b)) for b in orders} == near and len(orders) == len(near), k
        assert len(orders) == len(pf.STRUCTURES[k][0].split()) and sum(charge.values()) == 0
        for i, e in enumerate(m.elems):
            want = 4 if (k, e) == ("sulfur_dioxide", "S") else valence[e] + charge.get(i, 0)
            assert sum(o for b, o in orders.items() if i in b) == want, (k, i, e)
        # where the two Kekule structures differ, the double bonds are the short ones
        for (i, j), o in orders.items() if k not in ("benzene", "pyridine", "pyrimidine") else ():
            for (p, q), o2 in orders.items():
                if o > o2 and {m.elems[i], m.elems[j]} == {m.elems[p], m.elems[q]}:
                    assert np.linalg.norm(x[i] - x[j]) < np.linalg.norm(x[p] - x[q]), (k, i, j, p, q)


def test_no_atom_of_a_drawing_hides_another_and_planar_molecules_keep_their_shape(mols):
    bent = []
    for k, m in mols.items():
        x, d = pb.reference_coords(m), pf.drawn(k, pb.reference_coords(m))
        xy, n = d[:, :2], len(x)
        real, flat = (np.array([[np.linalg.norm(a - b) for a in c] for b in c]) for c in (x, xy))
        assert (flat + 9 * np.eye(n)).min() > 0.5, k
        for i, j in pf.bond_orders(k):                                           # nor does it lie on a bond that is not its own
            for p in set(range(n)) - {i, j}:
                t = np.clip((xy[p] - xy[i]) @ (xy[j] - xy[i]) / flat[i, j] ** 2, 0, 1)
                assert np.linalg.norm(xy[p] - xy[i] - t * (xy[j] - xy[i])) > 0.5, (k, i, j, p)
        if np.abs(d[:, 2]).max() > 0.01:
            bent.append(k)
        else:
            assert flat == pytest.approx(real, abs=0.01), k
    assert sorted(bent) == ["aziridine", "cyclopropanone", "dimethyl_ether"]


def test_every_drawing_stands_over_its_own_name(mols, figures, tmp_path):
    pf.main(["x", "molecules", str(tmp_path)])
    ax, = figures["fig_molecules"].axes
    names = {n: k for k, n in pf.MOLECULE_NAME.items()}
    label = {names[t.get_text()]: np.array(t.get_position()) for t in ax.texts if t.get_text() in names}
    assert sorted(label) == sorted(pb.HELD_OUT) and ax.get_aspect() == 1                     # one scale: one pair of axes
    order = sorted(label, key=lambda k: (-round(label[k][1], 3), label[k][0]))
    assert order == list(pf.STRUCTURES) and order[10:12] == ["pyrimidine", "formaldehyde"]   # the rings, then the others, as in Sec. 3.6

    def owner(p):                                                                            # the next name below in its column
        return max((k for k in label if label[k][1] < p[1] and abs(label[k][0] - p[0]) < 2.55), key=lambda k: label[k][1])
    letters, lines = {k: [] for k in label}, dict.fromkeys(label, 0)
    for t in ax.texts:
        if t.get_text() not in names and t.get_text() not in ("+", "\N{MINUS SIGN}", "1 Å"):
            letters[owner(t.get_position())].append(t.get_text())
    bar = [x for x in ax.lines if x.get_ydata()[0] == x.get_ydata()[1] and np.ptp(x.get_xdata()) == pytest.approx(1.0) and x.get_xdata()[0] > 30]
    for x in set(ax.lines) - set(bar):
        lines[owner(x.get_xydata().mean(axis=0))] += 1
    assert len(bar) == 1
    for k, m in mols.items():
        assert sorted(letters[k]) == sorted([e for e in m.elems if e != "C"] + ["C"] * (k == "ketene")), k
        if k not in ("aziridine", "cyclopropanone", "dimethyl_ether"):
            assert lines[k] == sum(pf.bond_orders(k).values()), k                            # a double bond is two lines
