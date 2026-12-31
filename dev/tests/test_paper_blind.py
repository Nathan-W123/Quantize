"""The blind test's table (scripts/paper_blind.py) on made-up runs."""
import json
import sys
import zlib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(_ROOT / ".github"), str(_ROOT), str(_ROOT / "scripts"), str(Path(__file__).resolve().parent)) if p not in sys.path]

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import paper_benchmark as pb  # noqa: E402
import paper_blind as bl  # noqa: E402
import paper_controls as pc  # noqa: E402
from test_paper_controls import _controls  # noqa: E402
from test_paper_figures import _rows, _write  # noqa: E402

KEYS = bl.blind_keys()


def _folder(d, keys=KEYS, change=lambda r: None):
    """Hybrid 1.0, 1.1, ... (its refit 1.5); every refit of the predicates 3.0; theory 20; class offsets alone 8."""
    rows = [r for i, k in enumerate(keys) for r in _rows(k, "hf", 1.0 + i / 10)]
    for r in rows:
        change(r)
    _write(d, rows)
    for r in rows:
        if r["arm"] != "theory":
            (d / f"hf_{r['key']}_{r['arm']}_controls.json").write_text(json.dumps(_controls(r, 3.0)))
    return d


def _cells(text, method):
    line = next(x for x in text.splitlines() if x.startswith(f"| {method} |"))
    return [c.strip() for c in line.strip("|").split("|")][1:]


def test_the_table_gives_means_differences_and_no_verdict(tmp_path):
    text = bl.table(_folder(tmp_path))
    # six molecules: 1.0 to 1.5, mean 1.25; without the second and the fifth, the two coarse references: 1.0, 1.2, 1.3, 1.5
    assert _cells(text, "hybrid; class offsets, Eq. (7)") == ["6", "1.25", "0.12", "", "4", "1.25", "0.12", ""]            # bonds, angles
    got = _cells(text, "separate predicates, in symmetry; class offsets, Eq. (7)")
    assert got[:3] == ["6", "3.00", "0.30"] and got[3].startswith("-1.75 (") and got[4:7] == ["4", "3.00", "0.30"]
    assert _cells(text, "separate predicates, as run; class offsets, Eq. (7)")[1] == "4.00"
    assert _cells(text, "hybrid; class offsets, shared-error weights")[1] == "1.50"          # the refit, not the run's answer
    assert _cells(text, "separate predicates, in symmetry; class offsets, shared-error weights")[3].startswith("-1.50 (")
    assert _cells(text, "hybrid; MP2, Eq. (7)")[1] == "2.50"
    assert _cells(text, "separate predicates, in symmetry; MP2, Eq. (7)")[3].startswith("-0.50 (")  # against the MP2 hybrid
    assert _cells(text, "theory minimum")[1:4] == ["20.00", "2.00", "-18.75 (-18.95 to -18.55)"]
    assert _cells(text, "bond lengths corrected by class offsets, no fit")[:3] == ["6", "8.00", "-"]           # it has no angles
    assert "accurate" not in text and "undecided" not in text and "## b3lyp: nothing to show" in text
    each = text[text.index("| each molecule"):]
    assert _cells(each, "hybrid; class offsets, Eq. (7)") == ["1.00", "1.10", "1.20", "1.30", "1.40", "1.50"]


def test_a_molecule_without_a_valid_fit_is_named_and_in_no_mean(tmp_path):
    def change(r):
        if (r["key"], r["arm"]) == ("pyruvic_acid", "hybrid_mp2"):
            r["tilt"]["fallback_from"] = {"reason": "the search failed"}
    text = bl.table(_folder(tmp_path, change=change))
    assert "No valid fit, so in no mean:\n- pyruvic_acid (MP2 targets: MP2 targets fell back to class offsets (the search failed))" in text
    assert _cells(text, "hybrid; class offsets, Eq. (7)")[:2] == ["5", "1.20"]
    assert _cells(text[text.index("| each molecule"):], "hybrid; MP2, Eq. (7)")[-1] == "-"


def test_a_molecule_that_never_ran_is_named_too(tmp_path):
    text = bl.table(_folder(tmp_path, KEYS[:-1]))
    assert "No valid fit, so in no mean:\n- pyruvic_acid (class offsets: not run; MP2 targets: not run)" in text
    # also at a level where there is nothing at all
    after = text[text.index("## b3lyp: nothing to show"):]
    assert all(f"- {k} (class offsets: not run; MP2 targets: not run)" in after for k in KEYS)


def test_targets_that_were_not_used_leave_no_valid_fit(tmp_path):
    def change(r):
        if (r["key"], r["arm"]) == ("cyclopentadiene", "hybrid"):
            r["tilt"].update(applied=False, reason="no bond has an offset")
    text = bl.table(_folder(tmp_path, change=change))
    assert "- cyclopentadiene (class offsets: tilt not applied (no bond has an offset))" in text
    assert _cells(text, "hybrid; class offsets, shared-error weights")[0] == "5"


def _value(place, name, weights):
    """A bond error of its own for every fit, so that a number read from the wrong one shows."""
    return 3.0 + zlib.crc32(f"{place} {name} {weights}".encode()) % 997 / 100


def _own_values(d):
    for p in d.glob("*_controls.json"):
        c = json.loads(p.read_text())
        for place in ("fits", "free_baseline"):
            for name, by_weights in c[place].items():
                for w, fit in by_weights.items():
                    fit.update(bond_rms_ma=_value(place, name, w), angle_rms_deg=_value(place, name, w) / 7)
        p.write_text(json.dumps(c))
    return d


def test_every_row_is_the_fit_its_words_name_against_the_hybrid_of_its_own_targets_and_weights(tmp_path):
    text = bl.table(_own_values(_folder(tmp_path)))
    runs = {("class offsets", "0.1%"): 1.25, ("MP2", "0.1%"): 2.5}            # the runs' own answers with Eq. (7); refits otherwise
    fits = {"separate predicates, in symmetry": ("fits", "same_weights"), "separate predicates, as run": ("free_baseline", "same_weights"),
            "matched diagonal prior": ("fits", "matched")}
    only = {"class offsets": {"separate predicates, one width per kind of bond, in symmetry": ("fits", "class_widths")},
            "MP2": {"separate predicates, MP2's angles too, in symmetry": ("fits", "same_weights_mp2_angles"),
                    "separate predicates, MP2's angles too, as run": ("free_baseline", "same_weights_mp2_angles")}}
    seen, near = 0, lambda v: pytest.approx(v, abs=0.0051)
    for targets, extra in only.items():
        for w, words in (("0.1%", "Eq. (7)"), ("shared", "shared-error weights")):
            hybrid = runs.get((targets, w), _value("fits", "hybrid_quadratic", w))
            rows = {f"{k}; {targets}, {words}": (_value(*v, w), hybrid) for k, v in {**fits, **extra}.items()}
            if targets == "class offsets":
                rows[f"the constants alone; {words}"] = _value("fits", "none", w), hybrid
                size = _value("fits", "hybrid_pool_size", w)                  # question 2(b) at the size of the errors: against each other
                rows[f"matched diagonal prior at the size of the errors; {targets}, {words}"] = _value("fits", "matched_pool_size", w), size
                got = _cells(text, f"hybrid at the size of the errors; {targets}, {words}")
                assert float(got[1]) == near(size) and float(got[2]) == near(size / 7) and got[3] == ""
                seen += 1
            got = _cells(text, f"hybrid; {targets}, {words}")
            assert float(got[1]) == near(hybrid) and got[3] == ""
            seen += 1
            for name, (v, h) in rows.items():
                got = _cells(text, name)
                assert (got[0], float(got[1]), float(got[2])) == ("6", near(v), near(v / 7)), name
                assert float(got[3].split()[0]) == near(h - v), name
                seen += 1
    for name, v, h in (("separate predicates, each constant weighted on its own; class offsets", _value("fits", "classic", "0.1%"), 1.25),
                       ("tight predicates on uncorrected MP2 values", _value("fits", "practised", "0.1%"), 2.5),
                       ("theory minimum", 20.0, 1.25), ("bond lengths corrected by class offsets, no fit", 8.0, 1.25), ("MP2/cc-pVTZ minimum", 7.0, 2.5)):
        got = _cells(text, name)
        assert float(got[1]) == near(v) and float(got[3].split()[0]) == near(h - v), name
        seen += 1
    assert seen == len(bl.METHODS) and len({m[0] for m in bl.METHODS}) == len(bl.METHODS)
    used = [round(_value(*m[2], m[3]), 2) for m in bl.METHODS if isinstance(m[2], tuple)]
    assert len(set(used)) == len(set((*m[2], m[3]) for m in bl.METHODS if isinstance(m[2], tuple)))                 # no two alike, or this shows nothing


def test_a_valid_run_without_its_refits_is_refused(tmp_path):
    """Not counted as a molecule without a valid fit."""
    d = _folder(tmp_path)
    (d / "hf_pyruvic_acid_hybrid_controls.json").rename(tmp_path / "gone.txt")
    with pytest.raises(SystemExit, match="hf pyruvic_acid hybrid: a valid run without its refits; run 'fit' first"):
        bl.table(d)


def test_a_molecule_without_a_matched_prior_is_missing_from_its_rows_alone(tmp_path):
    d = _folder(tmp_path)
    for p in d.glob("hf_methacrylonitrile_*_controls.json"):
        c = json.loads(p.read_text())
        c["matched_exists"] = False
        c["fits"] = {k: v for k, v in c["fits"].items() if not k.startswith("matched")}
        p.write_text(json.dumps(c))
    text = bl.table(d)
    assert "No matched diagonal prior, because of a nearly linear angle: methacrylonitrile" in text and "No valid fit" not in text.split("## b3lyp")[0]
    # its hybrid, 1.2, leaves the difference too: 1.0, 1.1, 1.3, 1.4, 1.5 less 3.0
    got = _cells(text, "matched diagonal prior; class offsets, Eq. (7)")
    assert got[0] == "5" and got[3].startswith("-1.74 (")
    assert _cells(text, "separate predicates, in symmetry; class offsets, Eq. (7)")[0] == "6"


def test_two_molecules_have_no_interval_and_three_the_95_percent_one(tmp_path):
    for n in (2, 3):
        d = _folder(tmp_path / str(n), KEYS[:n])
        cell = _cells(bl.table(d), "theory minimum")[3]
        if n == 2:
            assert cell == "-18.95"
        else:                                                                # -19, -18.9, -18.8: 4.303 standard errors
            low, high = (float(v) for v in cell.split("(")[1].strip(")").split(" to "))
            half = 4.303 * 0.1 / np.sqrt(3)
            assert (low, high) == (pytest.approx(-18.9 - half, abs=0.006), pytest.approx(-18.9 + half, abs=0.006))


def test_blind_runs_of_other_settings_are_refused_and_the_commits_are_named(tmp_path, monkeypatch):
    main = _folder(tmp_path / "main", ("furan", "ketene", "thiazole"))
    monkeypatch.setattr(pb, "_git", lambda *a: ".github/backend/a.py" if a[2] == "c0..c1" else "")

    def change(r):
        r["provenance"] = r["provenance_end"] = {"commit": "c1", "dirty": False}
    d = _folder(tmp_path / "blind", change=change)
    for p in d.glob("*_controls.json"):
        p.write_text(p.read_text().replace('"c0"', '"c1"'))
    assert "Blind runs: commit c1. Main runs: commit c0. Engine files changed between them: .github/backend/a.py." in bl.table(d, main)
    assert "changed between them: none." in bl.table(_folder(tmp_path / "same"), main)
    for name in ("exact_step", "electronic_term"):
        other = _folder(tmp_path / name, change=lambda r: r.update({name: True}))
        with pytest.raises(SystemExit, match=f"the blind runs have {name} = True, the main runs None"):
            bl.table(other, main)


def test_the_main_set_beside_it_is_the_main_tables(tmp_path):
    def change(r):
        if (r["key"], r["arm"]) == ("sulfur_dioxide", "hybrid"):             # no class offset, so in no main average
            r["tilt"].update(applied=False, reason="no bond has an offset")
    main = _folder(tmp_path / "main", ("furan", "ketene", "thiazole", "sulfur_dioxide"), change)
    text = bl.table(_folder(tmp_path / "blind"), main)
    assert "the main test molecules (3): n" in text
    assert _cells(text, "hybrid; class offsets, Eq. (7)")[8:11] == ["3", "1.10", "0.11"]
    assert "separate predicates" in pc.table(main)


def test_the_blind_molecules_are_in_no_main_average(tmp_path):
    """Runs of theirs in the main folder by mistake change no main table, and are not refitted there."""
    main = _folder(tmp_path / "main", ("furan", "ketene", "thiazole"))
    before = pc.table(main)
    _folder(main, KEYS)
    assert pc.table(main) == before
    assert not set(KEYS) & set(pb.HELD_OUT)


def test_only_the_asked_molecules_are_refitted(tmp_path, monkeypatch):
    d = _folder(tmp_path, ("furan", KEYS[0]))
    for p in d.glob("*_controls.json"):
        p.unlink()
        (d / p.name.replace("_controls.json", "_inputs.npz")).touch()
    for p in list(d.glob("*_full.json")):
        p.rename(d / p.name.replace("_full.json", ".json"))
    monkeypatch.setattr(pc, "fits", lambda run, npz, mol, h=None: {"key": run["key"], "checks": {}})
    pc.fit_all(d, KEYS)
    assert {json.loads(p.read_text())["key"] for p in d.glob("*_controls.json")} == {KEYS[0]}
    pc.fit_all(d)
    assert {json.loads(p.read_text())["key"] for p in d.glob("*_controls.json")} == {KEYS[0], "furan"}


def test_the_blind_molecules_can_be_run():
    pool = pb.molecule_pool(pb._setup("hf")[2])
    assert set(KEYS) <= set(pool)
    for k in KEYS:
        isos = pb.isotopologue_inputs(pool[k])
        assert sum(len(i["components"]) for i in isos) == pool[k].n_observables and all(s > 0 for i in isos for s in i["sigma_mhz"])
