"""S1's lists (scripts/paper_results.py) say what the runs and their refits say."""
import csv
import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(_ROOT / ".github"), str(_ROOT), str(_ROOT / "scripts"), str(Path(__file__).resolve().parent)) if p not in sys.path]

import paper_controls as pc  # noqa: E402
import paper_results as pr  # noqa: E402
from test_paper_controls import _controls, _folder  # noqa: E402
from test_paper_figures import _rows, _write  # noqa: E402


def _csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_every_leg_and_refit_is_listed_once(tmp_path):
    d = _folder(tmp_path / "runs", ("furan", "ketene", "sulfur_dioxide"))
    pr.main(["x", str(d), str(tmp_path / "si")])
    rows = _csv(tmp_path / "si" / "s1_results.csv")
    key = lambda r: tuple(r[k] for k in ("level", "data", "molecule", "bond targets", "method", "data weights"))  # noqa: E731
    assert len({key(r) for r in rows}) == len(rows)
    at = {key(r): r for r in rows}
    get = lambda m, t, how, w: float(at["HF/6-31G", "full", m, t, how, w]["bond rms (mA)"])  # noqa: E731
    assert get("furan", "-", "theory minimum", "-") == 20.0 and get("ketene", "class offsets", "hybrid", "Eq. (7)") == 1.1
    assert get("ketene", "MP2", "hybrid", "Eq. (7)") == 2.2 and get("furan", "class offsets", "separate predicates, as run", "Eq. (7)") == 4.0
    assert get("furan", "class offsets", "separate predicates, in symmetry", "shared-error") == 3.0
    assert get("furan", "class offsets", "hybrid, refitted on its quadratic surface", "shared-error") == 1.5
    assert get("furan", "class offsets", "separate predicates, each constant weighted on its own, in symmetry", "each on its own") == 3.0
    assert at["HF/6-31G", "full", "sulfur_dioxide", "class offsets", "hybrid", "Eq. (7)"]["in no average because"] == "tilt not applied (no bond has an offset)"
    assert not any(r["in no average because"] for r in rows if r["molecule"] != "sulfur_dioxide") and all(r["in no average because"] for r in rows if r["molecule"] == "sulfur_dioxide")
    assert rows[0]["group"] == "held_out_ten"
    bonds = _csv(tmp_path / "si" / "s1_bonds.csv")
    co = next(b for b in bonds if (b["molecule"], b["bond targets"], b["bond"]) == ("ketene", "class offsets", "C-O"))
    assert (co["error (mA)"], co["stated standard deviation (mA)"], co["atoms"]) == ("+1.10", "2.00", "0-1") and len(bonds) == 3 * 2 * 3


def test_the_columns_hold_what_their_names_say(tmp_path):
    """The refit with the shared-error weights, the angles in degrees and the length in A, each a number of its own."""
    d = _folder(tmp_path / "runs", ("furan", "ketene"))
    for p in d.glob("*furan_hybrid_controls.json"):
        c = json.loads(p.read_text())
        c["fits"]["same_weights"]["shared"] = {"bond_rms_ma": 3.7, "angle_rms_deg": 0.123}
        p.write_text(json.dumps(c))
    run = json.loads((d / "hf_furan_hybrid_full.json").read_text())
    run["hybrid"]["coords"] = [[0, 0, 0], [0, 0, 1.25], [1, 0, 0], [0, 2, 0]]
    (d / "hf_furan_hybrid_full.json").write_text(json.dumps(run))
    fits, bonds = pr.results(d)
    mine = [r for r in fits if r[2] == "furan" and r[4] == "class offsets" and r[5] == "separate predicates, in symmetry"]
    assert sorted(r[6:9] for r in mine) == [["Eq. (7)", "3.000", "0.3000"], ["shared-error", "3.700", "0.1230"]]
    assert next(b for b in bonds if b[2] == "furan" and b[4] == "class offsets" and b[6] == "0-1")[7] == "1.25000"


def test_a_reduced_data_set_shows_its_own_refits(tmp_path):
    keys, d = ("furan", "ketene", "pyridine"), tmp_path / "thin"
    rows = [r for k in keys for data in ("full", "natural", "parent") for r in _rows(k, "hf", 1.0, data) if r["arm"] != "theory" or data == "full"]
    _write(d, rows)
    for r in rows:
        if r["arm"] != "theory":
            c = _controls(r, {"full": 3.0, "natural": 5.0, "parent": 7.0}[r["data"]])
            (d / f"hf_{r['key']}_{r['arm']}_{r['data']}_controls.json").write_text(json.dumps(c))
    fits, _ = pr.results(d)
    got = {(r[1], r[7]) for r in fits if r[5] == "separate predicates, in symmetry"}
    assert got == {("full", "3.000"), ("natural", "5.000"), ("parent", "7.000")} and not any(r[-1] for r in fits)


def test_who_is_in_no_average_and_refits_of_another_version(tmp_path):
    d = _folder(tmp_path / "runs", ("furan", "ketene", "sulfur_dioxide"))
    rows = [r for r in _rows("water", "hf", 1.0) + _rows("thiazole", "hf", 1.0) if (r["key"], r["arm"]) != ("thiazole", "hybrid_mp2")]
    _write(d, rows)
    why = {}
    for r in pr.results(d)[0]:
        why.setdefault((r[2], r[4]), set()).add(r[-1])
    missing = {"another fit the averages need is missing or not valid for this molecule and level"}
    assert why["sulfur_dioxide", "MP2"] == why["sulfur_dioxide", "-"] == why["thiazole", "class offsets"] == why["thiazole", "-"] == missing
    assert why["water", "class offsets"] == why["water", "MP2"] == {"not one of the 19 test molecules"} and why["furan", "MP2"] == {""}
    p = next(d.glob("*furan_hybrid_controls.json"))
    p.write_text(json.dumps({**json.loads(p.read_text()), "scripts": "another"}))
    with pytest.raises(SystemExit, match="another version of the scripts"):
        pr.results(d)


def test_every_refit_has_words(tmp_path):
    names = set(_controls(_rows("furan", "hf", 1.0)[1], 1.0)["fits"]) | {n for n, _, _ in pc.AGAINST}
    assert names <= set(pr.WORDS) and len(set(pr.WORDS.values())) == len(pr.WORDS)


def test_a_failed_search_is_listed_with_its_reason(tmp_path):
    rows = _rows("furan", "hf", 1.0)
    rows[2]["tilt"]["fallback_from"] = {"reason": "the search failed"}
    pr.main(["x", str(_write(tmp_path / "r", rows)), str(tmp_path / "si"), "s1_blind"])
    got = _csv(tmp_path / "si" / "s1_blind_results.csv")
    assert {r["in no average because"] for r in got if r["bond targets"] == "MP2"} == {"MP2 targets fell back to class offsets (the search failed)"}
    # the averages need every fit of a molecule, so its others are in none of them either
    assert {r["in no average because"] for r in got if r["bond targets"] != "MP2"} == {"another fit the averages need is missing or not valid for this molecule and level"}
    thin, used = {**rows[1], "data": "parent"}, {("hf", "full"): ["furan"], ("hf", "parent"): [], ("b3lyp", "parent"): ["furan"]}
    assert pr.reason(thin, "held_out_ten", used).startswith("another fit") and pr.reason(rows[1], "held_out_ten", used) == ""
    blind = {**rows[1], "key": "pyruvic_acid"}
    assert pr.reason(blind, None, {}) == "" and pr.reason({**rows[2], "key": "pyruvic_acid"}, None, {}).startswith("MP2 targets fell back")
    assert json.dumps(got).count("hybrid") >= 2
