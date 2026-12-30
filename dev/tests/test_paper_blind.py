"""The blind test's table (scripts/paper_blind.py) on made-up runs."""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(_ROOT / ".github"), str(_ROOT), str(_ROOT / "scripts"), str(Path(__file__).resolve().parent)) if p not in sys.path]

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
    assert _cells(text, "hybrid; class offsets, Eq. (7)") == ["6", "1.25", "", "4", "1.25", ""]
    got = _cells(text, "separate predicates, in symmetry; class offsets, Eq. (7)")
    assert got[:2] == ["6", "3.00"] and got[2].startswith("-1.75 (") and got[3:5] == ["4", "3.00"]
    assert _cells(text, "separate predicates, as run; class offsets, Eq. (7)")[1] == "4.00"
    assert _cells(text, "hybrid; class offsets, shared-error weights")[1] == "1.50"          # the refit, not the run's answer
    assert _cells(text, "separate predicates, in symmetry; class offsets, shared-error weights")[2].startswith("-1.50 (")
    assert _cells(text, "hybrid; MP2, Eq. (7)")[1] == "2.50"
    assert _cells(text, "separate predicates, in symmetry; MP2, Eq. (7)")[2].startswith("-0.50 (")  # against the MP2 hybrid
    assert _cells(text, "theory minimum")[1:3] == ["20.00", "-18.75 (-18.95 to -18.55)"]
    assert "accurate" not in text and "undecided" not in text and "## b3lyp: nothing to show" in text
    each = text[text.index("| each molecule"):]
    assert _cells(each, "hybrid; class offsets, Eq. (7)") == ["1.00", "1.10", "1.20", "1.30", "1.40", "1.50"]


def test_a_molecule_without_a_valid_fit_is_named_and_in_no_mean(tmp_path):
    def change(r):
        if (r["key"], r["arm"]) == ("pyruvic_acid", "hybrid_mp2"):
            r["tilt"]["fallback_from"] = {"reason": "the search failed"}
    text = bl.table(_folder(tmp_path, change=change))
    assert "No valid fit, so in no mean: pyruvic_acid" in text
    assert _cells(text, "hybrid; class offsets, Eq. (7)")[:2] == ["5", "1.20"]
    assert _cells(text[text.index("| each molecule"):], "hybrid; MP2, Eq. (7)")[-1] == "-"


def test_a_molecule_that_never_ran_is_named_too(tmp_path):
    text = bl.table(_folder(tmp_path, KEYS[:-1]))
    assert "No valid fit, so in no mean: pyruvic_acid" in text


def test_the_main_set_beside_it_is_the_main_tables(tmp_path):
    main = _folder(tmp_path / "main", ("furan", "ketene", "thiazole"))
    text = bl.table(_folder(tmp_path / "blind"), main)
    assert "the main test molecules (3): n" in text
    assert _cells(text, "hybrid; class offsets, Eq. (7)")[6:8] == ["3", "1.10"]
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
