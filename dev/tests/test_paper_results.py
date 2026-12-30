"""S1's lists (scripts/paper_results.py) say what the runs and their refits say."""
import csv
import json
import sys
from pathlib import Path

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
    assert not any(r["in no average because"] for r in rows if r["molecule"] != "sulfur_dioxide") and rows[0]["group"] == "held_out_ten"
    bonds = _csv(tmp_path / "si" / "s1_bonds.csv")
    co = next(b for b in bonds if (b["molecule"], b["bond targets"], b["bond"]) == ("ketene", "class offsets", "C-O"))
    assert (co["error (mA)"], co["stated standard deviation (mA)"], co["atoms"]) == ("+1.10", "2.00", "0-1") and len(bonds) == 3 * 2 * 3


def test_every_refit_has_words(tmp_path):
    names = set(_controls(_rows("furan", "hf", 1.0)[1], 1.0)["fits"]) | {n for n, _, _ in pc.AGAINST}
    assert names <= set(pr.WORDS) and len(set(pr.WORDS.values())) == len(pr.WORDS)


def test_a_failed_search_is_listed_with_its_reason(tmp_path):
    rows = _rows("furan", "hf", 1.0)
    rows[2]["tilt"]["fallback_from"] = {"reason": "the search failed"}
    pr.main(["x", str(_write(tmp_path / "r", rows)), str(tmp_path / "si"), "s1_blind"])
    got = _csv(tmp_path / "si" / "s1_blind_results.csv")
    assert {r["in no average because"] for r in got if r["bond targets"] == "MP2"} == {"MP2 targets fell back to class offsets (the search failed)"}
    assert {r["in no average because"] for r in got if r["bond targets"] != "MP2"} == {""}
    assert json.dumps(got).count("hybrid") >= 2
