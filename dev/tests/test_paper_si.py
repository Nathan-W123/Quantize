"""The supporting tables equal the data the runs use."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(_ROOT / ".github"), str(_ROOT), str(_ROOT / "scripts")) if p not in sys.path]

import paper_benchmark as pb  # noqa: E402
import paper_si as si  # noqa: E402

COMMITTED = _ROOT / "docs" / "paper" / "si"
FILES = ["s2_molecules.csv", "s2_constants.csv", "s3_offsets.csv", "s3_pool.csv"]


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    dest = tmp_path_factory.mktemp("si")
    si.main(["paper_si.py", str(dest)])
    return dest


@pytest.fixture(scope="module")
def pool():
    return pb.molecule_pool(pb._setup("hf")[2])


def test_the_committed_tables_are_the_generated_ones(made):
    for f in FILES:
        assert (COMMITTED / f).read_text() == (made / f).read_text(), f


def test_every_fitted_constant_is_listed_once_with_its_value(made, pool):
    rows = {(r["molecule"], r["isotopologue"], r["constant"]): r for r in _rows(made / "s2_constants.csv")}
    seen = 0
    for keys in si.groups().values():
        for key in keys:
            for it in pb.isotopologue_inputs(pool[key]):
                for comp, v in zip(it["components"], it["obs_b0_mhz"], strict=True):
                    r = rows[key, it["name"], comp]
                    assert float(r["B0 (MHz)"]) == pytest.approx(v, rel=1e-12, abs=1e-9), (key, it["name"], comp)
                    assert 0 < float(r["measurement uncertainty (MHz)"]) < 0.01 * v
                    seen += 1
    assert seen == len(rows) == len(_rows(made / "s2_constants.csv"))


def test_the_species_counts_are_the_data_sets_the_runs_fit(made, pool):
    for r in _rows(made / "s2_molecules.csv"):
        m = pool[r["molecule"]]
        for d in pb.DATA_SETS:
            cell = r[f"{d} set: species / constants"]
            try:
                sub = pb.data_subset(m.elems, pb.isotopologue_inputs(m), d)
            except ValueError:
                assert cell == "none"
                continue
            assert cell == f"{len(sub)} / {sum(len(i['obs_b0_mhz']) for i in sub)}"
        assert (r["scored against"] == "equilibrium") == (r["group"] != "no_equilibrium_reference"), r["molecule"]


def test_which_references_include_the_electronic_term(made):
    says = {r["molecule"]: r["electronic term included in the structure"].split(":")[0] for r in _rows(made / "s2_molecules.csv")}
    assert {k for k in pb.HELD_OUT if says[k] != "yes"} == {"sulfur_dioxide"} and says["sulfur_dioxide"] == says["ozone"] == "not settled"
    assert {k for k in si.groups()["blind_test"] if says[k].startswith("yes")} == {"methacrylonitrile", "peroxyformic_acid"}
    assert says["water"] == "no" and says["fluoroethane"] == "not an equilibrium structure" and all(says.values())


def test_what_the_references_say_about_predicates(made):
    import paper_controls as pc
    says = {r["molecule"]: r["predicates or fixed parameters in the structure's fit"] for r in _rows(made / "s2_molecules.csv")}
    unsettled = {k for k in pb.HELD_OUT if says[k].startswith("not")}
    assert unsettled == {"formic_acid", "maleic_anhydride", "dimethyl_ether"} <= set(pc.DISPUTED)       # so one repeat leaves out both
    assert {k for k in [*pb.HELD_OUT, *si.groups()["blind_test"]] if "held at a computed value" in says[k]} == {"methacrylonitrile"}
    assert says["water"] == "not looked up"


def test_the_offsets_table_reproduces_the_shipped_offsets(made):
    levels = json.loads((_ROOT / ".github/backend/spectral/data/bond_offsets_by_level.json").read_text())["levels"]
    rows = _rows(made / "s3_offsets.csv")
    for level, name in (("hf/6-31g", "HF/6-31G"), ("b3lyp/6-31g(d)", "B3LYP/6-31G(d)")):
        for cls, c in levels[level]["classes"].items():
            errs = [float(r["theory minus reference (mA)"]) for r in rows if (r["level"], r["class"]) == (name, cls)]
            assert len(errs) == c["n"]
            assert np.mean(errs) == pytest.approx(1e3 * c["offset_ang"], abs=0.006), (level, cls)
    assert len(rows) == sum(c["n"] for lv in levels.values() for c in lv["classes"].values())


def test_every_pool_molecule_names_its_source(made):
    rows = _rows(made / "s3_pool.csv")
    assert all(len(r["source"]) > 20 and r["used at"] != "none" for r in rows)
    held = set(pb.HELD_OUT)
    assert not held & {r["molecule"] for r in rows}


def test_every_molecule_cites_works_that_are_in_the_bibliography(made):
    import re
    bib = (_ROOT / "docs" / "paper" / "references.bib").read_text()
    keys = re.findall(r"^@\w+\{([^,\s]+),", bib, re.M)
    assert len(keys) == len(set(keys))
    cells = [r[c] for r in _rows(made / "s2_molecules.csv") for c in ("structure citation", "constants citation")]
    cells += [r["citation"] for r in _rows(made / "s3_pool.csv")]
    for c in cells:
        assert c and set(c.split("; ")) <= set(keys), c


def test_every_citation_in_the_draft_is_in_the_bibliography():
    import re
    keys = set(re.findall(r"^@\w+\{([^,\s]+),", (_ROOT / "docs" / "paper" / "references.bib").read_text(), re.M))
    text = (_ROOT / "docs" / "paper" / "draft.md").read_text()
    cited = {k.strip() for g in re.findall(r"\[([A-Z][A-Za-z]+\d{4}\w*(?:;\s*[A-Z][A-Za-z]+\d{4}\w*)*)\]", text) for k in g.split(";")}
    assert len(cited) >= 20 and cited <= keys, cited - keys
