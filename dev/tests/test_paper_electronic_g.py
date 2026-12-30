"""The table of g tensors and their times (scripts/paper_electronic_g.py)."""
import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "scripts"))
import paper_electronic_g as eg  # noqa: E402


def _part(d, name, **content):
    (d / name).write_text(json.dumps(content))
    return d / name


def test_add_puts_in_what_is_new_and_the_times(tmp_path):
    table = _part(tmp_path, "g.json", _about="words", water={"H2O": [0.6, 0.7, 0.5]}, ozone={"O3": [-2.9, -0.2, None]})
    new = eg.add(table, [_part(tmp_path, "a.json", ketene={"H2CCO": [-0.4, -0.03, None]}, seconds=7.5),
                         _part(tmp_path, "b.json", ozone={"O3": [-2.9001, -0.20001, None]}, seconds=2.5)])
    got = json.loads(table.read_text())
    assert new == ["ketene"] and got["_seconds"] == {"ketene": 7.5, "ozone": 2.5}
    assert got["ozone"] == {"O3": [-2.9, -0.2, None]}                         # a repeat of the calculation leaves the table's own values
    assert list(got) == ["_about", "_seconds", "ketene", "ozone", "water"]
    eg.add(table, [_part(tmp_path, "c.json", water={"H2O": [0.6, 0.7, 0.5]}, seconds=1.0)])
    assert json.loads(table.read_text())["_seconds"] == {"ketene": 7.5, "ozone": 2.5, "water": 1.0}


@pytest.mark.parametrize("other", [{"O3": [-2.95, -0.2, None]}, {"O3": [-2.9, -0.2, 0.1]}, {"16O3": [-2.9, -0.2, None]},
                                   {"O3": [-2.9, -0.2, None], "18O3": [-2.6, -0.2, None]}])
def test_add_refuses_other_values_of_a_molecule_it_has(tmp_path, other):
    table = _part(tmp_path, "g.json", ozone={"O3": [-2.9, -0.2, None]})
    before = table.read_text()
    with pytest.raises(SystemExit, match="ozone is in"):
        eg.add(table, [_part(tmp_path, "a.json", ozone=other, seconds=1.0)])
    assert table.read_text() == before


def test_the_papers_table_can_be_added_to_itself(tmp_path):
    table = json.loads((_ROOT / "docs" / "paper" / "electronic_g.json").read_text())
    copy = _part(tmp_path, "g.json", **table)
    molecules = {k: v for k, v in table.items() if not k.startswith("_")}
    assert eg.add(copy, [_part(tmp_path, "a.json", **molecules)]) == [] and json.loads(copy.read_text()) == table
