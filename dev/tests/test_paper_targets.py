"""S1's bond targets (scripts/paper_targets.py), on saved inputs made up from a molecule's own reference."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(_ROOT / ".github"), str(_ROOT), str(_ROOT / "scripts")) if p not in sys.path]

import paper_benchmark as pb  # noqa: E402
import paper_controls as pc  # noqa: E402
import paper_targets as pt  # noqa: E402


@pytest.fixture(scope="module")
def mols():
    return pc.molecules()


def _save(d, mol, arm, shift, level="hf", keep=lambda pair: True, **tilt):
    """A run whose theory minimum is the reference stretched by 1% and whose targets miss the reference by ``shift`` (A)."""
    from backend.quantum import _detect_bonds
    ref = np.asarray(pb.reference_coords(mol), float)
    pairs = [tuple(sorted(map(int, p))) for p in _detect_bonds(1.01 * ref, list(mol.elems)) if keep(tuple(sorted(p)))]
    t = [np.linalg.norm(ref[i] - ref[j]) + shift for i, j in pairs]
    np.savez(d / f"{level}_{mol.key}_{arm}_inputs.npz", coords_theory=1.01 * ref, tilt_pairs=np.array(pairs).reshape(-1, 2), tilt_targets_ang=np.array(t))
    (d / f"{level}_{mol.key}_{arm}.json").write_text(json.dumps(
        {"key": mol.key, "tilt": {"applied": True, "targets": "mp2" if arm == "hybrid_mp2" else None, "fallback_from": None, **tilt}}))
    return pairs


def test_each_column_is_its_own_error(tmp_path, mols):
    m = mols["ketene"]
    _save(tmp_path, m, "hybrid", 0.004)
    _save(tmp_path, m, "hybrid_mp2", -0.002)
    rows = pt.errors(tmp_path, "hf", m)
    assert [b["bond"] for b in rows] == list(m.bonds)
    off = {c: 1e3 * np.mean([e for v in d["errors_ang"].values() for e in v]) for c, d in __import__("paper_prior_shape").pooled_errors("hf").items()}
    for b in rows:
        assert b["theory"] == pytest.approx(10 * b["reference"], abs=0.02)           # 1% of the length, in mA
        assert b["offsets"] == pytest.approx(4.0, abs=0.02) and b["mp2"] == pytest.approx(-2.0, abs=0.02)
        assert b["offsets_before"] == pytest.approx(b["theory"] - off[b["class"]], abs=1e-6)
    assert all(b["offset"] for b in rows)
    s = list(pt.summary({"ketene": rows}).values())
    rms = lambda w: np.sqrt(np.mean([b[w] ** 2 for b in rows]))  # noqa: E731
    assert s[4] == s[5] == pytest.approx(4.0, abs=0.02) and s[6] == pytest.approx(2.0, abs=0.02)
    assert s[1] == s[2] == s[3] == pytest.approx(rms("offsets_before")) and abs(s[3] - s[4]) > 1
    assert s[0] == pytest.approx(rms("theory"))


@pytest.mark.parametrize("key,lone", [("hydrazoic_acid", 2), ("triazole_124", 1)])
def test_a_bond_whose_class_has_no_offset_is_marked_though_the_run_has_a_target_for_it(tmp_path, mols, key, lone):
    _save(tmp_path, mols[key], "hybrid", 0.004)                      # as the runs do: once one bond has an offset, every bond gets a target
    rows = pt.errors(tmp_path, "hf", mols[key])
    nn = [b for b in rows if b["class"] == "N-N"]
    assert len(nn) == lone and [b for b in rows if not b["offset"]] == nn and all(b["offsets"] is not None for b in rows)
    assert all(b["offsets_before"] == pytest.approx(b["theory"]) for b in nn)
    for b in nn:
        b["offsets"] = 9.0                                           # so that counting them shows
    v, rms = list(pt.summary({key: rows}).values()), lambda w, of: np.sqrt(np.mean([b[w] ** 2 for b in of]))
    rest = [b for b in rows if b["offset"]]
    assert v[1] == v[2] == pytest.approx(rms("offsets_before", rows)) and v[3] == pytest.approx(rms("offsets_before", rest)) and abs(v[2] - v[3]) > 0.5
    assert v[4] == pytest.approx(rms("offsets", rest)) and v[5] == pytest.approx(rms("offsets", rows))
    other = pt.by_kind({key: rows})["other"]
    assert other["offsets"][0] == other["offsets_before"][0] == 0 and other["theory"][0] == lone


def test_a_molecule_whose_bonds_only_partly_have_mp2_targets_is_not_in_the_mp2_mean(tmp_path, mols):
    m, f = mols["ketene"], mols["furan"]
    _save(tmp_path, m, "hybrid_mp2", 0.050, keep=lambda p: 0 in p)
    _save(tmp_path, f, "hybrid_mp2", 0.003)
    found = {k: pt.errors(tmp_path, "hf", mols[k]) for k in ("ketene", "furan")}
    assert any(b["mp2"] is None for b in found["ketene"]) and any(b["mp2"] is not None for b in found["ketene"])
    assert pt.summary(found)["MP2, 1 molecules"] == pytest.approx(3.0, abs=0.02)


def test_a_bond_without_an_offset_has_no_target(tmp_path, mols):
    m, so2 = mols["ketene"], mols["sulfur_dioxide"]
    cc = tuple(sorted(next(p for n, p in m.bonds.items() if "H" not in n)[0]))
    _save(tmp_path, m, "hybrid", 0.004, keep=lambda p: p != cc)
    _save(tmp_path, so2, "hybrid", 0.0, applied=False)
    _save(tmp_path, so2, "hybrid_mp2", 0.03)
    found = {k: pt.errors(tmp_path, "hf", mols[k]) for k in ("ketene", "sulfur_dioxide", "furan")}
    lone = next(b for b in found["ketene"] if b["offsets"] is None)
    assert lone["offsets_before"] is None and lone["mp2"] is None and lone["theory"] > 5
    assert [b["offsets"] for b in found["sulfur_dioxide"]] == [None] and found["furan"] == []
    names = list(pt.summary(found))
    v = pt.summary(found)
    assert "theory, 2 molecules" in names and names[4].startswith("the same 1,") and names[6] == "MP2, 1 molecules"
    assert v[names[4]] == pytest.approx(4.0, abs=0.02) and v[names[5]] > 5 and v[names[6]] == pytest.approx(30, abs=0.02)
    assert v[names[1]] == pytest.approx((v[names[2]] + abs(found["sulfur_dioxide"][0]["theory"])) / 2)
    assert pt.by_kind(found)["other"]["mp2"][0] == 1 and pt.by_kind(found)["C-C, C-N, C-O"]["offsets"][0] == 1


def test_targets_of_a_run_that_fell_back_are_not_counted(tmp_path, mols):
    _save(tmp_path, mols["ketene"], "hybrid_mp2", -0.002, fallback_from={"reason": "x"})
    assert all(b["mp2"] is None and b["offsets"] is None and b["offsets_before"] is None for b in pt.errors(tmp_path, "hf", mols["ketene"]))


def test_the_file_lists_every_bond_once_per_level(tmp_path, mols, capsys):
    for k in ("ketene", "thiophene"):
        for arm in ("hybrid", "hybrid_mp2"):
            _save(tmp_path, mols[k], arm, 0.001)
    pt.main(["x", str(tmp_path), str(tmp_path / "si")])
    rows = list(csv.DictReader(open(tmp_path / "si" / "s1_targets.csv")))
    assert len(rows) == len(mols["ketene"].bonds) + len(mols["thiophene"].bonds) and {r["level"] for r in rows} == {"HF/6-31G"}
    assert all(float(r["class target used"]) == pytest.approx(1.0, abs=0.02) for r in rows)
    out = capsys.readouterr().out
    assert "not run: aziridine" in out and "moved most by the ring step: thiophene" in out
