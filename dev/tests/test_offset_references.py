"""The equilibrium references of the bond-class offsets (dev/offset_references.py, D-493).

Pins the values as printed in Piccardo et al. 2015 (typed here separately), the
rule that picks which bonds count, and that nothing held out is among them; and
that scripts/build_bond_offset_table.py measures against r_e only. No quantum
chemistry.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

import dev.monofluoro_references as REF  # noqa: E402
import scripts.build_bond_offset_table as BUILD  # noqa: E402
from backend.spectral.bond_offsets import bond_classes_of  # noqa: E402
from dev.offset_references import CALIBRATION_RE  # noqa: E402
from dev.validation_references import VALIDATION_SET  # noqa: E402

BY_KEY = {m.key: m for m in CALIBRATION_RE}

# (molecule, bond) -> A, every pooled length, as printed.
PUBLISHED = {
    "hydrogen_isocyanide": {"H-N": 0.9954, "N-C": 1.1685},
    "acetylene": {"C#C": 1.2030, "C-H": 1.0617},
    "diacetylene": {"C#C": 1.2084, "C-C": 1.3727, "C-H": 1.0615},
    "ammonia": {"N-H": 1.0110},
    "allene": {"C=C": 1.3066, "C-H": 1.0807},
    "cis_chlorofluoroethene": {"C=C": 1.3244, "C-Cl": 1.7129, "C-F": 1.3313,
                               "C1-H": 1.0795, "C2-H": 1.0796},
    "oxirane": {"C-C": 1.4609, "C-O": 1.4274, "C-H": 1.0816},
    "dioxirane": {"C-O": 1.3846, "O-O": 1.5133},
    "trans_glyoxal": {"C=O": 1.2046, "C-C": 1.5157, "C-H": 1.1006},
    "cyclobutene": {"C=C": 1.3406, "C2-C3": 1.5141, "C3-C4": 1.5639, "C1-H": 1.0805, "C3-H": 1.0894},
    "pyridazine": {"C4-H": 1.0802, "C3-H": 1.0810},
    "difluoromethane": {"C-F": 1.35323, "C-H": 1.08703},
    "dichloromethane": {"C-Cl": 1.76425, "C-H": 1.0816},
    "chlorodifluoromethane": {"C-F": 1.3363},
    "vinyl_alcohol": {"O-H": 0.9604, "C2-H": 1.0794, "C1-Hcis": 1.0816, "C1-Htrans": 1.0772},
    "propene": {"C2-H": 1.0857},
    "cis_hexatriene": {"C1=C2": 1.33993, "C2-C3": 1.45041, "C1-Hcis": 1.08255, "C1-Htrans": 1.07982,
                      "C2-H": 1.08788, "C3-H": 1.08417},
    "pyrrole": {"C-N": 1.36940, "C2-C3": 1.3723, "C3-C4": 1.4231, "N-H": 1.00086, "C2-H": 1.07532,
                "C3-H": 1.07527},
    "pyrazole": {"N1-H": 1.0014, "C3-H": 1.0755, "C4-H": 1.0736, "C5-H": 1.0740},
    "imidazole": {"N1-H": 1.0008, "C5-H": 1.0764},
    "methyl_formate": {"Cm-O": 1.4341, "C-O": 1.3345, "C=O": 1.2005, "C-H": 1.0930, "Cm-Hout": 1.0871},
    "glycolaldehyde": {"C1=O": 1.2086, "C2-O": 1.3962, "C1-C2": 1.5003, "O-H": 0.9593, "C1-H": 1.1015,
                       "C2-H": 1.0969},
    "propanal": {"C2-C3": 1.5164, "C1=O": 1.2074, "C3-Hplane": 1.0884, "C3-Hout": 1.0883,
                 "C2-H": 1.0949, "C1-H": 1.1056},
}
# Bonds printed with more than 0.5 mA: never pooled.
TOO_COARSE = {
    "dioxirane": ["C-H"], "pyridazine": ["N-C", "C3-C4", "C4-C5"], "chlorodifluoromethane": ["C-Cl", "C-H"],
    "vinyl_alcohol": ["C-O", "C=C"], "propene": ["C=C", "C-C", "C1-Hcis", "C1-Htrans", "C3-Hplane", "C3-Hout"],
    "cis_hexatriene": ["C3=C4"], "pyrazole": ["N1-N2", "N2=C3", "C3-C4", "C4=C5", "C5-N1"],
    "imidazole": ["N1-C2", "C2=N3", "N3-C4", "C4=C5", "C5-N1", "C2-H", "C4-H"],
    "methyl_formate": ["Cm-Hplane"], "propanal": ["C1-C2"],
}


def test_every_reference_is_listed_once_and_typed_here():
    assert len(CALIBRATION_RE) == len(BY_KEY) == 23
    assert set(BY_KEY) == set(PUBLISHED)


@pytest.mark.parametrize("key", sorted(PUBLISHED))
def test_each_bond_has_its_printed_length(key):
    m = BY_KEY[key]
    x = np.asarray(m.geometry, dtype=float)
    assert set(m.bonds) == set(PUBLISHED[key])           # none dropped, none untyped
    for name, r in PUBLISHED[key].items():
        for i, j in m.bonds[name]:
            assert np.linalg.norm(x[i] - x[j]) == pytest.approx(r, abs=1e-6), name
    # The pooled bonds join atoms that are bonded, and no two atoms collide.
    d = np.linalg.norm(x[:, None] - x[None], axis=2) + 9.0 * np.eye(len(x))
    assert d.min() > 0.95


@pytest.mark.parametrize("key", sorted(PUBLISHED))
def test_only_bonds_inside_the_bar_are_pooled(key):
    m = BY_KEY[key]
    assert not set(m.bonds) & set(TOO_COARSE.get(key, []))
    for name in TOO_COARSE.get(key, []):
        assert f" {name} " in m.structure_source, name          # printed, recorded, and left out
    assert m.structure_type == "r_e" and m.species == []
    assert m.equilibrium_reference_quality() == "ok"


FLAT = {"hydrogen_isocyanide", "acetylene", "diacetylene", "cis_chlorofluoroethene", "trans_glyoxal", "pyridazine",
        "vinyl_alcohol", "cis_hexatriene", "pyrrole", "pyrazole", "imidazole"}


@pytest.mark.parametrize("key", sorted(PUBLISHED))
def test_flat_molecules_are_flat(key):
    # One printed angle does not keep a ring's H in the plane: pyrrole's once stood
    # 0.3 A out of it, and the conformer check then dropped the molecule.
    x = np.asarray(BY_KEY[key].geometry, dtype=float)
    thickness = np.linalg.svd(x - x.mean(axis=0))[1][2]
    assert (thickness < 1e-6) == (key in FLAT)


POINT_GROUP = {
    "hydrogen_isocyanide": "Cinf_v", "acetylene": "Dinf_h", "diacetylene": "Dinf_h", "ammonia": "C3v",
    "allene": "C2v",                          # D2d, whose largest supported subgroup is C2v
    "cis_chlorofluoroethene": "Cs", "oxirane": "C2v", "dioxirane": "C2v", "trans_glyoxal": "C2h", "cyclobutene": "C2v",
    "pyridazine": "C2v", "difluoromethane": "C2v", "dichloromethane": "C2v", "chlorodifluoromethane": "Cs",
    "vinyl_alcohol": "Cs", "propene": "Cs", "cis_hexatriene": "C2v", "pyrrole": "C2v", "pyrazole": "Cs",
    "imidazole": "Cs", "methyl_formate": "Cs", "glycolaldehyde": "Cs", "propanal": "Cs"}


@pytest.mark.parametrize("key", sorted(PUBLISHED))
def test_each_reference_has_its_molecules_symmetry(key):
    # H-C-O and H-C-H alone let oxirane's CH2 groups twist: its four H-C-C angles
    # once ran from 116.6 to 122.1 degrees.
    from backend.symmetry import detect_symmetry
    assert detect_symmetry(list(BY_KEY[key].elems), np.asarray(BY_KEY[key].geometry), tol=1e-3)[0] == POINT_GROUP[key]


def test_nothing_held_out_is_a_reference():
    held = {m.key: tuple(sorted(m.elems)) for m in VALIDATION_SET}
    assert not set(BY_KEY) & set(held)
    # Same formula as a held-out molecule is allowed only for these two isomers.
    same = {(k, h) for k, m in BY_KEY.items() for h, e in held.items() if tuple(sorted(m.elems)) == e}
    assert same == {("dioxirane", "formic_acid"), ("pyridazine", "pyrimidine")}   # isomers, not conformers


def test_the_builder_measures_against_r_e_and_drops_the_rest():
    scored, references = BUILD.pool_molecules()
    assert {m.key for m in scored} == {"vinyl_fluoride", "chlorofluoromethane", "water", "ozone"}
    assert {m.key for m in references} == {m.key for m in REF.CALIBRATION_ONLY} | set(BY_KEY)
    # Theory exactly at r_e gives zero for a molecule whose primary structure is not r_e.
    m = REF.OZONE
    assert not np.allclose(m.geometry, m.equilibrium_geometry, atol=1e-4)
    assert BUILD.equilibrium_errors(m, m.equilibrium_geometry) == {"O-O": [pytest.approx(0.0, abs=1e-12)]}
    assert BUILD.equilibrium_errors(REF.ACETYL_FLUORIDE, REF.ACETYL_FLUORIDE.geometry) == {}


def test_the_class_mean_runs_over_the_pools_bonds():
    scored, references = [REF.OZONE], [BY_KEY["ammonia"], BY_KEY["pyrrole"]]
    theory = {m.key: {"coords": np.asarray(m.equilibrium_geometry) * 1.01} for m in [*scored, *references]}
    classes, keys = BUILD.table_from(theory, scored, references)
    assert keys == ["ozone", "ammonia", "pyrrole"]
    assert classes["H-N"]["n"] == 2 and classes["H-N"]["members"] == ["ammonia", "pyrrole"]
    assert classes["H-N"]["offset_ang"] == pytest.approx(0.01 * (1.0110 + 1.00086) / 2, abs=1e-9)
    assert classes["C-C"]["errors_ang"]["pyrrole"] == pytest.approx([0.013723, 0.014231], abs=1e-9)


def test_every_class_of_the_old_pool_still_has_a_reference():
    scored, references = BUILD.pool_molecules()
    have = {c for m in [*scored, *references] for c in bond_classes_of(m).values()}
    assert {"C-C", "C-Cl", "C-F", "C-H", "C-N", "C-O", "C-S", "H-N", "H-O", "O-O"} == have


def test_the_class_mean_counts_bonds_not_molecules():
    # Acetylene has one C-C bond and pyrrole two: three equal shares, not two halves.
    refs = [BY_KEY["acetylene"], BY_KEY["pyrrole"]]
    scale = {"acetylene": 1.01, "pyrrole": 1.03}
    theory = {m.key: {"coords": np.asarray(m.geometry) * scale[m.key]} for m in refs}
    cc = BUILD.table_from(theory, [], refs)[0]["C-C"]
    assert cc["n"] == 3
    assert cc["offset_ang"] == pytest.approx((0.01 * 1.2030 + 0.03 * (1.3723 + 1.4231)) / 3, abs=1e-9)


def _build_with(monkeypatch, scored, references, theory):
    import scripts.accuracy_upgrades_benchmark as AUB
    monkeypatch.setattr(BUILD, "pool_molecules", lambda: (scored, references))
    monkeypatch.setattr(AUB, "theory_geometries", lambda pool: {m.key: theory[m.key] for m in pool})
    return BUILD.build_level()


def test_the_builder_leaves_out_another_conformer(monkeypatch):
    refs = [BY_KEY["ammonia"], BY_KEY["glycolaldehyde"]]
    theory = {m.key: {"coords": np.asarray(m.geometry) * 1.01} for m in refs}
    entry = _build_with(monkeypatch, [], refs, theory)
    assert entry["pool"] == ["ammonia", "glycolaldehyde"] and entry["reference"] == "r_e"
    assert entry["calibration_left_out"] == ""
    # The same molecule with its hydroxyl hydrogen turned out of the plane.
    m = BY_KEY["glycolaldehyde"]
    x = np.asarray(m.geometry) * 1.01
    x[m.bonds["O-H"][0][1]] += [0.0, 0.0, 1.0]
    theory[m.key] = {"coords": x}
    entry = _build_with(monkeypatch, [], refs, theory)
    assert entry["pool"] == ["ammonia"] and "C-O" not in entry["classes"]
    assert "glycolaldehyde left out" in entry["calibration_left_out"]


def test_the_builder_refuses_a_held_out_molecule(monkeypatch):
    held = next(m for m in VALIDATION_SET if m.equilibrium_reference_quality() == "ok")
    x = held.geometry if held.equilibrium_geometry is None else held.equilibrium_geometry
    with pytest.raises(SystemExit, match=held.key):
        _build_with(monkeypatch, [], [held], {held.key: {"coords": np.asarray(x)}})
