"""The six molecules of the blind test (dev/blind_references.py): published numbers, sites, and that
nothing which was calibrated or chosen has seen them. The published values below are the second
reader's, typed from the page images, not copied from the entries."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
for p in (_ROOT / ".github", _ROOT, _ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import dev.blind_references as BL  # noqa: E402
import dev.monofluoro_references as REF  # noqa: E402
import dev.validation_references as VAL  # noqa: E402
from backend.spectral.centrifugal_distortion import rotational_constants_mhz

BY_KEY = {m.key: m for m in BL.BLIND_SET}
PUBLISHED = {
    # Bonah et al. 2025, Appendix D; the source prints half of C2-C1-C5 and H-C1-H's supplement (51.541, 126.710).
    "cyclopentadiene": {"C1-C2": 1.49906, "C2=C3": 1.34635, "C2-H": 1.07865, "C3-H": 1.07907, "C1-H": 1.09441,
                        "C1-C2=C3": 109.330, "C1-C2-H": 124.01, "C2=C3-H": 126.082, "C2-C1-C5": 103.082, "H-C1-H": 106.580},
    # Mueller et al. 2021, Table 5, ae-MP2 corrections.
    "cyclopropenone": {"C1=O": 1.2005, "C1-C2": 1.4287, "C2=C3": 1.34468, "C2-H": 1.0785, "C1-C2-H": 153.73},
    # Smith 2023, Table 6.4.
    "methacrylonitrile": {"C1=C2": 1.3368, "C2-C3": 1.5001, "C2-C4": 1.4396, "C4-N": 1.1576, "C1-H6": 1.0795, "C1-H7": 1.0801,
                          "C3-H8": 1.0865, "C3-H9/H10": 1.0888, "C3-C2=C1": 124.575, "C1=C2-C4": 119.215, "C2-C4-N": 177.997,
                          "C2=C1-H6": 121.337, "C2=C1-H7": 120.242, "C2-C3-H8": 110.179, "C2-C3-H9/H10": 110.581},
    # Penocchio et al. 2015, SI Table S2, B2PLYP corrections.
    "peroxyformic_acid": {"C-H": 1.0905, "C=O": 1.2015, "C-O": 1.3368, "O-O": 1.4390, "O-H": 0.9720, "H-C-O": 108.72,
                          "O=C-O": 124.32, "C-O-O": 110.31, "O-O-H": 100.78},
    # Gottlieb et al. 1993, p. 4484.
    "propadienylidene": {"C-H": 1.08276, "C1=C2": 1.32834, "C2=C3": 1.29103, "H-C-H": 117.643},
    # Ceselin et al. 2021, SI Table S1.
    "pyruvic_acid": {"C4=O1": 1.1980, "C5=O3": 1.2115, "C4-O2": 1.3311, "C4-C5": 1.5382, "C5-C6": 1.4898, "O2-H9": 0.9678,
                     "C6-H7": 1.0902, "C6-H8": 1.0819, "C4-C5=O3": 117.75, "C5-C4=O1": 122.87, "C5-C4-O2": 112.81,
                     "C4-C5-C6": 116.93, "C4-O2-H9": 106.39, "C5-C6-H7": 109.26, "C5-C6-H8": 110.19},
}
CONSTANTS = {"cyclopentadiene": 27, "cyclopropenone": 17, "methacrylonitrile": 96, "peroxyformic_acid": 24, "propadienylidene": 18,
             "pyruvic_acid": 33}


def _constants(mol, subs):
    m = np.asarray(mol.masses, float).copy()
    for i, v in subs.items():
        m[int(i)] = v
    return np.asarray(rotational_constants_mhz(mol.geometry, m), float)


def test_the_list_is_the_one_fixed_beforehand():
    assert list(BY_KEY) == list(PUBLISHED) == list(BL.ENTRIES)
    assert set(BL.COARSE) == {k for k, m in BY_KEY.items() if (m.geometry_re_uncertainty_ma or 0) >= 1.0}
    assert {k: m.n_observables for k, m in BY_KEY.items()} == CONSTANTS


def test_nothing_calibrated_or_chosen_has_seen_them():
    import paper_benchmark as pb
    levels = json.loads((_ROOT / ".github" / "backend" / "spectral" / "data" / "bond_offsets_by_level.json").read_text())["levels"]
    pools = [set(v["pool"]) for v in levels.values()]
    assert pools and all(len(p) > 20 for p in pools)
    seen = set().union(*pools) | {m.key for m in REF.CALIBRATION_ONLY} | {m.key for m in VAL.VALIDATION_SET}
    assert seen and not seen & set(BY_KEY)
    assert not set(BY_KEY) & set(sum(pb.GROUPS.values(), []))
    # nor under another name: no molecule of the validation set has the same atoms
    formula = lambda m: tuple(sorted(m.elems))  # noqa: E731
    assert not {formula(m) for m in VAL.VALIDATION_SET} & {formula(m) for m in BL.BLIND_SET}


@pytest.mark.parametrize("mol", BL.BLIND_SET, ids=lambda m: m.key)
def test_the_geometry_is_the_published_structure(mol):
    got = mol.internal_coordinates(mol.geometry)
    for name, value in PUBLISHED[mol.key].items():
        assert got[name] == pytest.approx(value, abs=1e-7), name
    assert mol.structure_type == "r_e" and mol.equilibrium_geometry is mol.geometry
    assert {n for n in PUBLISHED[mol.key]} >= set(mol.bonds) - {"C3-C4"}       # that one is not printed


@pytest.mark.parametrize("mol", BL.BLIND_SET, ids=lambda m: m.key)
def test_every_species_sits_just_off_its_rigid_constants(mol):
    """As for the validation set: B0 is within the size of a vibrational correction of the rigid value."""
    assert not mol.species[0].subs
    for sp in mol.species:
        b, calc = np.array([np.nan if v is None else v for v in sp.abc_mhz], float), _constants(mol, sp.subs)
        assert np.nanmax(np.abs(b / calc - 1)) < 0.015, sp.label


@pytest.mark.parametrize("mol", BL.BLIND_SET, ids=lambda m: m.key)
def test_each_heavy_atom_label_is_the_best_site(mol):
    """A substituted heavy atom explains the shift from the parent better than any other atom of its element. The validation
    set's fixed line (0.075%) does not serve here: peroxyformic acid's 18O species miss by 0.09-0.10% at the right site."""
    parent, base = np.asarray(mol.species[0].abc_mhz, float), _constants(mol, {})
    tried = 0
    for sp in mol.species[1:]:
        if len(sp.subs) != 1 or abs(next(iter(sp.subs.values())) - REF.M_D) < 1e-6:
            continue
        (i, mass), = sp.subs.items()
        b = np.array([np.nan if v is None else v for v in sp.abc_mhz], float)
        miss = {j: np.nanmax(np.abs((b - parent) - (_constants(mol, {j: mass}) - base)) / parent)
                for j, e in enumerate(mol.elems) if e == mol.elems[i]}
        # an atom that symmetry makes equivalent gives the same constants, so it ties
        best = min(miss.values())
        assert miss[i] <= best + 1e-9 and miss[i] < 1.1e-3, (sp.label, miss)
        tried += 1
    assert tried >= (0 if mol.key == "propadienylidene" else 1)


def test_the_constants_that_were_held_fixed_are_not_data():
    o18 = next(sp for sp in BY_KEY["cyclopropenone"].species if sp.label == "18O")
    assert o18.abc_mhz == (None, 7344.8771, 5967.5319) and o18.component_indices == [1, 2]
    assert o18.measured_sigma_mhz == (None, 0.0003, 0.0003)
    assert all(None not in sp.abc_mhz for m in BL.BLIND_SET for sp in m.species if sp is not o18)


def test_species_left_out_by_their_authors_are_not_scored():
    raw = {sp["label"] for sp in BL.ENTRIES["methacrylonitrile"]["species"]}
    kept = {sp.label for sp in BY_KEY["methacrylonitrile"].species}
    assert raw - kept == {"[1,1,3,3,3-2H, 4-13C]", "[1,1,3,3,3-2H, 15N]"} and len(kept) == 32


def test_the_stated_uncertainties_are_read_as_the_sources_state_them():
    assert {k: m.geometry_re_uncertainty_ma for k, m in BY_KEY.items()} == {
        "cyclopentadiene": 0.35, "cyclopropenone": 1.2, "methacrylonitrile": 0.4, "peroxyformic_acid": 0.3, "propadienylidene": 1.0,
        "pyruvic_acid": None}


@pytest.mark.parametrize("module", BL.ENTRY_MODULES, ids=lambda m: m.ENTRY["key"])
def test_masses_and_provenance(module):
    shared = [n for n in dir(module) if n.startswith("M_") and hasattr(REF, n)]
    assert shared and all(getattr(module, n) == getattr(REF, n) for n in shared)
    defined = {float(getattr(module, n)) for n in dir(module) if n.startswith("M_")}
    assert all(float(v) in defined for sp in module.ENTRY["species"] for v in sp["subs"].values())
    assert json.loads(Path(module.__file__).with_name(Path(module.__file__).stem + ".numbers.json").read_text(encoding="utf-8"))
