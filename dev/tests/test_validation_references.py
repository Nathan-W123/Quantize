"""The validation set (dev/validation_references.py, D-154).

These molecules score the engine on data no default or calibration here has
seen, so a transcription slip in them would read as an engine error. The tests
check what can be checked without the sources: the geometry reproduces the
published parameters, each species' rigid-rotor constants at that geometry sit
a fraction of a percent from its measured B0 (a wrong substitution site moves
them by percents), the masses agree with the benchmark module, the reference
bar is read at 1-sigma, and the set never enters the offsets pool.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

from backend.spectral.centrifugal_distortion import rotational_constants_mhz

import dev.monofluoro_references as REF
import dev.validation_references as VAL

#: The published parameters, typed from the sources' own lines (the entry
#: modules quote them): Angstrom and degrees.
PUBLISHED = {
    # Penocchio et al. 2016, Table 3, rSE_e B2PLYP/VTZ.
    "formaldehyde": {"C=O": 1.2047, "C-H": 1.1008, "H-C-O": 121.61},
    # Muller et al. 2019, Table 7, reSE (CCSD(T)), in pm there.
    "thioformaldehyde": {"C=S": 1.60909, "C-H": 1.08531, "H-C-S": 121.758},
    # Smith et al. 2023, Table IV, re SE this work.
    "ketene": {"C1=C2": 1.31218, "C1=O": 1.16064, "C2-H": 1.07593,
               "C1=C2-H": 119.086, "O=C1=C2": 180.0},
    # Flaud & Lafferty 1993 via Demaison 2007, 143.078 pm.
    "sulfur_dioxide": {"S-O": 1.43078, "O-S-O": 119.330},
    # Heim et al. 2020, Table IV, r_e^SE CCSD(T); C2...C5 is checked apart,
    # since it is a cross-ring distance and not in the bonds.
    "pyrimidine": {"C2-N1": 1.33333, "C4-C5": 1.38675, "C2-H": 1.08165,
                   "C4-H": 1.08224, "C5-H": 1.07929, "N1-C2-H": 116.332,
                   "C4-C5-H": 121.665, "C5-C4-H": 121.261},
    # Esselman et al. 2025, Table IV, r_e^SE (46 isotopologues), the eight
    # independent parameters; r(C3-C4) 1.4222 is dependent (checked to its
    # printed rounding below).
    "thiophene": {"S1-C2": 1.7104, "C2-C3": 1.3658, "C2-H": 1.0770, "C3-H": 1.0786,
                  "S1-C2-C3": 111.600, "S1-C2-H": 120.087, "C2-C3-H": 123.413,
                  "C2-S1-C5": 92.056},
    # Esselman et al. 2021, Table IV, r_e^SE CCSD(T)/cc-pCVTZ, 24 isotopologues,
    # the thirteen independent parameters; r(C2-N3) 1.30062 is dependent
    # (checked to its printed rounding below).
    "thiazole": {"C4-C5": 1.36182, "S1-C5": 1.70977, "C5-H": 1.07679, "C4-H": 1.07778,
                 "N3-C4": 1.37334, "S1-C2": 1.71963, "C2-H": 1.07909,
                 "S1-C5-C4": 109.713, "C4-C5-H": 128.793, "C5-C4-H": 124.971,
                 "N3-C4-C5": 115.754, "C2-S1-C5": 89.219, "S1-C2-H": 120.65},
    # Demaison et al. 2007 via Piccardo et al. 2015, Table 4, trans-formic
    # acid, reSE Literature.
    "formic_acid": {"C-H": 1.0920, "C=O": 1.1980, "C-O": 1.3406, "O-H": 0.9662,
                    "H-C=O": 125.04, "O-C=O": 124.83, "C-O-H": 106.97},
    # Csaszar et al. 2015 via Piccardo et al. 2015, Table 4, aziridine, reSE
    # Literature, the ten independent parameters.
    "aziridine": {"C-N": 1.47013, "C-C": 1.47703, "N-H": 1.01279, "C-Hcis": 1.08099,
                  "C-Htrans": 1.07971, "C-N-H": 109.376, "N-C-Hcis": 118.28,
                  "N-C-Htrans": 114.46, "C-C-Hcis": 117.829, "C-C-Htrans": 119.538},
    # Piccardo et al. 2015, Table 1, trans-acrolein, reSE CCSD(T).
    "acrolein": {"C1-C2": 1.4702, "C2=C3": 1.3354, "C1=O": 1.2103, "C1-H": 1.1048,
                 "C2-H": 1.0814, "C3-Hcis": 1.0825, "C3-Htrans": 1.0795,
                 "C1-C2=C3": 120.18, "O=C1-C2": 124.02, "C2-C1-H": 115.08,
                 "C3=C2-H": 122.78, "C2=C3-Hcis": 120.46, "C2=C3-Htrans": 122.10},
    # Vogt et al. 2011 via Piccardo et al. 2015, Table 4, maleic anhydride,
    # reSE Literature, the eight independent parameters; the three other
    # angles are dependent (within 0.0026 deg of print, checked below).
    "maleic_anhydride": {"C1=C2": 1.3324, "C2-C3": 1.4849, "C3-O4": 1.3848, "C3=O7": 1.1894,
                         "C1-H": 1.0765, "C3-O4-C5": 108.52, "C2-C3=O7": 129.67,
                         "C1=C2-H": 129.90},
    # Zdanovskaia et al. 2025, Table 4, r_e^SE this work (32 isotopologues),
    # the independent parameters that are bonds or angles; R C4...N (cross-
    # ring) and the dependent N-C2, C6-N-C2, N-C2-C3 are checked below.
    "pyridine": {"C2-H": 1.0821, "C3-H": 1.0801, "C4-H": 1.0806, "C2-C3": 1.3905,
                 "C3-C4": 1.3883, "C2-C3-C4": 118.544, "C3-C2-H": 120.316,
                 "C4-C3-H": 121.332, "C3-C4-H": 120.778},
    # Esselman et al. 2023, Table 2, reSE this work (11 isotopologues); D6h,
    # so every angle is 120 by symmetry, not a printed parameter.
    "benzene": {"C-C": 1.39134, "C-H": 1.08093, "C-C-C": 120.0, "C-C-H": 120.0},
    # Mehalko et al. 2026, Table 4, reSE(final) (44 isotopologues), the eight
    # independent parameters; R C3-C4 and three angles are dependent
    # (checked below).
    "furan": {"O-C2": 1.3595, "C2-C3": 1.3547, "C2-H": 1.0736, "C3-H": 1.0749,
              "O-C2-C3": 110.720, "O-C2-H": 115.868, "C2-C3-H": 126.352,
              "C2-O-C5": 106.576},
    # Styers et al. 2026, Table 3, reSE current work (10 isotopologues), the
    # independent bonds and angles; the dihedral H-C2-C1-O 74.3331 and the
    # dependent C2-C3, H-C2-H are checked below.
    "cyclopropanone": {"C1-O": 1.19630, "C1-C2": 1.46566, "C2-H": 1.080539,
                       "C2-C1-O": 147.5910, "C1-C2-H": 118.5637},
    # Bunn et al. 2022, Table 6, r_e^SE CCSD(T)/cc-pCVTZ (25 isotopologues),
    # the thirteen independent parameters; R N4-C5 is not printed.
    "triazole_124": {"C3-H": 1.0752, "C5-H": 1.0753, "N1-H": 1.0031, "C3-N2": 1.3208,
                     "N1-C5": 1.3430, "N4-C3": 1.3605, "N1-N2": 1.3513,
                     "N2-C3-H": 121.431, "N4-C5-H": 126.566, "N2-N1-H": 120.099,
                     "N1-N2-C3": 101.727, "N2-N1-C5": 110.406, "N2-C3-N4": 115.333},
    # Esselman et al. 2026, Table 5, reSE(final) CCSD(T)/cc-pCVTZ (recommended,
    # 30 isotopologues), the thirteen independent parameters; the dependent
    # N-C4, C2-N-C4 and N-C4-C5 are checked below.
    "oxazole": {"O-C2": 1.3512, "O-C5": 1.3667, "C2-N": 1.2885, "C4-C5": 1.3491,
                "C2-H": 1.0746, "C4-H": 1.0740, "C5-H": 1.0724, "C5-O-C2": 103.955,
                "N-C2-O": 115.067, "C4-C5-O": 108.088, "O-C2-H": 116.758,
                "O-C5-H": 116.864, "C5-C4-H": 129.045},
    # Owen et al. 2022, Table III, r_e^SE cc-pCV5Z (14 isotopologues), the five
    # independent parameters (trans; checked below).
    "hydrazoic_acid": {"H-N1": 1.01584, "N1-N2": 1.24178, "N2-N3": 1.13068,
                       "H-N1-N2": 109.118, "N1-N2-N3": 171.497},
    # Vogt et al. 2014 via Piccardo et al. 2015, Table 4, dimethyl ether, reSE
    # Literature, the seven independent parameters (C-O-C-Hplane is 180).
    "dimethyl_ether": {"C-O": 1.40660, "C-Hplane": 1.0865, "C-Hout": 1.09506,
                       "C-O-C": 111.100, "O-C-Hplane": 107.515, "O-C-Hout": 111.191},
}


def _offsets_pct(mol, sp, subs=None):
    masses = np.asarray(mol.masses, dtype=float).copy()
    for i, m in (sp.subs if subs is None else subs).items():
        masses[int(i)] = m
    calc = np.asarray(rotational_constants_mhz(mol.geometry, masses), dtype=float)
    return 100.0 * (np.asarray(sp.abc_mhz, dtype=float) - calc) / calc


def _bench():
    import importlib.util as iu
    spec = iu.spec_from_file_location(
        "accbench_val", str(_ROOT / "scripts" / "accuracy_upgrades_benchmark.py"))
    mod = iu.module_from_spec(spec)
    saved = sys.argv
    try:
        sys.argv = ["accbench_val"]
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(mod)
    finally:
        sys.argv = saved
    return mod


def test_the_set_is_the_verified_molecules():
    assert [m.key for m in VAL.VALIDATION_SET] == list(PUBLISHED)
    assert set(VAL.ENTRIES) == set(PUBLISHED)


@pytest.mark.parametrize("mol", VAL.VALIDATION_SET, ids=lambda m: m.key)
def test_the_geometry_is_the_published_structure(mol):
    got = mol.internal_coordinates(mol.geometry)
    for name, value in PUBLISHED[mol.key].items():
        assert got[name] == pytest.approx(value, abs=1e-9), name
    assert mol.structure_type == "r_e"
    assert mol.equilibrium_geometry is mol.geometry


def test_pyrimidine_cross_ring_distance_and_ring_closure():
    x = VAL.PYRIMIDINE.geometry
    assert np.linalg.norm(x[4] - x[1]) == pytest.approx(2.65395, abs=1e-9)
    # Planar, and the six ring angles sum to 720 deg.
    assert np.ptp(x[:, 1]) < 1e-12
    ang = VAL.PYRIMIDINE.internal_coordinates(x)
    ring = (ang["N1-C2-N3"] + ang["C4-C5-C6"] + 2 * ang["C2-N1-C6"] + 2 * ang["N1-C6-C5"])
    assert ring == pytest.approx(720.0, abs=1e-9)
    assert "C2...C5" not in VAL.PYRIMIDINE.bonds


def test_thiophene_dependent_parameters_come_out_as_printed():
    got = VAL.THIOPHENE.internal_coordinates(VAL.THIOPHENE.geometry)
    assert got["C3-C4"] == pytest.approx(1.4222, abs=0.5e-4)
    assert got["C3-C2-H"] == pytest.approx(128.313, abs=0.5e-3)
    assert got["C4-C3-H"] == pytest.approx(124.215, abs=0.5e-3)
    assert got["C2-C3-C4"] == pytest.approx(112.372, abs=0.5e-3)


def test_thiazole_dependent_parameters():
    # r(C2-N3) closes the ring: its printed 1.30062 comes out to the rounding.
    # Five other footnote-b values of the same column do not (the paper's own
    # inconsistency, recorded in the entry); the bond is what is scored.
    got = VAL.THIAZOLE.internal_coordinates(VAL.THIAZOLE.geometry)
    assert got["C2-N3"] == pytest.approx(1.30062, abs=1e-5)
    x = VAL.THIAZOLE.geometry
    assert np.ptp(x[:, 2]) < 1e-12
    ring = got["C2-S1-C5"] + got["S1-C2-N3"] + got["C2-N3-C4"] + got["N3-C4-C5"] + got["S1-C5-C4"]
    assert ring == pytest.approx(540.0, abs=1e-9)
    assert len(VAL.THIAZOLE.species) == 24


def test_formic_acid_is_the_trans_conformer():
    # trans-HCOOH: H-C-O-H at 180 deg, so the hydroxyl H sits on the carbonyl
    # O's side of the C-O line (O=C-O-H at 0).
    x = VAL.FORMIC_ACID.geometry
    c, o1, o2, h2 = x[0], x[1], x[2], x[4]
    n = np.array([0.0, 0.0, 1.0])
    side = lambda p: np.sign(np.cross(o2 - c, p - c) @ n)  # noqa: E731
    assert side(o1) == side(h2) != 0
    assert len(VAL.FORMIC_ACID.species) == 11


def test_aziridine_ring_angles_and_scored_species():
    got = VAL.AZIRIDINE.internal_coordinates(VAL.AZIRIDINE.geometry)
    assert got["C-N-C"] == pytest.approx(60.311, abs=0.5e-3)
    assert got["N-C-C"] == pytest.approx(59.845, abs=0.5e-3)
    labels = [sp.label for sp in VAL.AZIRIDINE.species]
    assert "15ND" not in labels and len(labels) == 7
    raw = {sp["label"]: sp for sp in VAL.ENTRIES["aziridine"]["species"]}
    # Why 15ND is out: its printed A0 exceeds ND's, and adding mass at N can
    # only lower every rotational constant.
    assert raw["15ND"]["abc_mhz"][0] > raw["ND"]["abc_mhz"][0]
    # 'cis' H are on H(N)'s side of the ring plane.
    x = VAL.AZIRIDINE.geometry
    assert x[3, 2] > 0 and x[4, 2] > 0 and x[6, 2] > 0 and x[5, 2] < 0 and x[7, 2] < 0


def test_acrolein_mean_inertial_defect_is_the_printed_one():
    # Piccardo et al. 2015 Table 1 prints the mean ground-state defect of the
    # nine species it fitted, -0.01588 u A^2; a slip in any one constant's
    # last digits would move it.
    k = 505379.009
    d = [k / sp.abc_mhz[2] - k / sp.abc_mhz[0] - k / sp.abc_mhz[1] for sp in VAL.ACROLEIN.species]
    assert len(d) == 9
    assert np.mean(d) == pytest.approx(-0.01588, abs=5e-6)


def _dihedral(x, i, j, k, l):
    b0, b1, b2 = x[i] - x[j], x[k] - x[j], x[l] - x[k]
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - np.dot(b0, b1) * b1, b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def test_dimethyl_ether_dihedrals_and_methyl_labels():
    mol = VAL.DIMETHYL_ETHER
    x = np.asarray(mol.geometry, dtype=float)
    # The printed C-O-C-Hout 60.542 deg; Hplane anti to the other carbon.
    assert abs(_dihedral(x, 2, 0, 1, 4)) == pytest.approx(60.542, abs=1e-9)
    assert abs(_dihedral(x, 2, 0, 1, 3)) == pytest.approx(180.0, abs=1e-9)
    # The 1.6% line is needed (B of the parent is past 1.5%) and not used up.
    offs = np.array([_offsets_pct(mol, sp) for sp in mol.species])
    assert np.max(np.abs(offs[:, 1])) > 1.5
    assert np.max(np.abs(offs)) < 1.55
    # A deuterium put on the other kind of methyl hydrogen misses by far more.
    sp = next(s for s in mol.species if s.label == "CD3OCH2Dp")
    assert set(sp.subs) == {3, 6, 7, 8}
    wrong = {4: sp.subs[3], 6: sp.subs[6], 7: sp.subs[7], 8: sp.subs[8]}
    assert np.max(np.abs(_offsets_pct(mol, sp, wrong))) > 5.0


def test_thiophene_scores_the_2021_constants_of_the_species_its_structure_used():
    from dev.validation_molecules import thiophene
    assert len(thiophene.SPECIES_2021_S) == 26
    left_out = {s["label"] for s in thiophene.SPECIES_2021_S if not s["used_in_re_SE_2021"]}
    assert left_out == {"[2,3,4,5-2H, 34S]", "[3-2H, 33S]"}
    assert len(VAL.THIOPHENE.species) == 24
    assert all(sp.measured_sigma_mhz is not None for sp in VAL.THIOPHENE.species)
    # The 2025 set, kept for reference, prints no uncertainties at all.
    assert all(s["measured_sigma_mhz"] is None for s in thiophene.SPECIES)


@pytest.mark.parametrize("mol", VAL.VALIDATION_SET, ids=lambda m: m.key)
def test_every_species_sits_just_off_its_rigid_constants(mol):
    # B0 differs from the r_e rigid-rotor constant by the vibrational
    # correction, 0.2-1.2% on these molecules. A mistyped digit, or most
    # substitutions on the wrong atom, move it by percents and fail here; a
    # swap along the symmetry axis can stay inside (pyrimidine's C2/C5 and
    # H2/H5: 0.72-1.27%), which the isotope-shift test below catches for heavy
    # atoms. For the planar ones the inertial defect is small and positive:
    # 0.03-0.14 u A^2 here, the lowest pyrimidine's [2,4-2H] at 0.0287, as its
    # source prints. Aziridine's four out-of-plane H give -8 to -12.
    assert not mol.species[0].subs, "the parent comes first"
    for sp in mol.species:
        off = _offsets_pct(mol, sp)
        # Dimethyl ether's two methyl torsions give it the set's largest
        # corrections: B is 1.50-1.52% off on three species, which its source's
        # own correction column gives too (B: 152.569 MHz on 10056.509).
        line = 1.6 if mol.key == "dimethyl_ether" else 1.5
        assert np.all(np.abs(off) < line), (sp.label, off)
        inertia = 505379.009 / np.asarray(sp.abc_mhz, dtype=float)
        defect = inertia[2] - inertia[0] - inertia[1]
        x = np.asarray(mol.geometry, dtype=float)
        if mol.key == "acrolein":
            # Planar, but its low-frequency torsion makes the ground-state
            # defect slightly negative: -0.0075 to -0.022, mean -0.0159 against
            # the source's printed mean -0.01588.
            assert -0.03 < defect < 0.0, (sp.label, defect)
        elif mol.key == "maleic_anhydride":
            # Planar, ground-state defects slightly negative too: -0.0064 to
            # -0.0111 over its ten species; the source's r0 column prints a
            # negative mean (-0.00800; these constants give -0.00821).
            assert -0.02 < defect < 0.0, (sp.label, defect)
        elif np.linalg.svd(x - x.mean(axis=0), compute_uv=False)[-1] < 1e-9:   # planar
            assert 0.01 < defect < 0.2, (sp.label, defect)
        else:   # aziridine, dimethyl ether: out-of-plane hydrogens, a large negative defect
            assert defect < -1.0, (sp.label, defect)


def _shift_error_pp(mol, sp, subs):
    """Largest |observed - calculated| isotope shift from the parent, as a
    percentage of the parent's constant. The vibrational part of B0 nearly
    cancels in a heavy-atom shift, so a right site leaves almost nothing."""
    parent = mol.species[0]
    dobs = np.asarray(sp.abc_mhz, float) - np.asarray(parent.abc_mhz, float)
    masses = np.asarray(mol.masses, dtype=float)
    sub = masses.copy()
    for i, m in subs.items():
        sub[int(i)] = m
    dcal = (np.asarray(rotational_constants_mhz(mol.geometry, sub), float)
            - np.asarray(rotational_constants_mhz(mol.geometry, masses), float))
    return float(np.max(np.abs(dobs - dcal) / np.asarray(parent.abc_mhz, float)) * 100)


#: One line for both heavy-atom shift tests: right sites below it, every
#: wrong site above it. 0.075 sits between the set's largest right site
#: (0.063, H2C18O) and its nearest wrong site (0.088, pyridine [3-13C] on C2);
#: it was 0.15 before pyridine, whose ortho and meta carbons are that close.
SHIFT_LINE_PP = 0.075


def _heavy_atom_species(mol):
    return [sp for sp in mol.species[1:]
            if all(abs(m - REF.M_D) > 1e-6 for m in sp.subs.values())]


@pytest.mark.parametrize("mol", VAL.VALIDATION_SET, ids=lambda m: m.key)
def test_heavy_atom_isotope_shifts_match_their_sites(mol):
    # Right sites: at most 0.063 percentage points of the parent's constant
    # on this set (H2C18O); the nearest wrong site is 0.088 (pyridine's
    # [3-13C] on C2; before pyridine it was pyrimidine's [5-13C] on C2,
    # 0.298, and the line was 0.15). Deuterium is left out: H/D changes the
    # vibrational averaging itself (D2CO 0.79 at the right site), so its
    # shifts cannot tell an axis swap of an H site; the independent re-read
    # checked those (pyridine's from its equilibrium constants: wrong
    # placements >= 2.5 MHz, right <= 0.13 MHz).
    heavy = _heavy_atom_species(mol)
    if not heavy:
        # Benzene: every species is a deuterium substitution; its placements
        # are tested by test_benzene_deuterium_placements_and_parent.
        pytest.skip(f"{mol.key}: no heavy-atom species")
    for sp in heavy:
        assert _shift_error_pp(mol, sp, sp.subs) < SHIFT_LINE_PP, sp.label


def test_every_heavy_atom_wrong_site_fails_the_shift_test():
    # The premise of the test above, over every single-site heavy-atom
    # species that has a non-equivalent atom of its element to be put on.
    tried = 0
    for mol in VAL.VALIDATION_SET:
        masses = np.asarray(mol.masses, dtype=float)
        for sp in _heavy_atom_species(mol):
            if len(sp.subs) != 1:
                continue
            (i, mass), = sp.subs.items()
            right = rotational_constants_mhz(mol.geometry, np.where(np.arange(len(masses)) == i, mass, masses))
            for j, el in enumerate(mol.elems):
                if j == i or el != mol.elems[i]:
                    continue
                moved = np.where(np.arange(len(masses)) == j, mass, masses)
                if np.allclose(rotational_constants_mhz(mol.geometry, moved), right, rtol=1e-9):
                    continue                      # a symmetry-equivalent atom
                tried += 1
                assert _shift_error_pp(mol, sp, {j: mass}) > SHIFT_LINE_PP, (mol.key, sp.label, j)
    assert tried >= 10


def test_a_wrong_substitution_site_would_fail_that_check():
    # The premise of the test above: ketene's [1-13C] put on C2 instead of C1.
    sp = VAL.KETENE.species[1]
    assert sp.label == "[1-13C]" and set(sp.subs) == {0}
    right = _offsets_pct(VAL.KETENE, sp)
    wrong = _offsets_pct(VAL.KETENE, sp, {1: sp.subs[0]})
    assert np.all(np.abs(right) < 1.5)
    assert np.max(np.abs(wrong)) > 1.5


@pytest.mark.parametrize("module", VAL.ENTRY_MODULES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_shared_masses_are_the_benchmark_modules(module):
    shared = [n for n in dir(module) if n.startswith("M_") and hasattr(REF, n)]
    assert shared, "every entry uses some of the module's masses"
    for name in shared:
        assert getattr(module, name) == getattr(REF, name), name
    # Every substituted mass is one the entry module defines, so none is typed
    # inline.
    defined = {float(getattr(module, n)) for n in dir(module) if n.startswith("M_")}
    for sp in module.ENTRY["species"]:
        for mass in sp["subs"].values():
            assert float(mass) in defined, (sp["label"], mass)


@pytest.mark.parametrize("module", VAL.ENTRY_MODULES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_each_entry_has_its_provenance_file(module):
    path = Path(module.__file__).with_name(Path(module.__file__).stem + ".numbers.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data, path.name


def test_every_reference_passes_the_bar_at_one_sigma():
    # D-155: the 0.5 mA bar is a 1-sigma figure. Ketene's source quotes
    # 2-sigma (0.69 mA), which would fail it; halved it passes. Pyrimidine's
    # 2-sigma 0.45 passes either way.
    for mol in VAL.VALIDATION_SET:
        assert mol.equilibrium_reference_quality() == "ok", mol.key
    assert VAL.ENTRIES["ketene"]["geometry_re_uncertainty_ma"] == 0.69
    assert VAL.KETENE.geometry_re_uncertainty_ma == pytest.approx(0.345)
    assert VAL.ENTRIES["pyrimidine"]["geometry_re_uncertainty_ma"] == 0.45
    assert VAL.PYRIMIDINE.geometry_re_uncertainty_ma == pytest.approx(0.225)
    assert VAL.ENTRIES["thiophene"]["geometry_re_uncertainty_ma"] == 0.3
    assert VAL.THIOPHENE.geometry_re_uncertainty_ma == pytest.approx(0.15)
    assert VAL.ENTRIES["thiazole"]["geometry_re_uncertainty_ma"] == 0.9
    assert VAL.THIAZOLE.geometry_re_uncertainty_ma == pytest.approx(0.45)
    # Formic acid's source states no level; its printed (1) is kept as is.
    assert VAL.FORMIC_ACID.geometry_re_uncertainty_ma == 0.1
    assert VAL.AZIRIDINE.geometry_re_uncertainty_ma == 0.13
    assert VAL.ACROLEIN.geometry_re_uncertainty_ma == 0.1
    # Maleic anhydride's printed (5) on two bonds, level unstated, read at
    # 1-sigma: exactly on the bar.
    assert VAL.MALEIC_ANHYDRIDE.geometry_re_uncertainty_ma == 0.5
    assert VAL.ENTRIES["pyridine"]["geometry_re_uncertainty_ma"] == 0.2
    assert VAL.PYRIDINE.geometry_re_uncertainty_ma == pytest.approx(0.1)
    # Benzene's (10) on C-H is 2-sigma (Table 2 footnote b).
    assert VAL.ENTRIES["benzene"]["geometry_re_uncertainty_ma"] == 0.1
    assert VAL.BENZENE.geometry_re_uncertainty_ma == pytest.approx(0.05)
    # T-160's three, all 2-sigma as printed.
    assert VAL.ENTRIES["furan"]["geometry_re_uncertainty_ma"] == 0.3
    assert VAL.FURAN.geometry_re_uncertainty_ma == pytest.approx(0.15)
    assert VAL.ENTRIES["cyclopropanone"]["geometry_re_uncertainty_ma"] == 0.35
    assert VAL.CYCLOPROPANONE.geometry_re_uncertainty_ma == pytest.approx(0.175)
    assert VAL.ENTRIES["triazole_124"]["geometry_re_uncertainty_ma"] == 0.9
    assert VAL.TRIAZOLE_124.geometry_re_uncertainty_ma == pytest.approx(0.45)
    # Hydrazoic acid's 2-sigma 0.56 mA (R N2-N3) would fail the bar; halved it passes.
    assert VAL.ENTRIES["hydrazoic_acid"]["geometry_re_uncertainty_ma"] == 0.56
    assert VAL.HYDRAZOIC_ACID.geometry_re_uncertainty_ma == pytest.approx(0.28)
    # Dimethyl ether's printed (2) on C-Hplane, level unstated, read at 1-sigma.
    assert VAL.DIMETHYL_ETHER.geometry_re_uncertainty_ma == 0.2
    assert 0.69 > REF.RE_REFERENCE_MAX_UNCERTAINTY_MA


def test_sulfur_dioxide_scores_only_its_species_with_stated_sigmas():
    labels = [sp.label for sp in VAL.SULFUR_DIOXIDE.species]
    assert labels == ["32S16O2", "33S16O2", "34S16O2"]
    assert all(sp.measured_sigma_mhz is not None for sp in VAL.SULFUR_DIOXIDE.species)
    raw = VAL.ENTRIES["sulfur_dioxide"]["species"]
    assert len(raw) == 19
    assert {sp["label"] for sp in raw if sp["measured_sigma_mhz"] is not None} == set(labels)


def test_a_missing_scored_species_is_an_error(monkeypatch):
    monkeypatch.setitem(VAL.SCORED_SPECIES, "sulfur_dioxide", ("32S16O2", "no-such-species"))
    with pytest.raises(KeyError, match="no-such-species"):
        VAL.reference_molecule(VAL.ENTRIES["sulfur_dioxide"])


def test_the_loader_copies_each_species_as_transcribed():
    for mol in VAL.VALIDATION_SET:
        raw = {sp["label"]: sp for sp in VAL.ENTRIES[mol.key]["species"]}
        for sp in mol.species:
            src = raw[sp.label]
            assert sp.abc_mhz == tuple(src["abc_mhz"])
            assert sp.decimals == tuple(src["decimals"])
            assert sp.subs == dict(src["subs"])
            sig = src["measured_sigma_mhz"]
            assert sp.measured_sigma_mhz == (None if sig is None else tuple(sig))


def test_the_set_never_enters_the_offsets_pool():
    b = _bench()
    pool = {m.key for m in b.benchmark_pool()} | {m.key for m in REF.CALIBRATION_ONLY}
    held_out = {m.key for m in b.scored_molecules("validation")}
    assert held_out == set(PUBLISHED)
    assert not (held_out & pool)
    # The default scored set is still the nine, unchanged.
    assert [m.key for m in b.scored_molecules("benchmark")] == [m.key for m in b.benchmark_pool()]
    assert len(b.benchmark_pool()) == 9
    assert b.table_order("benchmark") == b._TABLE_ORDER
    assert b.table_order("validation") == list(PUBLISHED)


def test_validation_rows_get_their_own_results_file():
    b = _bench()
    root = Path("/x")
    paths = {b.results_path(root, "hf_6-31g", ext, s)
             for ext in (True, False) for s in ("benchmark", "validation")}
    assert len(paths) == 4
    assert b.results_path(root, "hf_6-31g", True, "benchmark").name == "accuracy_upgrades_hf_6-31g.json"
    assert b.results_path(root, "hf_6-31g", True, "validation").name == \
        "accuracy_upgrades_hf_6-31g_validation.json"


def _run_script_import(argv, monkeypatch):
    # A fresh import of the benchmark AND of the scripts it imports, which
    # read sys.argv at import time too: a cached import would hide a clash
    # between their options and this one.
    import importlib.util as iu
    for name in [n for n in sys.modules if n.startswith("scripts.")]:
        monkeypatch.delitem(sys.modules, name)
    spec = iu.spec_from_file_location(
        "accbench_argv", str(_ROOT / "scripts" / "accuracy_upgrades_benchmark.py"))
    mod = iu.module_from_spec(spec)
    monkeypatch.setattr(sys, "argv", ["accbench_argv", *argv])
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    return mod


def test_scored_argument_is_checked(monkeypatch):
    with pytest.raises(SystemExit, match="scored= must be"):
        _run_script_import(["scored=validaton"], monkeypatch)


def test_scored_validation_parses_with_every_imported_script(monkeypatch):
    # scripts/monofluoro_benchmark.py reads set= at import; scored= must not
    # be one of the options it, or anything else imported, already takes.
    mod = _run_script_import(["method=hf", "basis=6-31g", "scored=validation"], monkeypatch)
    assert mod.SCORED_SET == "validation"
    assert [m.key for m in mod.scored_molecules()] == list(PUBLISHED)


def test_the_table_reads_the_validation_file(tmp_path, monkeypatch):
    b = _bench()
    row = {"theory_rms_ma": 9.0, "me_rms_ma": 6.0, "hybrid_rms_ma": 3.0, "code_vintage": "abc"}
    data = {"formaldehyde": {"base": row}}
    monkeypatch.setattr(b, "SCORED_SET", "validation")
    b.results_path(tmp_path, "hf_6-31g").write_text(json.dumps(data), encoding="utf-8")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        b.print_summary_table(None, tmp_path)
    out = buf.getvalue()
    assert "formaldehyde" in out and "vinyl fluoride" not in out
    assert "9.00  6.00    3.00" in out



def _run_validation_main(tmp_path, monkeypatch, pool_spy=None):
    """main() with scored=validation, every validation molecule already on file
    in the validation results file, the theory cache faked and fitting
    forbidden (helpers of test_calibration_references). Returns the keys the
    offsets pool was built from."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_calibration_references as TC
    from backend.spectral.bond_offsets import bond_classes_of
    b = TC._bench("scored=validation")
    pool = b.benchmark_pool()
    fake = {m.key: {"coords": np.asarray(m.geometry, float).tolist(),
                    "offsets": {c: [0.001] for c in bond_classes_of(m).values()}}
            for m in pool + list(REF.CALIBRATION_ONLY) + list(VAL.VALIDATION_SET)}
    seen = {}
    real_pool = b.offsets_pool

    def spy(theory, keys):
        seen["keys"] = list(keys)
        out = real_pool(theory, keys)
        return pool_spy(out) if pool_spy else out
    monkeypatch.setattr(b, "_ROOT", tmp_path)
    monkeypatch.setattr(b, "code_vintage", lambda: "test")
    monkeypatch.setattr(b, "theory_geometries", lambda mols: {m.key: fake[m.key] for m in mols})
    monkeypatch.setattr(b, "offsets_pool", spy)
    monkeypatch.setattr(b, "get_backend", lambda name: TC._NoQuantum)
    monkeypatch.setattr(b, "RUN_DIAGNOSTICS", False)
    configs = [c for c in ["base", "offsets", "elec", "lam", "all"] if c in b.CONFIGS]
    (tmp_path / "output").mkdir(parents=True)
    # Rows only in the validation file: reading any other file would find
    # none, and main() would start fitting, which _NoQuantum forbids.
    (tmp_path / "output" / "accuracy_upgrades_hf_6-31g_validation.json").write_text(json.dumps(
        {m.key: {c: {"code_vintage": "test"} for c in configs} for m in VAL.VALIDATION_SET}))
    with contextlib.redirect_stdout(io.StringIO()):
        b.main()
    return seen["keys"], [m.key for m in pool]


def test_main_scores_the_validation_set_from_the_unchanged_pool(tmp_path, monkeypatch):
    keys, nine = _run_validation_main(tmp_path, monkeypatch)
    # The pool is the nine plus the calibration entries (the faked cache puts
    # each at its reference shape, so all three are usable), exactly as a
    # default run builds it, and holds no validation molecule.
    assert keys == nine + [m.key for m in REF.CALIBRATION_ONLY]
    assert not set(keys) & set(PUBLISHED)


def test_main_refuses_a_pool_that_holds_a_validation_molecule(tmp_path, monkeypatch):
    def leak(pool):
        return {**pool, "formaldehyde": {"C-O": [0.001]}}
    with pytest.raises(SystemExit, match="validation molecules in the offsets pool"):
        _run_validation_main(tmp_path, monkeypatch, pool_spy=leak)


def test_bond_pair_spread_sees_what_the_averaged_score_cannot():
    """A ring broken antisymmetrically scores as well as an intact one on the
    symmetry-averaged bonds; bond_pair_spread_ma is the number that shows it
    (T-78: the offsets prior once broke pyrimidine's ring by 217 mA)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_calibration_references as TC
    b = TC._bench("scored=validation")
    mol = VAL.PYRIMIDINE
    ref = np.asarray(mol.geometry, dtype=float)
    assert b.bond_pair_spread_ma(mol, ref) < 1e-6
    # Lengthen one C-H of an equivalent pair, shorten its partner.
    (i, j), (k, m) = mol.bonds["C4-H"]
    broken = ref.copy()
    for (a, h), d in (((i, j), 0.01), ((k, m), -0.01)):
        u = broken[h] - broken[a]
        broken[h] = broken[a] + u * (1.0 + d / np.linalg.norm(u))
    assert b.rms_bond_error(mol, broken)[0] < 1e-6
    assert b.bond_pair_spread_ma(mol, broken) == pytest.approx(20.0, abs=1e-6)
    nan = broken.copy()
    nan[3] = np.nan
    assert np.isnan(b.bond_pair_spread_ma(mol, nan))


def test_shape_fields_see_a_fold_the_averaged_scores_cannot():
    """T-118: the offsets answers for pyrimidine, thiophene and thiazole were
    puckered 0.04-0.19 A out of plane while their averaged scores and pair
    spreads looked fine; structure_shape / shape_fields are what show it."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_calibration_references as TC
    b = TC._bench("scored=validation")
    mol = VAL.PYRIMIDINE
    ref = np.asarray(mol.geometry, dtype=float)
    flat = b.structure_shape(mol, ref)
    assert flat["aligned_rmsd_ma"] < 1e-6
    assert flat["point_group"] == "C2v"
    # Fold the ring: every atom 0.03 A off the plane, alternating sides.
    normal = np.linalg.svd(ref - ref.mean(axis=0))[2][-1]
    side = np.array([(-1.0) ** k for k in range(len(ref))])
    folded = ref + 0.03 * np.outer(side, normal)
    # The pair spread cannot see it (the fold keeps equivalent bonds equal
    # to well under the 0.022 mA a theory minimum shows) ...
    assert b.bond_pair_spread_ma(mol, folded) < 0.5
    # ... the shape fields do.
    shp = b.structure_shape(mol, folded)
    assert shp["aligned_rmsd_ma"] == pytest.approx(30.0, rel=0.05)
    assert b.group_order(shp["point_group"]) < b.group_order("C2v")
    rec = b.shape_fields(mol, ref, ref, ref, folded)
    assert rec["theory_minimum_point_group"] == "C2v"
    assert rec["hybrid_symmetry_lowered"] is True
    assert rec["theory"]["point_group"] == rec["me"]["point_group"] == "C2v"
    assert b.shape_fields(mol, ref, ref, ref, ref)["hybrid_symmetry_lowered"] is False
    broken = folded.copy()
    broken[2] = np.nan
    assert np.isnan(b.structure_shape(mol, broken)["aligned_rmsd_ma"])
    assert b.structure_shape(mol, broken)["point_group"] is None
    assert b.shape_fields(mol, ref, ref, ref, broken)["hybrid_symmetry_lowered"] is None


def test_shape_fields_score_against_r_e_where_one_is_published():
    """Ozone's r_e structure differs from its r_s reference, so the two RMSDs
    must differ; formyl fluoride has no published r_e and gets no such key."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_calibration_references as TC
    b = TC._bench("scored=validation")
    pool = {m.key: m for m in b.benchmark_pool()}
    oz = pool["ozone"]
    re_geom = np.asarray(oz.equilibrium_geometry, dtype=float)
    s = b.structure_shape(oz, re_geom)
    assert s["aligned_rmsd_ma_vs_re"] < 1e-6
    assert s["aligned_rmsd_ma"] == pytest.approx(b.aligned_rmsd(re_geom, oz.geometry) * 1000.0)
    assert s["aligned_rmsd_ma"] > 0.1
    ff = pool["formyl_fluoride"]
    assert getattr(ff, "equilibrium_geometry", None) is None
    assert "aligned_rmsd_ma_vs_re" not in b.structure_shape(ff, np.asarray(ff.geometry, dtype=float))


def test_a_fold_too_small_for_the_fitters_tolerance_is_still_flagged():
    """The fitter's own detection (0.05 A) sees a ring fold only from about
    0.025 A; the T-118 answers sat at 0.84-0.99 of that. Shape detection is
    ten times tighter, and still gives every reference its own group."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_calibration_references as TC
    from backend.symmetry import detect_symmetry
    b = TC._bench("scored=validation")
    mol = VAL.PYRIMIDINE
    ref = np.asarray(mol.geometry, dtype=float)
    normal = np.linalg.svd(ref - ref.mean(axis=0))[2][-1]
    side = np.array([(-1.0) ** k for k in range(len(ref))])
    small = ref + 0.004 * np.outer(side, normal)
    assert detect_symmetry(list(mol.elems), small)[0] == "C2v"   # the fitter's tolerance misses it
    assert b.shape_fields(mol, ref, ref, ref, small)["hybrid_symmetry_lowered"] is True
    for m in list(b.benchmark_pool()) + list(VAL.VALIDATION_SET):
        for x in (m.geometry, getattr(m, "equilibrium_geometry", None)):
            if x is None:
                continue
            x = np.asarray(x, dtype=float)
            assert b.shape_fields(m, x, x, x, x)["hybrid_symmetry_lowered"] is False, m.key


def test_lowering_is_judged_by_the_operations_lost():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_calibration_references as TC
    b = TC._bench("scored=validation")
    assert b.lacks_symmetry_of("C2v", "Cs") is True
    assert b.lacks_symmetry_of("Cs", "C2") is True          # same order, mirror lost
    assert b.lacks_symmetry_of("Dinf_h", "Cinf_v") is True  # both infinite, inversion lost
    assert b.lacks_symmetry_of("Cinf_v", "Dinf_h") is False
    assert b.lacks_symmetry_of("C2v", "D2h") is False
    assert b.lacks_symmetry_of("C2v", "Cinf_v") is False
    assert b.lacks_symmetry_of("C2v", "C2v") is False


def test_main_writes_the_shape_record_and_flags_a_lowered_answer(tmp_path, monkeypatch):
    """main() with every quantum and fit step stubbed: pyrimidine's offsets
    prior is folded (as offset_corrected_geometry once did, T-118) and the
    hybrid answer is the prior. The offsets row must name the THEORY
    MINIMUM's group, flag the answer and print the flag; the base row not."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_calibration_references as TC
    import types
    from backend.spectral.bond_offsets import measure_offsets
    b = TC._bench("scored=validation", "configs=base,offsets")
    mols = list(b.benchmark_pool()) + list(REF.CALIBRATION_ONLY) + list(VAL.VALIDATION_SET)
    fake = {}
    for m in mols:
        x = np.asarray(m.geometry, dtype=float) * 1.01
        fake[m.key] = {"coords": x.tolist(),
                       "offsets": {c: list(v) for c, v in measure_offsets(m, x).items()}}

    class _Stub:
        def __init__(self, *a, **k):
            pass

        def run_hessian(self, coords):
            n = np.asarray(coords).shape[0]
            return types.SimpleNamespace(hessian_bohr=np.zeros((3 * n, 3 * n)))

    def fold(mol, x, offsets):
        x = np.asarray(x, dtype=float)
        normal = np.linalg.svd(x - x.mean(axis=0))[2][-1]
        side = np.array([(-1.0) ** k for k in range(len(x))])
        return x + 0.03 * np.outer(side, normal)

    monkeypatch.setattr(b, "_ROOT", tmp_path)
    monkeypatch.setattr(b, "HESSIAN_CACHE", False)
    monkeypatch.setattr(b, "HESSIAN_CACHE_DIR", tmp_path / "hc")
    monkeypatch.setattr(b, "code_vintage", lambda: "test")
    monkeypatch.setattr(b, "theory_geometries", lambda ms: {m.key: fake[m.key] for m in ms})
    monkeypatch.setattr(b, "get_backend", lambda name: _Stub)
    monkeypatch.setattr(b, "RUN_DIAGNOSTICS", False)
    monkeypatch.setattr(b, "build_correction_table_from_hessian", lambda *a, **k: ("ctbl", {}))
    monkeypatch.setattr(b, "corrected_targets", lambda *a, **k: "targets")
    monkeypatch.setattr(b, "mixed_estimation_fit", lambda mol, t, prior, s: (np.asarray(prior, float).copy(), 0.0))
    monkeypatch.setattr(b, "hybrid_fit", lambda mol, isos, prior, *a, **k: np.asarray(prior, float).copy())
    monkeypatch.setattr(b, "offset_corrected_geometry", fold)
    out = tmp_path / "output" / "accuracy_upgrades_hf_6-31g_validation.json"
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps({m.key: {c: {"code_vintage": "test"} for c in ("base", "offsets")}
                               for m in VAL.VALIDATION_SET if m.key != "pyrimidine"}))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        b.main()
    rows = json.loads(out.read_text())["pyrimidine"]
    off, base = rows["offsets"]["shape"], rows["base"]["shape"]
    assert off["theory_minimum_point_group"] == base["theory_minimum_point_group"] == "C2v"
    assert off["theory"]["point_group"] != "C2v"           # the folded prior
    assert off["hybrid_symmetry_lowered"] is True
    assert base["hybrid_symmetry_lowered"] is False
    assert off["hybrid"]["aligned_rmsd_ma"] > base["hybrid"]["aligned_rmsd_ma"]
    lines = [ln for ln in buf.getvalue().splitlines() if ln.strip().startswith("Pyrimidine")]
    flagged = {ln.split()[1]: "[SYMMETRY LOWERED C2v -> " in ln for ln in lines}
    assert flagged == {"base": False, "offsets": True}


def test_maleic_anhydride_dependent_angles_and_its_relabelled_species():
    """The three angles the builder does not take land within the print's
    rounding, the ring closes, and the SI's furan-2,5-dione labels sit on the
    atoms the numbers settled (13C2 a carbonyl C, 13C3 an olefinic C, 18O1 the
    ring O, 18O6 a carbonyl O; '18C6,D2' as printed is 18O6,D2)."""
    mol = VAL.MALEIC_ANHYDRIDE
    ic = mol.internal_coordinates(mol.geometry)
    for name, value in (("C1=C2-C3", 107.96), ("C2-C3-O4", 107.78), ("O4-C5=O6", 122.55)):
        assert ic[name] == pytest.approx(value, abs=0.005), name
    ring = ic["C1=C2-C3"] * 2 + ic["C2-C3-O4"] * 2 + ic["C3-O4-C5"]
    assert ring == pytest.approx(540.0, abs=1e-9)
    by_label = {sp.label: sp for sp in mol.species}
    assert set(by_label["13C2"].subs) == {2} and mol.elems[2] == "C"
    assert set(by_label["13C3"].subs) == {1} and mol.elems[1] == "C"
    assert set(by_label["18O1"].subs) == {3}
    assert set(by_label["18O6,D2"].subs) == {5, 7, 8}


def test_pyridine_dependent_parameters_cross_ring_distance_and_scored_species():
    """Table 4's dependent N-C2, C6-N-C2 and N-C2-C3 (footnote c) and the
    cross-ring R C4...N land within the print's rounding of the structure
    built from the ten independent parameters; the five species the authors'
    fit down-weighted are not scored."""
    import dev.validation_molecules.pyridine as PY
    mol = VAL.PYRIDINE
    x = np.asarray(mol.geometry, dtype=float)
    ic = mol.internal_coordinates(x)
    assert ic["N-C2"] == pytest.approx(1.3355, abs=0.0001)
    assert ic["C6-N-C2"] == pytest.approx(116.973, abs=0.01)
    assert ic["N-C2-C3"] == pytest.approx(123.748, abs=0.005)
    assert float(np.linalg.norm(x[3] - x[0])) == pytest.approx(2.7980, abs=1e-9)
    labels = [sp.label for sp in mol.species]
    assert len(labels) == 27 and len(PY.SPECIES) == 32
    assert not set(labels) & set(PY.NOT_SCORED)
    assert len(PY.NOT_SCORED) == 5


def _ratio_spread(mol, sp, d_atoms):
    """Spread of observed/rigid over A, B, C with D on ``d_atoms`` (absolute
    indices) and the rest of the parent's hydrogens at M_H."""
    masses = np.asarray(mol.masses, dtype=float).copy()
    for i, el in enumerate(mol.elems):
        if el == "H":
            masses[i] = REF.M_H
    for i in d_atoms:
        masses[i] = REF.M_D
    calc = np.asarray(rotational_constants_mhz(mol.geometry, masses), dtype=float)
    ratio = np.asarray(sp.abc_mhz, dtype=float) / calc
    return float(np.ptp(ratio)), calc


def test_benzene_deuterium_placements_and_parent():
    """Every benzene species is a deuterium substitution, so the heavy-atom
    shift tests above skip it. Its placements are settled instead by the
    ratio observed/rigid, which is nearly the same on A, B and C for the right
    placement (vibrational averaging, ~0.993) and not for any other: right
    <= 0.00033 within a species, every non-equivalent placement of the same
    number of D >= 0.0028 (T-132)."""
    import itertools
    import dev.validation_molecules.benzene as BZ
    mol = VAL.BENZENE
    assert [sp.label for sp in mol.species] == ["C6H5D", "o-C6H4D2", "m-C6H4D2", "1,2,3-C6H3D3",
                                                "o-C6H2D4", "m-C6H2D4", "C6HD5"]
    assert not mol.species[0].subs and mol.masses[6] == REF.M_D, "C6H5D is the mass parent"
    # The scored constants are Table 3's refit; Table 1's are kept but not used.
    assert [s["abc_mhz"] for s in BZ.SPECIES] == [tuple(sp.abc_mhz) for sp in mol.species]
    assert BZ.SPECIES[0]["abc_mhz"] != BZ.SPECIES_TABLE1[0]["abc_mhz"]
    h_sites = [i for i, el in enumerate(mol.elems) if el == "H"]
    for sp, entry in zip(mol.species, BZ.SPECIES):
        # The placement scored is the one the species' own masses carry (its
        # subs on the parent), which must be the one its label and d_atoms say.
        full = np.asarray(sp.masses(mol.masses), dtype=float)
        right = tuple(i for i, m in enumerate(full) if abs(m - REF.M_D) < 1e-6)
        assert right == tuple(entry["d_atoms"]), (sp.label, right, entry["d_atoms"])
        spread, calc_right = _ratio_spread(mol, sp, right)
        assert spread < 4e-4, (sp.label, spread)
        for alt in itertools.combinations(h_sites, len(right)):
            alt_spread, calc_alt = _ratio_spread(mol, sp, alt)
            if np.allclose(calc_alt, calc_right, rtol=1e-9):
                continue                     # a symmetry-equivalent placement
            assert alt_spread > 2e-3, (sp.label, alt, alt_spread)



def test_furan_dependent_parameters():
    """Table 4's four italic (dependent) parameters from the eight printed
    independent ones: the angles within the print's rounding, R C3-C4 within
    0.15 mA of its 1.4331 (the rounded inputs put it 0.14 mA high; the
    authors' unrounded fit gives the printed value)."""
    mol = VAL.FURAN
    ic = mol.internal_coordinates(mol.geometry)
    assert ic["C3-C4"] == pytest.approx(1.4331, abs=0.00015)
    x = np.asarray(mol.geometry, dtype=float)

    def angle(i, j, k):
        u, v = x[i] - x[j], x[k] - x[j]
        return float(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))))
    assert angle(2, 1, 5) == pytest.approx(133.412, abs=0.0015)   # C3-C2-H
    assert angle(3, 2, 6) == pytest.approx(127.655, abs=0.0015)   # C4-C3-H
    assert angle(1, 2, 3) == pytest.approx(105.992, abs=0.0015)   # C2-C3-C4
    assert len(mol.species) == 44


def test_cyclopropanone_dependent_parameters_and_cis_trans():
    """The dihedral and the dependent C2-C3 and H-C2-H come out as printed,
    and cis-[2,3-2H] (both D on one side of the ring plane) has the larger A,
    as observed: swapping the two labels reverses every A, B, C difference."""
    mol = VAL.CYCLOPROPANONE
    x = np.asarray(mol.geometry, dtype=float)
    ic = mol.internal_coordinates(x)
    assert ic["C2-C3"] == pytest.approx(1.571070, abs=5e-6)
    assert ic["H-C2-H"] == pytest.approx(115.484, abs=0.001)
    by_label = {sp.label: sp for sp in mol.species}
    cis, trans = by_label["cis-[2,3-2H]"], by_label["trans-[2,3-2H]"]
    i, j = sorted(cis.subs)
    # cis: the two D sit on the same side of the C1=O / ring plane.
    normal = np.cross(x[1] - x[0], x[2] - x[0])
    assert np.sign((x[i] - x[0]) @ normal) == np.sign((x[j] - x[0]) @ normal)
    i, j = sorted(trans.subs)
    assert np.sign((x[i] - x[0]) @ normal) != np.sign((x[j] - x[0]) @ normal)
    obs = np.asarray(cis.abc_mhz, float) - np.asarray(trans.abc_mhz, float)
    masses = np.asarray(mol.masses, dtype=float)
    rigid = (np.asarray(rotational_constants_mhz(x, cis.masses(masses)), float)
             - np.asarray(rotational_constants_mhz(x, trans.masses(masses)), float))
    assert np.all(np.sign(obs) == np.sign(rigid)), (obs, rigid)
    assert np.all(np.abs(obs - rigid) < 0.05 * np.abs(rigid) + 0.5), (obs, rigid)


def test_triazole_deuterium_on_the_carbons_follows_the_structure():
    """The paper labels [3-2H] and [5-2H] the other way round from its own
    structure (T-160): with D on the H of the carbon the label names, these
    four species miss their rigid constants by 2.4-5.8 %; with D on the other
    carbon's H they sit with the rest, -0.77 to -0.91 %. The entry keeps
    the printed labels and places D by the numbers; [1,3-2H] is not scored."""
    import dev.validation_molecules.triazole_124 as TR
    mol = VAL.TRIAZOLE_124
    assert mol.elems[6] == "H" and mol.elems[7] == "H"
    swap = {6: 7, 7: 6}
    for label in ("[3-2H]", "[5-2H]", "[1,5-2H]", "[1,3-2H]"):
        sp = next(s for s in TR.SPECIES if s["label"] == label)
        iso = VAL._isotopologue(sp)
        right = _offsets_pct(mol, iso)
        literal = _offsets_pct(mol, iso, {swap.get(i, i): m for i, m in iso.subs.items()})
        assert np.all(np.abs(right) < 1.0), (label, right)
        assert np.max(np.abs(literal)) > 2.0, (label, literal)
    by_label = {s["label"]: s for s in TR.SPECIES}
    assert set(by_label["[3-2H]"]["subs"]) == {7} and set(by_label["[5-2H]"]["subs"]) == {6}
    # Fig. 6's dependent ring values, from the thirteen independent ones.
    x = np.asarray(mol.geometry, dtype=float)

    def angle(i, j, k):
        u, v = x[i] - x[j], x[k] - x[j]
        return float(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))))
    assert mol.internal_coordinates(x)["N4-C5"] == pytest.approx(1.3171, abs=0.00005)
    assert angle(2, 3, 4) == pytest.approx(102.49, abs=0.005)    # C3-N4-C5
    assert angle(0, 4, 3) == pytest.approx(110.04, abs=0.005)    # N1-C5-N4
    labels = [sp.label for sp in mol.species]
    assert len(labels) == 25 and len(TR.SPECIES) == 26 and "[1,3-2H]" not in labels


def test_oxazole_dependent_parameters_and_scored_species():
    """Table 5's three dependent parameters come out of the thirteen printed
    independent ones to the print's rounding, and the three species whose A
    and B the authors' fit left out are not scored."""
    import dev.validation_molecules.oxazole as OX
    mol = VAL.OXAZOLE
    x = np.asarray(mol.geometry, dtype=float)

    def angle(i, j, k):
        u, v = x[i] - x[j], x[k] - x[j]
        return float(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))))
    assert mol.internal_coordinates(x)["N-C4"] == pytest.approx(1.3924, abs=0.00005)
    assert angle(1, 2, 3) == pytest.approx(103.865, abs=0.0005)   # C2-N-C4
    assert angle(2, 3, 4) == pytest.approx(109.025, abs=0.0005)   # N-C4-C5
    assert len(OX.SPECIES) == 30 and len(mol.species) == 27
    scored = {sp.label for sp in mol.species}
    assert not scored & set(OX.NOT_SCORED)
    assert set(OX.NOT_SCORED) == {"[5-2H, 3-15N]", "[2,5-2H, 1-18O]", "[4,5-2H]"}


def test_hydrazoic_acid_is_trans_and_its_labels_sit_where_they_say():
    """The structure built from Table III's five parameters is planar and
    trans (H and N3 on opposite sides of N1-N2), with H on N1 and N3
    terminal, and Fig. 2's rounded labels are its values. Every label puts
    its 15N and D where it says: the heavy-atom shifts (from the parent, or
    from [2H] for the D species) leave less than SHIFT_LINE_PP at the right
    sites and more at every other placement, and the Eq. 2.S1 equilibrium
    constants (B0x + 1/2 sum alpha - eta g B, the source's cc-pCV5Z rows)
    match the rigid B and C within 40 ppm at the right placement only. The
    source's printed B_e rows add eta g B instead; Table II's defect follows
    Eq. 2.S1. The scored constants are Owen's determinable ones: within
    2.5 kHz of Amberger's S-derived A0'', B0'', C0'' (Eqs. 4.4-4.6 of his
    S constants, rebuilt here), 0.4-0.85 MHz above his S-reduced B0, C0."""
    import itertools
    import dev.validation_molecules.hydrazoic_acid as HN
    mol = VAL.HYDRAZOIC_ACID
    x = np.asarray(mol.geometry, dtype=float)
    assert list(mol.elems) == ["N", "N", "N", "H"]
    assert np.ptp(x[:, 2]) < 1e-12
    side = lambda p: np.sign(np.cross(x[1] - x[0], p - x[0])[2])  # noqa: E731
    assert side(x[3]) == -side(x[2]) != 0                           # trans
    dist = lambda i, j: float(np.linalg.norm(x[i] - x[j]))          # noqa: E731
    assert min(range(3), key=lambda i: dist(i, 3)) == 0              # H on N1
    assert min(dist(0, 2), dist(3, 2)) > 2.3                         # N3 bonded to N2 only
    ic = mol.internal_coordinates(x)
    for name, label, nd in (("H-N1", 1.0158, 4), ("N1-N2", 1.2418, 4), ("N2-N3", 1.1307, 4),
                            ("H-N1-N2", 109.12, 2), ("N1-N2-N3", 171.50, 2)):
        assert round(ic[name], nd) == label, name
    for geo, col in ((HN.GEOMETRY_RE_CBS, HN.HN3_RE_SE_CBS),
                     (HN.GEOMETRY_RE_CCPCVTZ, HN.HN3_RE_SE_CCPCVTZ)):
        got = mol.internal_coordinates(geo)
        assert all(got[k] == pytest.approx(v, abs=1e-9) for k, (v, _) in col.items())
    assert VAL.ENTRIES["hydrazoic_acid"]["alt_geometry_re"] is HN.GEOMETRY_RE_CBS

    masses = np.asarray(mol.masses, dtype=float)

    def rigid(subs):
        m = masses.copy()
        for i, v in subs.items():
            m[int(i)] = v
        return np.asarray(rotational_constants_mhz(x, m), dtype=float)

    by_label = {sp.label: sp for sp in mol.species}
    assert list(by_label) == [s["label"] for s in HN.SPECIES] and len(by_label) == 14
    index = {"N1": 0, "N2": 1, "N3": 2, "H": 3}
    for s in HN.SPECIES:
        expect = {}
        if s["label"] != "HN3":
            for part in s["label"].strip("[]").split(", "):
                if part == "2H":
                    expect[3] = REF.M_D
                else:
                    pos, iso = part.split("-")
                    assert iso == "15N", s["label"]
                    expect.update({int(n) - 1: HN.M_N15 for n in pos.split(",")})
        assert by_label[s["label"]].subs == expect, s["label"]
        assert {index[a]: (REF.M_D if v == "2H" else HN.M_N15)
                for a, v in s["sites"].items()} == expect, s["label"]

    for sp in mol.species:
        d = {3: REF.M_D} if 3 in sp.subs else {}
        ref = by_label["[2H]" if d else "HN3"]
        n15 = tuple(sorted(i for i, m in sp.subs.items() if m == HN.M_N15))
        be = np.asarray(HN.BE_EQ_2S1_CC_PCV5Z[sp.label], dtype=float)
        for alt in itertools.combinations(range(3), len(n15)):
            subs = {**d, **{i: HN.M_N15 for i in alt}}
            be_ppm = float(np.max(np.abs(be[1:] / rigid(subs)[1:] - 1.0))) * 1e6
            if n15:
                dobs = np.asarray(sp.abc_mhz, float) - np.asarray(ref.abc_mhz, float)
                dcal = rigid(subs) - rigid(ref.subs)
                shift = float(np.max(np.abs(dobs - dcal) / np.asarray(ref.abc_mhz, float))) * 100
            if alt == n15:
                assert be_ppm < 40.0, (sp.label, be_ppm)
                assert not n15 or shift < SHIFT_LINE_PP, (sp.label, shift)
            else:
                assert be_ppm > 1000.0, (sp.label, alt, be_ppm)
                assert shift > SHIFT_LINE_PP, (sp.label, alt, shift)

    def defect(b):
        inertia = 505379.009 / np.asarray(b, dtype=float)
        return float(inertia[2] - inertia[0] - inertia[1])
    corr = HN.CORRECTIONS_CC_PCV5Z["HN3"]
    b0 = np.asarray(mol.species[0].abc_mhz, dtype=float)
    vib = b0 + np.asarray(corr["half_sum_alpha"])
    assert np.allclose(corr["Bex_as_printed"], vib + np.asarray(corr["eta_g_B"]), atol=1.5e-3)
    assert np.allclose(HN.BE_EQ_2S1_CC_PCV5Z["HN3"], vib - np.asarray(corr["eta_g_B"]), atol=1e-9)
    table_ii = HN.TABLE_II_NORMAL_CC_PCV5Z_DEFECTS
    assert round(defect(vib), 5) == table_ii["a"]
    assert round(defect(HN.BE_EQ_2S1_CC_PCV5Z["HN3"]), 5) == table_ii["b"]
    assert abs(defect(corr["Bex_as_printed"]) - table_ii["b"]) > 1e-4

    for s in HN.SPECIES:
        a = HN.AMBERGER_S[s["label"]]
        assert a["name"] == s["amberger_label"]
        dj, djk, d1, d2 = (v * 1e-3 for v in a["dj_djk_d1_d2_khz"])
        big_a, big_b, big_c = a["abc_s"]
        rebuilt = np.array([big_a + 2 * dj + 6 * d2, big_b + 2 * dj + djk + 2 * d1 + 4 * d2,
                            big_c + 2 * dj + djk - 2 * d1 + 4 * d2])
        assert np.all(np.abs(rebuilt - a["determinable"]) <= [6e-4, 1e-5, 1e-5]), s["label"]
        owen = np.asarray(by_label[s["label"]].abc_mhz, dtype=float)   # the scored values
        assert np.all(np.abs(owen - a["determinable"]) <= [2.5e-3, 1e-3, 1e-3]), s["label"]
        above = owen[1:] - np.asarray(a["abc_s"][1:])
        assert np.all((above > 0.4) & (above < 0.85)), (s["label"], above)
