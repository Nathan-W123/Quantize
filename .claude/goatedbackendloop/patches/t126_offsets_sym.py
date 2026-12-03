"""(T-126: x_c from the symmetry-preserving solve (per_bond_corrected below).)
(T-125: ORDER is t124's fixed table; run with QCS=1 QCC=1 QRULE=orderfb for arm D.)
(T-123: QCC=1 adds the C=C / C-C calibration entries (t122/ccref) to the pool and their
bond orders to ORDER; QCS defaults to 0 here (page item 21 is not adopted).)
(T-116: QCS=1 adds the C-S calibration entries to the pool; rule current.)
(T-115) The benchmark's bond-class offsets with a per-bond rule, QRULE=current|skip.

skip: a bond the D-171 diagnostic flags (no pool member within
MEMBER_LENGTH_WARN_ANG = 0.08 A in theory length; the benchmark's own
leave_one_out_class_diagnostic) gets no offset; every other bond keeps its
class's leave-one-out mean. current: today's offsets, through the same
per-bond path (must reproduce t114/t108's x_c).

Below: the T-114 docstring.
The benchmark's bond-class offsets, per molecule, from its own functions.

Exactly main()'s path in scripts/accuracy_upgrades_benchmark.py (extended
calibration): pool = the nine + CALIBRATION_ONLY minus calibration entries
whose minimum is another conformer (usable_calibration); per_molecule_offsets =
offsets_pool(theory, pool keys) from the theory cache's stored offsets;
loo = leave_one_out_offsets(per_molecule_offsets, key) -- for a validation
molecule (never pooled) that is the full pool, as scored=validation does;
x_c = offset_corrected_geometry(mol, theory_coords, loo);
sigma_x = prior_sigma_for_molecule(mol, per_molecule_offsets, key).
Nothing here is chosen by looking at the validation molecules.

    QLEVEL=hf|b3lyp python offsets.py      -> <W>/offsets.json
"""
import contextlib
import io
import json

import numpy as np

import common as C
import os
import backend.spectral.bond_offsets as BO
from backend.spectral.bond_offsets import (bond_classes_of, leave_one_out_offsets, leave_one_out_class_diagnostic,
                                           offset_corrected_geometry, prior_sigma_for_molecule)
RULE = os.environ.get("QRULE", "current")
assert RULE in ("current", "skip", "orderfb"), RULE

#: (T-121) Bond order per named bond, by hand; default 1. T-115's table (t115/n41b.py,
#: assigned before its results; Kekule for rings, aromatic 1.5), extended BEFORE any T-121
#: result to pyridine (every ring bond 1.5, as pyrimidine) and maleic anhydride.
ORDER = {
    "vinyl_fluoride": {"C1=C2": 2}, "acetyl_fluoride": {"C1=O": 2}, "formyl_fluoride": {"C=O": 2},
    "fluoroacetylene": {"C#C": 3}, "ozone": {"O-O": 1.5}, "isocyanic_acid": {"N-C": 2, "C-O": 2},
    "hydrogen_cyanide": {"C-N": 3}, "formaldehyde": {"C=O": 2}, "thioformaldehyde": {"C=S": 2},
    "ketene": {"C1=C2": 2, "C1=O": 2}, "sulfur_dioxide": {"S-O": 2},
    "pyrimidine": {"C2-N1": 1.5, "N1-C6": 1.5, "C4-C5": 1.5},
    "thiophene": {"C2-C3": 2, "C3-C4": 1.5},
    "thiazole": {"C2-N3": 2, "N3-C4": 1.5, "C4-C5": 2},
    "formic_acid": {"C=O": 2},
    "acrolein": {"C2=C3": 2, "C1=O": 2},
    "pyridine": {"N-C2": 1.5, "C2-C3": 1.5, "C3-C4": 1.5},
    "maleic_anhydride": {"C1=C2": 2, "C3=O7": 2},
}


def bond_order(key, name):
    return ORDER.get(key, {}).get(name, 1)


def orderfb_offsets(mol, key, per_mol, loo):
    """{bond name: offset (A)}: the mean of the pool's bonds with the same class AND order
    (the pool molecule's stored per-name errors, in bond_classes_of order), else today's
    leave-one-out class mean (absent class: 0)."""
    cls_of = bond_classes_of(mol)
    out = {}
    for b in mol.bonds:
        c, o = cls_of[b], bond_order(key, b)
        same = []
        for k, by_class in per_mol.items():
            if k == key or c not in by_class:
                continue
            m = _POOL_MOLS[k]
            names = [n for n, cc in bond_classes_of(m).items() if cc == c]
            assert len(names) == len(by_class[c]), (k, c)
            same += [e for n, e in zip(names, by_class[c]) if bond_order(k, n) == o]
        out[b] = float(np.mean(same)) if same else float(loo.get(c, 0.0))
    return out


def per_bond_corrected(mol, th, per_bond_ang):
    """(T-126) The symmetry-preserving solve (t125/symgeom.py = patches/t118_symgeom.py) with one
    pseudo-class per named bond."""
    import symgeom as SG
    real = SG.bond_classes_of
    SG.bond_classes_of = lambda m: {n: f"__{n}" for n in m.bonds}
    try:
        return SG.offset_corrected_geometry_sym(mol, th, {f"__{n}": v for n, v in per_bond_ang.items()})
    finally:
        SG.bond_classes_of = real


def per_bond_corrected_shipped(mol, th, per_bond_ang):
    """offset_corrected_geometry with one offset per named bond (pseudo-class per bond)."""
    real = BO.bond_classes_of
    BO.bond_classes_of = lambda m: {n: f"__{n}" for n in m.bonds}
    try:
        return offset_corrected_geometry(mol, th, {f"__{n}": v for n, v in per_bond_ang.items()})
    finally:
        BO.bond_classes_of = real
from dev.monofluoro_references import CALIBRATION_ONLY
import sys as _sys
_sys.path.insert(0, str(C.V.parent))
from csref import CALIBRATION_CS  # noqa: E402
QCC = os.environ.get("QCC", "0") == "1"
if QCC:
    _sys.path.insert(0, str(C.V.parent / "ccref"))
    from ccref import CALIBRATION_CC, ORDER_CC  # noqa: E402
    assert not set(ORDER_CC) & set(ORDER), "a C-C reference key clashes with ORDER"
    ORDER.update(ORDER_CC)
else:
    CALIBRATION_CC = []
# T-125: the order table fixed in T-124 (t125/order_table.py = t124's), which also gives the
# C-S references their orders; it must agree with ORDER_CC.
from order_table import ORDER as _FIXED  # noqa: E402
if QCC:
    assert all(_FIXED.get(k) == v for k, v in ORDER_CC.items()), "fixed table disagrees with ORDER_CC"
ORDER.clear()
ORDER.update(_FIXED)
from dev.validation_references import VALIDATION_SET

AUB = C.AUB
_POOL_MOLS = {m.key: m for m in list(AUB.benchmark_pool()) + list(CALIBRATION_ONLY) + list(CALIBRATION_CS) + list(CALIBRATION_CC)}
NINE = [m.key for m in AUB.benchmark_pool()]
SIX = [m.key for m in VALIDATION_SET]


def compute():
    theory = C.THEORY
    pool = AUB.benchmark_pool()
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        # T-116: QCS=1 adds the C-S calibration entries (t116/csref.py); same conformer check.
        extra = (list(CALIBRATION_CS) if os.environ.get('QCS', '0') == '1' else []) + list(CALIBRATION_CC)
        calibration = AUB.usable_calibration(list(CALIBRATION_ONLY) + extra, theory)
    left_out = buf.getvalue().strip()
    per_mol = AUB.offsets_pool(theory, [m.key for m in pool + calibration])
    per_len = AUB.pool_theory_lengths(theory, pool + calibration)
    assert sorted(per_len) == sorted(per_mol)
    out = {"level": f"{C.METHOD}/{C.BASIS}", "rule": RULE, "qcc": QCC, "pool": sorted(per_mol), "calibration_note": left_out,
           "molecules": {}}
    for key in NINE + SIX:
        if key not in theory:        # T-114: a validation molecule whose theory geometry is not cached yet
            continue
        mol = C.molecule(key)
        th = C.theory_coords(key)
        loo = leave_one_out_offsets(per_mol, key)
        diag = leave_one_out_class_diagnostic(mol, th, per_len, key)
        cls_of = bond_classes_of(mol)
        per_bond = {b: float(loo.get(cls_of[b], 0.0)) for b in mol.bonds}
        if RULE == "orderfb":
            per_bond = orderfb_offsets(mol, key, per_mol, loo)
        skipped = list(diag["flagged"]) if RULE == "skip" else []
        for b in skipped:
            per_bond[b] = 0.0
        x_c = per_bond_corrected(mol, th, per_bond)
        sig = prior_sigma_for_molecule(mol, per_mol, key)
        classes = bond_classes_of(mol)
        ref = mol.internal_coordinates(np.asarray(mol.geometry, float))
        got_th = mol.internal_coordinates(th)
        got_c = mol.internal_coordinates(x_c)
        out["molecules"][key] = {
            "in_pool": key in per_mol,
            "rule": RULE, "flagged": list(diag["flagged"]), "skipped": skipped,
            "bond_offsets_ma": {b: round(1e3 * v, 3) for b, v in per_bond.items()},
            "offsets_ma": {cls: round(1e3 * loo[cls], 3) for cls in sorted(set(classes.values())) if cls in loo},
            "uncorrected_classes": sorted(set(c for c in classes.values() if c not in loo)),
            "sigma_x_ang": sig,
            "x_c": np.asarray(x_c).tolist(),
            "bond_theory_minus_ref_ma": {b: 1e3 * (got_th[b] - ref[b]) for b in mol.bonds},
            "bond_xc_minus_ref_ma": {b: 1e3 * (got_c[b] - ref[b]) for b in mol.bonds},
            "angle_xc_minus_theory_deg": {a: got_c[a] - got_th[a] for a in mol.angles},
            "prior_rms_ma": {"theory": C.rms_bond_error(mol, th)[0], "x_c": C.rms_bond_error(mol, x_c)[0]},
        }
    return out


if __name__ == "__main__":
    res = compute()
    import os
    _tmp = C.W / f"offsets.json.tmp{os.getpid()}"
    _tmp.write_text(json.dumps(res, indent=1))
    os.replace(_tmp, C.W / "offsets.json")      # T-114: atomic, readers never see half a file
    print(res["level"], "pool:", ", ".join(res["pool"]))
    if res["calibration_note"]:
        print(res["calibration_note"])
    for k, r in res["molecules"].items():
        print(f"  {k:<20} sigma_x {1e3 * r['sigma_x_ang']:6.2f} mA  offsets(mA) {r['offsets_ma']}"
              f"  uncorrected {r['uncorrected_classes']}  prior RMS theory {r['prior_rms_ma']['theory']:.2f}"
              f" -> x_c {r['prior_rms_ma']['x_c']:.2f}")
