"""Validation-molecule entry: propadienylidene, H2C=C=C: (C2v, 5 atoms). Standalone; needs only numpy.

Every number below is transcribed from a downloaded source; propadienylidene.numbers.json (same folder) gives
each one with its table. The 1993 paper is a scan: its numbers were READ BY EYE from the page images (200
dpi) and typed, because the scan's OCR text has errors; the json quotes the OCR lines beside them.

Structure and constants: Gottlieb, Killian, Thaddeus, Botschwina, Fluegge & Oswald, "Structure of
    propadienylidene, H2CCC", J. Chem. Phys. 98, 4478-4485 (15 March 1993),
    https://lweb.cfa.harvard.edu/mmw/mmwlab/websitepdf/29.pdf.
HDCCC constants: Spezzano et al., "A study of the C3H2 isomers and isotopologues: first interstellar
    detection of HDCCC", Astron. Astrophys. (2016), arXiv 1511.04878v1, Table 2 (p. 3).

Structure (primary, r_e, theory plus experiment): text of p. 4484, the fit with the modified force field:
    "This is currently our best estimate of the equilibrium geometry". Table IX prints it rounded, "Recommended
    structure (theory plus experiment)": 1.083(1), 1.3283(5), 1.291(1) A, 117.6(2) deg.
    The uncertainties are the authors' ERROR ESTIMATES, not standard deviations: "The R1e value should be accurate
    to 0.0005 A. R2e and re may have errors of ~0.001 A and the uncertainty in alpha_e should not exceed 0.2 deg."
Structure (second, alt_geometry_re): the same fit with the unmodified CEPA-1 force field (p. 4484), "reproduces
    all input B_e's and C_e's with a maximum deviation of 1.2 MHz"; no uncertainties printed.
Ground-state constants: Table III (p. 4481), Watson S reduction, I^r, 1 sigma. Table IV (p. 4482) prints
    Watson's determinable constants, from which Table V's moments of inertia come (no sentence says that the r_e fit used them too); kept per species as abc_determinable_mhz
    (B0 and C0 larger by 0.4 to 0.5 MHz) and in the json.
Vibrational corrections: B_e - B_0 = sum(alpha_r)/2 (Eq. 1), second-order perturbation theory with a
    CEPA-1/131 cGTO force field; for the primary structure the out-of-plane CCC bending force constant F66 was
    raised to a "recommended" 0.02176 a.u. (CEPA-1 scaled by 1.362, a CCSD(T)/108 cGTO ratio). Table VIII prints
    the alpha constants of the normal species only (json); B_e itself is not printed.
Electronic term: no statement found.
Data used in the fit: B_e and C_e of the five species, ten data: "we have used only I_b(e) and I_c(e) values"; A was
    left out ("we are not convinced that the present Delta A0 values are very reliable").
Fixed or restrained structural parameters: none stated; C2v symmetry (planar) is assumed.

Atom order: 0 C1 (CH2), 1 C2, 2 C3 (carbene end), 3 H, 4 H. C1 at the origin, C2 and C3 on +z, the hydrogens
    at -z in the yz plane; the angle H-C1-C2 is 180 - HCH/2.
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Copied from dev/monofluoro_references.py (module constants):
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507

ELEMS = ["C", "C", "C", "H", "H"]
ATOM_LABELS = ["C1 (CH2)", "C2", "C3 (carbene)", "H", "H"]
PARENT_MASSES = [M_C12, M_C12, M_C12, M_H, M_H]

# ── Equilibrium structures (p. 4484) ─────────────────────────────────────────────────────────────
#: Fit with the recommended F66: (value, the authors' estimated error). Å and degrees.
PROPADIENYLIDENE_RE = {
    "C-H": (1.08276, 0.001),        # r_e = 1.082 76 A; "may have errors of ~0.001 A"
    "C1=C2": (1.32834, 0.0005),     # R_1e = 1.328 34 A; "should be accurate to 0.0005 A"
    "C2=C3": (1.29103, 0.001),      # R_2e = 1.291 03 A; "may have errors of ~0.001 A"
    "H-C-H": (117.643, 0.2),        # alpha_e = 117.643 deg; "should not exceed 0.2 deg"
}
PROPADIENYLIDENE_RE_SIGMA_LEVEL = "authors' error estimates, not standard deviations"
#: The same structure as printed in Table IX ("Recommended structure (theory plus experiment)").
PROPADIENYLIDENE_RE_TABLE_IX = {
    "C-H": (1.083, 0.001),          # 1.083±0.001
    "C1=C2": (1.3283, 0.0005),      # 1.3283±0.0005
    "C2=C3": (1.291, 0.001),        # 1.291±0.001
    "H-C-H": (117.6, 0.2),          # 117.6±0.2
}
#: Fit with the unmodified CEPA-1 force field; no uncertainty printed.
PROPADIENYLIDENE_RE_CEPA1 = {
    "C-H": (1.08472, None),         # r_e = 1.084 72 A
    "C1=C2": (1.32863, None),       # R_1e = 1.328 63 A
    "C2=C3": (1.29204, None),       # R_2e = 1.292 04 A
    "H-C-H": (117.853, None),       # alpha_e = 117.853 deg
}
PROPADIENYLIDENE_RE_SOURCE = (
    "r_e (B0 and C0 of five species + CEPA-1/131 cGTO vibration-rotation corrections with the recommended F66), "
    "Gottlieb, Killian, Thaddeus, Botschwina, Fluegge & Oswald, J. Chem. Phys. 98, 4478 (1993), p. 4484: r(CH) = 1.08276, "
    "C1=C2 = 1.32834, C2=C3 = 1.29103 A, HCH = 117.643 deg; estimated errors 0.001, 0.0005, 0.001 A, 0.2 deg")


def propadienylidene_geometry_re(r_ch, r_c1c2, r_c2c3, a_hch):
    """C2v H2C=C=C (Å, deg) in the atom order C1, C2, C3, H, H; the C2 axis is z."""
    h = np.radians(a_hch / 2.0)
    return np.array([[0.0, 0.0, 0.0],
                     [0.0, 0.0, r_c1c2],
                     [0.0, 0.0, r_c1c2 + r_c2c3],
                     [0.0, r_ch * np.sin(h), -r_ch * np.cos(h)],
                     [0.0, -r_ch * np.sin(h), -r_ch * np.cos(h)]])


PARAM_ORDER = ("C-H", "C1=C2", "C2=C3", "H-C-H")
GEOMETRY_RE = propadienylidene_geometry_re(*(PROPADIENYLIDENE_RE[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_CEPA1 = propadienylidene_geometry_re(*(PROPADIENYLIDENE_RE_CEPA1[k][0] for k in PARAM_ORDER))

# ── Ground-state constants (Table III, p. 4481; HDCCC: arXiv 1511.04878, Table 2) ────────────────
CONSTANTS_REDUCTION = "Watson S reduction, I^r representation (both sources)"
SIGMA_LEVEL_CONSTANTS = "1sigma"      # as stated by both sources
_G93 = "Gottlieb et al., J. Chem. Phys. 98, 4478 (1993), Table III"
_S16 = "Spezzano et al., Astron. Astrophys. (2016), arXiv 1511.04878v1, Table 2"
#: label, subs {atom index: mass}, (A0, B0, C0) MHz as printed, decimals, printed 1σ uncertainty in MHz;
#: abc_determinable_mhz: Table IV.
SPECIES = [
    # Table III: 288 783 ± 34 | 10 588.639 ± 0.002 | 10 203.966 ± 0.002
    {"label": "H2CCC", "subs": {},
     "abc_mhz": (288783.0, 10588.639, 10203.966), "decimals": (0, 3, 3),
     "measured_sigma_mhz": (34.0, 0.002, 0.002),
     "abc_determinable_mhz": (288783.0, 10589.163, 10204.491),
     "source": _G93,
     "note": ("Table III, 'Constants from Ref. 1' (Vrtilek et al. 1990, not read). D_K held at "
              "the ketene value (23.535 MHz) 'because of high correlation with A'. A0 was not "
              "used in the r_e fit (only B and C were).")},
    # Table III: 145 155.2 ± 2.4 | 9 402.840 ± 0.005 | 8 818.135 ± 0.004
    {"label": "D2CCC", "subs": {3: M_D, 4: M_D},
     "abc_mhz": (145155.2, 9402.840, 8818.135), "decimals": (1, 3, 3),
     "measured_sigma_mhz": (2.4, 0.005, 0.004),
     "abc_determinable_mhz": (145155.0, 9403.215, 8818.511),
     "source": _G93,
     "note": ("Table III. D_K held at the ketene value (5.391 MHz) 'because of high correlation"
              " with A'. A0 was not used in the r_e fit (only B and C were).")},
    # Table III: 288 880 ± 120 | 10 278.637 ± 0.007 | 9 915.827 ± 0.006
    {"label": "H2(13C)CC", "subs": {0: M_C13},
     "abc_mhz": (288880.0, 10278.637, 9915.827), "decimals": (0, 3, 3),
     "measured_sigma_mhz": (120.0, 0.007, 0.006),
     "abc_determinable_mhz": (288880.0, 10279.130, 9916.320),
     "source": _G93,
     "note": ("Table III, 13C in the CH2 group. D_K held at the ketene value (23.535 MHz) "
              "'because of high correlation with A'. A0 was not used in the r_e fit (only B and"
              " C were).")},
    # Table III: 288 610 ± 130 | 10 584.699 ± 0.005 | 10 200.497 ± 0.005
    {"label": "H2C(13C)C", "subs": {1: M_C13},
     "abc_mhz": (288610.0, 10584.699, 10200.497), "decimals": (0, 3, 3),
     "measured_sigma_mhz": (130.0, 0.005, 0.005),
     "abc_determinable_mhz": (288610.0, 10585.225, 10201.023),
     "source": _G93,
     "note": ("Table III, 13C in the middle, 0.1 A from the centre of mass (left out of the "
              "authors' r0 fit, used in the r_e fit). D_K held at the ketene value (23.535 MHz)"
              " 'because of high correlation with A'. A0 was not used in the r_e fit (only B "
              "and C were).")},
    # Table III: 288 860 ± 130 | 10 180.316 ± 0.006 | 9 824.222 ± 0.007
    {"label": "H2CC(13C)", "subs": {2: M_C13},
     "abc_mhz": (288860.0, 10180.316, 9824.222), "decimals": (0, 3, 3),
     "measured_sigma_mhz": (130.0, 0.006, 0.007),
     "abc_determinable_mhz": (288860.0, 10180.808, 9824.715),
     "source": _G93,
     "note": ("Table III, 13C at the carbene end. D_K held at the ketene value (23.535 MHz) "
              "'because of high correlation with A'. A0 was not used in the r_e fit (only B and"
              " C were).")},
    # arXiv 1511.04878 Table 2: 199 370.(233) | 9 934.225 82(81) | 9 450.298 72(81)
    {"label": "HDCCC", "subs": {3: M_D},
     "abc_mhz": (199370.0, 9934.22582, 9450.29872), "decimals": (0, 5, 5),
     "measured_sigma_mhz": (233.0, 0.00081, 0.00081),
     "source": _S16,
     "note": ("From a LATER paper (Spezzano et al. 2016), not in the structure paper and not in"
              " its fit. 1 sigma. D_K held at a theoretical value (15.95 MHz) 'owing to the "
              "high correlation with A'; A0 is uncertain by 0.12 %.")},
]
#: Printed, kept in ENTRY["species"], but not part of the published structure fit.
NOT_IN_STRUCTURE_FIT = ("HDCCC",)

NOTES = {
    "vibrational_corrections": "CEPA-1/131 cGTO alpha constants with F66 scaled to 0.02176 a.u.; normal species in the json",
    "electronic_term": "no statement found",
    "fixed_parameters": "none stated; C2v assumed; only B and C of the five species were fitted",
    "structure_sigma_level": PROPADIENYLIDENE_RE_SIGMA_LEVEL,
}

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "propadienylidene",
    "name": "Propadienylidene",
    "formula": "H2CCC",
    "elems": ELEMS,
    "atom_labels": ATOM_LABELS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    "species": SPECIES,
    "structure_source": PROPADIENYLIDENE_RE_SOURCE,
    "structure_type": "r_e",
    # Largest bond error as the authors estimate it: ~1 mA (C-H, C2=C3); not a standard deviation.
    "geometry_re_uncertainty_ma": 1.0,
    "constants_source": ("Gottlieb et al., J. Chem. Phys. 98, 4478 (1993), Table III, and for HDCCC Spezzano et al., Astron. "
                         "Astrophys. (2016), arXiv 1511.04878v1, Table 2: A0, B0, C0, S reduction, I^r, 1-sigma"),
    "bonds": {"C-H": [(0, 3), (0, 4)], "C1=C2": [(0, 1)], "C2=C3": [(1, 2)]},
    "angles": {
        "H-C-H": [(3, 0, 4)],
        "H-C1=C2": [(3, 0, 1), (4, 0, 1)],      # dependent, not printed: 180 - HCH/2
    },
    "alt_geometry_re": GEOMETRY_RE_CEPA1,
    "alt_geometry_re_source": ("the same paper's fit with the unmodified CEPA-1/131 cGTO force field (p. 4484): r(CH) = 1.08472, "
                               "C1=C2 = 1.32863, C2=C3 = 1.29204 A, HCH = 117.853 deg; no uncertainties printed"),
    "alt_geometry_re_uncertainty_ma": None,
    "notes": NOTES,
}
