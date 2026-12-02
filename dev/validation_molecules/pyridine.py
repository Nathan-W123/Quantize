"""Validation-molecule entry: pyridine, c-C5H5N (C2v, planar, 11 atoms). Standalone; needs only numpy.

Every number below is transcribed from a downloaded source; pyridine.numbers.json (same folder)
gives each one with its table, row, column and the exact text line. The species rows were read
off the text by a parser (each row's printed tokens are quoted above it) and checked against
the authors' own structure-fit output; check_pyridine.py (draft folder) runs the checks and
pyridine.numbers.json "checks" records them.

Source (structure AND constants, ONE paper)
-------------------------------------------
Zdanovskaia, Esselman, Kougias, Atwood, Jones, Stanton, Woods & McMahon, "Precise Semi-Experimental
Equilibrium (reSE) Structure of Pyridine from 32 Isotopologues: Accurate Assessment of the Effect
of Nitrogen-Atom Substitution in Aromatic Rings", J. Phys. Chem. A 129, 10737 (2025), doi
10.1021/acs.jpca.5c07184. Full text from Europe PMC (fulltext.xml); SI jp5c07184_si_001.pdf
(91 pages) and jp5c07184_si_002.zip (fit outputs) from the article's Supporting Information.
The same group's pyrimidine and thiazole entries use the same method (xrefit, 2-sigma).

Structure (primary, r_e^SE): main-text Table 4, column "r_e^SE this work" (footnote a: "Using all
    available isotopologues (32 in total)"); identical to SI Table S34's 32-isotopologue column.
    CCSD(T)/cc-pCVTZ vibration-rotation and electron-mass corrections. Ten independent
    parameters (text: "six bond lengths, four bond angles"; the six "lengths" include the
    cross-ring C4...N distance, which is not a bond). R N-C2, theta C6-N-C2 and theta N-C2-C3 carry
    footnote c ("determined using an alternate z-matrix", pyridine_reSE_alt-ZMAT.out): dependent,
    kept for the check. Uncertainties are 2-sigma AS PRINTED: abstract ("bond lengths are
    determined to ±0.0002 Å ... (2σ uncertainties)"), Fig. 4 caption ("Uncertainties shown for
    current r e SE CCSD(T) are 2σ"), SI Table S34 footnote a ("Uncertainties reported are
    multiplied by two to achieve 2σ"); each printed figure is twice the "Stat. Uncert." of
    pyridine_reSE.out, rounded (all 13). Table 4 prints lengths to 1e-4 A and angles to 1e-3 deg
    only, and the geometry is built from those printed values, so the dependent ones come out
    off print by the inputs' rounding: N-C2 1.335566 (printed 1.3355, unrounded fit 1.335515:
    +0.066 mA, a third of its 2-sigma), C6-N-C2 116.9683 (116.973), N-C2-C3 123.7498 (123.748).
    The unrounded fit (pyridine_reSE.out "Rfinal", GEOMETRY_RE_XREFIT) reproduces all 13 to
    their rounding and differs from GEOMETRY_RE by at most 0.05 mA in any bond.
Ground-state constants: SI Tables S1-S32, one per isotopologue, column "S Reduction, Ir
    representation", "Experimental": A0, B0, C0 exactly as printed. The confidence level of the
    parenthesised uncertainties is NOT STATED; they are stored as printed. The structure fit did
    not use these directly but the DETERMINABLE constants A0'', B0'', C0'' averaged over the A and
    S reductions (SI Eqs. S1-S6, pyridine_reSE.out); for the 27 species recommended for scoring
    the S-reduced constants differ from those by at most 0.0043 MHz.

Atom order (the paper's ring numbering, N = 1): 0 N1, 1 C2, 2 C3, 3 C4, 4 C5, 5 C6, 6 H2, 7 H3,
    8 H4, 9 H5, 10 H6 (H named by its carbon). N1, C4 and H4 lie on the C2 axis; C2/C6, C3/C5,
    H2/H6, H3/H5 are mirror pairs. [n-13C] -> 13C at Cn; [n-2H] -> D on Cn; [15N] -> N1. The
    authors number multiply substituted species their own way (SI Scheme S3: "does not always
    adhere to IUPAC guidelines"): [3-2H, 5-13C] has 13C at the OTHER meta carbon, [3-2H, 6-13C] at
    the ortho carbon NOT next to C3, [2,5,6-2H] is IUPAC [2,3,6-2H]. Every species' placement is
    settled from the numbers (pyridine.numbers.json "checks"): each SI table matches one
    pyridine_reSE.out isotopomer by its determinable constants (SI Eqs. S1-S6), whose mass lines
    (in both of the authors' z-matrices) put the isotopes where the label says; and the source's
    equilibrium constants, B_e = B0'' + VIBRATIONAL(Be-B'') - ELECTRONIC (the convention that
    reproduces xrefit's own "Empirical Be" and main Table 3's defects; + ELECTRONIC misses Table 3
    by 0.025 u A^2), lie within 0.13 MHz of this geometry's rigid constants on every constant the
    fit used, while every other placement of the same isotopes misses by >= 2.5 MHz (>= 0.42 MHz
    in C alone for the four species fitted on C0'' only; smallest wrong/right ratio 21).
Frame: Cartesian, Angstrom, the PARENT's principal-axis system: origin at its centre of mass, x
    along the C2 axis (N on +x; the a axis), y in the ring plane (b), z normal to it (c).

Doubts
    * Table 4 footnote a lists "only B0'' and C0'' for [2,5-2H, 15N]-pyridine"; no such species was
      measured. The text ("A0'' was zero-weighted for [2,5-2H]-pyridine") and the fit's weights
      (pyridine_reSE.out, ISO043 = ISOMASS43_D25: 0.0 1.0 1.0) say [2,5-2H]: a slip in the footnote.
    * [2,3,4,5,6-2H, 15N] is printed with A0 < B0 in both reductions (the text: "the inverted size
      is real for the observable constants"); pyridine_reSE.out carries placeholder A, B values for
      it (4980.056, 4979.786, zero weight) because xrefit needs A > B > C.
    * SI Table S34 prints the BTE R C4-N as 2.7988, main Table 4 as 2.7989 (the BTE is not used).
    * SI Table S31's A-reduction deltaJ is typeset "0.238 0670 (94)" (odd digit grouping); only the
      determinable-constant cross-check uses it.
    * Main Table 3 (inertial defects) prints the [3-2H] row's values on the [2-2H] row too (0.036 45,
      -0.013 48, -0.001 04); the authors' pyridine_r0.out, _reSE_sans_e.out and _reSE.out give
      0.03572, -0.01350, -0.00106 for [2-2H]. Not used here.
    * pyridine_reSE.out's C0'' for [2,3,4,5,6-2H, 15N] (2489.6359617) is 0.34 kHz above the A/S
      average of SI Table S18; SI Table S33 used the average. Not scored, so not used.
    * xrefit's printed distance matrix puts the atom it places through the dummy X (N in
      pyridine_reSE.out, H4 in the alt-ZMAT run) 0.10 mA off that fit's own parameters; its
      rotational constants use the fitted ones (agree with GEOMETRY_RE_XREFIT to 0.0009 MHz).
    * The heavy-atom isotope-shift test cannot tell ortho from meta 13C here: [3-13C] put on C2
      misses by 0.088 percentage points, [2-13C] on C3 by 0.129 (right sites <= 0.041). The
      equilibrium constants above settle them (wrong site 6.5 MHz off, right 0.11).
NOT_SCORED: the five species the authors' own fit down-weighted (main text, Table 4 footnote a,
    pyridine_reSE.out weights; four break the text's rule that A- and S-reduction determinable
    constants agree within 0.008 MHz, [2,3,4,5,6-2H, 15N] has A0'' < B0'' instead).
    [3-2H, 2-13C] and [3-2H, 3-13C] (84 and 76 lines) put A0 and
    B0 0.88/0.78 and 0.24/0.20 MHz off the structure with opposite signs (A/B not separated), and
    [2,3,4,5,6-2H, 15N] prints A0 < B0: these must stay out. For [2,5-2H] (A split 0.013 MHz) and
    [2,3,4,5,6-2H, 4-13C] (A/B split 0.024/0.023 MHz) it is conservative: their constants sit 0.11
    and 0.08 MHz from the structure, like the 27 scored ones (<= 0.13).
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Copied from dev/monofluoro_references.py (module constants):
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507
M_N14 = 14.0030740048
# As in the pyrimidine, thiazole and aziridine entries (NIST, read 2026-11-26): 15N 15.00010889888(64).
M_N15 = 15.00010889888

ELEMS = ["N", "C", "C", "C", "C", "C", "H", "H", "H", "H", "H"]
ATOM_LABELS = ["N1", "C2", "C3", "C4", "C5", "C6", "H2", "H3", "H4", "H5", "H6"]
PARENT_MASSES = [M_N14, M_C12, M_C12, M_C12, M_C12, M_C12, M_H, M_H, M_H, M_H, M_H]

# ── Equilibrium structure (Zdanovskaia et al. 2025, main-text Table 4) ──────────
#: "r_e^SE this work" (32 isotopologues): (value, uncertainty AS PRINTED, 2σ). Å / deg.
#: The ten INDEPENDENT parameters (the xrefit z-matrix variables of pyridine_reSE.out).
PYRIDINE_RE_SE = {
    "C2-H": (1.0821, 0.0001),         # R C2–H (Å)      1.0821 (1)      xrefit R5
    "C3-H": (1.0801, 0.0001),         # R C3–H (Å)      1.0801 (1)      xrefit R4
    "C4-H": (1.0806, 0.0002),         # R C4–H (Å)      1.0806 (2)      xrefit R1
    "C2-C3": (1.3905, 0.0002),        # R C2–C3 (Å)     1.3905 (2)      xrefit R3
    "C3-C4": (1.3883, 0.0002),        # R C3–C4 (Å)     1.3883 (2)      xrefit R2
    "C4...N": (2.7980, 0.0002),       # R C4–N (Å)      2.7980 (2)      xrefit R6 (cross-ring)
    "C2-C3-C4": (118.544, 0.014),     # θC2–C3–C4 (°)   118.544 (14)    xrefit A2
    "C3-C2-H": (120.316, 0.016),      # θC3–C2–H (°)    120.316 (16)    xrefit A4
    "C4-C3-H": (121.332, 0.015),      # θC4–C3–H (°)    121.332 (15)    xrefit A3
    "C3-C4-H": (120.778, 0.008),      # θC3–C4–H (°)    120.778 (8)     xrefit A1
}
#: Same column, footnote c ("Values were determined using an alternate z-matrix"): dependent.
PYRIDINE_RE_SE_DEPENDENT = {
    "N-C2": (1.3355, 0.0002),         # R N–C2 (Å)      1.3355 (2)c
    "C6-N-C2": (116.973, 0.020),      # θC6–N–C2 (°)    116.973 (20)c
    "N-C2-C3": (123.748, 0.015),      # θN–C2–C3 (°)    123.748 (15)c
}
PARAM_ORDER = ("C2-H", "C3-H", "C4-H", "C2-C3", "C3-C4", "C4...N", "C2-C3-C4", "C3-C2-H",
               "C4-C3-H", "C3-C4-H")
PYRIDINE_RE_SE_SIGMA_LEVEL = "2sigma"     # abstract, Fig. 4 caption, SI Table S34 footnote a
#: The same, halved to 1σ (arithmetic on the printed 2σ, nothing else).
PYRIDINE_RE_SE_1SIGMA = {k: (v, u / 2.0) for k, (v, u) in PYRIDINE_RE_SE.items()}
PYRIDINE_RE_SE_SOURCE = (
    "r_e^SE, Zdanovskaia, Esselman, Kougias, Atwood, Jones, Stanton, Woods & McMahon, J. Phys. "
    "Chem. A 129, 10737 (2025), doi 10.1021/acs.jpca.5c07184, Table 4 'r_e^SE this work' (32 "
    "isotopologues, CCSD(T)/cc-pCVTZ vibration-rotation and electron-mass corrections): C2-H "
    "1.0821(1), C3-H 1.0801(1), C4-H 1.0806(2), C2-C3 1.3905(2), C3-C4 1.3883(2), C4...N 2.7980(2) A, "
    "C2-C3-C4 118.544(14), C3-C2-H 120.316(16), C4-C3-H 121.332(15), C3-C4-H 120.778(8) deg; "
    "dependent N-C2 1.3355(2) A, C6-N-C2 116.973(20), N-C2-C3 123.748(15) deg; 2-sigma")

#: The same fit unrounded, as pyridine_reSE.out prints it ("Final geometrical parameters",
#: "Rfinal", "Stat. Uncert."; twice the latter rounds to every Table 4 figure, so it is 1σ).
#: Comparison only. (value, 1σ). Å / deg.
PYRIDINE_RE_SE_XREFIT = {
    "C2-H": (1.0821125186, 0.0000604931),      # R5
    "C3-H": (1.0801153699, 0.0000598115),      # R4
    "C4-H": (1.0806149244, 0.0000786140),      # R1
    "C2-C3": (1.3905499699, 0.0000983252),     # R3
    "C3-C4": (1.3882929597, 0.0000843699),     # R2
    "C4...N": (2.7979727724, 0.0000868127),    # R6
    "C2-C3-C4": (118.5438210767, 0.0068310223),  # A2
    "C3-C2-H": (120.3162033526, 0.0081448889),   # A4
    "C4-C3-H": (121.3321176589, 0.0072595533),   # A3
    "C3-C4-H": (120.7780352481, 0.0042449398),   # A1
}
#: pyridine_reSE_alt-ZMAT.out, "Rfinal" / "Stat. Uncert." of the footnote-c parameters:
#: R2 = N-C2; A1 = C2-N...C4 (half of C6-N-C2); A2 = C3-C2-N.
PYRIDINE_RE_SE_XREFIT_ALT = {
    "N-C2": (1.3355153148, 0.0000950850),
    "C2-N...C4": (58.4865773524, 0.0048790649),
    "N-C2-C3": (123.7476369360, 0.0072742907),
}


def _rot(v, deg):
    t = np.radians(deg)
    return np.array([np.cos(t) * v[0] - np.sin(t) * v[1], np.sin(t) * v[0] + np.cos(t) * v[1]])


def _unit(v):
    return v / np.linalg.norm(v)


def pyridine_geometry_re(r_c2h, r_c3h, r_c4h, r_c2c3, r_c3c4, r_c4n,
                         a_c2c3c4, a_c3c2h, a_c4c3h, a_c3c4h, masses=None):
    """Planar C2v pyridine in this file's atom order (N1, C2, C3, C4, C5, C6, H2, H3, H4, H5, H6)
    from the ten independent Table 4 parameters (Å, deg).

    Built in the ring plane with C4 at the origin and N1 on +x at r(C4...N): H4 on -x; C3 on +y at
    angle C3-C4-H from C4->H4; C2 at angle C2-C3-C4 from C3->C4, on N's side; H3 at C4-C3-H from
    C3->C4, turned the other way (outside the ring); H2 at C3-C2-H from C2->C3, turned away from
    N. C5, C6, H5, H6 mirror C3, C2, H3, H2 (y -> -y). N1-C2 and the ring angles at N1 and C2
    follow; they are not inputs. Finally translated so the centre of mass (of ``masses``,
    default the parent's) is the origin: x is then the C2 (a) axis, y the in-plane b axis, z = 0.
    """
    c4 = np.zeros(2)
    n1 = np.array([r_c4n, 0.0])
    h4 = np.array([-r_c4h, 0.0])
    c3 = c4 + r_c3c4 * _rot(np.array([-1.0, 0.0]), -a_c3c4h)
    u34 = _unit(c4 - c3)
    cands = [c3 + r_c2c3 * _rot(u34, s * a_c2c3c4) for s in (+1.0, -1.0)]
    s = +1.0 if cands[0][0] > cands[1][0] else -1.0              # C2 on N's side (larger x)
    c2 = cands[0] if s > 0 else cands[1]
    h3 = c3 + r_c3h * _rot(u34, -s * a_c4c3h)
    u23 = _unit(c3 - c2)
    un = _unit(n1 - c2)
    sn = np.sign(u23[0] * un[1] - u23[1] * un[0])                # sense from C2->C3 to C2->N
    h2 = c2 + r_c2h * _rot(u23, -sn * a_c3c2h)
    mir = np.array([1.0, -1.0])
    xy = np.array([n1, c2, c3, c4, c3 * mir, c2 * mir, h2, h3, h4, h3 * mir, h2 * mir])
    m = np.asarray(PARENT_MASSES if masses is None else masses, dtype=float)
    xy = xy - (m[:, None] * xy).sum(0) / m.sum()
    return np.column_stack([xy, np.zeros(len(xy))])


GEOMETRY_RE = pyridine_geometry_re(*(PYRIDINE_RE_SE[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_XREFIT = pyridine_geometry_re(*(PYRIDINE_RE_SE_XREFIT[k][0] for k in PARAM_ORDER))

# ── Ground-state constants, SI Tables S1-S32 (S reduction, Ir) ────────────────
CONSTANTS_REDUCTION = "Watson S reduction, Ir representation"
SIGMA_LEVEL_CONSTANTS = "not stated by the source (printed parenthesised uncertainties)"
#: label (the SI table title without '-pyridine'; 'C5H5N' as Table 3 names the parent), subs {atom
#: index: mass}, (A0, B0, C0) MHz as printed, decimals as printed, printed uncertainties (MHz),
#: the SI table, and a note where the species is special. Parent first, then SI table order.
SPECIES = [
    # SI Table S1 'the normal isotopologue of pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 6039.248 578 (36) | 5804.909 820 (32) | 2959.210 936 (26)
    {"label": 'C5H5N', "subs": {},
     "abc_mhz": (6039.248578, 5804.909820, 2959.210936), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (0.000036, 0.000032, 0.000026),
     "source": 'Zdanovskaia et al. 2025 SI Table S1 (S reduction, Ir), 6680 lines'},
    # SI Table S2 '[15N]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 6039.421 929 (41) | 5680.386 824 (38) | 2926.537 620 (41)
    {"label": '[15N]', "subs": {0: M_N15},
     "abc_mhz": (6039.421929, 5680.386824, 2926.537620), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (0.000041, 0.000038, 0.000041),
     "source": 'Zdanovskaia et al. 2025 SI Table S2 (S reduction, Ir), 3770 lines'},
    # SI Table S3 '[2-13C]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5963.118 13 (17) | 5758.945 29 (12) | 2928.960 765 (72)
    {"label": '[2-13C]', "subs": {1: M_C13},
     "abc_mhz": (5963.11813, 5758.94529, 2928.960765), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00017, 0.00012, 0.000072),
     "source": 'Zdanovskaia et al. 2025 SI Table S3 (S reduction, Ir), 1589 lines'},
    # SI Table S4 '[3-13C]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5956.582 38 (17) | 5756.031 72 (11) | 2926.629 383 (70)
    {"label": '[3-13C]', "subs": {2: M_C13},
     "abc_mhz": (5956.58238, 5756.03172, 2926.629383), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00017, 0.00011, 0.000070),
     "source": 'Zdanovskaia et al. 2025 SI Table S4 (S reduction, Ir), 1569 lines'},
    # SI Table S5 '[4-13C]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 6039.477 20 (29) | 5676.042 72 (22) | 2925.395 796 (83)
    {"label": '[4-13C]', "subs": {3: M_C13},
     "abc_mhz": (6039.47720, 5676.04272, 2925.395796), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00029, 0.00022, 0.000083),
     "source": 'Zdanovskaia et al. 2025 SI Table S5 (S reduction, Ir), 1214 lines'},
    # SI Table S6 '[2-13C, 15N]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5956.702 52 (14) | 5643.743 04 (11) | 2897.339 457 (58)
    {"label": '[2-13C, 15N]', "subs": {0: M_N15, 1: M_C13},
     "abc_mhz": (5956.70252, 5643.74304, 2897.339457), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00014, 0.00011, 0.000058),
     "source": 'Zdanovskaia et al. 2025 SI Table S6 (S reduction, Ir), 940 lines'},
    # SI Table S7 '[3-13C, 15N]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5950.002 78 (14) | 5638.075 65 (11) | 2894.259 547 (56)
    {"label": '[3-13C, 15N]', "subs": {0: M_N15, 2: M_C13},
     "abc_mhz": (5950.00278, 5638.07565, 2894.259547), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00014, 0.00011, 0.000056),
     "source": 'Zdanovskaia et al. 2025 SI Table S7 (S reduction, Ir), 962 lines'},
    # SI Table S8 '[4-13C, 15N]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 6039.650 45 (41) | 5553.927 52 (29) | 2892.646 934 (65)
    {"label": '[4-13C, 15N]', "subs": {0: M_N15, 3: M_C13},
     "abc_mhz": (6039.65045, 5553.92752, 2892.646934), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00041, 0.00029, 0.000065),
     "source": 'Zdanovskaia et al. 2025 SI Table S8 (S reduction, Ir), 665 lines'},
    # SI Table S9 '[2-2H]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5900.879 02 (16) | 5558.517 215 (94) | 2861.711 19 (10)
    {"label": '[2-2H]', "subs": {6: M_D},
     "abc_mhz": (5900.87902, 5558.517215, 2861.71119), "decimals": (5, 6, 5),
     "measured_sigma_mhz": (0.00016, 0.000094, 0.00010),
     "source": 'Zdanovskaia et al. 2025 SI Table S9 (S reduction, Ir), 998 lines'},
    # SI Table S10 '[3-2H]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5889.188 821 (70) | 5555.047 395 (57) | 2858.029 053 (57)
    {"label": '[3-2H]', "subs": {7: M_D},
     "abc_mhz": (5889.188821, 5555.047395, 2858.029053), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (0.000070, 0.000057, 0.000057),
     "source": 'Zdanovskaia et al. 2025 SI Table S10 (S reduction, Ir), 2437 lines'},
    # SI Table S11 '[4-2H]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 6038.998 56 (20) | 5420.072 68 (14) | 2855.823 33 (21)
    {"label": '[4-2H]', "subs": {8: M_D},
     "abc_mhz": (6038.99856, 5420.07268, 2855.82333), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00020, 0.00014, 0.00021),
     "source": 'Zdanovskaia et al. 2025 SI Table S11 (S reduction, Ir), 830 lines'},
    # SI Table S12 '[3-2H, 2-13C]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5778.40 (14) | 5550.26 (13) | 2830.427 22 (62)
    {"label": '[3-2H, 2-13C]', "subs": {1: M_C13, 7: M_D},
     "abc_mhz": (5778.40, 5550.26, 2830.42722), "decimals": (2, 2, 5),
     "measured_sigma_mhz": (0.14, 0.13, 0.00062),
     "source": 'Zdanovskaia et al. 2025 SI Table S12 (S reduction, Ir), 84 lines',
     "note": "A0''/B0'' zero-weighted in the authors' fit (only C0'' used); NOT scored"},
    # SI Table S13 '[3-2H, 3-13C]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5882.13 (11) | 5452.449 (95) | 2828.976 88 (83)
    {"label": '[3-2H, 3-13C]', "subs": {2: M_C13, 7: M_D},
     "abc_mhz": (5882.13, 5452.449, 2828.97688), "decimals": (2, 3, 5),
     "measured_sigma_mhz": (0.11, 0.095, 0.00083),
     "source": 'Zdanovskaia et al. 2025 SI Table S13 (S reduction, Ir), 76 lines',
     "note": "A0''/B0'' zero-weighted in the authors' fit (only C0'' used); NOT scored"},
    # SI Table S14 '[3-2H, 4-13C]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5835.742 (16) | 5485.943 (17) | 2827.127 76 (66)
    {"label": '[3-2H, 4-13C]', "subs": {3: M_C13, 7: M_D},
     "abc_mhz": (5835.742, 5485.943, 2827.12776), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.016, 0.017, 0.00066),
     "source": 'Zdanovskaia et al. 2025 SI Table S14 (S reduction, Ir), 108 lines'},
    # SI Table S15 '[3-2H, 5-13C]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5770.615 (53) | 5543.966 (55) | 2826.924 86 (63)
    {"label": '[3-2H, 5-13C]', "subs": {4: M_C13, 7: M_D},
     "abc_mhz": (5770.615, 5543.966, 2826.92486), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.053, 0.055, 0.00063),
     "source": 'Zdanovskaia et al. 2025 SI Table S15 (S reduction, Ir), 91 lines'},
    # SI Table S16 '[3-2H, 6-13C]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5883.190 (32) | 5449.683 (27) | 2828.485 47 (30)
    {"label": '[3-2H, 6-13C]', "subs": {5: M_C13, 7: M_D},
     "abc_mhz": (5883.190, 5449.683, 2828.48547), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.032, 0.027, 0.00030),
     "source": 'Zdanovskaia et al. 2025 SI Table S16 (S reduction, Ir), 98 lines',
     "note": "98 lines, all degenerate (main text); full weight in the authors' fit; scored"},
    # SI Table S17 '[2,3,4,5,6-2H]-Pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5080.252 536 (75) | 4979.016 200 (66) | 2514.234 472 (49)
    {"label": '[2,3,4,5,6-2H]', "subs": {6: M_D, 7: M_D, 8: M_D, 9: M_D, 10: M_D},
     "abc_mhz": (5080.252536, 4979.016200, 2514.234472), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (0.000075, 0.000066, 0.000049),
     "source": 'Zdanovskaia et al. 2025 SI Table S17 (S reduction, Ir), 3622 lines'},
    # SI Table S18 '[2,3,4,5,6-2H, 15N]-Pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 4979.104 (30) | 4980.743 (30) | 2489.634 27 (15)
    {"label": '[2,3,4,5,6-2H, 15N]', "subs": {0: M_N15, 6: M_D, 7: M_D, 8: M_D, 9: M_D, 10: M_D},
     "abc_mhz": (4979.104, 4980.743, 2489.63427), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.030, 0.030, 0.00015),
     "source": 'Zdanovskaia et al. 2025 SI Table S18 (S reduction, Ir), 163 lines',
     "note": "A0 < B0 as printed (both reductions break down, kappa ~ 0.99998); only C0'' used in the authors' fit; NOT scored"},
    # SI Table S19 '[2,3,4,5,6-2H , 2-13C]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5065.454 22 (19) | 4905.949 29 (21) | 2491.885 226 (78)
    {"label": '[2,3,4,5,6-2H, 2-13C]', "subs": {1: M_C13, 6: M_D, 7: M_D, 8: M_D, 9: M_D, 10: M_D},
     "abc_mhz": (5065.45422, 4905.94929, 2491.885226), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00019, 0.00021, 0.000078),
     "source": 'Zdanovskaia et al. 2025 SI Table S19 (S reduction, Ir), 1208 lines'},
    # SI Table S20 '[2,3,4,5,6-2H , 3-13C]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5067.756 31 (16) | 4900.961 41 (16) | 2491.154 682 (73)
    {"label": '[2,3,4,5,6-2H, 3-13C]', "subs": {2: M_C13, 6: M_D, 7: M_D, 8: M_D, 9: M_D, 10: M_D},
     "abc_mhz": (5067.75631, 4900.96141, 2491.154682), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00016, 0.00016, 0.000073),
     "source": 'Zdanovskaia et al. 2025 SI Table S20 (S reduction, Ir), 1225 lines'},
    # SI Table S21 '[2,3,4,5,6-2H , 4-13C]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 4985.145 (21) | 4979.141 (21) | 2490.741 902 (64)
    {"label": '[2,3,4,5,6-2H, 4-13C]', "subs": {3: M_C13, 6: M_D, 7: M_D, 8: M_D, 9: M_D, 10: M_D},
     "abc_mhz": (4985.145, 4979.141, 2490.741902), "decimals": (3, 3, 6),
     "measured_sigma_mhz": (0.021, 0.021, 0.000064),
     "source": 'Zdanovskaia et al. 2025 SI Table S21 (S reduction, Ir), 545 lines',
     "note": "A0''/B0'' zero-weighted in the authors' fit (only C0'' used); NOT scored"},
    # SI Table S22 '[3,4,5,6-2H]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5335.162 8 (25) | 5042.982 1 (24) | 2592.091 232 (67)
    {"label": '[3,4,5,6-2H]', "subs": {7: M_D, 8: M_D, 9: M_D, 10: M_D},
     "abc_mhz": (5335.1628, 5042.9821, 2592.091232), "decimals": (4, 4, 6),
     "measured_sigma_mhz": (0.0025, 0.0024, 0.000067),
     "source": 'Zdanovskaia et al. 2025 SI Table S22 (S reduction, Ir), 397 lines'},
    # SI Table S23 '[2,4,5,6-2H]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5332.937 40 (26) | 5049.508 00 (28) | 2593.296 665 (87)
    {"label": '[2,4,5,6-2H]', "subs": {6: M_D, 8: M_D, 9: M_D, 10: M_D},
     "abc_mhz": (5332.93740, 5049.50800, 2593.296665), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00026, 0.00028, 0.000087),
     "source": 'Zdanovskaia et al. 2025 SI Table S23 (S reduction, Ir), 848 lines'},
    # SI Table S24 '[2,3,5,6-2H]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5417.681 65 (17) | 4979.133 43 (14) | 2594.199 953 (93)
    {"label": '[2,3,5,6-2H]', "subs": {6: M_D, 7: M_D, 9: M_D, 10: M_D},
     "abc_mhz": (5417.68165, 4979.13343, 2594.199953), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00017, 0.00014, 0.000093),
     "source": 'Zdanovskaia et al. 2025 SI Table S24 (S reduction, Ir), 947 lines'},
    # SI Table S25 '[2,5,6-2H]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5574.901 82 (18) | 5160.809 20 (15) | 2679.498 04 (17)
    {"label": '[2,5,6-2H]', "subs": {6: M_D, 9: M_D, 10: M_D},
     "abc_mhz": (5574.90182, 5160.80920, 2679.49804), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00018, 0.00015, 0.00017),
     "source": 'Zdanovskaia et al. 2025 SI Table S25 (S reduction, Ir), 1097 lines'},
    # SI Table S26 '[3,4,5-2H]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5434.142 35 (75) | 5266.588 52 (92) | 2674.069 83 (25)
    {"label": '[3,4,5-2H]', "subs": {7: M_D, 8: M_D, 9: M_D},
     "abc_mhz": (5434.14235, 5266.58852, 2674.06983), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00075, 0.00092, 0.00025),
     "source": 'Zdanovskaia et al. 2025 SI Table S26 (S reduction, Ir), 317 lines'},
    # SI Table S27 '[2,4,6-2H]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5482.212 (11) | 5230.970 (11) | 2676.385 31 (29)
    {"label": '[2,4,6-2H]', "subs": {6: M_D, 8: M_D, 10: M_D},
     "abc_mhz": (5482.212, 5230.970, 2676.38531), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.011, 0.011, 0.00029),
     "source": 'Zdanovskaia et al. 2025 SI Table S27 (S reduction, Ir), 277 lines'},
    # SI Table S28 '[2,3-2H]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5604.564 (12) | 5471.256 (14) | 2768.048 03 (48)
    {"label": '[2,3-2H]', "subs": {6: M_D, 7: M_D},
     "abc_mhz": (5604.564, 5471.256, 2768.04803), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.012, 0.014, 0.00048),
     "source": 'Zdanovskaia et al. 2025 SI Table S28 (S reduction, Ir), 125 lines'},
    # SI Table S29 '[2,5-2H]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5876.912 1 (98) | 5222.506 (11) | 2764.709 74 (48)
    {"label": '[2,5-2H]', "subs": {6: M_D, 9: M_D},
     "abc_mhz": (5876.9121, 5222.506, 2764.70974), "decimals": (4, 3, 5),
     "measured_sigma_mhz": (0.0098, 0.011, 0.00048),
     "source": 'Zdanovskaia et al. 2025 SI Table S29 (S reduction, Ir), 111 lines',
     "note": "A0'' zero-weighted in the authors' fit (B0'', C0'' used); NOT scored"},
    # SI Table S30 '[2,6-2H]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5598.540 44 (18) | 5482.370 84 (13) | 2769.420 651 (82)
    {"label": '[2,6-2H]', "subs": {6: M_D, 10: M_D},
     "abc_mhz": (5598.54044, 5482.37084, 2769.420651), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00018, 0.00013, 0.000082),
     "source": 'Zdanovskaia et al. 2025 SI Table S30 (S reduction, Ir), 938 lines'},
    # SI Table S31 '[3,4-2H]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5781.746 58 (16) | 5292.276 25 (10) | 2762.578 63 (11)
    {"label": '[3,4-2H]', "subs": {7: M_D, 8: M_D},
     "abc_mhz": (5781.74658, 5292.27625, 2762.57863), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00016, 0.00010, 0.00011),
     "source": 'Zdanovskaia et al. 2025 SI Table S31 (S reduction, Ir), 806 lines'},
    # SI Table S32 '[3,5-2H]-pyridine', S reduction Ir, A0 | B0 | C0 (MHz): 5620.175 86 (85) | 5434.287 00 (64) | 2762.311 21 (39)
    {"label": '[3,5-2H]', "subs": {7: M_D, 9: M_D},
     "abc_mhz": (5620.17586, 5434.28700, 2762.31121), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00085, 0.00064, 0.00039),
     "source": 'Zdanovskaia et al. 2025 SI Table S32 (S reduction, Ir), 202 lines'},
]
#: Kept as printed, not scored: the five species the authors' own structure fit down-weighted
#: (main text; pyridine_reSE.out weights). See the module docstring.
NOT_SCORED = ("[3-2H, 2-13C]", "[3-2H, 3-13C]", "[2,3,4,5,6-2H, 4-13C]", "[2,3,4,5,6-2H, 15N]",
              "[2,5-2H]")

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "pyridine",
    "name": "Pyridine",
    "formula": "c-C5H5N",
    "elems": ELEMS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    "species": SPECIES,
    "structure_source": PYRIDINE_RE_SE_SOURCE,
    "structure_type": "r_e",
    "geometry_re_source": PYRIDINE_RE_SE_SOURCE,
    # Largest BOND uncertainty as the source prints it (2σ): 0.2 mA, on N-C2 (dependent), C2-C3,
    # C3-C4 and C4-H. The cross-ring C4...N parameter is also 0.2 but is not a bond. Halved to 1σ:
    # 0.1 mA (the unrounded 1σ, pyridine_reSE.out, is at most 0.098 mA: C2-C3).
    "geometry_re_uncertainty_ma": 0.2,
    "constants_source": ("Zdanovskaia et al., J. Phys. Chem. A 129, 10737 (2025), SI Tables S1-S32: "
                         "A0, B0, C0, S reduction, Ir; uncertainty level not stated"),
    "bonds": {
        "N-C2": [(0, 1), (0, 5)],           # dependent in the source (footnote c)
        "C2-C3": [(1, 2), (5, 4)],
        "C3-C4": [(2, 3), (4, 3)],
        "C2-H": [(1, 6), (5, 10)],
        "C3-H": [(2, 7), (4, 9)],
        "C4-H": [(3, 8)],
        # "C4...N" (the cross-ring distance, a Table 4 parameter) is not a bond: listed here it
        # would be scored as one and pooled as a C-N bond offset.
    },
    "angles": {
        "C6-N-C2": [(5, 0, 1)],             # dependent in the source (footnote c)
        "N-C2-C3": [(0, 1, 2), (0, 5, 4)],  # dependent in the source (footnote c)
        "C2-C3-C4": [(1, 2, 3), (5, 4, 3)],
        "C3-C4-C5": [(2, 3, 4)],            # derived (360 - 2 x C3-C4-H), not printed
        "C3-C2-H": [(2, 1, 6), (4, 5, 10)],
        "N-C2-H": [(0, 1, 6), (0, 5, 10)],  # derived, not printed
        "C4-C3-H": [(3, 2, 7), (3, 4, 9)],
        "C3-C4-H": [(2, 3, 8), (4, 3, 8)],
    },
}
