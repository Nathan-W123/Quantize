"""Validation-molecule entry: oxazole (1,3-oxazole), c-C3H3NO (Cs, planar, 8 atoms). Standalone;
needs only numpy.

Every number below is transcribed from a downloaded source; oxazole.numbers.json (same folder)
gives each one with its table, row, column and the exact text line. The species rows were read
off the SI text by a parser (each row's printed tokens are quoted above it), cross-checked
against a second text extraction, against SI Table S31's determinable constants and main Table 2,
and read by eye on 300-dpi page images; the checks are recorded in oxazole.numbers.json "checks".

Source (structure AND constants, ONE paper)
-------------------------------------------
Esselman, Zdanovskaia, Atwood, Adkins, Kobayashi, Tsunekawa, Kobayashi, Sahoo, Stanton, Woods &
McMahon, "Improved Accuracy in Semi-Experimental Structure Determination by Resolving Problems
Associated with Rotation of Principal Inertial Axes of Isotopologues: Structures of 1,3-Oxazole
(c-C3H3NO)", J. Phys. Chem. A 130 (18), 3623-3641 (2026), doi 10.1021/acs.jpca.6c01535, CC-BY 4.0,
PMC13158917, PMID 42031557. Main text from the PMC JATS XML (the main PDF was not obtained); SI
jp6c01535_si_001.pdf (97 pages); the SI zip (jp6c01535_si_002.zip from
https://pmc-oa-opendata.s3.amazonaws.com/PMC13158917.1/ : CFOUR xrefit outputs) was used for
cross-checks only.

Structure (primary, r_e^SE): main-text Table 5, column "reSE(final) CCSD(T)/cc-pCVTZ
    (recommended)" (N_iso = 30, N_I = 57; SI Table S38 prints the same thirteen values): all 30
    isotopologues, A0'' and B0'' of three left out (see NOT_SCORED), CCSD(T)/cc-pCVTZ
    vibration-rotation corrections re-evaluated at the reSE(initial) geometry (the paper's
    principal-axis-rotation fix) and CCSD(T)/cc-pCVTZ electron-mass corrections. Uncertainties
    are 2σ AS PRINTED: Fig. 9 caption ("Uncertainties shown are 2σ and all corrections are
    calculated at the CCSD(T)/cc-pCVTZ level"), Fig. 10 caption ("Uncertainties shown are 2σ."),
    text ("All of the bond distances are determined with 2σ uncertainties of 0.0001 Å or
    0.0002 Å"); Table 5 itself states no level. Thirteen independent parameters (text: "the 13
    independent structural parameters are determined from 57 independent moments of inertia"):
    the seven bonds O-C2, O-C5, C2-N, C4-C5, C2-H, C4-H, C5-H and the six angles C5-O-C2, N-C2-O,
    C4-C5-O, O-C2-H, O-C5-H, C5-C4-H, exactly the z-matrix variables of the authors' fit
    (oxazole_reSE_redone.out), whose unrounded "Rfinal" rounds to all thirteen printed values and
    2 x "Stat. Uncert." to all thirteen printed 2σ. R N-C4, θC2-N-C4 and θN-C4-C5 carry a
    footnote marker: dependent (footnote b, "Values in italics are dependent parameters determined
    in an alternate Z-matrix"; they are the variables of oxazole_reSE_redone_alt.out). The builder
    takes the thirteen independent ones; the three dependent ones are kept for the check.
Structure (comparison): the same table's "reSE(initial) CCSD(T)/cc-pCVTZ" column (30
    isotopologues, 57 moments, corrections at the CCSD(T)/cc-pCVTZ geometry), kept as
    alt_geometry_re, and the computed "CCSD(T) BTE" column (no uncertainty, NOT a reference). The
    table's CCSD(T)/cc-pCV5Z column and SI Table S38's "2nd Iteration" column are not kept.
Ground-state constants: SI Tables S1-S30 (one per isotopologue; the SI has no single table of
    all A0, B0, C0), "S Reduction, IIIr representation", column "Experimental", A0, B0, C0 exactly
    as printed for all 30 isotopologues; for the parent (Table S1) the "Hyperfine Excluded"
    column, the fit the structure used (SI Table S31's parent determinable constants are built
    from it). S reduction rather than A reduction (I^r) because the other entries score
    S-reduced constants and the paper prints the S reduction in the main text (Table 2). SI p.
    S11: "IIIr values were converted from the IIIl representation output by SPFIT"; A0 >= B0 >=
    C0 keep their usual meaning. The CONFIDENCE LEVEL of the parenthesised uncertainties is NOT
    STATED; they are stored as printed in measured_sigma_mhz. The structure fit used the
    DETERMINABLE constants A0'', B0'', C0'' (SI Eqs. S1-S6, Table S31 "Mean" rows); the S-reduced
    A0, B0, C0 here differ from the fit's inputs by at most 0.0066 MHz.

Atom order (the paper's ring numbering, Fig. 1): 0 O1, 1 C2, 2 N3, 3 C4, 4 C5, 5 H2 (on C2), 6 H4
    (on C4), 7 H5 (on C5). [1-18O] -> O1; [3-15N] -> N3; [n-13C] -> 13C at Cn (C2 1, C4 3, C5 4);
    [n-2H] -> D on Cn (H2 5, H4 6, H5 7); so [2,4,5-2H, 4-13C] = {3: 13C, 5: D, 6: D, 7: D}. The
    parent's label is 'C3H3NO' as SI Table S31 and main Table 3 print it. Every placement equals
    the isotopomer mass line of the authors' own fit (oxazole_reSE_redone.out, z-matrix order O,
    C2, C5, N, C4, H(C2), H(C5), H(C4)), each species matched to its line by its determinable
    constants; no label conflict was found.
Frame: Cartesian, Angstrom, the molecule in the xy plane: O1 at the origin, C2 on +x, the ring
    on +y (C5 at θC5-O-C2 from +x).

Doubts
    * INITIAL vs FINAL. The recommended (final) column differs from the initial one most in
      R C2-N: 1.2879(3) -> 1.2885(2), +0.6 mA, more than the initial 2σ (the text: "others
      change by more than the original 2σ uncertainty (R C2-N)"; "The parameters with the
      largest relative change between the initial and final structures involve C2"). Also R C2-H
      -0.4, R C5-H +0.3, R O-C5 and R N-C4 -0.1 mA, θO-C2-H +0.104, θO-C5-H -0.069, θC5-C4-H
      -0.060, θN-C2-O -0.018 deg; the parent's rigid constants move by -0.90, -1.64, -0.64 MHz.
      The final column is primary (the paper's recommendation); the initial one is
      alt_geometry_re.
    * Which rows are dependent was NOT read from typography: the XML gives the three rows an EMPTY
      footnote marker in every column and drops italics, so footnote b (italic, alternate
      Z-matrix) cannot be told from c ("determined from other parameters using mathematical
      relationships"). For the r_e^SE columns the three values are exactly the variables of the
      authors' alternate-z-matrix fits (_alt.out, _redone_alt.out: 1.3924584 / 103.86765 /
      109.02445 initial, 1.3924134 / 103.86474 / 109.02550 final), i.e. dependent either way.
    * The final column's dependent rows come out of the printed independent values to rounding
      (R N-C4 1.39241, θC2-N-C4 103.8655, θN-C4-C5 109.0245 against 1.3924(2), 103.865(16),
      109.025(15)). The INITIAL column's do not quite: 1.39243, 103.870, 109.023 against
      1.3925(3), 103.868(21), 109.024(19) (-0.07 mA, 0.24 of 2σ): input rounding (the unrounded
      initial fit gives 1.39246, 103.868, 109.024). Comparison column only.
    * BTE: Table 6 prints R N-C4 (BTE) 1.3931, Table 5 1.3926; the BTE independent parameters
      give 1.39258, i.e. Table 5's (Table 6's is likely a slip). The BTE dependent angles built
      from the rounded independent ones are 103.877 and 109.026 deg against printed 103.873 and
      109.031. Computed column, not a reference. The paper notes that five of the thirteen BTE
      parameters "still fall slightly outside the 2σ limit" of the final r_e^SE ones.
    * Parent: main Table 1 prints the HYPERFINE-INCLUDED S III^r constants (10050.995 804 (47),
      9645.730 520 (45), 4919.403 233 (53)); SPECIES takes Table S1's hyperfine-EXCLUDED column,
      the one the structure fit used (Table S31's parent A0''(S) 10051.0015439 = 10050.993839 +
      2 DJ + 6 d2 from it). They differ by +1.97, -0.26, +0.21 kHz.
    * SI Table S31's S-reduction rows apply Eqs. S4-S6 as written for I^r (A + 2DJ + 6d2, ...) to
      the III^r constants (to <= 0.001 kHz for 29 species, [2,4-2H] 9.7 kHz); the III^r form
      would agree with the A reduction to <= 0.9 kHz for 20 species (2-48 kHz for ten few-line
      ones), so S31's systematic A''(A) - A''(S) = -0.006 and C''(A) - C''(S) = +0.006 MHz are
      this. Its "Mean" rows are not the averages of
      the two rows above them (-13 to +23 kHz in A'', -22 to +11 in B'', -3.9 to -2.6 in C'';
      not reproduced); the fit's inputs equal the Mean rows, except [1-18O] C0'' 4801.03780 vs
      4801.0322 (5.6 kHz), which is why Table 3's Δi0 for [1-18O] (0.05725) differs from the
      0.05737 of its S-reduced constants (Table 2: 0.057 375 (6)). All far below the engine's
      model error; A0, B0, C0 kept as printed (S31's A and S rows confirm every transcribed digit).
    * Eleven species are fitted from 22-381 lines with d1 and/or d2 held at computed
      CCSD(T)/cc-pCVTZ values (square brackets): [2-2H, 3-15N], [2-2H, 1-18O]
      (A0, B0 ± 23 kHz), [5-2H, 2-/4-/5-13C] (± 8-13 kHz), [2,4,5-2H, 2-/4-/5-13C] (± 2-14 kHz),
      [2,5-2H, 3-15N], [2,5-2H, 1-18O] (± 25 kHz) and [5-2H, 3-15N] (22 lines, A0, B0 ± 0.98,
      0.79 MHz). The other 19 are at most 1.5 kHz.
    * Beyond the repo's shift test (D-free species against the parent: all five pass, at most
      0.054 percentage points, [1-18O]; nearest wrong site 0.338, [4-13C] on C5), the heavy-atom
      shifts of the deuterated 13C/15N/18O species against their D-only partners pass for 16 of
      17 (wrong 13C sites >= 0.125); [2-2H, 1-18O] against [2-2H] is 0.0775, just over the 0.075
      line (O has one site, so no placement question; its A0, B0 carry ± 23 kHz).
    * The authors' xrefit outputs print an interatomic distance matrix whose H4 (on C4) entries
      are up to 0.00017 Å off the geometry of their own "Rfinal" (all five outputs alike); the
      program's calculated rotational constants follow Rfinal (to 0.0014 MHz with
      GEOMETRY_RE_XREFIT), so the matrix printout is a quirk and Rfinal is used.
    * Abstract: "0.013 to 0.025° in bond angles"; text: "the largest 2σ uncertainties equal to
      0.032°" (the initial column's θO-C5-H; the final column's largest is 0.025). Stored as
      printed.
    * Typography only (A0, B0, C0 unaffected): Table S21 prints ASCII hyphens for its minus
      signs; Tables S13 and S26 print fixed d1 as "−[0.038 764 1]" / "−[0.170]" (sign outside
      the bracket; Table S31 confirms the negative reading) and S26 h1 as "−[−0.000 107]"
      against a computed 0.000 107.
    * Masses: M_O18 is the benchmark module's (D-156); the authors' fit used 17.9991603 for 18O
      and 15.0001090 for 15N (M_N15 here 15.00010889888, NIST); immaterial.
NOT_SCORED: [5-2H, 3-15N], [2,5-2H, 1-18O] and [4,5-2H]: transcribed and kept in SPECIES, but
    left out of ENTRY["species"], because the recommended structure used only their C0'' (A and B
    weights 0 in oxazole_reSE_redone.out; main text: "we determined a semi-experimental
    structure excluding A0'' and B0'' for these three isotopologues"; Table 3 footnote d). The
    authors' concerns: [4,5-2H] (near-oblate, A0 - B0 = 48 MHz) shows the principal-axis-rotation
    problem (initial residuals -2.25 / +2.18 MHz in A / B); [2,5-2H, 1-18O] and [5-2H, 3-15N]
    have A''(A) - A''(S) of -0.049 and -0.053 MHz, and [5-2H, 3-15N] an inertial defect outside
    2σ of the mean.
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Copied from dev/monofluoro_references.py (module constants; M_O18 as decided in D-156):
M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507
M_N14 = 14.0030740048
M_O16, M_O18 = 15.9949146196, 17.9991610
# As in the thiazole, 1,2,4-triazole and pyridine entries (NIST "Atomic Weights and Isotopic
# Compositions", read 2026-11-26): 15N 15.00010889888(64).
M_N15 = 15.00010889888

ELEMS = ["O", "C", "N", "C", "C", "H", "H", "H"]
ATOM_LABELS = ["O1", "C2", "N3", "C4", "C5", "H2", "H4", "H5"]
PARENT_MASSES = [M_O16, M_C12, M_N14, M_C12, M_C12, M_H, M_H, M_H]

# ── Equilibrium structures (main-text Table 5; the same values in SI Table S38) ──
#: "reSE(final) CCSD(T)/cc-pCVTZ (recommended)", 30 isotopologues, N_I = 57: (value,
#: uncertainty AS PRINTED, 2σ). Å / deg. The thirteen INDEPENDENT parameters (the xrefit
#: z-matrix variables of oxazole_reSE_redone.out; SI Table S38 prints exactly these thirteen).
OXAZOLE_RE_SE = {
    "O-C2": (1.3512, 0.0002),         # RO–C2 (Å)       1.3512 (2)     xrefit R1
    "O-C5": (1.3667, 0.0002),         # RO–C5 (Å)       1.3667 (2)     xrefit R2
    "C2-N": (1.2885, 0.0002),         # RC2–N (Å)       1.2885 (2)     xrefit R3
    "C4-C5": (1.3491, 0.0002),        # RC4–C5 (Å)      1.3491 (2)     xrefit R4
    "C2-H": (1.0746, 0.0001),         # RC2–H (Å)       1.0746 (1)     xrefit R5
    "C4-H": (1.0740, 0.0001),         # RC4–H (Å)       1.0740 (1)     xrefit R7
    "C5-H": (1.0724, 0.0002),         # RC5–H (Å)       1.0724 (2)     xrefit R6
    "C5-O-C2": (103.955, 0.013),      # θC5–O–C2 (deg) 103.955 (13)    xrefit A1
    "N-C2-O": (115.067, 0.015),       # θN–C2–O (deg)  115.067 (15)    xrefit A2
    "C4-C5-O": (108.088, 0.014),      # θC4–C5–O (deg) 108.088 (14)    xrefit A3
    "O-C2-H": (116.758, 0.023),       # θO–C2–H (deg)  116.758 (23)    xrefit A4
    "O-C5-H": (116.864, 0.025),       # θO–C5–H (deg)  116.864 (25)    xrefit A5
    "C5-C4-H": (129.045, 0.025),      # θC5–C4–H (deg) 129.045 (25)    xrefit A6
}
#: Same column, the three rows with a footnote marker (footnote b, "Values in italics are
#: dependent parameters determined in an alternate Z-matrix"): dependent, 2σ as printed. They
#: are the variables of the authors' alternate z-matrix fit (oxazole_reSE_redone_alt.out R2,
#: A1, A3: 1.3924133622, 103.8647388130, 109.0254969033).
OXAZOLE_RE_SE_DEPENDENT = {
    "N-C4": (1.3924, 0.0002),         # RN–C4 (Å)       1.3924 (2)
    "C2-N-C4": (103.865, 0.016),      # θC2–N–C4 (deg) 103.865 (16)
    "N-C4-C5": (109.025, 0.015),      # θN–C4–C5 (deg) 109.025 (15)
}
OXAZOLE_RE_SE_SIGMA_LEVEL = "2sigma"   # Fig. 9 and Fig. 10 captions and the text, as stated
#: The same, halved to 1σ (arithmetic on the printed 2σ, nothing else).
OXAZOLE_RE_SE_1SIGMA = {k: (v, u / 2.0) for k, (v, u) in OXAZOLE_RE_SE.items()}
OXAZOLE_RE_SE_SOURCE = (
    "r_e^SE, Esselman, Zdanovskaia, Atwood, Adkins, Kobayashi, Tsunekawa, Kobayashi, Sahoo, "
    "Stanton, Woods & McMahon, J. Phys. Chem. A 130, 3623 (2026), doi 10.1021/acs.jpca.6c01535, "
    "Table 5 'reSE(final) CCSD(T)/cc-pCVTZ (recommended)' (30 isotopologues, 57 moments; "
    "CCSD(T)/cc-pCVTZ vibration-rotation corrections at the reSE(initial) geometry, electron-mass "
    "corrections): r(O-C2) = 1.3512(2), r(O-C5) = 1.3667(2), r(C2-N) = 1.2885(2), r(C4-C5) = "
    "1.3491(2), r(C2-H) = 1.0746(1), r(C4-H) = 1.0740(1), r(C5-H) = 1.0724(2) A, C5-O-C2 = "
    "103.955(13), N-C2-O = 115.067(15), C4-C5-O = 108.088(14), O-C2-H = 116.758(23), O-C5-H = "
    "116.864(25), C5-C4-H = 129.045(25) deg; dependent r(N-C4) = 1.3924(2) A; 2-sigma")
#: The authors' unrounded fit (SI zip, oxazole_reSE_redone.out, "Rfinal"). Comparison only:
#: rounds to every printed independent value above.
OXAZOLE_RE_SE_XREFIT = {
    "O-C2": 1.3512433545, "O-C5": 1.3666718753, "C2-N": 1.2884788897, "C4-C5": 1.3490977166,
    "C2-H": 1.0746347688, "C4-H": 1.0739673070, "C5-H": 1.0724228713,
    "C5-O-C2": 103.9545001721, "N-C2-O": 115.0669793345, "C4-C5-O": 108.0882837273,
    "O-C2-H": 116.7581536215, "O-C5-H": 116.8638855145, "C5-C4-H": 129.0453283643,
}
#: Table 5 "reSE(initial) CCSD(T)/cc-pCVTZ" (30 isotopologues, 57 moments, corrections at the
#: CCSD(T)/cc-pCVTZ geometry), 2σ as printed. Comparison column (see Doubts: C2-N moves 0.6 mA).
OXAZOLE_RE_SE_INITIAL = {
    "O-C2": (1.3512, 0.0003), "O-C5": (1.3668, 0.0002), "C2-N": (1.2879, 0.0003),
    "C4-C5": (1.3491, 0.0003), "C2-H": (1.0750, 0.0002), "C4-H": (1.0740, 0.0002),
    "C5-H": (1.0721, 0.0002), "C5-O-C2": (103.946, 0.017), "N-C2-O": (115.085, 0.020),
    "C4-C5-O": (108.076, 0.018), "O-C2-H": (116.654, 0.030), "O-C5-H": (116.933, 0.032),
    "C5-C4-H": (129.105, 0.032),
}
OXAZOLE_RE_SE_INITIAL_DEPENDENT = {
    "N-C4": (1.3925, 0.0003), "C2-N-C4": (103.868, 0.021), "N-C4-C5": (109.024, 0.019),
}
#: Table 5 "CCSD(T) BTE" column: COMPUTED best theoretical estimate r_e, no uncertainty.
#: Kept only to show the r_e^SE - r_e gap; NOT a reference.
OXAZOLE_RE_BTE = {
    "O-C2": 1.3518, "O-C5": 1.3672, "C2-N": 1.2887, "C4-C5": 1.3493, "C2-H": 1.0748,
    "C4-H": 1.0741, "C5-H": 1.0726, "C5-O-C2": 103.935, "N-C2-O": 115.065, "C4-C5-O": 108.097,
    "O-C2-H": 116.752, "O-C5-H": 116.850, "C5-C4-H": 129.086,
}
#: Table 5's BTE N-C4 (Table 6 prints 1.3931 for the same quantity: see Doubts).
OXAZOLE_RE_BTE_OTHER = {"N-C4": 1.3926, "C2-N-C4": 103.873, "N-C4-C5": 109.031}
PARAM_ORDER = ("O-C2", "O-C5", "C2-N", "C4-C5", "C2-H", "C4-H", "C5-H",
               "C5-O-C2", "N-C2-O", "C4-C5-O", "O-C2-H", "O-C5-H", "C5-C4-H")


def oxazole_geometry_re(r_oc2, r_oc5, r_c2n, r_c4c5, r_c2h, r_c4h, r_c5h,
                        a_c5oc2, a_nc2o, a_c4c5o, a_oc2h, a_oc5h, a_c5c4h):
    """Planar Cs oxazole in this file's atom order (O1, C2, N3, C4, C5, H2, H4, H5) from the
    thirteen independent parameters of Table 5 (Å, degrees), in the xy plane.

    The authors' z-matrix (oxazole_reSE_redone.out), in Cartesian form: O1 at the origin, C2
    on +x at r(O-C2); C5 at r(O-C5) and θC5-O-C2 from +x, on +y. N3 from C2 by r(C2-N) and
    θN-C2-O, C4 from C5 by r(C4-C5) and θC4-C5-O (each of the two mirror choices about the
    bond to O1, the one into the ring: N3 on +y, C4 the nearer to C2). H2 from C2 by r(C2-H)
    and θO-C2-H, H5 from C5 by r(C5-H) and θO-C5-H, H4 from C4 by r(C4-H) and θC5-C4-H, each
    on the side away from the ring centre. r(N-C4), θC2-N-C4 and θN-C4-C5 follow (the
    source's dependent parameters).
    """
    def rot(v, deg):
        t = np.radians(deg)
        return np.array([np.cos(t) * v[0] - np.sin(t) * v[1], np.sin(t) * v[0] + np.cos(t) * v[1]])

    def unit(v):
        return v / np.linalg.norm(v)

    def place(origin, toward, r, deg, pick):
        """Atom at distance r from origin, deg from the origin->toward direction; of the two
        mirror choices, the one pick() prefers (smallest)."""
        u = unit(toward - origin)
        cands = [origin + r * rot(u, +deg), origin + r * rot(u, -deg)]
        return min(cands, key=pick)

    o1 = np.zeros(2)
    c2 = np.array([r_oc2, 0.0])
    c5 = r_oc5 * np.array([np.cos(np.radians(a_c5oc2)), np.sin(np.radians(a_c5oc2))])
    n3 = place(c2, o1, r_c2n, a_nc2o, lambda p: -p[1])                       # into the ring
    c4 = place(c5, o1, r_c4c5, a_c4c5o, lambda p: np.linalg.norm(p - c2))    # into the ring
    ring = np.mean([o1, c2, n3, c4, c5], axis=0)
    away = lambda p: -np.linalg.norm(p - ring)                               # noqa: E731
    h2 = place(c2, o1, r_c2h, a_oc2h, away)
    h5 = place(c5, o1, r_c5h, a_oc5h, away)
    h4 = place(c4, c5, r_c4h, a_c5c4h, away)
    xy = [o1, c2, n3, c4, c5, h2, h4, h5]
    return np.array([[p[0], p[1], 0.0] for p in xy])


GEOMETRY_RE = oxazole_geometry_re(*(OXAZOLE_RE_SE[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_INITIAL = oxazole_geometry_re(*(OXAZOLE_RE_SE_INITIAL[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_XREFIT = oxazole_geometry_re(*(OXAZOLE_RE_SE_XREFIT[k] for k in PARAM_ORDER))
GEOMETRY_BTE = oxazole_geometry_re(*(OXAZOLE_RE_BTE[k] for k in PARAM_ORDER))

# ── Ground-state constants ───────────────────────────────────────────────────
CONSTANTS_KIND = ("A0, B0, C0, S reduction, III^r (SI Tables S1-S30, 'Experimental'; the parent's "
                  "'Hyperfine Excluded' column), all 30 isotopologues")
SIGMA_LEVEL_CONSTANTS = "not stated by the source (printed parenthesised uncertainties)"
#: label, subs {atom index: mass}, (A0, B0, C0) MHz as printed, decimals as printed, the printed
#: parenthesised uncertainty converted to MHz (level not stated). The parent is first. All 30
#: are the isotopologues of the recommended structure, in the SI's table order (S1-S30, the
#: isotopologue numbers 001-027 and 029-031 of SI p. S10); labels as the SI table titles print
#: them, the parent's as its formula.
SPECIES = [
    # SI Table S1 (S reduction, III^r, hyperfine excluded), p. S11: 10050.993 839 (60) | 9645.730 777 (52) | 4919.403 024 (48)
    {"label": 'C3H3NO', "subs": {},
     "abc_mhz": (10050.993839, 9645.730777, 4919.403024), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (6e-05, 5.2e-05, 4.8e-05)},
    # SI Table S2 (S reduction, III^r), p. S15: 9835.057 79 (27) | 9636.714 74 (23) | 4864.781 108 (94)
    {"label": '[2-13C]', "subs": {1: M_C13},
     "abc_mhz": (9835.05779, 9636.71474, 4864.781108), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00027, 0.00023, 9.4e-05)},
    # SI Table S3 (S reduction, III^r), p. S17: 9899.115 64 (23) | 9539.316 17 (19) | 4855.289 258 (91)
    {"label": '[4-13C]', "subs": {3: M_C13},
     "abc_mhz": (9899.11564, 9539.31617, 4855.289258), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00023, 0.00019, 9.1e-05)},
    # SI Table S4 (S reduction, III^r), p. S19: 9938.119 97 (28) | 9512.562 17 (23) | 4857.691 245 (97)
    {"label": '[5-13C]', "subs": {4: M_C13},
     "abc_mhz": (9938.11997, 9512.56217, 4857.691245), "decimals": (5, 5, 6),
     "measured_sigma_mhz": (0.00028, 0.00023, 9.7e-05)},
    # SI Table S5 (S reduction, III^r), p. S21: 10042.273 02 (40) | 9395.358 11 (25) | 4851.377 16 (21)
    {"label": '[3-15N]', "subs": {2: M_N15},
     "abc_mhz": (10042.27302, 9395.35811, 4851.37716), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.0004, 0.00025, 0.00021)},
    # SI Table S6 (S reduction, III^r), p. S23: 10014.349 40 (58) | 9232.046 62 (47) | 4801.031 25 (22)
    {"label": '[1-18O]', "subs": {0: M_O18},
     "abc_mhz": (10014.34940, 9232.04662, 4801.03125), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00058, 0.00047, 0.00022)},
    # SI Table S7 (S reduction, III^r), p. S25: 9649.659 500 (87) | 9207.276 481 (76) | 4709.223 406 (89)
    {"label": '[2-2H]', "subs": {5: M_D},
     "abc_mhz": (9649.659500, 9207.276481, 4709.223406), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (8.7e-05, 7.6e-05, 8.9e-05)},
    # SI Table S8 (S reduction, III^r), p. S27: 9801.517 2 (10) | 9005.691 63 (94) | 4690.937 16 (14)
    {"label": '[4-2H]', "subs": {6: M_D},
     "abc_mhz": (9801.5172, 9005.69163, 4690.93716), "decimals": (4, 5, 5),
     "measured_sigma_mhz": (0.001, 0.00094, 0.00014)},
    # SI Table S9 (S reduction, III^r), p. S29: 9884.523 81 (12) | 8959.632 117 (97) | 4697.285 37 (10)
    {"label": '[5-2H]', "subs": {7: M_D},
     "abc_mhz": (9884.52381, 8959.632117, 4697.28537), "decimals": (5, 6, 5),
     "measured_sigma_mhz": (0.00012, 9.7e-05, 0.0001)},
    # SI Table S10 (S reduction, III^r), p. S31: 9650.277 51 (62) | 9027.932 94 (71) | 4661.985 74 (26)
    {"label": '[2-2H, 2-13C]', "subs": {1: M_C13, 5: M_D},
     "abc_mhz": (9650.27751, 9027.93294, 4661.98574), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00062, 0.00071, 0.00026)},
    # SI Table S11 (S reduction, III^r), p. S33: 9580.090 9 (15) | 9036.856 1 (13) | 4647.895 80 (30)
    {"label": '[2-2H, 4-13C]', "subs": {3: M_C13, 5: M_D},
     "abc_mhz": (9580.0909, 9036.8561, 4647.89580), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0015, 0.0013, 0.0003)},
    # SI Table S12 (S reduction, III^r), p. S35: 9602.779 28 (70) | 9025.216 36 (65) | 4650.145 24 (30)
    {"label": '[2-2H, 5-13C]', "subs": {4: M_C13, 5: M_D},
     "abc_mhz": (9602.77928, 9025.21636, 4650.14524), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.0007, 0.00065, 0.0003)},
    # SI Table S13 (S reduction, III^r), p. S37: 9444.531 (23) | 9160.262 (23) | 4647.731 76 (41)
    {"label": '[2-2H, 3-15N]', "subs": {2: M_N15, 5: M_D},
     "abc_mhz": (9444.531, 9160.262, 4647.73176), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.023, 0.023, 0.00041)},
    # SI Table S14 (S reduction, III^r), p. S39: 9315.305 (23) | 9106.207 (23) | 4602.433 39 (72)
    {"label": '[2-2H, 1-18O]', "subs": {0: M_O18, 5: M_D},
     "abc_mhz": (9315.305, 9106.207, 4602.43339), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.023, 0.023, 0.00072)},
    # SI Table S15 (S reduction, III^r), p. S41: 9530.681 737 (48) | 8536.920 327 (46) | 4501.080 919 (58)
    {"label": '[2,5-2H]', "subs": {5: M_D, 7: M_D},
     "abc_mhz": (9530.681737, 8536.920327, 4501.080919), "decimals": (6, 6, 6),
     "measured_sigma_mhz": (4.8e-05, 4.6e-05, 5.8e-05)},
    # SI Table S16 (S reduction, III^r), p. S43: 9504.021 61 (40) | 8396.067 62 (30) | 4455.751 99 (17)
    {"label": '[2,5-2H, 2-13C]', "subs": {1: M_C13, 5: M_D, 7: M_D},
     "abc_mhz": (9504.02161, 8396.06762, 4455.75199), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.0004, 0.0003, 0.00017)},
    # SI Table S17 (S reduction, III^r), p. S45: 9338.627 63 (27) | 8492.944 78 (21) | 4445.739 96 (14)
    {"label": '[2,5-2H, 4-13C]', "subs": {3: M_C13, 5: M_D, 7: M_D},
     "abc_mhz": (9338.62763, 8492.94478, 4445.73996), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00027, 0.00021, 0.00014)},
    # SI Table S18 (S reduction, III^r), p. S47: 9529.028 18 (31) | 8356.212 36 (24) | 4449.962 86 (15)
    {"label": '[2,5-2H, 5-13C]', "subs": {4: M_C13, 5: M_D, 7: M_D},
     "abc_mhz": (9529.02818, 8356.21236, 4449.96286), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00031, 0.00024, 0.00015)},
    # SI Table S19 (S reduction, III^r), p. S49: 9416.101 0 (15) | 8417.864 6 (11) | 4442.400 44 (23)
    {"label": '[2,5-2H, 3-15N]', "subs": {2: M_N15, 5: M_D, 7: M_D},
     "abc_mhz": (9416.1010, 8417.8646, 4442.40044), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0015, 0.0011, 0.00023)},
    # SI Table S20 (S reduction, III^r), p. S51: 9128.162 (25) | 8522.499 (24) | 4405.364 83 (22)
    {"label": '[2,5-2H, 1-18O]', "subs": {0: M_O18, 5: M_D, 7: M_D},
     "abc_mhz": (9128.162, 8522.499, 4405.36483), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.025, 0.024, 0.00022)},
    # SI Table S21 (S reduction, III^r), p. S53: 9510.525 65 (37) | 8531.252 78 (41) | 4494.965 20 (20)
    {"label": '[2,4-2H]', "subs": {5: M_D, 6: M_D},
     "abc_mhz": (9510.52565, 8531.25278, 4494.96520), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00037, 0.00041, 0.0002)},
    # SI Table S22 (S reduction, III^r), p. S55: 9007.906 14 (55) | 8959.735 62 (58) | 4489.677 79 (16)
    {"label": '[4,5-2H]', "subs": {6: M_D, 7: M_D},
     "abc_mhz": (9007.90614, 8959.73562, 4489.67779), "decimals": (5, 5, 5),
     "measured_sigma_mhz": (0.00055, 0.00058, 0.00016)},
    # SI Table S23 (S reduction, III^r), p. S57: 8978.045 39 (11) | 8282.223 547 (90) | 4306.085 048 (92)
    {"label": '[2,4,5-2H]', "subs": {5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (8978.04539, 8282.223547, 4306.085048), "decimals": (5, 6, 6),
     "measured_sigma_mhz": (0.00011, 9e-05, 9.2e-05)},
    # SI Table S24 (S reduction, III^r), p. S59: 9774.000 8 (83) | 8860.486 6 (93) | 4645.061 99 (56)
    {"label": '[5-2H, 2-13C]', "subs": {1: M_C13, 7: M_D},
     "abc_mhz": (9774.0008, 8860.4866, 4645.06199), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0083, 0.0093, 0.00056)},
    # SI Table S25 (S reduction, III^r), p. S61: 9631.611 (13) | 8960.106 (13) | 4639.491 77 (52)
    {"label": '[5-2H, 4-13C]', "subs": {3: M_C13, 7: M_D},
     "abc_mhz": (9631.611, 8960.106, 4639.49177), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.013, 0.013, 0.00052)},
    # SI Table S26 (S reduction, III^r), p. S63: 9868.535 (13) | 8780.665 (13) | 4644.075 81 (62)
    {"label": '[5-2H, 5-13C]', "subs": {4: M_C13, 7: M_D},
     "abc_mhz": (9868.535, 8780.665, 4644.07581), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.013, 0.013, 0.00062)},
    # SI Table S27 (S reduction, III^r), p. S65: 9859.43 (98) | 8746.45 (79) | 4632.446 6 (28)
    {"label": '[5-2H, 3-15N]', "subs": {2: M_N15, 7: M_D},
     "abc_mhz": (9859.43, 8746.45, 4632.4466), "decimals": (2, 2, 4),
     "measured_sigma_mhz": (0.98, 0.79, 0.0028)},
    # SI Table S28 (S reduction, III^r), p. S67: 8978.291 7 (22) | 8123.228 8 (38) | 4262.756 63 (31)
    {"label": '[2,4,5-2H, 2-13C]', "subs": {1: M_C13, 5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (8978.2917, 8123.2288, 4262.75663), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0022, 0.0038, 0.00031)},
    # SI Table S29 (S reduction, III^r), p. S69: 8911.825 6 (19) | 8161.267 7 (36) | 4258.081 09 (30)
    {"label": '[2,4,5-2H, 4-13C]', "subs": {3: M_C13, 5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (8911.8256, 8161.2677, 4258.08109), "decimals": (4, 4, 5),
     "measured_sigma_mhz": (0.0019, 0.0036, 0.0003)},
    # SI Table S30 (S reduction, III^r), p. S71: 8924.645 (14) | 8157.699 (13) | 4260.035 14 (28)
    {"label": '[2,4,5-2H, 5-13C]', "subs": {4: M_C13, 5: M_D, 6: M_D, 7: M_D},
     "abc_mhz": (8924.645, 8157.699, 4260.03514), "decimals": (3, 3, 5),
     "measured_sigma_mhz": (0.014, 0.013, 0.00028)},
]
#: Kept as printed, not scored: the three species whose A0'' and B0'' the authors left out of
#: the recommended structure (zero weight in oxazole_reSE_redone.out; main text: "we determined
#: a semi-experimental structure excluding A0'' and B0'' for these three isotopologues"; Table 3
#: footnote d). Only their C0'' entered it. See the module docstring.
NOT_SCORED = ("[5-2H, 3-15N]", "[2,5-2H, 1-18O]", "[4,5-2H]")

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "oxazole",
    "name": "Oxazole",
    "formula": "c-C3H3NO",
    "elems": ELEMS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    # The 27 species whose three constants the recommended structure used; the NOT_SCORED
    # three stay in SPECIES above.
    "species": [{"label": s["label"], "subs": dict(s["subs"]), "abc_mhz": s["abc_mhz"],
                 "decimals": s["decimals"], "measured_sigma_mhz": s["measured_sigma_mhz"]}
                for s in SPECIES if s["label"] not in NOT_SCORED],
    "structure_source": OXAZOLE_RE_SE_SOURCE,
    "structure_type": "r_e",
    "geometry_re_source": OXAZOLE_RE_SE_SOURCE,
    # Largest bond uncertainty as the source prints it (2σ): 0.2 mA, on RO-C2, RO-C5, RC2-N,
    # RC4-C5, RC5-H and the dependent RN-C4 (the text: "All of the bond distances are
    # determined with 2σ uncertainties of 0.0001 Å or 0.0002 Å"). Halved to 1σ: 0.1 mA (the
    # unrounded 1σ, oxazole_reSE_redone.out "Stat. Uncert.", is at most 0.122 mA: C4-C5; N-C4
    # 0.107 mA in oxazole_reSE_redone_alt.out), inside RE_REFERENCE_MAX_UNCERTAINTY_MA = 0.5.
    "geometry_re_uncertainty_ma": 0.2,
    "constants_source": ("Esselman et al., J. Phys. Chem. A 130, 3623 (2026), SI Tables S1-S30: "
                         "A0, B0, C0, S reduction, III^r (parent: hyperfine-excluded fit), the 27 "
                         "isotopologues whose three constants its recommended structure used "
                         "([5-2H, 3-15N], [2,5-2H, 1-18O], [4,5-2H] gave it only C0'' and are "
                         "not scored); uncertainty level not stated"),
    "bonds": {
        "O-C2": [(0, 1)],
        "O-C5": [(0, 4)],
        "C2-N": [(1, 2)],
        "N-C4": [(2, 3)],       # dependent (closes the ring): built 1.39241, printed 1.3924 (2)
        "C4-C5": [(3, 4)],
        "C2-H": [(1, 5)],
        "C4-H": [(3, 6)],
        "C5-H": [(4, 7)],
    },
    # The six independent angles. The dependent ones, if wanted, are "C2-N-C4": [(1, 2, 3)]
    # and "N-C4-C5": [(2, 3, 4)] (built: 103.865, 109.025 deg; printed 103.865 (16), 109.025 (15)).
    "angles": {
        "C5-O-C2": [(4, 0, 1)],
        "N-C2-O": [(2, 1, 0)],
        "C4-C5-O": [(3, 4, 0)],
        "O-C2-H": [(0, 1, 5)],
        "O-C5-H": [(0, 4, 7)],
        "C5-C4-H": [(4, 3, 6)],
    },
    "alt_geometry_re": GEOMETRY_RE_INITIAL,
    "alt_geometry_re_source": ("the same paper's Table 5 'reSE(initial) CCSD(T)/cc-pCVTZ' column "
                               "(30 isotopologues, 57 moments, corrections at the CCSD(T)/cc-pCVTZ "
                               "geometry), 2-sigma"),
    "computed_geometry_re_bte": GEOMETRY_BTE,
}
