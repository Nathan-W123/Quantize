"""Validation-molecule entry: hydrazoic acid, HN3 (Cs, planar, trans, 4 atoms). Standalone;
needs only numpy.

Every number below is transcribed from a downloaded source; hydrazoic_acid.numbers.json (same
folder) gives each one with its file, table, row, column and the exact text line. The rows were
read off the text by a parser (each species' printed tokens are quoted above it), checked against
two more text extractions (pdftotext -raw and plain pdftotext: all 30 structure, 210 Owen and 154
Amberger tokens found in both) and read by eye on page images (paper Fig. 1, Fig. 2, Tables II and
III; Owen Eq. 2.S1 and Table 2.6; Amberger Tables 4.4 and 4.5). The checks are recorded in
hydrazoic_acid.numbers.json "checks". An independent re-read (2026-12-25: own parses, page images,
an own isotope-shift site test and a refit of the 42 moments) found 0 wrong values.

Sources
-------
Structure (primary, r_e^SE): Owen, Sahoo, Esselman, Stanton, Woods & McMahon, "Semi-experimental
    equilibrium (r_e^SE) and theoretical structures of hydrazoic acid (HN3)", J. Chem. Phys. 157,
    034303 (2022), doi 10.1063/5.0101064 (the NSF PAR copy,
    https://par.nsf.gov/servlets/purl/10433931, 9 pages in the publisher's layout). Table III,
    column "cc-pCV5Z": the least-squares fit of the five parameters to the 42 moments of inertia of
    14 isotopologues, with CCSD(T)/cc-pCV5Z corrections for BOTH vibration-rotation coupling (VPT2,
    1/2 sum alpha) AND electron-mass distribution (magnetic-property calculations, the rotational g
    tensor: -eta g^bb B with eta = m_e/m_p). Table III footnote a: "Evaluated from the average
    determinable rotational constants of 14 isotopologues with corrections for vibration–rotation
    coupling and electron-mass distribution computed at CCSD(T) using the specified basis set." It
    is the structure of Fig. 2, of Table IV's N_iso = 14 row and of Table V's last column.
    Uncertainties are 2σ statistical AS PRINTED: Fig. 2 caption ("Semi-experimental equilibrium
    structure (r_e^SE) of hydrazoic acid with 2σ statistical uncertainties from least-squares
    fitting the isotopologue moments of inertia, after applying computed corrections
    [CCSD(T)/cc-pCV5Z] for the effects vibration–rotation coupling and electron-mass distribution"),
    abstract ("uncertainties in the bond distances and angles of less than 0.0006 Å and 0.08°"; "the
    statistical uncertainties (2σ) of the corresponding re SE structural parameters"), conclusions
    ("the statistical uncertainties (2σ)"); Table III itself states no level. A refit (Doubts) gives
    every printed uncertainty of the five basis columns as twice the least-squares standard error.
Structure (comparison, NOT scored): the same table's "CBS" column (alt_geometry_re) and
    "cc-pCVTZ" column (GEOMETRY_RE_CCPCVTZ): r_e^SE from the same data with the corrections
    extrapolated to the basis-set limit (Owen Eq. 2.S2) or at cc-pCVTZ. The ANO2 (the structure
    of Amberger et al. 2015), cc-pCVDZ and cc-pCVQZ columns are kept as numbers only. Computed,
    no uncertainty, NOT references: Table V's CCSD(T)/cc-pCV6Z optimum and its "BTE" (the 6Z
    optimum plus Delta R(best)), kept below (computed_geometry_re_bte).
Ground-state constants (abc_mhz): the constants the structure fit used, from A. N. Owen's PhD
    dissertation ("Computational Methods Applied to the Study of the Structure, Spectra, and
    Reactivity of Small Organic Molecules", UW-Madison 2022,
    https://asset.library.wisc.edu/1711.dl/MQHQHT4H4KOAU8B/R/file-12655.pdf), whose chapter 2 is
    the paper with its SI. Table 2.6 (dissertation pp. 61-67), row "B0x": A, B and C for all 14
    species, three decimals, no uncertainty (caption: "The ground state rotational constants
    (B0x) are the average determinable rotational constants taken from Amberger et al. 2015"; the
    paper's methods: "The average “determinable rotational constants” (A0′′, B0′′, and C0′′) for
    14 isotopologues of HN3 (determined from the spectroscopic constants in both A- and S-reduced
    Hamiltonians, Ir representation), were taken directly from the supplementary material of our
    previous work"). That supplement (Amberger et al., J. Chem. Phys. 143, 104310 (2015)) was not
    obtained; Table 2.6 is the authors' own listing of the same inputs. Owen's Table 2.3 repeats
    the paper's Table III (all 30 values identical).
Uncertainties (measured_sigma_mhz): B. K. Amberger's PhD dissertation ("Millimeter-wave
    spectroscopy of highly nitrogenous molecules of potential astrochemical interest", UW-Madison
    2015, https://asset.library.wisc.edu/1711.dl/SAHYHFANCRJUT8F/R/file-c3e80.pdf), chapter 4 (the
    2015 paper's work): Table 4.4 (the seven H species) and Table 4.5 (the seven D species),
    "Spectroscopic parameters for isotopologues of HN3 in the S-reduced Hamiltonian Ir
    representation. The derived determinable constants (A0′′, B0′′, and C0′′) are also shown." The
    parenthesised uncertainties of A0(S), B0(S), C0(S); their CONFIDENCE LEVEL is NOT STATED. The
    determinable constants carry none of their own; propagating DJ, DJK, d1 and d2's printed
    uncertainties into B0'', C0'' (Eqs. 4.5, 4.6, correlations ignored) would enlarge them by at
    most 5 % (HN15N15N), so they are not added. DK is held fixed (square brackets) in the fits of
    HN15NN, H15N15NN, H15NN15N and HN15N15N.

Owen against Amberger (every species; numbers.json checks.owen_vs_amberger)
    * A: Owen's A0'' minus Amberger's S-reduced A0(S) is +0.007 to +0.010 MHz (0.1 to 0.6 σ).
    * FLAG, B and C: Owen's B0'', C0'' minus Amberger's B0(S), C0(S) is +0.43 to +0.81 MHz on all
      28, 238 to 1443 σ: past both 3σ and 0.1 MHz. Not a transcription slip: these are different
      quantities. Amberger's Eqs. 4.4-4.6 (A'' = A + 2DJ + 6d2, B'' = B + 2DJ + DJK + 2d1 + 4d2,
      C'' = C + 2DJ + DJK - 2d1 + 4d2) carry HN3's large DJK (420 to 798 kHz, from its large A),
      and applied to the printed S constants they give Amberger's printed A0'', B0'', C0'' to
      <= 0.5 kHz (A; their last printed digit) and <= 6 Hz (B, C).
    * Owen's values minus Amberger's S-derived A0'', B0'', C0'': -2.0 to 0 kHz (A), -0.46 to
      +0.92 kHz (B), -0.59 to +0.44 kHz (C): Owen's are the averages of the A- and S-derived
      determinable constants, rounded to 1 kHz (Amberger: "the two sets of values were virtually
      identical anyway"; his Table 4.1 parent: from A 611034.142, 12034.9836, 11782.2871; from S
      611034.145, 12034.9836, 11782.2871).
    The full table (Owen value, Amberger value ± σ, difference) is in the module's AMBERGER_S and
    in numbers.json; the scored constants are the determinable ones, as the fit used them.

Atom order (the paper's numbering, Fig. 1 and Table III): 0 N1 (bonded to H), 1 N2 (central),
    2 N3 (terminal), 3 H. Labels are Owen Table 2.6's (the paper's Table II prints the same set),
    with the parent named "HN3" where Owen prints "normal": [n-15N] -> 15N at N_n (index n - 1),
    [2H] -> D at H (index 3); "[2H, 1,3-15N]" -> {3: D, 0: 15N, 2: 15N}. Amberger writes the atoms
    in bond order H-N-N-N (H15NNN = 15N next to H = [1-15N], HNN15N = [3-15N], D15NN15N =
    [2H, 1,3-15N]); each species' amberger_label is its row there. Every placement is checked
    from the numbers (numbers.json checks): with the Eq. 2.S1 equilibrium constants (below) at
    the cc-pCV5Z geometry, the right placement misses B and C by <= 31 ppm and every other
    placement of the same 15N by >= 1989 ppm; the heavy-atom isotope shifts (against the parent,
    or against [2H] for the D species) leave <= 0.055 percentage points at the right sites and
    >= 0.87 at every wrong one.
Frame: Cartesian, Angstrom, in the xy plane: N1 at the origin, N2 on +x, H on +y, N3 on -y
    (trans: H and N3 on opposite sides of the N1-N2 bond, as Fig. 2 draws it). The cis
    arrangement would put every species' A0 22-26 % off its rigid constant.

Rigid offsets (test_every_species_sits_just_off_its_rigid_constants): observed minus rigid at
    GEOMETRY_RE is +0.45 to +0.49 % on A (H species), +0.21 to +0.22 % (D species), -0.44 to
    -0.48 % on B, -0.61 to -0.63 % on C; ground-state inertial defects 0.0735 to 0.0969 u Å^2,
    equal to the paper's Table II "Δi0" column for all 14 species.

Doubts
    * ELECTRON-MASS SIGN in Owen Table 2.6 (matters to any comparison with the engine's
      electronic correction). Eq. 2.S1 (read on the page image, PDF p. 92) is
      B_e^x = B_0^x + 1/2 sum alpha_i^x - eta g^bb B^x_CCSD(T), and the text calls the term
      "electron-mass distribution corrections (−ηg^bb B^x_CCSD(T))". Table 2.6 prints the
      "ηg^bb B^x_CCSD(T)" row (parent, cc-pCV5Z: +63.178, -0.486, -0.423 MHz) and a "B_e^x" row
      that ADDS it (609110.549 = 609047.371 + 63.178), in all five basis columns of all 14
      species. The printed structures are the fits to Eq. 2.S1, not to the printed B_e^x rows:
      refitting the 42 moments of B0x + 1/2 sum alpha - (the row) reproduces 23 of the 25 printed
      parameters of the cc-pCVDZ, TZ, QZ, 5Z and CBS columns to their last digit, the other two
      (R(N1-N2) of cc-pCVQZ and cc-pCV5Z) to 2 and 1 in it (cc-pCV5Z: <= 6e-6 Å and <= 1.3e-4
      deg off), and all 25 printed uncertainties as twice the standard error (variance over
      n = 42), while the printed B_e^x rows move cc-pCV5Z's angles by +0.005 and +0.015 deg.
      The paper's Table II "b" defects (vibration-rotation and electron-mass corrections;
      cc-pCV5Z parent 0.002 80) are those of Eq. 2.S1 to 1e-5 for all 14 (the printed B_e^x
      give 0.00265), as is the text's "did not further reduce the magnitude of the inertial
      defect but slightly increased its value" (0.00273 to 0.00280). So the correction the fit
      applied is minus the printed row (parent, cc-pCV5Z: -63.178, +0.486, +0.423 MHz on A, B,
      C), in the sign convention of scripts/accuracy_upgrades_benchmark.py's electronic shift
      (delta = -(m_e/m_p) g B0, added to B0); read as eta g B with B ~ B0x, the row implies
      g ~ +0.19, -0.074, -0.066 for the parent. CORRECTIONS_CC_PCV5Z keeps the rows as printed;
      BE_EQ_2S1_CC_PCV5Z is Eq. 2.S1 applied to them.
    * The equilibrium constants keep an inertial defect of 0.0024-0.0028 u Å^2 (Table II), which
      a planar rigid structure cannot have; the unweighted moment fit puts most of it into the
      small I_a, so A_e (Eq. 2.S1) sits 1110-1127 ppm (H species) and 549-561 ppm (D species)
      above the rigid A of GEOMETRY_RE while B_e and C_e sit within 31 ppm.
    * Table II's CBS columns print the [2H], [1-15N], [2-15N] and [3-15N] rows' defects one row
      out of step against Table 2.6's CBS constants (its [2H] row holds [1-15N]'s values, its
      [1-15N] row [2-15N]'s, its [2-15N] row [3-15N]'s, its [3-15N] row [2H]'s, to 1e-5); its
      cc-pCV5Z columns and the CBS structure (refit to 4e-4 deg) agree with Table 2.6. Not used.
    * Table III prints distances to 1e-5 Å and angles to 1e-3 deg; the geometry is built from
      those printed values (Fig. 2's rounded labels 1.0158, 1.2418, 1.1307 Å, 109.12, 171.50 deg
      are Table III's values rounded).
    * The scored constants are Owen's three-decimal averages of determinable constants; the
      S-reduced B0(S), C0(S) would sit 39-69 ppm lower on B and C (the DJK terms above).
"""

import numpy as np

# ── Masses (u) ───────────────────────────────────────────────────────────────
# Copied from dev/monofluoro_references.py (module constants):
M_H, M_D = 1.00782503207, 2.01410177812
M_N14 = 14.0030740048
# As in the triazole_124, pyrimidine, thiazole, aziridine and pyridine entries (NIST "Atomic Weights
# and Isotopic Compositions", read 2026-11-26): 15N 15.00010889888(64).
M_N15 = 15.00010889888

ELEMS = ["N", "N", "N", "H"]
ATOM_LABELS = ["N1 (bonded to H)", "N2 (central)", "N3 (terminal)", "H"]
PARENT_MASSES = [M_N14, M_N14, M_N14, M_H]

# ── Equilibrium structures (Table III) ───────────────────────────────────────
#: Table III "cc-pCV5Z" (14 isotopologues): (value, uncertainty AS PRINTED, 2σ). Å / deg. The five
#: independent parameters of a planar four-atom molecule (2N - 3 = 5).
HN3_RE_SE = {
    "H-N1": (1.01584, 0.00024),     # RH–N1 (Å)        1.015 84(24)
    "N1-N2": (1.24178, 0.00055),    # RN1–N2 (Å)       1.241 78(55)
    "N2-N3": (1.13068, 0.00056),    # RN2–N3 (Å)       1.130 68(56)
    "H-N1-N2": (109.118, 0.026),    # θH–N1–N2 (deg)   109.118(26)
    "N1-N2-N3": (171.497, 0.076),   # θN1–N2–N3 (deg)  171.497(76)
}
HN3_RE_SE_SIGMA_LEVEL = "2sigma"   # Fig. 2 caption, abstract and conclusions, as the source states
#: The same, halved to 1σ (arithmetic on the printed 2σ, nothing else).
HN3_RE_SE_1SIGMA = {k: (v, u / 2.0) for k, (v, u) in HN3_RE_SE.items()}
HN3_RE_SE_SOURCE = (
    "r_e^SE, Owen, Sahoo, Esselman, Stanton, Woods & McMahon, J. Chem. Phys. 157, 034303 (2022), "
    "doi 10.1063/5.0101064, Table III 'cc-pCV5Z' (14 isotopologues, CCSD(T)/cc-pCV5Z "
    "vibration-rotation and electron-mass corrections): r(H-N1) = 1.01584(24), r(N1-N2) = "
    "1.24178(55), r(N2-N3) = 1.13068(56) A, H-N1-N2 = 109.118(26), N1-N2-N3 = 171.497(76) deg, "
    "trans, 2-sigma")
#: Table III "CBS" (corrections extrapolated, Owen Eq. 2.S2), 2σ as printed. Comparison only.
HN3_RE_SE_CBS = {
    "H-N1": (1.01584, 0.00025),     # RH–N1 (Å)        1.015 84(25)
    "N1-N2": (1.24178, 0.00057),    # RN1–N2 (Å)       1.241 78(57)
    "N2-N3": (1.13068, 0.00058),    # RN2–N3 (Å)       1.130 68(58)
    "H-N1-N2": (109.117, 0.027),    # θH–N1–N2 (deg)   109.117(27)
    "N1-N2-N3": (171.495, 0.079),   # θN1–N2–N3 (deg)  171.495(79)
}
#: Table III "cc-pCVTZ", 2σ as printed. Comparison only.
HN3_RE_SE_CCPCVTZ = {
    "H-N1": (1.01571, 0.00033),     # RH–N1 (Å)        1.015 71(33)
    "N1-N2": (1.24166, 0.00074),    # RN1–N2 (Å)       1.241 66(74)
    "N2-N3": (1.13066, 0.00075),    # RN2–N3 (Å)       1.130 66(75)
    "H-N1-N2": (109.148, 0.035),    # θH–N1–N2 (deg)   109.148(35)
    "N1-N2-N3": (171.53, 0.10),     # θN1–N2–N3 (deg)  171.53(10)
}
#: Table III's other three columns, 2σ as printed; kept as numbers only.
HN3_RE_SE_OTHER_COLUMNS = {
    "ANO2": {   # Amberger et al. 2015's structure ("ANO2" with footnote ref. 5)
        "H-N1": (1.01577, 0.00032),     # 1.015 77(32)
        "N1-N2": (1.24174, 0.00074),    # 1.241 74(74)
        "N2-N3": (1.13066, 0.00076),    # 1.130 66(76)
        "H-N1-N2": (109.133, 0.034),    # 109.133(34)
        "N1-N2-N3": (171.50, 0.10),     # 171.50(10)
    },
    "cc-pCVDZ": {
        "H-N1": (1.01572, 0.00059),     # 1.015 72(59)
        "N1-N2": (1.24166, 0.00133),    # 1.241 66(133)
        "N2-N3": (1.13080, 0.00136),    # 1.130 80(136)
        "H-N1-N2": (109.192, 0.062),    # 109.192(62)
        "N1-N2-N3": (171.47, 0.18),     # 171.47(18)
    },
    "cc-pCVQZ": {
        "H-N1": (1.01583, 0.00026),     # 1.015 83(26)
        "N1-N2": (1.24176, 0.00058),    # 1.241 76(58)
        "N2-N3": (1.13068, 0.00059),    # 1.130 68(59)
        "H-N1-N2": (109.116, 0.027),    # 109.116(27)
        "N1-N2-N3": (171.499, 0.080),   # 171.499(80)
    },
}
#: Table V: COMPUTED, no uncertainty. Kept only to show the r_e^SE - r_e gap; NOT references.
HN3_RE_CCPCV6Z = {"H-N1": 1.01548, "N1-N2": 1.24078, "N2-N3": 1.12925,      # "CCSD(T)/cc-pCV6Z"
                  "H-N1-N2": 109.103, "N1-N2-N3": 171.697}
HN3_RE_BTE = {"H-N1": 1.01572, "N1-N2": 1.24213, "N2-N3": 1.13109,          # "BTE"
              "H-N1-N2": 109.105, "N1-N2-N3": 171.467}
PARAM_ORDER = ("H-N1", "N1-N2", "N2-N3", "H-N1-N2", "N1-N2-N3")


def hydrazoic_acid_geometry_re(r_hn1, r_n1n2, r_n2n3, a_hn1n2, a_n1n2n3):
    """Planar trans HN3 in this file's atom order (N1, N2, N3, H) from Table III's five
    parameters (Å, degrees), in the xy plane.

    N1 at the origin, N2 on +x. H leaves N1 at angle H-N1-N2 from the N1->N2 direction, on +y;
    N3 leaves N2 at angle N1-N2-N3 from the N2->N1 direction, on -y, so H and N3 lie on opposite
    sides of the N1-N2 bond (trans, dihedral H-N1-N2-N3 = 180 deg).
    """
    t, s = np.radians(a_hn1n2), np.radians(a_n1n2n3)
    n1 = np.zeros(3)
    n2 = np.array([r_n1n2, 0.0, 0.0])
    n3 = n2 + r_n2n3 * np.array([-np.cos(s), -np.sin(s), 0.0])
    h = r_hn1 * np.array([np.cos(t), np.sin(t), 0.0])
    return np.array([n1, n2, n3, h])


GEOMETRY_RE = hydrazoic_acid_geometry_re(*(HN3_RE_SE[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_CBS = hydrazoic_acid_geometry_re(*(HN3_RE_SE_CBS[k][0] for k in PARAM_ORDER))
GEOMETRY_RE_CCPCVTZ = hydrazoic_acid_geometry_re(*(HN3_RE_SE_CCPCVTZ[k][0] for k in PARAM_ORDER))
GEOMETRY_BTE = hydrazoic_acid_geometry_re(*(HN3_RE_BTE[k] for k in PARAM_ORDER))

# ── Ground-state constants ───────────────────────────────────────────────────
CONSTANTS_KIND = ("determinable constants A0'', B0'', C0'' averaged over the A and S reductions "
                  "(I^r), as the structure fit used them (Owen Table 2.6 B0x)")
SIGMA_LEVEL_CONSTANTS = ("not stated by the source (Amberger's printed parenthesised uncertainties "
                         "of the S-reduced A0, B0, C0)")
#: label, subs {atom index: mass}, sites {atom label: isotope}, (A0'', B0'', C0'') MHz as Owen
#: prints them, decimals as printed, Amberger's S-fit uncertainties of A0, B0, C0 (MHz, level not
#: stated), the species' name in Amberger's tables. Owen's order (= the paper's Table II order).
SPECIES = [
    # Owen Table 2.6 'normal' B0x (diss. p. 61): 611034.143 | 12034.984 | 11782.287
    # Amberger Table 4.4 'HN3' (diss. p. 95), S, I^r: 611034.135(29) | 12034.17591(56) | 11781.47899(83); A0'' B0'' C0'' 611034.145 | 12034.98362 | 11782.28707
    {"label": 'HN3', "subs": {}, "sites": {},
     "abc_mhz": (611034.143, 12034.984, 11782.287), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.029, 0.00056, 0.00083), "amberger_label": 'HN3',
     "source": "Owen 2022 Table 2.6 B0x; sigma: Amberger 2015 Table 4.4 S-reduced fit"},
    # Owen Table 2.6 '[2H]' B0x (diss. p. 61): 344746.621 | 11350.717 | 10965.958
    # Amberger Table 4.5 'DN3' (diss. p. 96), S, I^r: 344746.613(17) | 11350.26267(51) | 10965.50324(49); A0'' B0'' C0'' 344746.621 | 11350.71723 | 10965.95850
    {"label": '[2H]', "subs": {3: M_D}, "sites": {'H': '2H'},
     "abc_mhz": (344746.621, 11350.717, 10965.958), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.017, 0.00051, 0.00049), "amberger_label": 'DN3',
     "source": "Owen 2022 Table 2.6 B0x; sigma: Amberger 2015 Table 4.5 S-reduced fit"},
    # Owen Table 2.6 '[1-15N]' B0x (diss. p. 62): 605576.900 | 11668.321 | 11428.634
    # Amberger Table 4.4 'H15NNN' (diss. p. 95), S, I^r: 605576.892(35) | 11667.54336(74) | 11427.8561(10); A0'' B0'' C0'' 605576.901 | 11668.32136 | 11428.63444
    {"label": '[1-15N]', "subs": {0: M_N15}, "sites": {'N1': '15N'},
     "abc_mhz": (605576.900, 11668.321, 11428.634), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.035, 0.00074, 0.001), "amberger_label": 'H15NNN',
     "source": "Owen 2022 Table 2.6 B0x; sigma: Amberger 2015 Table 4.4 S-reduced fit"},
    # Owen Table 2.6 '[2-15N]' B0x (diss. p. 62): 610033.003 | 12034.149 | 11781.100
    # Amberger Table 4.4 'HN15NN' (diss. p. 95), S, I^r: 610032.993(90) | 12033.3438(25) | 11780.2941(24); A0'' B0'' C0'' 610033.003 | 12034.14935 | 11781.09999
    {"label": '[2-15N]', "subs": {1: M_N15}, "sites": {'N2': '15N'},
     "abc_mhz": (610033.003, 12034.149, 11781.100), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.09, 0.0025, 0.0024), "amberger_label": 'HN15NN',
     "source": "Owen 2022 Table 2.6 B0x; sigma: Amberger 2015 Table 4.4 S-reduced fit"},
    # Owen Table 2.6 '[3-15N]' B0x (diss. p. 63): 610977.577 | 11642.536 | 11405.842
    # Amberger Table 4.4 'HNN15N' (diss. p. 95), S, I^r: 610977.569(30) | 11641.77520(65) | 11405.07997(91); A0'' B0'' C0'' 610977.578 | 11642.53646 | 11405.84156
    {"label": '[3-15N]', "subs": {2: M_N15}, "sites": {'N3': '15N'},
     "abc_mhz": (610977.577, 11642.536, 11405.842), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.03, 0.00065, 0.00091), "amberger_label": 'HNN15N',
     "source": "Owen 2022 Table 2.6 B0x; sigma: Amberger 2015 Table 4.4 S-reduced fit"},
    # Owen Table 2.6 '[2H, 1-15N]' B0x (diss. p. 63): 340247.312 | 11045.521 | 10676.372
    # Amberger Table 4.5 'D15NNN' (diss. p. 96), S, I^r: 340247.304(14) | 11045.06625(59) | 10675.91653(51); A0'' B0'' C0'' 340247.312 | 11045.52075 | 10676.37165
    {"label": '[2H, 1-15N]', "subs": {3: M_D, 0: M_N15}, "sites": {'N1': '15N', 'H': '2H'},
     "abc_mhz": (340247.312, 11045.521, 10676.372), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.014, 0.00059, 0.00051), "amberger_label": 'D15NNN',
     "source": "Owen 2022 Table 2.6 B0x; sigma: Amberger 2015 Table 4.5 S-reduced fit"},
    # Owen Table 2.6 '[2H, 2-15N]' B0x (diss. p. 64): 344618.818 | 11348.346 | 10963.631
    # Amberger Table 4.5 'DN15NN' (diss. p. 96), S, I^r: 344618.810(52) | 11347.8911(15) | 10963.1758(18); A0'' B0'' C0'' 344618.818 | 11348.34550 | 10963.63091
    {"label": '[2H, 2-15N]', "subs": {3: M_D, 1: M_N15}, "sites": {'N2': '15N', 'H': '2H'},
     "abc_mhz": (344618.818, 11348.346, 10963.631), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.052, 0.0015, 0.0018), "amberger_label": 'DN15NN',
     "source": "Owen 2022 Table 2.6 B0x; sigma: Amberger 2015 Table 4.5 S-reduced fit"},
    # Owen Table 2.6 '[2H, 3-15N]' B0x (diss. p. 64): 344727.744 | 10979.893 | 10619.408
    # Amberger Table 4.5 'DNN15N' (diss. p. 96), S, I^r: 344727.736(17) | 10979.46501(61) | 10618.97971(57); A0'' B0'' C0'' 344727.744 | 10979.89291 | 10619.40823
    {"label": '[2H, 3-15N]', "subs": {3: M_D, 2: M_N15}, "sites": {'N3': '15N', 'H': '2H'},
     "abc_mhz": (344727.744, 10979.893, 10619.408), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.017, 0.00061, 0.00057), "amberger_label": 'DNN15N',
     "source": "Owen 2022 Table 2.6 B0x; sigma: Amberger 2015 Table 4.5 S-reduced fit"},
    # Owen Table 2.6 '[1,2-15N]' B0x (diss. p. 65): 604507.443 | 11666.355 | 11426.344
    # Amberger Table 4.4 'H15N15NN' (diss. p. 95), S, I^r: 604507.434(46) | 11665.5799(14) | 11425.5693(19); A0'' B0'' C0'' 604507.443 | 11666.35485 | 11426.34459
    {"label": '[1,2-15N]', "subs": {0: M_N15, 1: M_N15}, "sites": {'N1': '15N', 'N2': '15N'},
     "abc_mhz": (604507.443, 11666.355, 11426.344), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.046, 0.0014, 0.0019), "amberger_label": 'H15N15NN',
     "source": "Owen 2022 Table 2.6 B0x; sigma: Amberger 2015 Table 4.4 S-reduced fit"},
    # Owen Table 2.6 '[1,3-15N]' B0x (diss. p. 65): 605510.191 | 11283.093 | 11058.772
    # Amberger Table 4.4 'H15NN15N' (diss. p. 95), S, I^r: 605510.183(32) | 11282.35889(93) | 11058.0384(12); A0'' B0'' C0'' 605510.192 | 11283.09208 | 11058.77189
    {"label": '[1,3-15N]', "subs": {0: M_N15, 2: M_N15}, "sites": {'N1': '15N', 'N3': '15N'},
     "abc_mhz": (605510.191, 11283.093, 11058.772), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.032, 0.00093, 0.0012), "amberger_label": 'H15NN15N',
     "source": "Owen 2022 Table 2.6 B0x; sigma: Amberger 2015 Table 4.4 S-reduced fit"},
    # Owen Table 2.6 '[2,3-15N]' B0x (diss. p. 66): 609961.095 | 11642.642 | 11405.580
    # Amberger Table 4.4 'HN15N15N' (diss. p. 95), S, I^r: 609961.086(60) | 11641.8807(22) | 11404.8190(32); A0'' B0'' C0'' 609961.095 | 11642.64146 | 11405.58007
    {"label": '[2,3-15N]', "subs": {1: M_N15, 2: M_N15}, "sites": {'N2': '15N', 'N3': '15N'},
     "abc_mhz": (609961.095, 11642.642, 11405.580), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.06, 0.0022, 0.0032), "amberger_label": 'HN15N15N',
     "source": "Owen 2022 Table 2.6 B0x; sigma: Amberger 2015 Table 4.4 S-reduced fit"},
    # Owen Table 2.6 '[2H, 1,2-15N]' B0x (diss. p. 66): 340093.984 | 11041.857 | 10672.817
    # Amberger Table 4.5 'D15N15NN' (diss. p. 96), S, I^r: 340093.976(29) | 11041.4039(13) | 10672.3625(16); A0'' B0'' C0'' 340093.984 | 11041.85734 | 10672.81657
    {"label": '[2H, 1,2-15N]', "subs": {3: M_D, 0: M_N15, 1: M_N15},
     "sites": {'N1': '15N', 'N2': '15N', 'H': '2H'},
     "abc_mhz": (340093.984, 11041.857, 10672.817), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.029, 0.0013, 0.0016), "amberger_label": 'D15N15NN',
     "source": "Owen 2022 Table 2.6 B0x; sigma: Amberger 2015 Table 4.5 S-reduced fit"},
    # Owen Table 2.6 '[2H, 1,3-15N]' B0x (diss. p. 67): 340233.197 | 10680.118 | 10334.556
    # Amberger Table 4.5 'D15NN15N' (diss. p. 96), S, I^r: 340233.190(15) | 10679.69072(70) | 10334.12862(86); A0'' B0'' C0'' 340233.197 | 10680.11803 | 10334.55649
    {"label": '[2H, 1,3-15N]', "subs": {3: M_D, 0: M_N15, 2: M_N15},
     "sites": {'N1': '15N', 'N3': '15N', 'H': '2H'},
     "abc_mhz": (340233.197, 10680.118, 10334.556), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.015, 0.0007, 0.00086), "amberger_label": 'D15NN15N',
     "source": "Owen 2022 Table 2.6 B0x; sigma: Amberger 2015 Table 4.5 S-reduced fit"},
    # Owen Table 2.6 '[2H, 2,3-15N]' B0x (diss. p. 67): 344602.438 | 10978.923 | 10618.402
    # Amberger Table 4.5 'DN15N15N' (diss. p. 96), S, I^r: 344602.430(35) | 10978.4955(13) | 10617.9740(18); A0'' B0'' C0'' 344602.438 | 10978.92306 | 10618.40219
    {"label": '[2H, 2,3-15N]', "subs": {3: M_D, 1: M_N15, 2: M_N15},
     "sites": {'N2': '15N', 'N3': '15N', 'H': '2H'},
     "abc_mhz": (344602.438, 10978.923, 10618.402), "decimals": (3, 3, 3),
     "measured_sigma_mhz": (0.035, 0.0013, 0.0018), "amberger_label": 'DN15N15N',
     "source": "Owen 2022 Table 2.6 B0x; sigma: Amberger 2015 Table 4.5 S-reduced fit"},
]

#: Amberger Tables 4.4 / 4.5 (S reduction, I^r), by this entry's label: the S-reduced A0, B0, C0
#: (MHz; their printed uncertainties are SPECIES' measured_sigma_mhz), DJ, DJK, d1, d2 (kHz, as
#: printed) and the determinable A0'', B0'', C0'' derived from them (MHz, as printed). For the
#: cross-checks only; nothing here is scored.
AMBERGER_S = {
    # Table 4.4 'HN3': 611034.135(29) | 12034.17591(56) | 11781.47899(83) | 4.8749(11) | 798.23(15) | -0.09120(22) | -0.02127(16) | 611034.145 | 12034.98362 | 11782.28707
    'HN3': {"name": 'HN3', "abc_s": (611034.135, 12034.17591, 11781.47899),
        "dj_djk_d1_d2_khz": (4.8749, 798.23, -0.09120, -0.02127),
        "determinable": (611034.145, 12034.98362, 11782.28707)},
    # Table 4.5 'DN3': 344746.613(17) | 11350.26267(51) | 10965.50324(49) | 4.21746(66) | 446.669(42) | -0.172982(32) | -0.048796(41) | 344746.621 | 11350.71723 | 10965.95850
    '[2H]': {"name": 'DN3', "abc_s": (344746.613, 11350.26267, 10965.50324),
        "dj_djk_d1_d2_khz": (4.21746, 446.669, -0.172982, -0.048796),
        "determinable": (344746.621, 11350.71723, 10965.95850)},
    # Table 4.4 'H15NNN': 605576.892(35) | 11667.54336(74) | 11427.8561(10) | 4.6228(13) | 769.00(17) | -0.08397(26) | -0.01893(18) | 605576.901 | 11668.32136 | 11428.63444
    '[1-15N]': {"name": 'H15NNN', "abc_s": (605576.892, 11667.54336, 11427.8561),
        "dj_djk_d1_d2_khz": (4.6228, 769.00, -0.08397, -0.01893),
        "determinable": (605576.901, 11668.32136, 11428.63444)},
    # Table 4.4 'HN15NN': 610032.993(90) | 12033.3438(25) | 11780.2941(24) | 4.8728(27) | 796.07(20) | -0.0874(35) | -0.02351(99) | 610033.003 | 12034.14935 | 11781.09999
    '[2-15N]': {"name": 'HN15NN', "abc_s": (610032.993, 12033.3438, 11780.2941),
        "dj_djk_d1_d2_khz": (4.8728, 796.07, -0.0874, -0.02351),
        "determinable": (610033.003, 12034.14935, 11781.09999)},
    # Table 4.4 'HNN15N': 610977.569(30) | 11641.77520(65) | 11405.07997(91) | 4.5372(12) | 752.43(15) | -0.08247(23) | -0.01893(17) | 610977.578 | 11642.53646 | 11405.84156
    '[3-15N]': {"name": 'HNN15N', "abc_s": (610977.569, 11641.77520, 11405.07997),
        "dj_djk_d1_d2_khz": (4.5372, 752.43, -0.08247, -0.01893),
        "determinable": (610977.578, 11642.53646, 11405.84156)},
    # Table 4.5 'D15NNN': 340247.304(14) | 11045.06625(59) | 10675.91653(51) | 4.00210(73) | 446.986(49) | -0.155562(53) | -0.045163(53) | 340247.312 | 11045.52075 | 10676.37165
    '[2H, 1-15N]': {"name": 'D15NNN', "abc_s": (340247.304, 11045.06625, 10675.91653),
        "dj_djk_d1_d2_khz": (4.00210, 446.986, -0.155562, -0.045163),
        "determinable": (340247.312, 11045.52075, 10676.37165)},
    # Table 4.5 'DN15NN': 344618.810(52) | 11347.8911(15) | 10963.1758(18) | 4.2157(35) | 446.52(14) | -0.1754(13) | -0.0491(11) | 344618.818 | 11348.34550 | 10963.63091
    '[2H, 2-15N]': {"name": 'DN15NN', "abc_s": (344618.810, 11347.8911, 10963.1758),
        "dj_djk_d1_d2_khz": (4.2157, 446.52, -0.1754, -0.0491),
        "determinable": (344618.818, 11348.34550, 10963.63091)},
    # Table 4.5 'DNN15N': 344727.736(17) | 10979.46501(61) | 10618.97971(57) | 3.92948(78) | 420.523(40) | -0.155442(45) | -0.043371(57) | 344727.744 | 10979.89291 | 10619.40823
    '[2H, 3-15N]': {"name": 'DNN15N', "abc_s": (344727.736, 10979.46501, 10618.97971),
        "dj_djk_d1_d2_khz": (3.92948, 420.523, -0.155442, -0.043371),
        "determinable": (344727.744, 10979.89291, 10619.40823)},
    # Table 4.4 'H15N15NN': 604507.434(46) | 11665.5799(14) | 11425.5693(19) | 4.6208(38) | 765.97(29) | -0.08405(79) | -0.0232(11) | 604507.443 | 11666.35485 | 11426.34459
    '[1,2-15N]': {"name": 'H15N15NN', "abc_s": (604507.434, 11665.5799, 11425.5693),
        "dj_djk_d1_d2_khz": (4.6208, 765.97, -0.08405, -0.0232),
        "determinable": (604507.443, 11666.35485, 11426.34459)},
    # Table 4.4 'H15NN15N': 605510.183(32) | 11282.35889(93) | 11058.0384(12) | 4.3057(22) | 724.80(20) | -0.07473(49) | -0.01829(85) | 605510.192 | 11283.09208 | 11058.77189
    '[1,3-15N]': {"name": 'H15NN15N', "abc_s": (605510.183, 11282.35889, 11058.0384),
        "dj_djk_d1_d2_khz": (4.3057, 724.80, -0.07473, -0.01829),
        "determinable": (605510.192, 11283.09208, 11058.77189)},
    # Table 4.4 'HN15N15N': 609961.086(60) | 11641.8807(22) | 11404.8190(32) | 4.5393(51) | 751.93(68) | -0.0768(20) | -0.0238(15) | 609961.095 | 11642.64146 | 11405.58007
    '[2,3-15N]': {"name": 'HN15N15N', "abc_s": (609961.086, 11641.8807, 11404.8190),
        "dj_djk_d1_d2_khz": (4.5393, 751.93, -0.0768, -0.0238),
        "determinable": (609961.095, 11642.64146, 11405.58007)},
    # Table 4.5 'D15N15NN': 340093.976(29) | 11041.4039(13) | 10672.3625(16) | 4.0000(30) | 445.93(15) | -0.15735(73) | -0.04475(40) | 340093.984 | 11041.85734 | 10672.81657
    '[2H, 1,2-15N]': {"name": 'D15N15NN', "abc_s": (340093.976, 11041.4039, 10672.3625),
        "dj_djk_d1_d2_khz": (4.0000, 445.93, -0.15735, -0.04475),
        "determinable": (340093.984, 11041.85734, 10672.81657)},
    # Table 4.5 'D15NN15N': 340233.190(15) | 10679.69072(70) | 10334.12862(86) | 3.7217(15) | 420.302(78) | -0.14028(36) | -0.03963(19) | 340233.197 | 10680.11803 | 10334.55649
    '[2H, 1,3-15N]': {"name": 'D15NN15N', "abc_s": (340233.190, 10679.69072, 10334.12862),
        "dj_djk_d1_d2_khz": (3.7217, 420.302, -0.14028, -0.03963),
        "determinable": (340233.197, 10680.11803, 10334.55649)},
    # Table 4.5 'DN15N15N': 344602.430(35) | 10978.4955(13) | 10617.9740(18) | 3.9302(34) | 420.19(18) | -0.15595(94) | -0.04362(51) | 344602.438 | 10978.92306 | 10618.40219
    '[2H, 2,3-15N]': {"name": 'DN15N15N', "abc_s": (344602.430, 10978.4955, 10617.9740),
        "dj_djk_d1_d2_khz": (3.9302, 420.19, -0.15595, -0.04362),
        "determinable": (344602.438, 10978.92306, 10618.40219)},
}

#: Owen Table 2.6, the cc-pCV5Z column (the corrections of the scored structure), MHz, AS PRINTED:
#: "1/2 sum alpha_i^x", "eta g^bb B^x_CCSD(T)" and "B_e^x". The printed B_e^x ADD the eta g B row;
#: Eq. 2.S1 and the printed structure SUBTRACT it (module docstring, Doubts).
CORRECTIONS_CC_PCV5Z = {
    'HN3': {"half_sum_alpha": (-1986.772, 57.744, 74.253),
        "eta_g_B": (63.178, -0.486, -0.423), "Bex_as_printed": (609110.549, 12092.241, 11856.117)},
    '[2H]': {"half_sum_alpha": (-534.159, 50.809, 69.449),
        "eta_g_B": (14.230, -0.429, -0.370), "Bex_as_printed": (344226.693, 11401.097, 11035.037)},
    '[1-15N]': {"half_sum_alpha": (-2050.642, 55.466, 71.036),
        "eta_g_B": (63.523, -0.459, -0.399), "Bex_as_printed": (603589.781, 11723.329, 11499.271)},
    '[2-15N]': {"half_sum_alpha": (-2121.896, 57.079, 73.577),
        "eta_g_B": (62.771, -0.486, -0.423), "Bex_as_printed": (607973.878, 12090.743, 11854.254)},
    '[3-15N]': {"half_sum_alpha": (-1998.957, 55.507, 71.015),
        "eta_g_B": (63.111, -0.453, -0.395), "Bex_as_printed": (609041.731, 11697.590, 11476.461)},
    '[2H, 1-15N]': {"half_sum_alpha": (-503.009, 48.983, 66.751),
        "eta_g_B": (14.634, -0.408, -0.352), "Bex_as_printed": (339758.937, 11094.095, 10742.771)},
    '[2H, 2-15N]': {"half_sum_alpha": (-539.951, 50.222, 68.860),
        "eta_g_B": (14.190, -0.429, -0.370), "Bex_as_printed": (344093.058, 11398.139, 11032.121)},
    '[2H, 3-15N]': {"half_sum_alpha": (-533.174, 48.871, 66.407),
        "eta_g_B": (14.253, -0.400, -0.346), "Bex_as_printed": (344208.823, 11028.364, 10685.470)},
    '[1,2-15N]': {"half_sum_alpha": (-2193.824, 54.813, 70.367),
        "eta_g_B": (63.105, -0.458, -0.399), "Bex_as_printed": (602376.723, 11720.709, 11496.312)},
    '[1,3-15N]': {"half_sum_alpha": (-2064.976, 53.299, 67.911),
        "eta_g_B": (63.452, -0.427, -0.373), "Bex_as_printed": (603508.668, 11335.965, 11126.310)},
    '[2,3-15N]': {"half_sum_alpha": (-2134.585, 54.859, 70.358),
        "eta_g_B": (62.696, -0.453, -0.395), "Bex_as_printed": (607889.205, 11697.047, 11475.543)},
    '[2H, 1,2-15N]': {"half_sum_alpha": (-509.952, 48.401, 66.162),
        "eta_g_B": (14.590, -0.408, -0.351), "Bex_as_printed": (339598.622, 11089.850, 10738.627)},
    '[2H, 1,3-15N]': {"half_sum_alpha": (-501.928, 47.098, 63.799),
        "eta_g_B": (14.651, -0.380, -0.328), "Bex_as_printed": (339745.921, 10726.836, 10398.027)},
    '[2H, 2,3-15N]': {"half_sum_alpha": (-538.825, 48.297, 65.837),
        "eta_g_B": (14.211, -0.400, -0.346), "Bex_as_printed": (344077.824, 11026.820, 10683.893)},
}
#: Eq. 2.S1 with the cc-pCV5Z rows: B_e = B0x + 1/2 sum alpha - eta g B (MHz), the equilibrium
#: constants the scored structure was fitted to (arithmetic on the printed numbers, nothing else).
BE_EQ_2S1_CC_PCV5Z = {
    s["label"]: tuple(round(b0 + ha - eg, 3) for b0, ha, eg in zip(
        s["abc_mhz"], CORRECTIONS_CC_PCV5Z[s["label"]]["half_sum_alpha"],
        CORRECTIONS_CC_PCV5Z[s["label"]]["eta_g_B"]))
    for s in SPECIES}
#: Paper Table II, the normal species' cc-pCV5Z columns (u A^2): "a" vibration-rotation
#: corrections only, "b" vibration-rotation and electron-mass corrections.
TABLE_II_NORMAL_CC_PCV5Z_DEFECTS = {"a": 0.00273, "b": 0.00280}   # "0.002 73", "0.002 80"

# ── Entry, in the shape of dev/monofluoro_references.py ──────────────────────
ENTRY = {
    "key": "hydrazoic_acid",
    "name": "Hydrazoic acid",
    "formula": "HN3",
    "elems": ELEMS,
    "geometry": GEOMETRY_RE,
    "masses": np.array(PARENT_MASSES),
    "species": [{"label": s["label"], "subs": dict(s["subs"]), "abc_mhz": s["abc_mhz"],
                 "decimals": s["decimals"], "measured_sigma_mhz": s["measured_sigma_mhz"],
                 "source": s["source"]}
                for s in SPECIES],
    "structure_source": HN3_RE_SE_SOURCE,
    "structure_type": "r_e",
    "geometry_re_source": HN3_RE_SE_SOURCE,
    # Largest bond uncertainty as the source prints it (2σ): 0.56 mA on R(N2-N3) 1.130 68(56).
    # Halved to 1σ: 0.28 mA, inside RE_REFERENCE_MAX_UNCERTAINTY_MA = 0.5.
    "geometry_re_uncertainty_ma": 0.56,
    "constants_source": ("Owen, PhD dissertation, UW-Madison (2022), Table 2.6 B0x: determinable "
                         "constants A0'', B0'', C0'' averaged over the A and S reductions, as the "
                         "Owen et al. 2022 structure fit used them, 14 isotopologues; "
                         "uncertainties: Amberger, PhD dissertation, UW-Madison (2015), Tables 4.4 "
                         "and 4.5, S-reduced A0, B0, C0, I^r; level not stated"),
    "bonds": {
        "H-N1": [(0, 3)],
        "N1-N2": [(0, 1)],
        "N2-N3": [(1, 2)],
    },
    "angles": {
        "H-N1-N2": [(3, 0, 1)],
        "N1-N2-N3": [(0, 1, 2)],
    },
    "alt_geometry_re": GEOMETRY_RE_CBS,
    "alt_geometry_re_source": ("the same paper's Table III 'CBS' column (corrections extrapolated "
                               "to the basis-set limit, same 14 isotopologues): r(H-N1) = "
                               "1.01584(25), r(N1-N2) = 1.24178(57), r(N2-N3) = 1.13068(58) A, "
                               "H-N1-N2 = 109.117(27), N1-N2-N3 = 171.495(79) deg, 2-sigma; not "
                               "scored (GEOMETRY_RE_CCPCVTZ, the cc-pCVTZ column, is kept too)"),
    "computed_geometry_re_bte": GEOMETRY_BTE,
}
