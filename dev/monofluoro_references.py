"""Published structures and MEASURED rotational constants for monofluorinated molecules.

Every rotational constant in this file is a measured literature value transcribed
from NBS Monograph 70, *Microwave Spectral Tables* (National Bureau of Standards,
1968-69) -- the standard compilation of pre-1968 microwave work:

  * Vol. IV, "Polyatomic Molecules Without Internal Rotation", p. 183, entry 780
    (fluoroethene / vinyl fluoride);
  * Vol. III, "Polyatomic Molecules With Internal Rotation", p. 119, entry 390
    (acetyl fluoride) and p. 158, entry 550 (fluoroethane / ethyl fluoride).

Nothing here is back-calculated from a geometry. Where the compilation reports no
value for a constant -- A is frequently undetermined for a near-prolate top
measured only through low-J transitions -- the constant is recorded as None and
simply is not used, rather than being filled in.

Each geometry is a published substitution (r_s) structure, paired with these
constants and checked for mutual consistency: the geometry must reproduce every
measured constant to roughly 1%, the size of the r_s-versus-r_0 difference.
`scripts/check_monofluoro_references.py` runs that check on every species.

Formyl fluoride was initially rejected on that test, its CCCBDB geometry and
constants disagreeing by 6.2%. Against the measured constants transcribed here
the same structure agrees to 0.54%, so the fault lay with the CCCBDB constants
rather than the geometry, and it appears in the second set below.

Three sets are defined. MOLECULES (vinyl fluoride, acetyl fluoride,
fluoroethane) is what the hybrid's prior width was calibrated on. HELDOUT
(fluorobenzene) and MOLECULES_SET2 (formyl fluoride, fluoroacetylene,
chlorofluoromethane) took no part in that choice and exist to test whether the
calibration generalises.

Two transcription notes
-----------------------
* For vinyl fluoride, the compilation's cis/trans labels on the two
  doubly-deuterated species (ids 789 and 791) do not match their own constants.
  Deuterating the CHF hydrogen changes B by only ~1 MHz, so the B value alone
  identifies which CH2 hydrogen carries the second deuterium; on that test 789 is
  the trans species and 791 the cis one, each fitting the published geometry to
  <=0.34% while the labelled assignment is off by 6-22%. The assignments below
  follow the constants, not the labels.
* For fluoroethane, only species 551-556 are used. The compilation also lists
  seven multiply-deuterated species (557-563) whose configuration labels are
  ambiguous -- its own footnote records that several "configurations belong to
  the same isotopic molecular species" yet carry different constants -- so which
  hydrogen each deuterium occupies cannot be pinned down from the table.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

M_H, M_D = 1.00782503207, 2.01410177812
M_C12, M_C13 = 12.0, 13.00335483507
M_O16, M_O18 = 15.9949146196, 17.9991610
M_F = 18.99840322
M_CL35, M_CL37 = 34.96885268, 36.96590259
M_N14 = 14.0030740048

#: Relative uncertainty assigned to each of A, B, C.
#:
#: These are dominated by model error, not measurement error. The structures are
#: r_s and the constants are ground-state (r_0), and that difference is worth a
#: few tenths of a percent -- far more than the 0.01 MHz to which B and C are
#: quoted. A carries twice the floor because it is both the least well determined
#: constant of a near-prolate top and the one most sensitive to zero-point
#: out-of-plane motion; the residuals in the consistency check show exactly that
#: pattern.
SIGMA_REL = (0.010, 0.005, 0.005)

#: How precise an equilibrium reference has to be before it can measure this
#: engine, in mAngstrom. A yardstick must be finer than what it measures, and
#: here the three relevant scales are all known:
#:
#:   0.754 mA   the hybrid's own error on water after the vibrational
#:              correction, scored against a published r_e
#:   6.2 mA     median distance between the engine's data-only fit and the
#:              published EFFECTIVE structures, on the six molecules whose
#:              data determines a geometry. The engine fits the constants
#:              BETTER than those structures do in all six cases, so this is
#:              the width of the degenerate family the constants allow, not
#:              an error
#:   5 mA       the uncertainty CCCBDB/Landolt-Bornstein actually quote on
#:              those structures (formyl fluoride: +/-0.005 A on bonds,
#:              +/-0.5 to 3 deg on angles) -- which agrees with the 6.2 above
#:
#: So anything coarser than a few tenths of a mAngstrom cannot resolve the
#: engine at all, and 0.5 is set there. Both references that currently clear
#: it do so comfortably: ozone r_e = 1.27276(15) A and water's angle
#: 104.4776 +/- 0.0019 deg.
RE_REFERENCE_MAX_UNCERTAINTY_MA = 0.5


def _quoted_step(value: float, decimals: int) -> float:
    """Half the last quoted digit, as a floor on the measurement uncertainty."""
    return 0.5 * 10.0 ** (-decimals)


@dataclass
class Isotopologue:
    """One measured species: which atoms were substituted, and what was observed."""

    label: str
    #: atom index -> substituted mass. Empty for the parent.
    subs: dict
    #: measured (A, B, C) in MHz; None for a constant the study did not determine.
    abc_mhz: tuple
    #: decimals quoted for each constant, used to floor the uncertainty.
    decimals: tuple = (2, 2, 2)
    #: Per-species relative uncertainty, overriding SIGMA_REL. Needed where the
    #: rigid-rotor model error is larger than the usual r_s-vs-r_0 gap.
    sigma_rel: tuple | None = None
    #: Stated MEASUREMENT uncertainty per constant (MHz; None entries keep the
    #: quoted-precision floor). For a constant known to be worse than its
    #: digits say. It is measurement error, not model error: it stays in
    #: sigmas() after a vibrational correction removes the model-error part,
    #: and it does not enter sigmas_systematic(), because one species' bad
    #: constant is not shared by the others.
    measured_sigma_mhz: tuple | None = None

    def masses(self, parent: np.ndarray) -> np.ndarray:
        m = parent.copy()
        for i, mass in self.subs.items():
            m[i] = mass
        return m

    @property
    def component_indices(self) -> list[int]:
        return [k for k, v in enumerate(self.abc_mhz) if v is not None]

    def observed(self) -> list[float]:
        return [v for v in self.abc_mhz if v is not None]

    def sigmas(self) -> list[float]:
        """Measurement and model error together, for weighting the fit.

        Splitting these was tried and is wrong. Weighting by measurement
        precision alone assumes the model can reproduce the constants that well,
        and a rigid structure fitted to ground-state constants cannot: the
        r_0-versus-r_e offset is a few tenths of a percent while the constants
        are measured to about 1e-8 relative. Measured, that weighting gives a
        chi-square per degree of freedom near 1e7 -- a correct statement that the
        model is inadequate at the data's precision, and a useless one to fit
        with, since it makes every residual look catastrophic and none of them
        distinguishable.

        Model error is the irreducible scatter here, so it belongs in the
        weights. What the earlier chi-square of 0.05 actually showed was not that
        the two should be separated but that this sigma was about 4.5 times too
        large; two-sided chi-square rescaling now corrects the magnitude instead.
        """
        out = []
        for k in self.component_indices:
            v = float(self.abc_mhz[k])
            rel = self.sigma_rel or SIGMA_REL
            out.append(float(np.hypot(rel[k] * abs(v), self.measurement_sigma(k))))
        return out

    def measurement_sigma(self, k: int) -> float:
        """The measurement part of constant k: the quoted precision, or a
        stated uncertainty where that is larger."""
        floor = _quoted_step(float(self.abc_mhz[k]), self.decimals[k])
        stated = None if self.measured_sigma_mhz is None else self.measured_sigma_mhz[k]
        return floor if stated is None else max(floor, float(stated))

    def sigmas_systematic(self) -> list[float]:
        """Model error: the r_s-versus-r_0 and B0-versus-Be mismatch.

        This does not describe the measurement; it describes the gap between
        what was measured and what a rigid structure can reproduce. It is the
        model-error PART of sigmas(), which is hypot(this, quoted precision)
        and weights the fit -- so pass both with
        sigma_constants_include_systematic=True, and the reported covariance
        counts it once, correlated across isotopologues (the gap of one
        constant type moves every isotopologue together), instead of once as
        independent noise in the weights and again as the systematic term.
        """
        rel = self.sigma_rel or SIGMA_REL
        return [rel[k] * abs(float(self.abc_mhz[k])) for k in self.component_indices]


@dataclass
class ReferenceMolecule:
    """A published structure with the measured constants of its isotopologues."""

    key: str
    name: str
    formula: str
    elems: list[str]
    geometry: np.ndarray               # (N, 3) Angstrom, published r_s structure
    masses: np.ndarray                 # (N,) amu, parent
    species: list[Isotopologue]
    structure_source: str
    constants_source: str
    #: What KIND of structure the reference is, which sets the floor any error
    #: measured against it can mean. Taken from what the cited source states,
    #: never inferred:
    #:
    #:   "r_e"       equilibrium. The quantity this engine actually targets,
    #:               so an error against it is the engine's own.
    #:   "r_s"       substitution (Kraitchman). Carries a vibrational-averaging
    #:               offset from r_e, so part of any error measured against it
    #:               belongs to the yardstick.
    #:   "effective" the r_0/r_s family, where the cited source as recorded here
    #:               does not state which. Same caveat as r_s; the distinction
    #:               between them is not what limits the comparison.
    #:
    #: WHY THERE IS NO NUMERIC FLOOR FIELD. A per-molecule r_s floor cannot be
    #: computed from the final geometry. The Costain rule sigma(|z|) = 0.0015/|z|
    #: diverges for an atom on a principal axis, and in these small, mostly
    #: planar molecules nearly every atom is on one: propagating it through the
    #: bonds of all nine references puts every bond against the 1 Ang cap and
    #: returns 852 mA for ozone, where the figure the benchmark docstring quotes
    #: from the literature is 4.1 mA. Two orders of magnitude, in the direction
    #: that would make every row look meaningless. A real floor needs the
    #: substitution data and the structure determination's own constraints, not
    #: the coordinates it produced. So the TYPE is recorded, which is a fact,
    #: and the floor is left to the per-molecule prose that has it.
    structure_type: str = "effective"
    #: An EQUILIBRIUM geometry for this molecule where one is published and the
    #: primary ``geometry`` above is not already r_e. Both are kept rather than
    #: one replacing the other, because the comparison between them is itself
    #: the measurement: for ozone they differ by 1.06 mA, which is the size of
    #: the best result the benchmark reports for it. A single number scored
    #: against a single reference cannot show that; two can.
    geometry_re: np.ndarray | None = None
    geometry_re_source: str = ""
    #: Stated uncertainty on ``geometry_re``, in mAngstrom, as the source
    #: quotes it. None means the source did not state one, which is itself
    #: worth knowing: see RE_REFERENCE_MAX_UNCERTAINTY_MA for why a reference
    #: without a stated uncertainty cannot be assumed good enough to score
    #: against.
    geometry_re_uncertainty_ma: float | None = None
    bonds: dict = field(default_factory=dict)
    angles: dict = field(default_factory=dict)

    @property
    def n_atoms(self) -> int:
        return len(self.elems)

    @property
    def equilibrium_geometry(self):
        """The r_e geometry for this molecule, or None if there isn't one.

        Either the primary geometry when it is already equilibrium, or the
        separately published ``geometry_re``. Callers that want to score the
        engine against what it actually targets should use this and skip the
        molecule when it is None, rather than quietly scoring against r_s.
        """
        if self.structure_type == "r_e":
            return self.geometry
        return self.geometry_re

    def equilibrium_reference_quality(self) -> str:
        """Can this molecule's r_e reference actually measure the engine?

        "none"       no equilibrium reference at all
        "ok"         stated uncertainty is inside the bar
        "too_coarse" stated uncertainty exceeds the bar, so a score against
                     it reports the REFERENCE's error more than the engine's
        "unstated"   there is a geometry but no quoted uncertainty, so
                     nothing can be concluded about what it can resolve

        A yardstick has to be finer than the thing being measured, and for
        this engine that is a sharp numerical requirement rather than a
        preference -- see RE_REFERENCE_MAX_UNCERTAINTY_MA.
        """
        if self.equilibrium_geometry is None:
            return "none"
        unc = self.geometry_re_uncertainty_ma
        if unc is None:
            return "unstated"
        try:
            unc = float(unc)
        except (TypeError, ValueError):
            return "unstated"
        if not np.isfinite(unc) or unc < 0.0:
            return "unstated"
        return "ok" if unc <= RE_REFERENCE_MAX_UNCERTAINTY_MA else "too_coarse"

    @property
    def internal_dof(self) -> int:
        return 3 * self.n_atoms - 6

    @property
    def b0_mhz(self) -> np.ndarray:
        """Parent A, B, C. The parent is always the first species."""
        return np.array(self.species[0].abc_mhz, dtype=float)

    @property
    def n_observables(self) -> int:
        return sum(len(s.component_indices) for s in self.species)

    def internal_coordinates(self, coords) -> dict[str, float]:
        """Symmetry-averaged bond lengths (A) and angles (deg)."""
        x = np.asarray(coords, dtype=float)
        out: dict[str, float] = {}
        for name, pairs in self.bonds.items():
            out[name] = float(np.mean([np.linalg.norm(x[j] - x[i]) for i, j in pairs]))
        for name, triples in self.angles.items():
            vals = []
            for i, j, k in triples:
                u, v = x[i] - x[j], x[k] - x[j]
                cos = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
                vals.append(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
            out[name] = float(np.mean(vals))
        return out


# ── Vinyl fluoride, CH2=CHF ──────────────────────────────────────────────────
# Structure: Hayashi & Inagusa, J. Mol. Spectrosc. 138, 135 (1989), via CCCBDB.
# Constants: the same paper, as tabulated (with uncertainties) in the SI of
# Piccardo et al., J. Phys. Chem. A 119, 2058 (2015), open accepted manuscript
# (cris.unibo.it 11585/523965); each stated uncertainty is the constant's
# measurement sigma. Read 2026-11-19 (D-32).
# Atom order: C1 (bears F and H4), C2 (bears H5, H6), F3, H4, H5, H6.
# H5 is cis to F across the double bond, H6 is trans (verified geometrically,
# and again 2026-11-19: the r_e^SE below reproduces every constant to
# 0.034-0.086% with this assignment; swapping the D cis / D trans species
# labels would put 787's B 5.8% off).
#
# UNTIL 2026-11-19 these came from NBS Monograph 70 Vol. IV entry 780 (1968),
# whose deuterated A values were round numbers (48960., 53400., 62440.,
# 49250., 42700.) off by 118-1350 MHz: 784 and 788 gave NEGATIVE inertial
# defects for this planar molecule. With the 1989 set every species' defect
# is +0.084 to +0.104 amu A^2. For a few hours they carried a measurement
# sigma sized from those defects (D-31, superseded), which came out at
# 60-100% of the true errors -- a useful check on that method
# (dev/tests/test_vinyl_fluoride_constants.py keeps it).

#: r_e^SE of vinyl fluoride: Piccardo, Penocchio, Puzzarini, Biczysko & Barone,
#: J. Phys. Chem. A 119, 2058 (2015), doi 10.1021/jp511432m, Table 1, column
#: "reSE CCSD(T)" -- Hayashi & Inagusa's ground-state constants for eight
#: isotopologues, CCSD(T)/cc-pVTZ vibrational and electronic corrections; the
#: parenthesised figures are the fit's standard deviations. Read from the
#: accepted manuscript, open on the Bologna repository (cris.unibo.it,
#: handle 11585/523965). SE100 (Ceselin et al. 2021) lists the same numbers
#: without uncertainties.
#:
#: CHECKED before being wired in: with Hayashi & Inagusa's constants (the
#: paper's SI) plus B3LYP/6-31G(d) corrections, this structure reproduces all
#: 24 rotational constants of the eight species below, A included, to
#: 0.034-0.086% (rms 0.058%; Vogt's CH2ClF control: 0.051%) -- the same
#: constants this file now carries. Against the 1968 compilation's it missed
#: the deuterated A values by up to 2.2%, which is how those were caught.
#: Its H-C1=C2 angle, 126.18 deg, agrees with Demaison 2006's 125.95(20)
#: (VINYL_FLUORIDE_RE_CCH_DEG) to 1.2 sigma.
VINYL_FLUORIDE_RE_SE = {
    "C1-F": (1.3424, 0.0002), "C1-H4": (1.0792, 0.0001), "C1=C2": (1.3213, 0.0002),
    "C2-H6": (1.0772, 0.0001), "C2-H5": (1.0785, 0.0001),       # H6 trans, H5 cis to F
    "F-C1-H4": (112.10, 0.06), "F-C1=C2": (121.72, 0.01),
    "C1=C2-H6": (118.95, 0.01), "C1=C2-H5": (121.32, 0.01),
}
VINYL_FLUORIDE_RE_SE_SOURCE = (
    "r_e^SE, Piccardo et al., J. Phys. Chem. A 119, 2058 (2015), "
    "doi 10.1021/jp511432m, Table 1 (CCSD(T) corrections); checked against "
    "Hayashi & Inagusa's constants plus B3LYP/6-31G(d) corrections to 0.06%")


def _vinyl_fluoride_geometry_re(rCF, rC1H, rCC, rC2Ht, rC2Hc, aFCH, aFCC, aCCHt, aCCHc):
    """Planar CH2=CHF in this file's atom order -- C1, C2, F3, H4 (on C1),
    H5 (cis to F), H6 (trans) -- from the parameters an equilibrium study
    publishes. C1 at the origin, C2 on +x, F on the -y side."""
    def u(deg):
        t = np.radians(deg)
        return np.array([np.cos(t), np.sin(t), 0.0])
    c1, c2 = np.zeros(3), rCC * u(0.0)
    f = rCF * u(-aFCC)
    h4 = rC1H * u(360.0 - aFCC - aFCH)
    h5 = c2 + rC2Hc * u(180.0 + aCCHc)      # same side as F: cis
    h6 = c2 + rC2Ht * u(180.0 - aCCHt)
    return np.array([c1, c2, f, h4, h5, h6])


VINYL_FLUORIDE = ReferenceMolecule(
    key="vinyl_fluoride",
    name="Vinyl fluoride",
    formula="CH2=CHF",
    elems=["C", "C", "F", "H", "H", "H"],
    geometry=np.array([
        [0.0000,  0.4476, 0.0000],
        [1.1877, -0.1487, 0.0000],
        [-1.1356, -0.2769, 0.0000],
        [-0.2349,  1.5038, 0.0000],
        [1.2321, -1.2348, 0.0000],
        [2.0966,  0.4290, 0.0000],
    ]),
    masses=np.array([M_C12, M_C12, M_F, M_H, M_H, M_H]),
    species=[
        # (A, B, C) MHz, Hayashi & Inagusa 1989; uncertainties in the last digits.
        Isotopologue("781 parent", {}, (64584.672, 10636.809, 9118.108), (3, 3, 3),
                     measured_sigma_mhz=(0.051, 0.009, 0.006)),
        Isotopologue("782 13C (CH2)", {1: M_C13}, (64211.333, 10295.265, 8858.851),
                     (3, 3, 3), measured_sigma_mhz=(0.108, 0.018, 0.013)),
        Isotopologue("783 13C (CHF)", {0: M_C13}, (62977.398, 10634.218, 9083.166),
                     (3, 3, 3), measured_sigma_mhz=(0.077, 0.013, 0.009)),
        Isotopologue("784 D (CHF)", {3: M_D}, (49930.986, 10635.434, 8753.124),
                     (3, 3, 3), measured_sigma_mhz=(0.091, 0.015, 0.009)),
        Isotopologue("787 D cis", {4: M_D}, (53609.855, 10278.245, 8610.352),
                     (3, 3, 3), measured_sigma_mhz=(0.227, 0.039, 0.025)),
        Isotopologue("788 D trans", {5: M_D}, (63789.713, 9668.180, 8383.947),
                     (3, 3, 3), measured_sigma_mhz=(0.078, 0.014, 0.009)),
        Isotopologue("789 D trans + D (CHF)", {5: M_D, 3: M_D},
                     (49547.985, 9667.173, 8076.940), (3, 3, 3),
                     measured_sigma_mhz=(0.099, 0.015, 0.010)),
        # The SI marks only this species' A with the source's footnote; B and C
        # carry none, which may be a typesetting slip. They sit within 0.10 MHz
        # of the 1968 values, as six of the eight species' B and C do.
        Isotopologue("791 D cis + D (CHF)", {4: M_D, 3: M_D},
                     (42818.339, 10274.671, 8272.260), (3, 3, 3),
                     measured_sigma_mhz=(0.211, 0.044, 0.040)),
    ],
    structure_source="Hayashi & Inagusa, J. Mol. Spectrosc. 138, 135 (1989); CCCBDB",
    geometry_re=_vinyl_fluoride_geometry_re(*(VINYL_FLUORIDE_RE_SE[k][0] for k in (
        "C1-F", "C1-H4", "C1=C2", "C2-H6", "C2-H5", "F-C1-H4", "F-C1=C2", "C1=C2-H6", "C1=C2-H5"))),
    geometry_re_source=VINYL_FLUORIDE_RE_SE_SOURCE,
    geometry_re_uncertainty_ma=0.2,
    constants_source=("Hayashi & Inagusa, J. Mol. Spectrosc. 138, 135 (1989), "
                      "via Piccardo et al. 2015 SI (until 2026-11-19: NBS Monograph 70 IV entry 780)"),
    bonds={
        "C1=C2":  [(0, 1)],
        "C1-F":   [(0, 2)],
        "C1-H4":  [(0, 3)],
        "C2-H5":  [(1, 4)],
        "C2-H6":  [(1, 5)],
    },
    angles={
        "F-C1=C2":  [(2, 0, 1)],
        "H4-C1=C2": [(3, 0, 1)],
        "F-C1-H4":  [(2, 0, 3)],
        "C1=C2-H5": [(0, 1, 4)],
        "C1=C2-H6": [(0, 1, 5)],
        "H5-C2-H6": [(4, 1, 5)],
    },
)


# ── Acetyl fluoride, CH3COF ──────────────────────────────────────────────────
# Structure: Pierce & Krisher, J. Chem. Phys. 31, 875 (1959), via CCCBDB.
# Constants: NBS Monograph 70 Vol. III p.119, entry 390 (ref 263).
# Atom order: C1 (carbonyl), C2 (methyl), O3, F4, H5 (in plane), H6/H7 (pair).
# The compilation writes the methyl carbon first, so C13H3C12O16F19 is 13C on the
# methyl (index 1) and C12H3C13O16F19 is 13C on the carbonyl (index 0); the
# constants confirm it, since the carbonyl carbon sits near the centre of mass
# and substituting it leaves B essentially unchanged.

ACETYL_FLUORIDE = ReferenceMolecule(
    key="acetyl_fluoride",
    name="Acetyl fluoride",
    formula="CH3COF",
    elems=["C", "C", "O", "F", "H", "H", "H"],
    geometry=np.array([
        [0.0000,  0.1904,  0.0000],
        [0.9884, -0.9419,  0.0000],
        [0.2158,  1.3515,  0.0000],
        [-1.2600, -0.2887,  0.0000],
        [2.0023, -0.5584,  0.0000],
        [0.8401, -1.5729,  0.8688],
        [0.8401, -1.5729, -0.8688],
    ]),
    masses=np.array([M_C12, M_C12, M_O16, M_F, M_H, M_H, M_H]),
    species=[
        Isotopologue("391 parent", {}, (11039.28, 9685.65, 5322.05)),
        Isotopologue("392 CD3", {4: M_D, 5: M_D, 6: M_D},
                     (10319.46, 7986.06, 4763.02)),
        Isotopologue("393 13C methyl", {1: M_C13}, (11038.83, 9309.72, 5206.44)),
        Isotopologue("394 18O", {2: M_O18}, (10522.74, 9470.63, 5136.20)),
        Isotopologue("395 D2 out of plane", {5: M_D, 6: M_D},
                     (10586.16, 8420.42, 4971.86)),
        Isotopologue("396 D in plane + D out", {4: M_D, 5: M_D},
                     (10591.19, 8467.89, 4908.64)),
        Isotopologue("397 D in plane", {4: M_D}, (10919.20, 8971.39, 5075.09)),
        Isotopologue("398 D out of plane", {5: M_D}, (10805.96, 9016.47, 5134.54)),
        Isotopologue("399 13C carbonyl", {0: M_C13}, (11034.56, 9686.60, 5321.32)),
        Isotopologue("401 CD3 + 13C carbonyl",
                     {0: M_C13, 4: M_D, 5: M_D, 6: M_D},
                     (10315.05, 7985.33, 4761.80)),
    ],
    structure_source="Pierce & Krisher, J. Chem. Phys. 31, 875 (1959); CCCBDB",
    constants_source="NBS Monograph 70 Vol. III p.119 (entry 390)",
    bonds={
        "C1-C2":  [(0, 1)],
        "C1=O":   [(0, 2)],
        "C1-F":   [(0, 3)],
        "C2-H5":  [(1, 4)],
        "C2-H6":  [(1, 5), (1, 6)],
    },
    angles={
        "O=C1-F":   [(2, 0, 3)],
        "O=C1-C2":  [(2, 0, 1)],
        "F-C1-C2":  [(3, 0, 1)],
        "C1-C2-H5": [(0, 1, 4)],
        "C1-C2-H6": [(0, 1, 5), (0, 1, 6)],
    },
)


# ── Fluoroethane, CH3CH2F ────────────────────────────────────────────────────
# Structure: Kraitchman & Dailey (1955), via CCCBDB.
# Constants: NBS Monograph 70 Vol. III p.158, entry 550 (refs 108, 274).
# Atom order: C1 (bears F), C2 (methyl), F3, H4/H5 on C1, H6 (anti, in the
# symmetry plane) and H7/H8 on C2.
# As above the compilation writes the methyl carbon first, so C12H3C13H2F19 is
# 13C on the CH2F carbon (index 0); its B is unchanged from the parent because
# that carbon lies almost on the centre of mass.

FLUOROETHANE = ReferenceMolecule(
    key="fluoroethane",
    name="Fluoroethane",
    formula="CH3CH2F",
    elems=["C", "C", "F", "H", "H", "H", "H", "H"],
    geometry=np.array([
        [0.0000,  0.5577,  0.0000],
        [1.1298, -0.4366,  0.0000],
        [-1.2233, -0.1190,  0.0000],
        [-0.0067,  1.1950,  0.8904],
        [-0.0067,  1.1950, -0.8904],
        [2.0845,  0.0915,  0.0000],
        [1.0799, -1.0684,  0.8868],
        [1.0799, -1.0684, -0.8868],
    ]),
    masses=np.array([M_C12, M_C12, M_F] + [M_H] * 5),
    species=[
        Isotopologue("551 parent", {}, (36070.30, 9364.54, 8199.74)),
        Isotopologue("552 D on CH2F", {3: M_D}, (31140.2, 9252.63, 7995.51),
                     (1, 2, 2)),
        Isotopologue("553 D methyl gauche", {6: M_D}, (32601.8, 8953.99, 7866.31),
                     (1, 2, 2)),
        Isotopologue("554 D methyl anti", {5: M_D}, (35693.3, 8623.86, 7611.59),
                     (1, 2, 2)),
        Isotopologue("555 13C on CH2F", {0: M_C13}, (35250.1, 9365.66, 8157.15),
                     (1, 2, 2)),
        Isotopologue("556 13C methyl", {1: M_C13}, (35915.4, 9089.05, 7980.16),
                     (1, 2, 2)),
    ],
    structure_source="Kraitchman & Dailey (1955); CCCBDB",
    constants_source="NBS Monograph 70 Vol. III p.158 (entry 550)",
    bonds={
        "C1-C2":  [(0, 1)],
        "C1-F":   [(0, 2)],
        "C1-H4":  [(0, 3), (0, 4)],
        "C2-H6":  [(1, 5)],
        "C2-H7":  [(1, 6), (1, 7)],
    },
    angles={
        "F-C1-C2":  [(2, 0, 1)],
        "F-C1-H4":  [(2, 0, 3), (2, 0, 4)],
        "C2-C1-H4": [(1, 0, 3), (1, 0, 4)],
        "H4-C1-H5": [(3, 0, 4)],
        "C1-C2-H6": [(0, 1, 5)],
        "C1-C2-H7": [(0, 1, 6), (0, 1, 7)],
    },
)


# ── Fluorobenzene, C6H5F — HELD OUT ──────────────────────────────────────────
# Structure: Bak, Christensen, Hansen-Nygaard & Tannenbaum, J. Chem. Phys. 26,
# 134 (1957), Cartesians via NIST CCCBDB casno 462066.
# Constants: NBS Monograph 70 Vol. IV p.281, entry 1280 (ref 737).
#
# This molecule is deliberately excluded from MOLECULES. The hybrid's prior
# width was calibrated on the three above, so testing it here -- on a molecule
# that took no part in that choice -- is the only way to tell whether the
# setting generalises or was fitted to the calibration set.
#
# It is also a harder case than any of them: four measured species give 12
# constants against 30 internal degrees of freedom, and the substitutions are
# all deuterium, so no carbon is ever located directly.
#
# Atom order: F, C1 ipso, C2/C6 ortho, C3/C5 meta, C4 para, H on 2,6,3,5,4.

FLUOROBENZENE = ReferenceMolecule(
    key="fluorobenzene",
    name="Fluorobenzene",
    formula="C6H5F",
    elems=["F", "C", "C", "C", "C", "C", "C", "H", "H", "H", "H", "H"],
    geometry=np.array([
        [0.0000,  0.0000, -2.2030],
        [0.0000,  0.0000, -0.8490],
        [0.0000, -1.2170, -0.1930],
        [0.0000,  1.2170, -0.1930],
        [0.0000, -1.2080,  1.2020],
        [0.0000,  1.2080,  1.2020],
        [0.0000,  0.0000,  1.9030],
        [0.0000, -2.1370, -0.7610],
        [0.0000,  2.1370, -0.7610],
        [0.0000, -2.1470,  1.7430],
        [0.0000,  2.1470,  1.7430],
        [0.0000,  0.0000,  2.9830],
    ]),
    masses=np.array([M_F] + [M_C12] * 6 + [M_H] * 5),
    species=[
        Isotopologue("1281 parent", {}, (5663.54, 2570.64, 1767.94)),
        # 3d: one meta hydrogen, which breaks C2v -- the compilation lists it
        # as Cs, confirming a single substitution off the symmetry axis.
        Isotopologue("1282 3d (meta)", {9: M_D}, (5394.27, 2529.99, 1722.07)),
        # 4d: the para hydrogen lies on the symmetry axis, so C2v survives.
        Isotopologue("1283 4d (para)", {11: M_D}, (5663.64, 2459.72, 1714.75)),
        Isotopologue("1284 2,4,6-d3", {7: M_D, 8: M_D, 11: M_D},
                     (5134.71, 2445.03, 1656.19)),
    ],
    structure_source=("Bak, Christensen, Hansen-Nygaard & Tannenbaum, "
                      "J. Chem. Phys. 26, 134 (1957); CCCBDB"),
    constants_source="NBS Monograph 70 Vol. IV p.281 (entry 1280)",
    bonds={
        "C1-F":        [(1, 0)],
        "C1-C2":       [(1, 2), (1, 3)],
        "C2-C3":       [(2, 4), (3, 5)],
        "C3-C4":       [(4, 6), (5, 6)],
        "C2-H2":       [(2, 7), (3, 8)],
        "C3-H3":       [(4, 9), (5, 10)],
        "C4-H4":       [(6, 11)],
    },
    angles={
        "F-C1-C2":     [(0, 1, 2), (0, 1, 3)],
        "C2-C1-C6":    [(2, 1, 3)],
        "C1-C2-C3":    [(1, 2, 4), (1, 3, 5)],
        "C2-C3-C4":    [(2, 4, 6), (3, 5, 6)],
        "C3-C4-C5":    [(4, 6, 5)],
        "C1-C2-H2":    [(1, 2, 7), (1, 3, 8)],
        "C2-C3-H3":    [(2, 4, 9), (3, 5, 10)],
        "C3-C4-H4":    [(4, 6, 11), (5, 6, 11)],
    },
)


#: Molecules the hybrid's prior width was calibrated on.
MOLECULES = [VINYL_FLUORIDE, ACETYL_FLUORIDE, FLUOROETHANE]

#: Molecules held out of that calibration, for validation only.
HELDOUT = [FLUOROBENZENE]


# ═══════════════════════════════════════════════════════════════════════════
# Second set: three further monofluorinated molecules, chosen after the first
# three to test the calibrated hybrid on data it played no part in tuning.
#
# All constants are measured values from NBS Monograph 70. The set was picked
# to span the regimes that matter rather than to be uniform:
#
#   formyl fluoride     over-determined  (12 constants, 6 parameters)
#   fluoroacetylene     data nearly exact (6 B values, 3 bond lengths)
#   chlorofluoromethane undersaturated   (6 constants, 9 parameters)
#
# Every structure below reproduces every one of its measured constants to
# within the r_s-versus-r_0 range, checked by
# scripts/check_monofluoro_references.py.
# ═══════════════════════════════════════════════════════════════════════════

def _fcho_geometry(rco=1.181, rcf=1.338, rch=1.095, a_ocf=122.8, a_och=127.3):
    C = np.zeros(3)
    O = np.array([0.0, rco, 0.0])
    t, u = np.radians(a_ocf), np.radians(a_och)
    F = rcf * np.array([np.sin(t), np.cos(t), 0.0])
    H = rch * np.array([-np.sin(u), np.cos(u), 0.0])
    return np.array([C, O, F, H])


# ── Formyl fluoride, FCHO ────────────────────────────────────────────────────
# Structure: Le Blanc, Laurie & Gwinn, J. Chem. Phys. 33, 598 (1960).
# Constants: NBS Monograph 70 Vol. IV p.62, entry 270.
# Rejected from the first set on a CCCBDB geometry/constants mismatch of 6.2%;
# against the measured constants here the same structure agrees to 0.54%, so it
# was the CCCBDB constants that were wrong, not the geometry.
FORMYL_FLUORIDE = ReferenceMolecule(
    key="formyl_fluoride",
    name="Formyl fluoride",
    formula="FCHO",
    elems=["C", "O", "F", "H"],
    geometry=_fcho_geometry(),
    masses=np.array([M_C12, M_O16, M_F, M_H]),
    species=[
        Isotopologue("271 parent", {}, (91153.57, 11760.37, 10396.79)),
        Isotopologue("272 D", {3: M_D}, (65096.59, 11761.74, 9941.71)),
        Isotopologue("273 13C", {0: M_C13}, (88505.1, 11755.2, 10357.3), (1, 1, 1)),
        Isotopologue("274 18O", {1: M_O18}, (89769.5, 11102.9, 9863.4), (1, 1, 1)),
    ],
    structure_source="Le Blanc, Laurie & Gwinn, J. Chem. Phys. 33, 598 (1960)",
    constants_source="NBS Monograph 70 Vol. IV p.62 (entry 270)",
    bonds={"C=O": [(0, 1)], "C-F": [(0, 2)], "C-H": [(0, 3)]},
    angles={"O=C-F": [(1, 0, 2)], "O=C-H": [(1, 0, 3)], "F-C-H": [(2, 0, 3)]},
)


# ── Fluoroacetylene, HC≡CF ───────────────────────────────────────────────────
# Structure: Tyler & Sheridan, Trans. Faraday Soc. 59, 2661 (1963).
# Constants: NBS Monograph 70 Vol. IV p.131, entry 620 -- B only, as a linear
# molecule has no A and B equals C.
# The published r_s structure was derived from these same six constants, so it
# reproduces them to 0.06%. Spectroscopy alone should therefore do very well
# here; the question this molecule asks is whether the hybrid stays out of the
# way when the data is already excellent.
FLUOROACETYLENE = ReferenceMolecule(
    key="fluoroacetylene",
    name="Fluoroacetylene",
    formula="HC2F",
    elems=["H", "C", "C", "F"],
    geometry=np.column_stack([
        np.zeros(4), np.zeros(4), np.cumsum([0.0, 1.0553, 1.1980, 1.2790])]),
    masses=np.array([M_H, M_C12, M_C12, M_F]),
    species=[
        Isotopologue("621 parent", {}, (None, 9706.22, None)),
        Isotopologue("622 13C (CF)", {2: M_C13}, (None, 9700.71, None)),
        Isotopologue("623 13C (CH)", {1: M_C13}, (None, 9373.95, None)),
        Isotopologue("624 D", {0: M_D}, (None, 8736.09, None)),
        Isotopologue("625 D + 13C (CF)", {0: M_D, 2: M_C13}, (None, 8733.94, None)),
        Isotopologue("626 D + 13C (CH)", {0: M_D, 1: M_C13}, (None, 8486.33, None)),
    ],
    structure_source="Tyler & Sheridan, Trans. Faraday Soc. 59, 2661 (1963)",
    constants_source="NBS Monograph 70 Vol. IV p.131 (entry 620)",
    bonds={"C-H": [(0, 1)], "C#C": [(1, 2)], "C-F": [(2, 3)]},
    # Linear: the single angle is 180 deg and carries no structural information,
    # but errors() needs a non-empty angle set.
    angles={"H-C#C": [(0, 1, 2)]},
)


def _ch2clf_geometry(rF=1.359, rCl=1.759, rH=1.087,
                     aFCl=110.2, aClH=108.0, aFH=109.0):
    aFCl, aClH, aFH = np.radians([aFCl, aClH, aFH])
    C = np.zeros(3)
    Cl = np.array([0.0, 0.0, rCl])
    f = np.array([np.sin(aFCl), 0.0, np.cos(aFCl)])
    uz = np.cos(aClH)
    ux = (np.cos(aFH) - f[2] * uz) / f[0]
    uy = np.sqrt(max(0.0, 1 - ux ** 2 - uz ** 2))
    return np.array([C, Cl, rF * f,
                     rH * np.array([ux, uy, uz]), rH * np.array([ux, -uy, uz])])


#: Chlorofluoromethane's semi-experimental equilibrium structure, as
#: published parameters (Angstrom, degrees) with their quoted uncertainties:
#: Vogt, Demaison & Rudolph, "Accurate equilibrium structures of fluoro- and
#: chloroderivatives of methane", Mol. Phys. 112, 2873 (2014), doi
#: 10.1080/00268976.2014.915067. Read from W. C. Bailey's NQCC compilation
#: (nqcc-549512.pages.gwdg.de/CH2FCl.html, Table 3, "reSE [4]"); the paper's
#: own full text is paywalled and was not read.
#:
#: CHECKED against this file's own data before being wired in, which a
#: mis-copied digit would fail: the r_e's rotational constants reproduce the
#: B0 below plus B3LYP/6-31G(d) vibrational corrections (normal-mode cubic,
#: Watson) to 0.044-0.057% on A, B and C of both chlorine isotopologues --
#: 18.8, 3.3 and 2.6 MHz on the 35Cl species against correction sigmas of
#: 128, 6.8 and 6.1 -- while the effective structure above misses them by
#: 0.26-0.35% (3-4 sigma on B and C). A 1 mA slip in C-Cl alone moves B by
#: ~0.1%. The two structures differ by 3.24 mA (bond RMS).
CH2CLF_RE_SE = {"C-Cl": (1.7641, 0.0003), "C-F": (1.3595, 0.0003), "C-H": (1.0847, 0.0002),
                "Cl-C-F": (110.03, 0.01), "Cl-C-H": (107.91, 0.02), "H-C-H": (112.52, 0.03)}
CH2CLF_RE_SE_SOURCE = (
    "r_e^SE, Vogt, Demaison & Rudolph, Mol. Phys. 112, 2873 (2014), "
    "doi 10.1080/00268976.2014.915067, as tabulated in Bailey's NQCC "
    "compilation (CH2FCl, Table 3); checked against this file's B0 plus "
    "B3LYP/6-31G(d) corrections to 0.06%")


def _ch2clf_geometry_hch(rCl, rF, rH, aClF, aClH, aHH):
    """CH2ClF from the parameters an equilibrium study publishes (H-C-H, not
    F-C-H): C at the origin, Cl on +z, F in the xz-plane, the H pair mirrored
    in y on the side away from F -- the frame _ch2clf_geometry uses."""
    aClF, aClH, aHH = np.radians([aClF, aClH, aHH])
    uz = np.cos(aClH)
    uy = np.sqrt((1.0 - np.cos(aHH)) / 2.0)
    ux = -np.sqrt(max(0.0, 1.0 - uz ** 2 - uy ** 2))
    return np.array([np.zeros(3), [0.0, 0.0, rCl], rF * np.array([np.sin(aClF), 0.0, np.cos(aClF)]),
                     rH * np.array([ux, uy, uz]), rH * np.array([ux, -uy, uz])])


# ── Chlorofluoromethane, CH2ClF ──────────────────────────────────────────────
# Structure: Müller, J. Am. Chem. Soc. 75, 860 (1953) / Landolt-Bornstein.
# Constants: NBS Monograph 70 Vol. IV p.77, entry 330.
# The two species come from chlorine's own natural isotopes, so no synthesis
# was needed. Six constants against nine parameters makes this the
# undersaturated case of the set.
#
# Checked 2026-11-20 (T-09): the one further species published is 13CH2 35ClF
# (Blanco, Lesarri, Lopez, Alonso & Guarnieri, J. Mol. Spectrosc. 174, 397
# (1995), 8-250 GHz; paywalled, its constants not read); no deuterated study
# was found. Blanco's 35Cl ground state, as printed by Pietropolli Charmet et
# al., J. Chem. Phys. 139, 164302 (2013), Table II (Watson A, I^r): A0
# 41811.2198(98), B0 5715.97941(42), C0 5194.89167(14) MHz -- within 1.1 /
# 0.28 / 0.29 MHz of the values below, against fit sigmas of 121 / 6.3 / 5.6,
# so swapping them in changes nothing. A synthetic 13C species (built from the
# r_e^SE below) barely moves the offsets fit (B3LYP 6.00 -> 5.86-5.97 mA vs
# r_e), because the fit weights the targets as independent and a 13C isotope
# shift is ~0.1% of a constant; with correlated weights it could help (see
# backlog F14), so that conclusion is about this engine's weighting, not about
# what a 13C species can tell.
CHLOROFLUOROMETHANE = ReferenceMolecule(
    key="chlorofluoromethane",
    name="Chlorofluoromethane",
    formula="CH2ClF",
    elems=["C", "Cl", "F", "H", "H"],
    geometry=_ch2clf_geometry(),
    masses=np.array([M_C12, M_CL35, M_F, M_H, M_H]),
    species=[
        Isotopologue("331 Cl-35", {}, (41810.1, 5715.7, 5194.6), (1, 1, 1)),
        Isotopologue("332 Cl-37", {1: M_CL37}, (41738.2, 5580.5, 5081.6), (1, 1, 1)),
    ],
    structure_source="Muller, J. Am. Chem. Soc. 75, 860 (1953)",
    constants_source="NBS Monograph 70 Vol. IV p.77 (entry 330)",
    geometry_re=_ch2clf_geometry_hch(*(CH2CLF_RE_SE[k][0] for k in (
        "C-Cl", "C-F", "C-H", "Cl-C-F", "Cl-C-H", "H-C-H"))),
    geometry_re_source=CH2CLF_RE_SE_SOURCE,
    geometry_re_uncertainty_ma=0.3,
    bonds={"C-Cl": [(0, 1)], "C-F": [(0, 2)], "C-H": [(0, 3), (0, 4)]},
    angles={"F-C-Cl": [(2, 0, 1)], "Cl-C-H": [(1, 0, 3), (1, 0, 4)],
            "F-C-H": [(2, 0, 3), (2, 0, 4)], "H-C-H": [(3, 0, 4)]},
)


#: The second, independent set.
MOLECULES_SET2 = [FORMYL_FLUORIDE, FLUOROACETYLENE, CHLOROFLUOROMETHANE]


#: Water's equilibrium structure, as published parameters rather than
#: coordinates, so the two can never drift apart.
WATER_R_E = 0.95777          # Angstrom
WATER_THETA_E_DEG = 104.48


def _bent_xy(r_ang: float, theta_deg: float) -> np.ndarray:
    """C2v XY2 geometry: heavy atom at the origin, C2 axis along +y."""
    half = np.radians(theta_deg) / 2.0
    return np.array([
        [0.0, 0.0, 0.0],
        [r_ang * np.sin(half), r_ang * np.cos(half), 0.0],
        [-r_ang * np.sin(half), r_ang * np.cos(half), 0.0],
    ])


#: Ozone's published EQUILIBRIUM structure, as distinct from the r_s structure
#: its benchmark reference carries. Tyuterev et al., J. Mol. Spectrosc. 198, 57
#: (1999), quoted to +/-0.00015 A and +/-0.0025 deg.
#:
#: The pair is worth having because it quantifies the yardstick. The r_s
#: reference gives r(O-O) = 1.27170 A and the r_e gives 1.27276 A -- 1.06 mA
#: apart, against a best reported hybrid result for ozone of 1.00 mA. So an
#: ozone figure quoted without saying which reference it used is ambiguous by
#: its own magnitude.
# ── Equilibrium references still wanted ─────────────────────────────────────
#
# Four of nine molecules have a published r_e here: water (Csaszar et al.
# 2005), ozone (Tyuterev et al. 1999, below) and, since 2026-11-19,
# chlorofluoromethane (Vogt, Demaison & Rudolph 2014, r_e^SE, +/-0.3 mA; see
# CH2CLF_RE_SE) and vinyl fluoride (Piccardo et al. 2015, r_e^SE, +/-0.2 mA;
# see VINYL_FLUORIDE_RE_SE). The other five are scored against r_s or
# effective structures, which is the binding constraint on what the
# benchmark can demonstrate -- ozone's two references are 1.06 mA apart, and
# that is larger than most of the differences between configurations the
# benchmark is trying to resolve.
#
# ADDING ONE IS A THREE-LINE CHANGE: set geometry_re, geometry_re_source and
# geometry_re_uncertainty_ma on the molecule, and the benchmark picks up the
# extra columns automatically. What is missing is the numbers, not the
# plumbing.
#
# THE UNCERTAINTY IS NOT OPTIONAL, and that is the lesson of this round. A
# reference is only a yardstick if it is finer than what it measures, and the
# numbers are now known: the hybrid's own error on water is 0.754 mA after
# correction, while the effective structures this set is otherwise scored
# against sit a median 6.2 mA from the engine's data-only fit -- and the
# engine reproduces the constants BETTER than those structures do, in six
# cases out of six, so that 6.2 is the width of the family the constants
# allow rather than an error. CCCBDB quotes +/-5 mA on the same structures,
# which agrees. Hence RE_REFERENCE_MAX_UNCERTAINTY_MA = 0.5 and
# equilibrium_reference_quality(), so a coarse reference cannot be wired in
# and silently start reporting its own error as the engine's.
#
# TWO SOURCES ARE RULED OUT, both tempting:
#
#   CCCBDB is fetchable after all -- https://cccbdb.nist.gov/exp2x.asp?
#   casno=<CAS>&charge=0 returns the internal-coordinate table, correcting
#   the note below. But formyl fluoride's entry is Landolt-Bornstein 1976
#   from Miller & Curl's 1961 microwave work, quoting +/-0.005 A on bonds and
#   +/-0.5 to 3 deg on angles, and the page does not say whether it is r_e,
#   r_0 or r_s. Ten times too coarse, and of unstated type.
#
#   dev/re_fcho_ccsdt.json is a COMPUTED r_e for formyl fluoride at
#   CCSD(T)/cc-pVTZ that already lives in this repo, and it would be the
#   obvious thing to wire in. Its own file says not to: "converged": false,
#   and "the method's own bias (no core correlation, triple-zeta basis)
#   dominates at ~2-3 mA". That is three to four times the engine's error, so
#   scoring against it would measure the structure's bias. It is useful as a
#   cross-check, not as a reference.
#
# WHAT THIS SESSION ACTUALLY OBTAINED, and it is one number.
#
# Demaison's 2007 review is open access on HAL (hal.science/hal-00513162,
# Mol. Phys. 105, 3109, doi 10.1080/00268970701765811) and was read in full.
# It is a METHODS review, not a structure compilation: its only complete
# equilibrium structures are for CO, phosphine and stibine. The compilation
# that would have the rest is Demaison & Vogt's book, which is not open.
#
# Its Table 19 does give one hard parameter, for vinyl fluoride:
#
#     VINYL_FLUORIDE_RE_CCH_DEG below -- angle(CCH) = 125.95(20) deg,
#     from Demaison, J., 2006, J. Mol. Spectrosc. 239, 201
#     (doi 10.1016/j.jms.2006.07.007, confirmed NOT open access)
#
# One angle is not a geometry, so it cannot populate geometry_re. It is
# recorded because it is a real, sourced, uncertainty-quoted equilibrium
# number for a molecule in this set, and because at 0.20 deg it is just
# inside what could check a single coordinate -- the engine's own angle error
# on water is about 0.3 deg.
#
# AND IT CONFIRMS THE DEGENERACY, from an authoritative source rather than
# from our own fit. Table 19 lists that same angle as determined eight ways:
#
#     1958  r0   123.7          1979  rz   130.8(25)   [electron diffraction]
#     1961  r0   129.2          1989  rs   124.35(63)
#     1961  r0   120.9          1992  r0   127.6(42)
#     1974  rg   127.7(7)       2006  re   125.95(20)
#
# The three r0 determinations alone span 120.9 to 129.2 degrees -- 8.3 deg on
# one angle -- and the review's point in printing it is that "the resulting
# r0 structure may be widely different from the equilibrium structure". Our
# own measurement put the engine's data-only fit 2.29 deg from the published
# r0 for this molecule, which is well inside that published scatter. So the
# 6.2 mA degeneracy measured in this session is not an artefact of our fit;
# it is the known state of these references.
#
# Two further notes from the review, for whoever continues this:
#   - fluorobenzene has an rm(1)/rm(2) structure (13 parameters, 9
#     isotopologues), which the review credits to Tinti, Bizzocchi, Degli
#     Esposti & Dore, 2006, J. Mol. Spectrosc. 240, 202. That article is about
#     the sulfonium ion, so the credit is wrong and the source is still to be
#     found. rm approximates re and is worth chasing,
#     though fluorobenzene's data is 18 observables short of determining it.
#   - Table 21 lists rm structures for CH2=CHCl and CH2=CHBr but NOT
#     CH2=CHF, which is the "no second F isotope" problem again, in the one
#     place it can be seen directly.
#
#   molecule              what to look for
#   ------------------    ------------------------------------------------
#   fluoroacetylene       r_e^SE; HC2F appears in the Demaison semi-
#                         experimental series on small halogenated species
#   isocyanic acid        the Demaison et al. equilibrium structure cited by
#                         the HNCO nuclear-quadrupole literature; Fusina &
#                         Mills (1981) give r_z, which is NOT r_e
#   formyl fluoride       Demaison & Csaszar, J. Mol. Struct. 1023, 7 (2012)
#                         covers equilibrium C=O lengths incl. F2CO/Cl2CO
#   vinyl fluoride        FOUND (2026-11-19): r_e^SE in Piccardo et al.,
#                         J. Phys. Chem. A 119, 2058 (2015), open accepted
#                         manuscript -- wired in above (VINYL_FLUORIDE_RE_SE)
#   fluoroethane          r_e^SE; compare the propyne treatment
#   acetyl fluoride       unlikely to exist; a CCSD(T) r_e would have to
#                         stand in, and then it is theory, not a reference
#   chlorofluoromethane   FOUND (2026-11-19): r_e^SE in Vogt, Demaison &
#                         Rudolph, Mol. Phys. 112, 2873 (2014) -- wired in
#                         above. The same paper covers CHF2Cl, CHFCl2 and
#                         the other fluoro/chloromethanes.
#   fluoroacetylene, 2026-11-19 lead: Borro & Mills, J. Mol. Struct. 320, 237
#                         (1994) give r_e CH 1.0555(15), CC 1.1955(8), CF
#                         1.2781(8) A -- read from a search-engine summary of
#                         the abstract, not from the paper (its repository
#                         host is outside this session's network), and at
#                         0.8 mA too coarse for the bar in any case.
#   SE100 (Ceselin, Barone & Tasinato, J. Chem. Theory Comput. 17, 7290
#                         (2021), open on PMC). Read 2026-11-19: SI Table S1
#                         lists r_e^SE for HNCO (C=O 1.1644, C=N 1.2147, N-H
#                         1.0059 A; CNH 123.02, NCO 171.51 deg) and CH2=CHF
#                         (C1-F 1.3424, C=C 1.3213, C1-H4 1.0792, C2-H5 1.0785,
#                         C2-H6 1.0772 A; F-C1-H4 112.10, F-C1=C2 121.72,
#                         C1=C2-H5 121.32, C1=C2-H6 118.95 deg; SE100's H5 is
#                         cis to F, as here), and corroborates Vogt's CH2ClF.
#                         Both reproduce B0 + B3LYP/6-31G(d) corrections as
#                         well as Vogt's r_e does (HNCO 0.042% rms; vinyl
#                         fluoride B, C 0.035-0.057%), but Table S1 states NO
#                         uncertainty -- per-parameter sd appear only for the
#                         main text's eight new molecules. Vinyl fluoride's
#                         source, Piccardo 2015 JPCA, turned out to be open
#                         (accepted manuscript) WITH sd, and is wired in;
#                         HNCO's (Penocchio 2015 JCTC) is not, and it stays
#                         unwired ("unstated").
#                         No HCOF, HCCF, fluoroethane or acetyl fluoride.
#
# The canonical compilation is Demaison & Vogt, "Accurate Structure
# Determination of Free Molecules", which tabulates r_e for small molecules
# and is the right place to start.
#
# NOT GUESSED. Searches return method papers and citations but no
# transcribable tables: Demaison's vinyl fluoride and vinyl iodide study
# (J. Mol. Spectrosc. 2006) derives exactly the r_e^SE wanted here, and notes
# the obstacle this whole set runs into -- "there are no isotopic species
# available for F or I", which is the same reason this engine exists. The
# values are behind the journal.
#
# A mis-copied or too-coarse reference structure is worse than a missing one:
# it would silently move every error measured against it, in a direction
# nothing in the output would reveal. So these stay empty until somebody
# reads the numbers, WITH their uncertainties, off the source.

#: Vinyl fluoride's equilibrium C=C-H angle, the one equilibrium parameter
#: this session could source for any molecule in the set beyond water and
#: ozone. Demaison, J., 2006, J. Mol. Spectrosc. 239, 201, as tabulated in
#: Demaison's 2007 Mol. Phys. review (Table 19, open access on HAL).
#:
#: A single angle cannot populate geometry_re, so nothing scores against this
#: yet. It is here so the number does not have to be found twice, and because
#: its 0.20 deg uncertainty is inside RE_REFERENCE_MAX_UNCERTAINTY_MA's
#: spirit -- the engine's own angle error on water is about 0.3 deg.
VINYL_FLUORIDE_RE_CCH_DEG = 125.95
VINYL_FLUORIDE_RE_CCH_UNC_DEG = 0.20
VINYL_FLUORIDE_RE_CCH_SOURCE = (
    "Demaison, J., 2006, J. Mol. Spectrosc. 239, 201; angle(CCH) = "
    "125.95(20) deg, via Table 19 of Demaison, Mol. Phys. 105, 3109 (2007)")

#: Ozone's published equilibrium structure.
OZONE_R_E_ANG = 1.27276
OZONE_THETA_E_DEG = 116.7542
OZONE_R_E_SOURCE = ("Tyuterev et al., J. Mol. Spectrosc. 198, 57 (1999); "
                    "r_e = 1.27276(15) A, angle 116.7542(25) deg")


# ── Water, H2O — a deliberate stress test ────────────────────────────────────
# Structure: r_e = 0.95777 A, 104.48 deg -- the spectroscopic (nonadiabatic)
# equilibrium structure of Csaszar et al., J. Chem. Phys. 122, 214305 (2005),
# which agrees with the Hoy & Bunker force-field determination NIST CCCBDB
# lists as water's experimental geometry (0.958 A, 104.4776 +/- 0.0019 deg).
# Constants: NIST CCCBDB experimental values for H2O and D2O.
#
# The coordinates are generated from those two parameters rather than typed in:
# an earlier hand-entered set encoded 0.957982 A / 104.4929 deg, 0.2 mA and
# 0.013 deg away from the structure the comment claimed, which is a tenth of
# water's own benchmark error and so worth not carrying.
#
# Water is the hardest case here and it is included to show where the approach
# breaks down rather than where it works. Every fluorinated molecule above
# reproduces its own measured constants to 0.06-1.4%, with the residuals all
# one-signed -- the r_s-versus-r_0 offset. Water manages only 2.4%, and its
# residuals change sign across A, B and C (-1.8%, +0.5%, +2.5%).
#
# That is not a bad reference structure, it is the rigid-rotor model failing.
# Water is light and floppy, so zero-point averaging is both large and strongly
# anisotropic, and no single rigid geometry can reproduce all three constants.
# CCCBDB's own effective geometries for H2O and D2O differ (0.958 A / 104.478
# deg against 0.956 A / 105.200 deg), which is the same effect seen directly.
#
# sigma is therefore set to 2.5% rather than the usual 0.5-1%, to match the
# model error actually present. Weighting these constants as though they were
# good to 0.5% would ask the fit to reproduce mutually inconsistent numbers.
WATER = ReferenceMolecule(
    key="water",
    name="Water",
    formula="H2O",
    elems=["O", "H", "H"],
    geometry=_bent_xy(WATER_R_E, WATER_THETA_E_DEG),
    masses=np.array([M_O16, M_H, M_H]),
    species=[
        Isotopologue("H2-16O", {},
                     (835712.5, 435059.0, 278357.3), (1, 1, 1), (0.025,)*3),
        Isotopologue("D2-16O", {1: M_D, 2: M_D},
                     (462278.3, 218038.5, 145258.5), (1, 1, 1), (0.025,)*3),
    ],
    structure_source=(
        "Equilibrium structure r_e = 0.95777 A, 104.48 deg "
        "(Csaszar et al., J. Chem. Phys. 122, 214305 (2005); consistent with "
        "Hoy & Bunker via NIST CCCBDB)"
    ),
    structure_type="r_e",
    #: Csaszar's spectroscopic equilibrium structure; CCCBDB's concurring
    #: Hoy & Bunker determination quotes the angle to +/-0.0019 deg, which at
    #: this bond length is well under a tenth of a mAngstrom.
    geometry_re_uncertainty_ma=0.1,
    constants_source="NIST CCCBDB experimental rotational constants (H2O, D2O)",
    bonds={"O-H": [(0, 1), (0, 2)]},
    angles={"H-O-H": [(1, 0, 2)]},
)

#: Water on its own. Not monofluorinated -- included as a stress test.
WATER_SET = [WATER]


def _methyl(base, axis, r, ang_deg, phi0_deg):
    """Three hydrogens on `base`, splayed about `axis` at `ang_deg`."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    p1 = np.array([0.0, 0.0, 1.0])
    p1 = p1 - (p1 @ a) * a
    p1 /= np.linalg.norm(p1)
    p2 = np.cross(a, p1)
    t = np.radians(ang_deg)
    return [base + r * (np.cos(t) * a + np.sin(t) *
                        (np.cos(np.radians(phi0_deg + 120 * k)) * p1 +
                         np.sin(np.radians(phi0_deg + 120 * k)) * p2))
            for k in range(3)]


def _acetone_geometry(rCO=1.214, rCC=1.520, rCH=1.103,
                      aCCO=122.0, aHCC=110.5, phi0=30.0):
    C1 = np.zeros(3)
    O = np.array([0.0, rCO, 0.0])
    t = np.radians(aCCO)
    C2 = rCC * np.array([np.sin(t), np.cos(t), 0.0])
    C3 = rCC * np.array([-np.sin(t), np.cos(t), 0.0])
    return np.array([C1, O, C2, C3]
                    + _methyl(C2, C1 - C2, rCH, aHCC, phi0)
                    + _methyl(C3, C1 - C3, rCH, aHCC, -phi0))


# ── Acetone, (CH3)2CO ────────────────────────────────────────────────────────
# Structure: NIST CCCBDB, from Kuchitsu's compilation of free polyatomic
# structures (1998).
# Constants: NBS Monograph 70 Vol. III p.203, entry 750 (ref 271).
#
# Two measured species -- all-H and all-D -- give six constants against 24
# internal degrees of freedom, so this is the most undersaturated molecule in
# the whole set. Only two of ten atoms are ever substituted, and both methyls
# move together, so the carbonyl carbon and oxygen are never located directly.
#
# Two caveats worth stating. The reference is very likely a thermal-average
# (r_g) structure rather than r_s: its C-H of 1.103 A is long, and every
# residual against the measured constants comes out negative, meaning the
# reference is larger than the ground state -- the opposite sign to every r_s
# structure above. And acetone has two coupled methyl rotors, so the measured
# constants are torsionally averaged effective values; the compilation lists
# separate constants for the A and B torsional states, which differ from these
# by around 20 MHz in A.
#
# The methyl torsional phase turns out not to matter: rotating both methyls
# through 0, 30, 60 and 90 degrees changes the worst deviation by less than
# 0.01%, because the three hydrogens are symmetric about the rotor axis.
ACETONE = ReferenceMolecule(
    key="acetone",
    name="Acetone",
    formula="C3H6O",
    elems=["C", "O", "C", "C"] + ["H"] * 6,
    geometry=_acetone_geometry(),
    masses=np.array([M_C12, M_O16, M_C12, M_C12] + [M_H] * 6),
    species=[
        Isotopologue("751 (CH3)2CO", {}, (10165.20, 8515.27, 4910.15)),
        Isotopologue("752 (CD3)2CO", {i: M_D for i in range(4, 10)},
                     (8469.40, 6419.60, 4011.28)),
    ],
    structure_source="NIST CCCBDB, Kuchitsu compilation (1998)",
    constants_source="NBS Monograph 70 Vol. III p.203 (entry 750)",
    bonds={
        "C1=O":  [(0, 1)],
        "C1-C2": [(0, 2), (0, 3)],
        "C2-H":  [(2, 4), (2, 5), (2, 6), (3, 7), (3, 8), (3, 9)],
    },
    angles={
        "C2-C1-C3": [(2, 0, 3)],
        "O=C1-C2":  [(1, 0, 2), (1, 0, 3)],
        "C1-C2-H":  [(0, 2, 4), (0, 2, 5), (0, 2, 6),
                     (0, 3, 7), (0, 3, 8), (0, 3, 9)],
        "H-C2-H":   [(4, 2, 5), (4, 2, 6), (5, 2, 6),
                     (7, 3, 8), (7, 3, 9), (8, 3, 9)],
    },
)

#: Acetone on its own. Not monofluorinated -- a large, heavily undersaturated
#: test with two coupled internal rotors.
ACETONE_SET = [ACETONE]


# ═══════════════════════════════════════════════════════════════════════════
# Third set: three molecules chosen to probe different failure modes rather
# than different chemistry. None is fluorinated; all are small or symmetric so
# they run quickly.
#
#   ozone            no hydrogens at all, and a molecule single-reference
#                    quantum chemistry is known to describe badly
#   ethylene oxide   a strained three-membered ring
#   isocyanic acid   quasi-linear, where one measured constant is unusable
# ═══════════════════════════════════════════════════════════════════════════

def _ozone_geometry(r=1.2717, angle=116.78):
    a = np.radians(angle) / 2
    return np.array([[0.0, 0.0, 0.0],
                     [r * np.sin(a), r * np.cos(a), 0.0],
                     [-r * np.sin(a), r * np.cos(a), 0.0]])


# ── Ozone, O3 ────────────────────────────────────────────────────────────────
# Structure: r(O-O) = 1.2717 A, 116.78 deg (standard r_s values).
# Constants: NBS Monograph 70 Vol. IV p.402, entry 1840.
#
# Fifteen measured constants for what is really two parameters, so the spectral
# side is as well determined as it ever gets here. What makes ozone interesting
# is the other side: its wavefunction has strong multireference character, and
# single-determinant methods describe it poorly. If the hybrid is going to earn
# its keep by rescuing bad theory, this is where it should show.
#
# It also has no hydrogens, which removes the failure mode that dominated every
# earlier molecule -- light atoms that barely shift the moments of inertia and
# so absorb all the fit's error.
#
# Atom order: central O, then the two terminal O.
OZONE = ReferenceMolecule(
    key="ozone",
    name="Ozone",
    formula="O3",
    elems=["O", "O", "O"],
    geometry=_ozone_geometry(),
    masses=np.array([M_O16] * 3),
    species=[
        Isotopologue("1841 all-16O", {}, (106536.1, 13349.12, 11834.45), (1, 2, 2)),
        Isotopologue("1842 18O terminal", {1: M_O18}, (104569.4, 12590.4, 11214.6),
                     (1, 1, 1)),
        Isotopologue("1843 18O central", {0: M_O18}, (98645.96, 13352.51, 11731.78),
                     (2, 2, 2)),
        Isotopologue("1844 18O central+terminal", {0: M_O18, 1: M_O18},
                     (96676.8, 12591.4, 11115.6), (1, 1, 1)),
        Isotopologue("1845 all-18O", {0: M_O18, 1: M_O18, 2: M_O18},
                     (94768.2, 11886.5, 10536.9), (1, 1, 1)),
    ],
    structure_source="r_s structure, r(O-O) = 1.2717 A, angle 116.78 deg",
    structure_type="r_s",
    geometry_re=_bent_xy(OZONE_R_E_ANG, OZONE_THETA_E_DEG),
    geometry_re_source=OZONE_R_E_SOURCE,
    #: Tyuterev quotes r_e = 1.27276(15) A, so 0.15 mA.
    geometry_re_uncertainty_ma=0.15,
    constants_source="NBS Monograph 70 Vol. IV p.402 (entry 1840)",
    bonds={"O-O": [(0, 1), (0, 2)]},
    angles={"O-O-O": [(1, 0, 2)]},
)


def _oxirane_geometry(cc=1.459, co=1.425, ch=1.084,
                      a_hcc=119.078, a_hco=114.704):
    C1 = np.array([-cc / 2, 0.0, 0.0])
    C2 = np.array([cc / 2, 0.0, 0.0])
    O = np.array([0.0, np.sqrt(co ** 2 - (cc / 2) ** 2), 0.0])
    out = [C1, C2, O]
    for C, other in ((C1, C2), (C2, C1)):
        a = (other - C) / np.linalg.norm(other - C)
        b = (O - C) / np.linalg.norm(O - C)
        ux = np.cos(np.radians(a_hcc)) * np.sign(a[0])
        uy = (np.cos(np.radians(a_hco)) - b[0] * ux) / b[1]
        uz = np.sqrt(max(0.0, 1 - ux ** 2 - uy ** 2))
        out += [C + ch * np.array([ux, uy, s * uz]) for s in (1, -1)]
    return np.array(out)


# ── Ethylene oxide (oxirane), C2H4O ──────────────────────────────────────────
# Structure: NIST CCCBDB, Kuchitsu compilation (1995).
# Constants: NBS Monograph 70 Vol. IV p.211, entry 840.
#
# A strained three-membered ring, where the bonding is unlike any of the open
# molecules above. Fifteen measured constants against fifteen degrees of
# freedom, so it is nominally exactly determined.
#
# The CH2 groups are tilted rather than symmetric about the ring bisector:
# H-C-C is 119.08 deg while H-C-O is 114.70 deg. Building them symmetrically
# instead costs a factor of two in the consistency check (2.3% against 1.5%),
# and swapping the two angles costs a factor of four (5.8%), so the tilt is
# resolved by the constants themselves and not merely asserted.
#
# Atom order: C1, C2, O, then the two hydrogens on C1 and the two on C2.
ETHYLENE_OXIDE = ReferenceMolecule(
    key="ethylene_oxide",
    name="Ethylene oxide",
    formula="C2H4O",
    elems=["C", "C", "O", "H", "H", "H", "H"],
    geometry=_oxirane_geometry(),
    masses=np.array([M_C12, M_C12, M_O16] + [M_H] * 4),
    species=[
        Isotopologue("841 parent", {}, (25483.7, 22120.9, 14098.0), (1, 1, 1)),
        Isotopologue("842 13C", {0: M_C13}, (25291.2, 21597.4, 13825.2), (1, 1, 1)),
        Isotopologue("843 d4", {3: M_D, 4: M_D, 5: M_D, 6: M_D},
                     (20399.0, 15457.0, 11544.0), (0, 0, 0)),
        Isotopologue("844 trans-d2", {3: M_D, 6: M_D},
                     (22945.1, 18198.6, 12585.5), (1, 1, 1)),
        Isotopologue("845 cis-d2", {3: M_D, 5: M_D},
                     (22700.3, 18318.5, 12650.3), (1, 1, 1)),
    ],
    structure_source="NIST CCCBDB, Kuchitsu compilation (1995)",
    constants_source="NBS Monograph 70 Vol. IV p.211 (entry 840)",
    bonds={
        "C-C": [(0, 1)],
        "C-O": [(0, 2), (1, 2)],
        "C-H": [(0, 3), (0, 4), (1, 5), (1, 6)],
    },
    angles={
        "C-O-C": [(0, 2, 1)],
        "O-C-C": [(2, 0, 1), (2, 1, 0)],
        "H-C-H": [(3, 0, 4), (5, 1, 6)],
        "H-C-C": [(3, 0, 1), (4, 0, 1), (5, 1, 0), (6, 1, 0)],
        "H-C-O": [(3, 0, 2), (4, 0, 2), (5, 1, 2), (6, 1, 2)],
    },
)


def _hnco_geometry(rNH=1.0026, rNC=1.2140, rCO=1.1662,
                   a_hnc=123.9, a_nco=172.6):
    N = np.zeros(3)
    C = np.array([rNC, 0.0, 0.0])
    t = np.radians(a_hnc)
    H = rNH * np.array([np.cos(t), np.sin(t), 0.0])
    b = np.radians(180.0 - a_nco)
    O = C + rCO * np.array([np.cos(b), -np.sin(b), 0.0])
    return np.array([N, H, C, O])


# ── Isocyanic acid, HNCO ─────────────────────────────────────────────────────
# Structure: r_s values, r(NH) 1.0026, r(NC) 1.2140, r(CO) 1.1662 A;
# HNC 123.9 deg, NCO 172.6 deg.
# Constants: NBS Monograph 70 Vol. IV p.69, entry 300.
#
# Quasi-linear: the NCO angle is only 7 degrees from straight, so the molecule
# executes a large-amplitude bend and its A constant is enormous (956 GHz) and
# effectively meaningless as a rigid-rotor quantity. The published structure
# reproduces the measured B and C to 0.26% but misses A by 11%, which is the
# large-amplitude motion showing rather than a bad structure.
#
# A is therefore excluded, leaving four constants for six degrees of freedom.
# That is the point of including it: real datasets contain constants that
# should not be fitted, and the machinery has to be told which.
#
# The direction of the NCO bend is fixed by the constants: bending the oxygen
# away from the hydrogen fits A to 11%, bending it toward gives 32%.
#
# Atom order: N, H, C, O.
ISOCYANIC_ACID = ReferenceMolecule(
    key="isocyanic_acid",
    name="Isocyanic acid",
    formula="HNCO",
    elems=["N", "H", "C", "O"],
    geometry=_hnco_geometry(),
    masses=np.array([M_N14, M_H, M_C12, M_O16]),
    species=[
        Isotopologue("301 HNCO", {}, (None, 11071.02, 10910.58)),
        Isotopologue("303 DNCO", {1: M_D}, (None, 10313.61, 10079.67)),
    ],
    structure_source="r_s structure (Jones, Shoolery, Shulman & Yost 1950)",
    structure_type="r_s",
    constants_source="NBS Monograph 70 Vol. IV p.69 (entry 300)",
    bonds={"N-H": [(0, 1)], "N-C": [(0, 2)], "C-O": [(2, 3)]},
    angles={"H-N-C": [(1, 0, 2)], "N-C-O": [(0, 2, 3)]},
)

#: Third set: different failure modes rather than different chemistry.
MOLECULES_SET3 = [OZONE, ETHYLENE_OXIDE, ISOCYANIC_ACID]


# ── Calibration-only references ──────────────────────────────────────────────
#
# Molecules that give an otherwise single-member bond class a second member in
# the bond-offsets pool (backend.spectral.bond_offsets). Leave-one-out cannot
# calibrate a class seen in one molecule, which left chlorofluoromethane's C-Cl,
# isocyanic acid's C-N, water's O-H and ozone's O-O uncorrected (backlog N16,
# decisions D-33 to D-36).
#
# They carry an equilibrium structure and nothing else: no isotopologue
# constants, so they are never fitted or scored. They are only measured --
# theory minus reference, bond by bond -- by bond_offsets.measure_offsets. Each
# reference is r_e or r_e^SE with a stated uncertainty inside
# RE_REFERENCE_MAX_UNCERTAINTY_MA, so the offsets they contribute are the
# level of theory's error, not the yardstick's. (Most of the scored molecules'
# own references are r_s / effective; that mixed yardstick is backlog N3.)
#
# N-H has no member here: no N-H equilibrium structure with a readable stated
# uncertainty was found (2026-11-20; ammonia's 1.0110 A, Demaison, Margules &
# Boggs, Chem. Phys. 260, 65 (2000), is quoted without one where readable).
#
# C-Cl has one member on purpose (2026-11-20, decisions D-43). A second was
# measured on all nine scored molecules' offsets fits: CH2Cl2 (Vogt 2014
# r_e^SE, inside the limit) moved the mean hybrid bond error from 5.38 to
# 5.57 mA at HF/6-31G and from 4.13 to 4.11 at B3LYP/6-31G(d); CHF2Cl (Vogt
# 2014, C-Cl sd 0.9 mA, outside the limit) to 5.70 and 3.91 (measured at
# c8904da, before the alpha Hessian's rigid-motion projection, D-52, which
# moved isocyanic acid's HF offsets row 8.14 -> 28.56 mA). B3LYP's C-Cl
# error grows with fluorination (+25 mA in CH3Cl and CH2Cl2, +38 in CH2ClF,
# +40 in CHF2Cl), so only a fluorinated chloride transfers to chlorofluoro-
# methane there. Any new member also narrows the width given to every
# uncalibrated class (bond_offsets.uncorrected_class_bias pools all class
# means), which is how a C-Cl member moved isocyanic acid at HF.


def _ch3cl_geometry(r_ccl, r_ch, a_clch_deg):
    """C3v CH3Cl: C at the origin, Cl on +z, three H at Cl-C-H from the axis."""
    t = np.radians(a_clch_deg)
    out = [np.zeros(3), np.array([0.0, 0.0, r_ccl])]
    for phi in (0.0, 120.0, 240.0):
        p = np.radians(phi)
        out.append(r_ch * np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)]))
    return np.array(out)


def _hcn_geometry(r_ch, r_cn):
    """Linear H-C-N along z."""
    return np.array([[0.0, 0.0, -r_ch], [0.0, 0.0, 0.0], [0.0, 0.0, r_cn]])


def _h2o2_geometry(r_oo, r_oh, a_ooh_deg, tau_deg):
    """C2 H2O2: O1 at the origin, O2 on +z, H-O-O-H dihedral tau."""
    t, p = np.radians(a_ooh_deg), np.radians(tau_deg)
    o1, o2 = np.zeros(3), np.array([0.0, 0.0, r_oo])
    h1 = o1 + r_oh * np.array([np.sin(t), 0.0, np.cos(t)])
    h2 = o2 + r_oh * np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), -np.cos(t)])
    return np.array([o1, o2, h1, h2])


METHYL_CHLORIDE = ReferenceMolecule(
    key="methyl_chloride",
    name="Methyl chloride",
    formula="CH3Cl",
    elems=["C", "Cl", "H", "H", "H"],
    geometry=_ch3cl_geometry(1.777716, 1.083484, 108.3723),
    masses=np.array([M_C12, M_CL35, M_H, M_H, M_H]),
    species=[],
    structure_source=(
        "r_e^SE, Melosso et al., Molecules 30, 1604 (2025), "
        "doi:10.3390/molecules30071604, Table 5 (CCSD(T)/VQZ-V(Q+d)Z "
        "vibrational corrections, 14 isotopologues): r(C-Cl) = 1.777716(10) A, "
        "r(C-H) = 1.083484(17) A, Cl-C-H = 108.3723(18) deg, 95% confidence "
        "intervals. Agrees with Pietropolli Charmet et al., JQSRT 305, 108624 "
        "(2023) (1.777725(11), 1.083450(17), 108.3740(19)) and a CCSD(T)/CBS "
        "composite (1.77792, 1.08339, 108.384)."
    ),
    structure_type="r_e",
    #: The paper's 95% intervals: 0.010 mA (C-Cl), 0.017 mA (C-H).
    geometry_re_uncertainty_ma=0.02,
    constants_source="none: calibration-only entry, nothing is fitted",
    bonds={"C-Cl": [(0, 1)], "C-H": [(0, 2), (0, 3), (0, 4)]},
    angles={"Cl-C-H": [(1, 0, 2), (1, 0, 3), (1, 0, 4)],
            "H-C-H": [(2, 0, 3), (2, 0, 4), (3, 0, 4)]},
)

HYDROGEN_CYANIDE = ReferenceMolecule(
    key="hydrogen_cyanide",
    name="Hydrogen cyanide",
    formula="HCN",
    elems=["H", "C", "N"],
    geometry=_hcn_geometry(1.06501, 1.15324),
    masses=np.array([M_H, M_C12, M_N14]),
    species=[],
    structure_source=(
        "r_e, Carter, Mills & Handy, \"The equilibrium structure of HCN\", "
        "J. Chem. Phys. (1992): r(C-H) = 1.06501(8) A, r(C-N) = 1.15324(2) A, "
        "from the ground-state constants of eight isotopologues with "
        "variational B0 - Be. Values as quoted in the abstract; full text not "
        "read. Its C#N joins isocyanic acid's N=C in the C-N class: "
        "bond_class ignores bond order by design."
    ),
    structure_type="r_e",
    #: 0.08 mA (C-H), 0.02 mA (C-N), as quoted.
    geometry_re_uncertainty_ma=0.08,
    constants_source="none: calibration-only entry, nothing is fitted",
    bonds={"C-H": [(1, 0)], "C-N": [(1, 2)]},
    angles={},
)

HYDROGEN_PEROXIDE = ReferenceMolecule(
    key="hydrogen_peroxide",
    name="Hydrogen peroxide",
    formula="H2O2",
    elems=["O", "O", "H", "H"],
    geometry=_h2o2_geometry(1.4523, 0.9618, 99.78, 113.5),
    masses=np.array([M_O16, M_O16, M_H, M_H]),
    species=[],
    structure_source=(
        "r_e^SE, Baraban, Changala & Stanton, \"The equilibrium structure of "
        "hydrogen peroxide\", J. Mol. Spectrosc. 343, 92-95 (2018): r(O-O) = "
        "1.4523(2) A, r(O-H) = 0.9618(2) A, H-O-O = 99.78(4) deg, H-O-O-H = "
        "113.5(2) deg, as tabulated by Herberth, Giesen & Yamada, J. Mol. "
        "Spectrosc. 362, 37 (2019) (arXiv:2105.09186, Table 5), whose own fit "
        "agrees: 1.4518(6), 0.962(1), 100.0(1), 113.7(2). Baraban's paper "
        "itself not read."
    ),
    structure_type="r_e",
    #: 0.2 mA on both bonds, as quoted.
    geometry_re_uncertainty_ma=0.2,
    constants_source="none: calibration-only entry, nothing is fitted",
    bonds={"O-O": [(0, 1)], "O-H": [(0, 2), (1, 3)]},
    angles={"O-O-H": [(1, 0, 2), (0, 1, 3)]},
)


# --- C-S calibration references (T-116 / T-145, page item 21) -------------------
#
# Penocchio, Mendolicchio, Tasinato & Barone, "Structural features of the
# carbon-sulfur chemical bond: a semi-experimental perspective", Can. J. Chem.
# 94, 1065-1076 (2016), doi:10.1139/cjc-2016-0282, Tables 1 and 2: the r_e^SE
# column with B2PLYP/VTZ vibrational corrections (Angstrom, degrees).
#
# Selection, fixed before any offset was computed (T-116): every molecule in
# those tables with a C-S bond, outside the validation set, whose C-S
# uncertainty in that column is within RE_REFERENCE_MAX_UNCERTAINTY_MA (as
# 1 sigma) and whose B3LYP- and B2PLYP-corrected C-S agree within 0.5 mA. The
# paper's parenthesised values are 95% half-widths (its Eq. 11, Student t),
# divided here by 1.96, an upper bound on 1 sigma at any number of degrees of
# freedom. Each entry names its C-S bond(s) only, so it adds members to the
# C-S class and to no other: its other parameters build the geometry and are
# pinned by dev/tests/test_calibration_references.py.

M_S32 = 31.9720711744
_CS_T95 = 1.96
_CS_SOURCE = ("r_e^SE, Penocchio, Mendolicchio, Tasinato & Barone, Can. J. Chem. 94, "
              "1065 (2016), doi:10.1139/cjc-2016-0282, Table {t}, B2PLYP/VTZ-corrected "
              "column ({values}). Calibration-only: contributes its C-S bond(s) only.")


def _cs_unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _cs_dist(x, i, j):
    return float(np.linalg.norm(x[i] - x[j]))


def _cs_angle(x, i, j, k):
    a, b = x[i] - x[j], x[k] - x[j]
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def _cs_planar(start2d, bonds, angles):
    """Planar structure (z = 0) meeting the bond lengths and angles exactly.

    The system is square (two coordinates per atom against the bonds, the
    angles and three frame conditions), solved from a rough start.
    """
    from scipy.optimize import least_squares

    n = len(start2d)

    def res(p):
        x = np.zeros((n, 3))
        x[:, :2] = p.reshape(n, 2)
        r = [_cs_dist(x, i, j) - d for (i, j), d in bonds]
        r += [np.radians(_cs_angle(x, i, j, k) - a) for (i, j, k), a in angles]
        r += [x[0, 0], x[0, 1], x[1, 1]]       # atom 0 at the origin, atom 1 on +x
        return np.array(r)

    sol = least_squares(res, np.asarray(start2d, float).ravel(), xtol=1e-15, ftol=1e-15, gtol=1e-15)
    worst = float(np.max(np.abs(res(sol.x))))
    if worst > 1e-9:
        raise RuntimeError(f"planar reference geometry not solved (worst residual {worst:.1e})")
    x = np.zeros((n, 3))
    x[:, :2] = sol.x.reshape(n, 2)
    return x


def _cs_ring5_start(radius=1.15):
    t = np.radians(90 + 72 * np.arange(5))
    return np.c_[radius * np.cos(t), radius * np.sin(t)]


#: Thiirane, Table 1 (C2v): S, C1, C2, H1a, H1b, H2a, H2b.
CS_THIIRANE_PARAMS = dict(r_SC=1.8111, r_CH=1.0798, a_CSC=48.25, a_SCH=114.98, a_HCH=115.66)


def _thiirane_geometry(r_SC, r_CH, a_CSC, a_SCH, a_HCH):
    """S on +z, the carbons on the x axis, each CH2 symmetric about the xz plane."""
    h, hh = np.radians(a_CSC / 2), np.radians(a_HCH / 2)
    s = np.array([0.0, 0.0, r_SC * np.cos(h)])
    c1 = np.array([r_SC * np.sin(h), 0.0, 0.0])

    def hydrogens(c, side):
        # The H-C-H bisector w lies in the xz plane, pointing away from the
        # other carbon; S-C-H fixes its angle to C->S: cos(hh) w.v = cos(SCH).
        v = _cs_unit(s - c)
        phi = np.arctan2(v[2], v[0])
        d = np.arccos(np.cos(np.radians(a_SCH)) / np.cos(hh))
        f = next(f for f in (phi + d, phi - d) if np.sign(np.cos(f)) == side)
        w = np.array([np.cos(f), 0.0, np.sin(f)])
        return [c + r_CH * (np.cos(hh) * w + y * np.sin(hh) * np.array([0.0, 1.0, 0.0]))
                for y in (+1, -1)]

    return np.array([s, c1, -c1, *hydrogens(c1, +1), *hydrogens(-c1, -1)])


#: Thioketene, Table 2 (C2v, S=C=C linear): S, C1, C2, H, H.
CS_THIOKETENE_PARAMS = dict(r_SC=1.5556, r_CC=1.3107, r_CH=1.0806, a_CCH=120.15)


def _thioketene_geometry(r_SC, r_CC, r_CH, a_CCH):
    s = np.zeros(3)
    c1 = np.array([0.0, 0.0, r_SC])
    c2 = np.array([0.0, 0.0, r_SC + r_CC])
    t = np.radians(180.0 - a_CCH)
    return np.array([s, c1, c2,
                     c2 + r_CH * np.array([np.sin(t), 0.0, np.cos(t)]),
                     c2 + r_CH * np.array([-np.sin(t), 0.0, np.cos(t)])])


#: 1,3,4-Thiadiazole, Table 1 (C2v, planar): S1, C2, N3, N4, C5, H2, H5.
CS_THIADIAZOLE_134_PARAMS = dict(r_SC=1.7161, r_CN=1.2987, r_CH=1.0782,
                                 a_CSC=86.31, a_SCN=114.74, a_SCH=122.25)


def _thiadiazole134_geometry(r_SC, r_CN, r_CH, a_CSC, a_SCN, a_SCH):
    ring = _cs_ring5_start()
    S, C2, N3, N4, C5, H2, H5 = range(7)
    return _cs_planar(np.vstack([ring, 2.0 * ring[1], 2.0 * ring[4]]),
                      [((S, C2), r_SC), ((S, C5), r_SC), ((C2, N3), r_CN), ((C5, N4), r_CN),
                       ((C2, H2), r_CH), ((C5, H5), r_CH)],
                      [((C2, S, C5), a_CSC), ((S, C2, N3), a_SCN), ((S, C5, N4), a_SCN),
                       ((S, C2, H2), a_SCH), ((S, C5, H5), a_SCH)])


#: 1,2,3-Thiadiazole, Table 1 (Cs, planar): S1, N2, N3, C4, C5, H4, H5.
CS_THIADIAZOLE_123_PARAMS = dict(r_SN=1.6845, r_NN=1.2855, r_NC=1.3645, r_CS=1.6844,
                                 r_C4H=1.0764, r_C5H=1.0753, a_CSN=93.05, a_NNC=113.90,
                                 a_SNN=111.29, a_NCH=119.15, a_SCH=124.01)


def _thiadiazole123_geometry(r_SN, r_NN, r_NC, r_CS, r_C4H, r_C5H, a_CSN, a_NNC, a_SNN, a_NCH, a_SCH):
    ring = _cs_ring5_start()
    S, N2, N3, C4, C5, H4, H5 = range(7)
    return _cs_planar(np.vstack([ring, 2.0 * ring[3], 2.0 * ring[4]]),
                      [((S, N2), r_SN), ((N2, N3), r_NN), ((N3, C4), r_NC), ((C5, S), r_CS),
                       ((C4, H4), r_C4H), ((C5, H5), r_C5H)],
                      [((C5, S, N2), a_CSN), ((N2, N3, C4), a_NNC), ((S, N2, N3), a_SNN),
                       ((N3, C4, H4), a_NCH), ((S, C5, H5), a_SCH)])


#: 1,2,4-Thiadiazole, Table 1 (Cs, planar): S1, N2, C3, N4, C5, H3, H5.
CS_THIADIAZOLE_124_PARAMS = dict(r_S1N2=1.6449, r_N2C3=1.3146, r_N4C5=1.3088, r_C5S1=1.7031,
                                 r_C3H=1.0784, r_C5H=1.0782, a_C5S1N2=92.74, a_S1N2C3=107.12,
                                 a_N4C5S1=112.37, a_N2C3H=119.54, a_S1C5H=123.90)


def _thiadiazole124_geometry(r_S1N2, r_N2C3, r_N4C5, r_C5S1, r_C3H, r_C5H,
                             a_C5S1N2, a_S1N2C3, a_N4C5S1, a_N2C3H, a_S1C5H):
    ring = _cs_ring5_start()
    S, N2, C3, N4, C5, H3, H5 = range(7)
    return _cs_planar(np.vstack([ring, 2.0 * ring[2], 2.0 * ring[4]]),
                      [((S, N2), r_S1N2), ((N2, C3), r_N2C3), ((N4, C5), r_N4C5), ((C5, S), r_C5S1),
                       ((C3, H3), r_C3H), ((C5, H5), r_C5H)],
                      [((C5, S, N2), a_C5S1N2), ((S, N2, C3), a_S1N2C3), ((N4, C5, S), a_N4C5S1),
                       ((N2, C3, H3), a_N2C3H), ((S, C5, H5), a_S1C5H)])


#: Isothiocyanic acid, Table 2 (planar, trans-bent like isocyanic acid): N, H, C, S.
CS_HNCS_PARAMS = dict(r_SC=1.5678, r_CN=1.2047, r_NH=1.0070, a_SCN=172.23, a_HNC=129.75)


def _hncs_geometry(r_SC, r_CN, r_NH, a_SCN, a_HNC):
    n = np.zeros(3)
    c = np.array([r_CN, 0.0, 0.0])
    t, b = np.radians(a_HNC), np.radians(180.0 - a_SCN)
    return np.array([n, r_NH * np.array([np.cos(t), np.sin(t), 0.0]), c,
                     c + r_SC * np.array([np.cos(b), -np.sin(b), 0.0])])


def _cs_reference(key, name, formula, elems, masses, geometry, table, params, sigma95_ma, bonds):
    values = ", ".join(f"{k} {v}" for k, v in params.items())
    return ReferenceMolecule(
        key=key, name=name, formula=formula, elems=elems, geometry=geometry,
        masses=np.array(masses), species=[],
        structure_source=_CS_SOURCE.format(t=table, values=values),
        structure_type="r_e",
        #: The paper's 95% half-width on C-S, as 1 sigma (upper bound).
        geometry_re_uncertainty_ma=sigma95_ma / _CS_T95,
        constants_source="none: calibration-only entry, nothing is fitted",
        bonds=bonds, angles={},
    )


THIIRANE = _cs_reference(
    "thiirane", "Thiirane", "C2H4S", ["S", "C", "C", "H", "H", "H", "H"],
    [M_S32, M_C12, M_C12, M_H, M_H, M_H, M_H],
    _thiirane_geometry(**CS_THIIRANE_PARAMS), 1, CS_THIIRANE_PARAMS, 0.1,
    {"S-C": [(0, 1), (0, 2)]})
THIOKETENE = _cs_reference(
    "thioketene", "Thioketene", "H2CCS", ["S", "C", "C", "H", "H"],
    [M_S32, M_C12, M_C12, M_H, M_H],
    _thioketene_geometry(**CS_THIOKETENE_PARAMS), 2, CS_THIOKETENE_PARAMS, 0.4,
    {"S-C": [(0, 1)]})
THIADIAZOLE_134 = _cs_reference(
    "thiadiazole_134", "1,3,4-Thiadiazole", "C2H2N2S", ["S", "C", "N", "N", "C", "H", "H"],
    [M_S32, M_C12, M_N14, M_N14, M_C12, M_H, M_H],
    _thiadiazole134_geometry(**CS_THIADIAZOLE_134_PARAMS), 1, CS_THIADIAZOLE_134_PARAMS, 0.2,
    {"S-C": [(0, 1), (0, 4)]})
THIADIAZOLE_123 = _cs_reference(
    "thiadiazole_123", "1,2,3-Thiadiazole", "C2H2N2S", ["S", "N", "N", "C", "C", "H", "H"],
    [M_S32, M_N14, M_N14, M_C12, M_C12, M_H, M_H],
    _thiadiazole123_geometry(**CS_THIADIAZOLE_123_PARAMS), 1, CS_THIADIAZOLE_123_PARAMS, 0.4,
    {"C-S": [(4, 0)]})
THIADIAZOLE_124 = _cs_reference(
    "thiadiazole_124", "1,2,4-Thiadiazole", "C2H2N2S", ["S", "N", "C", "N", "C", "H", "H"],
    [M_S32, M_N14, M_C12, M_N14, M_C12, M_H, M_H],
    _thiadiazole124_geometry(**CS_THIADIAZOLE_124_PARAMS), 1, CS_THIADIAZOLE_124_PARAMS, 0.6,
    {"C-S": [(4, 0)]})
ISOTHIOCYANIC_ACID = _cs_reference(
    "isothiocyanic_acid", "Isothiocyanic acid", "HNCS", ["N", "H", "C", "S"],
    [M_N14, M_H, M_C12, M_S32],
    _hncs_geometry(**CS_HNCS_PARAMS), 2, CS_HNCS_PARAMS, 0.7,
    {"C-S": [(2, 3)]})

#: The C-S references, in the paper's table order.
CALIBRATION_CS = [THIIRANE, THIOKETENE, THIADIAZOLE_134, THIADIAZOLE_123,
                  THIADIAZOLE_124, ISOTHIOCYANIC_ACID]

#: Calibration-only entries, in the order they were added.
CALIBRATION_ONLY = [METHYL_CHLORIDE, HYDROGEN_CYANIDE, HYDROGEN_PEROXIDE, *CALIBRATION_CS]
