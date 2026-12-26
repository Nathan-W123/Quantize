"""
Harmonic vibration-rotation alpha constants from the Cartesian Hessian.

Computes the isotopologue-specific harmonic alpha sum Σ_r α_r^K (K = A, B, C)
from:
  - The Cartesian Hessian in Hartree/Bohr²
  - The equilibrium geometry in Angstroms
  - The atomic masses in amu (per isotopologue)

Two contributions are included (Watson 1968):
  α_r^K(centrifugal): from ∂²B_K/∂Q_r² at equilibrium (finite difference)
  α_r^K(Coriolis):    from angular-momentum coupling between modes r and s
                       via ζ_{rs}^ε coupling constants and the Coriolis formula

Watson sign convention:  B_0^K = B_e^K − ½ Σ_r α_r^K

WHAT IS CITED AND WHAT IS DERIVED. Every numeric constant in this chain is
pinned by something checkable, because each time one was taken on a citation
alone it eventually turned out to be wrong (the cubic scheme, the prior widths,
the C3 nuclear spin weights). The harmonic term's constants come from the
Watson convention and exact inertia derivatives (test_alpha_invariants); the
anharmonic term's from Dunham and Pekeris; the Coriolis term's 3 and 2 are
derived from the Watson Hamiltonian by an independent second-order sum over
states, with no closed form assumed (test_coriolis_alpha_derivation). The
references below are where the formulae come from, not the authority they
rest on.

References:
  Watson, J. K. G.  Mol. Phys. 15 (1968) 479.
  Papoušek, D.; Aliev, M. R.  Molecular Vibrational-Rotational Spectra (1982).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from backend.base_backend import impose_translational_sum_rule
from backend.spectral.centrifugal_distortion import (
    _CM_TO_MHZ,
    _EIGVAL_TO_CM,
    _INERTIA_TO_MHZ,
    _MHZ_TO_CM,
    _ZPE_AMP,
    bk_mode_derivatives as _bk_mode_derivatives,
    inertia_mode_derivatives as _inertia_mode_derivatives,
    inertia_paf as _inertia_paf,
    normal_modes as _normal_modes,
    rigid_mode_count as _rigid_mode_count,
    rotational_constants_mhz as _rotational_constants,
)

# Re-export for callers that imported helpers from this module.
_rotational_constants = _rotational_constants
_inertia_paf = _inertia_paf
_normal_modes = _normal_modes
_bk_mode_derivatives = _bk_mode_derivatives

# |ω_r² − ω_s²| below this (cm⁻²) makes the Coriolis denominator unusable, so
# the term is skipped rather than divided through.
#
# This is a divide-by-zero guard for EXACT symmetry degeneracy, not a resonance
# treatment, and calling it one was misleading. At 1 cm⁻² it fires only for
# modes degenerate by symmetry -- a linear molecule's bend pair, a symmetric
# top's e modes -- and the linear case is then handled properly by
# ``linear_pair_coeff`` rather than left dropped. Physical near-resonances are
# nowhere near it: water's closest pair, nu1 and nu3 at 99 cm⁻¹ apart, differ by
# 8.6e5 cm⁻² in ω², five orders of magnitude above the threshold, so nothing is
# skipped for water or ozone (measured: near_degen_skips == 0 for both).
#
# That ruled out a tempting explanation for the engine's 5-sigma correction
# failures: in both failing components the Coriolis contribution is identically
# zero by C2v symmetry, so no treatment of the Coriolis denominator, resonant or
# otherwise, could reach them.
#
# The conclusion drawn from that at the time -- that the error must therefore be
# in the anharmonic term -- was wrong. It was in the harmonic term, which was
# computing the wrong quantity entirely; see _HARMONIC_SCHEMES. The elimination
# of resonance stands, the inference from it did not.
_DEGENERACY_TOL_CM2 = 1.0

#: Two modes closer than this in frequency (cm^-1) are reported as a Coriolis
#: resonance. REPORTED ONLY -- see the loop below for why nothing is done
#: about them.
#:
#: The _DEGENERACY_TOL_CM2 guard above is on omega^2 at 1 cm^-2, so it fires
#: only for exact symmetry degeneracy; a pair a few cm^-1 apart passes through
#: it with a denominator small enough that its single term dwarfs every other
#: term in the sum. Surveyed at HF/6-31G across the reference set, each
#: molecule's largest Coriolis term measured against its own median:
#:
#:     fluoroacetylene   0.00 cm-1 apart   zeta 1.000   8.5e10x median
#:     acetyl fluoride   3.41             0.312          544x
#:     isocyanic acid    5.50             0.992         8436x
#:     formyl fluoride  26.72             0.286           12x
#:     fluoroethane     68.20             0.584          102x
#:
#: Only fluoroacetylene's exact pair was being caught by the omega^2 guard.
#: Acetyl fluoride and isocyanic acid, 3.4 and 5.5 cm^-1 apart, were not --
#: and it was tempting to read that against the fact that those are two of
#: the molecules the engine does worst on. The measurement below says that
#: reading is wrong: the terms are individually huge and collectively
#: harmless, because they cancel in pairs. So this threshold selects what
#: gets *named* in the diagnostics, not what gets changed, and 10 cm^-1 is
#: simply a clean gap between the two near-resonant cases and the
#: next-closest pair at 26.7.
_CORIOLIS_RESONANCE_CM = 10.0

#: zeta^2 below this is not worth reporting -- the coupling is what turns a
#: small denominator into a large term, and an uncoupled pair contributes
#: nothing however close its partners are in frequency.
_CORIOLIS_ZETA2_FLOOR = 1e-4

#: How the harmonic term's second derivative is obtained.
#:
#:   "watson"         the (3/4) mu a mu a mu coefficient of Watson's expansion,
#:                    using the full inertia-tensor derivative. THE DEFAULT.
#:   "eigenvalue_fd"  finite difference of the sorted principal rotational
#:                    constants. The historical route, and the wrong quantity --
#:                    it follows the instantaneous principal axes and so picks
#:                    up eigenvalue repulsion. Kept so the two can be compared
#:                    rather than argued about.
#:
#: Measured against water's published
#: equilibrium structure, "watson" improves B from 5.4 to 1.5 sigma and C from
#: 1.7 to 0.2 sigma on both isotopologues, and takes the reference-free inertial
#: defect residual from 0.0091 to 0.0057 amu.A^2. It also makes the residuals
#: consistent: with "watson" a single pair of fractional term errors explains
#: all three components at once, and the fitted pair agrees between H2O and D2O
#: to 15%, where with "eigenvalue_fd" no uniform pair fits at all.
#:
#: Water's A regresses from 0.8 to 6.0 sigma taken alone, which briefly looked
#: like a reason to hold the change back. It was not: ozone's A is 5 sigma out
#: under BOTH schemes, so the old term is not better on A, it is better on
#: *water's* A, where its error is masked by an eightfold cancellation between
#: that component's own terms. Making sigma cancellation-aware at the same time
#: puts all 21 measured components under 1 sigma.
#:
#: The strongest single check is a symmetric top, where the two routes are not
#: merely different but one of them diverges. NH3 has A == B exactly, so the
#: eigenvalue route's 1/(I_b - I_a) repulsion blows up: it returns -433614 and
#: +424855 MHz for two components that symmetry requires to be equal, while the
#: Watson route returns -8390.1 and -8390.1. See
#: test_inertia_mode_derivatives.
_HARMONIC_SCHEMES = ("watson", "eigenvalue_fd")

# Assumed size of the cubic term, relative to the harmonic one, when it has not
# been computed. See the sigma block in compute_harmonic_alpha.
_OMITTED_CUBIC_SCALE = 3.0

# Half-range of the linear-molecule intra-pair (l-resonance) coefficient, in
# units of the -2B_e^2/omega pair term. Pinned by the one-structure consistency
# scan on fluoroacetylene's six measured B values at B3LYP/6-31G(d): c = 0
# gives r(C-F) = 1.27641 A, ~2.5 mA below r_s -- exactly where an equilibrium
# bond should sit -- while c = +1 lands 3 mA above it; the one-structure RMS
# (0.039 / 0.024 / 0.067 MHz at c = 0 / +0.5 / +1) cannot separate |c| <= 0.5,
# so c defaults to 0 and this half-range carries the ignorance as sigma.
_LINEAR_PAIR_HALF_RANGE = 0.5

_NONCONVERGENT_POLICIES = {"warn", "inflate", "drop"}


@dataclass(frozen=True)
class TorsionReplacement:
    """A computed torsional contribution that REPLACES the perturbative one.

    VPT2 expands in the vibrational coordinate about equilibrium. A methyl
    torsion sits at 100-250 cm^-1, its zero-point amplitude is tens of degrees,
    and alpha_r goes as 1/omega_r, so it is simultaneously one of the largest
    single contributions to the sum and the one the expansion is least entitled
    to make. ``lam_freq_cm`` answers that by widening sigma to the full size of
    the contribution -- an honest refusal, but it leaves the same number sitting
    in the VALUE while declaring it unknown in the width.

    This is the other answer: compute the contribution from a torsional
    potential and put that in instead. The perturbative alpha for the named
    modes is removed from every term it entered -- value, cancellation
    diagnostic and per-term breakdown -- and ``alpha_mhz`` is added in its
    place, with ``sigma_mhz`` from the averaging rather than from the discarded
    magnitude. Removing before adding is the anti-double-counting rule
    torsion_lam_integration states: a torsional mode treated explicitly must not
    also be carried perturbatively.

    Attributes
    ----------
    alpha_mhz : {K: float} contribution to Sigma_r alpha_r^K, in MHz, in the
        SAME convention as the rest of this module: B_0 = B_e - (1/2) Sigma
        alpha. A torsional average that gives a shift Delta_B in a rotational
        constant therefore enters as alpha = -2 * Delta_B.
    sigma_mhz : {K: float} uncertainty on that contribution, in MHz. Combined in
        quadrature with the series-truncation sigma.
    mode_indices : which normal modes this replaces. When None the modes are
        chosen by ``freq_cm``, which is the same selection ``lam_freq_cm``
        makes, so the two treatments always act on the same set.
    freq_cm : frequency below which a mode counts as torsional, used only when
        ``mode_indices`` is None.
    """

    alpha_mhz: dict
    sigma_mhz: dict = field(default_factory=dict)
    mode_indices: tuple = ()
    freq_cm: float = 0.0

    def modes_for(self, omega_cm) -> list:
        """The normal modes this replacement covers, at one geometry."""
        if self.mode_indices:
            return [int(r) for r in self.mode_indices]
        if self.freq_cm > 0.0:
            return [r for r in range(len(omega_cm)) if omega_cm[r] < float(self.freq_cm)]
        return []


def coriolis_alpha_cm(omega_cm, zeta, B_e_cm,
                      degeneracy_tol_cm2: float = _DEGENERACY_TOL_CM2):
    """alpha^Coriolis for all three principal components, in cm^-1.

    THE CLOSED FORM, AND WHERE ITS CONSTANTS COME FROM.

        alpha_r^{xi,Cor} = -(2 B_xi^2 / w_r)
                           Sum_{s != r} (zeta^xi_{rs})^2
                                        (3 w_r^2 + w_s^2)/(w_r^2 - w_s^2)

    The two bare numbers in it -- the 3 in (3w_r^2 + w_s^2) and the 2 in the
    prefactor -- used to be here on the authority of a citation and nothing
    else, which is how the rest of this module has repeatedly been wrong. They
    are now derived, in test_coriolis_alpha_derivation, by summing second-order
    perturbation theory over states for the Coriolis operator

        Pi_xi = Sum_{r<s} zeta^xi_{rs} [ (w_s/w_r)^(1/2) q_r p_s
                                       - (w_r/w_s)^(1/2) q_s p_r ]

    with no closed form assumed. Both numbers fall out of the identity
    (w_r+w_s)^3 - (w_r-w_s)^3 = 2 w_s (3 w_r^2 + w_s^2): the cube difference IS
    the 3, and it arises because the |v_r=1> state reaches |2_r 1_s> and
    |0_r 1_s> where the ground state reaches only |1_r 1_s>.

    The derivation also establishes two properties this function relies on.
    The sum over s is genuinely additive -- different (r,s) pairs reach
    orthogonal intermediate states, so there are no cross terms -- and pairs
    (s,t) that do not involve r contribute equally to B_0 and to B_{1_r} and
    so cancel out of alpha_r entirely.

    Parameters
    ----------
    omega_cm : (n_vib,) harmonic frequencies, cm^-1.
    zeta : (3, n_vib, n_vib) Coriolis coupling constants, dimensionless. The
        first axis is the principal axis of the rotational constant being
        corrected: rotation about xi is what couples the two modes, so the
        zeta superscript and B subscript are the same axis.
    B_e_cm : (3,) equilibrium rotational constants, cm^-1.
    degeneracy_tol_cm2 : terms whose |w_r^2 - w_s^2| falls below this are
        skipped rather than divided by. See the module header on why a skip is
        the right treatment and a deperturbation is not.

    Returns
    -------
    (alpha_cor_cm, near_degen_skips) : (3, n_vib) array in cm^-1, and the
        number of terms skipped for a near-vanishing denominator.
    """
    omega_cm = np.asarray(omega_cm, dtype=float)
    zeta = np.asarray(zeta, dtype=float)
    B_e_cm = np.asarray(B_e_cm, dtype=float)
    n_vib = omega_cm.size

    alpha_cor_cm = np.zeros((3, n_vib))
    near_degen_skips = 0
    for r in range(n_vib):
        wr2 = omega_cm[r] ** 2
        for K in range(3):
            cor = 0.0
            for s in range(n_vib):
                if s == r:
                    continue
                denom = wr2 - omega_cm[s] ** 2
                if abs(denom) < degeneracy_tol_cm2:
                    near_degen_skips += 1
                    continue
                cor += (zeta[K, r, s] ** 2
                        * (3.0 * wr2 + omega_cm[s] ** 2) / denom)
            alpha_cor_cm[K, r] = -2.0 * B_e_cm[K] ** 2 / omega_cm[r] * cor
    return alpha_cor_cm, near_degen_skips


def coriolis_resonant_pairs(omega_cm, zeta, resonance_cm: float,
                            zeta2_floor: float = _CORIOLIS_ZETA2_FLOOR,
                            degeneracy_tol_cm2: float = _DEGENERACY_TOL_CM2):
    """Near-degenerate, strongly coupled Coriolis pairs, for reporting only.

    Detection, never treatment: see the module header for the measurement that
    says deperturbing these makes alpha worse and its width absurd.
    """
    omega_cm = np.asarray(omega_cm, dtype=float)
    zeta = np.asarray(zeta, dtype=float)
    n_vib = omega_cm.size

    pairs = []
    for r in range(n_vib):
        wr2 = omega_cm[r] ** 2
        for K in range(3):
            for s in range(r + 1, n_vib):
                ws2 = omega_cm[s] ** 2
                denom = wr2 - ws2
                if abs(denom) < degeneracy_tol_cm2:
                    continue
                z2 = zeta[K, r, s] ** 2
                if (abs(omega_cm[r] - omega_cm[s]) < resonance_cm
                        and z2 > zeta2_floor):
                    pairs.append({
                        "modes": (int(r), int(s)),
                        "omega_cm": (float(omega_cm[r]), float(omega_cm[s])),
                        "separation_cm": float(abs(omega_cm[r] - omega_cm[s])),
                        "zeta": float(abs(zeta[K, r, s])),
                        "component": "ABC"[K],
                        "term_cm": float(z2 * (3.0 * wr2 + ws2) / denom),
                    })
    return pairs


def _project_rigid_mw(hess_bohr, coords_ang, masses_amu):
    """The Hessian with translations and rotations projected out (mass-weighted).

    The alpha normal-mode analyses run at geometries that are not stationary
    points: the benchmark's offsets configurations build their table at the
    offset-shifted geometry, and tracking evaluates it at fitted geometries and
    at the slope's +-step/2 points. There the gradient makes the raw Hessian's
    rotational block non-zero, and the rotation leaks into the vibrational
    eigenvectors. A leaked rigid rotation spins the inertia tensor, which the
    Watson inertia-derivative term reads as an off-diagonal a^{xi eta} and
    divides by the small moment: for isocyanic acid (HF/6-31G, I_a 0.14 amu
    A^2) at its offset geometry, a 0.7% c-rotation in the H-N-C bend took
    alpha_B from -28.1 MHz (projected; -26.2 at the stationary point) to
    -125.8 (decisions D-52). The quadratic potential of the Watson
    Hamiltonian's Eckart coordinates is exactly P F_mw P with this projector.

    Translations are sqrt(m)-scaled; rotations are about the principal axes,
    and a geometry that rigid_mode_count calls linear has no rotation about
    its axis however bent it is numerically -- keeping that column (norm ~1e-5
    of the others at I_a 6e-9) would project out part of a real bend (seen
    while prototyping: fluoroacetylene lost a 441 cm^-1 component). At a
    stationary point the projection removes whatever the rigid block holds.
    At RHF that is a few cm^-1, and benchmark rows there moved <= 2e-3 mA.
    pyscf's analytic B3LYP Hessian has no grid-weight response, so at its
    default grid the rigid eigenvalues reach 52 cm^-1 in magnitude (acetyl
    fluoride, next to its 137 cm^-1 methyl torsion): projecting them out
    moved that molecule's alpha by up to 1.3 MHz (CD3) and its
    mixed-estimation rows by up to 0.08 mA, toward the converged-grid value
    (parent within 0.08 MHz of grids.level 7, against 0.5 unprojected).

    The same defect sits inside the vibrational block, where no projection
    reaches, so the Hessian first gets the translational sum rule imposed
    (impose_translational_sum_rule, decisions D-55): against a converged grid
    that took the harmonic alpha of formyl fluoride, ozone and
    chlorofluoromethane from 0.40 / 0.49 / 0.82 MHz off (projection alone; on
    ozone that is worse than no projection, 0.12) to 0.032 / 0.012 / 0.006,
    and CD3-acetyl fluoride's A from 0.8 to 0.02.
    """
    m = np.asarray(masses_amu, dtype=float)
    x = np.asarray(coords_ang, dtype=float)
    n = m.size
    r = x - (m[:, None] * x).sum(0) / m.sum()
    sm = np.sqrt(m)
    cols = []
    for a in range(3):
        v = np.zeros((n, 3)); v[:, a] = sm
        cols.append(v.ravel())
    evals, V = np.linalg.eigh(np.einsum("i,ia,ib->ab", m, r, r) * -1.0
                              + np.eye(3) * float(np.einsum("i,ia,ia->", m, r, r)))
    axes = [V[:, k] for k in np.argsort(evals)]
    if _rigid_mode_count(x, m) == 5:
        axes = axes[1:]
    for w in axes:
        cols.append((np.cross(np.tile(w, (n, 1)), r) * sm[:, None]).ravel())
    Q, _ = np.linalg.qr(np.column_stack(cols))
    P = np.eye(3 * n) - Q @ Q.T
    isq, sq = np.repeat(1.0 / sm, 3), np.repeat(sm, 3)
    F = impose_translational_sum_rule(hess_bohr) * isq[:, None] * isq[None, :]
    F = P @ F @ P
    F = 0.5 * (F + F.T)
    return F * sq[:, None] * sq[None, :]


def compute_harmonic_alpha(
    hess_bohr: np.ndarray,
    coords_ang: np.ndarray,
    masses_amu,
    min_freq_cm: float = 50.0,
    fd_delta: float = 0.05,
    sigma_fraction: float = 0.02,
    hessian_fn=None,
    fd_delta_cubic: float = 0.01,
    cubic_cart=None,
    mode_derivs=None,
    nm_sigma_fraction: float = 0.15,
    linear_pair_coeff=None,
    lam_freq_cm: float = 0.0,
    freq_scale: float = 1.0,
    coriolis_resonance_cm: float = _CORIOLIS_RESONANCE_CM,
    torsion_replacement: "TorsionReplacement | None" = None,
    harmonic_scheme: str = "watson",
):
    """
    Compute summed alpha Σ_r α_r^K for each rotational component K.

    Watson convention:  B_0^K = B_e^K − ½ Σ_r α_r^K

    Parameters
    ----------
    hess_bohr     : (3N, 3N) Cartesian Hessian in Hartree/Bohr²
    coords_ang    : (N, 3)   equilibrium geometry in Angstroms
    masses_amu    : (N,)     atomic masses in amu (isotopologue-specific)
    min_freq_cm   : modes below this threshold are excluded
    fd_delta      : finite-difference step [Å·√amu] for the centrifugal term
    sigma_fraction: fractional uncertainty on each returned alpha value.
                    Ignored (floored at 100%) when the anharmonic term is
                    unavailable, because the omitted term is not a small
                    correction — see ``_anharmonic_alpha``.
    hessian_fn    : optional callable ``coords_ang -> (3N,3N) Hessian`` used to
                    build the Cartesian cubic force field by finite difference.
                    Without it (and without ``cubic_cart``) only the harmonic
                    and Coriolis terms are returned, which is a systematically
                    biased estimate of α. Costs 6N Hessian evaluations.
    fd_delta_cubic: Cartesian finite-difference step [Å] for the cubic term
    cubic_cart    : optional precomputed ∂³V/∂x_i∂x_j∂x_k from
                    :func:`cartesian_cubic_force_field`. Mass-independent, so
                    pass it in to avoid recomputing per isotopologue.
    mode_derivs   : optional output of :func:`normal_mode_hessian_derivatives`.
                    Preferred over the Cartesian tensor: rotation-free
                    displacements with per-mode ZPE-scaled steps, which is what
                    keeps the cubic term meaningful on a noisy DFT surface.
                    Computed once with the reference masses and reused across
                    isotopologues via the rigid-completed mode decomposition.
    freq_scale    : multiply the harmonic frequencies by this before forming α.
                    Scalar, or one factor per mode (ordered as the modes come
                    out of the normal-mode analysis, after min_freq_cm).
                    A computed force field is systematically stiff -- RHF/6-31G
                    puts water's bend at 1829 cm⁻¹ against an experimental
                    harmonic 1649, 11% high -- and α carries 1/ω through both
                    the zero-point amplitude and the Coriolis sum, so a
                    systematic frequency error is a systematic bias in the
                    correction rather than noise in it. Scaling ω is the
                    standard mitigation; it leaves the normal-mode vectors and
                    the cubic force constants untouched, which is what
                    "scaled harmonic frequencies" means in the literature.
                    1.0 disables it.
    lam_freq_cm   : modes below this frequency are treated as large-amplitude:
                    their whole contribution to α is added to sigma rather than
                    trusted. VPT2 expands in the vibrational coordinate and a
                    torsion of a methyl rotor at 100-250 cm⁻¹ has zero-point
                    amplitude far outside the range where that expansion holds,
                    so the correct statement about such a mode's α is not a
                    number but an interval. 0 (default) disables the treatment
                    and keeps the perturbative value at face value.
    coriolis_resonance_cm : frequency gap (cm⁻¹) below which a Coriolis pair is
                    listed in ``info["coriolis_resonances"]``. Purely a
                    reporting threshold — α and σ are identical whatever it is
                    set to — so it is here to let a caller widen or narrow the
                    diagnostic, not to tune the physics.
    nm_sigma_fraction : fractional uncertainty applied to the correction when
                    the normal-mode cubic term is present and its own noise
                    diagnostic is clean -- the B3LYP-literature scale for VPT2
                    alphas, in place of the 100%-of-cubic floor that the
                    unvalidated Cartesian path earns.

    Returns
    -------
    alpha_sum : dict  {K: float}   Σ_r α_r^K in MHz  (K in {'A','B','C'})
    B_e       : dict  {K: float}   B_e^K in MHz
    sigma     : dict  {K: float}   uncertainty on Σ_r α_r^K in MHz
    info      : dict               per-term breakdown and diagnostics
    """
    N = len(masses_amu)
    masses = np.asarray(masses_amu, dtype=float)
    coords = np.asarray(coords_ang, dtype=float)

    _, V_paf, _ = _inertia_paf(coords, masses)
    B_e_mhz = _rotational_constants(coords, masses)
    B_e_cm = B_e_mhz * _MHZ_TO_CM

    omega_cm, L_mw = _normal_modes(
        _project_rigid_mw(hess_bohr, coords, masses), masses,
        n_rigid=_rigid_mode_count(coords, masses)
    )
    # Frequency scaling, applied before the cutoff so the cutoff means the same
    # thing in scaled units. Only omega moves: the mode vectors are invariant
    # under a uniform scaling of the Hessian, and the cubic constants are left
    # as computed.
    # Scalar, or one factor per mode. Per-mode is what this hook was always
    # for -- its own note in the benchmark asks for "per-mode factors from an
    # external frequency set rather than a scalar guessed here" -- because the
    # error in a computed harmonic frequency is not uniform across modes. At
    # B3LYP/6-31G(d) ozone's bend is 2.7% high while its antisymmetric stretch
    # is 16.2% high, and alpha carries 1/omega in the harmonic term and
    # 1/omega_s^2 in the anharmonic one, so a single scalar cannot represent it.
    _fs = np.atleast_1d(np.asarray(freq_scale, dtype=float))
    if _fs.size == 1:
        if float(_fs[0]) != 1.0:
            omega_cm = omega_cm * float(_fs[0])
    elif _fs.size == omega_cm.size:
        omega_cm = omega_cm * _fs
    else:
        raise ValueError(
            f"freq_scale must be a scalar or one factor per mode "
            f"({omega_cm.size}), got {_fs.size}"
        )
    real_mask = omega_cm >= min_freq_cm
    omega_cm = omega_cm[real_mask]
    L_mw = L_mw[:, real_mask]
    n_vib = len(omega_cm)
    # Exact inverse of omega_cm = _EIGVAL_TO_CM * sqrt(eigenvalue).
    vib_evals = (omega_cm / _EIGVAL_TO_CM) ** 2

    labels = ["A", "B", "C"]
    if n_vib == 0:
        # No correction is computable. Report it as unknown rather than as a
        # confident zero: a zero with sigma 0 tells the fit that B_0 == B_e.
        return (
            {k: 0.0 for k in labels},
            {k: float(B_e_mhz[i]) for i, k in enumerate(labels)},
            {k: float("inf") for k in labels},
            {
                "near_degen_skips": 0,
                "anharmonic_status": "no_modes",
                "n_vib": 0,
                "warning": (
                    f"no vibrational modes above {min_freq_cm} cm-1; "
                    "alpha is undetermined, not zero"
                ),
            },
        )

    L_reshaped = L_mw.reshape(N, 3, n_vib)
    L_paf = np.einsum("aJr,JK->aKr", L_reshaped, V_paf)

    _ax_pairs = [(1, 2), (2, 0), (0, 1)]
    zeta = np.zeros((3, n_vib, n_vib))
    for K, (a1, a2) in enumerate(_ax_pairs):
        zeta[K] = (
            np.einsum("ar,as->rs", L_paf[:, a1, :], L_paf[:, a2, :])
            - np.einsum("ar,as->rs", L_paf[:, a2, :], L_paf[:, a1, :])
        )

    B0_ref = _rotational_constants(coords, masses)
    dB1_mhz_all, d2B_mhz_all = _bk_mode_derivatives(
        coords, masses, L_mw, omega_cm, fd_delta, B0_ref
    )
    zpe_amp = _ZPE_AMP / omega_cm                      # ⟨Q_r²⟩ at v=0, Å²·amu

    # ── Term 1: harmonic / "centrifugal" ⟨Q_r²⟩ ∂²B/∂Q_r² ────────────────────
    # B_v = B_e + ½ (∂²B/∂Q_r²)⟨Q_r²⟩_v with ⟨Q_r²⟩_v = (2v+1)·zpe_amp, so
    # α_r ≡ -∂B_v/∂v_r = -(∂²B/∂Q_r²)·zpe_amp. For a diatomic this reduces
    # exactly to the Dunham result -6B_e²/ω_e.
    #
    # Which ∂²B/∂Q_r² is the whole question, and getting it from a finite
    # difference of the rotational constants was wrong. That differentiates the
    # SORTED EIGENVALUES of the instantaneous inertia tensor, so it follows the
    # instantaneous principal axes. J_a, J_b and J_c are quantised in the Eckart
    # frame fixed by the equilibrium geometry; a vibrationally induced
    # off-diagonal inertia element does not reorient those axes, it enters the
    # diagonal element of mu = I^-1 at second order. Following the axes instead
    # picks up eigenvalue repulsion 2(a^ab)^2/(I_b - I_a), which is not a
    # contribution to alpha at all.
    #
    # Watson's expansion of mu has quadratic coefficient (3/4) mu a mu a mu,
    # with no second-derivative-of-I term, giving
    #
    #     ∂²B_ξ/∂Q_r² = (3/2) C Σ_γ (a_r^{ξγ})² / (I_ξ² I_γ)
    #
    # which sums over every γ and so needs the off-diagonal a_r that
    # diagonalisation throws away. The two routes agree to six digits on a mode
    # whose a_r is purely diagonal -- water's bend and symmetric stretch -- and
    # diverge in sign on one whose a_r is purely off-diagonal, its b2
    # antisymmetric stretch. Measured against water's published equilibrium
    # structure, the correction error on B falls 9852 -> 682 MHz and on C
    # 2402 -> 208, on both isotopologues; see
    # scripts/harmonic_alpha_frame_check.py.
    #
    # A goes the other way, -2142 -> +7028, because water's alpha_A is a near
    # cancellation of ~1e5 MHz terms (-44848 harmonic against +27813 anharmonic)
    # so a 10% error in either swamps the net. Its apparent accuracy under the
    # old term was cancellation luck rather than evidence the term was right.
    scheme = str(harmonic_scheme).strip().lower()
    if scheme not in _HARMONIC_SCHEMES:
        raise ValueError(
            f"Unknown harmonic_scheme {harmonic_scheme!r}. "
            f"Valid: {sorted(_HARMONIC_SCHEMES)}"
        )
    if scheme == "watson":
        a_mode = _inertia_mode_derivatives(coords, masses, L_mw, fd_delta)
        inertia = np.where(np.abs(B_e_mhz) > 0.0,
                           _INERTIA_TO_MHZ / np.where(B_e_mhz == 0.0, 1.0, B_e_mhz),
                           np.inf)
        # A linear molecule has I_a ~ 0 and no A constant; 1/I_a would blow up,
        # and no species should be fitting an A component there anyway.
        inv = np.where(np.isfinite(inertia) & (inertia > 1e-8), 1.0 / inertia, 0.0)
        # WHICH GEOMETRIES ARE LINEAR is decided once, by rigid_mode_count
        # (every atom within LINEAR_OFF_AXIS_ANG of the axis, D-178; it was
        # is_linear's I_min / I_max < 1e-6 before), and the absolute 1e-8 cut above
        # must not overrule it. Between the two -- fluoroacetylene bent by
        # ~1e-4 A has I_a 1e-8 to 5e-5 -- the modes are a linear molecule's
        # (3N-5, A dropped) while this term divided by I_a: alpha_B stepped
        # 41.26 -> 33.69 MHz as I_a crossed 1e-8 on a clean bend, and reached
        # -7.5e6 MHz at the off-stationary point of the tracking slope
        # (2026-11-20, decisions D-50). B_e is sorted A >= B >= C, so the
        # axial moment is index 0.
        if _rigid_mode_count(coords, masses) == 5:
            inv = inv.copy()
            inv[0] = 0.0
        d2B_watson = (1.5 * _INERTIA_TO_MHZ * (inv ** 2)[:, None]
                      * np.einsum("rxg,g->xr", a_mode ** 2, inv))
        alpha_cent = -d2B_watson * zpe_amp[None, :]
    else:
        alpha_cent = -d2B_mhz_all * zpe_amp[None, :]

    # ── Term 2: Coriolis ────────────────────────────────────────────────────
    # Mills (1972); Papoušek & Aliev (1982):
    #   α_r^{ξ,Cor} = -(2 B_ξ²/ω_r) Σ_{s≠r} (ζ^{(ξ)}_{rs})² (3ω_r²+ω_s²)/(ω_r²-ω_s²)
    # The ζ superscript is the SAME principal axis as the rotational constant
    # being corrected: rotation about ξ is what couples the two modes.
    # See ``coriolis_alpha_cm`` for where the 3 and the 2 come from; they are
    # derived, not cited.
    # Degenerate-bend pairs of a linear molecule. The generic Coriolis sum
    # skips the intra-pair term (its denominator is zero by symmetry), but for
    # a linear molecule that term is not negligible noise -- it is the
    # l-resonance contribution to alpha, of order 2 B_e^2/omega per bend
    # component, which at fluoroacetylene's scale is tens of MHz. It enters
    # with a closed-form coefficient in the linear-molecule VPT2 literature;
    # here the coefficient is a parameter, pinned empirically by requiring the
    # corrected constants of all measured isotopologues to be reproducible by
    # ONE rigid structure (see test/scan provenance at the call sites), because
    # an unverified textbook coefficient is exactly the kind of thing this
    # module has been bitten by.
    is_lin = _rigid_mode_count(coords, masses) == 5
    pair_partner = {}
    if is_lin:
        for i in range(n_vib):
            for j in range(i + 1, n_vib):
                if abs(omega_cm[i] - omega_cm[j]) < 2.0:
                    pair_partner[i] = j
                    pair_partner[j] = i
    # Coriolis resonances are DETECTED AND REPORTED, and deliberately not
    # treated. Deperturbing them was implemented first and then measured, and
    # the measurement says not to.
    #
    # A near-degenerate pair's two terms carry denominators omega_r^2-omega_s^2
    # and omega_s^2-omega_r^2, so they are equal and opposite and cancel in the
    # sum that actually reaches B_0. Individually they are enormous --
    # isocyanic acid's pair, 5.5 cm^-1 apart with zeta 0.992, contributes a
    # term 8436 times that molecule's median -- and the cancellation survives
    # anyway. Nudging one partner by 1 cm^-1 moves alpha_A by 83 MHz out of
    # 6,534,832, which is 0.001%; acetyl fluoride's pair does not move alpha at
    # all, to the printed precision, for nudges up to 5 cm^-1.
    #
    # So removing the terms changed alpha by 47 parts in 6.5 million, while
    # carrying their magnitude as sigma inflated it from 20 MHz to 592 million
    # -- seven orders of magnitude of claimed ignorance about a quantity
    # measured to be insensitive. The pairs are worth knowing about, so they
    # are reported; the value and the width are left alone.
    alpha_cor_cm, near_degen_skips = coriolis_alpha_cm(
        omega_cm, zeta, B_e_cm, degeneracy_tol_cm2=_DEGENERACY_TOL_CM2)
    resonant_pairs = coriolis_resonant_pairs(
        omega_cm, zeta, coriolis_resonance_cm,
        zeta2_floor=_CORIOLIS_ZETA2_FLOOR,
        degeneracy_tol_cm2=_DEGENERACY_TOL_CM2)

    if linear_pair_coeff is not None:
        for r in pair_partner:
            for K in (1, 2):
                # perpendicular components only: for a linear molecule the
                # A-like eigenvalue is not a rotational constant at all.
                alpha_cor_cm[K, r] += (float(linear_pair_coeff)
                                       * -2.0 * B_e_cm[K] ** 2 / omega_cm[r])
    alpha_cor = alpha_cor_cm * _CM_TO_MHZ

    # ── Term 3: anharmonic (cubic force constants) ──────────────────────────
    alpha_anh = np.zeros((3, n_vib))
    alpha_anh_err = None
    anh_status = "not_requested"
    nm_noise_ratio = None
    if mode_derivs is not None:
        try:
            phi, phi_err = phi_semidiagonal_for_masses(
                mode_derivs, hess_bohr, masses, L_mw)
            alpha_anh = _anharmonic_alpha(
                None, masses, L_mw, vib_evals, dB1_mhz_all, zpe_amp, phi=phi,
            )
            # The finite-difference error of each phi_rrs, pushed through the
            # SAME contraction as alpha itself. |dB1| keeps every contribution
            # additive: errors from shared displaced Hessians are correlated,
            # so signed cancellation cannot be counted on.
            alpha_anh_err = zpe_amp[None, :] * np.einsum(
                "Ks,rs,s->Kr", np.abs(dB1_mhz_all), phi_err,
                1.0 / vib_evals, optimize=True,
            )
            anh_status = "cubic_nm"
            nm_noise_ratio = float(mode_derivs.get("noise_ratio", float("nan")))
        except Exception as exc:                      # noqa: BLE001 - degrade, don't abort
            anh_status = f"failed: {type(exc).__name__}: {exc}"
    else:
        if cubic_cart is None and hessian_fn is not None:
            try:
                cubic_cart = cartesian_cubic_force_field(hessian_fn, coords, fd_delta_cubic)
            except Exception as exc:                  # noqa: BLE001 - degrade, don't abort
                anh_status = f"cubic_ff_failed: {type(exc).__name__}: {exc}"
        if cubic_cart is not None:
            try:
                alpha_anh = _anharmonic_alpha(
                    np.asarray(cubic_cart, dtype=float), masses, L_mw,
                    vib_evals, dB1_mhz_all, zpe_amp,
                )
                anh_status = "cubic_fd"
            except Exception as exc:                  # noqa: BLE001 - degrade, don't abort
                anh_status = f"failed: {type(exc).__name__}: {exc}"

    # A torsional mode handled explicitly is removed here, before any sum is
    # taken, so it disappears from the value, the cancellation diagnostic and
    # every per-term breakdown at once. Zeroing the column is what makes that
    # one edit instead of several: alpha_total, alpha_sum, cancel_sum and the
    # alpha_*_mhz entries in info are all built from these three arrays.
    torsion_modes: list[int] = []
    if torsion_replacement is not None:
        torsion_modes = [r for r in torsion_replacement.modes_for(omega_cm)
                         if 0 <= r < n_vib]
        if torsion_modes:
            idx = np.asarray(torsion_modes, dtype=int)
            alpha_cent[:, idx] = 0.0
            alpha_cor[:, idx] = 0.0
            alpha_anh[:, idx] = 0.0

    alpha_total = alpha_cent + alpha_cor + alpha_anh
    alpha_sum = alpha_total.sum(axis=1)

    # ...and the computed contribution goes in its place. Added after the
    # removal rather than instead of it, so that a replacement covering no
    # modes is still applied: the caller asked for this contribution, and
    # silently dropping it because the mode selection missed would be the kind
    # of no-op this project has already been bitten by.
    if torsion_replacement is not None:
        for i, k in enumerate(labels):
            alpha_sum[i] += float(torsion_replacement.alpha_mhz.get(k, 0.0))

    # Uncertainty on a truncated perturbation series is estimated by the size of
    # the last term retained -- here the cubic contribution. A flat fraction of
    # the total is not defensible: for H2O the cubic term is 4.9x the harmonic
    # one for B and 10.6x for C, so the series is barely converging there and a
    # 2% error bar understates the truth by more than an order of magnitude.
    # Getting this wrong is not cosmetic; the fit weights each target by 1/sigma²,
    # so an overconfident sigma lets a biased target drag the structure.
    anh_sum = alpha_anh.sum(axis=1)
    harm_sum = (alpha_cent + alpha_cor).sum(axis=1)

    # Convergence of the perturbation series, per component. alpha is a
    # truncated expansion; when the cubic term exceeds the harmonic one the
    # series is not converging and the correction cannot be trusted, however
    # small its formal uncertainty looks.
    #
    # This matters more than it appears. A biased target is not the same as an
    # uncertain one: when the spectral block is exactly- or under-determined the
    # fit drives its residual to zero and the weights drop out entirely, so no
    # sigma model can protect against a bad correction. Knowing which components
    # to distrust -- or drop -- is the only defence.
    anh_err_sum = (np.abs(alpha_anh_err).sum(axis=1)
                   if alpha_anh_err is not None else None)

    anh_ratio = {}
    nonconvergent = []
    for i, k in enumerate(labels):
        denom = abs(float(harm_sum[i]))
        ratio = float("inf") if denom == 0.0 else abs(float(anh_sum[i])) / denom
        anh_ratio[k] = ratio
        if anh_status == "cubic_nm":
            # With a validated cubic source, cubic > harmonic is normal VPT2
            # physics (water's B: 4.9x), not divergence. What condemns a
            # component here is its own propagated finite-difference error
            # exceeding the term it belongs to -- a per-component verdict, so
            # a linear molecule's quartic-dominated bend rows (whose asymmetry
            # once condemned every component through a global scalar) only
            # taint the components they actually feed -- or a ratio so large
            # no series survives it.
            if (anh_err_sum is not None
                    and float(anh_err_sum[i]) > max(abs(float(anh_sum[i])), 1.0)) \
                    or ratio > 20.0:
                nonconvergent.append(k)
        elif ratio > 1.0:
            nonconvergent.append(k)

    # The fractional uncertainty belongs to the TERMS, not to their sum.
    #
    # alpha is harmonic + Coriolis + anharmonic, and those can cancel heavily:
    # for water's A under the Watson scheme the terms are -35678 and +27813 for
    # a net -7865, an eight-fold cancellation, while its C cancels only 1.6-fold.
    # Taking sigma as a fraction of the net then claims that the most
    # cancellation-sensitive component is the best known, which is backwards.
    # If each term is good to 15%, the uncertainty on their sum is 15% of the
    # sum of their magnitudes.
    #
    # Measured against published equilibrium structures this is what makes the
    # sigmas honest. Water's A sits 6.0 sigma out on a fraction-of-the-sum
    # sigma and 1.5 on this one; ozone's A, which is 5 sigma out under BOTH
    # harmonic schemes and so is not an artefact of either, comes back to 2.0.
    # Nothing in the two molecules with real equilibrium references then exceeds
    # ~2 sigma, which is the first time that has been true.
    #
    # It matters for more than bookkeeping. A is the constant that determines
    # bond angles -- dA/dtheta is 30 MHz per 0.01 degree against 1.45 and 0.76
    # for B and C -- so a confidently-weighted wrong A drags the angle with it.
    # Widening it to what it deserves lets the fit lean on B and C instead.
    # Per TERM, not per mode. Summing |per-mode| would additionally assume the
    # mode-to-mode signs are independent, which over-widens sigma -- measured on
    # the analytic water surface it reports a cancellation of 8.77 for B against
    # the term-level 6.94. The uncertainty being modelled is a systematic
    # fractional error in each of the three contributions, so each contribution
    # is summed over modes first and only then taken in magnitude.
    cancel_sum = (np.abs(alpha_cent.sum(axis=1))
                  + np.abs(alpha_cor.sum(axis=1))
                  + np.abs(alpha_anh.sum(axis=1)))
    cancellation = {
        k: (float(cancel_sum[i]) / abs(float(alpha_sum[i]))
            if alpha_sum[i] else float("inf"))
        for i, k in enumerate(labels)
    }

    if anh_status == "cubic_nm":
        sigma_vals = {
            k: max(
                float(cancel_sum[i]) * nm_sigma_fraction,
                float(anh_err_sum[i]),
                1.0,
            )
            for i, k in enumerate(labels)
        }
    elif anh_status == "cubic_fd":
        sigma_vals = {
            k: max(
                float(cancel_sum[i]) * sigma_fraction,
                abs(float(anh_sum[i])),
                1.0,
            )
            for i, k in enumerate(labels)
        }
    else:
        # The cubic term was not computed, so the size of the dominant
        # contribution is unknown. 100% is not conservative enough: measured
        # against the reference molecules the cubic term is 2.6x the harmonic one
        # for CO and 5.6x / 10.7x for H2O's B and C, so an uncertainty equal to
        # the harmonic term alone would understate the error. _OMITTED_CUBIC_SCALE
        # is an empirical floor, not a derived bound -- computing the cubic term
        # is strongly preferred to relying on it.
        sigma_vals = {
            k: max(
                float(cancel_sum[i]) * max(sigma_fraction, _OMITTED_CUBIC_SCALE),
                1.0,
            )
            for i, k in enumerate(labels)
        }

    if pair_partner and anh_status in ("cubic_nm", "cubic_fd"):
        # A linear molecule's degenerate bends carry an intra-pair
        # (l-resonance) alpha term of the form c * (-2 B_e^2/omega) per bend
        # component that the generic asymmetric-top sum skips (zero
        # denominator). Its coefficient is applied above when supplied; what
        # cannot be removed is the ignorance about c itself, pinned empirically
        # to a half-range of _LINEAR_PAIR_HALF_RANGE by the one-structure
        # consistency scan on fluoroacetylene's six measured isotopologues.
        # That ignorance is a systematic on the summed alpha, so it widens
        # sigma in quadrature for the two real rotational constants.
        for K in (1, 2):
            band_cm = _LINEAR_PAIR_HALF_RANGE * sum(
                2.0 * B_e_cm[K] ** 2 / omega_cm[r] for r in pair_partner)
            k = labels[K]
            sigma_vals[k] = float(np.hypot(sigma_vals[k], band_cm * _CM_TO_MHZ))

    # ── Large-amplitude modes: widen, do not trust ───────────────────────────
    # VPT2 is an expansion in the vibrational coordinate about equilibrium. A
    # methyl torsion sits at 100-250 cm-1, its zero-point amplitude is tens of
    # degrees, and alpha_r ~ 1/omega_r makes it one of the largest single
    # contributions to the sum -- a large number from the part of the expansion
    # least entitled to be believed. Computing the torsional average properly
    # needs a hindered-rotor potential; short of that, the defensible statement
    # is that the contribution is known only to its own size. So each such
    # mode's contribution is removed from the trusted budget and added to
    # sigma, which makes the fit lean on the quantum prior in exactly the
    # directions the correction cannot resolve instead of pulling the structure
    # to satisfy a target it should not believe.
    lam_modes: list[float] = []
    lam_sigma = {k: 0.0 for k in labels}
    if float(lam_freq_cm) > 0.0:
        # A mode already replaced by an explicit torsional contribution is not
        # widened again here. Its alpha column was zeroed above, so the band
        # would come out zero anyway; excluding it by index says why, and keeps
        # lam_modes an honest record of what THIS treatment acted on.
        lam_idx = [r for r in range(n_vib)
                   if omega_cm[r] < float(lam_freq_cm) and r not in torsion_modes]
        lam_modes = [float(omega_cm[r]) for r in lam_idx]
        for i, k in enumerate(labels):
            band = float(np.abs(alpha_total[i, lam_idx]).sum()) if lam_idx else 0.0
            lam_sigma[k] = band
            if band > 0.0:
                sigma_vals[k] = float(np.hypot(sigma_vals[k], band))

    # The replacement's own uncertainty, in quadrature with the truncation
    # sigma. This is the half of the trade that makes the treatment worth
    # having: lam_freq_cm buys honesty by widening sigma to the full size of
    # the contribution, whereas a computed average is allowed to claim the
    # precision the averaging actually has.
    torsion_sigma = {k: 0.0 for k in labels}
    if torsion_replacement is not None:
        for k in labels:
            band = abs(float(torsion_replacement.sigma_mhz.get(k, 0.0)))
            torsion_sigma[k] = band
            if band > 0.0:
                sigma_vals[k] = float(np.hypot(sigma_vals[k], band))

    return (
        {k: float(alpha_sum[i]) for i, k in enumerate(labels)},
        {k: float(B_e_mhz[i]) for i, k in enumerate(labels)},
        sigma_vals,
        {
            "near_degen_skips": near_degen_skips,
            #: Normal modes whose perturbative alpha was removed and replaced
            #: by an explicitly computed torsional contribution, with that
            #: contribution and its uncertainty. Empty when no replacement was
            #: supplied, in which case alpha and sigma are untouched.
            "torsion_replaced_modes": list(torsion_modes),
            "torsion_alpha_mhz": (
                dict(torsion_replacement.alpha_mhz)
                if torsion_replacement is not None else {}
            ),
            "torsion_sigma_mhz": torsion_sigma,
            #: Near-degenerate Coriolis pairs, with the frequencies and
            #: coupling that make them resonant. Diagnostic only: neither
            #: alpha nor sigma is altered on their account.
            "coriolis_resonances": resonant_pairs,
            "anharmonic_status": anh_status,
            #: Vibrational modes that survived the positive-eigenvalue cut in
            #: normal_modes. A drop in this count between two geometries means
            #: the surface went unstable in between, which is the signal that
            #: an off-minimum alpha should not be trusted.
            "n_vib": int(n_vib),
            "alpha_centrifugal_mhz": {
                k: float(alpha_cent.sum(axis=1)[i]) for i, k in enumerate(labels)
            },
            "alpha_coriolis_mhz": {
                k: float(alpha_cor.sum(axis=1)[i]) for i, k in enumerate(labels)
            },
            "alpha_anharmonic_mhz": {
                k: float(alpha_anh.sum(axis=1)[i]) for i, k in enumerate(labels)
            },
            "anharmonic_ratio": anh_ratio,
            #: sum of |term| over the net, per component. 1 means no
            #: cancellation; water's A under the Watson scheme is about 8.
            "cancellation": cancellation,
            "nm_noise_ratio": nm_noise_ratio,
            "alpha_anharmonic_err_mhz": (
                {k: float(anh_err_sum[i]) for i, k in enumerate(labels)}
                if anh_err_sum is not None else None
            ),
            "is_linear": bool(is_lin),
            "nonconvergent_components": nonconvergent,
            "frequencies_cm": omega_cm.tolist(),
            # (3, n_vib) total alpha per mode, so a caller can see which modes
            # the correction actually rests on.
            "alpha_per_mode_mhz": alpha_total.tolist(),
            "lam_modes_cm": lam_modes,
            "lam_sigma_mhz": lam_sigma,
            "harmonic_scheme": scheme,
        },
    )


def cartesian_cubic_force_field(hessian_fn, coords_ang, fd_delta_ang: float = 0.01):
    """Third derivatives ∂³V/∂x_i∂x_j∂x_k by central differences of the Hessian.

    Returned in the Hessian's own units per Å. The tensor depends only on the
    electronic potential, not on nuclear masses, so one evaluation serves every
    isotopologue — which is why this is factored out of the per-isotopologue
    alpha calculation.

    Costs 6N Hessian evaluations.
    """
    coords = np.asarray(coords_ang, dtype=float)
    n_cart = coords.size
    cubic = np.zeros((n_cart, n_cart, n_cart))
    for k in range(n_cart):
        step = np.zeros(n_cart)
        step[k] = fd_delta_ang
        h_plus = impose_translational_sum_rule(hessian_fn(coords + step.reshape(coords.shape)))
        h_minus = impose_translational_sum_rule(hessian_fn(coords - step.reshape(coords.shape)))
        cubic[:, :, k] = (h_plus - h_minus) / (2.0 * fd_delta_ang)
    # Symmetrise over the first two indices; V is smooth so ∂³V is fully symmetric
    # and averaging cancels first-order finite-difference asymmetry.
    return 0.5 * (cubic + np.swapaxes(cubic, 0, 1))


def normal_mode_hessian_derivatives(
    hessian_fn,
    coords_ang,
    hess_bohr,
    masses_ref,
    min_freq_cm: float = 50.0,
    step_scale: float = 0.175,
    step_max_q: float = 0.05,
    step_min_q: float = 5e-3,
    symmetry: bool = False,
    hessian_map=None,
    symmetry_tol_ang: float = 1e-5,
    symmetrize_reference: bool = True,
):
    """dH/dQ_r along each reference-mass normal mode, by central differences.

    This replaces Cartesian-axis displacement as the source of the cubic force
    field, for two measured reasons. A Cartesian step is part rigid rotation,
    and the Hessian changes under rotation even on an exact surface, so every
    displaced Hessian carries a large signal that is frame, not physics; normal
    modes are orthogonal to the rigid subspace at the reference geometry, so
    the same step size buys pure vibrational signal. And a fixed Cartesian step
    is the wrong size for every mode at once -- far into anharmonic territory
    for a soft torsion, down in the convergence noise for a C-H stretch. Here
    each step is a fixed fraction of that mode's zero-point amplitude, which
    equalises signal-to-noise across modes. On the same B3LYP surface the
    Cartesian scheme produced cubic/harmonic ratios of 233-990 (numerical
    garbage, correctly refused by the convergence gate); this scheme is what
    the VPT2 literature uses.

    The default step_scale comes from a measured step-halving study on the
    B3LYP/6-31G(d) formyl fluoride surface: the permutation asymmetry fell
    0.779 -> 0.191 -> 0.094 across scales 0.35 / 0.175 / 0.0875 -- the clean
    delta-squared signature of truncation, not noise -- while the alpha values
    themselves moved 0.1-0.3%. 0.175 keeps the truncation bound under ~0.2
    with steps still comfortably above the surface-noise floor.

    Steps are in the same Q units as everything else here (Angstrom sqrt(amu)),
    clamped to [step_min_q, step_max_q] so soft modes do not wander out of the
    cubic regime and stiff modes stay above the Hessian's own noise floor.

    Costs 2(3N-6) Hessian evaluations, against 6N for the Cartesian scheme.

    ``symmetry`` (opt-in, T-181): where an operation of the reference geometry
    (cubic_symmetry_operations) carries the plus-step geometry onto the
    minus-step one, to ``symmetry_tol_ang`` RMS per atom, the minus-step
    Hessian is the plus-step one transformed by that operation and costs no
    quantum call. The energy is invariant under the operation, so this is exact
    on an exact surface; on a DFT surface it differs from a computed Hessian by
    the grid's own lack of symmetry, and by the reference geometry's own
    departure from symmetry (an error of about residual / step in that mode's
    dH). An optimised minimum is symmetric only to its convergence (1e-5 ..
    1e-4 A for the benchmark minima, T-182), which no operation passes, so with
    ``symmetrize_reference`` (the default when ``symmetry`` is on) the
    reference geometry is first made exactly symmetric under the operations
    found (symmetrized_reference: each operation refitted, the images
    averaged) and the Hessian averaged over them, so the modes are exactly
    symmetric or antisymmetric; the cubic is then sampled about that geometry,
    which moves by about the minimum's own asymmetry. Such an operation exists for a non-degenerate mode that is not
    totally symmetric; a degenerate pair comes out of the diagonaliser in an
    arbitrary basis of its plane and is usually not covered (ammonia's e
    modes). The modes are the reference isotopologue's, so its masses set the
    symmetry (C6H5D: C2v). Off, the loop is what it was.

    ``hessian_map`` (opt-in): a callable taking the list of displaced
    geometries and returning their Hessians in the same order, so a backend can
    compute them in parallel (PySCFBackend.run_hessians). Without it each is
    ``hessian_fn(geometry)``, called in the order the loop has always used
    (plus then minus step, mode by mode).

    Returns a dict with the derivative stack ``dH`` (n_vib, 3N, 3N), the
    Cartesian displacement per unit Q ``D_ref`` (3N, n_vib), the reference
    frequencies, the steps taken, and a permutation-asymmetry noise measure:
    phi3[r, s, t] = D_s^T (dH/dQ_r) D_t equals the true third derivative
    contracted three ways, which is symmetric in (r, s); the antisymmetric part
    is pure finite-difference error, so it is a free, per-run error estimate
    rather than an assumption.
    """
    coords = np.asarray(coords_ang, dtype=float)
    masses = np.asarray(masses_ref, dtype=float)
    ops = cubic_symmetry_operations(coords, masses) if symmetry else []
    symmetrize_shift = None
    if symmetry and symmetrize_reference and len(ops) > 1:
        found = symmetrized_reference(coords, masses, ops)
        if found is not None:
            coords, ops, symmetrize_shift = found
            hess_bohr = symmetrized_hessian(hess_bohr, ops)
    omega_cm, L_mw = _normal_modes(
        _project_rigid_mw(hess_bohr, coords, masses), masses,
        n_rigid=_rigid_mode_count(coords, masses)
    )
    keep = omega_cm >= min_freq_cm
    omega_cm, L_mw = omega_cm[keep], L_mw[:, keep]
    n_vib = len(omega_cm)
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)
    D_ref = L_mw * inv_sqrt_m[:, None]                 # (3N, n_vib), dx per unit Q

    zpe_q = np.sqrt(_ZPE_AMP / omega_cm)               # zero-point amplitude, A*sqrt(amu)
    steps = np.clip(step_scale * zpe_q, step_min_q, step_max_q)

    n_cart = coords.size
    # The geometries that need a quantum Hessian, in the order the loop has
    # always requested them (plus step, then minus step, mode by mode); a minus
    # step an operation covers is left out and rebuilt below.
    requests = []
    plan = []
    sym_residuals = []
    for r in range(n_vib):
        dx = (steps[r] * D_ref[:, r]).reshape(coords.shape)
        i_plus = len(requests)
        requests.append(coords + dx)
        found = _minus_step_operation(ops, coords, masses, dx, symmetry_tol_ang) if ops else None
        if found is None:
            i_minus = len(requests)
            requests.append(coords - dx)
            plan.append((i_plus, i_minus, None))
        else:
            M, resid = found
            sym_residuals.append(resid)
            plan.append((i_plus, None, M))
    if hessian_map is not None:
        hs = list(hessian_map(requests))
        if len(hs) != len(requests):
            raise ValueError(f"hessian_map returned {len(hs)} Hessians for {len(requests)} geometries")
    else:
        hs = [hessian_fn(g) for g in requests]
    dH = np.zeros((n_vib, n_cart, n_cart))
    for r, (i_plus, i_minus, M) in enumerate(plan):
        h_p = impose_translational_sum_rule(hs[i_plus])
        if M is None:
            h_m = impose_translational_sum_rule(hs[i_minus])
        else:
            # E(M g) = E(g), so H(M g) = M H(g) M^T for the orthogonal M.
            h_m = M @ h_p @ M.T
        dH[r] = (h_p - h_m) / (2.0 * steps[r])

    phi3 = np.einsum("rij,is,jt->rst", dH, D_ref, D_ref, optimize=True)
    asym = float(np.max(np.abs(phi3 - np.swapaxes(phi3, 0, 1))))
    scale = float(np.median(np.abs(phi3[np.abs(phi3) > 0]))) if np.any(phi3) else 0.0
    return {
        "dH": dH,
        "D_ref": D_ref,
        "omega_cm_ref": omega_cm,
        "steps_q": steps,
        "coords_ang": coords,
        "masses_ref": masses,
        "noise_asym": asym,
        "noise_scale": scale,
        "noise_ratio": (asym / scale) if scale > 0 else float("inf"),
        "n_hessians": len(requests),
        "n_symmetry_operations": len(ops),
        "n_minus_steps_from_symmetry": len(sym_residuals),
        "symmetry_max_residual_ang": max(sym_residuals) if sym_residuals else None,
        "symmetrize_shift_ang": symmetrize_shift,
    }


def cubic_symmetry_operations(coords_ang, masses, tol_ang: float = 1e-3):
    """The point operations that map a geometry onto itself.

    Each is ``(O, perm)``: an orthogonal 3x3 ``O`` about the centre of mass and
    the atom permutation it induces, atom ``i`` landing on atom ``perm[i]``,
    which has the same mass. Found from frames built on two reference atoms and
    every like pair of images, both handednesses, each checked against every
    atom to ``tol_ang``; a linear geometry gets the identity, the C2 about its
    axis, the mirror through its centre and the inversion, where they hold.
    The identity is always first. ``tol_ang`` only finds candidates;
    _minus_step_operation holds each use to its own tolerance.
    """
    x0 = np.asarray(coords_ang, dtype=float).reshape(-1, 3)
    m = np.asarray(masses, dtype=float).ravel()
    n = len(x0)
    x = x0 - (m[:, None] * x0).sum(axis=0) / m.sum()
    ident = (np.eye(3), np.arange(n))
    radius = np.linalg.norm(x, axis=1)
    off = [i for i in range(n) if radius[i] > tol_ang]
    if not off:
        return [ident]
    a = off[0]
    e1 = x[a] / radius[a]
    b = next((i for i in off if np.linalg.norm(x[i] - np.dot(x[i], e1) * e1) > tol_ang), None)

    def frame(u, v):
        f1 = u / np.linalg.norm(u)
        w = v - np.dot(v, f1) * f1
        f2 = w / np.linalg.norm(w)
        return np.column_stack([f1, f2, np.cross(f1, f2)])

    candidates = []
    if b is None:
        # Linear: any perpendicular completes the frame.
        trial = np.eye(3)[int(np.argmin(np.abs(e1)))]
        F = frame(e1, trial)
        for d in ((1, -1, -1), (-1, 1, 1), (-1, -1, -1)):
            candidates.append(F @ np.diag(d) @ F.T)
    else:
        F = frame(x[a], x[b])
        for ia in range(n):
            if m[ia] != m[a] or abs(radius[ia] - radius[a]) > tol_ang:
                continue
            for ib in range(n):
                if ib == ia or m[ib] != m[b] or abs(radius[ib] - radius[b]) > tol_ang:
                    continue
                if abs(np.linalg.norm(x[ia] - x[ib]) - np.linalg.norm(x[a] - x[b])) > 2 * tol_ang:
                    continue
                G = frame(x[ia], x[ib])
                for hand in (1.0, -1.0):
                    candidates.append(np.column_stack([G[:, 0], G[:, 1], hand * G[:, 2]]) @ F.T)
    ops = [ident]
    for O in candidates:
        if any(np.allclose(O, P, atol=1e-6) for P, _ in ops):
            continue
        img = x @ O.T
        d = np.linalg.norm(img[:, None, :] - x[None, :, :], axis=2)
        d[m[:, None] != m[None, :]] = np.inf
        perm = np.argmin(d, axis=1)
        if np.all(d[np.arange(n), perm] <= tol_ang) and len(set(perm.tolist())) == n:
            ops.append((O, perm))
    return ops


def _minus_step_operation(ops, coords_ang, masses, dx, tol_ang):
    """The 3N x 3N operation carrying coords + dx onto coords - dx, or None.

    Of the operations whose image of the plus-step geometry lies within
    ``tol_ang`` (RMS per atom) of the minus-step geometry, the closest; ties go
    to the first found. Returns (M, residual in Angstrom).
    """
    x0 = np.asarray(coords_ang, dtype=float).reshape(-1, 3)
    m = np.asarray(masses, dtype=float).ravel()
    c = (m[:, None] * x0).sum(axis=0) / m.sum()
    plus = x0 + dx - c
    minus = x0 - dx - c
    n = len(x0)
    best = None
    for O, perm in ops:
        img = np.empty_like(plus)
        img[perm] = plus @ O.T
        resid = float(np.sqrt(np.mean(np.sum((img - minus) ** 2, axis=1))))
        if resid <= tol_ang and (best is None or resid < best[2]):
            best = (O, perm, resid)
    if best is None:
        return None
    O, perm, resid = best
    return _operation_matrix(O, perm), resid


def _operation_matrix(O, perm):
    """The 3N x 3N matrix M of a point operation: (M g) puts O g_i on atom
    perm[i], so M[3 perm[i]:+3, 3 i:+3] = O, and a surface invariant under the
    operation has H(M g) = M H(g) M^T."""
    perm = np.asarray(perm, dtype=int)
    n = len(perm)
    M = np.zeros((3 * n, 3 * n))
    for i in range(n):
        j = int(perm[i])
        M[3 * j:3 * j + 3, 3 * i:3 * i + 3] = O
    return M


def _fit_operation(x, perm, det):
    """The orthogonal O, of determinant ``det``, that best carries each centred
    position x_i onto x_perm[i] (least squares; Kabsch)."""
    A = x[np.asarray(perm, dtype=int)].T @ x            # sum_i x_perm[i] x_i^T
    U, _, Vt = np.linalg.svd(A)
    s = float(det) * float(np.sign(np.linalg.det(U @ Vt)) or 1.0)
    return U @ np.diag([1.0, 1.0, s]) @ Vt


def symmetrized_reference(coords_ang, masses, ops, max_iter: int = 50,
                          tol_ang: float = 1e-12, max_shift_ang: float = 1e-3):
    """The geometry made exactly symmetric under ``ops``, or None.

    Each operation's orthogonal part is refitted to the geometry (its atom
    permutation and handedness kept), and the geometry replaced by the average
    of its images under all of them, until every operation maps it onto itself
    to ``tol_ang`` RMS per atom. The operations found by
    cubic_symmetry_operations form the group, so the average is invariant and
    the iteration only removes the geometry's departure from symmetry (an
    optimised minimum's, 1e-5 .. 1e-4 A). The centre of mass is kept.

    Returns ``(coords, ops, shift)``: the symmetric geometry, the refitted
    operations, and the RMS per-atom move. None when it does not converge or
    would move the geometry more than ``max_shift_ang`` RMS (then the
    operations are used as found, each held to its own residual).
    """
    x0 = np.asarray(coords_ang, dtype=float).reshape(-1, 3)
    m = np.asarray(masses, dtype=float).ravel()
    com = (m[:, None] * x0).sum(axis=0) / m.sum()
    x = x0 - com
    # A linear geometry is put exactly on its axis first: on collinear atoms
    # the refit cannot tell the operations about the axis apart (the C2 about
    # it fits as the identity), so its operations are rebuilt below instead.
    _, _, Vt = np.linalg.svd(x, full_matrices=False)
    axis = Vt[0]
    on_axis = np.outer(x @ axis, axis)
    if np.sqrt(np.mean(np.sum((x - on_axis) ** 2, axis=1))) <= max_shift_ang:
        linear = np.linalg.matrix_rank(x, tol=max_shift_ang) <= 1
    else:
        linear = False
    if linear:
        x = on_axis
    perms = [np.asarray(p, dtype=int) for _, p in ops]
    dets = [float(np.sign(np.linalg.det(O))) for O, _ in ops]
    Os = [np.asarray(O, dtype=float) for O, _ in ops]
    for _ in range(max_iter):
        Os = [_fit_operation(x, p, d) for p, d in zip(perms, dets)]
        imgs = []
        for O, p in zip(Os, perms):
            img = np.empty_like(x)
            img[p] = x @ O.T
            imgs.append(img)
        resid = max(float(np.sqrt(np.mean(np.sum((img - x) ** 2, axis=1)))) for img in imgs)
        if resid <= tol_ang:
            break
        x = np.mean(imgs, axis=0)
    else:
        return None
    shift = float(np.sqrt(np.mean(np.sum((x - (x0 - com)) ** 2, axis=1))))
    if shift > max_shift_ang:
        return None
    # The operations, rebuilt from the symmetric geometry (exact there, and
    # for a linear one the only way to get the C2 about its axis back), each
    # kept if it maps the geometry onto itself.
    exact = []
    for O, p in cubic_symmetry_operations(x, m):
        img = np.empty_like(x)
        img[p] = x @ O.T
        if np.sqrt(np.mean(np.sum((img - x) ** 2, axis=1))) <= 1e3 * tol_ang:
            exact.append((O, np.asarray(p, dtype=int)))
    if len(exact) < len({(round(float(np.linalg.det(O))), tuple(p)) for O, p in zip(Os, perms)}):
        exact = list(zip(Os, perms))
    return (x + com).reshape(np.asarray(coords_ang).shape), exact, shift


def symmetrized_hessian(hess_bohr, ops):
    """The Hessian averaged over the operations, (1/|G|) sum M H M^T: the part
    of H the point group allows. Its normal modes are exactly symmetric or
    antisymmetric under each operation (for non-degenerate modes)."""
    H = np.asarray(hess_bohr, dtype=float)
    acc = np.zeros_like(H)
    for O, perm in ops:
        M = _operation_matrix(O, perm)
        acc += M @ H @ M.T
    acc /= len(ops)
    return 0.5 * (acc + acc.T)


def _rigid_directions_with_derivatives(hess_bohr, coords_ang):
    """Unit rigid-body directions and the analytic dH along each.

    Translations leave the Hessian exactly unchanged. An infinitesimal rotation
    by angle theta about axis g conjugates it, H -> R H R^T blockwise, so the
    derivative along the *unit-normalised* rotation displacement field w = G x
    is [G, H] / |w|, with G = I_N (x) g. This is what lets an isotopologue's
    normal mode -- which is never exactly inside the reference isotopologue's
    vibrational span, because mass-weighting differs -- be completed exactly
    instead of truncated.
    """
    coords = np.asarray(coords_ang, dtype=float)
    n = coords.shape[0]
    H = impose_translational_sum_rule(hess_bohr)
    dirs, derivs = [], []
    for k in range(3):                                  # translations
        t = np.zeros((n, 3))
        t[:, k] = 1.0
        v = t.ravel()
        dirs.append(v / np.linalg.norm(v))
        derivs.append(np.zeros_like(H))
    centered = coords - coords.mean(axis=0)
    for k in range(3):                                  # rotations
        g = np.zeros((3, 3))
        a, b = [(1, 2), (2, 0), (0, 1)][k]
        g[a, b], g[b, a] = -1.0, 1.0
        w = (centered @ g.T).ravel()
        nrm = float(np.linalg.norm(w))
        if nrm < 1e-10:
            continue
        G = np.kron(np.eye(n), g)
        dirs.append(w / nrm)
        derivs.append((G @ H - H @ G) / nrm)
    return np.column_stack(dirs), derivs


def phi_semidiagonal_for_masses(mode_derivs, hess_bohr, masses_iso, L_mw_iso):
    """Semi-diagonal cubic constants phi_rrs in an isotopologue's own modes.

    The measured derivative field covers the reference isotopologue's
    vibrational directions. Another isotopologue's mode is a linear combination
    of those plus a small rigid component (mass-weighting moves the vibrational
    subspace), and the rigid part's contribution is supplied analytically by
    the rotation commutator rather than dropped -- dropping it is a silent
    error of exactly the kind that produced the Cartesian scheme's garbage.

    Returns ``(phi, phi_err)``. Every semi-diagonal constant is measured twice
    -- phi_rrs is D_r (dH/dQ_r) D_s from the r-displacement and
    D_r (dH/dQ_s) D_r from the s-displacement, equal in exact arithmetic -- so
    the elementwise disagreement ``phi_err`` is a free, per-constant bound on
    the finite-difference error of exactly the numbers the alpha formula
    consumes. That locality matters: one bad displacement direction (a linear
    molecule's quartic-dominated bend, say) contaminates its own entries, not
    a global scalar that condemns the whole tensor.
    """
    D_ref = mode_derivs["D_ref"]
    dH = mode_derivs["dH"]
    coords = mode_derivs["coords_ang"]
    masses = np.asarray(masses_iso, dtype=float)
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)
    D_iso = L_mw_iso * inv_sqrt_m[:, None]              # (3N, n_vib_iso)

    R_dirs, R_derivs = _rigid_directions_with_derivatives(hess_bohr, coords)
    basis = np.column_stack([D_ref, R_dirs])            # (3N, n_vib_ref + n_rigid)
    coef, *_ = np.linalg.lstsq(basis, D_iso, rcond=None)
    n_ref = D_ref.shape[1]

    n_iso = D_iso.shape[1]
    phi = np.zeros((n_iso, n_iso))
    phi_alt = np.zeros((n_iso, n_iso))
    for r in range(n_iso):
        dH_r = np.einsum("k,kij->ij", coef[:n_ref, r], dH, optimize=True)
        for j, dHrig in enumerate(R_derivs):
            c = coef[n_ref + j, r]
            if c != 0.0:
                dH_r = dH_r + c * dHrig
        phi[r, :] = D_iso[:, r] @ dH_r @ D_iso
        # Second estimate of phi_ssr for every s, from THIS displacement:
        # D_s (dH/dQ_r) D_s.
        phi_alt[:, r] = np.einsum("is,ij,js->s", D_iso, dH_r, D_iso,
                                  optimize=True)
    err = np.abs(phi - phi_alt)
    if n_iso > 1:
        # The diagonal phi_rrr has no second estimate -- both contractions use
        # the same displaced Hessians -- so stand in the demonstrated error
        # scale of that mode's own row and column.
        off = err.copy()
        np.fill_diagonal(off, 0.0)
        diag_proxy = np.maximum(off.max(axis=0), off.max(axis=1))
        err[np.diag_indices(n_iso)] = diag_proxy
    return phi, err


def _anharmonic_alpha(cubic_cart, masses, L_mw, vib_evals, dB1_mhz, zpe_amp,
                      phi=None):
    """Anharmonic contribution to α from semi-diagonal cubic force constants.

    Cubic anharmonicity displaces the vibrational average of each normal
    coordinate away from equilibrium.  To first order in perturbation theory,

        ⟨Q_s⟩_v = -(1 / 2λ_s) Σ_r φ_rrs ⟨Q_r²⟩_v

    and feeding that through B(Q) to first order gives

        α_r^{anh,K} = ⟨Q_r²⟩₀ · Σ_s (∂B_K/∂Q_s) · φ_rrs / λ_s.

    φ_rrs = Σ_ijk (∂³V/∂x_i∂x_j∂x_k) D_ir D_jr D_ks, where D = L/√m is the
    Cartesian displacement per unit normal coordinate. φ and λ come out in the
    same units, so their ratio needs no conversion constant.

    For a diatomic this reduces to -6 a₁ B_e²/ω_e, which together with the
    harmonic term reproduces the Dunham result α_e = -(6B_e²/ω_e)(1 + a₁).
    """
    lam = np.asarray(vib_evals, dtype=float)
    if np.any(lam <= 0.0):
        raise ValueError("non-positive vibrational eigenvalue in anharmonic alpha")

    if phi is None:
        masses = np.asarray(masses, dtype=float)
        inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)
        D = L_mw * inv_sqrt_m[:, None]                # (3N, n_vib)
        # phi[r, s] = semi-diagonal cubic constant φ_rrs
        phi = np.einsum("ijk,ir,jr,ks->rs", cubic_cart, D, D, D, optimize=True)

    # α_anh[K, r] = zpe_amp[r] * Σ_s dB1[K, s] * φ_rrs / λ_s
    return zpe_amp[None, :] * np.einsum(
        "Ks,rs,s->Kr", dB1_mhz, phi, 1.0 / lam, optimize=True
    )


#: How much wider the correction's uncertainty has to be for a molecule with
#: multireference character. ``nm_sigma_fraction`` is a B3LYP-literature VPT2
#: scale, and literature VPT2 benchmarks are built from well-behaved
#: closed-shell molecules, so it describes the error for that kind of molecule
#: and not for one where a single determinant is the wrong starting point.
#:
#: MEASURED, by asking whether the stated sigma covers the spread the
#: correction shows when the force field changes (HF at 6-31G, cc-pVDZ and
#: cc-pVTZ) -- the margin sigma/spread per rotational constant:
#:
#:                     max|t2|      A       B       C
#:     water            0.047    1.28x   3.20x   4.76x    covered
#:     ozone            0.186    0.84x   0.44x   0.37x    NOT covered
#:
#: Water is covered on every constant; ozone fails on every constant and on
#: all five of its isotopologues, by up to 2.7x. Ozone's A correction even
#: changes SIGN across those bases (+113.5, -749.3, -892.9 MHz), so at the
#: cheapest level it is not directionally determined at all.
#:
#: 3.0 covers ozone's worst case (0.37x needs 2.7x) with a little margin. It
#: is an empirical floor measured on one flagged molecule, not a derived
#: bound -- the honest fix is a force field that does not need it, and the
#: multireference probe exists to say when that is required.
MULTIREFERENCE_SIGMA_SCALE = 3.0


def _cubic_reference_isotopologue(isotopologues):
    """The isotopologue the cubic force field is sampled along: the lightest by
    total mass among those with masses, ties broken by the mass list. None when
    no isotopologue has masses.

    The normal-mode derivatives are measured along one isotopologue's modes and
    carried to the others by a change of basis, so the finite-difference error
    depends on which one that is. It used to be the first in the list, so
    reordering the list moved every alpha (water's alpha_A -8315 against -8330
    MHz with H2O and D2O swapped), and a first entry without masses sent the
    whole table to the Cartesian scheme. A rule on the masses removes both. The
    lightest is the parent species in every benchmark molecule and shipped
    config, which all list it first, so no published number moves. Two entries
    with identical masses give the same table whichever is named.
    """
    with_masses = [iso for iso in (isotopologues or [])
                   if iso.get("masses") is not None and len(iso["masses"]) > 0]
    if not with_masses:
        return None
    return min(with_masses,
               key=lambda iso: (float(np.sum(np.asarray(iso["masses"], dtype=float))),
                                tuple(float(m) for m in iso["masses"])))


def build_correction_table_from_hessian(
    hess_bohr: np.ndarray,
    coords_ang: np.ndarray,
    isotopologues: list[dict],
    min_freq_cm: float = 50.0,
    fd_delta: float = 0.05,
    sigma_fraction: float = 0.02,
    #: Multiplies the uncertainty on every correction this table reports, and
    #: nothing else -- the corrections themselves are untouched. Pass
    #: MULTIREFERENCE_SIGMA_SCALE when the multireference probe has flagged
    #: the molecule. 1.0 leaves the literature scale alone.
    sigma_scale: float = 1.0,
    hessian_fn=None,
    fd_delta_cubic: float = 0.01,
    nonconvergent_policy: str = "warn",
    #: normal_mode, not cartesian, and the difference is not small. Both compute the
    #: same cubic force field; they differ in how it is sampled and therefore in how
    #: well it is known. The Cartesian tensor takes raw coordinate displacements,
    #: which mix in rotation and use one step for every mode; the normal-mode route
    #: displaces along each mode with a ZPE-scaled step, which is what keeps the cubic
    #: term meaningful on a noisy surface. The code has said "preferred" in
    #: compute_harmonic_alpha's docstring since it was written.
    #:
    #: It also earns a different sigma. The normal-mode path gets a calibrated
    #: nm_sigma_fraction of the cancellation sum plus its own measured noise; the
    #: Cartesian path is floored at the FULL magnitude of the anharmonic term.
    #: Measured on water:
    #:
    #:     cartesian     alpha_A -8411   sigma 35720 / 7965 / 7703
    #:     normal_mode   alpha_A -8344   sigma 11352 / 2792 / 1541
    #:
    #: The same alpha to 0.8%, carried with three to five times the uncertainty. The
    #: fit weights every target by 1/sigma^2, so that is nine to twenty-five times
    #: less weight on the corrections -- the default threw away most of what the
    #: correction chain had computed.
    #:
    #: Every benchmark in this repository passed cubic_scheme="normal_mode"
    #: explicitly, so none of them ever exercised the default, and the shipped engine
    #: was not the one the results came from. It is also the cheaper of the two:
    #: 2*n_vib Hessians against 6N. The modes are the lightest isotopologue's
    #: (_cubic_reference_isotopologue); with no isotopologue masses no cubic is
    #: built at all, since no table entry could use it.
    cubic_scheme: str = "normal_mode",
    linear_pair_coeff=None,
    lam_freq_cm: float = 0.0,
    freq_scale: float = 1.0,
    torsion_replacement: "TorsionReplacement | None" = None,
    harmonic_scheme: str = "watson",
    #: Opt-in (T-181): the normal-mode cubic's minus steps from symmetry, and
    #: its displaced Hessians through a batch callable; see
    #: normal_mode_hessian_derivatives. Neither touches the Cartesian scheme.
    cubic_symmetry: bool = False,
    hessian_map=None,
) -> tuple[dict, dict]:
    """
    Build a correction_table dict (compatible with parse_correction_table)
    from the alpha computed from the Hessian.

    When ``hessian_fn`` is supplied the cubic (anharmonic) term is included.
    The semi-diagonal cubic force constants depend only on the electronic PES,
    not on nuclear masses, so they are computed once and reused across every
    isotopologue rather than once per isotopologue.

    ``nonconvergent_policy`` decides what happens to a component whose cubic
    term exceeds its harmonic one, i.e. whose perturbation series is not
    converging:

      ``"warn"``    keep it and annotate the notes (default; preserves
                    historical behaviour)
      ``"inflate"`` additionally scale its sigma by the divergence ratio, on the
                    geometric assumption that the first omitted term is larger
                    than the last retained one by roughly that factor
      ``"drop"``    omit the component from the table entirely, so the fit falls
                    back to whatever the uncorrected data or the quantum prior
                    provides

    ``"inflate"`` only bites when the spectral block is over-determined; where it
    is exactly determined the fit reproduces its targets regardless of weight and
    only ``"drop"`` changes the outcome.

    ``lam_freq_cm`` passes through to :func:`compute_harmonic_alpha`: modes
    below it are treated as large-amplitude and their contribution to α is
    carried as uncertainty rather than as a value. Set it above the torsional
    fundamental for molecules with an internal rotor.
    """
    _sigma_scale = float(sigma_scale)
    if not np.isfinite(_sigma_scale) or _sigma_scale < 1.0:
        # Below 1.0 it would NARROW a literature-calibrated uncertainty on the
        # strength of nothing, which is the one thing this must not do.
        raise ValueError(
            f"sigma_scale must be finite and >= 1.0, got {sigma_scale!r}")

    policy = str(nonconvergent_policy or "warn").strip().lower()
    if policy not in _NONCONVERGENT_POLICIES:
        raise ValueError(
            f"Unknown nonconvergent_policy '{nonconvergent_policy}'. "
            f"Valid: {sorted(_NONCONVERGENT_POLICIES)}"
        )
    # A one-shot iterator would be used up choosing the reference and leave
    # the table empty after the cubic was paid for.
    isotopologues = list(isotopologues) if isotopologues is not None else []
    ref_iso = _cubic_reference_isotopologue(isotopologues)
    ref_masses_lin = list(ref_iso["masses"]) if ref_iso is not None else []
    if hessian_fn is not None and ref_masses_lin and linear_pair_coeff is None and \
            _rigid_mode_count(np.asarray(coords_ang, float), ref_masses_lin) == 5:
        # Linear molecule: the degenerate bends carry an intra-pair
        # (l-resonance) alpha term the asymmetric-top Coriolis sum must skip.
        # Its coefficient defaults to the empirically pinned c = 0 -- the
        # one-structure scan over fluoroacetylene's six measured B values put
        # the r_e-plausible answer there (see _LINEAR_PAIR_HALF_RANGE) -- and
        # compute_harmonic_alpha widens sigma by the half-range of that scan,
        # so the remaining coefficient ignorance is carried as uncertainty
        # rather than either guessed at or used as a reason to withhold the
        # entire cubic correction. (An earlier withhold-everything gate here
        # turned out to be treating the symptom: the real 39-mA failure was a
        # sigma explosion from a global noise scalar, fixed in the per-entry
        # phi error propagation.)
        linear_pair_coeff = 0.0
    table: dict = {}
    total_near_degen_skips = 0
    method = "VPT2_semidiag" if hessian_fn is not None else "harmonic_VR"
    notes = (
        "alpha from Hessian (harmonic + Coriolis + cubic anharmonic)"
        if hessian_fn is not None
        else "alpha from Hessian (harmonic + Coriolis only; anharmonic term omitted)"
    )
    statuses: list[str] = []
    n_vib_seen: list[int] = []
    lam_report: dict = {}
    nonconvergent: dict = {}
    dropped: dict = {}
    cubic_cart = None
    mode_derivs = None
    # No isotopologue with masses means no table entry for the cubic to serve,
    # so none is sampled (it cost 6N Hessians and was then unused).
    if hessian_fn is not None and ref_iso is not None:
        if str(cubic_scheme).lower() == "normal_mode":
            mode_derivs = normal_mode_hessian_derivatives(
                hessian_fn, coords_ang, hess_bohr, list(ref_iso["masses"]),
                min_freq_cm=min_freq_cm,
                symmetry=cubic_symmetry, hessian_map=hessian_map,
            )
        if mode_derivs is None:
            cubic_cart = cartesian_cubic_force_field(
                hessian_fn, coords_ang, fd_delta_cubic)
    for iso in isotopologues:
        name = str(iso.get("name", "iso"))
        masses = iso.get("masses")
        masses = list(masses) if masses is not None else []
        if not masses:
            continue
        alpha_sum, _, sigma, res_info = compute_harmonic_alpha(
            hess_bohr,
            coords_ang,
            masses,
            min_freq_cm=min_freq_cm,
            fd_delta=fd_delta,
            sigma_fraction=sigma_fraction,
            cubic_cart=cubic_cart,
            mode_derivs=mode_derivs,
            linear_pair_coeff=linear_pair_coeff,
            lam_freq_cm=lam_freq_cm,
            torsion_replacement=torsion_replacement,
            freq_scale=freq_scale,
            harmonic_scheme=harmonic_scheme,
        )
        total_near_degen_skips += res_info.get("near_degen_skips", 0)
        n_vib_seen.append(int(res_info.get("n_vib", 0)))
        lam_here = list(res_info.get("lam_modes_cm", []))
        if lam_here:
            lam_report[name] = {
                "modes_cm": lam_here,
                "sigma_mhz": dict(res_info.get("lam_sigma_mhz", {})),
            }
        statuses.append(str(res_info.get("anharmonic_status", "unknown")))
        ratios = res_info.get("anharmonic_ratio", {})
        bad = set(res_info.get("nonconvergent_components", []))
        for comp in bad:
            nonconvergent.setdefault(name, {})[comp] = float(ratios.get(comp, float("nan")))
        entries: dict = {}
        for comp in ("A", "B", "C"):
            if res_info.get("is_linear") and comp == "A":
                # A linear molecule has no A constant; the first inertia
                # eigenvalue is ~0 and the "alpha" computed from it is
                # meaningless at any sigma. No species should be fitting an
                # A component here, so write nothing rather than nonsense.
                continue
            ratio = float(ratios.get(comp, float("nan")))
            if comp in bad and policy == "drop":
                dropped.setdefault(name, []).append(comp)
                continue
            # parse_correction_table defines sigma_mhz as the uncertainty on the
            # correction itself, and the correction is delta = 0.5*alpha_sum
            # (vpt2_delta_b), so the alpha uncertainty is halved to match.
            # sigma_scale widens the uncertainty without touching the
            # correction. See MULTIREFERENCE_SIGMA_SCALE for the measurement
            # that says when it is needed.
            sigma_mhz = 0.5 * sigma[comp] * _sigma_scale
            note = notes
            if _sigma_scale != 1.0:
                note = (f"{note}; sigma widened x{_sigma_scale:g} for "
                        f"force-field trust")
            if lam_here:
                note = (
                    f"{note}; large-amplitude modes at "
                    + ", ".join(f"{w:.0f}" for w in lam_here)
                    + " cm-1: their alpha contribution is carried as sigma, "
                    "not trusted"
                )
            if comp in bad:
                note = (
                    f"{notes}; WARNING cubic/harmonic = {ratio:.1f} -- "
                    "perturbation series not converging, correction unreliable"
                )
                if policy == "inflate" and np.isfinite(ratio):
                    sigma_mhz *= max(1.0, ratio)
                    note += "; sigma inflated by the divergence ratio"
            entries[comp] = {
                "alpha_sum_mhz": alpha_sum[comp],
                "sigma_mhz": sigma_mhz,
                "source": "harmonic_hessian",
                "method": method,
                "notes": note,
            }
        table[name] = entries
    return table, {
        "total_near_degen_skips": total_near_degen_skips,
        #: Fewest vibrational modes any isotopologue kept. Compared between
        #: geometries to catch a surface that has gone unstable.
        "n_vib": min(n_vib_seen) if n_vib_seen else 0,
        "anharmonic_statuses": statuses,
        #: The normal-mode cubic's quantum Hessians and the minus steps it
        #: took from symmetry instead (cubic_symmetry, T-181); None without it.
        "cubic_hessians": (mode_derivs or {}).get("n_hessians"),
        "cubic_minus_steps_from_symmetry": (mode_derivs or {}).get("n_minus_steps_from_symmetry"),
        "cubic_symmetry_max_residual_ang": (mode_derivs or {}).get("symmetry_max_residual_ang"),
        "cubic_symmetrize_shift_ang": (mode_derivs or {}).get("symmetrize_shift_ang"),
        "nonconvergent": nonconvergent,
        "nonconvergent_policy": policy,
        "dropped_components": dropped,
        "lam": lam_report,
        "lam_freq_cm": float(lam_freq_cm),
        "freq_scale": (float(np.atleast_1d(freq_scale)[0])
                       if np.atleast_1d(freq_scale).size == 1
                       else [float(x) for x in np.atleast_1d(freq_scale)]),
        # Reported for the same reason freq_scale is: two tables differing only
        # by the scheme differ by ~18000 MHz on water's alpha_A, and without
        # this they are indistinguishable after the fact.
        "harmonic_scheme": str(harmonic_scheme).strip().lower(),
        #: The isotopologue whose normal modes the cubic was sampled along
        #: (normal_mode), and whose masses decide linearity; None without one.
        "cubic_reference": (str(ref_iso.get("name", "iso")) if ref_iso is not None else None),
    }


# ── Which constant a held correction belongs to ─────────────────────────────
#
# A table's A, B and C are the corrections about the principal axes of the
# geometry it was built at, labelled there by moment (A the smallest). The
# observed A, B and C are labelled the same way, but in the real molecule.
# Where two moments are close (a near-symmetric top), the two geometries can
# order the same pair of axes differently, and a table applied by label puts
# each correction on the other constant (N85, T-151): pyrimidine's [2-13C] and
# [5-13C] at HF/6-31G have A - B = 40 and 56 MHz at the HF minimum, but their a
# and b axes are the other way round at r_e^SE (A - B = 88, 68 MHz), so their
# A and B corrections missed by -6.7 / -1.2 MHz against about -4.0 / -3.8 for
# the other 14 species (the A + B sum unchanged).
#
# A correction belongs to a body-fixed axis, so it follows the axis: the
# table's axes are carried to the current geometry (mass-weighted alignment),
# each axis's rigid constant there is read off, the ground-state constant it
# implies is B_e - delta (delta = alpha_sum / 2, B_0 = B_e - delta), and the
# labels go out in order of those, largest A, as the observed ones were. Where
# the order is the table's own -- every species but a crossing one -- the
# table is returned unchanged, so nothing else moves. The current geometry is
# the fit's estimate of the real one; no reference structure is read.

#: Gap between two principal moments at the table's geometry, relative to
#: their mean, below which its axes are not identifiable (a symmetric top's
#: degenerate pair): the labels are left alone there. The spectral Jacobian's
#: own test for degenerate moments (degeneracy_rel_tol). A theory minimum is a
#: symmetric top only to its convergence: methyl chloride with 1e-6 to 1e-4 A
#: of noise has gaps up to 5.5e-7 to 5.0e-5, and at 1e-9 (the first threshold)
#: its B and C swapped on a 0.001 MHz difference in their corrections, and back
#: again at the next refresh (T-152 verifier). The smallest real gap among the
#: 148 pool species at HF/6-31G is 2.35e-3 (a benzene-d3); pyrimidine's
#: crossing pair have 4.8e-3 and 6.8e-3.
_AXIS_DEGENERATE_REL = 1e-4


def _principal_axes(coords_ang, masses_amu):
    """Centre-of-mass coordinates, moments (ascending) and axes (columns)."""
    m = np.asarray(masses_amu, dtype=float)
    x = np.asarray(coords_ang, dtype=float)
    r = x - (m[:, None] * x).sum(0) / m.sum()
    inertia = (np.eye(3) * float(np.einsum("i,ia,ia->", m, r, r))
               - np.einsum("i,ia,ib->ab", m, r, r))
    evals, V = np.linalg.eigh(inertia)
    return r, inertia, evals, V


def _entry_delta(entry):
    """An entry's correction delta (B_e = B_0 + delta) as the targets read it
    (rovib_corrections): delta_mhz if given, else vpt2_delta_b(alpha_sum_mhz);
    None without either."""
    from backend.spectral.correction_models import vpt2_delta_b  # pylint: disable=import-outside-toplevel
    if "delta_mhz" in entry:
        return float(entry["delta_mhz"])
    if "alpha_sum_mhz" in entry:
        return vpt2_delta_b(float(entry["alpha_sum_mhz"]))
    return None


def assign_table_to_geometry(table, table_coords_ang, coords_ang, isotopologues,
                             notes=None):
    """The held table with each species' A/B/C entries on the constants their
    axes have at ``coords_ang`` (see the note above).

    Returns ``(table, moved)``: a new table (entries for species that do not
    move are the input's own objects; the input is not changed) and
    ``{species: {label: table label it now takes}}`` for the species whose
    labels moved. Species need all three labels in the table and distinct
    moments at the table's geometry; others are left alone. A species left
    alone only because its table lacks a label, whose axes are nonetheless
    ordered differently here (rigidly), is named in ``notes`` (a list, if
    given): its entries stay on their labels, which is the defect this
    corrects.
    """
    x_t = np.asarray(table_coords_ang, dtype=float)
    x_c = np.asarray(coords_ang, dtype=float)
    out = dict(table)
    moved: dict = {}
    if x_t.shape != x_c.shape or not (np.all(np.isfinite(x_t)) and np.all(np.isfinite(x_c))):
        return out, moved
    labels = ("A", "B", "C")
    for iso in isotopologues:
        name = str(iso.get("name", "iso"))
        comps = table.get(name)
        masses = iso.get("masses")
        if not comps or masses is None:
            continue
        m = np.asarray(masses, dtype=float)
        if m.size != x_t.shape[0]:
            continue
        r_t, _I_t, ev_t, V_t = _principal_axes(x_t, m)
        if np.min(np.diff(ev_t)) < _AXIS_DEGENERATE_REL * max(float(np.mean(ev_t)), 1e-12):
            continue
        r_c, I_c, _ev_c, _V_c = _principal_axes(x_c, m)
        # Rotation taking the table geometry onto the current one (mass-
        # weighted Kabsch, proper rotation): r_t @ R ~ r_c.
        H = (m[:, None] * r_t).T @ r_c
        U, _s, Wt = np.linalg.svd(H)
        d = np.sign(np.linalg.det(U @ Wt)) or 1.0
        R = U @ np.diag([1.0, 1.0, d]) @ Wt
        axes = R.T @ V_t                      # the table's a, b, c axes, now
        moments = np.einsum("ak,ab,bk->k", axes, I_c, axes)
        if np.any(moments <= 0.0):
            continue
        b_e = _INERTIA_TO_MHZ / moments
        delta = [(_entry_delta(comps[k]) if k in comps else None) for k in labels]
        if any(d is None for d in delta):
            if notes is not None and not np.array_equal(np.argsort(-b_e, kind="stable"), np.arange(3)):
                notes.append(name)
            continue
        order = np.argsort(-(b_e - np.asarray(delta, dtype=float)), kind="stable")
        if np.array_equal(order, np.arange(3)):
            continue
        out[name] = {**comps, **{labels[i]: comps[labels[k]] for i, k in enumerate(order)}}
        moved[name] = {labels[i]: labels[k] for i, k in enumerate(order) if i != k}
    return out, moved


def describe_moved(moved):
    """One line per species in ``assign_table_to_geometry``'s ``moved``."""
    return [f"{name}: its principal axes are ordered differently here than at the "
            f"correction level's minimum; "
            + ", ".join(f"{lbl} takes the {src} correction" for lbl, src in sorted(mp.items()))
            + "."
            for name, mp in moved.items()]


# ── Correction self-consistency ──────────────────────────────────────────────
#
# alpha is expanded about the quantum minimum x_QM and then frozen, but the
# joint objective exists to move the geometry OFF x_QM -- the spectra pull it
# towards the true equilibrium. So the frozen correction is applied at a
# geometry it was never expanded about, and alpha is not flat in between.
#
# Measured on water at B3LYP/cc-pVTZ, force field held fixed and only the
# expansion point moved:
#
#     d(correction)/dr      A +273.5   B  +42.1   C  +16.4  MHz per mA
#     d(correction)/dtheta  A -2266.9  B +341.6   C   -9.9  MHz per deg
#
# and the optimiser moves -2.97 mA, which is worth -787 MHz on A. Against a
# correction error of +2825 MHz that is 28% of the gap -- the same order as
# the force-field-quality floor, and unlike that floor it costs two alpha
# evaluations rather than a correlated force field.
#
# Two things make this cheap. The optimiser travels essentially one direction,
# so a DIRECTIONAL derivative suffices and the cost is two alpha evaluations
# whatever the molecule's size, rather than the 2(3N-6) a full gradient would
# need. And the extrapolated table is an ordinary correction table with
# shifted alpha_sum_mhz, so every consumer -- parse_correction_table, the
# optimiser, the geomeTRIC bridge -- is untouched.
#
# What is NOT done here, deliberately: alpha is not recomputed AT the fitted
# geometry. VPT2 expands about a stationary point, and the fitted geometry is
# not one; a Hessian there carries a residual gradient that contaminates the
# normal-mode analysis at first order. Here the expansion stays at x_QM and
# only the SLOPE is measured off-stationary, so that contamination enters the
# final correction multiplied by the displacement -- second order rather than
# first.

#: Largest displacement the first-order extrapolation is trusted over, in
#: Angstrom. Beyond it the table is left alone.
#:
#: This is a validity limit, not a tuning knob: alpha(x) is expanded to first
#: order, so it is only good while the displacement is small, and nothing in
#: the derivation says what "small" is. Measured across 12 molecule/level
#: pairs, the answer changes sign around here -- mean bond error -7% for
#: displacements under 20 mA (n=4) against +61% over it (n=8), and every one
#: of the three worst regressions (water at 60 mA +285%, ozone at 30 mA +141%,
#: isocyanic acid at 324 mA +108%) is on the far side.
#:
#: The number is where the measured evidence turns, on 12 points, so treat it
#: as a guard rail rather than a calibrated constant. The principle behind it
#: -- a first-order expansion stops being valid at some displacement -- is not
#: in doubt; only the exact crossing point is.
_MAX_TRACK_DISTANCE_ANG = 0.020

#: How alpha is carried from the quantum minimum to the fitted geometry.
#:
#:   "direct"    -- rebuild the table AT the fitted geometry. One alpha
#:                  evaluation, and no extrapolation at all: it is the wanted
#:                  quantity rather than an approximation to it.
#:   "linear"    -- first order from the slope measured at +-step/2. Two alpha
#:                  evaluations, and it predicts at a distance twice the
#:                  sampled half-width, so it extrapolates.
#:   "quadratic" -- second order from those same points plus the centre. Same
#:                  two evaluations as "linear"; less truncation error.
#:
#: On "direct" and VPT2's stationary-point requirement: adding a linear term
#: to a potential moves its minimum without changing ANY derivative of order
#: two or higher. So the Hessian and cubic constants at the fitted geometry
#: are exactly those of a surface that IS stationary there, and the alpha
#: built from them is that surface's alpha -- a molecule whose equilibrium is
#: our best estimate of the true one, carrying the best force constants we
#: have. What the gradient does affect is the rotation/vibration separation,
#: which is why "direct" additionally checks that the mode count held.
#:
#: MEASURED, 9 molecules at HF/6-31G with the distance gate off, displacements
#: 15-324 mA, against the untracked fit:
#:
#:                    mean bond   median bond   median angle   alpha evals
#:     linear            +24%        -2.0%         +20.5%           2
#:     direct             -9%        -4.2%          +9.6%           1
#:     quadratic         -14%        -2.3%         +12.5%           2
#:
#: The mean is carried almost entirely by isocyanic acid at 324 mA, where
#: linear blows up (+108%) while direct (-23%) and quadratic (-45%) beat the
#: untracked fit. Drop that one molecule and all three land within 1% of each
#: other, so the mean overstates the difference badly. The medians are the
#: honest summary, and on them "direct" wins on both bond and angle while
#: costing half what the other two cost.
#:
#: So "direct" is the default: best median on both measures, cheapest, and the
#: only one that is the wanted quantity rather than an approximation to it.
#: "quadratic" is better when the displacement is large, though that rests on
#: a single molecule. "linear" is kept because measurements on file were made
#: with it, not because it is recommended -- "direct" beats it on every
#: measure at half the cost.
#:
#: What none of them fix: every scheme makes the mean angle WORSE at this
#: level, and the two best-determined molecules (water at 0.38 mA, ozone at
#: 1.66) degrade under all three. At B3LYP/cc-pVTZ, where displacements are
#: 4-20 mA rather than 15-324, linear improved water's angle by 33% and
#: ozone's by 85%. The level of theory matters more than the scheme does.
_SCHEMES = ("direct", "linear", "quadratic")

#: Fraction of the applied shift carried as added uncertainty. The shift is a
#: first-order estimate whose remainder is the second-order term; measured on
#: water that term is 126 MHz against a 787 MHz shift, i.e. 16%, so 25% is
#: that rounded up rather than a free parameter.
_SLOPE_SIGMA_FRACTION = 0.25


def _as_flat_direction(direction, n_atoms):
    """Normalise a direction given as (N,3) or (3N,) to a unit (N,3) array."""
    vec = np.asarray(direction, dtype=float).reshape(n_atoms, 3)
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0:
        raise ValueError("direction has zero length")
    return vec / norm, norm


def alpha_directional_derivative(
    hessian_fn,
    coords_ang,
    isotopologues,
    direction,
    step_ang: float | None = None,
    base_table=None,
    **table_kw,
):
    """d(alpha_sum)/ds along one Cartesian direction, in MHz per Angstrom.

    ``direction`` is a displacement, shaped (N,3) or (3N,); its length is used
    as the step unless ``step_ang`` overrides it. The derivative is a central
    difference about ``coords_ang``, so two correction tables are built --
    independent of how many atoms or isotopologues are involved.

    Returns ``(slopes, info)`` where ``slopes[iso_name][component]`` is the
    slope in MHz per Angstrom. A component is present only if both displaced
    tables produced it, so anything the nonconvergent policy dropped on either
    side is simply absent and the caller leaves it unshifted.

    Pass ``base_table`` -- alpha at ``coords_ang`` itself -- to also get the
    second derivative in ``info["curvatures"]``, in MHz per Angstrom squared.
    The two displaced points plus the centre are three points on a line, which
    is exactly enough for a curvature, so this costs no extra quantum
    chemistry: it reuses evaluations the first derivative already paid for.
    """
    coords = np.asarray(coords_ang, dtype=float)
    unit, length = _as_flat_direction(direction, coords.shape[0])
    step = float(step_ang) if step_ang is not None else length
    if step <= 0.0:
        raise ValueError("step_ang must be positive")

    half = 0.5 * step
    plus = coords + half * unit
    minus = coords - half * unit
    table_plus, _ = build_correction_table_from_hessian(
        hessian_fn(plus), plus, isotopologues, hessian_fn=hessian_fn, **table_kw)
    table_minus, _ = build_correction_table_from_hessian(
        hessian_fn(minus), minus, isotopologues, hessian_fn=hessian_fn, **table_kw)

    slopes: dict = {}
    for name, entries_plus in table_plus.items():
        entries_minus = table_minus.get(name, {})
        for comp, spec_plus in entries_plus.items():
            spec_minus = entries_minus.get(comp)
            if spec_minus is None:
                continue
            d = (float(spec_plus["alpha_sum_mhz"])
                 - float(spec_minus["alpha_sum_mhz"])) / step
            slopes.setdefault(name, {})[comp] = d

    curvatures: dict = {}
    if base_table is not None:
        # Central second difference over the same three points. The displaced
        # ones sit at +-step/2, so the interval is step/2, not step.
        half_sq = (0.5 * step) ** 2
        for name, entries_plus in table_plus.items():
            entries_minus = table_minus.get(name, {})
            entries_zero = base_table.get(name, {})
            for comp, spec_plus in entries_plus.items():
                spec_minus, spec_zero = entries_minus.get(comp), entries_zero.get(comp)
                if spec_minus is None or spec_zero is None:
                    continue
                curvatures.setdefault(name, {})[comp] = (
                    float(spec_plus["alpha_sum_mhz"])
                    - 2.0 * float(spec_zero["alpha_sum_mhz"])
                    + float(spec_minus["alpha_sum_mhz"])) / half_sq

    return slopes, {"step_ang": step, "direction_unit": unit,
                    "curvatures": curvatures or None}


def extrapolate_correction_table(
    table,
    slopes,
    distance_ang: float,
    curvatures=None,
    slope_sigma_fraction: float = _SLOPE_SIGMA_FRACTION,
):
    """A correction table moved along the measured slope by ``distance_ang``.

    The result is an ordinary correction table -- same keys, same schema -- so
    it drops straight into anything that already consumes one. Components with
    no measured slope are copied through unchanged.

    sigma grows by ``slope_sigma_fraction`` of the applied shift, in
    quadrature: the shift is first order and its remainder is the second-order
    term, which the extrapolation does not model.
    """
    out: dict = {}
    shifted = 0
    for name, entries in table.items():
        new_entries: dict = {}
        for comp, spec in entries.items():
            new_spec = dict(spec)
            slope = slopes.get(name, {}).get(comp)
            if slope is not None:
                shift = float(slope) * float(distance_ang)
                if curvatures is not None:
                    curv = curvatures.get(name, {}).get(comp)
                    if curv is not None:
                        shift += 0.5 * float(curv) * float(distance_ang) ** 2
                new_spec["alpha_sum_mhz"] = float(spec["alpha_sum_mhz"]) + shift
                sigma = float(spec.get("sigma_mhz", 0.0) or 0.0)
                # The table's sigma is on the correction (0.5*alpha_sum), so
                # the shift is halved to match before going into quadrature.
                extra = abs(0.5 * shift) * float(slope_sigma_fraction)
                new_spec["sigma_mhz"] = float(np.hypot(sigma, extra))
                note = str(spec.get("notes", "") or "")
                new_spec["notes"] = (
                    f"{note}; expansion point tracked {1000 * distance_ang:+.2f} mA "
                    f"to the fitted geometry ({shift:+.1f} MHz on alpha)").lstrip("; ")
                shifted += 1
            new_entries[comp] = new_spec
        out[name] = new_entries
    return out, {"components_shifted": shifted,
                 "distance_ang": float(distance_ang)}


def self_consistent_correction_table(
    hessian_fn,
    coords_ang,
    isotopologues,
    fit_fn,
    passes: int = 2,
    scheme: str = "direct",
    min_step_ang: float = 1e-4,
    max_distance_ang: float | None = None,
    slope_sigma_fraction: float = _SLOPE_SIGMA_FRACTION,
    **table_kw,
):
    """Correction table whose expansion point follows where the fit lands.

    ``fit_fn(table) -> coords`` runs the caller's fit and returns the fitted
    geometry; everything else is handled here. The loop is:

      1. Build the table at ``coords_ang`` -- the quantum stationary point.
      2. Fit, and see how far the fit moved.
      3. Measure d(alpha)/ds along that displacement (two alpha evaluations,
         once -- the direction barely changes between passes).
      4. Re-extrapolate the ORIGINAL table by the new distance and fit again.

    Step 4 always extrapolates from the table built at the stationary point,
    never from the previous extrapolation, so error does not compound across
    passes and the VPT2 expansion stays where it is allowed to be.

    Two passes is the default because the second-order term is small: on water
    the first pass shifts A by -787 MHz and the induced re-fit is worth +126
    MHz, so a third pass would move A by ~20 MHz.

    Returns ``(table, info)``; ``info["geometries"]`` is the fitted geometry
    after each pass, so the caller can check it converged rather than assume.
    """
    if passes < 1:
        raise ValueError("passes must be at least 1")
    scheme = str(scheme).strip().lower()
    if scheme not in _SCHEMES:
        raise ValueError(f"Unknown scheme '{scheme}'. Valid: {sorted(_SCHEMES)}")
    if max_distance_ang is None:
        # The gate contains truncation error, so it belongs to the schemes that
        # extrapolate. "direct" does not, and measurement agrees: across the 9
        # molecules its outcome correlates with displacement at only -0.17,
        # against -0.94 with how good the untracked fit already was. Gating it
        # on distance would be gating on the wrong variable -- and it is the
        # scheme that came through 324 mA intact.
        max_distance_ang = (float("inf") if scheme == "direct"
                            else _MAX_TRACK_DISTANCE_ANG)
    coords = np.asarray(coords_ang, dtype=float)
    base_table, base_info = build_correction_table_from_hessian(
        hessian_fn(coords), coords, isotopologues, hessian_fn=hessian_fn, **table_kw)

    table = base_table
    slopes: dict | None = None
    curvatures: dict | None = None
    skipped: float | None = None
    unstable: tuple | None = None
    n_vib_base = int(base_info.get("n_vib", 0))
    geometries: list = []
    distances: list = []
    for _ in range(passes):
        fitted = np.asarray(fit_fn(table), dtype=float)
        geometries.append(fitted)
        step = fitted - coords
        distance = float(np.linalg.norm(step))
        distances.append(distance)
        if distance < float(min_step_ang):
            break
        if distance > float(max_distance_ang):
            # Too far for a first-order model. Leaving the table alone is the
            # conservative failure: it gives back exactly the untracked answer
            # rather than a correction extrapolated past where it was measured.
            skipped = float(distance)
            table = base_table
            break
        if scheme == "direct":
            # One alpha evaluation, at the geometry the answer is used at.
            candidate, cand_info = build_correction_table_from_hessian(
                hessian_fn(fitted), fitted, isotopologues,
                hessian_fn=hessian_fn, **table_kw)
            n_vib_here = int(cand_info.get("n_vib", 0))
            if n_vib_here < n_vib_base:
                # The surface lost a mode between the two geometries, so the
                # fitted point is past where this force field is a minimum at
                # all. Fall back rather than trust an alpha built on it.
                unstable = (n_vib_base, n_vib_here)
                table = base_table
                break
            table = candidate
        else:
            if slopes is None:
                slopes, deriv_info = alpha_directional_derivative(
                    hessian_fn, coords, isotopologues, step,
                    base_table=(base_table if scheme == "quadratic" else None),
                    **table_kw)
                curvatures = deriv_info.get("curvatures")
            table, _ = extrapolate_correction_table(
                base_table, slopes, distance, curvatures=curvatures,
                slope_sigma_fraction=slope_sigma_fraction)

    info = dict(base_info)
    info.update({
        "self_consistent_passes": len(geometries),
        "geometries": geometries,
        "distances_ang": distances,
        "slopes": slopes,
        # Not None when the fit moved further than the expansion is good for,
        # in which case the table handed back is the untracked one.
        "skipped_beyond_ang": skipped,
        "max_distance_ang": float(max_distance_ang),
        "scheme": scheme,
        "curvatures": curvatures,
        #: (modes at the minimum, modes at the fitted geometry) when "direct"
        #: bailed out because the surface lost one; None otherwise.
        "unstable_modes": unstable,
    })
    return table, info
