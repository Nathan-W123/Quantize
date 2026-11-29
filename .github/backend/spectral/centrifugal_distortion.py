"""
Harmonic centrifugal-distortion (CD) constants from the Cartesian Hessian.

Uses first derivatives ∂B_K/∂Q_r (τ′ tensor) from the same finite-difference path as
:mod:`backend.spectral.harmonic_alpha`, then Watson A-reduction quartic relations
(Gordy & Cook, Watson 1968).

References:
  Watson, J. K. G.  Mol. Phys. 15 (1968) 479.
  Gordy, W.; Cook, R. L.  Microwave Molecular Spectra, 3rd ed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.spectral.cd_reduction import (
    reduction_from_tau,
    reduction_residual_mhz,
)

import numpy as np
from scipy import constants as _sc

_BOHR_TO_ANG = _sc.physical_constants["Bohr radius"][0] * 1e10
_HARTREE_J = _sc.physical_constants["Hartree energy"][0]
_AMU_SI = _sc.atomic_mass
_C_CM = _sc.c * 100
_ANG_M = 1e-10
_BOHR_M = _BOHR_TO_ANG * _ANG_M
_EIGVAL_TO_CM = np.sqrt(_HARTREE_J / (_AMU_SI * _BOHR_M**2)) / (2 * np.pi * _C_CM)
_ZPE_AMP = _sc.h / (8 * np.pi**2 * _C_CM * _AMU_SI * _ANG_M**2)
_INERTIA_TO_MHZ = _sc.h / (8 * np.pi**2 * _AMU_SI * _ANG_M**2) * 1e-6
_CM_TO_MHZ = _C_CM * 1e-6
_MHZ_TO_CM = 1.0 / _CM_TO_MHZ

#: Fractional accuracy of the numerical reduction plus a typical harmonic
#: force field. Set when water's worst fitted constant (DJK) was 36% out; since
#: T-111 (tau_abab) the worst is DK at 13.6% on the analytic PES, and at
#: B3LYP/6-31G(d) water's DJK and DK are 29% and 34% out and thiophene's within
#: 10%. Kept: one calibration molecule cannot set per-key widths (T-110).
_CD_REDUCTION_ACCURACY = 0.40

CD_NAMES = ("DJ", "DJK", "DK", "delta_J", "delta_K")


def rotational_constants_mhz(coords_ang, masses_amu) -> np.ndarray:
    """Principal A ≥ B ≥ C in MHz."""
    masses = np.asarray(masses_amu, dtype=float)
    coords = np.asarray(coords_ang, dtype=float)
    com = (masses[:, None] * coords).sum(0) / masses.sum()
    r = coords - com
    r2 = np.einsum("ia,ia->i", r, r)
    I = np.einsum("i,jk->jk", masses * r2, np.eye(3)) - np.einsum("i,ij,ik->jk", masses, r, r)
    eigvals = np.sort(np.linalg.eigvalsh(I))
    eigvals = np.where(eigvals > 1e-10, eigvals, np.inf)
    return _INERTIA_TO_MHZ / eigvals


def inertia_paf(coords_ang, masses_amu):
    """Return (eigvals, V_paf, coords_paf)."""
    masses = np.asarray(masses_amu, dtype=float)
    coords = np.asarray(coords_ang, dtype=float)
    com = (masses[:, None] * coords).sum(0) / masses.sum()
    r = coords - com
    r2 = np.einsum("ia,ia->i", r, r)
    I = np.einsum("i,jk->jk", masses * r2, np.eye(3)) - np.einsum("i,ij,ik->jk", masses, r, r)
    eigvals, V = np.linalg.eigh(I)
    return eigvals, V, r @ V


def is_linear(coords_ang, masses_amu, rel_tol: float = 1e-6) -> bool:
    """True when the smallest principal moment of inertia is negligible.

    Compared against the largest moment so the test is scale-free; a genuine
    linear molecule has I_a exactly zero up to rounding, while the smallest
    moment of any bent molecule is a finite fraction of the largest.
    """
    coords = np.asarray(coords_ang, dtype=float)
    if coords.shape[0] < 3:
        return True
    eigvals = np.sort(np.abs(inertia_paf(coords, masses_amu)[0]))
    if eigvals[-1] <= 0.0:
        return True
    return bool(eigvals[0] / eigvals[-1] < rel_tol)


#: compute_cd_constants with reduction "auto" takes the linear branch below
#: this I_min / I_max (looser than is_linear's default: a slightly bent linear
#: molecule put through the asymmetric-top reduction gave DJ ~1e11-1e13 MHz,
#: fluoroacetylene and HCN bent 0.5-3 deg, HF/6-31G). It is a per-geometry
#: test, so a fit must not rely on it: one whose geometry crosses it mid-way
#: would switch branches between a prediction and its finite-difference
#: steps (NaN in the Jacobian). The distortion rows pin the branch once per
#: isotopologue instead (SpectralEngine._cd_reduction, CD_LINEAR_PIN_OFF_AXIS_ANG).
CD_LINEAR_REL_TOL = 1e-3

#: SpectralEngine pins an isotopologue's distortion prediction as "linear"
#: when every isotopologue observes B alone (a linear molecule has no A and
#: C = B) and every atom of the first geometry predicted lies within this
#: many Angstrom of the molecule's axis. Measured: 20000 multistart-jittered
#: starts (0.03 A per coordinate) of HCN and fluoroacetylene reach 0.21 A;
#: every bent molecule in the reference set has an atom >= 0.44 A off its
#: axis (ozone; methyl hydrogens ~1.0 A, as in a methyl-capped symmetric
#: top). An inertia-ratio test failed both ways: HNCO (B and C observed)
#: and short B-only symmetric tops (CH3C#CCN, I_min/I_max ~1.3e-2) fell under
#: it. The B-alone test does most of the work: a bent molecule observed in B
#: alone with every atom within 0.4 A would be pinned linear (HNCO at its
#: HF/6-31G minimum is 0.33 A off-axis; its observed C keeps it out) -- state
#: cd_reduction for such a case.
CD_LINEAR_PIN_OFF_AXIS_ANG = 0.4


def rigid_mode_count(coords_ang, masses_amu) -> int:
    """Number of zero-frequency translation+rotation modes: 5 if linear else 6.

    Linear means every atom within LINEAR_OFF_AXIS_ANG of the smallest-moment
    principal axis (D-178). The rigid-mode projector of the fit
    (MolecularOptimizer._rigid_mode_projector), the posterior, normal modes
    and the harmonic alpha all count by this one rule; the distortion
    constants keep their own branch tests (CD_LINEAR_REL_TOL,
    CD_LINEAR_PIN_OFF_AXIS_ANG).
    """
    n_atoms = np.asarray(coords_ang, dtype=float).shape[0]
    if n_atoms < 2:
        return 3
    return 5 if max_off_axis_ang(coords_ang, masses_amu) <= LINEAR_OFF_AXIS_ANG else 6


#: A geometry whose atoms all lie within this many Angstrom of its
#: smallest-moment principal axis is linear for mode counting (D-178). The
#: projector used to need an exactly straight geometry (an SVD rank) and this
#: function I_min / I_max < 1e-6, so a C1 fit of fluoroacetylene ending
#: 2.6e-5 A off its axis kept six rigid modes and lost one of its two bends
#: (6.53 / 5.58 deg H-C-C, HF/6-31G). 0.01 A is 33x below HNCO's 0.33 A, the
#: least straight bent molecule in the reference sets (SO2 0.36 A is the
#: closest at its geometry); C1 fits of HCN and HCCF from jittered starts end
#: within 3e-5 A of their axis once refreshed at the answer, 1e-4 to 4.4e-3 A
#: before the refresh, and one unrefreshed HCN fit stopped 1.06e-2 A off
#: (counted bent, as the old rule did; scratchpad t85/n43/, t89/verify/).
#: The count steps at the threshold, so the harmonic alpha steps there too
#: (fluoroacetylene alpha_B -4.57 -> -13.72 MHz across 0.01 A): it stepped
#: as much at the old rule's threshold, which sat at 1e-3 to 7e-3 A.
LINEAR_OFF_AXIS_ANG = 0.01


def max_off_axis_ang(coords_ang, masses_amu) -> float:
    """Largest distance of an atom from the smallest-moment principal axis (through the COM)."""
    coords = np.asarray(coords_ang, dtype=float)
    if coords.shape[0] < 3:
        return 0.0
    _w, V, _r = inertia_paf(coords, masses_amu)
    masses = np.asarray(masses_amu, dtype=float)
    r = coords - (masses[:, None] * coords).sum(0) / masses.sum()
    a = V[:, 0]
    perp = r - np.outer(r @ a, a)
    return float(np.sqrt((perp * perp).sum(axis=1)).max())


def normal_modes(hess_bohr, masses_amu, n_rigid=6, min_eigval=1e-6):
    """Vibrational frequencies (cm⁻¹) and mass-weighted eigenvectors.

    ``n_rigid`` is the number of translation/rotation modes to discard. Pass 5
    for linear molecules (3N-5 vibrations); :func:`rigid_mode_count` derives it
    from the geometry. Leaving it at 6 for a linear molecule silently discards a
    real vibration -- for a diatomic, the only one.
    """
    masses = np.asarray(masses_amu, dtype=float)
    M_inv_sqrt = np.repeat(1.0 / np.sqrt(masses), 3)
    F_mw = hess_bohr * M_inv_sqrt[:, None] * M_inv_sqrt[None, :]
    eigenvalues, L = np.linalg.eigh(F_mw)
    sort_idx = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort_idx]
    L = L[:, sort_idx]
    vib_evals = eigenvalues[n_rigid:]
    L_vib = L[:, n_rigid:]
    pos_mask = vib_evals > min_eigval
    vib_evals = vib_evals[pos_mask]
    L_vib = L_vib[:, pos_mask]
    omega_cm = _EIGVAL_TO_CM * np.sqrt(vib_evals)
    return omega_cm, L_vib


def inertia_tensor_amu_ang2(coords_ang, masses_amu):
    """The full 3x3 inertia tensor in amu.A^2, centre of mass removed.

    ``inertia_paf`` diagonalises this; the off-diagonal elements it throws away
    are what ``inertia_mode_derivatives`` needs.
    """
    masses = np.asarray(masses_amu, dtype=float)
    r = np.asarray(coords_ang, dtype=float)
    r = r - (masses[:, None] * r).sum(0) / masses.sum()
    r2 = np.einsum("ia,ia->i", r, r)
    return (np.einsum("i,jk->jk", masses * r2, np.eye(3))
            - np.einsum("i,ij,ik->jk", masses, r, r))


def inertia_mode_derivatives(coords, masses, L_mw, fd_delta=0.02):
    """``a_r[r, xi, xi'] = dI_{xi xi'}/dQ_r`` in the EQUILIBRIUM principal frame.

    Units: amu^(1/2).A, since I is in amu.A^2 and Q_r in A.sqrt(amu).

    This is the quantity the engine was missing, and the reason it was missing
    is that ``rotational_constants_mhz`` returns only the sorted eigenvalues.
    Two separate pieces of physics need the off-diagonal elements that
    diagonalisation discards:

      * the harmonic contribution to alpha, whose second-order coefficient in
        Watson's expansion of mu = I^-1 is (3/4) mu a mu a mu and therefore sums
        over all xi', not just xi' = xi; and
      * the Kivelson-Wilson tau tensor, whose tau_abab, tau_bcbc and tau_caca
        components are built from a_r^{xi xi'} with xi' != xi.

    Differentiating a sorted principal value instead of the tensor element is
    not a small approximation. J_a, J_b and J_c are quantised in the Eckart
    frame fixed by the equilibrium geometry, and a vibrationally induced
    off-diagonal inertia element does not reorient those axes -- it enters the
    diagonal element of mu at second order. Following the instantaneous
    principal axes instead picks up eigenvalue repulsion,
    2 (a^{ab})^2 / (I_b - I_a), which is not a contribution to alpha at all.
    Measured on water it is the difference between a B correction 9852 MHz wrong
    and one 682 MHz wrong.

    The symmetry structure is a free check on the result: for a C2v XY2
    molecule the symmetric modes give a purely diagonal a_r and the
    antisymmetric stretch a purely off-diagonal one, to the precision of the
    finite difference.

    Central differences of a closed-form function of geometry, so Richardson
    extrapolation is safe and removes the O(h^2) truncation error -- the same
    argument ``bk_mode_derivatives`` makes for itself.
    """
    coords = np.asarray(coords, dtype=float)
    masses = np.asarray(masses, dtype=float)
    n_atoms = coords.shape[0]
    n_vib = L_mw.shape[1]
    _, v_paf, coords_paf = inertia_paf(coords, masses)

    def _at(disp):
        return inertia_tensor_amu_ang2(coords_paf + disp, masses)

    a = np.zeros((n_vib, 3, 3))
    for r in range(n_vib):
        # Cartesian displacement per unit Q_r, rotated into the principal frame.
        d = (L_mw[:, r].reshape(n_atoms, 3)
             / np.sqrt(masses[:, None])) @ v_paf

        def _first(h, _d=d):
            return (_at(h * _d) - _at(-h * _d)) / (2.0 * h)

        a[r] = (4.0 * _first(0.5 * fd_delta) - _first(fd_delta)) / 3.0
    return a


def bk_mode_derivatives(coords, masses, L_mw, omega_cm, fd_delta, B0_ref=None):
    """
    First and second derivatives of B_K w.r.t. each normal coordinate Q_r.

    Q_r is the mass-weighted normal coordinate in Å·√amu, which is the unit
    ``_ZPE_AMP`` is expressed in, so ⟨Q_r²⟩ = _ZPE_AMP / ω̃_r combines with these
    derivatives directly.

    Returns
    -------
    dB1 : (3, n_vib)  ∂B_K/∂Q_r  [MHz / (Å·√amu)]
    d2B : (3, n_vib)  ∂²B_K/∂Q_r²  [MHz / (Å·√amu)²]
    """
    N = coords.shape[0]
    n_vib = L_mw.shape[1]
    masses = np.asarray(masses, dtype=float)
    if B0_ref is None:
        B0_ref = rotational_constants_mhz(coords, masses)
    dB1 = np.zeros((3, n_vib))
    d2B = np.zeros((3, n_vib))
    for r in range(n_vib):
        # L_mw is the orthonormal mass-weighted eigenvector, so the Cartesian
        # displacement per unit Q_r is L/√m with coords already in Å. Scaling by
        # a Bohr→Å factor here would put Q in Bohr·√amu and break the pairing
        # with _ZPE_AMP.
        d_r = L_mw[:, r].reshape(N, 3) / np.sqrt(masses[:, None])

        def _diffs(h):
            B_plus = rotational_constants_mhz(coords + h * d_r, masses)
            B_minus = rotational_constants_mhz(coords - h * d_r, masses)
            return (
                (B_plus - B_minus) / (2.0 * h),
                (B_plus + B_minus - 2.0 * B0_ref) / (h * h),
            )

        # These are closed-form functions of geometry alone -- no quantum
        # chemistry, so no numerical noise -- which makes Richardson
        # extrapolation safe and removes the O(h^2) truncation error.
        d1_h, d2_h = _diffs(fd_delta)
        d1_half, d2_half = _diffs(0.5 * fd_delta)
        dB1[:, r] = (4.0 * d1_half - d1_h) / 3.0
        d2B[:, r] = (4.0 * d2_half - d2_h) / 3.0
    return dB1, d2B


def tau_prime_from_dB1_cm(dB1_cm: np.ndarray, omega_cm: np.ndarray = None) -> np.ndarray:
    """τ′_αβ [cm⁻¹] = −2 Σ_r (∂B_α/∂Q_r)(∂B_β/∂Q_r) / λ_r.

    From the Kivelson-Wilson result τ_αβγδ = −(ħ⁴/2) Σ_r a_r^αβ a_r^γδ /
    (I_α I_β I_γ I_δ λ_r); substituting a_r^αα = −I_α (∂B_α/∂Q_r)/B_α and
    B_α I_α = ħ²/2 collapses it to the form above.

    The 1/λ_r weighting is what makes τ an energy. ∂B/∂Q_r is cm⁻¹ per Å·√amu,
    so Σ_r (∂B/∂Q_r)² alone is cm⁻²/(Å²·amu) — not an energy — and dividing by
    λ_r [cm⁻¹/(Å²·amu)] restores cm⁻¹. Omitting it inflates τ by ~10⁵.

    Parameters
    ----------
    dB1_cm   : (3, n_vib)  ∂B_K/∂Q_r in cm⁻¹ per Å·√amu
    omega_cm : (n_vib,)    harmonic frequencies in cm⁻¹. Required; the default
                           of None is rejected rather than silently reproducing
                           the unweighted (dimensionally invalid) sum.

    NOTE: this is tau_aabb only. Watson's tau'_ab also needs 2 tau_abab
    (a != b), built from the off-diagonal inertia derivatives that dB/dQ cannot
    reach; compute_cd_constants uses watson_tau_prime_cm for that (N58). The
    linear-molecule branch, which needs tau_bbbb alone, still uses this.
    """
    if omega_cm is None:
        raise TypeError(
            "tau_prime_from_dB1_cm requires omega_cm: without the 1/lambda_r "
            "weighting the result is not an energy and is wrong by ~1e5."
        )
    omega = np.asarray(omega_cm, dtype=float)
    # λ_r in cm⁻¹/(Å²·amu): for V = ½λQ², ⟨V⟩₀ = ¼ω̃ and ⟨Q²⟩₀ = _ZPE_AMP/ω̃.
    lam = omega ** 2 / (2.0 * _ZPE_AMP)
    return -2.0 * np.einsum("Kr,Jr,r->KJ", dB1_cm, dB1_cm, 1.0 / lam, optimize=True)


def tau_tensor_cm(a_mode, inertia_amu_ang2, omega_cm) -> np.ndarray:
    """Full Kivelson-Wilson tau_{alpha beta gamma delta} in cm^-1, shape (3,3,3,3).

        tau_abgd = -2 C^2 sum_r a_r^{ab} a_r^{gd} / (I_a I_b I_g I_d lambda_r)

    ``tau_prime_from_dB1_cm`` computes the same thing collapsed to its diagonal
    block, by substituting a_r^{aa} = -I_a (dB_a/dQ_r)/B_a -- a substitution
    that exists only for alpha == beta. Everything off-diagonal was therefore
    structurally absent: tau_abab, tau_bcbc and tau_caca could not be produced
    at all, and those are the components that carry the asymmetry parameters a
    published fit reports.

    It is the same omission that was in the harmonic alpha term, for the same
    reason -- ``rotational_constants_mhz`` returns sorted eigenvalues, so any
    derivative built from it has already discarded the off-diagonal elements --
    and it is fixed with the same quantity, ``inertia_mode_derivatives``.

    The prefactor is not taken on trust. Requiring tau[K,K,J,J] to reproduce
    ``tau_prime_from_dB1_cm`` pins it against an expression that was already
    validated, which is what ``test_tau_tensor`` checks.
    """
    a = np.asarray(a_mode, dtype=float)
    inertia = np.asarray(inertia_amu_ang2, dtype=float)
    lam = np.asarray(omega_cm, dtype=float) ** 2 / (2.0 * _ZPE_AMP)
    c_cm = _INERTIA_TO_MHZ * _MHZ_TO_CM
    inv = np.where(inertia > 1e-12, 1.0 / np.where(inertia == 0.0, 1.0, inertia), 0.0)
    tau = -2.0 * c_cm ** 2 * np.einsum(
        "rab,rgd,r->abgd", a, a, 1.0 / lam, optimize=True)
    return tau * np.einsum("a,b,g,d->abgd", inv, inv, inv, inv, optimize=True)


def watson_tau_prime_cm(a_mode, inertia_amu_ang2, omega_cm) -> np.ndarray:
    """Watson's tau'_{ab} in cm^-1, the 3x3 matrix the reduction takes.

        tau'_aa = tau_aaaa,    tau'_ab = tau_aabb + 2 tau_abab   (a != b)

    The quartic Kivelson-Wilson operator 1/4 sum_abcd tau_abcd Pa Pb Pc Pd of an
    orthorhombic molecule is, up to terms quadratic in P that only shift A, B
    and C, 1/4 sum_ab tau'_ab Pa^2 Pb^2 -- the form ``cd_reduction`` reduces.
    The relation is not taken from a table: reducing the full 81-term operator
    built from Jx, Jy, Jz gives the same constants to 0.4% or better on water
    and thiophene (T-111, N58).

    compute_cd_constants used to hand the reduction tau_aabb alone, from
    dB_a/dQ_r, so the 2 tau_abab terms -- built from the off-diagonal inertia
    derivatives -- were missing. They carry the K-dependent constants: with
    them, B3LYP/6-31G(d) thiophene's S-reduced d2 goes -102% -> -2.7% from
    experiment and DJK -483% -> +9.6%, its A-reduced delta_K -102% -> -2.0%;
    water's delta_K changes sign to the measured one (-139% -> -69%).
    """
    tau = tau_tensor_cm(a_mode, inertia_amu_ang2, omega_cm)
    tp = np.empty((3, 3))
    for i in range(3):
        for k in range(3):
            tp[i, k] = tau[i, i, i, i] if i == k else tau[i, i, k, k] + 2.0 * tau[i, k, i, k]
    return tp


def tau_components_mhz(a_mode, inertia_amu_ang2, omega_cm) -> dict:
    """The determinable quartic tau parameters a published fit reports, in MHz.

    Keys ``tau_aaaa``/``tau_bbbb``/``tau_cccc`` (diagonal) and
    ``tau_abab``/``tau_bcbc``/``tau_caca`` (off-diagonal, previously
    uncomputable). These are reduction-free, which is what makes them the right
    thing to validate against: an A-reduced constant can only be compared to an
    A-reduced fit, while tau is just tau.
    """
    tau = tau_tensor_cm(a_mode, inertia_amu_ang2, omega_cm) * _CM_TO_MHZ
    return {
        "tau_aaaa": float(tau[0, 0, 0, 0]),
        "tau_bbbb": float(tau[1, 1, 1, 1]),
        "tau_cccc": float(tau[2, 2, 2, 2]),
        "tau_abab": float(tau[0, 1, 0, 1]),
        "tau_bcbc": float(tau[1, 2, 1, 2]),
        "tau_caca": float(tau[2, 0, 2, 0]),
    }


def watson_a_reduction_cd_from_tau_cm(tau_cm: np.ndarray) -> dict[str, float]:
    """
    Watson A-reduction quartic CD constants in cm⁻¹ (x,y,z = A,B,C principal axes).

    Maps to standard NIST labels: DJ=Δ_J, DJK=Δ_JK, DK=Δ_K, delta_J=δ_J, delta_K=δ_K.

    .. warning::
       This mapping does not reproduce published constants and should be treated
       as unvalidated. Checked against H2-16O with τ′ computed from the
       Hoy/Mills/Strey force field, it gives Δ_J with the wrong sign (τ′ is
       negative-definite by construction, so a positive-coefficient mapping
       cannot produce the positive Δ_J that essentially every molecule has) and
       δ_K roughly 40x the observed 41.05 MHz. Compare against the standard
       Watson (1977) / Gordy & Cook §8 relations before relying on these values.
       ``compute_cd_constants`` therefore reports 100% uncertainty, and
       ``fit_cd_constants`` defaults to off.
    """
    t = tau_cm
    DJ = (1.0 / 32.0) * (
        t[0, 0] + t[1, 1] + t[0, 1] + t[1, 0]
        + t[2, 2] + t[0, 2] + t[2, 0] + t[1, 2] + t[2, 1]
    )
    DJK = (1.0 / 8.0) * (t[2, 2] + t[2, 1] + t[2, 0])
    DK = t[2, 2] / 4.0
    delta_J = (1.0 / 4.0) * (t[2, 2] - t[2, 1] - t[2, 0])
    delta_K = 0.5 * (t[2, 2] - t[1, 1] - t[0, 0])
    return {
        "DJ": float(DJ),
        "DJK": float(DJK),
        "DK": float(DK),
        "delta_J": float(delta_J),
        "delta_K": float(delta_K),
    }


@dataclass
class CDConstants:
    """Watson A-reduction centrifugal distortion constants (MHz)."""

    DJ: float = 0.0
    DJK: float = 0.0
    DK: float = 0.0
    delta_J: float = 0.0
    delta_K: float = 0.0
    #: S-reduction's asymmetry parameters, where A uses delta_J and delta_K.
    #: Both sets are carried so a caller can see which reduction produced the
    #: numbers rather than having to infer it.
    d1: float = 0.0
    d2: float = 0.0
    reduction: str = "A"
    reduction_order: int = 4
    reduction_residual_mhz: float = 0.0
    #: Sextic-shaped parameters from the reduction, when order 6 was used.
    #: These describe the REDUCTION, not the molecule -- physical sextic
    #: constants need the cubic force field and this Hamiltonian is quartic.
    sextic: dict[str, float] = field(default_factory=dict)
    source: str = "harmonic_hessian"
    method: str = "harmonic_VR"
    sigma: dict[str, float] = field(default_factory=dict)
    notes: str = ""

    def as_dict(self) -> dict[str, float]:
        return {k: float(getattr(self, k)) for k in CD_NAMES}

    def vector(self) -> np.ndarray:
        return np.array([getattr(self, k) for k in CD_NAMES], dtype=float)



#: |kappa| above this is "near-symmetric" and takes the S reduction. Watson's
#: A reduction has a parameter combination that becomes indeterminate as a top
#: approaches symmetry, which is the whole reason S exists; 0.9 is the usual
#: place to draw it.
_KAPPA_NEAR_SYMMETRIC = 0.9


def reduction_for_asymmetry(abc_mhz) -> str:
    """"A" or "S" from Ray's asymmetry parameter.

    kappa = (2B - A - C) / (A - C), running from -1 (prolate) to +1 (oblate).

    Choosing by asymmetry rather than by how well each reduction reproduces the
    tau Hamiltonian's levels, which was the obvious thing to try and is wrong.
    A reduction can fit levels well with badly determined parameters -- that
    is exactly what ill-conditioning means -- so the fit residual says nothing
    about whether the constants are meaningful. (The water example that used
    to illustrate this, S 64 MHz against A 140, came from the tau_aabb-only
    Hamiltonian; with Watson's tau', T-111, the two are 99 and 102 MHz.)
    """
    a, b, c = (float(x) for x in abc_mhz)
    if abs(a - c) < 1e-12:
        return "S"
    kappa = (2.0 * b - a - c) / (a - c)
    return "S" if abs(kappa) >= _KAPPA_NEAR_SYMMETRIC else "A"


def compute_cd_constants(
    hess_bohr: np.ndarray,
    coords_ang: np.ndarray,
    masses_amu,
    min_freq_cm: float = 50.0,
    fd_delta: float = 0.05,
    sigma_fraction: float = 0.05,
    reduction: str = "auto",
    reduction_order: int = 4,
    with_residual: bool = True,
) -> CDConstants:
    """
    Harmonic CD constants from Hessian and equilibrium geometry.

    ``with_residual=False`` skips the reduction's representation residual
    (``reduction_residual_mhz`` comes back NaN). It is a diagnostic of the
    reduction and feeds no constant, but it costs a second reduction fit and
    two level calculations: half of every call. The distortion rows of a fit
    call this hundreds of times per fit (rows, their finite-difference
    Jacobian, the Gauss-Newton probes) and never read it.

    ``reduction`` is "A", "S" or "auto". Which one suits a molecule is a
    property of the molecule and not a house style: A is ill-conditioned for a
    near-symmetric top, which is the whole reason S exists. "auto" chooses by
    Ray's asymmetry parameter -- see :func:`reduction_for_asymmetry`, whose
    docstring records why choosing by level-fit residual instead is measurably
    wrong. This function was hardcoded to A until now, so every
    near-symmetric top got the wrong one.

    ``reduction_order`` is 4 or 6, and DEFAULTS TO 4 on evidence. The reduced
    form is fitted to the levels of the tau Hamiltonian, and at order 4 it
    cannot represent them exactly: on water's tau' (analytic PES) the misfit
    is 102 MHz in A and 99 in S. Adding the sextic-shaped terms takes those to
    49 and 60.

    That improvement does not reach the constants. Against water's
    experimental DJ/DJK/DK (analytic water PES, Watson's tau' including the
    tau_abab terms, T-111) the individual constants move by at most 0.5
    percentage points between orders:

        A-reduction      DJ      DJK      DK     residual
          order 4      +1.3%   +2.2%   -13.6%    102 MHz
          order 6      +0.9%   +2.7%   -13.4%     49 MHz

    So the residual is not the bottleneck. This is the same trap as choosing
    the reduction by residual, measured in the other direction: a better level
    fit is not a better constant. Order 6 stays available as a diagnostic on
    how much of the misfit is reduction-shaped. (Before T-111 the tau_abab
    terms were missing and DJK read -36%, delta_K the wrong sign.)

    What order 6 is NOT: physical sextic distortion constants. Those come from
    the cubic force field, and the Hamiltonian being reduced here is purely
    quartic, so these parameters describe the reduction rather than the
    molecule. They are reported as such and never written into a correction.

    Parameters
    ----------
    hess_bohr : (3N, 3N) Cartesian Hessian [Hartree/Bohr²]
    coords_ang : (N, 3) geometry [Å]
    masses_amu : (N,) masses [amu]
    """
    masses = np.asarray(masses_amu, dtype=float)
    coords = np.asarray(coords_ang, dtype=float)
    red_in = str(reduction or "auto").strip().upper()
    if ((red_in == "LINEAR" and coords.shape[0] >= 2)
            or (red_in == "AUTO" and coords.shape[0] >= 3
                and is_linear(coords, masses, rel_tol=CD_LINEAR_REL_TOL))):
        return _linear_cd_constants(hess_bohr, coords, masses, min_freq_cm, fd_delta,
                                    sigma_fraction)
    # Rigid motions projected out at THIS geometry. The distortion rows
    # evaluate trial geometries with a Hessian taken elsewhere, where the
    # rotation leaks into the vibrational eigenvectors; the off-diagonal
    # inertia derivatives (tau_abab) read a leaked rotation at first order,
    # where the diagonal block alone read it at second (T-111 review: water
    # 5.4 mA from its Hessian moved delta_K by 1e-2 MHz unprojected, against
    # 1e-12 before tau_abab). harmonic_alpha's projector is the one the alpha
    # path already uses for the same reason (D-52).
    from backend.spectral.harmonic_alpha import _project_rigid_mw  # pylint: disable=import-outside-toplevel
    omega_cm, L_mw = normal_modes(
        _project_rigid_mw(hess_bohr, coords, masses), masses,
        n_rigid=rigid_mode_count(coords, masses)
    )
    mask = omega_cm >= min_freq_cm
    omega_cm = omega_cm[mask]
    L_mw = L_mw[:, mask]
    if L_mw.shape[1] == 0:
        return CDConstants(
            notes="no vibrational modes above frequency cutoff",
            sigma={k: 1.0 for k in CD_NAMES},
        )

    B0_ref = rotational_constants_mhz(coords, masses)
    # Watson's tau', with the tau_abab terms (watson_tau_prime_cm). The
    # diagonal block alone (tau_prime_from_dB1_cm) left the K-dependent
    # constants wrong in sign or size at every level of theory (N58).
    inertia, _, _ = inertia_paf(coords, masses)
    a_mode = inertia_mode_derivatives(coords, masses, L_mw, fd_delta=fd_delta)
    tau_cm = watson_tau_prime_cm(a_mode, inertia, omega_cm)
    tau_mhz = tau_cm * _CM_TO_MHZ
    red = str(reduction or "auto").strip().upper()
    order = int(reduction_order)
    if red == "AUTO":
        red = reduction_for_asymmetry(B0_ref)
    cd_mhz = reduction_from_tau(B0_ref, tau_mhz, reduction=red, order=order)
    resid = (reduction_residual_mhz(B0_ref, tau_mhz, reduction=red, order=order)
             if with_residual else float("nan"))
    # Validated against H2-16O's measured constants on the analytic water PES:
    # DJ +38.1 vs +37.59, DK +841 vs +973.3, DJK -176.7 vs -172.9 (with the
    # tau_abab terms, T-111; before, DJK -235 and delta_K of the wrong sign).
    # Against thiophene (Orr 2021/2025, B3LYP/6-31G(d) Hessian) the S-reduced
    # DJ/DJK/d1/d2 are within -4.1/+9.6/-4.3/-2.7%. The 40% stays: one
    # calibration molecule cannot set per-key widths (T-110).
    sigma = {
        k: max(abs(v) * max(sigma_fraction, _CD_REDUCTION_ACCURACY), 0.01)
        for k, v in cd_mhz.items()
        if k not in ("A", "B", "C") and not k.startswith(("Phi", "phi", "H_", "h"))
    }
    return CDConstants(
        DJ=cd_mhz["DJ"],
        DJK=cd_mhz["DJK"],
        DK=cd_mhz["DK"],
        # A names its asymmetry parameters delta_J/delta_K and S names them
        # d1/d2; only one pair exists in any given reduction.
        delta_J=cd_mhz.get("delta_J", 0.0),
        delta_K=cd_mhz.get("delta_K", 0.0),
        d1=cd_mhz.get("d1", 0.0),
        d2=cd_mhz.get("d2", 0.0),
        reduction=red,
        reduction_order=order,
        reduction_residual_mhz=float(resid),
        sextic={k: float(v) for k, v in cd_mhz.items()
                if k.startswith(("Phi", "phi", "H_", "h"))},
        source="harmonic_hessian",
        method="harmonic_VR_numerical_reduction",
        sigma=sigma,
        notes=(
            f"Harmonic tau' -> Watson {red}-reduction, by numerical reduction "
            f"(backend.spectral.cd_reduction); representation residual "
            + (f"{resid:.2e} MHz" if with_residual else "not computed")
            + ". Validated against H2-16O."
        ),
    )


def _linear_cd_constants(hess_bohr, coords, masses, min_freq_cm, fd_delta, sigma_fraction):
    """A linear (or near-linear) molecule's one quartic constant, D, from the
    two perpendicular axes: D = -(tau'_bb + tau'_cc) / 8, which is -tau'_bb / 4
    at the linear geometry (where tau'_bb = tau'_cc) and stays smooth as the
    geometry bends -- fluoroacetylene 2.8873 -> 2.8905 kHz and HCN
    73.83 -> 74.09 kHz from linear to 5 deg (HF/6-31G). It is reported as DJ;
    DJK and DK do not exist for a linear molecule and are NaN, as are the
    asymmetry parameters. The a axis, along the molecule, takes no part: its
    rotational constant is infinite at the linear geometry and enormous when
    slightly bent, which is what broke the asymmetric-top path.
    """
    nan = float("nan")
    omega_cm, L_mw = normal_modes(hess_bohr, masses, n_rigid=5)
    mask = omega_cm >= min_freq_cm
    omega_cm, L_mw = omega_cm[mask], L_mw[:, mask]
    if L_mw.shape[1] == 0:
        return CDConstants(DJK=nan, DK=nan, delta_J=nan, delta_K=nan, d1=nan, d2=nan,
                           reduction="linear", sigma={"DJ": 1.0},
                           notes="linear molecule: no vibrational modes above frequency cutoff")
    B0_ref = rotational_constants_mhz(coords, masses)
    dB1_mhz, _ = bk_mode_derivatives(coords, masses, L_mw, omega_cm, fd_delta, B0_ref)
    tau = tau_prime_from_dB1_cm(dB1_mhz[1:3] * _MHZ_TO_CM, omega_cm) * _CM_TO_MHZ
    d = float(-(tau[0, 0] + tau[1, 1]) / 8.0)
    return CDConstants(
        DJ=d, DJK=nan, DK=nan, delta_J=nan, delta_K=nan, d1=nan, d2=nan,
        reduction="linear", reduction_order=4, reduction_residual_mhz=nan,
        source="harmonic_hessian", method="harmonic_VR_linear",
        sigma={"DJ": max(abs(d) * max(sigma_fraction, _CD_REDUCTION_ACCURACY), 0.01)},
        notes="Linear molecule: D only, reported as DJ (DJK, DK do not exist).",
    )


def build_cd_table_from_hessian(
    hess_bohr: np.ndarray,
    coords_ang: np.ndarray,
    isotopologues: list[dict],
    min_freq_cm: float = 50.0,
    fd_delta: float = 0.05,
    sigma_fraction: float = 0.05,
    reduction: str = "auto",
    reduction_order: int = 4,
) -> dict[str, CDConstants]:
    """One :class:`CDConstants` per isotopologue name."""
    table: dict[str, CDConstants] = {}
    for iso in isotopologues:
        name = str(iso.get("name", "iso"))
        masses = list(iso.get("masses", []))
        if not masses:
            continue
        table[name] = compute_cd_constants(
            hess_bohr,
            coords_ang,
            masses,
            # An isotopologue's own (stated, or pinned by the fit) reduction
            # first, so this table and the fitted rows quote the same thing.
            reduction=iso.get("cd_reduction") or reduction,
            reduction_order=reduction_order,
            min_freq_cm=min_freq_cm,
            fd_delta=fd_delta,
            sigma_fraction=sigma_fraction,
        )
    return table


def cd_observed_from_iso(iso: dict) -> tuple[dict[str, float], dict[str, float]]:
    """Parse ``cd_observed`` / ``cd_sigma`` blocks from an isotopologue dict."""
    obs_block = iso.get("cd_observed") or iso.get("centrifugal_distortion") or {}
    sig_block = iso.get("cd_sigma") or {}
    obs: dict[str, float] = {}
    sig: dict[str, float] = {}
    for k in CD_NAMES:
        if k in obs_block and obs_block[k] is not None:
            obs[k] = float(obs_block[k])
        if k in sig_block and sig_block[k] is not None:
            sig[k] = float(sig_block[k])
    return obs, sig
