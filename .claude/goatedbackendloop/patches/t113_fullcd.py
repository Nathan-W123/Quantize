"""T-113 prototype: distortion rows whose derivative follows the force field.

The fit's prediction is compute_cd_constants(H_ref, x) with H_ref the Hessian
set at x_ref (set_hessian_for_cd), held while x moves; SpectralEngine.
_cd_jacobian finite-differences that in x, so it is dC/dx at fixed H.

Here the prediction uses H(x) = H_ref + T . (x - x_ref), where T = dH/dx is a
Cartesian cubic force field held fixed, built once from the normal-mode cubic
(harmonic_alpha.normal_mode_hessian_derivatives: dH/dQ_r along the reference
modes, 2 n_vib Hessians) at x_T in the answer region:

    T[:, :, p] = sum_r dH/dQ_r * dQ_r/dx_p,   dQ_r/dx_p = L_mw[p, r] sqrt(m_p)
               = sum_r dH/dQ_r * D_ref[p, r] * m_p

(D_ref = L_mw / sqrt(m) is the displacement per unit Q). T annihilates rigid
motions (the modes are mass-weighted-orthogonal to them), as the aligned frame
the prediction is made in requires. With that, the unchanged finite-difference
_cd_jacobian differentiates C(H(x), x), i.e.

    dC/dx = dC/dx|_H + sum_ij dC/dH_ij dH_ij/dx,

and the value the objective sees and the Jacobian are consistent. At x_ref
(every Hessian refresh point) the prediction equals the held one.

Frames: T lives in x_T's frame; it is turned onto each H_ref's frame by the
same unweighted alignment cd_frame_coords uses.
"""
from __future__ import annotations

import numpy as np

import backend.spectral.spectral as SPM
from backend.spectral.centrifugal_distortion import compute_cd_constants
from backend.spectral.harmonic_alpha import normal_mode_hessian_derivatives

STATE = {"T": None, "xT": None, "on": False, "calls": 0}


def kabsch(p_coords, q_coords):
    """rot with rot @ (p - mean p) ~ (q - mean q), unweighted (cd_frame_coords' rule)."""
    p = p_coords - p_coords.mean(axis=0)
    q = q_coords - q_coords.mean(axis=0)
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def align(x, ref):
    rot = kabsch(x, ref)
    return (rot @ (x - x.mean(axis=0)).T).T + ref.mean(axis=0)


def cartesian_cubic(hessian_fn, x_T, H_T, masses_ref):
    nm = normal_mode_hessian_derivatives(hessian_fn, x_T, H_T, masses_ref)
    m_rep = np.repeat(np.asarray(masses_ref, float), 3)
    P = nm["D_ref"] * m_rep[:, None]                     # (3N, n_vib): dQ_r/dx_p
    T = np.einsum("rij,pr->ijp", nm["dH"], P, optimize=True)   # Ha/bohr^2 per A
    return T, nm


def hessian_at(H_ref, x_ref, x_al, T=None, x_T=None):
    """H_ref + T.(x_al - x_ref), T turned from x_T's frame onto x_ref's."""
    T = STATE["T"] if T is None else T
    x_T = STATE["xT"] if x_T is None else x_T
    rot = kabsch(x_T, x_ref)                     # x_T frame -> x_ref frame
    n = x_ref.shape[0]
    Rb = np.kron(np.eye(n), rot)
    dx = (np.asarray(x_al, float) - np.asarray(x_ref, float)).ravel()
    dH_T = np.tensordot(T, Rb.T @ dx, axes=([2], [0]))
    return np.asarray(H_ref, float) + Rb @ dH_T @ Rb.T


_orig_predict = SPM.SpectralEngine._predict_cd_for_iso


def _predict_following(self, iso, coords):
    if not STATE["on"] or self._hess_bohr_for_cd is None or self._hess_coords_for_cd is None:
        return _orig_predict(self, iso, coords)
    x = self.cd_frame_coords(coords)
    H = hessian_at(self._hess_bohr_for_cd, np.asarray(self._hess_coords_for_cd, float), x)
    STATE["calls"] += 1
    return compute_cd_constants(
        H, x, iso["masses"], reduction=self._cd_reduction(iso, coords),
        min_freq_cm=self._cd_min_freq_cm, fd_delta=self._cd_fd_delta,
        sigma_fraction=self._cd_sigma_fraction, with_residual=False)


def install(T, x_T):
    STATE.update(T=np.asarray(T, float), xT=np.asarray(x_T, float), on=True)
    SPM.SpectralEngine._predict_cd_for_iso = _predict_following
