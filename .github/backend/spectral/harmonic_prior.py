"""A fixed quadratic in place of the quantum surface, for the fit's prior only.

WHY. The joint fit's prior is the real electronic surface, tilted so that its
minimum carries bias-corrected bond lengths (:mod:`bond_offset_tilt`, D-273).
Near that minimum the surface is its harmonic expansion, and the fit moves the
geometry by a few mA, so a fixed quadratic may give the same answer. If it
does, the method is mixed estimation with the Hessian as the prior's
covariance, and following the real surface adds nothing; if it does not, the
real surface earns its cost. ``prior_surface: harmonic`` (opt-in; the default
"real" leaves every run exactly as before) answers that with one switch, for
the paper's ablation (backlog B16).

WHAT THIS DOES. Every energy, gradient and Hessian the FIT reads comes from

    E(x) = E_0 + g_0 . d + 1/2 d^T H_0 d,     d = A(x) - x_0   (bohr)

where x_0 is the tilted surface's minimum (the real minimum when no tilt
applies), E_0, g_0 and H_0 that surface's energy, gradient and Hessian there
(g_0 is the tilt refinement's leftover force, under 2e-4 Ha/bohr, with its
rigid part removed), and A(x) is x placed in x_0's Eckart frame: the centre
of mass moved onto x_0's, then the rotation that best overlays x on x_0 with
mass weights (Kabsch). The rotation makes E exactly invariant to rigid
motion, as a real surface is; for a linear x_0 the rotation about its axis
is undetermined and the smallest rotation is taken. The derivatives of A are
taken by central differences (it costs microseconds, no quantum work), so the
gradient and Hessian are those of E itself, consistent to about 1e-10.

At x_0 the gradient is g_0 and the Hessian H_0 up to terms of order g_0, so
the bowl agrees with the tilted surface to second order there; away from x_0
it differs by the surface's anharmonicity and by the curvature of the
internal coordinates, which is what the ablation measures.

WHAT STAYS. The vibrational corrections (the held correction table), the tilt
and its setup, and the reference minimum all come from the real surface, as
in a real-surface run; MolecularOptimizer._real_backend() unwraps this class
so nothing built for the data ever reads the bowl. The fit itself makes no
quantum call: the cost of the switch is one real Hessian at x_0 (none when
x_0 is the held minimum, whose Hessian the corrections already computed).
"""
from __future__ import annotations

import dataclasses

import numpy as np

from backend.quantum import ANG_TO_BOHR

#: Central-difference steps (A) for the Eckart placement's Jacobian and for
#: the Hessian from the gradient.
JACOBIAN_STEP_ANG = 1e-5
HESSIAN_STEP_ANG = 1e-4
#: A geometry whose second mass-weighted singular value is below this fraction
#: of the first is linear with numerical noise: a search leaves a linear
#: minimum's atoms slightly off its axis. The bent and planar molecules of the
#: reference sets are all far above it (test_harmonic_prior.py checks each).
LINEAR_TOL = 1e-3

SURFACES = ("real", "harmonic")


def resolve_surface(value) -> str:
    """``"real"`` (the default, also for None) or ``"harmonic"``."""
    if value is None:
        return "real"
    key = str(value).strip().lower()
    if key not in SURFACES:
        raise ValueError(f"prior_surface must be one of {', '.join(SURFACES)}; got {value!r}")
    return key


def _is_linear(c, w) -> bool:
    s = np.linalg.svd(np.sqrt(w)[:, None] * c, compute_uv=False)
    return bool(s[0] == 0.0 or s[1] <= LINEAR_TOL * s[0])


def _straightened(x_ang, masses):
    """``x`` on its axis exactly when it is linear up to noise, else ``x``.

    Off the axis by even 1e-8 A, a linear molecule's turn about its own axis
    counts as a rigid motion of its own, and projecting it out removes a real
    bend."""
    x = np.asarray(x_ang, dtype=float).reshape(-1, 3).copy()
    w = np.asarray(masses, dtype=float)
    c0 = w @ x / w.sum()
    c = x - c0
    if len(x) < 2 or not _is_linear(c, w):
        return x
    e = np.linalg.svd(np.sqrt(w)[:, None] * c)[2][0]
    return c0 + np.outer(c @ e, e)


def _minimal_rotation(u, e):
    """The smallest rotation taking unit vector u to unit vector e."""
    v = np.cross(u, e)
    c = float(np.dot(u, e))
    s = float(np.linalg.norm(v))
    if s < 1e-14:
        if c > 0:
            return np.eye(3)
        # Antiparallel: a half turn about any axis normal to e.
        a = np.eye(3)[int(np.argmin(np.abs(e)))]
        k = np.cross(e, a)
        k /= np.linalg.norm(k)
        return 2.0 * np.outer(k, k) - np.eye(3)
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K * ((1.0 - c) / s ** 2)


def eckart_place(x_ang, x0_ang, masses):
    """``x`` moved into ``x0``'s Eckart frame (mass-weighted best overlay)."""
    x = np.asarray(x_ang, dtype=float).reshape(-1, 3)
    x0 = np.asarray(x0_ang, dtype=float).reshape(-1, 3)
    w = np.asarray(masses, dtype=float)
    cx = w @ x / w.sum()
    c0 = w @ x0 / w.sum()
    a = x - cx
    b = x0 - c0
    if _is_linear(b, w):
        # Every rotation about x0's axis overlays equally well; take none.
        _, _, vt = np.linalg.svd(np.sqrt(w)[:, None] * b)
        e = vt[0]
        u = (w * (b @ e)) @ a
        n = float(np.linalg.norm(u))
        if n == 0.0:
            raise ValueError("eckart_place: no overlay is defined for this geometry")
        R = _minimal_rotation(u / n, e)
    else:
        M = (w[:, None] * a).T @ b
        U, S, Vt = np.linalg.svd(M)
        if S[1] <= 1e-10 * S[0]:
            raise ValueError("eckart_place: the geometry is linear but its reference is not")
        d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
        R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return a @ R.T + c0


def rigid_free_projector(x0_ang):
    """Orthogonal projector onto the Cartesian displacements of ``x0`` that
    are not rigid motions (unweighted: where a real surface's gradient lies)."""
    x = _straightened(x0_ang, np.ones(np.asarray(x0_ang).size // 3))
    c = x - x.mean(axis=0)
    rig = [np.tile(np.eye(3)[a], len(x)) for a in range(3)]
    rig += [np.cross(np.eye(3)[a], c).ravel() for a in range(3)]
    Q, s, _ = np.linalg.svd(np.array(rig).T, full_matrices=False)
    Q = Q[:, s > 1e-8 * s.max()]
    return np.eye(x.size) - Q @ Q.T


@dataclasses.dataclass
class Bowl:
    """The expansion: x_0 (A), E_0 (Ha), g_0 (Ha/bohr), H_0 (Ha/bohr^2), masses."""
    coords_ang: np.ndarray
    energy: float
    gradient_bohr: np.ndarray
    hessian_bohr: np.ndarray
    masses: np.ndarray

    @classmethod
    def from_surface(cls, coords_ang, energy, gradient_bohr, hessian_bohr, masses):
        """The bowl of a surface at ``coords_ang``: rigid parts removed from the
        gradient and Hessian (a real surface has none at a stationary point;
        what is left is numerical noise or the tilt's leftover torque). A
        linear molecule's centre is put on its axis exactly."""
        x0 = _straightened(coords_ang, masses)
        P = rigid_free_projector(x0)
        g = P @ np.asarray(gradient_bohr, dtype=float).ravel()
        H = np.asarray(hessian_bohr, dtype=float)
        H = P @ (0.5 * (H + H.T)) @ P
        return cls(x0, float(energy), g, 0.5 * (H + H.T), np.asarray(masses, dtype=float).copy())

    def as_dict(self) -> dict:
        return {"coords_ang": self.coords_ang.tolist(), "energy": self.energy,
                "gradient_bohr": self.gradient_bohr.tolist(), "hessian_bohr": self.hessian_bohr.tolist(),
                "masses": self.masses.tolist()}

    @classmethod
    def from_dict(cls, d) -> "Bowl":
        return cls(np.asarray(d["coords_ang"], dtype=float).reshape(-1, 3), float(d["energy"]),
                   np.asarray(d["gradient_bohr"], dtype=float).ravel(),
                   np.asarray(d["hessian_bohr"], dtype=float), np.asarray(d["masses"], dtype=float))

    def _d(self, x_ang):
        return (eckart_place(x_ang, self.coords_ang, self.masses) - self.coords_ang).ravel() * ANG_TO_BOHR

    def energy_at(self, x_ang) -> float:
        d = self._d(x_ang)
        return float(self.energy + self.gradient_bohr @ d + 0.5 * d @ (self.hessian_bohr @ d))

    def gradient_at(self, x_ang) -> np.ndarray:
        """dE/dx in Ha/bohr: the chain rule through the Eckart placement."""
        x = np.asarray(x_ang, dtype=float).reshape(-1, 3)
        d = self._d(x)
        f = self.gradient_bohr + self.hessian_bohr @ d          # dE/dd, Ha/bohr
        h = JACOBIAN_STEP_ANG
        flat = x.ravel()
        J = np.empty((flat.size, flat.size))
        for k in range(flat.size):
            e = np.zeros(flat.size)
            e[k] = h
            J[:, k] = (eckart_place((flat + e).reshape(x.shape), self.coords_ang, self.masses)
                       - eckart_place((flat - e).reshape(x.shape), self.coords_ang, self.masses)).ravel() / (2 * h)
        return J.T @ f

    def hessian_at(self, x_ang) -> np.ndarray:
        """d2E/dx2 in Ha/bohr^2, by central differences of gradient_at."""
        x = np.asarray(x_ang, dtype=float).reshape(-1, 3)
        flat = x.ravel()
        h = HESSIAN_STEP_ANG
        H = np.empty((flat.size, flat.size))
        for k in range(flat.size):
            e = np.zeros(flat.size)
            e[k] = h
            H[:, k] = (self.gradient_at((flat + e).reshape(x.shape))
                       - self.gradient_at((flat - e).reshape(x.shape))) / (2 * h * ANG_TO_BOHR)
        return 0.5 * (H + H.T)


class HarmonicBackend:
    """A quantum backend whose fit-facing surface is a :class:`Bowl`.

    ``run_gradient`` and ``run_hessian`` return the bowl's values and make no
    quantum call; everything else (``run_rovib``, the backend's settings) is
    the wrapped backend's. Like TiltedBackend it has no ``optimise``: a
    minimiser reached through this object would minimise the bowl.
    """

    def __init__(self, inner, bowl: Bowl):
        self._inner = inner
        self.bowl = bowl
        self.calls = {"gradient": 0, "hessian": 0}

    def __getattr__(self, name):
        if name in ("optimise", "run_hessians", "_inner"):
            raise AttributeError(name)
        return getattr(self._inner, name)

    def run_gradient(self, coords_ang):
        from backend.base_backend import GradientResult  # pylint: disable=import-outside-toplevel
        self.calls["gradient"] += 1
        return GradientResult(energy=self.bowl.energy_at(coords_ang),
                              gradient_bohr=self.bowl.gradient_at(coords_ang))

    def run_hessian(self, coords_ang):
        from backend.base_backend import HessianResult  # pylint: disable=import-outside-toplevel
        self.calls["hessian"] += 1
        return HessianResult(energy=self.bowl.energy_at(coords_ang),
                             gradient_bohr=self.bowl.gradient_at(coords_ang),
                             hessian_bohr=self.bowl.hessian_at(coords_ang))

    def run_rovib(self, coords_ang, isotopologues=None):
        return self._inner.run_rovib(coords_ang, isotopologues)


def build_bowl(real_backend, elems, held_coords_ang, held_hessian_bohr, tilt=None, tilt_minimum_ang=None):
    """The bowl a run fits on, and a report.

    ``real_backend`` is the fit level's real backend; ``held_coords_ang`` and
    ``held_hessian_bohr`` its minimum and Hessian there (what the held
    corrections were built from). With a tilt (``tilt``: the ``quantum_tilt``
    dict, ``tilt_minimum_ang``: the tilted minimum the refinement reached) the
    bowl is the tilted surface's expansion at the tilted minimum, which costs
    one real Hessian; without one it is the real surface's at the held
    minimum, which costs nothing.
    """
    from backend.spectral.bond_offset_tilt import tilt_terms  # pylint: disable=import-outside-toplevel
    from backend.torsion.torsion_average import _masses_from_elements  # pylint: disable=import-outside-toplevel
    masses = _masses_from_elements([str(e).strip().capitalize() for e in elems])
    info = {"surface": "harmonic"}
    if tilt is None:
        x0 = np.asarray(held_coords_ang, dtype=float).reshape(-1, 3)
        res = real_backend.run_gradient(x0)
        e, g, H = float(res.energy), np.asarray(res.gradient_bohr, dtype=float), np.asarray(held_hessian_bohr)
        info.update(centre="the real surface's minimum (no tilt)", real_hessians=0, real_gradients=1)
    else:
        if tilt_minimum_ang is None:
            raise ValueError("build_bowl: a tilted bowl needs the tilted minimum")
        x0 = np.asarray(tilt_minimum_ang, dtype=float).reshape(-1, 3)
        res = real_backend.run_hessian(x0)
        et, gt, Ht = tilt_terms(x0, tilt["pairs"], tilt["tau_ha_per_bohr"])
        e = float(res.energy) + et
        g = np.asarray(res.gradient_bohr, dtype=float).ravel() + gt
        H = np.asarray(res.hessian_bohr, dtype=float) + Ht
        info.update(centre="the tilted surface's minimum", real_hessians=1, real_gradients=0)
    bowl = Bowl.from_surface(x0, e, g, H, masses)
    info["leftover_gradient_ha_per_bohr"] = float(np.abs(bowl.gradient_bohr).max())
    return bowl, info
