"""(T-117) The offsets tilt with angles pinned too. Measure only.

Today's tilt (tilt_patch.py, mode tiltbw2) adds -sum_b tau_b r_b(x): its
minimum has x_c's bond lengths, but the angles relax on the tilted surface.
Here the linear term runs over bonds AND angles:

    E'(x) = E(x) - sum_q tau_q q(x),     q = bond lengths (bohr), angles (rad)
    g'    = g - B(x)^T tau
    H'    = H - sum_q tau_q d2q/dx2

with tau the least-squares solution of B(x_c)^T tau = g(x_c): one REAL
gradient at x_c. When the bonds and angles span the molecule's internal
directions (or the rest of g(x_c) is zero by symmetry, as out of plane in a
planar molecule), x_c is then exactly stationary on the tilted surface: bonds
at theory - offset, angles at x_c's (the theory's, as offset_corrected_geometry
holds them). The rest of g(x_c), if any, is reported (directions only a
dihedral reaches relax as today). Near-linear angles (> 175 deg at x_c) are
left out: their bend has no first derivative, and symmetry already holds it.

Bond second derivatives are analytic; an angle's are central differences of
its analytic first derivative (9 x 9 per angle, step 1e-5 bohr).

Monkeypatches PySCFBackend.run_gradient / run_hessian the same way as
tilt_patch (import AFTER hesscache_patch; never import both).
"""
import contextlib

import numpy as np

from backend.base_backend import GradientResult, HessianResult
from backend.quantum import ANG_TO_BOHR
from dev.pyscf_backend import PySCFBackend

STATE = {"pairs": [], "triples": [], "tau_b": np.zeros(0), "tau_a": np.zeros(0),
         "on": False, "inside": False, "calls": {"g": 0, "h": 0}}
LINEAR_DEG = 175.0
_FD = 1e-5


def set_tilt(pairs, triples, tau_b, tau_a):
    STATE["pairs"] = [(int(i), int(j)) for i, j in pairs]
    STATE["triples"] = [(int(i), int(j), int(k)) for i, j, k in triples]
    STATE["tau_b"] = np.asarray(tau_b, dtype=float)
    STATE["tau_a"] = np.asarray(tau_a, dtype=float)
    STATE["on"] = bool(np.any(STATE["tau_b"] != 0.0) or np.any(STATE["tau_a"] != 0.0))


@contextlib.contextmanager
def disabled():
    was = STATE["on"]
    STATE["on"] = False
    try:
        yield
    finally:
        STATE["on"] = was


def _bohr(coords_ang):
    return np.asarray(coords_ang, dtype=float).reshape(-1, 3) * ANG_TO_BOHR


def angle_and_grad(xi, xj, xk):
    """theta (rad) and d theta / d(xi, xj, xk) (9,), bohr."""
    u, v = xi - xj, xk - xj
    lu, lv = np.linalg.norm(u), np.linalg.norm(v)
    eu, ev = u / lu, v / lv
    c = float(np.clip(eu @ ev, -1.0, 1.0))
    th = float(np.arccos(c))
    s = np.sin(th)
    gi = (c * eu - ev) / (lu * s)
    gk = (c * ev - eu) / (lv * s)
    return th, np.concatenate([gi, -gi - gk, gk])


def angle_hess(xi, xj, xk):
    """d2 theta / d(xi,xj,xk)^2 (9 x 9) by central differences of the analytic gradient."""
    X = np.concatenate([xi, xj, xk])
    out = np.zeros((9, 9))
    for a in range(9):
        Xp, Xm = X.copy(), X.copy()
        Xp[a] += _FD
        Xm[a] -= _FD
        gp = angle_and_grad(Xp[0:3], Xp[3:6], Xp[6:9])[1]
        gm = angle_and_grad(Xm[0:3], Xm[3:6], Xm[6:9])[1]
        out[a] = (gp - gm) / (2 * _FD)
    return 0.5 * (out + out.T)


def q_terms(coords_ang, pairs, triples, second=True):
    """q (bonds bohr, angles rad), B = dq/dx (n_q x 3N), and (if second) the list
    of (atom indices, d2q block) per coordinate."""
    x = _bohr(coords_ang)
    n = x.shape[0]
    nq = len(pairs) + len(triples)
    q = np.zeros(nq)
    B = np.zeros((nq, 3 * n))
    blocks = []
    for k, (i, j) in enumerate(pairs):
        d = x[j] - x[i]
        rr = float(np.linalg.norm(d))
        u = d / rr
        q[k] = rr
        B[k, 3 * j:3 * j + 3] = u
        B[k, 3 * i:3 * i + 3] = -u
        if second:
            D = (np.eye(3) - np.outer(u, u)) / rr
            blocks.append(((i, j), np.block([[D, -D], [-D, D]])))
    for m, (i, j, k_) in enumerate(triples):
        row = len(pairs) + m
        th, g9 = angle_and_grad(x[i], x[j], x[k_])
        q[row] = th
        for slot, a in enumerate((i, j, k_)):
            B[row, 3 * a:3 * a + 3] += g9[3 * slot:3 * slot + 3]
        if second:
            blocks.append(((i, j, k_), angle_hess(x[i], x[j], x[k_])))
    return q, B, blocks


def tilt_terms(coords_ang):
    pairs, triples = STATE["pairs"], STATE["triples"]
    tau = np.concatenate([STATE["tau_b"], STATE["tau_a"]])
    q, B, blocks = q_terms(coords_ang, pairs, triples)
    n3 = B.shape[1]
    dE = -float(tau @ q)
    dg = -(B.T @ tau)
    dH = np.zeros((n3, n3))
    for t, (atoms, D) in zip(tau, blocks):
        idx = np.concatenate([np.arange(3 * a, 3 * a + 3) for a in atoms])
        dH[np.ix_(idx, idx)] -= t * D
    return dE, dg, dH


_orig_g = PySCFBackend.run_gradient
_orig_h = PySCFBackend.run_hessian


def _run_gradient(self, coords_ang):
    res = _orig_g(self, coords_ang)
    if not STATE["on"] or STATE["inside"]:
        return res
    STATE["calls"]["g"] += 1
    dE, dg, _ = tilt_terms(coords_ang)
    return GradientResult(energy=float(res.energy) + dE,
                          gradient_bohr=np.asarray(res.gradient_bohr, float).ravel() + dg)


def _run_hessian(self, coords_ang):
    if not STATE["on"] or STATE["inside"]:
        return _orig_h(self, coords_ang)
    STATE["inside"] = True          # a memo hit calls run_gradient: keep that one real
    try:
        res = _orig_h(self, coords_ang)
    finally:
        STATE["inside"] = False
    STATE["calls"]["h"] += 1
    dE, dg, dH = tilt_terms(coords_ang)
    return HessianResult(energy=float(res.energy) + dE,
                         gradient_bohr=np.asarray(res.gradient_bohr, float).ravel() + dg,
                         hessian_bohr=np.asarray(res.hessian_bohr, float) + dH)


PySCFBackend.run_gradient = _run_gradient
PySCFBackend.run_hessian = _run_hessian


def rigid_basis(coords_ang):
    x = np.asarray(coords_ang, dtype=float).reshape(-1, 3)
    c = x - x.mean(axis=0)
    n = x.shape[0]
    vecs = []
    for a in range(3):
        v = np.zeros((n, 3))
        v[:, a] = 1.0
        vecs.append(v.ravel())
    for a in range(3):
        e = np.zeros(3)
        e[a] = 1.0
        vecs.append(np.cross(e, c).ravel())
    Q, s, _ = np.linalg.svd(np.array(vecs).T, full_matrices=False)
    return Q[:, s > 1e-8 * s.max()]


def coordinates(mol, x_c):
    """The tilt's coordinates: every named bond pair, every named angle triple
    below LINEAR_DEG at x_c; returns pairs, bond names, triples, angle names, left-out angles."""
    pairs, bnames, triples, anames, linear = [], [], [], [], []
    for name, prs in mol.bonds.items():
        for i, j in prs:
            pairs.append((int(i), int(j)))
            bnames.append(name)
    x = _bohr(x_c)
    for name, trs in mol.angles.items():
        for i, j, k in trs:
            u, v = x[i] - x[j], x[k] - x[j]
            th = np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
            if th > LINEAR_DEG:
                linear.append(f"{name} {i}-{j}-{k} ({th:.1f})")
                continue
            triples.append((int(i), int(j), int(k)))
            anames.append(name)
    return pairs, bnames, triples, anames, linear


def choose_tau(grad_xc_bohr, x_c, pairs, triples):
    """Least-squares tau with B(x_c)^T tau = g(x_c); returns tau_b, tau_a and the
    part of g(x_c) the coordinates do not reach (max |.|, Ha/bohr, rigid motions removed)."""
    _, B, _ = q_terms(x_c, pairs, triples, second=False)
    g = np.asarray(grad_xc_bohr, dtype=float).ravel()
    # rcond 1e-3: on the planar x_c the coordinates' singular values split cleanly
    # (in-plane >= 0.12 of the largest, out-of-plane <= 1.2e-4, HF ketene); the near-null
    # out-of-plane combinations would otherwise take huge tau from SCF noise.
    tau, *_ = np.linalg.lstsq(B.T, g, rcond=1e-3)
    R = rigid_basis(x_c)
    P = np.eye(g.size) - R @ R.T
    resid = P @ (g - B.T @ tau)
    nb = len(pairs)
    return tau[:nb], tau[nb:], float(np.max(np.abs(resid))), float(np.max(np.abs(P @ g)))


def minimise_tilted(backend, x_start, hess_bohr, max_iter=25, gtol=2e-6):
    """Newton on the tilted surface from x_start: the real Hessian at x_start plus the
    tilt's own Hessian at each point, fresh tilted gradients. (coords, max|g'|, iterations)."""
    x = np.asarray(x_start, dtype=float).copy()
    R = rigid_basis(x_start)
    P = np.eye(x.size) - R @ R.T
    gmax = np.inf
    for it in range(max_iter):
        g = np.asarray(backend.run_gradient(x).gradient_bohr, dtype=float).ravel()
        gmax = float(np.max(np.abs(P @ g)))
        if gmax < gtol:
            return x, gmax, it
        _, _, dH = tilt_terms(x)
        Hp = P @ (0.5 * (hess_bohr + hess_bohr.T) + dH) @ P
        w, U = np.linalg.eigh(Hp)
        keep = np.abs(w) > 1e-6 * np.abs(w).max()
        step = -(U[:, keep] / w[keep]) @ (U[:, keep].T @ (P @ g))
        x = x + (step / ANG_TO_BOHR).reshape(x.shape)
    return x, gmax, max_iter
