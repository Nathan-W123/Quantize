"""
Point-group symmetry constraints for Cartesian geometry optimisation.

Usage
-----
    from symmetry import PointGroupSymmetry

    sym = PointGroupSymmetry("C2v", ["O", "H", "H"], initial_coords)
    print(sym.summary())

    # inside the optimisation step:
    dx_sym = sym.project_step(dx)        # remove symmetry-breaking part of step
    coords  = sym.symmetrize(coords)     # snap coordinates to symmetric subspace

Standard orientation expected (auto_orient=True will try to fix it automatically):
  Cnv        : principal axis (Cn) along +z; one off-axis atom in xz half-plane
  Cnh / Dnh  : same + horizontal mirror = xy plane
  Cs         : mirror plane = xy  (molecule lies in or near xy)
  Cinf_v     : molecular axis along +z
  Dinf_h     : molecular axis along +z, inversion centre at origin
"""

import re

import numpy as np
from typing import List, Optional, Tuple


# ── 3×3 symmetry-operation generators ────────────────────────────────────────

def _Cn_z(n: int, k: int = 1) -> np.ndarray:
    """Proper rotation by 2πk/n about z."""
    t = 2 * np.pi * k / n
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _sigma_v(phi: float) -> np.ndarray:
    """Vertical mirror plane containing z; normal to the plane is at phi+π/2 from x."""
    c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
    return np.array([[c2, s2, 0.], [s2, -c2, 0.], [0., 0., 1.]])


def _C2_perp(phi: float) -> np.ndarray:
    """C2 rotation about the in-plane axis at angle phi from x."""
    n = np.array([np.cos(phi), np.sin(phi), 0.])
    return 2 * np.outer(n, n) - np.eye(3)


def _Sn_z(n: int, k: int = 1) -> np.ndarray:
    """Improper rotation: Cn(z)^k followed by σh."""
    return _Cn_z(n, k) @ _SH


# ── module-level operation constants ─────────────────────────────────────────

_E   = np.eye(3)
_SH  = np.diag([1., 1., -1.])    # σh  (reflection in xy)
_SXZ = np.diag([1., -1., 1.])    # σv  (reflection in xz)
_SYZ = np.diag([-1., 1., 1.])    # σv' (reflection in yz)
_INV = np.diag([-1., -1., -1.])  # inversion i
_C2Z = _Cn_z(2)
_C2X = np.diag([1., -1., -1.])
_C2Y = np.diag([-1., 1., -1.])
_PI  = np.pi

# ── operation tables (standard orientation: principal axis along z) ───────────

_GROUP_OPS: dict = {
    # ── non-axial ──────────────────────────────────────────────────────────────
    "C1":  [_E],
    "Ci":  [_E, _INV],
    "Cs":  [_E, _SH],
    # ── pure rotation (Cn) ────────────────────────────────────────────────────
    "C2":  [_E, _C2Z],
    "C3":  [_E, _Cn_z(3, 1), _Cn_z(3, 2)],
    "C4":  [_E, _Cn_z(4, 1), _C2Z, _Cn_z(4, 3)],
    "C5":  [_E] + [_Cn_z(5, k) for k in range(1, 5)],
    "C6":  [_E] + [_Cn_z(6, k) for k in range(1, 6)],
    # ── pyramidal / conical (Cnv) ─────────────────────────────────────────────
    "C2v": [_E, _C2Z, _SXZ, _SYZ],
    "C3v": [_E, _Cn_z(3, 1), _Cn_z(3, 2),
             _sigma_v(0),           _sigma_v(2*_PI/3),  _sigma_v(4*_PI/3)],
    "C4v": [_E, _Cn_z(4, 1), _C2Z, _Cn_z(4, 3),
             _SXZ, _SYZ,
             _sigma_v(_PI/4),       _sigma_v(3*_PI/4)],
    "C5v": ([_E] + [_Cn_z(5, k) for k in range(1, 5)] +
             [_sigma_v(k * _PI/5)   for k in range(5)]),
    "C6v": ([_E] + [_Cn_z(6, k) for k in range(1, 6)] +
             [_sigma_v(k * _PI/6)   for k in range(6)]),
    # ── rotoreflection (Cnh) ──────────────────────────────────────────────────
    "C2h": [_E, _C2Z, _INV, _SH],
    "C3h": [_E, _Cn_z(3, 1), _Cn_z(3, 2), _SH,
             _Sn_z(3, 1),    _Sn_z(3, 2)],
    # ── dihedral (Dnh) ────────────────────────────────────────────────────────
    "D2h": [_E, _C2Z, _C2X, _C2Y, _INV, _SH, _SXZ, _SYZ],
    "D3h": [_E, _Cn_z(3, 1), _Cn_z(3, 2),
             _C2_perp(0),         _C2_perp(2*_PI/3),  _C2_perp(4*_PI/3),
             _SH,
             _Sn_z(3, 1),         _Sn_z(3, 2),
             _sigma_v(0),          _sigma_v(2*_PI/3),  _sigma_v(4*_PI/3)],
    "D4h": [_E, _Cn_z(4, 1), _C2Z, _Cn_z(4, 3),
             _C2_perp(0),     _C2_perp(_PI/2),
             _C2_perp(_PI/4), _C2_perp(3*_PI/4),
             _INV, _SH,
             _Sn_z(4, 1),    _Sn_z(4, 3),
             _SXZ, _SYZ,
             _sigma_v(_PI/4), _sigma_v(3*_PI/4)],
    "D6h": ([_E] + [_Cn_z(6, k) for k in range(1, 6)] +
             [_C2_perp(k * _PI/3)        for k in range(3)] +
             [_C2_perp(_PI/6 + k*_PI/3)  for k in range(3)] +
             [_INV, _SH,
              _Sn_z(6, 1), _Sn_z(6, 5),
              _Sn_z(3, 1), _Sn_z(3, 2)] +
             [_sigma_v(k * _PI/3)        for k in range(3)] +
             [_sigma_v(_PI/6 + k*_PI/3)  for k in range(3)]),
    # ── linear (handled separately) ───────────────────────────────────────────
    "Cinf_v": None,
    "Dinf_h": None,
}

# Groups whose principal axis is *perpendicular* to the molecular plane:
# PCA assigns the axis of minimum spread to z.
_PLANAR_PG = {"Cs", "C2h", "C3h", "D2h", "D3h", "D4h", "D6h"}

_ALIASES = {
    "C2V": "C2v", "C3V": "C3v", "C4V": "C4v", "C5V": "C5v", "C6V": "C6v",
    "C2H": "C2h", "C3H": "C3h",
    "D2H": "D2h", "D3H": "D3h", "D4H": "D4h", "D6H": "D6h",
    "CINF_V":  "Cinf_v", "CINFV":  "Cinf_v", "C*V":  "Cinf_v",
    "DINF_H":  "Dinf_h", "DINFH":  "Dinf_h", "D*H":  "Dinf_h",
}


def _normalize_pg(pg: str) -> str:
    """The table's own spelling of a point-group name, in any case ("cs",
    "c2v", "D2H"); a name it does not know comes back as given."""
    key = pg.strip()
    hit = _ALIASES.get(key.upper())
    if hit:
        return hit
    for name in _GROUP_OPS:
        if name.upper() == key.upper():
            return name
    return key


# ── orientation ──────────────────────────────────────────────────────────────

def _topological_axis(elements: List[str], c: np.ndarray) -> Optional[np.ndarray]:
    """
    Estimate the principal symmetry axis from element counts.

    Strategy: the minority-count element(s) are usually the apex/unique atoms
    (e.g. O in H₂O, N in NH₃, S in SO₂).  The axis points from the centroid
    of the majority atoms toward the centroid of the minority atoms.

    Returns a unit vector, or None if the result is degenerate or ambiguous.
    """
    from collections import Counter
    counts = Counter(elements)
    if len(counts) < 2:
        return None
    min_cnt = min(counts.values())
    max_cnt = max(counts.values())
    if min_cnt == max_cnt:
        return None   # all elements appear equally often — ambiguous

    mask = np.array([counts[e] == min_cnt for e in elements])
    c_apex = c[mask].mean(axis=0)
    c_base = c[~mask].mean(axis=0)
    axis = c_apex - c_base
    norm = float(np.linalg.norm(axis))
    if norm < 1e-6:
        return None   # apex is at the centroid of the base (e.g. B in BF₃)
    return axis / norm


def _line_axis(coords: np.ndarray, rel_tol: float = 1e-12) -> Optional[np.ndarray]:
    """The molecular line's direction when every atom lies on it (the two
    smaller spreads below rel_tol of the largest), else None."""
    c = coords - coords.mean(axis=0)
    w, evecs = np.linalg.eigh(c.T @ c)
    if w[2] <= 0.0 or w[1] > rel_tol * w[2]:
        return None
    return evecs[:, 2]


def _across_the_line(coords: np.ndarray, pg: str) -> Optional[np.ndarray]:
    """For a stated non-linear, non-planar group at an exactly linear
    geometry, a principal axis across the line, else None (the usual choice).

    On the line the usual choice (the largest spread) puts the principal axis
    along it: every atom then sits on the axis, the projection keeps them
    there, and a bent molecule stated C2v never leaves 180 degrees (B4(e)).
    Across the line the atoms the group exchanges are exchanged, and the bend
    is in the symmetric subspace. Every direction across is equivalent."""
    if pg in _PLANAR_PG:
        return None
    u = _line_axis(coords)
    if u is None:
        return None
    ref = np.array([1., 0., 0.]) if abs(u[0]) < 0.9 else np.array([0., 1., 0.])
    v = ref - np.dot(ref, u) * u
    return v / float(np.linalg.norm(v))


def _flat_axis(coords: np.ndarray, pg: str) -> Optional[np.ndarray]:
    """The thinnest direction (smallest spread), for a non-planar group with
    a 3-fold or higher axis (C3v, C3, C4v, C6v, ...), where a flat or nearly
    flat start's own 3-fold axis lies; None for others (planar groups already
    take this axis; a 2-fold axis lies in the plane of a flat molecule)."""
    if pg in _PLANAR_PG or _principal_order(pg) < 3:
        return None
    c = coords - coords.mean(axis=0)
    _, evecs = np.linalg.eigh(c.T @ c)
    return evecs[:, 0]


def _axis_from_pairing(raw_ops, perms, coords: np.ndarray, pg: str) -> Optional[np.ndarray]:
    """The axis of the rotation that best carries each atom onto its image
    under the group's principal C_n (the pairing found), by a least-squares
    (Kabsch) fit to the centred start; None without such an operation."""
    order = _principal_order(pg)
    if order < 2:
        return None
    k = next((k for k, R in enumerate(raw_ops) if np.allclose(R, _Cn_z(order))), None)
    if k is None:
        return None
    c = coords - coords.mean(axis=0)
    H = c.T @ c[list(perms[k])]
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(Vt.T @ U.T)))])
    rot = Vt.T @ D @ U.T
    w, v = np.linalg.eig(rot)
    axis = np.real(v[:, int(np.argmin(np.abs(w - 1.0)))])
    n = float(np.linalg.norm(axis))
    return None if n < 1e-12 else axis / n


def _on_a_rotation_axis(raw_ops, perms) -> bool:
    """Whether a proper rotation of the group maps every atom onto itself,
    which puts every atom on its axis: the projection then holds the
    molecule straight."""
    ident = np.eye(3)
    return any(np.linalg.det(R) > 0 and not np.allclose(R, ident)
               and list(perm) == list(range(len(perm)))
               for R, perm in zip(raw_ops, perms))


def _bend_axis(elements: List[str], coords: np.ndarray, pg: str) -> Optional[np.ndarray]:
    """For a non-planar group at a near-linear geometry, the direction of
    the bend: the apex-to-base vector (_topological_axis, unnormalised) less
    its part along the line, or, with no apex (HCCH: two of each element),
    the second spread. None otherwise, or when that leaves nothing.

    Near-linear: the second spread below 1.5e-2 of the largest (water bent to
    about 157 deg). A run's jittered starts from a straight one (0.03 A)
    reach 0.012 (158.5 deg, 1 in 20000 starts); bent starts whose usual
    orientation fails (104.5 deg with bonds 0.4-0.5 A apart, 150 and 155 deg)
    are refused, as before T-214, rather than projected onto the group.
    (T-215: a gate on the apex-to-base vector lying mostly along the line
    refused 446 of 2000 jittered starts, 164-179 deg.)"""
    if pg in _PLANAR_PG:
        return None
    u = _line_axis(coords, rel_tol=1.5e-2)
    if u is None:
        return None
    from collections import Counter
    counts = Counter(elements)
    c = coords - coords.mean(axis=0)
    if len(counts) < 2 or min(counts.values()) == max(counts.values()):
        _, evecs = np.linalg.eigh(c.T @ c)
        return evecs[:, 1]
    mask = np.array([counts[e] == min(counts.values()) for e in elements])
    t = c[mask].mean(axis=0) - c[~mask].mean(axis=0)
    t = t - np.dot(t, u) * u
    n = float(np.linalg.norm(t))
    return None if n < 1e-6 else t / n


def _orient_to_standard(
    elements: List[str],
    coords: np.ndarray,
    pg: str,
    z_vec: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Centre the molecule and rotate so the principal symmetry axis → z.

    Returns
    -------
    coords_std : (N, 3)   coordinates in the standard frame
    R          : (3, 3)   rotation  (coords_std = (coords − centroid) @ R.T)

    Axis-selection strategy
    -----------------------
    - Planar groups (Cs, C2h, C3h, Dnh): smallest PCA eigenvalue → z
      (normal to the molecular plane).
    - All others: try topological axis first (minority-element centroid →
      majority-element centroid; works for C2v, C3v, …), then fall back to
      the largest PCA eigenvalue.
    """
    centroid = coords.mean(axis=0)
    c = coords - centroid
    _, evecs = np.linalg.eigh(c.T @ c)   # eigenvalues ascending

    if z_vec is not None:
        z_vec = np.asarray(z_vec, dtype=float) / float(np.linalg.norm(z_vec))
    elif pg in _PLANAR_PG:
        # Normal to molecular plane = axis of minimum spread
        z_vec = evecs[:, 0]
    else:
        # Topology-based: works for C2v (O in H₂O), C3v (N in NH₃), etc.
        z_vec = _topological_axis(elements, c)
        if z_vec is None:
            # Fallback: largest PCA eigenvalue (works for linear-like molecules)
            z_vec = evecs[:, 2]

    # Build right-handed orthonormal frame with z_vec → z
    ref = np.array([1., 0., 0.]) if abs(z_vec[0]) < 0.9 else np.array([0., 1., 0.])
    x_vec = ref - np.dot(ref, z_vec) * z_vec
    x_vec /= np.linalg.norm(x_vec)
    y_vec = np.cross(z_vec, x_vec)
    R = np.vstack([x_vec, y_vec, z_vec])
    if np.linalg.det(R) < 0:
        R[0] = -R[0]

    c_rot = c @ R.T

    # Rotate about z so the first significantly off-axis atom lies in xz (y → 0)
    rho = np.hypot(c_rot[:, 0], c_rot[:, 1])
    if rho.max() > 1e-6:
        i_ref = int(np.argmax(rho))
        phi = np.arctan2(c_rot[i_ref, 1], c_rot[i_ref, 0])
        cp, sp = np.cos(-phi), np.sin(-phi)
        Rz = np.array([[cp, -sp, 0.], [sp, cp, 0.], [0., 0., 1.]])
        c_rot = c_rot @ Rz.T
        R = Rz @ R

    return c_rot, R


# ── permutation detection ─────────────────────────────────────────────────────

def _find_permutations(
    ops: List[np.ndarray],
    coords: np.ndarray,
    elements: List[str],
    tol: float,
) -> List[List[int]]:
    """
    For each 3×3 operation, find which atom index maps to which.
    Uses greedy nearest-neighbour matching restricted to same-element pairs.
    """
    n = len(elements)
    perms: List[List[int]] = []
    for R in ops:
        transformed = coords @ R.T
        perm = [-1] * n
        used: set = set()
        candidates = []
        for i in range(n):
            for j in range(n):
                if elements[i] == elements[j]:
                    d = float(np.linalg.norm(transformed[i] - coords[j]))
                    candidates.append((d, i, j))
        candidates.sort()
        for d, i, j in candidates:
            if perm[i] == -1 and j not in used and d < tol:
                perm[i] = j
                used.add(j)
        if -1 in perm:
            bad = [i for i in range(n) if perm[i] == -1]
            raise ValueError(
                f"Atom permutation detection failed under operation\nR =\n{np.round(R, 4)}\n"
                f"Unmatched atom indices: {bad}  (tol = {tol:.3f} Å).\n"
                f"Tip: increase tol, or verify the geometry is in standard orientation "
                f"(principal axis along z, one off-axis atom in xz plane)."
            )
        perms.append(perm)
    return perms


# ── 3N × 3N superoperator ────────────────────────────────────────────────────

def _superop(R: np.ndarray, perm: List[int]) -> np.ndarray:
    """Build the 3N×3N matrix for symmetry operation (R, perm)."""
    n = len(perm)
    S = np.zeros((3 * n, 3 * n))
    for i, j in enumerate(perm):
        # atom i is rotated by R and placed at atom j's position
        S[3*j:3*j+3, 3*i:3*i+3] = R
    return S


# ── equivalent-atom groups ────────────────────────────────────────────────────

def _equiv_groups(n: int, perms: List[List[int]]) -> List[List[int]]:
    """Union-find: collect atoms connected by any symmetry permutation."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for perm in perms:
        for i, j in enumerate(perm):
            pi, pj = find(i), find(j)
            if pi != pj:
                parent[pi] = pj

    groups: dict = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


# ── symmetry detection ────────────────────────────────────────────────────────

#: Displacement below which an operation counts as mapping the molecule onto
#: itself. Geometries out of a quantum-chemistry optimiser are symmetric to far
#: better than this; the tolerance is set by how distorted a *starting* geometry
#: may be and still be recognised.
DETECT_TOL_ANG = 0.05


def _rotation_matrix(axis, angle: float) -> np.ndarray:
    """Rotation by `angle` about `axis` (Rodrigues)."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    K = np.array([[0., -a[2], a[1]], [a[2], 0., -a[0]], [-a[1], a[0], 0.]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def _atom_permutation(coords_c, elements, R, tol) -> Optional[np.ndarray]:
    """Permutation induced by `R`, or None if it is not a symmetry of the molecule.

    `coords_c` must already be centred on the centroid: every symmetry operation
    fixes that point, because it permutes the atoms among themselves.
    """
    moved = coords_c @ R.T
    n = len(elements)
    perm = np.empty(n, dtype=int)
    for i in range(n):
        best_d, best_j = np.inf, -1
        for j in range(n):
            if elements[j] != elements[i]:
                continue
            d = float(np.linalg.norm(moved[i] - coords_c[j]))
            if d < best_d:
                best_d, best_j = d, j
        if best_j < 0 or best_d > tol:
            return None
        perm[i] = best_j
    # Nearest-match must be a bijection, or the "operation" merges two atoms.
    return perm if len(set(perm.tolist())) == n else None


def _unique_directions(vectors, tol: float = 1e-4) -> List[np.ndarray]:
    """Deduplicate to unit vectors, treating v and -v as one direction."""
    out: List[np.ndarray] = []
    for v in vectors:
        nrm = float(np.linalg.norm(v))
        if nrm < 1e-8:
            continue
        u = np.asarray(v, dtype=float) / nrm
        if u[int(np.argmax(np.abs(u)))] < 0:      # canonical sign
            u = -u
        if not any(float(np.linalg.norm(u - w)) < tol for w in out):
            out.append(u)
    return out


def _candidate_axes(elements: List[str], coords_c: np.ndarray) -> List[np.ndarray]:
    """Directions that could be a symmetry axis or a mirror normal.

    Every symmetry axis of a molecule is a principal axis of its inertia tensor,
    so those three are always included. When two moments are degenerate the
    eigenvectors are arbitrary within that plane, so atom positions, midpoints
    of like-atom pairs, their separations, and normals to the planes they span
    are added -- between them these cover the axes of the common point groups.
    """
    n = len(elements)
    r2 = (coords_c * coords_c).sum(axis=1)
    inertia = np.eye(3) * r2.sum() - coords_c.T @ coords_c
    _, evecs = np.linalg.eigh(inertia)
    cands = [evecs[:, k] for k in range(3)]
    for i in range(n):
        cands.append(coords_c[i])
        for j in range(i + 1, n):
            if elements[i] != elements[j]:
                continue
            cands.append(0.5 * (coords_c[i] + coords_c[j]))
            cands.append(coords_c[i] - coords_c[j])
    dirs = _unique_directions([coords_c[i] for i in range(n)])
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            cands.append(np.cross(dirs[i], dirs[j]))
    return _unique_directions(cands)


def _frame_from_z(z_axis) -> np.ndarray:
    """Any right-handed frame whose third row is `z_axis`."""
    z = np.asarray(z_axis, dtype=float)
    z = z / np.linalg.norm(z)
    ref = np.array([1., 0., 0.]) if abs(z[0]) < 0.9 else np.array([0., 1., 0.])
    x = ref - float(ref @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    if np.linalg.det(R) < 0:
        R[1] = -R[1]
    return R


def _candidate_frames(z_axis, coords_c: np.ndarray) -> List[np.ndarray]:
    """Rotations taking `z_axis` to +z, spanning plausible choices of +x.

    The operation tables put sigma_v in the xz plane and the reference C2' along
    x, so a group depends on the rotation about z as well as on the axis itself.
    Rather than deriving the correct one per group, offer the geometrically
    distinguished choices -- atom projections and their bisectors -- and let
    validation pick the one that works.
    """
    z = np.asarray(z_axis, dtype=float)
    z = z / np.linalg.norm(z)
    perp = coords_c - np.outer(coords_c @ z, z)
    m = perp.shape[0]
    seeds = [perp[i] for i in range(m)]
    seeds += [perp[i] + perp[j] for i in range(m) for j in range(i + 1, m)]
    xs = _unique_directions(seeds)
    if not xs:
        return [_frame_from_z(z)]
    frames = []
    for x in xs:
        for xx in (x, np.cross(z, x)):
            nx = float(np.linalg.norm(xx))
            if nx < 1e-8:
                continue
            xh = xx / nx
            y = np.cross(z, xh)
            ny = float(np.linalg.norm(y))
            if ny < 1e-8:
                continue
            R = np.vstack([xh, y / ny, z])
            if np.linalg.det(R) < 0:
                R[1] = -R[1]
            frames.append(R)
    return frames


def _principal_order(pg: str) -> int:
    """Order of the principal rotation axis implied by a group label."""
    if pg in ("C1", "Ci", "Cs"):
        return 1
    m = re.match(r"^[CD](\d+)", pg)
    return int(m.group(1)) if m else 1


def _linear_if_on_axis(pg: str, R: np.ndarray, c: np.ndarray, elems, tol: float):
    """C-inf-v / D-inf-h in place of a finite axial group whose axis carries every atom.

    D-178. A Cn (n >= 2) that maps each atom onto itself within `tol` puts
    every atom on its axis, so the group's projector is the linear one
    (measured identical to 1e-16 on HCN bent 0.5 deg, C6v vs Cinf_v); only the
    label was wrong: HCN bent 0.5-3 deg read C6v, bent CO2 and HCCH D6h.
    """
    order = _principal_order(pg)
    if order >= 2:
        cs = c @ np.asarray(R, dtype=float).T
        perm = _atom_permutation(cs, elems, _Cn_z(order), tol)
        if perm is not None and np.array_equal(perm, np.arange(len(elems))):
            # Any operation that swaps the two ends makes it Dinf_h. On a
            # straight molecule inversion, sigma_h and a perpendicular C2 are
            # the same permutation; on a near-straight one only some of them
            # pass the tolerance: CO2 bent into a V (O at x = +0.04 A) maps
            # under sigma_h but not inversion, and testing inversion alone
            # labelled it Cinf_v where the parent's D3h kept the two C-O
            # bonds equal -- the fit then split them by 7.3 mA (independent
            # check of D-178, scratchpad t89/verify/repro_co2_d3h.py).
            apolar = any(_atom_permutation(cs, elems, op, tol) is not None
                         for op in (_INV, _SH, _C2X, _C2Y))
            return ("Dinf_h" if apolar else "Cinf_v"), R
    return pg, R


def group_order(label: str) -> float:
    """Number of operations in a supported point group (any spelling
    ``_normalize_pg`` accepts); ``inf`` for the linear groups Cinf_v and
    Dinf_h. Lets a caller tell whether one detected group is lower than
    another. Raises KeyError for a label the table does not have."""
    ops = _GROUP_OPS[_normalize_pg(label)]
    return float("inf") if ops is None else float(len(ops))


def detect_symmetry(elements: List[str], coords,
                    tol: float = DETECT_TOL_ANG) -> Tuple[str, np.ndarray]:
    """Largest supported point group the geometry actually satisfies.

    Returns ``(label, R)``, where ``R`` rotates centred lab coordinates into the
    standard orientation that the operation table for ``label`` is written in::

        coords_std = (coords - centroid) @ R.T

    The orientation is returned with the label because the caller must not
    re-derive it: a different choice of axes would make the very operations
    validated here fail, and the projector would then enforce a symmetry the
    molecule does not have.

    A label is only returned when *every* operation in its table maps the
    molecule onto itself within `tol`, so the result is always a genuine
    symmetry of the input -- at worst a subgroup of the true point group, when
    the true group is outside the supported table (methane's Td is reported as
    C3v, for instance). That direction is the safe one: enforcing a subgroup
    constrains less than it could, whereas enforcing a supergroup would impose
    symmetry the molecule does not have.
    """
    elems = list(elements)
    xyz = np.asarray(coords, dtype=float)
    n = len(elems)
    if n < 2:
        return "C1", np.eye(3)
    c = xyz - xyz.mean(axis=0)

    # Linear molecules: the moment about the molecular axis vanishes. Their
    # groups are continuous, so they are built by a separate code path and only
    # the axis matters.
    r2 = (c * c).sum(axis=1)
    inertia = np.eye(3) * r2.sum() - c.T @ c
    evals, evecs = np.linalg.eigh(inertia)
    if evals[0] <= 1e-6 * max(float(evals[2]), 1.0):
        R = _frame_from_z(evecs[:, 0])
        apolar = _atom_permutation(c @ R.T, elems, _INV, tol) is not None
        return ("Dinf_h" if apolar else "Cinf_v"), R

    axes = _candidate_axes(elems, c)

    # Which proper rotations each candidate axis supports. Computing this once
    # prunes the group search: a group needing C4 can only sit on an axis that
    # has one.
    axis_orders = {}
    for k, ax in enumerate(axes):
        got = {o for o in (2, 3, 4, 5, 6)
               if _atom_permutation(c, elems, _rotation_matrix(ax, 2 * np.pi / o),
                                    tol) is not None}
        if got:
            axis_orders[k] = got

    supported = [k for k, v in _GROUP_OPS.items() if v is not None and k != "C1"]
    supported.sort(key=lambda k: (-len(_GROUP_OPS[k]), k))

    for pg in supported:
        ops = _GROUP_OPS[pg]
        order = _principal_order(pg)
        if order == 1:
            # Cs and Ci: the tables involve z only, so one frame per axis is
            # enough and the choice of x cannot matter.
            zs = [(ax, True) for ax in axes]
        else:
            zs = [(axes[k], False) for k, s in axis_orders.items() if order in s]
        for z, single in zs:
            frames = _candidate_frames(z, c)
            for R in (frames[:1] if single else frames):
                cs = c @ R.T
                if all(_atom_permutation(cs, elems, op, tol) is not None
                       for op in ops):
                    return _linear_if_on_axis(pg, R, c, elems, tol)
    return "C1", np.eye(3)


class StatedGroupPlacementError(ValueError):
    """A stated point group could not be placed on a geometry (T-224).

    A stated group is oriented by the spread of the atoms' coordinates
    (``_orient_to_standard``), which leaves a direction free for a symmetric
    or spherical top; a group smaller than the molecule's own symmetry along
    that direction (any C3v, C2v or Cs of CH4; Cs of NH3; C2v of BF3) is then
    refused in most orientations (dev/stated_subgroup_frames.py), and the
    rule misses some full groups too (ethylene D2h, H2O2 C2). A ValueError,
    so every handler that caught the refusal still does.
    """


def _placement_message(pg, elements, coords, exc, auto_orient=True) -> str:
    found = re.search(r"Unmatched atom indices: \[([^\]]*)\]", str(exc))
    atoms = [int(k) + 1 for k in re.findall(r"\d+", found.group(1))] if found else []
    try:
        detected = detect_symmetry(elements, coords)[0]
    except Exception:  # the message must not fail
        detected = None
    who = (f"atom {atoms[0]} (counting from 1) has" if len(atoms) == 1 else
           f"atoms {', '.join(map(str, atoms))} (counting from 1) have" if atoms else
           "some atoms have")
    if auto_orient:
        where = "orientation built for a stated group (from the spread of the atoms' coordinates)"
        # Three causes (T-224 verifier): ethylene stated D2h reads as D2h and
        # is refused in every orientation tried, as are H2O2 C2 and N2O4 D2h.
        why = (f"the orientation rule does not find {pg}'s axes on this molecule. That happens "
               f"in most orientations for a group smaller than a symmetric or spherical top's "
               f"own (any C3v, C2v or Cs of CH4; Cs of NH3; C2v of BF3), whose directions the "
               f"spread leaves free, and for some full groups (ethylene D2h, H2O2 C2); each "
               f"multistart start is placed afresh, so a run can also fail at a later start")
    else:
        where = "frame it was given (not re-oriented)"
        why = f"the geometry is turned away from the frame's {pg} elements"
    return (f"the stated point group {pg} could not be placed on this geometry: in the {where}, "
            f"{who} no partner under the group's operations. Either the geometry does not have "
            f"{pg} symmetry, or {why}."
            + (f" The geometry being placed reads as {detected}." if detected else "")
            # Not "state the detected group": CH4 reads as C3v, which fails too.
            + " Use `symmetry: auto`, which keeps the frame detection finds.")


def create_symmetry(
    point_group: Optional[str],
    elements: List[str],
    coords,
    tol: float = 0.5,
    auto_orient: bool = True,
    explain: bool = True,
) -> "PointGroupSymmetry":
    """
    Create a PointGroupSymmetry instance from explicit or inferred group.

    point_group:
      - None, "", or "auto" => detect the group from the geometry.
      - otherwise            => use the provided group label directly.

    A stated group that cannot be placed raises StatedGroupPlacementError
    with the reasons (``_placement_message``, which runs detect_symmetry:
    up to tens of seconds on a 20-30 atom molecule). ``explain=False`` raises
    it with the matcher's own text instead, for a caller that only counts
    refusals (``quantize validate``'s rotations, T-227).

    When the group is detected, the orientation found during detection is passed
    straight through rather than re-derived by the PCA heuristics in
    ``_orient_to_standard``. Detection validated every operation of the group in
    that specific frame; a different frame would not satisfy them.
    """
    pg = point_group
    if pg is None or str(pg).strip() == "" or str(pg).strip().lower() == "auto":
        pg, R = detect_symmetry(elements, coords)
        return PointGroupSymmetry(pg, elements, coords, tol=tol, orientation=R)
    try:
        return PointGroupSymmetry(str(pg), elements, coords, tol=tol, auto_orient=auto_orient)
    except ValueError as exc:
        if not str(exc).startswith("Atom permutation detection failed"):
            raise
        if not explain:
            raise StatedGroupPlacementError(str(exc)) from exc
        raise StatedGroupPlacementError(
            _placement_message(_normalize_pg(str(pg)), elements, np.asarray(coords, dtype=float),
                               exc, auto_orient=auto_orient)) from exc


# ── main class ────────────────────────────────────────────────────────────────

class PointGroupSymmetry:
    """
    Symmetry projection operator for a molecular point group.

    Builds a 3N×3N projection matrix P such that P @ step removes the
    symmetry-breaking component of any Cartesian displacement.  Applying P
    at every optimisation step constrains the geometry to the symmetric
    subspace, reducing effective degrees of freedom.

    Parameters
    ----------
    point_group : str
        Point group label.  Case-insensitive; common aliases accepted.
        Supported: C1, Ci, Cs, C2–C6, C2v–C6v, C2h, C3h,
                   D2h, D3h, D4h, D6h, Cinf_v, Dinf_h.
    elements : list[str]
        Element symbols, length N.
    coords : array-like (N, 3)
        Approximate Cartesian coordinates (Å) used once to detect atom
        permutations.  Need not be exactly symmetric.
    tol : float, optional
        Atom-matching tolerance (Å) for permutation detection.  Default 0.5 Å.
    auto_orient : bool, optional
        If True (default) the molecule is auto-rotated to standard orientation
        (principal axis → z) before permutation detection.  Set False if you
        have pre-oriented the coordinates manually.

    Notes
    -----
    Standard orientation (auto_orient=True attempts to impose this):
      - Cnv, Cn   : main axis along +z; one off-axis atom in xz half-plane
      - Cnh, Dnh  : same + σh = xy plane  (planar groups: small-spread axis → z)
      - Cs        : mirror plane = xy
      - Cinf_v    : molecular axis along +z
      - Dinf_h    : same + inversion centre at origin

    Auto-orient uses PCA and works reliably for the most common cases
    (C2v, C3v, D3h, Cinf_v, Dinf_h, Cs).  For C2h, D2h with non-obvious
    orientations, pass pre-oriented coordinates and set auto_orient=False.
    """

    def __init__(
        self,
        point_group: str,
        elements: List[str],
        coords,
        tol: float = 0.5,
        auto_orient: bool = True,
        orientation: Optional[np.ndarray] = None,
    ):
        self.point_group: str = _normalize_pg(point_group)
        self.elements: List[str] = list(elements)
        self.n_atoms: int = len(elements)
        self.tol: float = float(tol)
        self._projection: Optional[np.ndarray] = None
        self._equiv: Optional[List[List[int]]] = None
        self._setup(np.asarray(coords, dtype=float), auto_orient=auto_orient,
                    orientation=orientation)

    # ── internal setup ────────────────────────────────────────────────────────

    def _setup(self, coords: np.ndarray, auto_orient: bool,
               orientation: Optional[np.ndarray] = None) -> None:
        pg = self.point_group
        if pg == "Cinf_v":
            self._setup_linear(coords, apolar=False, orientation=orientation)
            return
        if pg == "Dinf_h":
            self._setup_linear(coords, apolar=True, orientation=orientation)
            return

        raw_ops = _GROUP_OPS.get(pg)
        if raw_ops is None:
            supported = sorted(k for k, v in _GROUP_OPS.items() if v is not None)
            raise ValueError(
                f"Unsupported point group: {pg!r}.  "
                f"Supported: {supported + ['Cinf_v', 'Dinf_h']}"
            )

        if orientation is not None:
            R_orient = np.asarray(orientation, dtype=float)
            coords_std = (coords - coords.mean(axis=0)) @ R_orient.T
        elif auto_orient:
            coords_std, R_orient = _orient_to_standard(self.elements, coords, pg)
        else:
            coords_std = coords - coords.mean(axis=0)
            R_orient = np.eye(3)

        perms = None
        z_across = (_across_the_line(coords, pg) if (orientation is None and auto_orient)
                    else None)
        if z_across is not None:
            # A group that exchanges nothing across the line (HCN or linear
            # water stated C3v) keeps the usual axis below, as before.
            across_std, across_R = _orient_to_standard(self.elements, coords, pg, z_vec=z_across)
            try:
                perms = _find_permutations(raw_ops, across_std, self.elements, self.tol)
            except ValueError:
                perms = None
            else:
                coords_std, R_orient = across_std, across_R
        if perms is None:
            try:
                perms = _find_permutations(raw_ops, coords_std, self.elements, self.tol)
            except ValueError:
                # Only reached where the orientation above failed; a start
                # neither retry fits is refused with the first error.
                # - A near-linear start (B4(e)): the apex-to-base vector is
                #   mostly along the line, set there by unequal bonds rather
                #   than the bend, so the axis it gives is wrong. Its part
                #   across the line is the bend's direction (_bend_axis).
                # - A near-planar AB3 under C3v (B4(p)): the apex sits near
                #   the base's centroid, and the apex-to-base vector is mostly
                #   the start's jitter (flat NH3: 950 of 1001 jittered starts
                #   refused). The 3-fold axis is the thinnest direction
                #   (_flat_axis).
                #   The thinnest direction of a near-symmetric top (CH4, P4,
                #   SF6, cyclopropane stated C3v) can be 5-15 deg off its
                #   3-fold axis; the axis is then re-derived from the pairing
                #   the 3-fold rotation found (_axis_from_pairing), which
                #   brings the projection's moves from 0.2-0.27 A to the
                #   start's own distance from the group (T-216 verifier).
                retry = orientation is None and auto_orient
                tried = [(z, refine) for z, refine in (
                    ((_bend_axis(self.elements, coords, pg), False),
                     (_flat_axis(coords, pg), True)) if retry else ())
                    if z is not None]
                for z_try, refine in tried:
                    try_std, try_R = _orient_to_standard(self.elements, coords, pg, z_vec=z_try)
                    try:
                        perms = _find_permutations(raw_ops, try_std, self.elements, self.tol)
                    except ValueError:
                        continue
                    coords_std, R_orient = try_std, try_R
                    z_pair = _axis_from_pairing(raw_ops, perms, coords, pg) if refine else None
                    if z_pair is not None:
                        pair_std, pair_R = _orient_to_standard(self.elements, coords, pg,
                                                               z_vec=z_pair)
                        try:
                            pair_perms = _find_permutations(raw_ops, pair_std, self.elements,
                                                            self.tol)
                        except ValueError:
                            pair_perms = None
                        if (pair_perms is not None and _equiv_groups(self.n_atoms, pair_perms)
                                == _equiv_groups(self.n_atoms, perms)):
                            coords_std, R_orient, perms = pair_std, pair_R, pair_perms
                    break
                if perms is None:
                    raise
            else:
                # The same near-linear start with the usual axis close enough
                # to the line that a rotation maps every atom onto itself
                # (B4(o)): every atom is on its axis, and the projection holds
                # the molecule straight. The bend axis instead, where it
                # exchanges atoms; otherwise as before. A bent start can
                # reach here within the tolerance (a chain with atoms 0.25 A
                # off the axis); _bend_axis refuses it (not near-linear).
                z_bend = _bend_axis(self.elements, coords, pg) if (
                    orientation is None and auto_orient
                    and _on_a_rotation_axis(raw_ops, perms)) else None
                if z_bend is not None:
                    bend_std, bend_R = _orient_to_standard(self.elements, coords, pg,
                                                           z_vec=z_bend)
                    try:
                        bend_perms = _find_permutations(raw_ops, bend_std, self.elements,
                                                        self.tol)
                    except ValueError:
                        bend_perms = None
                    if bend_perms is not None and not _on_a_rotation_axis(raw_ops, bend_perms):
                        coords_std, R_orient, perms = bend_std, bend_R, bend_perms

        # Projection in standard frame, then rotate to lab frame
        P_std = sum(_superop(R_op, perm) for R_op, perm in zip(raw_ops, perms))
        P_std /= len(raw_ops)

        # P_lab = T^T P_std T  where T = kron(I_N, R_orient)  (block-diagonal rotation)
        T = np.kron(np.eye(self.n_atoms), R_orient)
        self._projection = T.T @ P_std @ T
        self._equiv = _equiv_groups(self.n_atoms, perms)

    def _setup_linear(self, coords: np.ndarray, apolar: bool,
                      orientation: Optional[np.ndarray] = None) -> None:
        """C∞v or D∞h: project all atoms onto the molecular axis (z after orient)."""
        n, N = self.n_atoms, 3 * self.n_atoms

        centroid = coords.mean(axis=0)
        c = coords - centroid
        if orientation is not None:
            R = np.asarray(orientation, dtype=float)
        else:
            _, evecs = np.linalg.eigh(c.T @ c)
            z_vec = evecs[:, 2]   # largest spread = molecular axis
            ref = np.array([1., 0., 0.]) if abs(z_vec[0]) < 0.9 else np.array([0., 1., 0.])
            x_vec = ref - np.dot(ref, z_vec) * z_vec
            x_vec /= np.linalg.norm(x_vec)
            y_vec = np.cross(z_vec, x_vec)
            R = np.vstack([x_vec, y_vec, z_vec])
            if np.linalg.det(R) < 0:
                R[0] = -R[0]
        coords_std = c @ R.T

        P_std = np.zeros((N, N))

        if apolar:
            inv_perm = self._detect_inversion_pairs(coords_std)
            if inv_perm is not None:
                for i in range(n):
                    j = inv_perm[i]
                    if i != j:
                        # enforce z_i = −z_j  via antisymmetric average
                        P_std[3*i+2, 3*i+2] =  0.5
                        P_std[3*i+2, 3*j+2] = -0.5
                    # central atom (i==j): z row stays zero → locked at 0
                self._equiv = self._build_dinf_equiv(n, inv_perm)
            else:
                # fallback: treat as C∞v
                for i in range(n):
                    P_std[3*i+2, 3*i+2] = 1.0
                self._equiv = [[i] for i in range(n)]
        else:
            # C∞v: each atom keeps only its z component; x and y are zeroed
            for i in range(n):
                P_std[3*i+2, 3*i+2] = 1.0
            self._equiv = [[i] for i in range(n)]

        T = np.kron(np.eye(n), R)
        self._projection = T.T @ P_std @ T

    def _detect_inversion_pairs(self, coords_std: np.ndarray) -> Optional[List[int]]:
        """Return inversion permutation for D∞h, or None if pairs cannot be found."""
        n = self.n_atoms
        inv_perm = [-1] * n
        for i in range(n):
            for j in range(n):
                if self.elements[i] == self.elements[j]:
                    if np.linalg.norm(-coords_std[i] - coords_std[j]) < self.tol:
                        inv_perm[i] = j
                        break
        return None if -1 in inv_perm else inv_perm

    @staticmethod
    def _build_dinf_equiv(n: int, inv_perm: List[int]) -> List[List[int]]:
        seen: set = set()
        groups: List[List[int]] = []
        for i in range(n):
            if i in seen:
                continue
            j = inv_perm[i]
            if i == j:
                groups.append([i])
            else:
                groups.append(sorted([i, j]))
                seen.update([i, j])
        return groups

    # ── public interface ──────────────────────────────────────────────────────

    @property
    def projection(self) -> np.ndarray:
        """3N × 3N symmetry projection matrix (lab frame)."""
        return self._projection

    def project_step(self, step) -> np.ndarray:
        """
        Remove the symmetry-breaking component of a (3N,) Cartesian step.

        Returns the projected step as a (3N,) array.
        """
        return self._projection @ np.asarray(step, dtype=float).ravel()

    def symmetrize(self, coords) -> np.ndarray:
        """
        Return the nearest point in the symmetric subspace.

        The projection is applied about the molecule's own centroid, and the
        centroid is restored afterwards. The projector is built in a frame
        centred on the origin, so applying it to coordinates carrying an
        arbitrary offset would drag the molecule bodily until its symmetry
        elements passed through the origin -- the projector removes exactly
        those translations that are not along a symmetry axis. That shift is
        physically empty, since rotational constants do not depend on where the
        molecule sits, but it would show up as a large spurious step.

        Parameters
        ----------
        coords : (N, 3) or (3N,) array

        Returns
        -------
        Array of the same shape as input.
        """
        arr = np.asarray(coords, dtype=float)
        xyz = arr.reshape(-1, 3)
        com = xyz.mean(axis=0)
        out = (self._projection @ (xyz - com).ravel()).reshape(-1, 3) + com
        return out.reshape(arr.shape)

    def summary(self) -> str:
        """Short human-readable description of the symmetry constraints."""
        lines = [f"Point group: {self.point_group}"]
        for g in (self._equiv or []):
            if len(g) > 1:
                lbl = ", ".join(f"{self.elements[i]}({i+1})" for i in g)
                lines.append(f"  Equivalent atoms: {lbl}")
        n_dof_free = int(np.round(np.trace(self._projection))) if self._projection is not None else 3 * self.n_atoms
        lines.append(f"  Symmetric degrees of freedom: {n_dof_free} / {3 * self.n_atoms}")
        return "\n".join(lines)
