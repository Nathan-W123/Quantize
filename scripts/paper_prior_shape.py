"""Is the energy surface the right shape for a prior? (Sec. 3.7 of the paper.)

    python -I scripts/paper_prior_shape.py run <hf|b3lyp|pbe0> <out_dir> [molecule ...]   (one JSON per molecule)
    python -I scripts/paper_prior_shape.py minima pbe0 <out_dir> [molecule ...]      (first: its own offsets need every pool molecule)
    python -I scripts/paper_prior_shape.py table <out_dir>       (also the strength of the correlations, D-515)

On the reference molecules of dev/offset_references.py, none of them held out, and on the
surface the method uses: E' = E - sum(tau r), tilted as the engine tilts it, but to class
offsets taken from the other molecules only.
- what the prior assumes: with alpha set from sigma_x (Eq. 5), the standard deviation the
  surface alone gives each bond and each valence angle at the tilted minimum;
- what the errors are: the angles of that minimum minus the reference's (and the uncorrected
  theory's), and the bonds after the class offset;
- do the errors correlate as the inverse Hessian says, with no rotational data: ``strength``
  estimates one number per level, t: 0 if the bonds and angles err independently, 1 if their errors
  have the correlations of c/H, 2 if independent forces made them (c/H F/H); whatever the widths
  of each kind of coordinate.
The third level, PBE0/def2-TZVP, is one people use for structures (D-507 x). It has no shipped offsets:
they come from its own minima of the same pool, by the rule of scripts/build_bond_offset_table.py.
"""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_benchmark as pb  # noqa: E402

BOHR = 0.529177210903
KELVIN_PER_HARTREE = 315775.02
LINEAR_DEG = 175.0
#: Levels of this test only: (method, basis, sigma_x in A). The width scales the printed widths, not t.
OTHER_LEVELS = {"pbe0": ("pbe0", "def2-tzvp", 0.007)}
#: {level: the classes of its own pool}, for OTHER_LEVELS; ``own_pool`` fills it.
POOL: dict = {}


def setup(level: str) -> tuple:
    """(method, basis, sigma_x, the benchmark module) with the engine imported at this level."""
    if level in pb.LEVELS:
        method, basis, aub = pb._setup(level)
        return method, basis, float(aub.SIGMA_X_ANG), aub
    method, basis, sigma_x = OTHER_LEVELS[level]
    known, pb.LEVELS = pb.LEVELS, {**pb.LEVELS, level: (method, basis)}
    try:
        return method, basis, sigma_x, pb._setup(level)[2]
    finally:
        pb.LEVELS = known


def pool() -> list:
    """The molecules the shipped offsets are taken over (scripts/build_bond_offset_table.py)."""
    from scripts.build_bond_offset_table import pool_molecules
    scored, references = pool_molecules()
    return [*scored, *references]


def minima(level: str, out_dir: Path, keys=()) -> None:
    """The minimum of every pool molecule at a level without shipped offsets."""
    method, basis, _, aub = setup(level)
    known = {m.key for m in pool()}
    if set(keys) - known:
        raise SystemExit(f"not pool molecules: {', '.join(sorted(set(keys) - known))}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in pool():
        path = out_dir / f"{level}_{m.key}_minimum.json"
        if (keys and m.key not in keys) or path.exists():
            continue
        info: dict = {}
        x = pb.theory_minimum(aub, m, method, basis, info)
        path.write_text(json.dumps({"key": m.key, "level": level, "coords": np.asarray(x, float).tolist(), "provenance": pb.provenance(), **info}, indent=1))
        print(f"{level} {m.key}: minimum", flush=True)


def own_pool(level: str, out_dir: Path) -> dict:
    """The classes of this level's own offsets, by the shipped table's code; refuses an incomplete pool."""
    from dev.validation_references import VALIDATION_SET
    from scripts.accuracy_upgrades_benchmark import usable_calibration
    from scripts.build_bond_offset_table import pool_molecules, table_from
    scored, references = pool_molecules()
    paths = {m.key: out_dir / f"{level}_{m.key}_minimum.json" for m in [*scored, *references]}
    missing = [k for k, p in paths.items() if not p.exists()]
    if missing:
        raise SystemExit(f"{level}: no minimum yet of {', '.join(missing)}; run 'minima' first")
    theory = {k: json.loads(p.read_text()) for k, p in paths.items()}
    classes, keys = table_from(theory, scored, usable_calibration(references, theory))
    if set(keys) & {m.key for m in VALIDATION_SET}:
        raise SystemExit("a test molecule is in the pool")
    POOL[level] = classes
    return classes


def angle(x, i, j, k) -> float:
    u, v = x[i] - x[j], x[k] - x[j]
    return float(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))


def valence_angles(pairs, *geometries) -> list:
    """Every (i, j, k) bonded at j that is not linear in any of the geometries."""
    nb = {}
    for i, j in pairs:
        nb.setdefault(i, []).append(j)
        nb.setdefault(j, []).append(i)
    tri = [(i, j, k) for j in sorted(nb) for i, k in itertools.combinations(sorted(nb[j]), 2)]
    return [t for t in tri if all(angle(x, *t) < LINEAR_DEG for x in geometries)]


def bond_row(x, i, j):
    r = np.zeros_like(x)
    u = (x[i] - x[j]) / np.linalg.norm(x[i] - x[j])
    r[i], r[j] = u, -u
    return r.ravel()


def angle_row(x, t, h=1e-4):
    r = np.zeros_like(x)
    for a in t:
        for c in range(3):
            d = np.zeros_like(x)
            d[a, c] = h
            r[a, c] = (angle(x + d, *t) - angle(x - d, *t)) / (2 * h)
    return r.ravel()


def symmetric_space(elems, x):
    """An orthonormal basis (3N x k) of the internal displacements that keep the point group."""
    from backend.symmetry import create_symmetry
    x = np.asarray(x, float)
    with contextlib.redirect_stdout(io.StringIO()):
        P = np.asarray(create_symmetry("auto", list(elems), x).projection, dtype=float)
    y = x - x.mean(axis=0)
    rigid = [np.tile(e, len(y)) for e in np.eye(3)] + [np.cross(e, y).ravel() for e in np.eye(3)]
    u, s, _ = np.linalg.svd(np.array(rigid).T, full_matrices=False)
    u = u[:, s > 1e-6 * s.max()]
    Q = np.eye(x.size) - u @ u.T
    w, v = np.linalg.eigh(Q @ P @ Q)
    return v[:, w > 0.5]


def value(x, m) -> float:
    """A bond (i, j) in A or an angle (i, j, k) in degrees."""
    return float(np.linalg.norm(x[m[0]] - x[m[1]])) if len(m) == 2 else angle(x, *m)


def distinct(members, V, x) -> list:
    """[(member, its row over V)], one per symmetry class of bonds or angles. An angle that
    the symmetry fixes (benzene's 120 degrees) cannot change and is left out."""
    out = []
    for m in members:
        r = V.T @ (bond_row(x, *m) if len(m) == 2 else angle_row(x, m))
        if np.linalg.norm(r) < (1e-6 if len(m) == 2 else 1e-3):       # an angle row is 40 to 100 deg/A when free
            continue
        # Loose enough for a geometry converged to 1e-5 A; two different kinds never share a row this closely.
        near, same = (1e-4, 1e-4) if len(m) == 2 else (2e-2, 2e-2)               # value (A or deg), row (1 or deg/A)
        if not any(abs(value(x, m) - value(x, k)) < near and np.abs(r - q).max() < same for k, q in out):
            out.append((tuple(map(int, m)), r))
    return out


def sd(cov, rows):
    return np.sqrt([r @ cov @ r for _, r in rows])


def matched_diagonal(cov, bonds, angles):
    """The diagonal prior matched to ``cov``: a predicate on each distinct bond and angle, its
    width in proportion to the one ``cov`` gives it, with one factor for bonds and one for
    angles such that the prior as a whole has the rms bond and rms angle standard deviations
    of ``cov``. Returns (width of every bond then angle, the prior's precision)."""
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
    groups = [g for g in (bonds, angles) if g]
    w = [sd(cov, g) for g in groups]
    want, f = [rms(v) for v in w], np.ones(len(groups))
    for _ in range(1000):
        prec = sum(np.outer(r, r) / (k * s) ** 2 for g, v, k in zip(groups, w, f) for (_, r), s in zip(g, v))
        got = np.array([rms(sd(np.linalg.inv(prec), g)) for g in groups])
        if np.abs(got / want - 1).max() < 1e-8:
            return np.concatenate([k * v for v, k in zip(w, f)]), prec
        f = f * (want / got) ** 0.8
    raise RuntimeError("the matched widths did not converge")


def prior_widths(x, hessian_bohr, pairs, tri, sigma_x) -> dict:
    """The prior's own standard deviations (mA, degrees) and 1/alpha as a temperature.
    The Hessian is inverted over the 3N-6 (linear: 3N-5) internal directions."""
    x, n = np.asarray(x, float), len(x)
    H = np.asarray(hessian_bohr, float).reshape(3 * n, 3 * n) / BOHR ** 2
    y = x - x.mean(axis=0)
    rigid = [np.tile(e, n) for e in np.eye(3)] + [np.cross(e, y).ravel() for e in np.eye(3)]
    u, s, _ = np.linalg.svd(np.array(rigid).T, full_matrices=True)
    inner = u[:, int((s > 1e-6 * s.max()).sum()):]
    w, v = np.linalg.eigh(inner.T @ ((H + H.T) / 2) @ inner)
    if w.min() <= 0:
        raise ValueError(f"not a minimum: lowest curvature {w.min():.2e} Ha/A^2")
    C = inner @ ((v / w) @ v.T) @ inner.T
    vb = np.array([b @ C @ b for b in (bond_row(x, *p) for p in pairs)])
    alpha = vb.mean() / sigma_x ** 2
    va = np.array([a @ C @ a for a in (angle_row(x, t) for t in tri)])
    return {"bond_sd_ma": list(1e3 * np.sqrt(vb / alpha)), "angle_sd_deg": list(np.sqrt(va / alpha)),
            "temperature_k": KELVIN_PER_HARTREE / alpha}


def offsets_without(level: str, key: str) -> dict:
    """{class: mean error (A) of the shipped pool's other molecules}. A class with no other molecule is left out."""
    out = {}
    for name, c in pooled_errors(level).items():
        others = [e for k, v in c["errors_ang"].items() if k != key for e in v]
        if others:
            out[name] = float(np.mean(others))
    return out


def tilted(backend, elems, x, hess_bohr, offsets_ang: dict) -> tuple:
    """(minimum of E', its Hessian in Ha/bohr^2, the largest miss in A), by the engine's own steps
    (backend.spectral.bond_offset_tilt._setup_tilt) with these offsets."""
    from backend.spectral import bond_offset_tilt as bt
    from backend.symmetry import create_symmetry
    x, H, sym = np.asarray(x, float), np.asarray(hess_bohr, float).reshape(3 * len(elems), -1), None
    with contextlib.redirect_stdout(io.StringIO()):
        s = create_symmetry("auto", list(elems), x)
    if s.point_group != "C1":
        sym = np.asarray(s.projection, dtype=float)
        x, H = bt._symmetrised_minimum(s, x, H)
    pairs, targets, _ = bt.bond_targets(list(elems), x, offsets_ang)
    fit = bt.fit_tilt(backend, x, H, pairs, targets, sym_projection=sym)
    if not fit["converged"]:
        raise RuntimeError(f"the tilt did not converge (misses by {1e3 * fit['max_miss_ang']:.3f} mA)")
    y = np.asarray(fit["coords_ang"], float)
    K = bt.tilt_terms(y, pairs, fit["tau_ha_per_bohr"])[2]
    return y, np.asarray(backend.run_hessian(y).hessian_bohr, float).reshape(K.shape) + K, fit["max_miss_ang"]


def run(level: str, out_dir: Path, keys=()) -> None:
    method, basis, sigma_x, aub = setup(level)
    from backend.registry import get_backend
    from backend.quantum import _detect_bonds
    from dev.offset_references import CALIBRATION_RE
    if level in OTHER_LEVELS:
        own_pool(level, out_dir)
    known = {m.key for m in CALIBRATION_RE}
    if set(keys) - known:
        raise SystemExit(f"not reference molecules: {', '.join(sorted(set(keys) - known))}")
    for m in CALIBRATION_RE:
        path = out_dir / f"{level}_{m.key}_shape.json"
        if (keys and m.key not in keys) or path.exists():
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            x0 = np.asarray(json.loads((out_dir / f"{level}_{m.key}_minimum.json").read_text())["coords"] if level in OTHER_LEVELS
                            else pb.theory_minimum(aub, m, method, basis), float)
            # "pyscf_hf" is the PySCF backend for every method, B3LYP included.
            backend = get_backend("pyscf_hf")(elems=list(m.elems), method=method, basis=basis)
            H0 = backend.run_hessian(x0).hessian_bohr
            x, H, miss = tilted(backend, m.elems, x0, H0, offsets_without(level, m.key))
        ref = np.asarray(m.geometry, float)
        # The bonds the engine itself detects, as in its own prior weight.
        pairs = [(int(i), int(j)) for i, j in _detect_bonds(x, list(m.elems))]
        tri = valence_angles(pairs, x, x0, ref)
        out = {"key": m.key, "level": level, "sigma_x_ang": sigma_x, "provenance": pb.provenance(), "coords": x.tolist(),
               "tilt_miss_ma": 1e3 * miss, "pairs": pairs, "angles": tri,
               "angle_error_deg": [angle(x, *t) - angle(ref, *t) for t in tri],
               "angle_error_theory_deg": [angle(x0, *t) - angle(ref, *t) for t in tri],
               **prior_widths(x, H, pairs, tri, sigma_x)}
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(path.with_suffix(".npz"), coords=x, reference=ref, hessian_bohr=np.asarray(H, float).reshape(x.size, x.size),
                 coords_theory=x0, hessian_theory_bohr=np.asarray(H0, float).reshape(x.size, x.size))
        path.write_text(json.dumps(out, indent=1))
        print(f"{level} {m.key}: {len(pairs)} bonds, {len(tri)} angles", flush=True)


def pooled_errors(level: str) -> dict:
    """{class: {"errors_ang": {molecule: [error, ...]}, ...}} of the shipped offsets, or of the level's own pool."""
    if level in OTHER_LEVELS:
        return POOL[level]
    method, basis = pb.LEVELS[level]
    return json.loads((pb.ROOT / ".github" / "backend" / "spectral" / "data" / "bond_offsets_by_level.json")
                      .read_text())["levels"][f"{method}/{basis}"]["classes"]


def certain(key: str) -> set:
    """The bonds of a pool molecule that its offsets use: those whose reference is stated to 0.5 mA or better."""
    from dev.offset_references import CALIBRATION_RE
    return {frozenset(map(int, p)) for m in CALIBRATION_RE if m.key == key for pairs in m.bonds.values() for p in pairs}


def errors_after_offsets(level: str, keys) -> list:
    """The pooled bond errors of ``keys`` (mA), each less the mean of its class over
    the other molecules of the shipped pool. A class with no other molecule is skipped."""
    classes = pooled_errors(level)
    out = []
    for c in classes.values():
        for k in keys:
            others = [e for m, v in c["errors_ang"].items() if m != k for e in v]
            if others:
                out += [1e3 * (e - float(np.mean(others))) for e in c["errors_ang"].get(k, [])]
    return out


KINDS = ("bonds to H", "other bonds of C, N, O", "bonds to other elements", "angles with an H end", "other angles")


def kind(member, elems) -> int:
    ends = [elems[member[0]], elems[member[-1]]]
    if len(member) == 3:
        return 3 if "H" in ends else 4
    return 0 if "H" in ends else 1 if set(ends) <= set("CNO") else 2


# -- question 2: how much of the surface's correlation the errors have (D-514) -----------

def independent(rows, n_bonds, C) -> list:
    """Which bonds and angles fix every symmetric displacement once: the distinct bonds, then one at a
    time the angle the ones taken settle least, as the share of its variance under ``C`` they leave."""
    L = np.linalg.cholesky(C)
    a = np.asarray(rows) @ L
    a /= np.linalg.norm(a, axis=1)[:, None]
    B, took = np.zeros((0, a.shape[1])), []
    left = lambda i: a[i] - B.T @ (B @ a[i])  # noqa: E731
    for i in range(n_bonds):
        if np.linalg.norm(v := left(i)) > 1e-3:
            B, took = np.vstack([B, v / np.linalg.norm(v)]), [*took, i]
    while len(took) < a.shape[1]:
        rest = [i for i in range(n_bonds, len(a)) if i not in took]
        size = [np.linalg.norm(left(i)) for i in rest]
        if not rest or max(size) < 1e-3:
            raise ValueError("the bonds and angles do not fix every symmetric displacement")
        i = rest[int(np.argmax(np.round(size, 9)))]
        v = left(i)
        B, took = np.vstack([B, v / np.linalg.norm(v)]), [*took, i]
    return took


def coordinates(elems, pairs, tri, npz, sigma_x, euclidean=False, only=None) -> tuple:
    """(errors, widths, correlations, kinds) of an independent set of bonds (A) and angles (degrees): the
    tilted minimum less the reference, and what the surface's prior says of them. ``euclidean``
    picks the angles by the atoms' displacements instead of the prior; with ``only``, a set of bonds, the others are left out."""
    x = npz["coords"]
    lam = KELVIN_PER_HARTREE / prior_widths(x, npz["hessian_bohr"], pairs, tri, sigma_x)["temperature_k"]
    V, H = symmetric_space(elems, x), npz["hessian_bohr"] / BOHR ** 2
    C = np.linalg.inv(lam * V.T @ ((H + H.T) / 2) @ V)
    bonds, angles = distinct(pairs, V, x), distinct(tri, V, x)
    both = bonds + angles
    took = [both[i] for i in independent([r for _, r in both], len(bonds), np.eye(len(C)) if euclidean else C)]
    took = [q for q in took if only is None or len(q[0]) == 3 or frozenset(q[0]) in only]
    J = np.array([r for _, r in took])
    S = J @ C @ J.T
    w = np.sqrt(np.diag(S))
    return np.array([value(x, m) - value(npz["reference"], m) for m, _ in took]), w, S / np.outer(w, w), np.array([kind(m, elems) for m, _ in took])


def powered(R, t):
    """The correlations of R to the power t. In units of the widths R is the inverse Hessian, so 0 gives none, 1 the
    surface's own and 2 those of errors made by equal, independent forces, which move the minimum by R f."""
    lam, v = np.linalg.eigh(np.asarray(R, float))
    C = (v * lam ** t) @ v.T
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


class Strength:
    """The errors of every molecule are normal, with covariance W powered(R, t) W: R the surface's
    correlations, W its widths times one free factor per kind of coordinate. The factors are at
    their best values for each t, and so is one common error for each kind of angle (D-518): the class offsets
    take the mean out of the bonds, nothing takes it out of the angles. Factors and common errors only
    rescale and shift, so the distribution of the likelihood ratio does not depend on them, and
    simulating with the factors at 1 and no common error gives exact p values."""
    T = np.linspace(0.0, 3.0, 31)
    #: The three cases of Sec. 2.2 and where they sit in T.
    CASES = {"independent errors": 0, "inverse Hessian": 10, "independent forces": 20}

    def __init__(self, Rs, kinds, widths=None):
        self.kinds = [np.asarray(k) for k in kinds]
        self.use = np.unique(np.concatenate(self.kinds))
        # a common error of so many degrees, over the widths; none without ``widths`` or for a kind with one or two angles
        self.shifted = [] if widths is None else [k for k in self.use if k > 2 and sum((q == k).sum() for q in self.kinds) > 2]
        self.common = [np.array([(q == k) / np.asarray(w) for k in self.shifted]).reshape(len(self.shifted), len(q)).T
                       for q, w in zip(self.kinds, widths or [np.ones(len(q)) for q in self.kinds])]
        self.hot = [(k[:, None] == self.use).astype(float) for k in self.kinds]
        self.n = sum(h.sum(axis=0) for h in self.hot)
        self.M = [[powered(R, t) for R in Rs] for t in self.T]
        self.inv = [[np.linalg.inv(m) for m in ms] for ms in self.M]
        self.logdet = np.array([sum(np.linalg.slogdet(m)[1] for m in ms) for ms in self.M])

    def draws(self, i, n, rng) -> list:
        """n sets of errors over their widths, at T[i], the factors at 1."""
        return [np.linalg.cholesky(m) @ rng.standard_normal((len(m), n)) for m in self.M[i]]

    def fit(self, sets) -> tuple:
        """(log-likelihood, up to a constant, for each set and t; the factors for each; the common errors)."""
        n_sets = np.shape(sets[0])[1]
        ll, factors = np.zeros((n_sets, len(self.T))), np.zeros((n_sets, len(self.T), len(self.use)))
        shifts = np.zeros((n_sets, len(self.T), len(self.shifted)))
        filed = [np.asarray(z)[:, :, None] * h[:, None, :] for z, h in zip(sets, self.hot)]      # each error under its kind
        for i, invs in enumerate(self.inv):
            A = sum(np.einsum("idk,idl->dkl", f, np.einsum("ij,jdl->idl", v, f)) for f, v in zip(filed, invs))
            if self.shifted:
                B = sum(np.einsum("idk,ic->dkc", f, v @ c) for f, v, c in zip(filed, invs, self.common))
                D = np.linalg.inv(sum(c.T @ v @ c for v, c in zip(invs, self.common)))
                A = A - np.einsum("dkc,ce,dle->dkl", B, D, B)
            g = self._best(A)
            if self.shifted:
                shifts[:, i] = np.einsum("dk,dkc,ce->de", g, B, D) / g[:, np.searchsorted(self.use, self.shifted)]
            ll[:, i] = np.log(g) @ self.n - 0.5 * np.einsum("dk,dkl,dl->d", g, A, g) - 0.5 * self.logdet[i]
            factors[:, i] = 1 / g
        return ll, factors, shifts

    def _best(self, A):
        """The g > 0 that minimises g'Ag/2 - n.log(g), by damped Newton steps (the function is self-concordant)."""
        g = np.sqrt(self.n / np.einsum("dkk->dk", A))
        for _ in range(200):
            grad = np.einsum("dkl,dl->dk", A, g) - self.n / g
            step = np.linalg.solve(A + np.einsum("dk,kl->dkl", self.n / g ** 2, np.eye(len(self.n))), grad[:, :, None])[:, :, 0]
            size = np.sqrt(np.maximum((grad * step).sum(axis=1), 0.0))
            if size.max() < 1e-6:                                                        # the step's own size; the error left is its square
                return g
            g = g - step / (1 + np.where(size > 0.25, size, 0.0))[:, None]
        raise RuntimeError("the width factors did not converge")


def strength(errors, widths, Rs, kinds, draws=400, seed=20261230, common=True) -> dict:
    """t with its 95% interval: every t whose likelihood ratio is not among the largest 5% when that t is true."""
    model, rng = Strength(Rs, kinds, widths if common else None), np.random.default_rng(seed)
    ratio = lambda ll: 2 * (ll.max(axis=1)[:, None] - ll)  # noqa: E731
    ll, factors, shifts = model.fit([(np.asarray(e) / w)[:, None] for e, w in zip(errors, widths)])
    best, seen = int(np.argmax(ll[0])), ratio(ll)[0]
    sims = [model.fit(model.draws(i, draws, rng))[0] for i in range(len(model.T))]
    null = np.array([ratio(s)[:, i] for i, s in enumerate(sims)])
    p = (1 + (null >= seen[:, None] - 1e-9).sum(axis=1)) / (1 + draws)
    inside, cut_ = model.T[p >= 0.05], np.quantile(null, 0.95, axis=1)
    found = lambda s: [float(v) for v in np.quantile(model.T[np.argmax(s, axis=1)], (0.025, 0.5, 0.975))]  # noqa: E731
    f = np.ones(len(KINDS))
    f[model.use] = factors[0, best]
    lost = lambda s: {o: float(np.mean(ratio(s)[:, j] > cut_[j])) for o, j in model.CASES.items()}  # noqa: E731
    alone = model.fit([followed(R, k, f, draws, rng) for R, k in zip(Rs, kinds)])[0]
    return {"t": float(model.T[best]), "interval": (float(inside.min()), float(inside.max())), "p": {n: float(p[i]) for n, i in model.CASES.items()},
            "coordinates": int(sum(map(len, errors))), "factors": dict(zip(KINDS, map(float, f))),
            "common_deg": {KINDS[k]: float(v) for k, v in zip(model.shifted, shifts[0, best])},
            "counts": {KINDS[k]: int(n) for k, n in zip(model.use, model.n)},
            # what the estimate does when the truth is known: its median and 95% range, and how often each other case is ruled out
            "if": {n: found(sims[i]) for n, i in model.CASES.items()},
            "rules_out": {**{n: {o: v for o, v in lost(sims[i]).items() if o != n} for n, i in model.CASES.items()},
                          "only the angles follow the surface": lost(alone)},
            "by_construction": found(alone),
            "through_forces": found(model.fit([pushed(R, draws, rng) for R in Rs])[0])}


def followed(R, kinds, factors, n, rng):
    """n sets of errors (over their widths) when only the angles know the surface: the bonds miss their targets
    independently, and the angles go to the minimum of the surface at those bonds, moved by independent
    forces of their own. The shifted minimum does this by itself, whatever the targets' errors are."""
    K, b = np.linalg.inv(R), np.asarray(kinds) < 3
    e = factors[np.asarray(kinds)][:, None] * rng.standard_normal((len(R), n))
    if b.all():
        return e
    out = e.copy()
    out[~b] = -np.linalg.solve(K[np.ix_(~b, ~b)], np.sqrt(np.diag(K)[~b])[:, None] * e[~b] + K[np.ix_(~b, b)] @ e[b])
    return out


def pushed(R, n, rng):
    """n sets of errors (over their widths) made by independent forces in the bonds and angles, the forces
    sized so that every width is the prior's: correlated through the same Hessian, by R F R and not R."""
    from scipy.optimize import nnls
    f, _ = nnls(np.asarray(R) ** 2, np.ones(len(R)))
    return R @ (np.sqrt(f)[:, None] * rng.standard_normal((len(R), n)))


#: The pool's two largest errors, known before the test: ammonia's angles and dioxirane's O-O bond (D-512, D-514).
OUTLIERS = ("ammonia", "dioxirane")


def strength_test(rows, level, out_dir, draws=400) -> dict:
    """The main version leaves the two known outliers out; the repeats change one choice each."""
    from dev.offset_references import CALIBRATION_RE
    elems = {m.key: list(m.elems) for m in CALIBRATION_RE}

    def one(keep, euclidean=False, even=False, common=True, sure=False):
        got = [coordinates(elems[r["key"]], [tuple(p) for p in r["pairs"]], [tuple(a) for a in r["angles"]],
                           dict(np.load(out_dir / f"{level}_{r['key']}_shape.npz")), r["sigma_x_ang"], euclidean, certain(r["key"]) if sure else None) for r in rows if keep(r["key"])]
        e, w, R, k = zip(*got)
        return {"molecules": len(got), **strength(e, [np.ones(len(v)) for v in w] if even else w, R, k, draws, common=common)}
    rest = lambda key: key not in OUTLIERS  # noqa: E731
    return {**one(rest), "repeats": {"with " + " and ".join(OUTLIERS): one(lambda key: True), "another choice of angles": one(rest, euclidean=True),
                                     "one width for each kind": one(rest, even=True), "no common error of the angles": one(rest, common=False),
                                     # errors of the references themselves make t smaller
                                     "without bonds of an uncertain reference": one(rest, sure=True),
                                     # found as C2v, not D2d, so its two equal ends count as two
                                     "without allene": one(lambda key: rest(key) and key != "allene")}}


TABLE_3 = ("to hydrogen", "C-C, C-N, C-O", "C-F, C-Cl", "C-S", "other")


def table_3_kind(a: str, b: str) -> str:
    """The row of the paper's Table 2 that a bond between these elements belongs to."""
    pair = "-".join(sorted((a, b)))
    return TABLE_3[0] if "H" in (a, b) else next((k for k in TABLE_3[1:4] if pair in k.split(", ")), TABLE_3[4])


#: rms error of the theory minimum's angles over the reference pool, degrees (D-509): the angle predicates of ``class_widths``.
ANGLE_ERROR_DEG = {"hf": 1.48, "b3lyp": 0.49}
#: The same without ammonia, whose three angles make up more than half of the square sum at HF (D-518).
ANGLE_ERROR_LESS_AMMONIA_DEG = {"hf": 0.98, "b3lyp": 0.48}


def class_widths(level: str) -> dict:
    """{row of Table 2: the rms error (A) the class offsets leave in the pool, each molecule left out in turn}."""
    found: dict = {}
    for name, c in pooled_errors(level).items():
        for key, own in c["errors_ang"].items():
            others = [e for k, v in c["errors_ang"].items() if k != key for e in v]
            if others:
                found.setdefault(table_3_kind(*name.split("-")), []).extend(e - float(np.mean(others)) for e in own)
    return {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in found.items()}


def bond_widths(rows: list, level: str, out_dir: Path) -> list:
    """[(row of Table 2, the surface prior's width, the error its class's offset leaves), ...] in mA, one per
    distinct bond, over the symmetric displacements the fits move along. The offset is the mean of the other
    molecules'; a bond without one is left out, as in Table 2. Does the surface know which bonds are
    uncertain? A description, no verdict (D-512). Only bonds the pool counts, those of a certain reference, as in Table 2."""
    from backend.spectral.bond_offset_tilt import bond_class
    from dev.offset_references import CALIBRATION_RE
    elems, out = {m.key: list(m.elems) for m in CALIBRATION_RE}, []
    for r in rows:
        z, e, off = np.load(out_dir / f"{level}_{r['key']}_shape.npz"), elems[r["key"]], offsets_without(level, r["key"])
        x, H = z["coords"], z["hessian_bohr"] / BOHR ** 2
        V, pairs = symmetric_space(e, x), [tuple(p) for p in r["pairs"]]
        H = KELVIN_PER_HARTREE / r["temperature_k"] * V.T @ ((H + H.T) / 2) @ V
        bonds, sure = distinct(pairs, V, x), certain(r["key"])
        for (m, _), w in zip(bonds, sd(np.linalg.inv(H), bonds)):
            c = bond_class(e[m[0]], e[m[1]])
            if c in off and frozenset(m) in sure:
                out.append((table_3_kind(e[m[0]], e[m[1]]), 1e3 * float(w), 1e3 * (value(z["coords_theory"], m) - off[c] - value(z["reference"], m))))
    return out


def width_lines(got: list) -> list:
    """Table 2's last column: the prior's rms width by kind of bond beside the rms error, and the rank
    correlation of width and size of error over the bonds."""
    from scipy.stats import spearmanr
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
    lines = ["  the prior's bond widths by kind, rms, beside the errors after offsets, rms (mA): "
             + "; ".join(f"{k} ({len(v)}) {rms([q[0] for q in v]):.1f}, {rms([q[1] for q in v]):.1f}"
                         for k in TABLE_3 if (v := [q[1:] for q in got if q[0] == k]))]
    if len(got) > 2:
        lines.append(f"  rank correlation of a bond's width with the size of its error, {len(got)} bonds: "
                     f"{spearmanr([q[1] for q in got], [abs(q[2]) for q in got])[0]:+.2f}")
    return lines


def summary(rows: list, level: str) -> dict:
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
    bonds = errors_after_offsets(level, [r["key"] for r in rows])
    ang = [e for r in rows for e in r["angle_error_deg"]]
    sd_b, sd_a = ([s for r in rows for s in r[f]] for f in ("bond_sd_ma", "angle_sd_deg"))
    worst = max(rows, key=lambda r: max(map(abs, r["angle_error_deg"]), default=0.0))
    rest = [e for r in rows if r is not worst for e in r["angle_error_deg"]]
    return {"molecules": len(rows), "prior_bond_ma": (min(sd_b), max(sd_b)), "prior_angle_deg": rms(sd_a),
            "prior_ratio": rms(sd_a) / rms(sd_b), "temperature_k": float(np.median([r["temperature_k"] for r in rows])),
            "n_bonds": len(bonds), "error_bond_ma": rms(bonds), "n_angles": len(ang), "error_angle_deg": rms(ang),
            "error_ratio": rms(ang) / rms(bonds), "median_ratio": float(np.median(np.abs(ang)) / np.median(np.abs(bonds))),
            "error_angle_theory_deg": rms([e for r in rows for e in r["angle_error_theory_deg"]]),
            "worst": worst["key"], "error_angle_without_worst": rms(rest) if rest else None,
            "round": {words: (rms(errors_after_offsets(level, [r["key"] for r in use])), rms([e for r in use for e in r["angle_error_theory_deg"]]))
                      for words, use in ((f"without {' and '.join(OUTLIERS)}", [r for r in rows if r["key"] not in OUTLIERS]), ("all", rows)) if use}}


def table(out_dir: Path) -> str:
    from scripts.mixed_estimation_baseline import _ANGLE_SIGMA_PER_ANG
    lines = [f"mixed estimation's rule: {1e-3 * _ANGLE_SIGMA_PER_ANG:.3f} deg per mA"]
    for level in [*pb.LEVELS, *OTHER_LEVELS]:
        rows = [json.loads(p.read_text()) for p in sorted(out_dir.glob(f"{level}_*_shape.json"))]
        if not rows:
            continue
        if level in OTHER_LEVELS:
            own_pool(level, out_dir)
        s = summary(rows, level)
        lines += [f"{level}: {s['molecules']} molecules",
                  f"  the prior: bonds {s['prior_bond_ma'][0]:.1f} to {s['prior_bond_ma'][1]:.1f} mA, angles "
                  f"{s['prior_angle_deg']:.2f} deg rms, {s['prior_ratio']:.3f} deg per mA; 1/alpha = {s['temperature_k']:.0f} K",
                  f"  the errors: {s['n_bonds']} bonds {s['error_bond_ma']:.2f} mA rms after offsets, {s['n_angles']} angles "
                  f"{s['error_angle_deg']:.2f} deg rms, {s['error_ratio']:.3f} deg per mA (medians {s['median_ratio']:.3f})",
                  f"  largest angle error in {s['worst']}; without it {s['error_angle_without_worst']:.2f} deg rms; "
                  f"angles of the uncorrected minimum {s['error_angle_theory_deg']:.2f} deg rms",
                  "  bonds after offsets and angles of the uncorrected minimum, rms: "
                  + "; ".join(f"{w} {b:.2f} mA, {a:.2f} deg, {a / b:.3f} deg per mA" for w, (b, a) in s["round"].items())]
        lines += width_lines(bond_widths(rows, level, out_dir))
        g = strength_test(rows, level, out_dir)
        span = lambda v: f"{v[1]:.2f} ({v[0]:.2f} to {v[2]:.2f})"  # noqa: E731
        lines += [f"  question 2, the strength t of the surface's correlations in the errors: {g['t']:.2f} (95% interval {g['interval'][0]:.2f} to {g['interval'][1]:.2f}); "
                  f"{g['coordinates']} independent bonds and angles of {g['molecules']} molecules, without {' and '.join(OUTLIERS)}; p " + ", ".join(f"{v:.3f} for {n} (t = {Strength.T[Strength.CASES[n]]:.0f})" for n, v in g["p"].items()),
                  "    the estimate's median and 95% range if the truth is: " + "; ".join(f"{n} {span(v)}" for n, v in g["if"].items())
                  + f"; only the angles follow the surface {span(g['by_construction'])}; independent forces that give the prior's widths {span(g['through_forces'])}",
                  "    chance that the interval leaves a case out when another is true: " + "; ".join(
                      f"{n}: " + ", ".join(f"{o} {v:.0%}" for o, v in d.items()) for n, d in g["rules_out"].items()),
                  "    common error of the angles, deg: " + ", ".join(f"{k} {v:+.2f}" for k, v in g["common_deg"].items()),
                  "    true width over the prior's, by kind: " + ", ".join(f"{k} {g['factors'][k]:.2f} ({n})" for k, n in g["counts"].items()),
                  *(f"    {n}: {v['t']:.2f} ({v['interval'][0]:.2f} to {v['interval'][1]:.2f}), {v['coordinates']} of {v['molecules']} molecules" for n, v in g["repeats"].items())]
    return "\n".join(lines)


def main(argv) -> None:
    if len(argv) >= 4 and argv[1] == "run" and argv[2] in {**pb.LEVELS, **OTHER_LEVELS}:
        run(argv[2], Path(argv[3]).resolve(), argv[4:])
    elif len(argv) >= 4 and argv[1] == "minima" and argv[2] in OTHER_LEVELS:
        minima(argv[2], Path(argv[3]).resolve(), argv[4:])
    elif len(argv) == 3 and argv[1] == "table":
        pb._setup("hf")
        print(table(Path(argv[2])))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(list(sys.argv))
