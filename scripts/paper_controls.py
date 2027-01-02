"""Other least-squares fits to exactly what the hybrid was fitted to (D-502; the
paper's "analyses added later"). No quantum calculation is repeated.

    python -I scripts/paper_controls.py hessians <results_dir> (quantum: one Hessian per molecule and level, for one_hessian)
    python -I scripts/paper_controls.py fit <results_dir> [processes]     (one *_controls.json beside each *_inputs.npz)
    python -I scripts/paper_controls.py table <results_dir> [<main_dir>]   (the main runs' folder, if <results_dir> has only the smaller data sets)
    python -I scripts/paper_controls.py power <results_dir>   (reads the saved inputs only, no score)
    python -I scripts/paper_controls.py correlations <results_dir>   (how strongly the prior couples bonds and angles; no score)
    python -I scripts/paper_controls.py corrections <results_dir> [dest]   (S2: each run's corrections beside the published ones,
                                                              and the inertial defects they leave; no score)

Each fit starts from the arrays a run saved (paper_benchmark.fit_inputs) and moves
only along the displacements that keep the point group. The fits:

  hybrid_quadratic  the hybrid itself, its surface taken as quadratic about its answer
                    (a check: it must return the hybrid's structure)
  same_weights      the benchmark's me_w (me_w_mp2) held in the molecule's point group. As run,
                    that fit is free to leave it, and a planar molecule can pucker
  angles_half, angles_double  same_weights with the angles' widths alone halved or doubled
  class_widths      same_weights with the widths the reference pool gives: the error the class offsets
                    leave in each kind of bond, and the angles' (class-offset runs)
  classic           the same for me (me_mp2): each constant weighted on its own
  classic_theory    the same for me_raw (class-offset runs): predicates on the theory minimum
  matched           a diagonal prior on every distinct bond and valence angle, centred on the
                    tilted minimum, with the surface's own average bond and angle widths:
                    what is left between it and the hybrid is the correlations
  none              the constants alone
  held_hydrogen     the constants alone, every bond and angle with hydrogen kept exactly at the value the separate
                    predicates are centred on (D-529); held_angles: all other angles too
  same_weights_mp2_angles  same_weights with its angles, like its bonds, centred on the MP2/cc-pVTZ minimum (hybrid_mp2 runs)
  practised         MP2/cc-pVTZ bonds and angles at 3 mA and 0.3 deg (hybrid_mp2 runs)
  distinct_width    the hybrid with sigma_x applied to each distinct bond over the
                    symmetric displacements instead of Eq. (5)
  one_hessian       what an ordinary frequency calculation gives: its Hessian at the
                    uncorrected minimum, the centre moved to the bond targets by linear response
Each prior is also fitted with the 0.1% floor lowered (FLOORS), and (D-504)
  "shared"          with weights that treat the correction's error as common to the species
                    (SHARED), along each of the parent's principal axes, beside the stated
                    uncertainty and an independent part
  "no electronic"   with Eq. (7) and without the electronic contribution the runs add
  "A and B"         with Eq. (7), planar molecules only: without C, whose error a planar force
                    field ties to those of A and B
  "published"       with the corrections the reference's own source prints, at a high level of
                    theory (docs/paper/published_corrections.json), instead of the fit level's, our
                    electronic contribution, and weights of the same form as "shared", ten times
                    tighter. Species and constants the source does not print are left out

The comparisons that can end in "more accurate" are COMPARISONS, by one rule (``outcome``): the
adjusted interval lies on one side of zero for both data weights and every version of the
separate predicates (D-514).

``power`` asks what these comparisons can show at all: with structures drawn from one prior or
the other (at the size of the errors the class offsets leave) and errors of the constants drawn
from either data covariance, what mean difference is expected and how often the rule is met; and
which rms z a perfectly calibrated posterior gives.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares, minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_benchmark as pb  # noqa: E402
import paper_prior_shape as ps  # noqa: E402

FLOORS = (1e-3, 3e-4, 1e-4)
#: D-504 h, q: common and independent relative error of a constant.
#: The shared-error weights (D-508 h, i): the relative error common to the species, and the independent
#: one of a species without deuterium and with it.
SHARED = {"shared": (1e-3, 1e-4, 3e-4), "shared, 0.001%": (1e-3, 1e-5, 3e-4), "published": (1e-4, 1e-5, 5e-5)}
PRACTISED = (0.003, 0.3)        # A, degrees
UNDETERMINED_ANG = 0.1          # a bond the constants leave this uncertain is not determined by them
CONTRADICT_ANG = 1e-4           # held values that miss each other by more (A; 0.0075 deg) are refused; the saved minima have their symmetry to 3e-5
#: D-529: the other common practice, some parameters held at computed values and the rest from the constants alone.
HELD = {"held_hydrogen": "bonds and angles with hydrogen held at the computed values, the rest from the constants",
        "held_angles": "the same, all other angles held too"}


class Inputs:
    """One saved fit, with the symmetric displacements at its answer as unknowns."""

    def __init__(self, path: Path, elems):
        from backend.quantum import _detect_bonds
        from backend.symmetry import create_symmetry
        self.z = z = dict(np.load(path))
        self.elems, self.x = list(elems), z["coords_answer"]
        self.V = ps.symmetric_space(self.elems, self.x)
        # The surface, as the energy (Ha) of a displacement from the answer (A).
        H = z["hessian_ha_per_bohr2"] / ps.BOHR ** 2
        self.H = self.V.T @ ((H + H.T) / 2) @ self.V
        step = (self.x - z["coords_gradient"]).ravel()
        g = z["gradient_ha_per_bohr"] / ps.BOHR + ((H + H.T) / 2) @ step
        self.alpha = float(z["alpha_per_ha"])
        self.u0 = -np.linalg.solve(self.H, self.V.T @ g)      # the quadratic's own minimum
        pairs = [(int(i), int(j)) for i, j in _detect_bonds(self.x, self.elems)]
        tri = ps.valence_angles(pairs, self.x)
        self.bonds, self.angles = ps.distinct(pairs, self.V, self.x), ps.distinct(tri, self.V, self.x)

    def coords(self, u):
        return self.x + (self.V @ u).reshape(self.x.shape)

    # -- the data ------------------------------------------------------------------

    def covariance(self, weights=1e-3):
        """Eq. (7) with the floor ``weights``, or a shared-error model (SHARED)."""
        z = self.z
        s, ax, sp = z["sigma_correction_mhz"], z["constant_axis"], z["constant_species"]
        B = np.abs(z["observed_mhz"])
        if weights in SHARED:
            common, plain, heavy = SHARED[weights]
            deuterated = (z["masses"][:, np.array(self.elems) == "H"] > 1.5).any(axis=1)
            own = np.where(deuterated, heavy, plain)[z["constant_species"]]
            M = common * B[:, None] * self.axis_shares()
            return M @ M.T + np.diag(z["sigma_stated_mhz"] ** 2 + (own * B) ** 2)
        ind = np.maximum(z["sigma_stated_mhz"], weights * B)
        R = z["axis_correlation"][np.ix_(ax, ax)] * np.where(sp[:, None] == sp[None], 1.0, float(z["rho"]))
        return np.diag(ind ** 2) + s[:, None] * R * s[None]

    def axis_shares(self):
        """(constants x 3): how much of an error along each of the first species' principal
        axes a constant takes up, the squared cosines between the axes. The identity's rows
        unless substitution turns the axes."""
        def axes(m):
            y = self.x - m @ self.x / m.sum()
            return np.linalg.eigh((m[:, None] * y).T @ y)[1][:, ::-1]      # columns a, b, c
        z = self.z
        U = axes(z["masses"][0])
        return np.array([(axes(z["masses"][int(q)])[:, int(a)] @ U) ** 2
                         for q, a in zip(z["constant_species"], z["constant_axis"])])

    def constant_names(self, mol):
        """(species name, axis 0-2) of each constant."""
        z, known = self.z, [(np.asarray(i["masses"], float), i["name"]) for i in pb.isotopologue_inputs(mol)]
        names = [next(n for m, n in known if np.allclose(m, own, atol=1e-6)) for own in z["masses"]]
        return [(names[int(q)], int(a)) for q, a in zip(z["constant_species"], z["constant_axis"])]

    def measured_mhz(self, mol):
        """The measured ground-state constants. The saved ``observed_mhz`` are not these: the engine
        had already added its corrections, so they equal ``target_mhz``."""
        z, known = self.z, [(np.asarray(i["masses"], float), dict(zip(i["components"], i["obs_b0_mhz"]))) for i in pb.isotopologue_inputs(mol)]
        own = [next(b for m, b in known if np.allclose(m, q, atol=1e-6)) for q in z["masses"]]
        return np.array([own[int(q)]["ABC"[int(a)]] for q, a in zip(z["constant_species"], z["constant_axis"])], dtype=float)

    def published(self, mol, species: dict):
        """(target, kept): the measured B0 with a source's printed corrections {name: {"vib_mhz":
        [A, B, C], "other_mhz": [...]}} and the electronic term of the run, and which of them it prints."""
        z = self.z
        add = np.full(len(z["constant_axis"]), np.nan)
        for i, (n, a) in enumerate(self.constant_names(mol)):
            s = species.get(n) or {}
            vib = (s.get("vib_mhz") or [None] * 3)[a]
            if vib is not None:
                add[i] = vib + z["electronic_mhz"][i] + (s.get("other_mhz") or [0.0] * 3)[a]
        return self.measured_mhz(mol) + add, np.isfinite(add)

    def model_mhz(self, u) -> np.ndarray:
        """The rigid constants of the structure at u, in the order of the data."""
        from backend.spectral.centrifugal_distortion import _INERTIA_TO_MHZ
        x, m = self.coords(u), np.asarray(self.z["masses"], dtype=float)          # the engine's own formula, all species at once
        r = x - (m @ x / m.sum(1)[:, None])[:, None]
        second = np.einsum("si,six,siy->sxy", m, r, r, optimize=True)
        moments = np.linalg.eigvalsh(np.trace(second, axis1=1, axis2=2)[:, None, None] * np.eye(3) - second)
        return (_INERTIA_TO_MHZ / moments)[self.z["constant_species"].astype(int), self.z["constant_axis"].astype(int)]

    def data(self, weights=1e-3, target=None, keep=None):
        z = self.z
        keep = np.arange(len(z["target_mhz"])) if keep is None else np.flatnonzero(keep)
        L = np.linalg.cholesky(self.covariance(weights)[np.ix_(keep, keep)])
        target = z["target_mhz"] if target is None else target
        return lambda u: solve_triangular(L, (target - self.model_mhz(u))[keep], lower=True)

    def classic_data(self):
        """Each constant weighted on its own, as paper_benchmark.me_targets does: the stated
        and the correction uncertainty combined, with no floor."""
        z = self.z
        sigma = np.hypot(z["sigma_stated_mhz"], z["sigma_correction_mhz"])
        return lambda u: (self.model_mhz(u) - z["target_mhz"]) / sigma

    def information(self, weights=1e-3):
        return self.information_of(self.data(weights))

    def information_of(self, f):
        h, d = 1e-5, self.V.shape[1]
        J = np.array([(f(h * e) - f(-h * e)) / (2 * h) for e in np.eye(d)]).T
        return J.T @ J

    # -- the priors: functions of u giving whitened rows, and their precision -------

    def surface(self, alpha=None):
        L = np.linalg.cholesky((self.alpha if alpha is None else alpha) * self.H)
        return lambda u: L.T @ (u - self.u0)

    def predicates(self, terms):
        """terms: (member, centre, width)."""
        return lambda u: np.array([(ps.value(self.coords(u), m) - c) / w for m, c, w in terms])

    def held_terms(self, pairs: dict, which: str) -> list:
        """[(member, value)] of the held parameters (HELD), at the values the separate predicates are centred on: bond
        targets where there are any, else the theory minimum. These never contradict each other: the theory minimum with
        every hydrogen moved along its own bond to the target has them all. None for a molecule in which ``which``
        holds nothing or leaves nothing free."""
        every, theory = [tuple(m) for m, _ in self.bonds + self.angles], self.z["coords_theory"]
        held = [m for m in every if "H" in [self.elems[i] for i in m] or (which == "held_angles" and len(m) == 3)]
        if not held or len(held) == len(every):
            return None
        return [(m, pairs.get(tuple(sorted(m)), ps.value(theory, m))) for m in held]

    def spanned(self) -> bool:
        """Do the bonds and angles reach every symmetric displacement? Not if an angle above LINEAR_DEG, which is not among
        them, has one of its own (C-C-N in methacrylonitrile, 178 degrees)."""
        rows = np.array([r / np.linalg.norm(r) for _, r in (*self.bonds, *self.angles)])
        return bool(np.linalg.matrix_rank(rows, tol=1e-6) == self.V.shape[1])

    def matched_terms(self):
        """The matched diagonal prior (D-502 a), centred on the tilted minimum."""
        if not self.spanned():
            raise SystemExit("the bonds and angles do not span the symmetric displacements (a nearly linear angle?): no diagonal prior to match")
        w, prec = ps.matched_diagonal(np.linalg.inv(self.alpha * self.H), self.bonds, self.angles)
        c = self.z["coords_tilted_minimum"]
        return [(m, ps.value(c, m), float(s)) for (m, _), s in zip(self.bonds + self.angles, w)], prec

    def fit(self, *rows):
        """The structure at which the sum of squares of all rows is least. Least squares brings it near; ``minimum`` goes the
        rest and refuses an unfinished fit (D-530: with shared errors furan's was 11 mA short after 2000 steps)."""
        every = lambda u: np.concatenate([r(u) for r in rows])  # noqa: E731
        near = least_squares(every, np.zeros(self.V.shape[1]), xtol=1e-13, ftol=1e-13, gtol=1e-13, x_scale=1e-3, max_nfev=100).x
        return self.coords(minimum(every, near))

    def fit_held(self, data, terms):
        """The data alone, each term (member, value) kept at its value exactly; None where a bond then stays undetermined.
        The unknowns are the displacements that leave the held members alone; the rest of the displacement is solved for.
        (Very narrow predicates do not do: held angles that depend on each other, those of a ring or a planar atom, agree
        only as well as the saved minimum is symmetric, and what is left over, times the error of the two-point
        derivatives in ``fit``, moved bonds by up to 3 mA.)"""
        from scripts.mixed_estimation_baseline import _ANGLE_SIGMA_PER_ANG
        row, unit = dict(self.bonds + self.angles), np.array([1.0 if len(m) == 2 else _ANGLE_SIGMA_PER_ANG for m, _ in terms])
        J = np.array([row[m] for m, _ in terms]) / unit[:, None]
        _, s, v = np.linalg.svd(J)
        free, back = v[(s > 1e-6 * s[0]).sum():].T, np.linalg.pinv(J, rcond=1e-6)
        F = free.T @ self.information_of(data) @ free
        w = np.linalg.eigvalsh(F)
        if not (w[0] > 1e-12 * w[-1] and ps.sd(np.linalg.inv(F), [(m, r @ free) for m, r in self.bonds]).max() < UNDETERMINED_ANG):
            return None

        def onto(t):
            u = free @ t
            for _ in range(200):
                miss = np.array([ps.value(self.coords(u), m) - c for m, c in terms]) / unit
                step = back @ miss
                u = u - step
                if np.abs(step).max() < 1e-13:
                    break
            if not np.abs(miss).max() < CONTRADICT_ANG or np.abs(step).max() >= 1e-13:
                raise ValueError(f"no structure has the held values together (off by {1e3 * np.abs(miss).max():.3f} mA)")
            return u
        return self.coords(onto(minimum(lambda t: data(onto(t)), np.zeros(free.shape[1]))))


def minimum(f, start, h=3e-5) -> np.ndarray:
    """The unknowns (A) at which the sum of squares of the rows f is least, reached from ``start``: Newton steps in a trust
    region, with the rows' second derivatives, which decide where the rows cannot be met. Raises unless the curvature there
    is positive and the step still to be made below 1e-6 A."""
    start = np.asarray(start, dtype=float)
    e = h * np.eye(len(start))

    def slope(t):
        return np.array([f(t + x) - f(t - x) for x in e]) / (2 * h)

    def curvature(t):
        r, J = f(t), slope(t)
        bend = lambda x: (f(t + x) + f(t - x)) @ r - 2 * r @ r  # noqa: E731
        own = np.array([bend(x) for x in e])
        B = np.diag(2 * own)                                      # bend(2x) - 2 bend(x) for a quadratic
        for i, j in itertools.combinations(range(len(e)), 2):
            B[i, j] = B[j, i] = bend(e[i] + e[j]) - own[i] - own[j]
        return J @ J.T + B / (2 * h ** 2)
    half, gradient = lambda t: f(t) @ f(t) / 2, lambda t: slope(t) @ f(t)  # noqa: E731
    t = minimize(half, start, jac=gradient, hess=curvature, method="trust-exact",
                 options={"initial_trust_radius": 1e-3, "max_trust_radius": 0.05, "gtol": 1e-6, "maxiter": 2000}).x
    H, end = curvature(t), t
    for _ in range(5):                                            # the last steps, too small for the sum itself to tell better from worse
        step = -np.linalg.solve(H, gradient(end))
        end = end + step
    if not (np.linalg.eigvalsh(H)[0] > 0 and np.abs(end - t).max() < 1e-5 and np.abs(step).max() < 1e-6):
        raise ValueError(f"the fit did not converge (off by {1e3 * max(np.abs(end - t).max(), np.abs(step).max()):.1e} mA)")
    return end


def aligned(x, ref):
    """x moved and turned onto ref (least squares over the atoms, no reflection)."""
    x, c = np.asarray(x, float), np.mean(ref, axis=0)
    y = x - x.mean(axis=0)
    u, _, vt = np.linalg.svd(y.T @ (ref - c))
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    return y @ u @ vt + c


#: What the refits depend on. They are stored with it, so a table never mixes two versions.
SCRIPTS = hashlib.sha256(b"".join((Path(__file__).resolve().parent / f).read_bytes() for f in ("paper_controls.py", "paper_prior_shape.py"))).hexdigest()[:16]


def one_hessian(inp: Inputs, x0, H0, targets: dict, tol=1e-6):
    """D-504 o: the prior an ordinary frequency calculation gives. Its Hessian ``H0`` (Ha/Bohr^2)
    at the theory minimum ``x0``, Eq. (5)'s lambda, and a centre moved by linear response until
    the bonds have their ``targets`` {(i, j): A}. Returns (rows, centre)."""
    from backend.quantum import _detect_bonds
    x0 = np.asarray(x0, float)
    V, H = ps.symmetric_space(inp.elems, x0), np.asarray(H0, float).reshape(x0.size, -1) / ps.BOHR ** 2
    H = V.T @ ((H + H.T) / 2) @ V
    pairs = [(int(i), int(j)) for i, j in _detect_bonds(x0, inp.elems)]
    lam = ps.KELVIN_PER_HARTREE / ps.prior_widths(x0, H0, pairs, ps.valence_angles(pairs, x0), float(inp.z["sigma_x_ang"]))["temperature_k"]
    x = x0.copy()
    for _ in range(50 if targets else 0):                                    # sulfur dioxide has no offset, so its minimum stays
        rows = ps.distinct(list(targets), V, x)
        J, miss = np.array([q for _, q in rows]), np.array([targets[m] - ps.value(x, m) for m, _ in rows])
        if np.abs(miss).max() < tol:
            break
        C = np.linalg.solve(H, J.T)
        x = x + (V @ (C @ np.linalg.lstsq(J @ C, miss, rcond=None)[0])).reshape(x.shape)
    if targets and np.abs(miss).max() >= tol:
        raise ValueError(f"the bonds do not reach their targets (off by {1e3 * np.abs(miss).max():.3f} mA)")
    L = np.linalg.cholesky(lam * H)
    return (lambda u: L.T @ (V.T @ (aligned(inp.coords(u), x) - x).ravel())), x


def hessians(out_dir: Path) -> None:
    """One Hessian at the uncorrected theory minimum of every molecule with a saved full fit, and its CPU
    seconds: the vibrational corrections cost 2(3N-6) + 1 of them (3N-5 if linear), which the runs do not
    time apart from the fit."""
    pool = molecules()                                   # first: it puts the engine on the path
    from backend.registry import get_backend
    for npz in sorted(out_dir.glob("*_hybrid*_inputs.npz")):
        run = json.loads((out_dir / f"{npz.name[:-len('_inputs.npz')]}.json").read_text())
        level, key = run["level"], run["key"]
        dest, x0 = out_dir / f"{level}_{key}_theory_hessian.npz", np.load(npz)["coords_theory"]
        if run["data"] != "full" or dest.exists():
            continue
        (method, basis), mol = pb.LEVELS[level], pool[key]
        with contextlib.redirect_stdout(io.StringIO()):
            c0 = pb._cpu_seconds()
            H = get_backend("pyscf_hf")(elems=list(mol.elems), method=method, basis=basis).run_hessian(x0).hessian_bohr
            seconds = pb._cpu_seconds() - c0
        tmp = dest.with_name(f"{dest.stem}.tmp{os.getpid()}.npz")
        np.savez(tmp, coords=x0, hessian_bohr=np.asarray(H, float).reshape(x0.size, x0.size), cpu_seconds=seconds)
        os.replace(tmp, dest)
        print(dest.name, flush=True)


def corrections_seconds(path: Path) -> float:
    """CPU seconds the vibrational corrections take, from one timed Hessian (``hessians``)."""
    z = np.load(path)
    x = z["coords"] - z["coords"].mean(axis=0)
    linear = np.linalg.matrix_rank(x, tol=1e-3) == 1
    return float(z["cpu_seconds"]) * (2 * (x.size - (5 if linear else 6)) + 1)


def with_offset(level: str, a: str, b: str) -> bool:
    """Has this pair of elements a class offset? A run's ``tilt_pairs`` do not tell: once one bond has an offset
    the surface is shifted for every bond, those without one to their theory length (N-N in 1,2,4-triazole)."""
    from backend.spectral.bond_offset_tilt import bond_class
    return bond_class(a, b) in ps.pooled_errors(level)


def predicate_widths(inp: Inputs, mol, level=None, angle_deg=None, angle_times=1.0) -> list:
    """[(name, width)] of the separate predicates, A and degrees: sigma_x and the benchmark's angle width, or with
    ``level`` the errors the reference pool shows, by kind of bond (for the angles ``angle_deg`` instead, if given).
    A bond whose class has no offset keeps sigma_x. ``angle_times`` widens or narrows the angles alone."""
    from scripts.mixed_estimation_baseline import _ANGLE_SIGMA_PER_ANG
    s, own = float(inp.z["sigma_x_ang"]), ps.class_widths(level) if level else {}

    def bond(pairs):
        a, b = (mol.elems[i] for i in pairs[0])
        return own.get(ps.table_3_kind(a, b), s) if level and with_offset(level, a, b) else s
    return [*((n, bond(pairs)) for n, pairs in mol.bonds.items()),
            *((n, angle_times * ((angle_deg or ps.ANGLE_ERROR_DEG[level]) if level else s * _ANGLE_SIGMA_PER_ANG)) for n in mol.angles or {})]


def benchmark_prior(inp: Inputs, mol, centres, angles_at=None, level=None, angle_deg=None, angle_times=1.0):
    """The benchmark's baseline predicates (paper_benchmark.me_fit) on symmetric structures. The angles are
    centred on the fit level's own minimum, or on the structure ``angles_at``; the widths are
    predicate_widths(level, angle_deg, angle_times)."""
    ref = {**mol.internal_coordinates(inp.z["coords_theory"] if angles_at is None else angles_at),
           **{k: v for k, v in centres.items() if k in mol.bonds}}
    names = predicate_widths(inp, mol, level, angle_deg, angle_times)

    def rows(u):
        got = mol.internal_coordinates(inp.coords(u))
        return np.array([(got[n] - ref[n]) / w for n, w in names])
    return rows


def targets_before_the_rings(level: str, mol, theory) -> dict:
    """{(i, j): A}: the class targets before the engine fits them to the theory's angles (theory length less offset),
    a step that moves ring bonds of thiophene and thiazole by up to 20 mA at HF (D-518)."""
    from backend.quantum import _detect_bonds
    from backend.spectral.bond_offset_tilt import bond_class
    x, elems = np.asarray(theory, float), list(mol.elems)
    off = {c: float(np.mean([e for v in d["errors_ang"].values() for e in v])) for c, d in ps.pooled_errors(level).items()}
    return {(i, j): float(np.linalg.norm(x[i] - x[j])) - off.get(bond_class(elems[i], elems[j]), 0.0)
            for i, j in (tuple(sorted(map(int, p))) for p in _detect_bonds(x, elems))}


def out_of_plane(x) -> float:
    """The largest distance (mA) of an atom from the molecule's best plane."""
    y = np.asarray(x, dtype=float) - np.mean(x, axis=0)
    return 1e3 * float(np.abs(y @ np.linalg.svd(y)[2][-1]).max())


def molecules() -> dict:
    """{key: molecule}. They do not depend on the level, and _setup takes only one level per process."""
    aub = sys.modules.get("scripts.accuracy_upgrades_benchmark") or pb._setup("hf")[2]
    return pb.molecule_pool(aub)


def label(weights) -> str:
    return weights if isinstance(weights, str) else f"{100 * weights:g}%"


def published_table() -> dict:
    """The molecules whose source prints CCSD(T) corrections for every species that is fitted. The file
    also holds lower-level and incomplete ones, for the comparison of corrections in S2."""
    p = pb.ROOT / "docs" / "paper" / "published_corrections.json"
    return {k: v for k, v in json.loads(p.read_text()).items() if v["high_level"]}


#: A reference structure that the constants alone, with its source's own corrections, move by more than this in a bond
#: (mA) is left out of a second average (D-518; before, D-512, it was a miss of 0.05% in a constant, which says little about a bond).
SHIFT_MA = 0.5


def reference_misses(mol, species: dict) -> list:
    """[(species name, axis 0-2, relative difference)]: the measured constants with a source's corrections
    and our electronic term, against the rigid constants of the reference structure the fits are scored by."""
    from backend.spectral.centrifugal_distortion import rotational_constants_mhz
    from backend.spectral.correction_models import M_E_OVER_M_P
    g = json.loads((pb.ROOT / "docs" / "paper" / "electronic_g.json").read_text())[mol.key]
    x, out = pb.reference_coords(mol), []
    for i in pb.isotopologue_inputs(mol):
        s = species.get(i["name"])
        if s is None:
            continue
        model = rotational_constants_mhz(x, np.asarray(i["masses"], float))
        for c, b in zip(i["components"], i["obs_b0_mhz"]):
            a = "ABC".index(c)
            elec = -M_E_OVER_M_P * g[i["name"]][a] * b
            if s["vib_mhz"][a] is not None:
                out.append((i["name"], a, (b + s["vib_mhz"][a] + elec + (s.get("other_mhz") or [0.0] * 3)[a]) / float(model[a]) - 1.0))
    return out


def second_reference(key: str):
    """Formaldehyde's experimental r_e (Lohilahti 2006). Its main reference, a semi-experimental structure, misses
    its own constants by up to 0.17%, this one by 0.05% (D-514)."""
    from dev.validation_molecules.formaldehyde import GEOMETRY_RE_EXP
    return {"formaldehyde": GEOMETRY_RE_EXP}.get(key)


#: D-524, added after the HF results had been read: every width of a prior times these, no verdict. sigma_x stays what it is.
WIDTH_TIMES = (0.25, 0.35, 0.5, 0.71, 1.0, 1.41, 2.0, 2.83, 4.0)


def width_curve(inp: Inputs, separate, data: dict, score) -> dict:
    """{"hybrid" | "separate": {times: {weights: score}}} with all widths of each prior, bonds and angles, times a factor."""
    def wider(rows, k):
        return lambda u: rows(u) / k
    return {who: {f"{k:g}": {label(w): score(inp.fit(data[w], wider(rows, k))) for w in (1e-3, "shared")} for k in WIDTH_TIMES}
            for who, rows in (("hybrid", inp.surface()), ("separate", separate))}


def width_lines(c, sigma_ma: float) -> list:
    """The curve's means over the molecules, bond RMS in mA. ``sigma_ma``: the level's own sigma_x."""
    lines = ["", "Every width times a factor (D-524: added after the HF results had been read, no verdict), mean bond RMS, mA:", "",
             "| times | sigma_x, mA | hybrid, Eq. (7) | separate predicates, in symmetry, Eq. (7) | hybrid, shared | separate predicates, shared |", "|---:|---:|---:|---:|---:|---:|"]
    for k in (f"{k:g}" for k in WIDTH_TIMES):
        mean = [np.mean([x["width_curve"][who][k][w]["bond_rms_ma"] for x in c]) for w in WEIGHTS for who in ("hybrid", "separate")]
        lines.append(f"| {k} | {float(k) * sigma_ma:.1f} | " + " | ".join(f"{v:.3f}" for v in mean) + " |")
    return lines


def fits(run: dict, npz: Path, mol, theory_hessian=None) -> dict:
    inp, arm = Inputs(npz, mol.elems), run["arm"]
    if not run.get("electronic_term"):
        raise SystemExit(f"{run['level']} {run['key']} {arm}: a run without the electronic contribution (PAPER_ELECTRONIC=1)")
    kinds, z = [*FLOORS, *SHARED][:-1], inp.z
    bare = z["target_mhz"] - z["electronic_mhz"]
    data = {f: inp.data(f) for f in kinds}
    data["no electronic"] = inp.data(1e-3, bare)
    if out_of_plane(inp.x) < 1e-3:
        data["A and B"] = inp.data(1e-3, keep=z["constant_axis"] != 2)
    printed = {}
    if mol.key in published_table():
        target, keep = inp.published(mol, published_table()[mol.key]["species"])
        if keep.any():
            data["published"] = inp.data("published", target, keep)
            printed = {"constants": int(keep.sum()), "of": len(keep), "level": published_table()[mol.key]["level"],
                       "reference_misses": max((v for *_, v in reference_misses(mol, published_table()[mol.key]["species"])), key=abs)}
            kinds.append("published")
    out = {"key": run["key"], "level": run["level"], "arm": arm, "data": run["data"], "commit": run["provenance"]["commit"],
           "exact_step": run["exact_step"], "sigma_x_ang": float(z["sigma_x_ang"]), "directions": int(inp.V.shape[1]), "published": printed,
           "distinct": {"bonds": len(inp.bonds), "angles": len(inp.angles)}, "fits": {}}
    second = second_reference(mol.key)

    def score(x):
        from scripts.mixed_estimation_baseline import rms_bond_error
        return {**pb.score_coords(mol, x), **({} if second is None else {"second_bond_rms_ma": rms_bond_error(mol, x, second)[0]})}

    def scan(name, prior):
        out["fits"][name] = {label(f): score(inp.fit(d, prior)) for f, d in data.items()}
    cov = np.linalg.inv(inp.alpha * inp.H)
    scan("hybrid_quadratic", inp.surface())
    pairs = {tuple(sorted(map(int, p))): float(t) for p, t in zip(z["tilt_pairs"], z["tilt_targets_ang"])}
    centres, _ = pb.bond_centres(mol, z["coords_theory"], pairs)
    scan("same_weights", benchmark_prior(inp, mol, centres))
    out["width_curve"] = width_curve(inp, benchmark_prior(inp, mol, centres), data, score)
    scan("angles_half", benchmark_prior(inp, mol, centres, angle_times=0.5))
    scan("angles_double", benchmark_prior(inp, mol, centres, angle_times=2.0))
    out["fits"]["classic"] = {"0.1%": score(inp.fit(inp.classic_data(), benchmark_prior(inp, mol, centres)))}
    if arm == "hybrid":
        scan("class_widths", benchmark_prior(inp, mol, centres, level=run["level"]))
        out["fits"]["classic_theory"] = {"0.1%": score(inp.fit(inp.classic_data(), benchmark_prior(inp, mol, {})))}
        scan("class_widths_less_ammonia", benchmark_prior(inp, mol, centres, level=run["level"], angle_deg=ps.ANGLE_ERROR_LESS_AMMONIA_DEG[run["level"]]))
    part = 1e-3 * TARGET_ERROR_MA[run["level"]] / float(z["sigma_x_ang"])
    if arm == "hybrid":                                           # D-518: both priors of question 2(b) at the size of the pool's errors
        scan("hybrid_pool_size", inp.surface(inp.alpha / part ** 2))
    out["matched_exists"] = inp.spanned()                         # else this molecule goes without that prior, and the tables say so (D-521)
    if out["matched_exists"]:
        terms, prec = inp.matched_terms()
        scan("matched", inp.predicates(terms))
        if arm == "hybrid":
            scan("matched_pool_size", inp.predicates([(m, c, part * w) for m, c, w in terms]))
    alt = float(np.mean(ps.sd(np.linalg.inv(inp.H), inp.bonds) ** 2)) / float(z["sigma_x_ang"]) ** 2
    scan("distinct_width", inp.surface(alt))
    if theory_hessian is not None:
        if np.abs(theory_hessian["coords"] - z["coords_theory"]).max() > 1e-4:
            raise SystemExit(f"{run['key']}: the frequency calculation is of another theory minimum")
        prior, centre = one_hessian(inp, theory_hessian["coords"], theory_hessian["hessian_bohr"], pairs)
        scan("one_hessian", prior)
        if arm == "hybrid":
            raw = targets_before_the_rings(run["level"], mol, z["coords_theory"])
            raw = {m: t for m, t in raw.items() if m in pairs}
            scan("one_hessian_unadjusted", one_hessian(inp, theory_hessian["coords"], theory_hessian["hessian_bohr"], raw)[0])
            scan("same_weights_unadjusted", benchmark_prior(inp, mol, pb.bond_centres(mol, z["coords_theory"], raw)[0]))
            out["targets_moved_ma"] = 1e3 * max((abs(raw[m] - pairs[m]) for m in raw), default=0.0)
        c = z["coords_tilted_minimum"]
        out["one_hessian_centre_differs_ma"] = 1e3 * max(abs(ps.value(centre, m) - ps.value(c, m)) for m, _ in inp.bonds)
        out["one_hessian_centre_differs_deg"] = max((abs(ps.value(centre, m) - ps.value(c, m)) for m, _ in inp.angles), default=0.0)
    if arm == "hybrid_mp2" and run.get("theory_mp2"):
        c = np.asarray(run["theory_mp2"]["coords"], dtype=float)
        scan("same_weights_mp2_angles", benchmark_prior(inp, mol, centres, c))
        scan("practised", inp.predicates([(m, ps.value(c, m), PRACTISED[len(m) - 2]) for m, _ in inp.bonds + inp.angles]))
    F = {f: inp.information_of(data[f]) for f in kinds}
    out["data_only"] = {}
    for f in kinds:
        w = np.linalg.eigvalsh(F[f])
        sd = ps.sd(np.linalg.inv(F[f]), inp.bonds) if w[0] > 1e-12 * w[-1] else np.full(len(inp.bonds), np.inf)
        sd = np.where(np.isfinite(sd), sd, np.inf)
        out["data_only"][label(f)] = {"bond_sd_ma": [1e3 * float(v) if np.isfinite(v) else None for v in sd],
                                             "determined": bool(sd.max() < UNDETERMINED_ANG)}
    for f in data:
        if out["data_only"].get(label(f), out["data_only"]["0.1%"])["determined"]:
            x = inp.fit(data[f])
            out["fits"].setdefault("none", {})[label(f)] = score(x)
            if f == "published":           # do the constants agree among themselves within these weights?
                e = inp.data("published", target, keep)
                y = inp.V.T @ (x - inp.x).ravel()
                printed |= {"chi2": float(e(y) @ e(y)), "freedom": int(keep.sum()) - inp.V.shape[1]}
    out["data_share"] = {label(f): float(np.trace(np.linalg.solve(F[f] + inp.alpha * inp.H, F[f]))) / inp.V.shape[1]
                         for f in kinds}
    for name in HELD:                     # only where the constants then fix every bond, as for the fit without any prior
        terms = inp.held_terms(pairs, name)
        for f, d in {**data, "own": inp.classic_data()}.items() if terms else ():
            x = inp.fit_held(d, terms)
            if x is not None:
                out["fits"].setdefault(name, {})[label(f)] = score(x)
    out["widths"] = {"bonds": [list(map(int, m)) for m, _ in inp.bonds], "angles": [list(map(int, m)) for m, _ in inp.angles],
                     "surface_bond_ma": list(1e3 * ps.sd(cov, inp.bonds)), "surface_angle_deg": list(ps.sd(cov, inp.angles))}
    if out["matched_exists"]:
        diag = np.linalg.inv(prec)
        out["widths"] |= {"matched_bond_ma": list(1e3 * ps.sd(diag, inp.bonds)), "matched_angle_deg": list(ps.sd(diag, inp.angles))}
    # The checks. The benchmark's baseline, refitted free of the point group from the
    # saved arrays, must be the stored one; and how far from planar or symmetric it is.
    base, s = ("me_w" if arm == "hybrid" else "me_w_mp2"), float(z["sigma_x_ang"])
    f, V = data[1e-3], inp.V

    def free(c, cov=z["cov_mhz2"], target=z["target_mhz"]):       # the data rows at any geometry, not only symmetric ones
        from backend.spectral.centrifugal_distortion import rotational_constants_mhz
        abc = [rotational_constants_mhz(c, m) for m in z["masses"]]
        calc = [abc[int(q)][int(a)] for q, a in zip(z["constant_species"], z["constant_axis"])]
        return solve_triangular(np.linalg.cholesky(cov), target - np.array(calc), lower=True)
    x_free = pb.me_fit(mol, None, z["coords_theory"], s, centres=centres, data_rows=free)
    # The baseline as run with the other weights and centres: a full refit, free to leave the point group.
    out["free_baseline"], shared = {"same_weights": {"0.1%": score(x_free)}}, inp.covariance("shared")
    again = lambda cov, target, at: score(pb.me_fit(mol, None, at, s, centres=centres, data_rows=lambda c: free(c, cov, target)))  # noqa: E731
    out["free_baseline"]["same_weights"] |= {"shared": again(shared, z["target_mhz"], z["coords_theory"]),
                                             "no electronic": again(z["cov_mhz2"], bare, z["coords_theory"])}
    if "same_weights_mp2_angles" in out["fits"]:                  # the MP2 minimum's angles too, not only its bonds (D-512)
        c = np.asarray(run["theory_mp2"]["coords"], dtype=float)
        out["free_baseline"]["same_weights_mp2_angles"] = {w: again(cov_, z["target_mhz"], c) for w, cov_ in (("0.1%", z["cov_mhz2"]), ("shared", shared))}
    sigma = np.hypot(z["sigma_stated_mhz"], z["sigma_correction_mhz"])
    targets = [{"masses": z["masses"][int(q)], "component": int(a), "value": float(v), "sigma": float(e)}
               for q, a, v, e in zip(z["constant_species"], z["constant_axis"], z["target_mhz"], sigma)]
    x_own = pb.me_fit(mol, targets, z["coords_theory"], s, centres=centres)
    d = np.sqrt(np.diag(z["cov_mhz2"]))
    out["checks"] = {
        "hybrid_moves_ma": abs(out["fits"]["hybrid_quadratic"]["0.1%"]["bond_rms_ma"] - run[arm]["bond_rms_ma"]),
        "free_baseline_differs_ma": abs(score(x_free)["bond_rms_ma"] - run[base]["bond_rms_ma"]),
        "free_own_weights_differs_ma": abs(score(x_own)["bond_rms_ma"] - run["me" if arm == "hybrid" else "me_mp2"]["bond_rms_ma"]),
        "covariance_differs": float(np.abs((inp.covariance() - z["cov_mhz2"]) / np.outer(d, d)).max()),
        "same_rows": float(np.abs(f(np.zeros(V.shape[1])) - free(inp.x)).max())}
    # The quadratic is the surface's at the answer, so its own minimum is not quite the shifted one (D-514).
    out["quadratic_centre_differs_ma"] = max(1e3 * abs(ps.value(inp.coords(inp.u0), m) - ps.value(z["coords_tilted_minimum"], m)) for m, _ in inp.bonds)
    out["free_baseline_out_of_plane_ma"] = out_of_plane(x_free) if out_of_plane(inp.x) < 1e-3 else None
    return out


def fit_all(out_dir: Path, keys=tuple(pb.HELD_OUT), processes: int = 1) -> None:
    """The refits of the runs of ``keys``, the test molecules; the tables use no others. Those of other scripts are made again."""
    todo = []
    for npz in sorted(out_dir.glob("*_inputs.npz")):
        stem = npz.name[:-len("_inputs.npz")]
        result, done = out_dir / f"{stem}.json", out_dir / f"{stem}_controls.json"
        if not result.exists():                                  # the arrays are saved first
            print(f"{stem}: no result file, not refitted", flush=True)
        elif json.loads(result.read_text())["key"] in keys and not (done.exists() and json.loads(done.read_text()).get("scripts") == SCRIPTS):
            todo.append((out_dir, stem))
    if processes == 1:
        for x in todo:
            _fit_one(*x)
        return
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(processes) as pool:
        for x in [pool.submit(_fit_one, *x) for x in todo]:
            x.result()                                           # a failed refit stops the command


def with_mp2_minimum(out_dir: Path, run: dict) -> dict:
    """A run with MP2 targets for the parent alone does not repeat the MP2 minimum its targets come from; it is
    the one in the same molecule's single-substitution run (D-531). Refuses any run whose targets it does not fit."""
    if run.get("arm") != "hybrid_mp2" or run.get("theory_mp2") or run.get("data") != "parent":
        return run
    other = out_dir / f"{run['level']}_{run['key']}_hybrid_mp2_natural.json"
    if not other.exists():
        raise SystemExit(f"{run['level']} {run['key']} parent: the MP2 minimum is in {other.name}, which is missing")
    o = json.loads(other.read_text())
    if o["targets_mp2"] != run["targets_mp2"] or o["provenance"]["commit"] != run["provenance"]["commit"]:
        raise SystemExit(f"{run['level']} {run['key']} parent: {other.name} has other MP2 targets or another commit")
    return {**run, "theory_mp2": o["theory_mp2"]}


def _fit_one(out_dir: Path, stem: str) -> None:
    run = with_mp2_minimum(out_dir, json.loads((out_dir / f"{stem}.json").read_text()))
    mol = molecules()[run["key"]]
    h = out_dir / f"{run['level']}_{run['key']}_theory_hessian.npz"
    r = fits(run, out_dir / f"{stem}_inputs.npz", mol, dict(np.load(h)) if h.exists() else None)
    (out_dir / f"{stem}_controls.json").write_text(json.dumps({**r, "scripts": SCRIPTS}, indent=1))
    print(stem, {k: round(v, 5) for k, v in r["checks"].items()}, flush=True)


#: RMS error of the class-offset bond targets, each pool molecule left out in turn (mA; the paper's Table 1).
TARGET_ERROR_MA = {"hf": 10.4, "b3lyp": 3.8}
MP2_ERROR_MA = 5.0    # assumed; the reference pool has no MP2 minima


def linear_priors(inp: Inputs, mol, level: str) -> dict:
    """{name: (precision, pull)} over the symmetric displacements from the tilted minimum of the
    priors the simulation compares. Only the separate predicates are pulled away from that minimum:
    their angles are centred on the uncorrected theory (D-508 j)."""
    s = float(inp.z["sigma_x_ang"])
    alt = float(np.mean(ps.sd(np.linalg.inv(inp.H), inp.bonds) ** 2)) / s ** 2
    pairs = {tuple(sorted(map(int, p))): float(v) for p, v in zip(inp.z["tilt_pairs"], inp.z["tilt_targets_ang"])}
    centres, _ = pb.bond_centres(mol, inp.z["coords_theory"], pairs)
    want = {**mol.internal_coordinates(inp.z["coords_theory"]), **{k: v for k, v in centres.items() if k in mol.bonds}}
    at, h, k = mol.internal_coordinates(inp.z["coords_tilted_minimum"]), 1e-5, inp.V.shape[1]
    ends = [(mol.internal_coordinates(inp.coords(h * e)), mol.internal_coordinates(inp.coords(-h * e))) for e in np.eye(k)]

    def named(at_level):
        names = predicate_widths(inp, mol, at_level)
        J = np.array([[(a[n] - b[n]) / (2 * h * w) for a, b in ends] for n, w in names])
        return J.T @ J, J.T @ np.array([(want[n] - at[n]) / w for n, w in names])
    none = np.zeros(k)
    M, part = inp.matched_terms()[1], (s / (1e-3 * TARGET_ERROR_MA[level])) ** 2
    return {"surface": (inp.alpha * inp.H, none), "matched": (M, none), "distinct_width": (alt * inp.H, none),
            "surface_pool_size": (part * inp.alpha * inp.H, none), "matched_pool_size": (part * M, none),
            "same_weights": named(None), "class_widths": named(level)}


#: The two data covariances of a verdict: Eq. (7) and the shared-error weights.
WEIGHTS = ("0.1%", "shared")
#: The versions of the separate predicates a verdict must hold against: (words, where the fit is, its name).
VERSIONS = {"hybrid": (("as run", "free_baseline", "same_weights"), ("in symmetry", "fits", "same_weights"),
                       ("in symmetry, one width per kind of bond", "fits", "class_widths")),
            "hybrid_mp2": (("as run", "free_baseline", "same_weights"), ("in symmetry", "fits", "same_weights"),
                           ("MP2's angles", "free_baseline", "same_weights_mp2_angles"),
                           ("MP2's angles, in symmetry", "fits", "same_weights_mp2_angles"))}
#: What can end in "more accurate", at each level (D-514): (data, arm).
COMPARISONS = (("full", "hybrid"), ("full", "hybrid_mp2"), ("natural", "hybrid"))
FAMILY = 2 * len(COMPARISONS)       # both levels


def simulated(inp: Inputs, mol, level: str, truth: str, draws: int, rng, size_ma=None, errors="0.1%") -> dict:
    """{(weights, prior): the bond RMS error (mA) of its fit in each draw}, in the linear model. The true
    structure departs from the prior's centre as ``truth`` says, its bonds by ``size_ma`` in all
    (TARGET_ERROR_MA; 0 for the prior's own size). ``errors``: the weights whose covariance the errors
    of the constants really have, or None for exact constants. Also "z": the squared z of each distinct bond in
    the hybrid with the weights of Eq. (7). All fits of a draw see the same truth and the same errors."""
    h, k = 1e-5, inp.V.shape[1]
    J = np.array([(inp.model_mhz(h * e) - inp.model_mhz(-h * e)) / (2 * h) for e in np.eye(k)]).T
    P = linear_priors(inp, mol, level)
    bonds = np.array([r for _, r in inp.bonds])
    C = np.linalg.inv(P[truth][0])
    size = TARGET_ERROR_MA[level] if size_ma is None else size_ma
    scale = 1e-3 * size / float(np.sqrt(np.mean(ps.sd(C, inp.bonds) ** 2))) if size else 1.0
    u = scale * np.linalg.cholesky(C) @ rng.standard_normal((k, draws))
    cov = {w: inp.covariance(1e-3 if w == "0.1%" else w) for w in WEIGHTS}
    wrong = np.linalg.cholesky(cov[errors]) @ rng.standard_normal((len(J), draws)) if errors else np.zeros((len(J), draws))
    out = {}
    for w, S in cov.items():
        G = np.linalg.solve(S, J).T
        F = G @ J
        for name, (p, pull) in P.items():
            err = bonds @ (np.linalg.solve(F + p, F @ u + G @ wrong + pull[:, None]) - u)
            out[w, name] = 1e3 * np.sqrt(np.mean(err ** 2, axis=0))
            if (w, name) == ("0.1%", "surface"):
                out["z"] = (err / ps.sd(np.linalg.inv(F + p), inp.bonds)[:, None]) ** 2
    return out


def has_offset(mol, level: str) -> bool:
    """Does any bond have a class offset? The averages leave out a molecule without one (sulfur dioxide), whatever its targets."""
    return any(with_offset(level, mol.elems[i], mol.elems[j]) for pairs in mol.bonds.values() for i, j in pairs)


def power(out_dir: Path, draws=4000, seed=20261230) -> str:
    """What each comparison can show under its whole rule, whatever the scores are (D-507 v, D-514)."""
    from scipy.stats import t as student
    lines = [f"Simulated with the saved inputs, no score read. Hybrid minus separate predicates, bond RMS (mA); paired t intervals adjusted for {FAMILY} (the study takes the "
             f"wider of it and the bootstrap). True bond lengths depart from the prior's centre by the errors of the class offsets ({TARGET_ERROR_MA['hf']} mA at HF, "
             f"{TARGET_ERROR_MA['b3lyp']} at B3LYP) or, for MP2 targets, by {MP2_ERROR_MA} mA (assumed); in the third case each kind of bond has its own error. The baseline that may leave the plane is not simulated, nor, for MP2 targets, "
             "the versions with MP2's angles, so the chances of a direction are upper bounds. Sulfur dioxide is left out, as in the tables.", "",
             "| level, data, targets | molecules | true covariance of the structure | errors of the constants | "
             + " | ".join(f"{w}, {n}: difference (half-width)" for w in ("Eq. (7)", "shared") for n in ("in symmetry", "width per kind", "matched diagonal"))
             + " | clear of zero with Eq. (7), in symmetry | chance of: more accurate | less accurate | less accurate than the width per kind, both weightings | largest difference not excluded, median (mA; share): Eq. (7), in symmetry | any version simulated, both weightings |",
             "|---|---:|---|---|" + "---|" * 6 + "---:|---:|---:|---:|---|---|"]
    tail, pool = [], molecules()
    for level, (data, arm) in itertools.product(pb.LEVELS, COMPARISONS):
        end = f"_{arm}{'' if data == 'full' else '_' + data}_inputs.npz"
        files = [(k, p) for k in pb.HELD_OUT if (p := out_dir / f"{level}_{k}{end}").exists() and has_offset(pool[k], level)]
        what = f"{level}, {data}, {'class offsets' if arm == 'hybrid' else 'MP2'}"
        if len(files) < 3:
            if files:
                lines.append(f"| {what} | {len(files)} | too few molecules" + " |" * 14)
            continue
        inputs, n = [(Inputs(p, pool[k].elems), pool[k]) for k, p in files], len(files)
        size, need = (MP2_ERROR_MA if arm == "hybrid_mp2" else None), ("same_weights", *(["class_widths"] if arm == "hybrid" else []))
        k_t = student.ppf(1 - 0.025 / FAMILY, n - 1)
        # With MP2 targets the pool's sizes say nothing, so the third truth is for the class offsets only.
        for truth, word in (("surface", "the surface's"), ("matched", "the diagonal one"), ("class_widths", "independent, the pool's sizes"))[:3 if arm == "hybrid" else 2]:
            for errors, state in (("0.1%", "as Eq. (7) says"), ("shared", "as the shared-error weights say"), (None, "none")):
                sims = [simulated(*i, level, truth, draws, np.random.default_rng([seed, j]), 0 if truth == "class_widths" else size, errors) for j, i in enumerate(inputs)]
                d = {(w, q): np.array([x[w, "surface"] - x[w, q] for x in sims]) for w in WEIGHTS for q in ("same_weights", "class_widths", "matched")}
                half = {q: k_t * v.std(axis=0, ddof=1) / np.sqrt(n) for q, v in d.items()}
                mean = {q: v.mean(axis=0) for q, v in d.items()}
                rule = [(w, q) for w in WEIGHTS for q in need]
                better, worse = (np.all([sign * mean[q] + half[q] < 0 for q in rule], axis=0) for sign in (1, -1))
                first, base = ("0.1%", "same_weights"), np.mean([x["0.1%", "same_weights"] for x in sims], axis=0)
                bound = np.abs(mean[first]) + half[first]
                ends = np.array([np.abs(mean[q]) + half[q] for q in rule])
                shares = ends / np.array([np.mean([x[q] for x in sims], axis=0) for q in rule])
                most = ends.max(axis=0), np.take_along_axis(shares, ends.argmax(axis=0)[None], axis=0)[0]
                loses = np.all([mean[w, "class_widths"] - half[w, "class_widths"] > 0 for w in WEIGHTS], axis=0).mean() if "class_widths" in need else np.nan
                lines.append(f"| {what} | {n} | {word} | {state} | " + " | ".join(f"{mean[q].mean():+.3f} ({half[q].mean():.3f})" if q[1] in (*need, "matched") else "-" for q in d)
                             + f" | {np.mean(np.abs(mean[first]) > half[first]):.1%} | {better.mean():.1%} | {worse.mean():.1%} | {'-' if np.isnan(loses) else f'{loses:.1%}'} | {np.median(bound):.2f}; {np.median(bound / base):.0%}"
                             + f" | {np.median(most[0]):.2f}; {np.median(most[1]):.0%} |")
                tail.append(f"{what}: the hybrid's rms z expected at these errors, structure {word}, errors of the constants {state}: {np.median(pooled_z([x['z'] for x in sims])):.2f}")
                if arm == "hybrid":                                       # what question 2(b) can show once the widths have the errors' size
                    e = {(w, q): np.mean([x[w, q].mean() for x in sims]) for w in WEIGHTS for q in ("surface_pool_size", "matched_pool_size")}
                    tail.append(f"{what}: both priors of 2(b) at the size of the pool's errors, structure {word}, errors of the constants {state}: hybrid minus matched "
                                + ", ".join(f"{e[w, 'surface_pool_size'] - e[w, 'matched_pool_size']:+.3f} mA of {e[w, 'matched_pool_size']:.2f} ({'Eq. (7)' if w == '0.1%' else w})" for w in WEIGHTS))
        z = [simulated(*i, level, "surface", draws, np.random.default_rng([seed, 99, j]), 0)["z"] for j, i in enumerate(inputs)]
        tail.append(f"{what}: rms z of a calibrated posterior, 95% band: {bands([i for i, _ in inputs], z)}")
    return "\n".join([*lines, "", *tail])


def pooled_z(squares: list) -> np.ndarray:
    """The rms z over all the molecules' distinct bonds [(bonds x draws), ...], in each draw."""
    return np.sqrt(np.mean(np.concatenate(squares), axis=0))


def bands(inputs: list, squares: list) -> str:
    """The 95% band of a calibrated rms z, for all distinct bonds and for each kind of Table 2."""
    band = lambda v: "{:.2f} to {:.2f}".format(*np.quantile(pooled_z(v), (0.025, 0.975)))  # noqa: E731
    out = [f"all {sum(map(len, squares))} bonds of {len(squares)} molecules {band(squares)}"]
    for kind in ps.TABLE_3:
        at = [np.array([ps.table_3_kind(inp.elems[m[0]], inp.elems[m[1]]) == kind for m, _ in inp.bonds]) for inp in inputs]
        if v := [q[i] for q, i in zip(squares, at) if i.any()]:
            out.append(f"{kind} ({sum(map(len, v))} of {len(v)}) {band(v)}")
    return "; ".join(out)


def z_by_kind(keys, runs, arm: str) -> str:
    """The rms of error over stated width of the hybrid's distinct bonds, all and by kind of Table 2."""
    import paper_figures as pf
    pool, z = molecules(), {}
    for key, run in zip(keys, runs):
        for v, (i, j) in pf.named_z(run, arm).values():
            z.setdefault(ps.table_3_kind(pool[key].elems[i], pool[key].elems[j]), []).append((key, v))
    show = lambda v: f"({len(v)} of {len({k for k, _ in v})}) {np.sqrt(np.mean([q ** 2 for _, q in v])):.2f}"  # noqa: E731
    return "; ".join([f"all {show([q for v in z.values() for q in v])}", *(f"{k} {show(z[k])}" for k in ps.TABLE_3 if k in z)]) if z else "no stated widths"


#: The fits the hybrid is set against: (name in the files, words, the arms that have it).
AGAINST = [("same_weights_mp2_angles", "separate predicates with MP2's angles too, in symmetry", ("hybrid_mp2",)),
           ("matched", "matched diagonal prior", ("hybrid", "hybrid_mp2")),
           ("same_weights", "separate predicates, in symmetry", ("hybrid", "hybrid_mp2")),
           ("angles_half", "the same, the angles' widths halved", ("hybrid", "hybrid_mp2")),
           ("angles_double", "the same, the angles' widths doubled", ("hybrid", "hybrid_mp2")),
           ("class_widths", "separate predicates, in symmetry, one width per kind of bond", ("hybrid",)),
           ("class_widths_less_ammonia", "the same, the angles' width taken without ammonia", ("hybrid",)),
           ("classic", "separate predicates, each constant weighted on its own, in symmetry", ("hybrid", "hybrid_mp2")),
           ("classic_theory", "the same about the uncorrected theory", ("hybrid",)),
           ("practised", "tight predicates on uncorrected MP2 values (3 mA, 0.3 deg)", ("hybrid_mp2",)),
           ("none", "the constants alone", ("hybrid", "hybrid_mp2")),
           ("distinct_width", "the hybrid, width per distinct bond", ("hybrid", "hybrid_mp2")),
           ("hybrid_pool_size", "the hybrid, widths of the pool's size", ("hybrid",)),
           ("one_hessian", "the frequency calculation only", ("hybrid", "hybrid_mp2"))]
#: D-504 k: held-out molecules whose source prints two structures from the same constants, with
#: corrections of two methods, more than 0.5 mA apart in a bond.
DISPUTED = ("aziridine", "formic_acid", "dimethyl_ether", "maleic_anhydride", "thioformaldehyde", "acrolein")
CHECK_MA = 0.01       # D-502: how closely a refit must return the stored score


def words(d) -> str:
    """The direction one adjusted interval allows, or "undecided"."""
    import paper_figures as pf
    return pf.verdict(*pf.interval(d, 1 - 0.05 / FAMILY)).replace("not distinguishable", "undecided")


#: The version whose limit is quoted first, chosen before any result: Eq. (7), predicates held in symmetry (D-518).
MAIN = ("0.1%", "in symmetry")


def outcome(differences: dict) -> str:
    """The one rule (D-514) for {(weights, version): differences}: a direction only if every version's adjusted
    interval allows that same one. A win needs all of them; a loss to one version with both weightings is named (D-518)."""
    got = {k: words(d) for k, d in differences.items()}
    if len(set(got.values())) == 1:
        return next(iter(got.values()))
    lost = [v for v in dict.fromkeys(v for _, v in got) if all(got[w, v] == "less accurate" for w in WEIGHTS)]
    return "undecided" + "".join(f"; less accurate than the predicates '{v}'" for v in lost)


def limits(differences: dict, bases: dict) -> list:
    """The largest difference, either way, inside the adjusted interval (mA), and as a share of the predicates'
    error: of the main version, and of the version that allows the most."""
    import paper_figures as pf
    ends = {k: max(map(abs, pf.interval(d, 1 - 0.05 / FAMILY))) for k, d in differences.items()}
    return [(ends[k], ends[k] / float(np.mean(bases[k]))) for k in (MAIN, max(ends, key=ends.get))]


def load(out_dir: Path) -> dict:
    """{(level, key, arm, data): (controls, run)}, refusing files that do not belong together."""
    runs = {(r["level"], r["key"], r["arm"], r.get("data", "full")): r for r in pb.load_results(out_dir)}
    out = {}
    for p in sorted(out_dir.glob("*_controls.json")):
        c = json.loads(p.read_text())
        k = (c["level"], c["key"], c["arm"], c["data"])
        if k not in runs or runs[k]["provenance"]["commit"] != c["commit"]:
            raise SystemExit(f"{p.name}: no run of the same commit beside it")
        if c.get("scripts") != SCRIPTS:
            raise SystemExit(f"{p.name}: made by another version of the scripts; run 'fit' again")
        if max(c["checks"]["free_baseline_differs_ma"], c["checks"]["free_own_weights_differs_ma"]) > CHECK_MA:
            raise SystemExit(f"{p.name}: the saved inputs do not return the run's own baseline")
        if max(c["checks"]["covariance_differs"], c["checks"]["same_rows"]) > 1e-6:
            raise SystemExit(f"{p.name}: the rebuilt weights or data rows are not the run's own")
        out[k] = (c, runs[k])
    return out


def compared(out_dir: Path) -> dict:
    """{(level, data): held-out molecules}, the very ones the paper's own tables average."""
    import paper_figures as pf
    rows = pb.load_results(out_dir)
    if all(r.get("data", "full") == "full" for r in rows):
        return {(lv, "full"): ok for lv, ok in pf.valid_rows(out_dir)[1].items()}
    return {(lv, d): ok for lv, (sets, ok) in pf.partial_rows(out_dir)[1].items() for d in sets}


def primary(out_dir: Path, got: dict, use_keys: dict) -> list:
    """The comparisons that can end in "more accurate": every version of the rule with its intervals, and
    repeats that carry no verdict."""
    import paper_figures as pf
    fam = 1 - 0.05 / FAMILY
    span = lambda d, conf: "{:+.3f} to {:+.3f}".format(*pf.interval(d, conf))  # noqa: E731
    lines = [f"## The hybrid against separate predicates: bond RMS (mA), hybrid minus predicates; adjusted intervals allow for {FAMILY} comparisons", "",
             "| level, data, targets | weights | separate predicates | n | hybrid | predicates | difference | 95% interval | adjusted | as a share of the predicates' error | angles, deg | outcome |",
             "|---|---|---|---:|---:|---:|---:|---|---|---|---:|---|"]
    repeats = ["", "Repeats, no verdict: the difference with the predicates held in symmetry, and its 95% interval.", "",
               "| level, data, targets | as above, Eq. (7) | without the electronic term | planar molecules without C (n) | without the most influential molecule | without the disputed references (n) | formaldehyde against its experimental structure |",
               "|---|---|---|---|---|---|---|"]
    for level, (data, arm) in itertools.product(pb.LEVELS, COMPARISONS):
        keys = use_keys.get((level, data), [])
        if len(keys) < 3:
            continue
        c, r = zip(*(got[level, k, arm, data] for k in keys))
        what = f"{level}, {data}, {'class offsets' if arm == 'hybrid' else 'MP2'}"

        def error(where, name, w, field="bond_rms_ma"):
            return np.array([x[where].get(name, {}).get(w, {}).get(field, np.nan) for x in c], float)

        def own(w, field="bond_rms_ma"):                       # the run's own score, on the real surface, where there is one
            return np.array([x[arm][field] for x in r], float) if w == "0.1%" else error("fits", "hybrid_quadratic", w, field)
        body, every, bases = [], {}, {}
        for w, (words_, where, name) in itertools.product(WEIGHTS, VERSIONS[arm]):
            a, b = own(w), error(where, name, w)
            if not np.isfinite(a + b).all():
                raise SystemExit(f"{what}: no fit '{words_}' with the weights {w} for every molecule; run 'fit' again")
            d, turn = a - b, own(w, "angle_rms_deg") - error(where, name, w, "angle_rms_deg")
            every[w, words_], bases[w, words_] = d, b
            body.append(f"| {what} | {'Eq. (7)' if w == '0.1%' else w} | {words_} | {len(d)} | {a.mean():.3f} | {b.mean():.3f} | {d.mean():+.3f} | {span(d, 0.95)} | {span(d, fam)} | "
                        + "{:+.0%} to {:+.0%}".format(*(np.array(pf.interval(d, fam)) / b.mean())) + f" | {np.nanmean(turn):+.3f}")
        most = "; Eq. (7) in symmetry allows up to {:.2f} mA ({:.0%}), no version more than {:.2f} mA ({:.0%})".format(*(v for q in limits(every, bases) for v in q))
        lines += [f"{q} | {outcome(every) + most if i == 0 else ''} |" for i, q in enumerate(body)]
        d = own("0.1%") - error("fits", "same_weights", "0.1%")
        mean = lambda v: f"{v.mean():+.3f} ({span(v, 0.95)}); {len(v)}" if len(v) > 2 else f"too few ({len(v)})"  # noqa: E731
        diff = lambda w: (lambda v: v[np.isfinite(v)])(error("fits", "hybrid_quadratic", w) - error("fits", "same_weights", w))  # noqa: E731
        rest = np.array([v for k, v in zip(keys, d) if k not in DISPUTED])
        other = np.where(np.array(keys) == "formaldehyde", error("fits", "hybrid_quadratic", "0.1%", "second_bond_rms_ma") - error("fits", "same_weights", "0.1%", "second_bond_rms_ma"), d)
        repeats.append(f"| {what} | {mean(d)} | {mean(diff('no electronic'))} | {mean(diff('A and B'))} | {mean(np.delete(d, np.argmax(np.abs(d - d.mean()))))} | {mean(rest)} | {mean(other) if 'formaldehyde' in keys else '-'} |")
    return lines + repeats


#: Pairs of refits that differ in one thing (D-518): (words, the first, the second).
PAIRS = [("2(b), both priors at the size of the pool's errors: hybrid minus matched diagonal", "hybrid_pool_size", "matched_pool_size"),
         ("the hybrid at the size of the pool's errors minus separate predicates, one width per kind of bond", "hybrid_pool_size", "class_widths"),
         ("targets before the step that fits them to the ring angles: frequency calculation only, minus separate predicates", "one_hessian_unadjusted", "same_weights_unadjusted"),
         ("the same with the targets as used", "one_hessian", "same_weights")]


def held_lines(c) -> list:
    """The fits with held parameters (HELD) against the hybrid on the same molecules, no verdict. "own": each constant
    weighted on its own, as such fits are usually made; the hybrid beside it keeps Eq. (7)."""
    import paper_figures as pf
    lines = ["", "Some parameters held at computed values (D-529: added after the HF and the full B3LYP results had been read, no verdict):", "",
             "| what is held | weights | n | hybrid, mA | held, mA | difference | 95% interval |", "|---|---|---:|---:|---:|---:|---|"]
    for name, w in itertools.product(HELD, (*WEIGHTS, "own")):
        v = np.array([[x["fits"]["hybrid_quadratic"]["0.1%" if w == "own" else w]["bond_rms_ma"], x["fits"][name][w]["bond_rms_ma"]]
                      for x in c if w in x["fits"].get(name, {})], float).reshape(-1, 2)
        what = f"| {HELD[name]} | {'Eq. (7)' if w == '0.1%' else w} | {len(v)} | "
        if len(v) < 3:
            lines.append(what + "| | | too few molecules |")
            continue
        d = v[:, 0] - v[:, 1]
        lines.append(what + f"{v[:, 0].mean():.3f} | {v[:, 1].mean():.3f} | {d.mean():+.3f} | " + "{:+.3f} to {:+.3f} |".format(*pf.interval(d)))
    return lines


def shift_of(controls: dict) -> float:
    """The largest change of a bond (mA) from the reference to the fit of the published-corrected constants alone; nan if they do not fix every bond."""
    alone = controls["fits"].get("none", {}).get("published")
    return max(map(abs, alone["bond_err_ma"].values())) if alone else np.nan


def pairs_of_refits(c) -> list:
    """Differences between two refits of the same molecules, both weightings, 95% intervals, no verdict."""
    import paper_figures as pf
    lines = ["", "| two refits | weights | n | first, mA | second, mA | difference | 95% interval |", "|---|---|---:|---:|---:|---:|---|"]
    for (what, a, b), w in itertools.product(PAIRS, WEIGHTS):
        v = np.array([[x["fits"][n][w]["bond_rms_ma"] for n in (a, b)] for x in c if all(w in x["fits"].get(n, {}) for n in (a, b))], float)
        if len(v) > 2:
            d = v[:, 0] - v[:, 1]
            lines.append(f"| {what} | {'Eq. (7)' if w == '0.1%' else w} | {len(v)} | {v[:, 0].mean():.3f} | {v[:, 1].mean():.3f} | {d.mean():+.3f} | " + "{:+.3f} to {:+.3f} |".format(*pf.interval(d)))
    return lines


def full_fits(out_dir: Path, got: dict, main_dir: Path | None) -> dict:
    """The refits with every species, which say how far the published constants move a reference: those of this folder,
    or, for a folder with only the smaller data sets, of the main runs (same commit)."""
    if main_dir is None:
        return got
    main = load(main_dir)
    if {c["commit"] for c, _ in (*main.values(), *got.values())} != {c["commit"] for c, _ in got.values()}:
        raise SystemExit(f"{main_dir} holds runs of another commit than {out_dir}")
    return {**main, **got}


def table(out_dir: Path, main_dir: Path | None = None) -> str:
    import paper_figures as pf
    got, use_keys = load(out_dir), compared(out_dir)
    full = full_fits(out_dir, got, main_dir)
    for (level, data), keys in use_keys.items():
        for arm in ("hybrid", "hybrid_mp2"):
            missing = [k for k in keys if (level, k, arm, data) not in got]
            if missing:
                raise SystemExit(f"{level} {data} {arm}: no controls for {', '.join(missing)}; run 'fit' first")
    commit = next(iter(got.values()))[0]["commit"] if got else "-"
    lines = [f"commit {commit}. Analyses added later (D-502 to D-529). Negative differences favour the hybrid.", "",
             *primary(out_dir, got, use_keys)]
    for level, data, arm in itertools.product(pb.LEVELS, pb.DATA_SETS, ("hybrid", "hybrid_mp2")):
        keys = use_keys.get((level, data), [])
        if not keys:
            continue
        c, r = zip(*(got[level, k, arm, data] for k in keys))
        base = "me_w" if arm == "hybrid" else "me_w_mp2"
        rms = lambda x, name, f="0.1%": x["fits"][name][f]["bond_rms_ma"]  # noqa: E731
        lines += ["", f"## {level}, {data} data, {arm}: {len(keys)} molecules", "",
                  "| the hybrid against | n | its mean, mA | theirs, mA | difference | 95% interval |", "|---|---:|---:|---:|---:|---|"]
        sets = [("separate predicates, as run", [x[base]["bond_rms_ma"] for x in r])]
        sets += [(w, [rms(x, n) if "0.1%" in x["fits"].get(n, {}) else None for x in c]) for n, w, arms in AGAINST if arm in arms]
        for w, b in sets:
            use = [i for i, v in enumerate(b) if v is not None]
            a, v = np.array([r[i][arm]["bond_rms_ma"] for i in use]), np.array([b[i] for i in use], dtype=float)
            if len(use) < 3:
                lines.append(f"| {w} | {len(use)} | | | | too few molecules |")
                continue
            low, high = pf.interval(a - v)
            lines.append(f"| {w} | {len(use)} | {a.mean():.3f} | {v.mean():.3f} | {(a - v).mean():+.3f} | {low:+.3f} to {high:+.3f} |")
        lines += ["", f"rms z of the hybrid, bonds (number of how many molecules): {z_by_kind(keys, r, arm)}"]
        if arm == "hybrid":
            lines += pairs_of_refits(c)
        lines += held_lines(c)
        lines += width_lines(c, 1e3 * c[0]["sigma_x_ang"])
        lines += ["", "| weights | n | hybrid | separate predicates | matched | hybrid minus separate predicates | hybrid minus matched | "
                  "constants alone (n) | share of the structure from the data | a bond's sd from the data alone, median, mA |",
                  "|---|---:|---:|---:|---:|---|---|---:|---:|---:|"]
        for f in [*map(label, FLOORS), "no electronic", *SHARED]:
            have = [x for x in c if f in x["fits"]["same_weights"]]
            if len(have) < 3:
                continue
            v = {n: np.array([rms(x, n, f) if f in x["fits"].get(n, {}) else np.nan for x in have]) for n in ("hybrid_quadratic", "same_weights", "matched")}
            none = [rms(x, "none", f) for x in have if f in x["fits"].get("none", {})]
            row = [f, str(len(have)), *(f"{np.nanmean(q):.3f}" for q in v.values())]
            for n in ("same_weights", "matched"):
                d = v["hybrid_quadratic"] - v[n]
                d = d[np.isfinite(d)]
                row.append("{:+.3f} ({:+.3f} to {:+.3f})".format(d.mean(), *pf.interval(d)))
            row.append(f"{np.mean(none):.3f} ({len(none)})" if none else "- (0)")
            if f in have[0]["data_share"]:
                sd = [np.inf if q is None else q for x in have for q in x["data_only"][f]["bond_sd_ma"]]
                row += [f"{np.mean([x['data_share'][f] for x in have]):.3f}", f"{np.median(sd):.2f}"]
            else:
                row += ["", ""]
            lines.append("| " + " | ".join(row) + " |")
        own = [(k, x) for k, x in zip(keys, c) if x.get("published")]
        if own:
            names = ("hybrid_quadratic", "same_weights", "matched", "none")
            cell = lambda x, n: rms(x, n, "published") if "published" in x["fits"].get(n, {}) else np.nan  # noqa: E731
            show = lambda v: f"{v:.3f}" if np.isfinite(v) else "-"  # noqa: E731
            lost = [k for k, _ in own if (level, k, "hybrid", "full") not in full]
            if lost:
                raise SystemExit(f"{level}: no full-data refit of {', '.join(lost)} here; give the folder of the main runs too: table <dir> <main_dir>")
            shift = {k: shift_of(full[level, k, "hybrid", "full"][0]) for k, _ in own}
            lines += ["", "published corrections | constants used | largest miss of the reference structure (%) | largest change of a bond of the reference when all the constants alone are fitted (mA) | "
                      "chi-squared of the constants alone (degrees of freedom) | hybrid | separate predicates | matched | constants alone, bond RMS, mA", "---|---:|---:|---:|---:|---:|---:|---:|---:"]
            lines += [f"{k} ({x['published']['level']}) | {x['published']['constants']} of {x['published']['of']} | {100 * x['published']['reference_misses']:+.3f} | {show(shift[k])} | "
                      + (f"{x['published']['chi2']:.0f} ({x['published']['freedom']}) | " if "chi2" in x["published"] else "- | ")
                      + " | ".join(show(cell(x, n)) for n in names) for k, x in own]
            lines += [f"{k}, against its second reference | | | | | " + " | ".join(show(x["fits"].get(n, {}).get("published", {}).get("second_bond_rms_ma", np.nan)) for n in names)
                      for k, x in own if second_reference(k) is not None]
            fair = [x for k, x in own if shift[k] <= SHIFT_MA]
            for word, xs in ((f"mean of {len(own)}", [x for _, x in own]), (f"mean of the {len(fair)} whose reference moves by at most {SHIFT_MA} mA", fair)):
                each = [np.array([cell(x, n) for x in xs]) for n in names]
                lines.append(f"{word} | | | | | " + " | ".join(show(v.mean()) if len(v) and np.isfinite(v).all() else "-" for v in each))
        without = [k for k, x in zip(keys, c) if not x["matched_exists"]]
        if without:
            lines += ["", "no matched diagonal prior, because of a nearly linear angle, so not in its rows: " + ", ".join(without)]
        moved = max(zip((x["checks"]["hybrid_moves_ma"] for x in c), keys))
        lines += ["", f"the hybrid refitted on a quadratic surface differs from the run's by at most {moved[0]:.3f} mA in bond RMS ({moved[1]})",
                  "a bond of that quadratic's own minimum differs from the shifted minimum's by at most {:.2f} mA ({}), median over the molecules {:.2f}".format(
                      *max(zip((x["quadratic_centre_differs_ma"] for x in c), keys)), np.median([x["quadratic_centre_differs_ma"] for x in c]))]
        bent = [(k, x["free_baseline_out_of_plane_ma"]) for k, x in zip(keys, c) if x["free_baseline_out_of_plane_ma"]]
        lines += ["", "planar molecules whose baseline, as run, leaves the plane (mA): "
                  + (", ".join(f"{k} {v:.1f}" for k, v in bent if v > 0.1) or "none")]
    return "\n".join(lines)


def correlations(out_dir: Path) -> str:
    """How strongly the surface's prior couples the distinct bonds and angles, beside the matched diagonal prior
    (whose few correlations come from coordinates that depend on each other, as in rings). No score."""
    pool, kinds = molecules(), ("bond-bond", "bond-angle", "angle-angle")
    lines = ["Correlation coefficients of the prior: largest and rms size", "",
             "| level | molecule | prior | " + " | ".join(f"{k}, largest | {k}, rms" for k in kinds) + " |", "|---|---|---|" + "---:|" * 6]
    every: dict = {}
    for level, key in itertools.product(pb.LEVELS, pb.HELD_OUT):
        p = out_dir / f"{level}_{key}_hybrid_inputs.npz"
        if not p.exists():
            continue
        inp = Inputs(p, pool[key].elems)
        rows, n = np.array([r for _, r in (*inp.bonds, *inp.angles)]), len(inp.bonds)
        priors = linear_priors(inp, pool[key], level)
        for name in ("surface", "matched"):
            C = rows @ np.linalg.solve(priors[name][0], rows.T)
            c = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
            m = len(c) - n
            v = dict(zip(kinds, (c[:n, :n][np.triu_indices(n, 1)], c[:n, n:].ravel(), c[n:, n:][np.triu_indices(m, 1)])))
            for k in kinds:
                every.setdefault((level, name, k), []).extend(v[k])
            lines.append(f"| {level} | {key} | {name} | " + " | ".join(_size(v[k]) for k in kinds) + " |")
    lines += [f"| {level} | all | {name} | " + " | ".join(_size(np.array(every[level, name, k])) for k in kinds) + " |"
              for level, name in dict.fromkeys(q[:2] for q in every)]
    return "\n".join(lines)


def _size(v) -> str:
    return f"{np.abs(v).max():.2f} | {np.sqrt(np.mean(np.square(v))):.2f}" if len(v) else "- | -"


def corrections(out_dir: Path, dest: Path | None = None) -> str:
    """Each run's own corrections against the published ones, and the equilibrium inertial defects they leave.
    The difference of a constant's correction, as a part of the constant, is split into what the species without
    deuterium share (their mean, per molecule and axis) and what is left for each species: the two numbers
    that SHARED sets."""
    import csv
    published = json.loads((pb.ROOT / "docs" / "paper" / "published_corrections.json").read_text())
    pool, rows, defects, parts, light = molecules(), [], [], {}, {}
    misses = [[key, published[key]["level"].split(";")[0].removeprefix("vib: "), n, "ABC"[a], f"{100 * v:+.4f}"] for key in pb.HELD_OUT if key in published
              for n, a, v in reference_misses(pool[key], published[key]["species"])]
    for level, key in itertools.product(pb.LEVELS, pb.HELD_OUT):
        p = out_dir / f"{level}_{key}_hybrid_inputs.npz"
        if not p.exists():
            continue
        inp, mol = Inputs(p, pool[key].elems), pool[key]
        z, names, b0 = inp.z, inp.constant_names(mol), inp.measured_mhz(mol)
        elec = z["electronic_mhz"]
        own = z["target_mhz"] - b0 - elec
        listed = inp.published(mol, published.get(key, {}).get("species", {}))[0] - elec
        heavy = (z["masses"][:, np.array(inp.elems) == "H"] > 1.5).any(axis=1)[z["constant_species"]]
        rel = (own - (listed - b0)) / b0
        for (n, a), *v in zip(names, b0, own, listed - b0, elec):
            rows.append([level, key, n, "ABC"[a], *[f"{x:.4f}" if np.isfinite(x) else "" for x in v]])
        axis = z["constant_axis"].astype(int)
        light[level, key] = [rel[(axis == a) & ~heavy & np.isfinite(rel)] for a in range(3)]
        for a in range(3):
            plain, deut = rel[(axis == a) & ~heavy & np.isfinite(rel)], rel[(axis == a) & heavy & np.isfinite(rel)]
            if len(plain) > 1:
                at = parts.setdefault((level, published[key]["high_level"]), {"common": [], "plain": [], "deuterated": [], "molecules": set()})
                at["molecules"].add(key)
                at["common"].append(plain.mean())
                at["plain"].append(np.sum((plain - plain.mean()) ** 2) / (len(plain) - 1))
                at["deuterated"] += list(deut - plain.mean())
        if np.linalg.matrix_rank(inp.x - inp.x.mean(0), tol=1e-3) == 2:
            for s in range(len(z["masses"])):
                at = {int(a): i for i, a in enumerate(axis) if z["constant_species"][i] == s}
                if len(at) == 3:
                    ABC = [at[a] for a in range(3)]
                    d = [505379.0084 * float(1 / B[2] - 1 / B[1] - 1 / B[0]) for B in
                         (b0[ABC], (z["target_mhz"] - elec)[ABC], z["target_mhz"][ABC], (listed + elec)[ABC])]
                    defects.append([level, key, names[ABC[0]][0], *[f"{x:.4f}" if np.isfinite(x) else "" for x in d]])
    if dest is not None:
        for name, head, body in (("s2_corrections.csv", ["level", "molecule", "isotopologue", "constant", "B0 (MHz)", "correction of the run without the electronic term (MHz)",
                                                         "published correction without the electronic term (MHz)", "electronic term (MHz)"], rows),
                                 ("s2_inertial_defects.csv", ["level", "molecule", "isotopologue", "ground state (uA^2)", "corrected by the run, without the electronic term",
                                                              "with it, as fitted", "published corrections with the electronic term"], defects),
                                 ("s2_reference_misses.csv", ["molecule", "level of the source's vibrational corrections", "isotopologue", "constant", "constant from the measurement and the source's corrections, less "
                                                              "that of the reference structure (%)"], misses)):
            with open(dest / name, "w", newline="") as f:
                csv.writer(f, lineterminator="\n").writerows([head, *body])
    rms = lambda v: 100 * float(np.sqrt(np.mean(np.square(v)))) if len(v) else float("nan")  # noqa: E731
    lines = [f"{len(rows)} constants, {len(defects)} inertial defects", "",
             "| level | published corrections | molecules | common part, rms | left for a species without deuterium | with deuterium |", "|---|---|---:|---:|---:|---:|"]
    for (level, high), v in sorted(parts.items(), key=str):
        lines.append(f"| {level} | {'CCSD(T)' if high else 'lower level or incomplete'} | {len(v['molecules'])} | {rms(v['common']):.3f}% | "
                     f"{100 * float(np.sqrt(np.mean(v['plain']))):.4f}% | {rms(v['deuterated']):.4f}% |")
    lines += ["", "| level | molecule | common part of A, B, C, species without deuterium (%) | rms left (%) | rms inertial defect: ground state, run without the electronic term, run, published + electronic (uA^2) |", "|---|---|---|---:|---|"]
    for level, key in dict.fromkeys((x[0], x[1]) for x in rows):
        shift = light[level, key]
        d = np.array([[float(y) if y else np.nan for y in x[3:]] for x in defects if x[:2] == [level, key]])
        lines.append(f"| {level} | {key} | {', '.join(f'{100 * np.mean(s):+.3f}' if len(s) else '-' for s in shift)} | "
                     f"{rms([v - np.mean(s) for s in shift if len(s) > 1 for v in s]):.4f} | " + (", ".join(f"{x:.4f}" for x in np.sqrt(np.mean(d ** 2, axis=0))) if len(d) else "not planar") + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) in (3, 4) and sys.argv[1] == "fit":
        fit_all(Path(sys.argv[2]).resolve(), processes=int((*sys.argv, 1)[3]))
    elif len(sys.argv) == 3 and sys.argv[1] == "hessians":
        hessians(Path(sys.argv[2]).resolve())
    elif len(sys.argv) in (3, 4) and sys.argv[1] == "table":
        print(table(*(Path(p).resolve() for p in sys.argv[2:])))
    elif len(sys.argv) == 3 and sys.argv[1] == "power":
        print(power(Path(sys.argv[2]).resolve()))
    elif len(sys.argv) == 3 and sys.argv[1] == "correlations":
        print(correlations(Path(sys.argv[2]).resolve()))
    elif len(sys.argv) in (3, 4) and sys.argv[1] == "corrections":
        print(corrections(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve() if len(sys.argv) == 4 else None))
    else:
        raise SystemExit(__doc__)
