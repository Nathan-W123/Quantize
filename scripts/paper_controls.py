"""Other least-squares fits to exactly what the hybrid was fitted to (D-502; the
paper's "analyses added after review"). No quantum calculation is repeated.

    python -I scripts/paper_controls.py hessians <results_dir> (quantum: one Hessian per molecule and level, for one_hessian)
    python -I scripts/paper_controls.py fit <results_dir>     (one *_controls.json beside each *_inputs.npz)
    python -I scripts/paper_controls.py table <results_dir>
    python -I scripts/paper_controls.py power <results_dir>   (reads the saved inputs only, no score)

Each fit starts from the arrays a run saved (paper_benchmark.fit_inputs) and moves
only along the displacements that keep the point group. The fits:

  hybrid_quadratic  the hybrid itself, its surface taken as quadratic about its answer
                    (a check: it must return the hybrid's structure)
  same_weights      the benchmark's me_w (me_w_mp2) held in the molecule's point group. As run,
                    that fit is free to leave it, and a planar molecule can pucker. The run's
                    own score stays the main comparison (D-499, D-503); this one goes beside it
  classic           the same for me (me_mp2): each constant weighted on its own
  classic_theory    the same for me_raw (class-offset runs): predicates on the theory minimum
  matched           a diagonal prior on every distinct bond and valence angle, centred on the
                    tilted minimum, with the surface's own average bond and angle widths:
                    what is left between it and the hybrid is the correlations
  none              the constants alone
  practised         MP2/cc-pVTZ bonds and angles at 3 mA and 0.3 deg (hybrid_mp2 runs)
  distinct_width    the hybrid with sigma_x applied to each distinct bond over the
                    symmetric displacements instead of Eq. (5)
  one_hessian       what an ordinary frequency calculation gives: its Hessian at the
                    uncorrected minimum, the centre moved to the bond targets by linear response
Each prior is also fitted with the 0.1% floor lowered (FLOORS), and (D-504)
  "shared"          with weights that treat the correction's error as common to the species:
                    a relative SHARED[...][0] along each of the parent's principal axes, the
                    stated uncertainty, and an independent SHARED[...][1]
  "electronic"      with Eq. (7) and the electronic contribution added to the constants
                    (docs/paper/electronic_g.json)
  "published"       with the corrections the reference's own source prints, at a high level of
                    theory (docs/paper/published_corrections.json), instead of the fit level's,
                    and weights of the same form as "shared", ten times tighter. Species and
                    constants the source does not print are left out

``power`` asks what the comparisons can show at all: with structures drawn from one prior or
the other (at the size of the errors the class offsets leave) and constants drawn from their
covariance, what mean difference is expected and how often each verdict comes out; and which
rms z a perfectly calibrated posterior gives.
"""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_benchmark as pb  # noqa: E402
import paper_prior_shape as ps  # noqa: E402

FLOORS = (1e-3, 3e-4, 1e-4)
#: D-504 h, q: common and independent relative error of a constant.
SHARED = {"shared": (1e-3, 1e-4), "published": (1e-4, 1e-5)}
PRACTISED = (0.003, 0.3)        # A, degrees
UNDETERMINED_ANG = 0.1          # a bond the constants leave this uncertain is not determined by them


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
            common, own = SHARED[weights]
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

    def electronic_mhz(self, mol, table: dict):
        """What the electronic contribution adds to each constant: -(m_e/m_p) g B."""
        from backend.spectral.correction_models import M_E_OVER_M_P
        g = np.array([table[n][a] for n, a in self.constant_names(mol)])
        return -M_E_OVER_M_P * g * self.z["observed_mhz"]

    def published(self, mol, species: dict):
        """(target, kept): the measured constants with a source's printed corrections
        {name: {"vib_mhz": [A, B, C], "elec_mhz": [...] or None}}, and which of them it prints."""
        add = np.full(len(self.z["observed_mhz"]), np.nan)
        for i, (n, a) in enumerate(self.constant_names(mol)):
            vib, elec = (species.get(n) or {}).get("vib_mhz") or [None] * 3, (species.get(n) or {}).get("elec_mhz")
            if vib[a] is not None and not (elec and elec[a] is None):
                add[i] = vib[a] + (elec[a] if elec else 0.0)
        return self.z["observed_mhz"] + add, np.isfinite(add)

    def data(self, weights=1e-3, target=None, keep=None):
        from backend.spectral.centrifugal_distortion import rotational_constants_mhz
        z = self.z
        keep = np.arange(len(z["target_mhz"])) if keep is None else np.flatnonzero(keep)
        L = np.linalg.cholesky(self.covariance(weights)[np.ix_(keep, keep)])
        rows = [(int(z["constant_species"][i]), int(z["constant_axis"][i])) for i in keep]
        target = (z["target_mhz"] if target is None else target)[keep]

        def f(u):
            c = self.coords(u)
            abc = [rotational_constants_mhz(c, m) for m in z["masses"]]
            return solve_triangular(L, target - np.array([abc[s][a] for s, a in rows]), lower=True)
        return f

    def classic_data(self):
        """Each constant weighted on its own, as paper_benchmark.me_targets does: the stated
        and the correction uncertainty combined, with no floor."""
        from backend.spectral.centrifugal_distortion import rotational_constants_mhz
        z = self.z
        sigma = np.hypot(z["sigma_stated_mhz"], z["sigma_correction_mhz"])
        rows = list(zip(z["constant_species"].tolist(), z["constant_axis"].tolist()))

        def f(u):
            abc = [rotational_constants_mhz(self.coords(u), m) for m in z["masses"]]
            return (np.array([abc[s][a] for s, a in rows]) - z["target_mhz"]) / sigma
        return f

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

    def matched_terms(self):
        """The matched diagonal prior (D-502 a), centred on the tilted minimum."""
        w, prec = ps.matched_diagonal(np.linalg.inv(self.alpha * self.H), self.bonds, self.angles)
        c = self.z["coords_tilted_minimum"]
        return [(m, ps.value(c, m), float(s)) for (m, _), s in zip(self.bonds + self.angles, w)], prec

    def fit(self, *rows):
        sol = least_squares(lambda u: np.concatenate([r(u) for r in rows]), np.zeros(self.V.shape[1]),
                            xtol=1e-13, ftol=1e-13, gtol=1e-13, x_scale=1e-3, max_nfev=2000)
        return self.coords(sol.x)


def aligned(x, ref):
    """x moved and turned onto ref (least squares over the atoms, no reflection)."""
    x, c = np.asarray(x, float), np.mean(ref, axis=0)
    y = x - x.mean(axis=0)
    u, _, vt = np.linalg.svd(y.T @ (ref - c))
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    return y @ u @ vt + c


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
    for _ in range(50):
        rows = ps.distinct(list(targets), V, x)
        J, miss = np.array([q for _, q in rows]), np.array([targets[m] - ps.value(x, m) for m, _ in rows])
        if np.abs(miss).max() < tol:
            break
        C = np.linalg.solve(H, J.T)
        x = x + (V @ (C @ np.linalg.lstsq(J @ C, miss, rcond=None)[0])).reshape(x.shape)
    else:
        raise ValueError(f"the bonds do not reach their targets (off by {1e3 * np.abs(miss).max():.3f} mA)")
    L = np.linalg.cholesky(lam * H)
    return (lambda u: L.T @ (V.T @ (aligned(inp.coords(u), x) - x).ravel())), x


def hessians(out_dir: Path) -> None:
    """One Hessian at the uncorrected theory minimum of every molecule with a saved full fit."""
    from backend.registry import get_backend
    for npz in sorted(out_dir.glob("*_hybrid*_inputs.npz")):
        run = json.loads((out_dir / f"{npz.name[:-len('_inputs.npz')]}.json").read_text())
        level, key = run["level"], run["key"]
        dest, x0 = out_dir / f"{level}_{key}_theory_hessian.npz", np.load(npz)["coords_theory"]
        if run["data"] != "full" or dest.exists():
            continue
        method, basis, aub = pb._setup(level)
        with contextlib.redirect_stdout(io.StringIO()):
            H = get_backend("pyscf_hf")(elems=list(pb.molecule_pool(aub)[key].elems), method=method, basis=basis).run_hessian(x0).hessian_bohr
        tmp = dest.with_name(f"{dest.stem}.tmp{os.getpid()}.npz")
        np.savez(tmp, coords=x0, hessian_bohr=np.asarray(H, float).reshape(x0.size, x0.size))
        os.replace(tmp, dest)
        print(dest.name, flush=True)


def benchmark_prior(inp: Inputs, mol, centres):
    """The benchmark's baseline predicates (paper_benchmark.me_fit) on symmetric structures."""
    from scripts.mixed_estimation_baseline import _ANGLE_SIGMA_PER_ANG
    s = float(inp.z["sigma_x_ang"])
    ref = {**mol.internal_coordinates(inp.z["coords_theory"]), **{k: v for k, v in centres.items() if k in mol.bonds}}
    names = [*((n, s) for n in mol.bonds), *((n, s * _ANGLE_SIGMA_PER_ANG) for n in mol.angles or {})]

    def rows(u):
        got = mol.internal_coordinates(inp.coords(u))
        return np.array([(got[n] - ref[n]) / w for n, w in names])
    return rows


def out_of_plane(x) -> float:
    """The largest distance (mA) of an atom from the molecule's best plane."""
    y = np.asarray(x, dtype=float) - np.mean(x, axis=0)
    return 1e3 * float(np.abs(y @ np.linalg.svd(y)[2][-1]).max())


def label(weights) -> str:
    return weights if isinstance(weights, str) else f"{100 * weights:g}%"


def g_table() -> dict:
    return json.loads((pb.ROOT / "docs" / "paper" / "electronic_g.json").read_text())


def published_table() -> dict:
    p = pb.ROOT / "docs" / "paper" / "published_corrections.json"
    return json.loads(p.read_text()) if p.exists() else {}


def fits(run: dict, npz: Path, mol, theory_hessian=None) -> dict:
    inp, arm = Inputs(npz, mol.elems), run["arm"]
    kinds = [*FLOORS, "shared"]
    z, data = inp.z, {f: inp.data(f) for f in kinds}
    if mol.key in g_table():
        data["electronic"] = inp.data(1e-3, z["target_mhz"] + inp.electronic_mhz(mol, g_table()[mol.key]))
    printed = {}
    if mol.key in published_table():
        target, keep = inp.published(mol, published_table()[mol.key]["species"])
        if keep.any():
            data["published"] = inp.data("published", target, keep)
            printed = {"constants": int(keep.sum()), "of": len(keep), "level": published_table()[mol.key]["level"]}
            kinds.append("published")
    out = {"key": run["key"], "level": run["level"], "arm": arm, "data": run["data"], "commit": run["provenance"]["commit"],
           "exact_step": run["exact_step"], "directions": int(inp.V.shape[1]), "published": printed,
           "distinct": {"bonds": len(inp.bonds), "angles": len(inp.angles)}, "fits": {}}
    score = lambda x: pb.score_coords(mol, x)  # noqa: E731

    def scan(name, prior):
        out["fits"][name] = {label(f): score(inp.fit(*((d,) if prior is None else (d, prior)))) for f, d in data.items()}
    cov = np.linalg.inv(inp.alpha * inp.H)
    scan("hybrid_quadratic", inp.surface())
    pairs = {tuple(sorted(map(int, p))): float(t) for p, t in zip(z["tilt_pairs"], z["tilt_targets_ang"])}
    centres, _ = pb.bond_centres(mol, z["coords_theory"], pairs)
    scan("same_weights", benchmark_prior(inp, mol, centres))
    out["fits"]["classic"] = {"0.1%": score(inp.fit(inp.classic_data(), benchmark_prior(inp, mol, centres)))}
    if arm == "hybrid":
        out["fits"]["classic_theory"] = {"0.1%": score(inp.fit(inp.classic_data(), benchmark_prior(inp, mol, {})))}
    terms, prec = inp.matched_terms()
    scan("matched", inp.predicates(terms))
    alt = float(np.mean(ps.sd(np.linalg.inv(inp.H), inp.bonds) ** 2)) / float(z["sigma_x_ang"]) ** 2
    scan("distinct_width", inp.surface(alt))
    if theory_hessian is not None:
        if np.abs(theory_hessian["coords"] - z["coords_theory"]).max() > 1e-4:
            raise SystemExit(f"{run['key']}: the frequency calculation is of another theory minimum")
        prior, centre = one_hessian(inp, theory_hessian["coords"], theory_hessian["hessian_bohr"], pairs)
        scan("one_hessian", prior)
        c = z["coords_tilted_minimum"]
        out["one_hessian_centre_differs_ma"] = 1e3 * max(abs(ps.value(centre, m) - ps.value(c, m)) for m, _ in inp.bonds)
        out["one_hessian_centre_differs_deg"] = max((abs(ps.value(centre, m) - ps.value(c, m)) for m, _ in inp.angles), default=0.0)
    if arm == "hybrid_mp2" and run.get("theory_mp2"):
        c = np.asarray(run["theory_mp2"]["coords"], dtype=float)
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
            out["fits"].setdefault("none", {})[label(f)] = score(inp.fit(data[f]))
    out["data_share"] = {label(f): float(np.trace(np.linalg.solve(F[f] + inp.alpha * inp.H, F[f]))) / inp.V.shape[1]
                         for f in kinds}
    diag = np.linalg.inv(prec)
    out["widths"] = {"bonds": [list(map(int, m)) for m, _ in inp.bonds], "angles": [list(map(int, m)) for m, _ in inp.angles],
                     "surface_bond_ma": list(1e3 * ps.sd(cov, inp.bonds)), "surface_angle_deg": list(ps.sd(cov, inp.angles)),
                     "matched_bond_ma": list(1e3 * ps.sd(diag, inp.bonds)), "matched_angle_deg": list(ps.sd(diag, inp.angles))}
    # The checks. The benchmark's baseline, refitted free of the point group from the
    # saved arrays, must be the stored one; and how far from planar or symmetric it is.
    base, s = ("me_w" if arm == "hybrid" else "me_w_mp2"), float(z["sigma_x_ang"])
    f, V = data[1e-3], inp.V

    def free(c):                                   # the data rows at any geometry, not only symmetric ones
        L = np.linalg.cholesky(z["cov_mhz2"])
        from backend.spectral.centrifugal_distortion import rotational_constants_mhz
        abc = [rotational_constants_mhz(c, m) for m in z["masses"]]
        calc = [abc[int(q)][int(a)] for q, a in zip(z["constant_species"], z["constant_axis"])]
        return solve_triangular(L, z["target_mhz"] - np.array(calc), lower=True)
    x_free = pb.me_fit(mol, None, z["coords_theory"], s, centres=centres, data_rows=free)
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
    out["free_baseline_out_of_plane_ma"] = out_of_plane(x_free) if out_of_plane(inp.x) < 1e-3 else None
    return out


def fit_all(out_dir: Path) -> None:
    for npz in sorted(out_dir.glob("*_inputs.npz")):
        stem = npz.name[:-len("_inputs.npz")]
        run, dest = json.loads((out_dir / f"{stem}.json").read_text()), out_dir / f"{stem}_controls.json"
        if dest.exists():
            continue
        mol = pb.molecule_pool(pb._setup(run["level"])[2])[run["key"]]
        h = out_dir / f"{run['level']}_{run['key']}_theory_hessian.npz"
        r = fits(run, npz, mol, dict(np.load(h)) if h.exists() else None)
        dest.write_text(json.dumps(r, indent=1))
        print(stem, {k: round(v, 5) for k, v in r["checks"].items()}, flush=True)


#: RMS error of the class-offset bond targets, each pool molecule left out in turn (mA; the paper's Table 1).
TARGET_ERROR_MA = {"hf": 10.4, "b3lyp": 3.8}


def linear_priors(inp: Inputs) -> dict:
    """{name: precision over the symmetric displacements} of the priors the simulation compares."""
    from scripts.mixed_estimation_baseline import _ANGLE_SIGMA_PER_ANG
    s = float(inp.z["sigma_x_ang"])
    alt = float(np.mean(ps.sd(np.linalg.inv(inp.H), inp.bonds) ** 2)) / s ** 2
    return {"surface": inp.alpha * inp.H, "matched": inp.matched_terms()[1], "distinct_width": alt * inp.H,
            "predicates": sum(np.outer(r, r) / (s * (1 if len(m) == 2 else _ANGLE_SIGMA_PER_ANG)) ** 2
                              for m, r in inp.bonds + inp.angles)}


def simulated(inp: Inputs, level: str, truth: str, draws: int, rng, size_ma=None) -> dict:
    """{prior: the bond RMS error (mA) of its fit in each draw}, in the linear model. The true
    structure departs from the prior's centre as ``truth`` says, its bonds by ``size_ma`` in all
    (TARGET_ERROR_MA; 0 for the prior's own size). Also "z": the hybrid's mean square z."""
    F, k = inp.information(), inp.V.shape[1]
    P = linear_priors(inp)
    bonds = np.array([r for _, r in inp.bonds])
    C = np.linalg.inv(P[truth])
    size = TARGET_ERROR_MA[level] if size_ma is None else size_ma
    scale = 1e-3 * size / float(np.sqrt(np.mean(ps.sd(C, inp.bonds) ** 2))) if size else 1.0
    u = scale * np.linalg.cholesky(C) @ rng.standard_normal((k, draws))
    w, v = np.linalg.eigh(F)
    noise = (v * np.sqrt(np.clip(w, 0, None))) @ rng.standard_normal((k, draws))       # J' Sigma^-1 e, covariance F
    out = {}
    for name, p in P.items():
        err = bonds @ (np.linalg.solve(F + p, F @ u + noise) - u)
        out[name] = 1e3 * np.sqrt(np.mean(err ** 2, axis=0))
        if name == "surface":
            out["z"] = np.sum((err / ps.sd(np.linalg.inv(F + p), inp.bonds)[:, None]) ** 2, axis=0), len(bonds)
    return out


def power(out_dir: Path, draws=4000, seed=20261230) -> str:
    """What the comparisons can show, whatever the scores are."""
    names = {}
    for npz in sorted(out_dir.glob("*_hybrid_inputs.npz")):
        level, rest = npz.name[:-len("_hybrid_inputs.npz")].split("_", 1)
        if rest in pb.HELD_OUT:
            names.setdefault(level, []).append((rest, npz))
    lines = ["Simulated with the saved inputs, no score read. Hybrid minus the other prior, bond RMS (mA); verdicts by the paired "
             "t interval corrected for six.", "",
             "| level | molecules | against | if the true covariance is | expected difference | half-width | hybrid better | hybrid worse | "
             f"within {MARGIN:.0%} |", "|---|---:|---|---|---:|---:|---:|---:|---:|"]
    tail = []
    for level, files in names.items():
        aub = pb._setup(level)[2]
        inputs = [Inputs(p, pb.molecule_pool(aub)[k].elems) for k, p in files]
        n = len(inputs)
        if n < 3:
            lines.append(f"| {level} | {n} | too few molecules | | | | | | |")
            continue
        for truth, word in (("surface", "the surface's"), ("matched", "the diagonal one")):
            rng = np.random.default_rng(seed)
            s = [simulated(i, level, truth, draws, rng) for i in inputs]
            for other, name in (("matched", "matched diagonal"), ("predicates", "separate predicates"),
                                ("distinct_width", "width per distinct bond")):
                lines.append(f"| {level} | {n} | {name} | {word} | " + rates(np.array([x["surface"] - x[other] for x in s]),
                                                                              np.mean([x[other] for x in s], axis=0)) + " |")
            tail.append(f"{level}: the hybrid's rms z expected at the target errors of Table 1, if {word}: "
                        f"{np.median(pooled_z(s)):.2f}")
        rng = np.random.default_rng(seed + 1)
        z = pooled_z([simulated(i, level, "surface", draws, rng, size_ma=0) for i in inputs])
        tail.append(f"{level}: rms z of a calibrated posterior on these {n} molecules, 95% band: "
                    f"{np.quantile(z, 0.025):.2f} to {np.quantile(z, 0.975):.2f}")
    return "\n".join([*lines, "", *tail])


def pooled_z(sims: list) -> np.ndarray:
    """The rms z over all the molecules' distinct bonds, in each draw."""
    return np.sqrt(sum(s["z"][0] for s in sims) / sum(s["z"][1] for s in sims))


def rates(d: np.ndarray, base: np.ndarray) -> str:
    """d: (molecules x draws) differences; base: the other prior's mean error in each draw."""
    from scipy.stats import t as student
    n, mean = len(d), d.mean(axis=0)
    half = student.ppf(1 - 0.025 / FAMILY, n - 1) * d.std(axis=0, ddof=1) / np.sqrt(n)
    same = np.maximum(np.abs(mean - half), np.abs(mean + half)) <= MARGIN * base
    return (f"{mean.mean():+.3f} | {half.mean():.3f} | {np.mean(mean + half < 0):.1%} | {np.mean(mean - half > 0):.1%} | "
            f"{same.mean():.1%}")


#: The fits the hybrid is set against: (name in the files, words, the arms that have it).
AGAINST = [("matched", "matched diagonal prior", ("hybrid", "hybrid_mp2")),
           ("same_weights", "mixed estimation, same data term, symmetry held", ("hybrid", "hybrid_mp2")),
           ("classic", "mixed estimation, own weights, symmetry held", ("hybrid", "hybrid_mp2")),
           ("classic_theory", "mixed estimation about the uncorrected theory, symmetry held", ("hybrid",)),
           ("practised", "mixed estimation as practised (MP2, 3 mA, 0.3 deg)", ("hybrid_mp2",)),
           ("none", "the constants alone", ("hybrid", "hybrid_mp2")),
           ("distinct_width", "the hybrid, width per distinct bond", ("hybrid", "hybrid_mp2")),
           ("one_hessian", "the frequency calculation only", ("hybrid", "hybrid_mp2"))]
#: What the primary intervals are, at each level (D-499, D-502): (data, arm).
PRIMARY = (("full", "hybrid"), ("natural", "hybrid"), ("full", "hybrid_mp2"))
FAMILY = 6            # intervals the paper calls primary (D-502)
#: D-504 k: held-out molecules whose source prints two structures from the same constants, with
#: corrections of two methods, more than 0.5 mA apart in a bond.
DISPUTED = ("aziridine", "formic_acid", "dimethyl_ether", "maleic_anhydride", "thioformaldehyde", "acrolein")
MARGIN = 0.1          # D-505: two methods closer than this share of the baseline's mean error are called equivalent
CHECK_MA = 0.01       # D-502: how closely a refit must return the stored score


def words(d, base: float) -> str:
    """D-505: the one verdict of a primary comparison, from the interval corrected for the
    family. ``base`` is the baseline's mean error."""
    import paper_figures as pf
    low, high = pf.interval(d, 1 - 0.05 / FAMILY)
    v, small = pf.verdict(low, high), max(abs(low), abs(high)) <= MARGIN * base
    if v == "not distinguishable":
        return f"equivalent to within {MARGIN:.0%}" if small else "undecided"
    return v + f", by less than {MARGIN:.0%}" * bool(small)


def load(out_dir: Path) -> dict:
    """{(level, key, arm, data): (controls, run)}, refusing files that do not belong together."""
    runs = {(r["level"], r["key"], r["arm"], r.get("data", "full")): r for r in pb.load_results(out_dir)}
    out = {}
    for p in sorted(out_dir.glob("*_controls.json")):
        c = json.loads(p.read_text())
        k = (c["level"], c["key"], c["arm"], c["data"])
        if k not in runs or runs[k]["provenance"]["commit"] != c["commit"]:
            raise SystemExit(f"{p.name}: no run of the same commit beside it")
        if max(c["checks"]["free_baseline_differs_ma"], c["checks"]["free_own_weights_differs_ma"]) > CHECK_MA:
            raise SystemExit(f"{p.name}: the saved inputs do not return the run's own baseline")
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
    """The six intervals that carry a verdict (D-499, D-502), each with the repeats that must
    not contradict it: the baseline held in symmetry (D-504 j) and the disputed references left out (k)."""
    import paper_figures as pf
    span = lambda d, conf=0.95: "{:+.3f} to {:+.3f}".format(*pf.interval(d, conf))  # noqa: E731
    lines = ["## The primary comparisons: hybrid minus mixed estimation with the same data term, bond RMS (mA)", "",
             "| level, data, targets | n | difference | 95% interval | corrected for six | verdict (corrected) | "
             "baseline held in symmetry, corrected | without the disputed references, corrected (n) |",
             "|---|---:|---:|---|---|---|---|---|"]
    fam = 1 - 0.05 / FAMILY
    for level, (data, arm) in itertools.product(pb.LEVELS, PRIMARY):
        keys = use_keys.get((level, data), [])
        if len(keys) < 3:
            continue
        c, r = zip(*(got[level, k, arm, data] for k in keys))
        hyb = np.array([x[arm]["bond_rms_ma"] for x in r])
        run = np.array([x["me_w" if arm == "hybrid" else "me_w_mp2"]["bond_rms_ma"] for x in r])
        sym = np.array([x["fits"]["same_weights"]["0.1%"]["bond_rms_ma"] for x in c])
        d, held = hyb - run, hyb - sym
        rest = np.array([v for k, v in zip(keys, d) if k not in DISPUTED])
        one, two = words(d, run.mean()), words(held, sym.mean())
        v = one if one == two else f"undecided: {one} as run, {two} with the baseline held in symmetry"
        lines.append(f"| {level}, {data}, {'class offsets' if arm == 'hybrid' else 'MP2'} | {len(d)} | {d.mean():+.3f} | {span(d)} | "
                     f"{span(d, fam)} | {v} | {held.mean():+.3f} ({span(held, fam)}) | "
                     + (f"{rest.mean():+.3f} ({span(rest, fam)}; {len(rest)}) |" if len(rest) > 2 else f"too few ({len(rest)}) |"))
    return lines


def table(out_dir: Path) -> str:
    import paper_figures as pf
    got, use_keys = load(out_dir), compared(out_dir)
    for (level, data), keys in use_keys.items():
        for arm in ("hybrid", "hybrid_mp2"):
            missing = [k for k in keys if (level, k, arm, data) not in got]
            if missing:
                raise SystemExit(f"{level} {data} {arm}: no controls for {', '.join(missing)}; run 'fit' first")
    commit = next(iter(got.values()))[0]["commit"] if got else "-"
    lines = [f"commit {commit}. Analyses added after review (D-502 to D-504). Negative differences favour the hybrid.", "",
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
        sets = [("mixed estimation, same data term, as run", [x[base]["bond_rms_ma"] for x in r])]
        sets += [(w, [rms(x, n) if "0.1%" in x["fits"].get(n, {}) else None for x in c]) for n, w, arms in AGAINST if arm in arms]
        for w, b in sets:
            use = [i for i, v in enumerate(b) if v is not None]
            a, v = np.array([r[i][arm]["bond_rms_ma"] for i in use]), np.array([b[i] for i in use], dtype=float)
            if len(use) < 3:
                lines.append(f"| {w} | {len(use)} | | | | too few molecules |")
                continue
            low, high = pf.interval(a - v)
            lines.append(f"| {w} | {len(use)} | {a.mean():.3f} | {v.mean():.3f} | {(a - v).mean():+.3f} | {low:+.3f} to {high:+.3f} |")
        lines += ["", "| weights | n | hybrid | same data term | matched | hybrid minus same data term | hybrid minus matched | "
                  "constants alone (n) | share of the structure from the data | a bond's sd from the data alone, median, mA |",
                  "|---|---:|---:|---:|---:|---|---|---:|---:|---:|"]
        for f in [*map(label, FLOORS), "shared", "electronic", "published"]:
            have = [x for x in c if f in x["fits"]["same_weights"]]
            if len(have) < 3:
                continue
            v = {n: np.array([rms(x, n, f) for x in have]) for n in ("hybrid_quadratic", "same_weights", "matched")}
            none = [rms(x, "none", f) for x in have if f in x["fits"].get("none", {})]
            row = [f, str(len(have)), *(f"{q.mean():.3f}" for q in v.values())]
            for n in ("same_weights", "matched"):
                d = v["hybrid_quadratic"] - v[n]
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
            lines += ["", "published corrections | constants used | hybrid | same data term | matched | constants alone, bond RMS, mA", "---|---:|---:|---:|---:|---:"]
            lines += [f"{k} ({x['published']['level']}) | {x['published']['constants']} of {x['published']['of']} | "
                      + " | ".join(f"{rms(x, n, 'published'):.3f}" if "published" in x["fits"].get(n, {}) else "-"
                                   for n in ("hybrid_quadratic", "same_weights", "matched", "none")) for k, x in own]
        bent = [(k, x["free_baseline_out_of_plane_ma"]) for k, x in zip(keys, c) if x["free_baseline_out_of_plane_ma"]]
        lines += ["", "planar molecules whose baseline, as run, leaves the plane (mA): "
                  + (", ".join(f"{k} {v:.1f}" for k, v in bent if v > 0.1) or "none")]
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "fit":
        fit_all(Path(sys.argv[2]).resolve())
    elif len(sys.argv) == 3 and sys.argv[1] == "hessians":
        hessians(Path(sys.argv[2]).resolve())
    elif len(sys.argv) == 3 and sys.argv[1] == "table":
        print(table(Path(sys.argv[2]).resolve()))
    elif len(sys.argv) == 3 and sys.argv[1] == "power":
        print(power(Path(sys.argv[2]).resolve()))
    else:
        raise SystemExit(__doc__)
