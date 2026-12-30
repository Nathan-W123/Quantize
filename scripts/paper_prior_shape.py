"""Is the energy surface the right shape for a prior? (Sec. 2.5 of the paper.)

    python -I scripts/paper_prior_shape.py run <hf|b3lyp> <out_dir> [molecule ...]   (one JSON per molecule)
    python -I scripts/paper_prior_shape.py table <out_dir>       (also the test of the covariance, D-502 g, D-504 n)

On the reference molecules of dev/offset_references.py, none of them held out, and on the
surface the method uses: E' = E - sum(tau r), tilted as the engine tilts it, but to class
offsets taken from the other molecules only.
- what the prior assumes: with alpha set from sigma_x (Eq. 5), the standard deviation the
  surface alone gives each bond and each valence angle at the tilted minimum;
- what the errors are: the angles of that minimum minus the reference's (and the uncorrected
  theory's), and the bonds after the class offset;
- a direct test of the covariance, with no rotational data: how probable the displacement
  from the tilted minimum to the reference is under c/H, against a diagonal prior with the
  same average bond and angle widths, one scale c each for all molecules.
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
        if not any(abs(value(x, m) - value(x, k)) < 1e-5 and np.abs(r - q).max() < 1e-5 for k, q in out):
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
    method, basis, aub = pb._setup(level)
    from backend.registry import get_backend
    from backend.quantum import _detect_bonds
    from dev.offset_references import CALIBRATION_RE
    sigma_x = float(aub.SIGMA_X_ANG)
    known = {m.key for m in CALIBRATION_RE}
    if set(keys) - known:
        raise SystemExit(f"not reference molecules: {', '.join(sorted(set(keys) - known))}")
    for m in CALIBRATION_RE:
        path = out_dir / f"{level}_{m.key}_shape.json"
        if (keys and m.key not in keys) or path.exists():
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            x0 = np.asarray(pb.theory_minimum(aub, m, method, basis), float)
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
    """{class: {"errors_ang": {molecule: [error, ...]}, ...}} of the shipped offsets."""
    method, basis = pb.LEVELS[level]
    return json.loads((pb.ROOT / ".github" / "backend" / "spectral" / "data" / "bond_offsets_by_level.json")
                      .read_text())["levels"][f"{method}/{basis}"]["classes"]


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


def displacement(x, ref, bonds, angles):
    """The displacement over the symmetric directions that gives the distinct bonds and angles
    the reference's values: exact in those coordinates, not to first order in the atoms' moves."""
    rows = np.array([r / (0.01 if len(m) == 2 else 1.0) for m, r in bonds + angles])          # 0.01 A counts as 1 deg
    d = [(value(ref, m) - value(x, m)) / (0.01 if len(m) == 2 else 1.0) for m, _ in bonds + angles]
    if np.linalg.matrix_rank(rows) < rows.shape[1]:
        raise ValueError("the bonds and angles do not fix every symmetric displacement")
    return np.linalg.lstsq(rows, np.array(d), rcond=None)[0]


def force_precision(H, bonds):
    """D-504 r: the precision if what the offsets leave is a random force along each bond,
    covariance H^-1 (sum r r' + delta) H^-1, with delta 1% of the sum's mean eigenvalue."""
    F = sum(np.outer(r, r) for _, r in bonds)
    return H @ np.linalg.inv(F + 0.01 * np.trace(F) / len(F) * np.eye(len(F))) @ H


CANDIDATES = ("surface", "diagonal", "predicates", "forces")


def residual(elems, pairs, tri, npz, sigma_x) -> tuple:
    """(e, {candidate: precision}): the reference less the tilted minimum over the symmetric
    displacements (A), and the priors around that minimum: the surface's lambda H with Eq. (5)'s
    lambda, its matched diagonal one, the benchmark baseline's (one width per bond, one per
    angle) and random forces along the bonds."""
    from scripts.mixed_estimation_baseline import _ANGLE_SIGMA_PER_ANG
    x = npz["coords"]
    lam = KELVIN_PER_HARTREE / prior_widths(x, npz["hessian_bohr"], pairs, tri, sigma_x)["temperature_k"]
    V, H = symmetric_space(elems, x), npz["hessian_bohr"] / BOHR ** 2
    H = lam * V.T @ ((H + H.T) / 2) @ V
    bonds, angles = distinct(pairs, V, x), distinct(tri, V, x)
    plain = sum(np.outer(r, r) / (sigma_x * (1 if len(m) == 2 else _ANGLE_SIGMA_PER_ANG)) ** 2 for m, r in bonds + angles)
    return displacement(x, npz["reference"], bonds, angles), {
        "surface": H, "diagonal": matched_diagonal(np.linalg.inv(H), bonds, angles)[1], "predicates": plain,
        "forces": force_precision(H, bonds)}


def scaled_loglik(es, precs) -> tuple[float, float]:
    """(log-likelihood, c) of residuals with precision P/c, the one scale c at its best value."""
    n = sum(len(e) for e in es)
    c = sum(float(e @ P @ e) for e, P in zip(es, precs)) / n
    return 0.5 * (sum(np.linalg.slogdet(P)[1] for P in precs) - n * np.log(2 * np.pi * c) - n), c


def draws_from(precs, c, n, rng) -> list:
    """n sets of residuals, one (k x n) array per molecule, with precision P/c."""
    return [np.linalg.solve(np.linalg.cholesky(P).T, rng.standard_normal((len(P), n))) * np.sqrt(c) for P in precs]


def gains(sets, Hs, Ps) -> np.ndarray:
    """The log-likelihood gain of H over P in each simulated set (scaled_loglik, vectorised)."""
    n, out = sum(map(len, Hs)), []
    for precs in (Hs, Ps):
        q = sum(np.einsum("ij,ik,kj->j", s, P, s) for s, P in zip(sets, precs))
        out.append(0.5 * (sum(np.linalg.slogdet(P)[1] for P in precs) - n * np.log(q / n)))
    return out[0] - out[1]


def misfit(es, precs, draws=2000, seed=20261230) -> float:
    """D-505: the probability of whitened residuals this uneven (their fourth powers along the
    prior's own eigenvectors, at its best scale) if this prior described the errors."""
    def fourth(sets):
        z = np.vstack([np.sqrt(w)[:, None] * (v.T @ s) for s, (w, v) in zip(sets, map(np.linalg.eigh, precs))])
        return (z ** 4).sum(axis=0) / (z ** 2).sum(axis=0) ** 2
    got = fourth([np.asarray(e)[:, None] for e in es])[0]
    return float((1 + (fourth(draws_from(precs, 1.0, draws, np.random.default_rng(seed))) >= got).sum()) / (1 + draws))


def compare(es, Hs, Ps, draws=2000, seed=20261229) -> dict:
    """The surface's covariance against the matched diagonal one (D-502 g, D-505)."""
    (la, ca), (lb, cb) = scaled_loglik(es, Hs), scaled_loglik(es, Ps)
    rng, d = np.random.default_rng(seed), la - lb
    if_diag, if_surf = gains(draws_from(Ps, cb, draws, rng), Hs, Ps), gains(draws_from(Hs, ca, draws, rng), Hs, Ps)
    p_diag, p_surf = (float((1 + n) / (1 + draws)) for n in ((if_diag >= d).sum(), (if_surf <= d).sum()))
    fits = {"surface": misfit(es, Hs), "diagonal": misfit(es, Ps)}
    # Below 1e-6 the two priors are the same one and the sign is rounding.
    word = ("preferred to the diagonal prior" if d > 1e-6 and p_diag < 0.05 else
            "the diagonal prior preferred" if d < -1e-6 and p_surf < 0.05 else "undecided")
    if max(fits.values()) < 0.05:
        word += "; neither describes the errors"
    # How often the right prior would be preferred: the gain has to pass the other's 5% point.
    power = {"if_surface": float(np.mean(if_surf > max(np.quantile(if_diag, 0.95), 0))),
             "if_diagonal": float(np.mean(if_diag < min(np.quantile(if_surf, 0.05), 0)))}
    return {"directions": sum(map(len, es)), "loglik_gain": d, "c_surface": ca, "c_diagonal": cb,
            "p_if_diagonal": p_diag, "p_if_surface": p_surf, "p_fit": fits, "power": power, "verdict": word}


def shape_test(rows, level, out_dir) -> dict:
    from dev.offset_references import CALIBRATION_RE
    elems = {m.key: list(m.elems) for m in CALIBRATION_RE}
    es, priors = zip(*(residual(elems[r["key"]], [tuple(p) for p in r["pairs"]], [tuple(a) for a in r["angles"]],
                                dict(np.load(out_dir / f"{level}_{r['key']}_shape.npz")), r["sigma_x_ang"]) for r in rows))
    P = {c: [p[c] for p in priors] for c in CANDIDATES}
    Hs, Ps = P["surface"], P["diagonal"]
    out = compare(es, Hs, Ps)
    each = [0.5 * (np.linalg.slogdet(H)[1] - np.linalg.slogdet(P)[1] - len(e) * np.log(out["c_surface"] / out["c_diagonal"])
                   - e @ H @ e / out["c_surface"] + e @ P @ e / out["c_diagonal"]) for e, H, P in zip(es, Hs, Ps)]
    out["largest"] = max(((r["key"], float(v)) for r, v in zip(rows, each)), key=lambda k: abs(k[1]))
    out["favouring_surface"] = int(np.sum(np.array(each) > 0))
    best = scaled_loglik(es, Ps)[0]
    out["others"] = {c: {"gain_over_diagonal": scaled_loglik(es, P[c])[0] - best, "p_fit": misfit(es, P[c])}
                     for c in ("predicates", "forces")}
    k = [r["key"] for r in rows].index(out["largest"][0])
    if len(rows) > 1:
        rest = compare(*([v for i, v in enumerate(a) if i != k] for a in (es, Hs, Ps)))
        out["without_largest"] = {q: rest[q] for q in ("loglik_gain", "p_if_diagonal", "p_if_surface", "verdict")}
    return out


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
            "worst": worst["key"], "error_angle_without_worst": rms(rest) if rest else None}


def table(out_dir: Path) -> str:
    from scripts.mixed_estimation_baseline import _ANGLE_SIGMA_PER_ANG
    lines = [f"mixed estimation's rule: {1e-3 * _ANGLE_SIGMA_PER_ANG:.3f} deg per mA"]
    for level in pb.LEVELS:
        rows = [json.loads(p.read_text()) for p in sorted(out_dir.glob(f"{level}_*_shape.json"))]
        if not rows:
            continue
        s = summary(rows, level)
        lines += [f"{level}: {s['molecules']} molecules",
                  f"  the prior: bonds {s['prior_bond_ma'][0]:.1f} to {s['prior_bond_ma'][1]:.1f} mA, angles "
                  f"{s['prior_angle_deg']:.2f} deg rms, {s['prior_ratio']:.3f} deg per mA; 1/alpha = {s['temperature_k']:.0f} K",
                  f"  the errors: {s['n_bonds']} bonds {s['error_bond_ma']:.2f} mA rms after offsets, {s['n_angles']} angles "
                  f"{s['error_angle_deg']:.2f} deg rms, {s['error_ratio']:.3f} deg per mA (medians {s['median_ratio']:.3f})",
                  f"  largest angle error in {s['worst']}; without it {s['error_angle_without_worst']:.2f} deg rms; "
                  f"angles of the uncorrected minimum {s['error_angle_theory_deg']:.2f} deg rms"]
        g = shape_test(rows, level, out_dir)
        lines += [f"  the covariance itself: lambda H against a matched diagonal prior over {g['directions']} symmetric displacements: "
                  f"log-likelihood {g['loglik_gain']:+.2f}, {g['verdict']} (p {g['p_if_diagonal']:.3f} if diagonal, "
                  f"{g['p_if_surface']:.3f} if the surface's); better for {g['favouring_surface']} of {len(rows)} molecules; "
                  f"largest share {g['largest'][0]} {g['largest'][1]:+.2f}",
                  f"  chance that the right one is preferred: {g['power']['if_surface']:.0%} if the surface's, "
                  f"{g['power']['if_diagonal']:.0%} if the diagonal",
                  "  does it describe the errors (p): " + ", ".join(
                      f"{c} {p:.3f}" for c, p in [*g["p_fit"].items(), *((c, v["p_fit"]) for c, v in g["others"].items())]),
                  "  log-likelihood over the diagonal prior: " + ", ".join(
                      f"{c} {v['gain_over_diagonal']:+.2f}" for c, v in g["others"].items())]
        if "without_largest" in g:
            w = g["without_largest"]
            lines += [f"  without {g['largest'][0]}: log-likelihood {w['loglik_gain']:+.2f}, {w['verdict']} "
                      f"(p {w['p_if_diagonal']:.3f} if diagonal, {w['p_if_surface']:.3f} if the surface's)"]
    return "\n".join(lines)


def main(argv) -> None:
    if len(argv) >= 4 and argv[1] == "run" and argv[2] in pb.LEVELS:
        run(argv[2], Path(argv[3]).resolve(), argv[4:])
    elif len(argv) == 3 and argv[1] == "table":
        pb._setup("hf")
        print(table(Path(argv[2])))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(list(sys.argv))
