"""Is the energy surface the right shape for a prior? (Sec. 2.5 of the paper.)

    python -I scripts/paper_prior_shape.py run <hf|b3lyp> <out_dir> [molecule ...]   (one JSON per molecule)
    python -I scripts/paper_prior_shape.py table <out_dir>

On the reference molecules of dev/offset_references.py, none of them held out:
- what the prior assumes: with alpha set from sigma_x (Eq. 5), the standard deviation the
  surface alone gives each bond and each valence angle;
- what the errors are: theory minus reference for the same angles, and for the bonds after
  the class offset, each molecule corrected with an offset from the other molecules.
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
            x = np.asarray(pb.theory_minimum(aub, m, method, basis), float)
            H = get_backend(f"pyscf_{level}")(elems=list(m.elems), method=method, basis=basis).run_hessian(x).hessian_bohr
        ref = np.asarray(m.geometry, float)
        # The bonds the engine itself detects, as in its own prior weight.
        pairs = [(int(i), int(j)) for i, j in _detect_bonds(x, list(m.elems))]
        tri = valence_angles(pairs, x, ref)
        out = {"key": m.key, "level": level, "sigma_x_ang": sigma_x, "provenance": pb.provenance(), "coords": x.tolist(),
               "pairs": pairs, "angles": tri, "angle_error_deg": [angle(x, *t) - angle(ref, *t) for t in tri],
               **prior_widths(x, H, pairs, tri, sigma_x)}
        out_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1))
        print(f"{level} {m.key}: {len(pairs)} bonds, {len(tri)} angles", flush=True)


def errors_after_offsets(level: str, keys) -> list:
    """The pooled bond errors of ``keys`` (mA), each less the mean of its class over
    the other molecules of the shipped pool. A class with no other molecule is skipped."""
    method, basis = pb.LEVELS[level]
    classes = json.loads((pb.ROOT / ".github" / "backend" / "spectral" / "data" / "bond_offsets_by_level.json")
                         .read_text())["levels"][f"{method}/{basis}"]["classes"]
    out = []
    for c in classes.values():
        for k in keys:
            others = [e for m, v in c["errors_ang"].items() if m != k for e in v]
            if others:
                out += [1e3 * (e - float(np.mean(others))) for e in c["errors_ang"].get(k, [])]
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
                  f"  largest angle error in {s['worst']}; without it {s['error_angle_without_worst']:.2f} deg rms"]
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
