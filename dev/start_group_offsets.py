"""How far each benchmark start sits from its point group (T-225, backlog B14).

The B14 fix would project start 1 onto its group before the fit; today only
the nudged starts are projected (symmetrize_starts, D-277). This measures what
that would move.

    python dev/start_group_offsets.py offsets
    python dev/start_group_offsets.py frames
    python dev/start_group_offsets.py fit KEY TAG METHOD BASIS   # e.g. ketene b3lyp_6-31gd b3lyp "6-31g*"

``offsets`` reads the cached theory minima the accuracy benchmark starts from
(output/theory_geometries_{hf_6-31g,b3lyp_6-31gd}.json, symmetry auto) and
prints each one's largest atom move under its detected group's projection and
the largest change of an interatomic distance. ``fit`` fits a validation
molecule (pyscf, its measured constants, Cartesian, the theory minimum as the
prior target with sigma 0.01 A, max_iter 40: a simplified benchmark fit) from
the minimum as it is and projected, and then held to its group in the frame
detect_symmetry chose and in the best frame, and compares the answers.
``frames`` refines each detected frame (Nelder-Mead over a small rotation,
minimising the projection's largest atom move) and prints both residuals.

Measured 2026-12-28 (T-225):
- The benchmark harness builds its fits with MolecularOptimizer directly
  (scripts/accuracy_upgrades_benchmark.py hybrid_fit,
  scripts/monofluoro_benchmark.py run_fit), not through run_multistart, so a
  fix in symmetrize_starts changes no benchmark row.
- 67 cached starts: atom move median 4.3e-5 A, 21 above 1e-4, 4 above 1e-3
  (formaldehyde HF 0.0141, B3LYP 0.0131; thiirane HF 0.0141; ketene B3LYP
  0.0151 A), but interatomic distances change by at most 0.24 mA: the large
  moves are a rigid tilt of the detection frame, not asymmetry.
- The four shipped configs that give coordinates are exactly symmetric
  (1e-16 A); the SMILES-built ones need PubChem and were not measured.
- Answers from the minimum as-is vs projected: formaldehyde HF 0.0007 mA,
  cyclopropanone HF 0.0001 mA, ketene B3LYP 0.074 mA (accepted 3 of 18 steps
  vs 6 of 11: a different path).
- The large moves come from detect_symmetry's frame: it takes the first
  candidate frame that passes at DETECT_TOL_ANG (0.05 A), and for a molecule
  with atoms on its axis the in-plane direction can come from an on-axis
  atom's noise (formaldehyde HF: O sits 4e-5 A off the C2 axis, and that
  direction is 0.88 deg out of the molecular plane). 4 of 54 cached starts
  (formaldehyde HF and B3LYP, thiirane HF, ketene B3LYP) have frames 0.5-0.9
  deg from the best; in the best frame their atoms move <= 0.023 mA and
  distances <= 0.03 mA, against 0.10-0.24 mA in the detected one. The other
  starts' residue is the minimum's own (acetyl fluoride B3LYP 0.37 mA,
  cyclopropanone HF 0.22 mA, fluoroethane 0.23 mA).
- Fits held in the detected vs best frame: formaldehyde HF 0.0007 mA,
  B3LYP 0.0001 mA, ketene B3LYP 0.074 mA (18 iterations vs 11). The prior
  Kabsch-aligns its target, so a rotated group costs it nothing once the fit
  has moved.
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT / ".github"), str(_ROOT)]

TAGS = ("hf_6-31g", "b3lyp_6-31gd")


def _molecules():
    import dev.monofluoro_references as M
    import dev.validation_references as V
    out = {}
    for coll in (M.MOLECULES, getattr(M, "MOLECULES_SET2", []), getattr(M, "MOLECULES_SET3", []),
                 M.CALIBRATION_ONLY, M.CALIBRATION_CS, M.HELDOUT, V.VALIDATION_SET):
        for m in (coll.values() if isinstance(coll, dict) else coll):
            if getattr(m, "key", None):
                out[m.key] = m
    return out


def _minimum(tag, key):
    path = _ROOT / "output" / f"theory_geometries_{tag}.json"
    return np.asarray(json.loads(path.read_text(encoding="utf-8"))[key]["coords"], dtype=float)


def _group(elems, x):
    from backend.symmetry import create_symmetry
    with contextlib.redirect_stdout(io.StringIO()):
        return create_symmetry("auto", list(elems), x)


def offsets():
    mols = _molecules()
    moves = []
    for tag in TAGS:
        path = _ROOT / "output" / f"theory_geometries_{tag}.json"
        if not path.is_file():
            print(f"{tag}: no cache ({path})")
            continue
        for key in sorted(json.loads(path.read_text(encoding="utf-8"))):
            if key not in mols:
                print(f"{tag:13s} {key:22s} (no reference entry)")
                continue
            x = _minimum(tag, key)
            sym = _group(mols[key].elems, x)
            p = sym.symmetrize(x)
            move = float(np.max(np.linalg.norm(p - x, axis=1)))
            dist = float(np.max(np.abs(np.linalg.norm(x[:, None] - x[None], axis=2)
                                       - np.linalg.norm(p[:, None] - p[None], axis=2))))
            moves.append(move)
            print(f"{tag:13s} {key:22s} {sym.point_group:6s} atom move {move:.2e} A, "
                  f"distances change {1e3 * dist:.3f} mA")
    if moves:
        print(f"\n{len(moves)} starts: median {np.median(moves):.2e} A, above 1e-4 A "
              f"{sum(m > 1e-4 for m in moves)}, above 1e-3 A {sum(m > 1e-3 for m in moves)}")


def _best_frame(pg, elems, x, R0):
    """The detected frame turned by the small rotation that minimises the
    projection's largest atom move."""
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation
    from backend.symmetry import PointGroupSymmetry

    def sym(R):
        with contextlib.redirect_stdout(io.StringIO()):
            return PointGroupSymmetry(pg, list(elems), x, orientation=R)

    def move(v):
        try:
            R = R0 @ Rotation.from_rotvec(v).as_matrix().T
            return float(np.max(np.linalg.norm(sym(R).symmetrize(x) - x, axis=1)))
        except ValueError:
            return 1.0
    v = minimize(move, np.zeros(3), method="Nelder-Mead",
                 options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000}).x
    return R0 @ Rotation.from_rotvec(v).as_matrix().T, float(np.degrees(np.linalg.norm(v))), sym


def _dist_change(a, b):
    return float(np.max(np.abs(np.linalg.norm(a[:, None] - a[None], axis=2)
                               - np.linalg.norm(b[:, None] - b[None], axis=2))))


def frames():
    from backend.symmetry import detect_symmetry
    mols = _molecules()
    for tag in TAGS:
        path = _ROOT / "output" / f"theory_geometries_{tag}.json"
        if not path.is_file():
            continue
        for key in sorted(json.loads(path.read_text(encoding="utf-8"))):
            if key not in mols:
                continue
            el = list(mols[key].elems)
            x = _minimum(tag, key)
            pg, R0 = detect_symmetry(el, x)
            if pg == "C1" or pg.startswith(("Cinf", "Dinf")):
                continue
            Rb, tilt, sym = _best_frame(pg, el, x, R0)
            p0, p1 = sym(R0).symmetrize(x), sym(Rb).symmetrize(x)
            print(f"{tag:13s} {key:20s} {pg:4s} detected: atoms move "
                  f"{1e3 * np.max(np.linalg.norm(p0 - x, axis=1)):7.3f} mA, distances "
                  f"{1e3 * _dist_change(x, p0):.4f} mA | best ({tilt:.3f} deg away): atoms move "
                  f"{1e3 * np.max(np.linalg.norm(p1 - x, axis=1)):7.4f} mA, distances "
                  f"{1e3 * _dist_change(x, p1):.5f} mA", flush=True)


def fit(key, tag, method, basis):
    import dev.validation_references as V
    from backend.quantize import MolecularOptimizer
    from scripts.monofluoro_benchmark import build_isotopologues
    mol = {m.key: m for m in V.VALIDATION_SET}[key]
    th = _minimum(tag, key)
    sym = _group(mol.elems, th)
    ref = mol.internal_coordinates(mol.geometry)
    from backend.symmetry import detect_symmetry
    pg, R0 = detect_symmetry(list(mol.elems), th)
    Rb, tilt, frame_sym = _best_frame(pg, mol.elems, th, R0)
    runs = (("as-is", th, "auto"), ("projected", sym.symmetrize(th), "auto"),
            ("detected frame", th, frame_sym(R0)), (f"best frame ({tilt:.3f} deg)", th, frame_sym(Rb)))
    got = {}
    for name, x0, symmetry in runs:
        opt = MolecularOptimizer(elems=list(mol.elems), coords=x0, isotopologues=build_isotopologues(mol),
                                 quantum_backend="pyscf_hf", orca_method=method, orca_basis=basis,
                                 coordinate_mode="cartesian", use_autoconfig=False, max_iter=40,
                                 hess_recalc_every=10, prior_target_coords=th,
                                 quantum_prior_sigma_ang=0.01, symmetry=symmetry)
        with contextlib.redirect_stdout(io.StringIO()):
            x = np.asarray(opt.run(), dtype=float)
        got[name] = mol.internal_coordinates(x)
        acc = sum(1 for h in opt.history if h.get("accepted"))
        print(f"{key} {tag} {name}: accepted {acc}/{len(opt.history)}; bond errors (mA) "
              + ", ".join(f"{k} {1e3 * (got[name][k] - ref[k]):+.4f}" for k in mol.bonds), flush=True)
    names = [r[0] for r in runs]
    for i, j in ((0, 1), (2, 3)):
        a, b = got[names[i]], got[names[j]]
        print(f"{names[i]} vs {names[j]}: answers differ by at most "
              f"{1e3 * max(abs(a[k] - b[k]) for k in mol.bonds):.5f} mA (bonds), "
              f"{max(abs(a[k] - b[k]) for k in mol.angles):.6f} deg (angles)")


if __name__ == "__main__":
    args = sys.argv[1:]
    sys.argv = sys.argv[:1]   # scripts.monofluoro_benchmark reads the command line on import
    if args[:1] == ["offsets"]:
        offsets()
    elif args[:1] == ["frames"]:
        frames()
    elif args[:1] == ["fit"] and len(args) == 5:
        fit(*args[1:])
    else:
        sys.exit(__doc__)
