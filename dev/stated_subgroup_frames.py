"""A stated point group is placed by the spread of the atoms' coordinates,
which a symmetric or spherical top does not fix (T-223, backlog B4(r)).

create_symmetry with a stated label orients the molecule by the principal
axes of its (unweighted) coordinate spread
(PointGroupSymmetry._orient_to_standard) and then matches atoms under each
operation within 0.5 A; "auto" keeps the frame detect_symmetry found. When
the stated group's elements lie along a direction the spread leaves free -- any axis of a spherical top (CH4), a mirror plane or C2 axis
in the degenerate plane of a symmetric top (Cs of NH3, C2v of BF3) -- the
frame is arbitrary: the match fails ("Atom permutation detection failed"),
or succeeds at the loose tolerance in a frame the start is 0.05-0.25 A off.

    python dev/stated_subgroup_frames.py frames [N]        # N orientations (20); no quantum
    python dev/stated_subgroup_frames.py fit OUT_DIR SEED:SYMMETRY:PRESET:none|hessian ...

Measured 2026-12-28 (T-223). Frames over random orientations (start exactly
symmetric):

    molecule, stated group        right frame  wrong frame (off, A)  refused
    full groups: NH3 C3v, CH3F C3v, BF3 D3h and C3v, benzene D6h, water,
      SO2, H2CO C2v, CO2 Dinf_h, OCS Cinf_v, every shipped stated config: 20/20
    CH4 C3v (200 orientations)    16           24 (0.06-0.22)        160
    CH4 C2v (200)                 0            21 (0.11-0.25)        179
    CH4 Cs (200)                  0            26 (0.06-0.24)        174
    NH3 Cs (20)                   0            0                     20
    CH3F Cs (20)                  0            4 (0.006-0.24)        16
    BF3 C2v (20)                  0            2 (0.15-0.21)         18

CH4 fits, HF/cc-pVDZ, synthetic rigid constants for CH3D, CH2D2, 13CH3D and
CHD3 (A, B, C; sigma 0.05 MHz) from Td r 1.0870 A, start Td r 1.10 A:
- A wrong frame alone changes no answer: seed 9 (0.060 A off its frame) and
  seed 34 (right frame) put the C3 axis through the same H and fit the same
  structure, bonds within 0.01 mA without corrections and 0.06 mA with
  Hessian corrections. Every wrong-frame FAST_DEBUG fit accepted steps
  (8-13 of 25-27 without corrections).
- Which H the axis passes through does change it: bonds -1.087 A without
  corrections run 0.01-0.12 mA (stated C3v) and 0.7 mA for auto's axis;
  with Hessian corrections (rigid data, so the targets are inconsistent)
  the unique bond is 1.8-10 mA short depending on the axis.
- Under BALANCED (the default preset) every stated-group run failed: 6 of 6
  (C3v right frame 3/3, wrong frame 2/2, C2v 1/1), with the traceback above,
  as did the FAST_DEBUG starts the setup refused (4/4). Each start's optimizer
  rebuilds the stated group from its own geometry, and a nudged spherical
  top has arbitrary spread axes. auto (C3v detected) ran in 2/2.
"""
import copy
import csv
import glob
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT / ".github"), str(_ROOT)]

C12, C13, H, D = 12.0, 13.0033548378, 1.00782503207, 2.01410177785
CORRECTIONS = {
    "none": {"mode": "none"},
    "hessian": {"mode": "user_only", "harmonic_from_hessian": True, "harmonic_sigma_fraction": 0.02,
                "anharmonic_from_hessian": True, "anharmonic_fd_delta_ang": 0.01,
                "nonconvergent_policy": "warn", "electronic_correction": False},
}


def td(r):
    v = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3) * r
    return np.vstack([[0, 0, 0], v])


def _ring(n, r, z=0.0, phase=0.0):
    a = phase + 2 * np.pi * np.arange(n) / n
    return np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)]


def molecules():
    t = np.radians(106.7)
    h = 1.011 * np.sqrt(2 * (1 - np.cos(t)) / 3)
    nh3 = np.vstack([[0, 0, 0], _ring(3, h, -np.sqrt(1.011 ** 2 - h ** 2))])
    ch3f = np.vstack([[0, 0, 0], [0, 0, 1.38], _ring(3, 1.03, -0.36)])
    bf3 = np.vstack([[0, 0, 0], _ring(3, 1.31)])
    return {"CH4": (["C", "H", "H", "H", "H"], td(1.10), ["C3v", "C2v", "Cs"]),
            "NH3": (["N", "H", "H", "H"], nh3, ["C3v", "Cs"]),
            "CH3F": (["C", "F", "H", "H", "H"], ch3f, ["C3v", "Cs"]),
            "BF3": (["B", "F", "F", "F"], bf3, ["D3h", "C3v", "C2v"])}


def oriented(x0, seed):
    from scipy.spatial.transform import Rotation
    return x0 @ Rotation.random(random_state=seed).as_matrix().T + np.random.default_rng(seed).normal(0, 1, 3)


def frame_offset(pg, elems, x):
    """The start's largest atom distance from its stated group's projection,
    or None when the setup refuses."""
    import contextlib
    import io
    from backend.symmetry import create_symmetry
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            sym = create_symmetry(pg, elems, x)
    except ValueError:
        return None
    return float(np.max(np.linalg.norm(sym.symmetrize(x) - x, axis=1)))


def frames(n=20):
    for name, (el, x0, groups) in molecules().items():
        for pg in groups:
            offs = [frame_offset(pg, el, oriented(x0, s)) for s in range(n)]
            wrong = [round(o, 3) for o in offs if o is not None and o > 1e-3]
            right = sum(o is not None and o <= 1e-3 for o in offs)
            print(f"{name} stated {pg}: right frame {right}/{n}, wrong {len(wrong)} {wrong[:5]}, "
                  f"refused {sum(o is None for o in offs)}")


def isotopologues(ref):
    from backend.spectral.spectral import _rotational_constants as abc
    out = []
    for label, m in (("CH3D", [C12, H, H, H, D]), ("CH2D2", [C12, H, H, D, D]),
                     ("13CH3D", [C13, H, H, H, D]), ("CHD3", [C12, H, D, D, D])):
        out.append({"name": label, "masses": m, "components": list("ABC"),
                    "obs_b0_mhz": [float(v) for v in abc(ref, np.array(m))],
                    "alpha_mhz": [0.0] * 3, "sigma_mhz": [0.05] * 3})
    return out


def fit(out, plan):
    import yaml
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    el = ["C", "H", "H", "H", "H"]
    for item in plan:
        seed, symm, preset, corr = item.split(":")
        x = oriented(td(1.10), int(seed))
        off = frame_offset(symm, el, x)
        frame = "setup refuses" if off is None else f"{off:.3f} A off its frame"
        name = f"ch4_{seed}_{symm}_{preset}_{corr}".lower()   # run folders are lower-case
        cfg = {"name": name, "coordinate_mode": "internal", "elements": el,
               "geometry": {"method": "coords", "coords_angstrom": x.tolist()}, "symmetry": symm,
               "isotopologues": isotopologues(td(1.0870)),
               "quantum": {"backend": "pyscf_hf", "method": "hf", "basis": "cc-pvdz"},
               "rovibrational_corrections": copy.deepcopy(CORRECTIONS[corr]), "preset": preset,
               "rng_seed": 17, "output": {"root": str(out), "artifacts": True}}
        path = out / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        log = subprocess.run([sys.executable, str(_ROOT / "cli.py"), "run", str(path)], cwd=out,
                             capture_output=True, text=True, stdin=subprocess.DEVNULL,
                             env=dict(os.environ, OMP_NUM_THREADS="1"))
        text = log.stdout + log.stderr
        (out / f"{name}.log").write_text(text)
        head = f"{item}: start {frame}; exit {log.returncode}"
        found = sorted(glob.glob(str(out / f"*_{name}" / "exports" / "final_geometry.csv")))
        if not found:
            err = [ln for ln in text.splitlines() if "Error" in ln][-1:]
            print(f"{head}; no answer ({err[0][:100] if err else 'see ' + name + '.log'})")
            continue
        xf = np.array([[float(v) for v in row[2:5]] for row in list(csv.reader(open(found[-1])))[1:]])
        bonds = 1e3 * (np.linalg.norm(xf[1:] - xf[0], axis=1) - 1.0870)
        rms = re.findall(r"Spectral RMS \(MHz\)\s*:\s*([0-9.eE+-]+)", text)
        print(f"{head}; bonds - 1.0870 A (mA) {np.round(bonds, 2).tolist()}; "
              f"spectral RMS {rms[-1] if rms else '?'} MHz")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("frames", "fit") or (sys.argv[1] == "fit" and len(sys.argv) < 4):
        sys.exit(__doc__)
    if sys.argv[1] == "frames":
        frames(int(sys.argv[2]) if len(sys.argv) > 2 else 20)
    else:
        fit(sys.argv[2], sys.argv[3:])
