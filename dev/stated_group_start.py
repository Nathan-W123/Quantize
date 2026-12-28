"""A stated point group never projects start 1 (T-221, backlog B14).

symmetrize_starts (backend/multistart.py) projects the nudged starts onto the
first start's group and returns the first start as given (D-277); the fit
then projects each trial step (quantize.py, after the back-transform). From a
start some way off the stated group, each projected trial jumps by the whole
off-group distance, the step test rejects it, and the run reports the start
it was given -- outside the group it was told to hold -- as converged.

This builds NH3 configs with rigid rotational constants from r 1.0110 A and
HNH 106.7 deg (14NH3, 15NH3, ND3: B, C; NH2D: A, B, C; sigma 0.05 MHz),
pyscf HF/cc-pVDZ, symmetry C3v, starts jittered about that structure, and
runs `quantize run` on each.

Usage:
    python dev/stated_group_start.py OUT_DIR [PRESET] [none|hessian] [JITTER_SD] [SEEDS]

Measured 2026-12-28 (T-221), 8 seeds per row, "outside" = answer's N-H bonds
differ (all such answers were the given start, unchanged, 0 steps accepted,
spectral RMS 3.7-37 GHz):

    jitter sd (A)            0.005  0.01  0.02  0.03  0.05  0.1
    start off-group median   0.015  0.031 0.060 0.089 0.118 0.136
    FAST_DEBUG, no corr.     0/8    2/8   2/8   2/8   4/8   3/8
    BALANCED,   no corr.     0/8    1/8   1/8   2/8   3/8   4/8
    FAST_DEBUG, Hessian corr 0/8    0/8   0/8   0/8   1/8   0/8
    BALANCED,   Hessian corr 0/8    0/8   0/8   0/8   0/8   0/8

With corrections built from Hessians a probe descends to the theory minimum
first; without them the nudged starts are fitted as built (unprojected), so
BALANCED's other starts do not rescue the run. The smallest failing start was
0.042 A off the group.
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

R_E, THETA_DEG = 1.0110, 106.7
N14, N15, H, D = 14.0030740048, 15.0001088982, 1.00782503207, 2.01410177785
CORRECTIONS = {
    "none": {"mode": "none"},
    "hessian": {"mode": "user_only", "harmonic_from_hessian": True, "harmonic_sigma_fraction": 0.02,
                "anharmonic_from_hessian": True, "anharmonic_fd_delta_ang": 0.01,
                "nonconvergent_policy": "warn", "electronic_correction": False},
}


def reference():
    th = np.radians(THETA_DEG)
    rho = R_E * np.sin(th / 2) / np.sin(np.radians(60))
    h = np.sqrt(R_E ** 2 - rho ** 2)
    return np.array([[0, 0, h]] + [[rho * np.cos(a), rho * np.sin(a), 0.0]
                                   for a in np.radians([0, 120, 240])])


def config(start, name, preset, corrections, out):
    from backend.spectral.spectral import _rotational_constants as abc
    ref = reference()
    isos = []
    for label, masses, comps in (("14NH3", [N14, H, H, H], "BC"), ("15NH3", [N15, H, H, H], "BC"),
                                 ("14ND3", [N14, D, D, D], "BC"), ("14NH2D", [N14, H, H, D], "ABC")):
        abc_mhz = dict(zip("ABC", abc(ref, np.array(masses))))
        isos.append({"name": label, "masses": masses, "components": list(comps),
                     "obs_b0_mhz": [float(abc_mhz[k]) for k in comps],
                     "alpha_mhz": [0.0] * len(comps), "sigma_mhz": [0.05] * len(comps)})
    return {"name": name, "coordinate_mode": "internal", "elements": ["N", "H", "H", "H"],
            "geometry": {"method": "coords", "coords_angstrom": np.asarray(start).tolist()},
            "symmetry": "C3v", "isotopologues": isos,
            "quantum": {"backend": "pyscf_hf", "method": "hf", "basis": "cc-pvdz"},
            "rovibrational_corrections": copy.deepcopy(CORRECTIONS[corrections]),
            "preset": preset, "rng_seed": 17, "output": {"root": str(out), "artifacts": True}}


def run(out, preset="FAST_DEBUG", corrections="none", sd=0.01, seeds=8):
    import yaml
    from backend.symmetry import create_symmetry
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    outside = 0
    for seed in range(seeds):
        x = reference() + np.random.default_rng(seed).normal(0, sd, (4, 3))
        q, _ = np.linalg.qr(np.random.default_rng(7000 + seed).normal(size=(3, 3)))
        x = x @ q.T
        off = float(np.linalg.norm(create_symmetry("C3v", ["N", "H", "H", "H"], x).symmetrize(x) - x,
                                   axis=1).max())
        name = f"nh3_{preset}_{corrections}_{sd}_{seed}".lower()   # run folders are lower-case
        path = out / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config(x, name, preset, corrections, out), sort_keys=False))
        log = subprocess.run([sys.executable, str(_ROOT / "cli.py"), "run", str(path)], cwd=out,
                             capture_output=True, text=True, stdin=subprocess.DEVNULL,
                             env=dict(os.environ, OMP_NUM_THREADS="1"))
        text = log.stdout + log.stderr
        (out / f"{name}.log").write_text(text)
        found = sorted(glob.glob(str(out / f"*_{name}" / "exports" / "final_geometry.csv")))
        if not found:
            print(f"seed {seed}: start {off:.3f} A off C3v; no answer (see {name}.log)")
            continue
        xf = np.array([[float(v) for v in row[2:5]] for row in list(csv.reader(open(found[-1])))[1:]])
        bonds = np.linalg.norm(xf[1:] - xf[0], axis=1)
        rms = re.findall(r"Spectral RMS \(MHz\)\s*:\s*([0-9.eE+-]+)", text)
        bad = np.ptp(bonds) > 1e-4
        outside += bad
        print(f"seed {seed}: start {off:.3f} A off C3v; answer bonds {np.round(bonds, 4).tolist()}"
              f"{' OUTSIDE C3v' if bad else ''}; spectral RMS {rms[-1] if rms else '?'} MHz")
    print(f"{outside}/{seeds} answers outside the stated group")
    return outside


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    a = sys.argv[1:]
    run(a[0], a[1] if len(a) > 1 else "FAST_DEBUG", a[2] if len(a) > 2 else "none",
        float(a[3]) if len(a) > 3 else 0.01, int(a[4]) if len(a) > 4 else 8)
