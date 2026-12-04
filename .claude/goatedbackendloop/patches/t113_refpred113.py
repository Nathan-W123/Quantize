"""Predicted distortion constants (pred/obs - 1, parent) with the level's own
Hessian AT a geometry: the level minimum, the reference (r_e^SE / r_e), and the
fits' answers (their nearest cached Hessian, or computed). If even the
reference's own Hessian misses the observed constants by as much as the fit's,
no geometry near the reference satisfies the rows.
    QLEVEL=... python refpred113.py <mol> <answer json>..."""
import json
import sys
import numpy as np
import common as C
import fullcd as F
import hutil as U
from backend.spectral.centrifugal_distortion import compute_cd_constants

molkey = sys.argv[1]
mol = C.molecule(molkey)
hc = U.HC(mol.elems)
m = np.asarray(mol.species[0].masses(mol.masses), float)
if molkey == "thiophene":
    RED, KEYS = "S", ("DJ", "DJK", "d1", "d2")
    obs = {"DJ": 0.703074, "DJK": 0.535835, "d1": -0.3116416, "d2": -0.0673942}          # kHz
else:
    RED, KEYS = "A", ("DJ", "DJK", "DK")
    obs = {"DJ": 37.59e3, "DJK": -172.9e3, "DK": 973.3e3}                                 # kHz


def nearest_cached(x):
    best = None
    for f in sorted(C.HCACHE_DIR.glob("*/*.npz")):
        with np.load(f, allow_pickle=False) as z:
            if [str(e) for e in z["elements"].tolist()] != list(mol.elems):
                continue
            c = np.asarray(z["coords"], float)
        d = float(np.sqrt(np.mean((F.align(c, x) - x) ** 2)))
        if best is None or d < best[0]:
            best = (d, c)
    return best


def line(name, x):
    b = nearest_cached(x)
    if b is not None and b[0] < 1e-5:
        xh = b[1]
    else:
        xh = np.asarray(x, float)
    H = hc.get(xh)
    c = compute_cd_constants(H, xh, m, min_freq_cm=50.0, fd_delta=0.05, sigma_fraction=0.05,
                             reduction=RED, with_residual=False)
    v = {k: 1e3 * getattr(c, k) for k in KEYS}
    s = C.score(mol, xh)
    print(f"{name:26s} bond RMS {s['bond_rms_ma']:7.3f} mA  " +
          "  ".join(f"{k} {100 * (v[k] / obs[k] - 1):+6.1f}%" for k in KEYS))


line("level minimum", C.theory_coords(molkey))
line("reference geometry", np.asarray(mol.geometry, float))
for p in sys.argv[2:]:
    d = json.loads(open(p).read())
    line(f"{d.get('variant', d.get('tag', p))} answer", np.asarray(d["coords"], float))
print("hessians", U.STATS)
