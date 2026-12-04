"""T-113 step 1-2: build the held Cartesian cubic T near the answer and check the
'full' derivative of the predicted distortion constants against brute force.

    QLEVEL=hf|b3lyp|analytic python check113.py <mol> plan|eval [xT_json]

plan : queue every Hessian the check needs (hworker.py computes them).
eval : read them from the cache and print/save the comparison.

x_T : the geometry of the cached Hessian nearest the held-Hessian (V2) answer
      (T-112 for thiophene; t113 water V2 run for water) -- the answer region.
Directional derivatives dC/ds along unit Cartesian directions u (A), central
differences with h = 0.01 A, at G1 = x_T, G2 = x_T + 0.25 (theory min - x_T),
G3 = x_T + a fixed random 5 mA (RMS) internal perturbation:
  brute : [C(H_qm(G+hu), G+hu) - C(H_qm(G-hu), G-hu)] / 2h      (Hessian recomputed)
  held  : [C(H_qm(G), G+hu) - C(H_qm(G), G-hu)] / 2h             (what the rows use)
  full  : [C(H_qm(G) + T.hu, G+hu) - C(H_qm(G) - T.hu, G-hu)] / 2h  (prototype)
  full_min : the same with T built at the level's minimum (the corrections' cubic),
             only where its Hessians are already cached.
"""
import json
import sys

import numpy as np

import common as C
import fullcd as F
import hutil as U
from backend.spectral.centrifugal_distortion import compute_cd_constants

molkey, phase = sys.argv[1], sys.argv[2]
mol = C.molecule(molkey)
th = C.theory_coords(molkey)
hc = U.HC(mol.elems)
m_par = np.asarray(mol.species[0].masses(mol.masses), float)
RED = "S" if molkey == "thiophene" else "A"
KEYS = ("DJ", "DJK", "DK", "d1", "d2") if RED == "S" else ("DJ", "DJK", "DK", "delta_J", "delta_K")
H_STEP = 0.01

xV2 = np.asarray(json.loads(open(sys.argv[3]).read())["coords"], float)
# nearest cached Hessian geometry to the V2 answer (bond lengths; then aligned)
best = None
for f in sorted(C.HCACHE_DIR.glob("*/*.npz")):
    with np.load(f, allow_pickle=False) as z:
        if [str(e) for e in z["elements"].tolist()] != list(mol.elems):
            continue
        c = np.asarray(z["coords"], float)
    d = float(np.sqrt(np.mean((F.align(c, xV2) - xV2) ** 2)))
    if best is None or d < best[0]:
        best = (d, c)
COMPUTE = phase == "evalc"          # water: compute missing Hessians inline (cheap)
if best is not None and best[0] < 1e-5:
    x_T = best[1]
    print(f"x_T: cached Hessian geometry {1e3 * best[0]:.4f} mA RMS from the V2 answer")
else:
    x_T = xV2
    print("x_T: the V2 answer itself (no cached Hessian within 0.01 mA)")


def rigid_basis(x):
    xc = x - x.mean(0)
    vs = []
    for k in range(3):
        t = np.zeros_like(x); t[:, k] = 1.0; vs.append(t.ravel())
        g = np.zeros(3); g[k] = 1.0
        vs.append(np.cross(g, xc).ravel())
    Q, _ = np.linalg.qr(np.array(vs).T)
    return Q


def deriigid(v, x):
    Q = rigid_basis(x)
    v = v - Q @ (Q.T @ v)
    return v / np.linalg.norm(v)


def stretch(x, pairs, move="both"):
    v = np.zeros_like(x)
    for i, j in pairs:
        e = (x[j] - x[i]) / np.linalg.norm(x[j] - x[i])
        v[j] += e; v[i] -= e
    return deriigid(v.ravel(), x)


th_al = F.align(th, x_T)
rng = np.random.default_rng(113)
G = {"G1 x_T": x_T,
     "G2 x_T+0.25(min-x_T)": x_T + 0.25 * (th_al - x_T)}
pert = deriigid(rng.normal(size=x_T.size), x_T).reshape(x_T.shape)
G["G3 x_T+5mA random"] = x_T + 0.005 * np.sqrt(x_T.size) * pert


def directions(x):
    d = {}
    if np.linalg.norm(th_al - x_T) > 1e-6:
        d["path min->x_T"] = deriigid((x_T - th_al).ravel(), x)
    if molkey == "thiophene":
        b = mol.bonds
        d["S-C sym"] = stretch(x, b["S1-C2"])
        d["C=C sym"] = stretch(x, b["C2-C3"])
        d["C3-C4"] = stretch(x, b["C3-C4"])
        d["C-H all"] = stretch(x, b["C2-H"] + b["C3-H"])
    else:
        (i, j), (k, l) = mol.bonds["O-H"]
        d["OH sym"] = stretch(x, [(i, j), (k, l)])
        e1 = stretch(x, [(i, j)]); e2 = stretch(x, [(k, l)])
        d["OH antisym"] = deriigid(e1 - e2, x)
        hh = stretch(x, [(j, l)])
        d["bend (H-H)"] = deriigid(hh - (hh @ d["OH sym"]) * d["OH sym"], x)
    d["random"] = deriigid(np.random.default_rng(7).normal(size=x.size), x)
    return d


def geometries_needed():
    xs = []
    for g in G.values():
        xs.append(g)
        for u in directions(g).values():
            xs += [g + H_STEP * u.reshape(g.shape), g - H_STEP * u.reshape(g.shape)]
    return xs


def cubic_geoms(xc, Hc):
    rec = []

    def fn(x):
        rec.append(np.asarray(x, float).copy())
        return np.zeros((x.size, x.size))
    from backend.spectral.harmonic_alpha import normal_mode_hessian_derivatives
    normal_mode_hessian_derivatives(fn, xc, Hc, m_par)
    return rec


def pred(H, x):
    c = compute_cd_constants(H, x, m_par, min_freq_cm=50.0, fd_delta=0.05, sigma_fraction=0.05,
                             reduction=RED, with_residual=False)
    return np.array([1e3 * getattr(c, k) for k in KEYS])          # kHz


H_T = hc.get(x_T, compute=COMPUTE)
if phase == "plan":
    need = cubic_geoms(x_T, H_T) + geometries_needed()
    miss = U.missing(hc, need)
    n = U.enqueue(miss, f"{molkey}")
    print(f"needed {len(need)} Hessians, {len(miss)} not cached -> queued {n}")
    try:
        H_th = hc.get(th, compute=False)
        mm = U.missing(hc, cubic_geoms(th, H_th))
        print(f"cubic at the level minimum: {len(mm)} of {2 * (3 * len(th) - 6)} not cached (not queued)")
    except KeyError:
        print("no cached Hessian at the level minimum")
    sys.exit(0)

# eval
T, nm = F.cartesian_cubic(lambda x: hc.get(x, compute=COMPUTE), x_T, H_T, m_par)
print(f"T at x_T: {nm['dH'].shape[0]} modes, permutation-asymmetry ratio {nm['noise_ratio']:.3g}")
T_min = None
try:
    H_th = hc.get(th, compute=COMPUTE)
    T_min, nm_min = F.cartesian_cubic(lambda x: hc.get(x, compute=COMPUTE), th, H_th, m_par)
    print(f"T at the minimum: asymmetry ratio {nm_min['noise_ratio']:.3g}")
except KeyError:
    print("T at the minimum: not cached, skipped")
obs = None
out = {"x_T": x_T.tolist(), "keys": KEYS, "h": H_STEP, "rows": []}
print(f"keys {KEYS} (kHz/A; ratio = method / brute)")
for gname, g in G.items():
    Hg = hc.get(g, compute=COMPUTE)
    c0 = pred(Hg, g)
    print(f"== {gname}: C = {np.round(c0, 4).tolist()} kHz")
    for dname, u in directions(g).items():
        du = H_STEP * u.reshape(g.shape)
        gp, gm = g + du, g - du
        brute = (pred(hc.get(gp, compute=COMPUTE), gp) - pred(hc.get(gm, compute=COMPUTE), gm)) / (2 * H_STEP)
        held = (pred(Hg, gp) - pred(Hg, gm)) / (2 * H_STEP)
        full = (pred(F.hessian_at(Hg, g, gp, T, x_T), gp) - pred(F.hessian_at(Hg, g, gm, T, x_T), gm)) / (2 * H_STEP)
        row = {"geom": gname, "dir": dname, "brute": brute.tolist(), "held": held.tolist(), "full": full.tolist()}
        if T_min is not None:
            fmin = (pred(F.hessian_at(Hg, g, gp, T_min, th), gp) - pred(F.hessian_at(Hg, g, gm, T_min, th), gm)) / (2 * H_STEP)
            row["full_min"] = fmin.tolist()
        out["rows"].append(row)
        print(f"  {dname:14s} brute {np.array2string(brute, precision=3, suppress_small=True)}")
        print(f"  {'':14s} held  {np.array2string(held, precision=3, suppress_small=True)}"
              f"  ratio {np.array2string(held / brute, precision=2)}")
        print(f"  {'':14s} full  {np.array2string(full, precision=3, suppress_small=True)}"
              f"  ratio {np.array2string(full / brute, precision=3)}")
        if T_min is not None:
            print(f"  {'':14s} fmin  {np.array2string(np.array(row['full_min']), precision=3, suppress_small=True)}"
                  f"  ratio {np.array2string(np.array(row['full_min']) / brute, precision=3)}")
C.dump(C.W / "out" / f"check_{molkey}.json", out)
np.save(C.W / "out" / f"T_{molkey}.npy", T)
np.save(C.W / "out" / f"xT_{molkey}.npy", x_T)
print("hessians", U.STATS)
