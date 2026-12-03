"""(T-124) Where does the automatic step break? Molecules outside the 35, geometries built by
hand from standard bond lengths (connectivity only needs them roughly right).

EXPECTED orders were written with this file, BEFORE it was first run, by chemistry in the
fixed table's convention (Kekule where unique; Pauling mean where several structures):
  benzene C-C 1.5; naphthalene ring C-C 1.5 after rounding (Pauling 4/3, 5/3);
  toluene ring 1.5, C-CH3 1; furan / pyrrole C2=C3 2, C3-C4 1, X-C2 1; 1,3-butadiene 2, 1, 2;
  p-benzoquinone C=O 2, C=C 2, C-C(=O) 1; acetonitrile C#N 3, C-C 1; CO2 2; CO 3 (charges);
  N2O: N-N 2.5, N-O 1.5 (N#N+-O- and N-=N+=O); nitromethane N-O 1.5, C-N 1;
  DMSO S=O 2 (S 4), S-C 1; SO3 S-O 2 (S 6).
"""
import sys
from pathlib import Path

import numpy as np

T = Path(__file__).resolve().parent
sys.path.insert(0, str(T))
import auto_order as AO  # noqa: E402

CH, CC_AR = 1.08, 1.39


def ring(n, R, start_angle=90.0):
    rad = R / (2 * np.sin(np.pi / n))
    a = np.radians(start_angle + 360.0 * np.arange(n) / n)
    return np.c_[rad * np.cos(a), rad * np.sin(a), np.zeros(n)]


def radial_h(x, idx, centre, d=CH):
    out = []
    for i in idx:
        u = x[i] - centre
        out.append(x[i] + d * u / np.linalg.norm(u))
    return np.array(out)


def methyl(c, away):
    """Three H on carbon c, tetrahedral, opposite to unit vector 'away' (toward the neighbour)."""
    u = -away / np.linalg.norm(away)
    p = np.cross(u, [0.0, 0.0, 1.0])
    if np.linalg.norm(p) < 1e-6:
        p = np.cross(u, [0.0, 1.0, 0.0])
    p /= np.linalg.norm(p)
    q = np.cross(u, p)
    hs = []
    for k in range(3):
        a = 2 * np.pi * k / 3
        v = np.cos(np.radians(70.5)) * u + np.sin(np.radians(70.5)) * (np.cos(a) * p + np.sin(a) * q)
        hs.append(c + 1.09 * v)
    return np.array(hs)


class M:
    def __init__(self, key, elems, xyz, bonds, expect):
        self.key, self.elems, self.geometry, self.bonds, self.expect = key, elems, np.asarray(xyz, float), bonds, expect


def build():
    ms = []
    x = ring(6, CC_AR)
    ms.append(M("benzene", ["C"] * 6 + ["H"] * 6, np.r_[x, radial_h(x, range(6), 0 * x[0])],
                {"C-C": [(i, (i + 1) % 6) for i in range(6)]}, {"C-C": 1.5}))
    # naphthalene: shared edge on the y axis
    R = CC_AR
    c = np.array([[0, R / 2, 0], [0, -R / 2, 0],
                  [R * np.sqrt(3) / 2, R, 0], [R * np.sqrt(3), R / 2, 0], [R * np.sqrt(3), -R / 2, 0], [R * np.sqrt(3) / 2, -R, 0],
                  [-R * np.sqrt(3) / 2, R, 0], [-R * np.sqrt(3), R / 2, 0], [-R * np.sqrt(3), -R / 2, 0], [-R * np.sqrt(3) / 2, -R, 0]])
    cen_r, cen_l = np.array([R * np.sqrt(3) / 2, 0, 0]), np.array([-R * np.sqrt(3) / 2, 0, 0])
    hs = np.r_[radial_h(c, [2, 3, 4, 5], cen_r), radial_h(c, [6, 7, 8, 9], cen_l)]
    ms.append(M("naphthalene", ["C"] * 10 + ["H"] * 8, np.r_[c, hs],
                {"C1-C2": [(2, 3), (5, 4), (6, 7), (9, 8)], "C2-C3": [(3, 4), (7, 8)], "C1-C9": [(0, 2), (1, 5), (0, 6), (1, 9)],
                 "C9-C10": [(0, 1)]}, {"C1-C2": 1.5, "C2-C3": 1.5, "C1-C9": 1.5, "C9-C10": 1.5}))
    x = ring(6, CC_AR)
    cm = x[0] + 1.51 * x[0] / np.linalg.norm(x[0])
    ms.append(M("toluene", ["C"] * 7 + ["H"] * 8, np.r_[x, [cm], radial_h(x, range(1, 6), 0 * x[0]), methyl(cm, x[0] - cm)],
                {"C-C ring": [(i, (i + 1) % 6) for i in range(6)], "C-CH3": [(0, 6)]}, {"C-C ring": 1.5, "C-CH3": 1}))
    for key, het in (("furan", "O"), ("pyrrole", "N")):
        x = ring(5, 1.40)       # atom 0 = heteroatom
        nh = 4 if het == "O" else 5
        hs = radial_h(x, range(1, 5), x.mean(axis=0))
        if het == "N":
            hs = np.r_[hs, radial_h(x, [0], x.mean(axis=0), 1.01)]
        ms.append(M(key, [het, "C", "C", "C", "C"] + ["H"] * nh, np.r_[x, hs],
                    {"X-C2": [(0, 1), (0, 4)], "C2=C3": [(1, 2), (4, 3)], "C3-C4": [(2, 3)]},
                    {"X-C2": 1, "C2=C3": 2, "C3-C4": 1}))
    # s-trans butadiene, 120 degree chain
    p = [np.zeros(3)]
    dirs = [np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0]) for a in (30, -30, 30)]
    for d, L in zip(dirs, (1.34, 1.46, 1.34)):
        p.append(p[-1] + L * d)
    p = np.array(p)
    hs = [p[0] + CH * np.array([-1, 0, 0]), p[0] + CH * np.array([np.cos(np.radians(-120)), np.sin(np.radians(-120)), 0]),
          p[1] + CH * np.array([0, 1, 0]), p[2] + CH * np.array([0, -1, 0]),
          p[3] + CH * np.array([1, 0, 0]), p[3] + CH * np.array([np.cos(np.radians(60)), np.sin(np.radians(60)), 0])]
    ms.append(M("butadiene", ["C"] * 4 + ["H"] * 6, np.r_[p, hs], {"C1=C2": [(0, 1), (2, 3)], "C2-C3": [(1, 2)]},
                {"C1=C2": 2, "C2-C3": 1}))
    x = ring(6, 1.42)
    o = radial_h(x, [0, 3], 0 * x[0], 1.22)
    ms.append(M("benzoquinone", ["C"] * 6 + ["O"] * 2 + ["H"] * 4, np.r_[x, o, radial_h(x, [1, 2, 4, 5], 0 * x[0])],
                {"C=O": [(0, 6), (3, 7)], "C=C": [(1, 2), (4, 5)], "C-C": [(0, 1), (2, 3), (3, 4), (5, 0)]},
                {"C=O": 2, "C=C": 2, "C-C": 1}))
    c1, c2, n = np.zeros(3), np.array([1.46, 0, 0]), np.array([1.46 + 1.157, 0, 0])
    ms.append(M("acetonitrile", ["C", "C", "N", "H", "H", "H"], np.r_[[c1, c2, n], methyl(c1, c2 - c1)],
                {"C#N": [(1, 2)], "C-C": [(0, 1)]}, {"C#N": 3, "C-C": 1}))
    ms.append(M("carbon_dioxide", ["O", "C", "O"], [[-1.16, 0, 0], [0, 0, 0], [1.16, 0, 0]], {"C=O": [(0, 1), (1, 2)]}, {"C=O": 2}))
    ms.append(M("carbon_monoxide", ["C", "O"], [[0, 0, 0], [1.128, 0, 0]], {"C-O": [(0, 1)]}, {"C-O": 3}))
    ms.append(M("nitrous_oxide", ["N", "N", "O"], [[0, 0, 0], [1.128, 0, 0], [1.128 + 1.184, 0, 0]],
                {"N-N": [(0, 1)], "N-O": [(1, 2)]}, {"N-N": 2.5, "N-O": 1.5}))
    cn, nn = np.zeros(3), np.array([1.49, 0, 0])
    oo = [nn + 1.22 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0]) for a in (62.5, -62.5)]
    ms.append(M("nitromethane", ["C", "N", "O", "O", "H", "H", "H"], np.r_[[cn, nn], oo, methyl(cn, nn - cn)],
                {"C-N": [(0, 1)], "N-O": [(1, 2), (1, 3)]}, {"C-N": 1, "N-O": 1.5}))
    s, o = np.zeros(3), np.array([0, 0, 1.485])
    cs = [1.80 * np.array([np.sin(np.radians(106)) * np.cos(np.radians(a)), np.sin(np.radians(106)) * np.sin(np.radians(a)),
                           np.cos(np.radians(106))]) for a in (48, -48)]
    ms.append(M("dmso", ["S", "O", "C", "C"] + ["H"] * 6, np.r_[[s, o], cs, methyl(cs[0], s - cs[0]), methyl(cs[1], s - cs[1])],
                {"S=O": [(0, 1)], "S-C": [(0, 2), (0, 3)]}, {"S=O": 2, "S-C": 1}))
    so = [1.42 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0]) for a in (90, 210, 330)]
    ms.append(M("sulfur_trioxide", ["S", "O", "O", "O"], np.r_[[np.zeros(3)], so], {"S-O": [(0, 1), (0, 2), (0, 3)]}, {"S-O": 2}))
    return ms


if __name__ == "__main__":
    bad = 0
    for m in build():
        r = AO.named_orders(m, m.geometry)
        got = {n: (o["rounded"], round(o["raw"], 3)) for n, o in r["orders"].items()}
        mism = {n: (m.expect[n], got.get(n)) for n in m.bonds if got.get(n, (None,))[0] != m.expect[n]}
        bad += bool(mism) or bool(r["missing_pairs"])
        print(f"  {m.key:<16} level {r['level']} structures {r['n_structures']:>3} | "
              + "; ".join(f"{n} {g[0]} (raw {g[1]})" for n, g in got.items())
              + (f"  <-- MISMATCH expect/got {mism}" if mism else "") + (f"  missing {r['missing_pairs']}" if r["missing_pairs"] else ""))
    print("molecules with a mismatch:", bad)
