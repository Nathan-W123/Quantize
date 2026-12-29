"""The expensive rung of the paper's accuracy-against-cost comparison (T-238, D-484).

The CCSD(T)(fc)/cc-pVTZ minimum of one small molecule, timed on this machine
and scored against its reference equilibrium structure. That is the level a
theory-alone structure needs to approach r_e^SE accuracy. The search is the
engine's own reference-minimum BFGS (backend.spectral.bond_offset_tilt.
reference_minimum, the one bond_targets: mp2 uses), seeded with the
B3LYP/6-31G(d) Hessian at the B3LYP/6-31G(d) minimum. Gradients are PySCF's
analytic RCCSD(T) gradients, frozen core. Nothing is cached.

    python -I scripts/paper_cost_ladder.py <molecule> <out_dir> [basis, default cc-pvtz]

The result records the commit, versions, threads, wall and CPU seconds
(including the B3LYP start, reported separately), gradient calls, the AO count,
and the bond and angle RMS against the reference.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_benchmark as pb  # noqa: E402


class CCSDTGradients:
    """run_gradient(coords_ang) -> GradientResult at RCCSD(T)(fc)/cc-pVTZ."""

    def __init__(self, elems, basis="cc-pvtz", cc_max_cycle=50):
        self.elems, self.basis, self.nao, self.calls = list(elems), basis, None, 0
        self.cc_max_cycle = int(cc_max_cycle)
        self.last_e_t, self.last_frozen = None, None

    def run_gradient(self, coords_ang):
        from pyscf import cc, gto, scf
        from pyscf.grad import ccsd_t as ccsd_t_grad
        from backend.base_backend import GradientResult
        x = np.asarray(coords_ang, dtype=float).reshape(-1, 3)
        mol = gto.M(atom=[(e, tuple(r)) for e, r in zip(self.elems, x)], basis=self.basis, unit="Angstrom",
                    verbose=0)
        self.nao = int(mol.nao)
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-11
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"RHF did not converge at call {self.calls + 1}")
        mycc = cc.CCSD(mf, frozen=frozen_core_orbitals(self.elems))
        mycc.conv_tol = 1e-9
        mycc.max_cycle = self.cc_max_cycle
        mycc.kernel()
        if not mycc.converged:
            raise RuntimeError(f"CCSD did not converge at call {self.calls + 1}")
        e_t = mycc.ccsd_t()
        self.last_e_t, self.last_frozen = float(e_t), mycc.frozen
        g = ccsd_t_grad.Gradients(mycc).kernel()
        self.calls += 1
        return GradientResult(energy=float(mycc.e_tot + e_t), gradient_bohr=np.asarray(g, dtype=float).ravel())


def frozen_core_orbitals(elems) -> int:
    """Doubly occupied core orbitals frozen: 1s for Li-Ne, 1s2s2p for Na-Ar
    (as PySCF's chemcore). Beyond Ar the core is not this simple: refused."""
    from pyscf.data.elements import charge
    n = 0
    for e in elems:
        z = int(charge(e))
        if z > 18:
            raise ValueError(f"no frozen-core rule here for {e} (Z = {z} > 18)")
        n += 0 if z <= 2 else (1 if z <= 10 else 5)
    return n


def run(key: str, out_dir: Path, cc_basis: str = "cc-pvtz") -> dict:
    method, basis, aub = pb._setup("b3lyp")
    mol = pb.molecule_pool(aub)[key]
    out = {"key": key, "rung": f"ccsdt_{cc_basis}", "cc_basis": cc_basis, "provenance": pb.provenance()}
    w0, c0 = time.time(), pb._cpu_seconds()
    th = pb.theory_minimum(aub, mol, method, basis)
    from backend.registry import get_backend
    be = get_backend("pyscf_hf")(elems=list(mol.elems), method=method, basis=basis)
    with contextlib.redirect_stdout(io.StringIO()):
        h0 = np.asarray(be.run_hessian(th).hessian_bohr, dtype=float)
    out["start_seconds"] = {"wall": time.time() - w0, "cpu": pb._cpu_seconds() - c0}
    import backend.spectral.bond_offset_tilt as bot
    from backend.symmetry import create_symmetry
    # As bond_offset_tilt does for the MP2 search: steps keep the minimum's
    # point group, from the symmetrised minimum in the group's own frame.
    proj, pg = None, "C1"
    try:
        s = create_symmetry("auto", list(mol.elems), th)
    except (ValueError, KeyError, np.linalg.LinAlgError):
        s = None
    if s is not None and s.point_group != "C1":
        pg, proj = s.point_group, np.asarray(s.projection, dtype=float)
        th, h0 = bot._symmetrised_minimum(s, th, h0)
    w1, c1 = time.time(), pb._cpu_seconds()
    grad = CCSDTGradients(mol.elems, basis=cc_basis)
    r = bot.reference_minimum(grad, th, h0, sym_projection=proj)
    out["search_seconds"] = {"wall": time.time() - w1, "cpu": pb._cpu_seconds() - c1}
    x = np.asarray(r["coords_ang"], dtype=float)
    out["ccsdt"] = dict(pb.score_coords(mol, x), coords=x.tolist(), converged=bool(r["converged"]),
                        gradient_calls=int(r["gradient_calls"]), max_gradient_ha_per_ang=float(r["max_gradient_ha_per_ang"]),
                        nao=grad.nao, point_group=pg)
    out["total_seconds"] = {"wall": time.time() - w0, "cpu": pb._cpu_seconds() - c0}
    out["provenance_end"] = {"commit": pb._git("rev-parse", "HEAD"), "dirty": pb.provenance()["dirty"]}
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / (f"ccsdt_{key}.json" if cc_basis == "cc-pvtz" else f"ccsdt_{cc_basis}_{key}.json")
    tmp = p.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(out, indent=1, default=str))
    os.replace(tmp, p)
    return out


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    _key, _out = sys.argv[1], Path(sys.argv[2])
    res = run(_key, _out, *(sys.argv[3:]))
    c = res["ccsdt"]
    print(f"RESULT ccsdt {res['key']}: bond {c['bond_rms_ma']:.3f} mA, {c['gradient_calls']} gradients, "
          f"converged {c['converged']}, {res['total_seconds']['wall']:.0f} s wall, {res['total_seconds']['cpu']:.0f} s cpu")
