"""T-142 (N40 b): does the Cartesian structural prior's straight-angle row (Wilson B arbitrary at 180 deg)
move spectral-only answers? Spectral-only Cartesian fits, internal prior on (targets = start's own values,
library widths), B0 data without corrections (variants compared on equal footing).
  V1  symmetry None, prior as is
  V2  symmetry None, prior without angle rows whose target exceeds 175 deg
  V3  symmetry auto, prior as is (the default path)
Starts: theory minimum and two jittered copies (0.02 A, seeded). Measure only.
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/home/user/Quantize")
sys.path[:0] = [str(REPO / ".github"), str(REPO)]
sys.argv = [sys.argv[0], "method=hf", "basis=6-31g"]
import dev.pyscf_backend  # noqa: E402,F401
import scripts.accuracy_upgrades_benchmark as AUB  # noqa: E402
from backend.quantize import MolecularOptimizer  # noqa: E402
import backend.internal.internal_prior as IP  # noqa: E402
from dev.validation_references import VALIDATION_SET  # noqa: E402

TH = json.loads((REPO / "output" / "theory_geometries_hf_6-31g.json").read_text())
POOL = {m.key: m for m in list(AUB.scored_molecules()) + list(VALIDATION_SET)}
_orig_init = IP.InternalPriorEngine.__init__
DROP = {"on": False}


def init(self, *a, **k):
    _orig_init(self, *a, **k)
    if DROP["on"]:
        keep = [i for i, (lbl, t) in enumerate(zip(self.labels, self.prior_targets))
                if not (lbl.split()[0].lower() == "angle" and t > 175.0)]
        self.dropped = [self.labels[i] for i in range(len(self.labels)) if i not in keep]
        self.labels = [self.labels[i] for i in keep]
        self.B0 = self.B0[keep]
        self.prior_targets = self.prior_targets[keep]
        self.prior_sigmas = self.prior_sigmas[keep]
        self._row_unit = self._row_unit[keep]
        self._is_dihedral = self._is_dihedral[keep]


IP.InternalPriorEngine.__init__ = init


def angles_over(x, elems, thr=170.0):
    from backend.internal.internal_prior import wilson_B, _internal_values
    _, labels = wilson_B(x, elems)
    vals = _internal_values(x, labels)
    return {l: round(float(v), 4) for l, v in zip(labels, vals) if l.startswith("angle") and v > thr}


def fit(mol, x0, sym, drop):
    DROP["on"] = drop
    isos = AUB.build_isotopologues(mol, None)
    with contextlib.redirect_stdout(io.StringIO()):
        opt = MolecularOptimizer(elems=list(mol.elems), coords=np.asarray(x0, float), isotopologues=isos,
                                 quantum_backend=None, spectral_only=True, use_autoconfig=False, max_iter=60,
                                 coordinate_mode="cartesian", use_internal_priors=True, prior_weight=1.0,
                                 symmetry=sym)
        x = opt.run()
    DROP["on"] = False
    dropped = getattr(opt.internal_prior, "dropped", [])
    return np.asarray(x, float), opt, dropped


out = {}
for key in sys.argv[1:] if len(sys.argv) > 1 else ["fluoroacetylene", "isocyanic_acid", "ketene"]:
    pass
keys = ["fluoroacetylene", "isocyanic_acid", "ketene"]
rng = np.random.default_rng(7)
for key in keys:
    mol = POOL[key]
    th = np.asarray(TH[key]["coords"] if isinstance(TH[key], dict) else TH[key], float)
    starts = [th] + [th + rng.normal(0.0, 0.02, th.shape) for _ in range(2)]
    print(f"\n=== {key}: start angles > 170 deg {angles_over(th, mol.elems)}")
    for si, x0 in enumerate(starts):
        res = {}
        for name, sym, drop in (("V1", None, False), ("V2", None, True), ("V3", "auto", False)):
            x, opt, dropped = fit(mol, x0, sym, drop)
            ic = mol.internal_coordinates(x)
            ref = mol.internal_coordinates(np.asarray(mol.geometry, float))
            berr = {b: round(1e3 * (ic[b] - ref[b]), 3) for b in mol.bonds}
            res[name] = (x, berr, opt)
            print(f"  start {si} {name}: term {opt.termination.get('reason')} {opt.termination.get('iterations')}; "
                  f"bond err mA {berr}; angles>170 {angles_over(x, mol.elems)}; dropped {dropped}")
        d12 = float(np.max([abs(res['V1'][1][b] - res['V2'][1][b]) for b in mol.bonds]))
        print(f"  start {si}: max |bond V1 - V2| {d12:.4f} mA")
        out[f"{key}_{si}"] = {n: {"bond_err_ma": v[1]} for n, v in res.items()}
(Path(__file__).resolve().parent / "lin142.json").write_text(json.dumps(out, indent=1))
