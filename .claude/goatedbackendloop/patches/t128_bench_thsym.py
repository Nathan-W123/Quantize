"""(T-128) The benchmark offsets row with the fitter given the THEORY minimum symmetry (arm thsym). Measure only.

    python bench_ring.py <arm: head|flat> <level: hf|b3lyp> <key>

Runs scripts/accuracy_upgrades_benchmark.main() unchanged except: _ROOT -> a
scratch root per job (results file, lock and theory cache there; theory cache a
copy of the repository's), HESSIAN_CACHE_DIR -> the scratch copy of the
repository's Hessian cache (memoised real Hessians), code_vintage -> the
repository's HEAD + arm. Arm 'flat' replaces offset_corrected_geometry with
flatgeom.offset_corrected_geometry_flat (bonded dihedrals held). configs=offsets,
scored=validation. The repository is never written.
"""
import shutil
import subprocess
import sys
from pathlib import Path

T = Path(__file__).resolve().parent
S = T.parent
REPO = Path("/home/user/Quantize")
arm, level, key = sys.argv[1:4]
assert arm in ("head", "thsym") and level in ("hf", "b3lyp")
METHOD, BASIS, TAG = (("b3lyp", "6-31g(d)", "b3lyp_6-31gd") if level == "b3lyp" else ("hf", "6-31g", "hf_6-31g"))
root = T / "roots" / f"{arm}_{level}_{key}"
(root / "output").mkdir(parents=True, exist_ok=True)
tc = root / "output" / f"theory_geometries_{TAG}.json"
if not tc.exists():
    # T-128: t120/root holds the repository cache (identical on its 22 keys) plus pyridine and maleic
    # anhydride, which main() would otherwise optimise first.
    shutil.copy2(S / "t120" / "root" / "output" / f"theory_geometries_{TAG}.json", tc)
sys.path[:0] = [str(T), str(REPO / ".github"), str(REPO)]
sys.argv = [sys.argv[0], f"method={METHOD}", f"basis={BASIS}", "configs=offsets", "scored=validation", key]
import dev.pyscf_backend  # noqa: E402,F401
import scripts.accuracy_upgrades_benchmark as AUB  # noqa: E402
head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
AUB._ROOT = root
AUB.HESSIAN_CACHE_DIR = (S / "t114" / "t107" / level / "hcache").resolve()
AUB.code_vintage = lambda: f"{head}+t128-{arm}"
if arm == "thsym":
    # Same corrected geometry x_c as the prior's target; the fitter's symmetry is the theory
    # minimum's group (create_symmetry('auto', theory)), its start the projection of x_c onto
    # that group (PointGroupSymmetry.symmetrize), as quantize run takes symmetry from theory.
    import json as _j
    import numpy as _n
    from backend.symmetry import create_symmetry
    _THEORY = _j.loads(tc.read_text())
    _MO = AUB.MolecularOptimizer
    _SYMLOG = []

    class _ThSymMO(_MO):
        def __init__(self, *a, **k):
            elems = list(k["elems"])
            th = None
            for _key, _v in _THEORY.items():
                c = _n.asarray(_v["coords"], float)
                if c.shape == _n.asarray(k["coords"]).shape and _key == key:
                    th = c
            assert th is not None, "theory minimum of the scored molecule not found"
            sym = create_symmetry("auto", elems, th)
            x0 = _n.asarray(k["coords"], float)
            k["coords"] = sym.symmetrize(x0)
            k["symmetry"] = sym
            _SYMLOG.append({"group": sym.point_group, "start_shift_max_ang": float(_n.max(_n.abs(k["coords"] - x0)))})
            (root / "thsym_log.json").write_text(_j.dumps(_SYMLOG))
            super().__init__(*a, **k)

    AUB.MolecularOptimizer = _ThSymMO
import json as _json  # noqa: E402
import numpy as _np  # noqa: E402
_orig_hf = AUB.hybrid_fit
CAPTURE = []


def _hybrid_capture(mol, isos, prior_coords, *a, **k):
    x = _orig_hf(mol, isos, prior_coords, *a, **k)
    CAPTURE.append({"key": mol.key, "prior": _np.asarray(prior_coords, float).tolist(),
                    "coords": _np.asarray(x, float).tolist()})
    (root / "capture.json").write_text(_json.dumps(CAPTURE))
    return x


AUB.hybrid_fit = _hybrid_capture
AUB.main()
