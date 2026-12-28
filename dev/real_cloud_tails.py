"""Tails of real bootstrap clouds, and how often the cloud check flags them.

T-210 (dev/heavy_tail_cloud_check.py) showed on simulated clouds that the
cloud check (BootstrapEngine._cloud_check) flags heavy-tailed clouds -- 3-5%
of refits in a tail 5-7x wider -- on 6-35% of coordinates, almost all as
"narrower" than the analytic width. No saved real run then had 20 refits.
This reads real clouds: per coordinate the cloud/analytic ratio, the sample
kurtosis, the share of refits beyond 3 sd (Gaussian 0.27%), sd over the
MAD-based sd (Gaussian 1), and the check's flag rate on random 20- and
40-refit subsets of the cloud (20 is `quantize uncertainty`'s default).

Usage:
    python dev/real_cloud_tails.py --make-configs DIR      # water and FCHO, pyscf HF/cc-pVDZ
    quantize uncertainty DIR/water_hf.yaml --mode bootstrap --samples 200 --workers 4 [--bootstrap-strategy rto]
    python dev/real_cloud_tails.py <run>/bootstrap_v2/bootstrap_summary.json

Measured 2026-12-28 (T-217), 200 usable refits each, HF/cc-pVDZ:

    cloud                      kurtosis   beyond 3 sd   20-refit subsets flagged
    water C2v, error-model     2.9-3.3    0-0.5%        0.3% of clouds (all "narrower")
    water C2v, rto             2.7-3.2    0-0.5%        0.3%
    FCHO Cs, error-model       3.0-4.0    0-1.0%        1.1%
    FCHO Cs, rto               2.5-3.0    0%            0.7%

The check's own rate on Gaussian clouds at 20 refits was 0.3-1.4% (T-210);
its heavy-tail simulation 21-93% of nine-coordinate clouds. These real
clouds sit with the Gaussian ones. Limits: refits hold the base's quadratic
model of the quantum surface, so the cloud cannot carry tails from that
surface's anharmonicity; two small rigid molecules, one method.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT / ".github"), str(_ROOT)]


def make_configs(out_dir: Path) -> None:
    """Water (configs/example_water_semi_experimental.yaml) and formyl
    fluoride (dev.monofluoro_references, measurement widths), both moved to
    pyscf HF/cc-pVDZ."""
    import yaml
    from dev.monofluoro_references import FORMYL_FLUORIDE as M

    out_dir.mkdir(parents=True, exist_ok=True)
    water = yaml.safe_load((_ROOT / "configs" / "example_water_semi_experimental.yaml").read_text())
    water["name"] = "water_hf_boot"
    water["quantum"] = {"backend": "pyscf_hf", "method": "hf", "basis": "cc-pvdz"}
    water["output"] = {"root": str(out_dir / "runs"), "artifacts": True}
    (out_dir / "water_hf.yaml").write_text(yaml.safe_dump(water, sort_keys=False))

    fcho = yaml.safe_load((out_dir / "water_hf.yaml").read_text())
    fcho["name"] = "fcho_hf_boot"
    fcho["elements"] = list(M.elems)
    fcho["geometry"] = {"method": "coords",
                        "coords_angstrom": [[float(v) for v in r] for r in M.geometry]}
    fcho["symmetry"] = "Cs"
    isos = []
    for sp in M.species:
        idx = list(sp.component_indices)
        isos.append({"name": sp.label.replace(" ", "_"),
                     "masses": [float(m) for m in sp.masses(M.masses)],
                     "components": ["ABC"[k] for k in idx],
                     "obs_b0_mhz": [float(sp.abc_mhz[k]) for k in idx],
                     "alpha_mhz": [0.0] * len(idx),
                     "sigma_mhz": [float(sp.measurement_sigma(k)) for k in idx]})
    fcho["isotopologues"] = isos
    rc = fcho["rovibrational_corrections"]
    rc["electronic_correction"] = False
    for key in ("g_tensor", "bob_params", "sigma_elec_fraction"):
        rc.pop(key, None)
    (out_dir / "fcho_hf.yaml").write_text(yaml.safe_dump(fcho, sort_keys=False))


def _value(name: str, x: np.ndarray) -> float:
    """A coordinate named as the bootstrap names it (1-based atoms), in its
    analytic column's units: bonds in Angstrom, angles in degrees."""
    i = [int(k) - 1 for k in re.findall(r"\d+", name)]
    if name.startswith("bond"):
        return float(np.linalg.norm(x[i[0]] - x[i[1]]))
    if name.startswith("angle"):
        v1, v2 = x[i[0]] - x[i[1]], x[i[2]] - x[i[1]]
        return float(np.degrees(np.arccos(np.clip(
            v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2), -1.0, 1.0))))
    b0, b1, b2 = x[i[1]] - x[i[0]], x[i[2]] - x[i[1]], x[i[3]] - x[i[2]]
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    return float(np.degrees(np.arctan2(np.dot(np.cross(n1, n2), b1 / np.linalg.norm(b1)),
                                       np.dot(n1, n2))))


def report(summary_path: Path, subsets: int = 4000, seed: int = 20261228) -> None:
    from backend.uncertainty_v2.bootstrap import BootstrapEngine

    d = json.loads(summary_path.read_text())
    a = d["analytic"]
    names = a["names"]
    xs = [np.asarray(r["coords"], float) for r in d["sample_results"]
          if r.get("usable") and r.get("coords") is not None]
    q = np.array([[_value(nm, x) for nm in names] for x in xs])
    n = len(q)
    sd = q.std(axis=0, ddof=1)
    print(f"{summary_path}: {n} usable refits; the check's ratio "
          f"{np.round(a['check']['ratio'], 3).tolist()}, departs {a['check']['departs']}")
    for j, nm in enumerate(names):
        col = q[:, j]
        z = (col - col.mean()) / sd[j] if sd[j] > 0 else np.zeros_like(col)
        mad = 1.4826 * np.median(np.abs(col - np.median(col)))
        print(f"  {nm:16s} cloud/analytic {sd[j] / a['target_std'][j]:.3f}  "
              f"kurtosis {np.mean(z ** 4) * (n - 1) ** 2 / n ** 2:.2f}  "
              f"beyond 3 sd {np.mean(np.abs(z) > 3) * 100:.1f}%  "
              f"sd/(1.48 MAD) {sd[j] / mad if mad > 0 else float('nan'):.2f}")
    rng = np.random.default_rng(seed)
    for m in (20, 40):
        if m >= n:
            continue
        flagged, narrower, wider = 0, 0, 0
        for _ in range(subsets):
            sub = q[rng.choice(n, m, replace=False)]
            chk = BootstrapEngine._cloud_check(names, sub.std(axis=0, ddof=1),
                                               a["target_std"], a["posterior_std"], sub)
            flagged += bool(chk["departs"])
            for nm in chk["departs"]:
                if chk["ratio"][names.index(nm)] < 1.0:
                    narrower += 1
                else:
                    wider += 1
        print(f"  {m}-refit subsets ({subsets}): clouds flagged {flagged / subsets * 100:.1f}%; "
              f"coordinate flags narrower {narrower}, wider {wider}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--make-configs":
        make_configs(Path(sys.argv[2]))
    elif len(sys.argv) == 2:
        report(Path(sys.argv[1]))
    else:
        sys.exit(__doc__)
