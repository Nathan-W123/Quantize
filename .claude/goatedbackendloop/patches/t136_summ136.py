"""T-136 summary: calibration base rows at HEAD (t136/roots) vs the committed (stale) rows; for the
molecules with an r_e, per-bond / per-angle errors of ME and the hybrid from the captured answers."""
import json
import sys
from pathlib import Path

import numpy as np

T = Path(__file__).resolve().parent
REPO = Path("/home/user/Quantize")
sys.path[:0] = [str(REPO / ".github"), str(REPO)]
sys.argv = [sys.argv[0], "method=hf", "basis=6-31g"]
import scripts.accuracy_upgrades_benchmark as AUB  # noqa: E402
from scripts.mixed_estimation_baseline import rms_angle_error, rms_bond_error  # noqa: E402

MOLS = {m.key: m for m in AUB.scored_molecules()}
out = {}
for level, tag in (("hf", "hf_6-31g"), ("b3lyp", "b3lyp_6-31gd")):
    old = json.loads((REPO / "output" / f"accuracy_upgrades_{tag}.json").read_text())
    print(f"\n=== {level}: bond RMS mA vs primary reference (theory / ME / hybrid) | committed ME/hyb | vs r_e ME / hyb | rescale")
    out[level] = {}
    wins = {"primary": 0, "re": 0, "n": 0, "nre": 0}
    for key, mol in MOLS.items():
        f = T / "roots" / f"{level}_{key}" / "output" / f"accuracy_upgrades_{tag}.json"
        if not f.exists():
            print(f"  {key:20s} pending")
            continue
        b = json.loads(f.read_text())[key]["base"]
        o = old.get(key, {}).get("base", {})
        re = (f" | r_e {b['me_rms_ma_vs_re']:6.2f} / {b['hybrid_rms_ma_vs_re']:6.2f}" if "hybrid_rms_ma_vs_re" in b else " |")
        rs = ",".join(f"{c.get('outcome')}{'' if c.get('factor') is None else ' x%.2f' % c['factor']}(chi2nu {c['chi2_nu']:.3g})"
                      for c in b.get("chi2_rescale_checks", []))
        print(f"  {key:20s} {b['theory_rms_ma']:6.2f} / {b['me_rms_ma']:6.2f} / {b['hybrid_rms_ma']:6.2f} | "
              f"{o.get('me_rms_ma', float('nan')):6.2f} / {o.get('hybrid_rms_ma', float('nan')):6.2f}{re} | {b['reference_type']} | {rs}")
        wins["n"] += 1
        wins["primary"] += b["me_rms_ma"] < b["hybrid_rms_ma"]
        row = {"theory": b["theory_rms_ma"], "me": b["me_rms_ma"], "hybrid": b["hybrid_rms_ma"],
               "ref_type": b["reference_type"], "rescale": b.get("chi2_rescale_checks")}
        if "hybrid_rms_ma_vs_re" in b:
            wins["nre"] += 1
            wins["re"] += b["me_rms_ma_vs_re"] < b["hybrid_rms_ma_vs_re"]
            row.update(me_re=b["me_rms_ma_vs_re"], hybrid_re=b["hybrid_rms_ma_vs_re"])
            cap = json.loads((T / "roots" / f"{level}_{key}" / "capture.json").read_text())
            re_g = np.asarray(mol.equilibrium_geometry, float)
            for leg in ("me", "hybrid"):
                x = np.asarray([c for c in cap if c["leg"] == leg][-1]["coords"], float)
                _, be = rms_bond_error(mol, x, re_g)
                _, ae = rms_angle_error(mol, x, re_g)
                row[f"{leg}_bonds"] = dict(zip(mol.bonds, [round(v, 3) for v in be]))
                row[f"{leg}_angles"] = dict(zip(mol.angles or {}, [round(v, 4) for v in ae]))
                print(f"      {leg:6s} bonds mA {row[f'{leg}_bonds']}  angles deg {row[f'{leg}_angles']}")
        out[level][key] = row
    print(f"  ME better: {wins['primary']}/{wins['n']} vs primary reference; {wins['re']}/{wins['nre']} vs r_e")
(T / "summary136.json").write_text(json.dumps(out, indent=1, default=str))
