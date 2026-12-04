"""T-140 summary: quantize run (defaults, 3 starts, refresh) base vs basepol (item 24 polish) on the thirteen held out."""
import json
from pathlib import Path

T = Path(__file__).resolve().parent / "h_P"
KEYS = ["formaldehyde", "thioformaldehyde", "ketene", "sulfur_dioxide", "formic_acid", "aziridine", "acrolein",
        "maleic_anhydride", "benzene", "pyridine", "pyrimidine", "thiophene", "thiazole"]
out = {}
for L in ("hf", "b3lyp"):
    print(f"\n=== {L}: bond RMS mA (angle deg) [max|err|/sd] base -> basepol | polish gains (per start) | run s")
    rows = []
    for k in KEYS:
        f0, f1 = T / L / "out" / f"base_{k}.json", T / L / "out" / f"basepol_{k}.json"
        if not (f0.exists() and f1.exists()):
            print(f"  {k:18s} pending")
            continue
        a, b = json.loads(f0.read_text()), json.loads(f1.read_text())
        pl = T / L / "logs" / f"polish_{k}.jsonl"
        gains = [round(json.loads(x).get("dlogp", float("nan")), 4) for x in pl.read_text().splitlines()] if pl.exists() else []
        sa, sb = a["score"], b["score"]
        za, zb = a["z_ref"]["max_abs_z"], b["z_ref"]["max_abs_z"]
        rows.append((k, sa["bond_rms_ma"], sb["bond_rms_ma"], sa["angle_rms_deg"], sb["angle_rms_deg"], za, zb))
        print(f"  {k:18s} {sa['bond_rms_ma']:6.3f} ({sa['angle_rms_deg']:.3f}) [{za:.2f}] -> {sb['bond_rms_ma']:6.3f} ({sb['angle_rms_deg']:.3f}) [{zb:.2f}]"
              f"  {sb['bond_rms_ma'] - sa['bond_rms_ma']:+.3f} | {gains} | {a.get('run_s', 0):.0f} / {b.get('run_s', 0):.0f}")
    if rows:
        n = len(rows)
        print(f"  mean ({n}) bond {sum(r[1] for r in rows) / n:.3f} -> {sum(r[2] for r in rows) / n:.3f}; angle "
              f"{sum(r[3] for r in rows) / n:.3f} -> {sum(r[4] for r in rows) / n:.3f}; better {sum(r[2] < r[1] - 1e-3 for r in rows)}, "
              f"worse {sum(r[2] > r[1] + 1e-3 for r in rows)}; |z|>2 {sum((r[5] or 0) > 2 for r in rows)} -> {sum((r[6] or 0) > 2 for r in rows)}")
    out[L] = rows
(T.parent / "summary140.json").write_text(json.dumps(out, indent=1))
