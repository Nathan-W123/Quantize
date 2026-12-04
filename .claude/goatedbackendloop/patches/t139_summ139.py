"""T-139 summary: per row, the polish gain (log p), bond shift, and bond RMS vs the reference before / after.
Affected (D-261's line): gain > 0.01 and bond shift > 0.1 mA RMS. Calibration and held out reported apart."""
import json
from pathlib import Path

T = Path(__file__).resolve().parent
HELD = {"formaldehyde", "thioformaldehyde", "ketene", "sulfur_dioxide", "formic_acid", "aziridine", "acrolein",
        "benzene", "maleic_anhydride", "pyrimidine", "pyridine", "thiophene", "thiazole"}
groups = {"calibration": [], "held_out": []}
for f in sorted(T.glob("roots/pol_*/pol.json")):
    d = json.loads(f.read_text())
    name = f.parent.name[4:]
    level, key = name.split("_", 1)
    p, r = d["polish"], d["res"]
    b0, b1 = r["HY"]["bond_rms"], r["HY_polished"]["bond_rms"]
    a0, a1 = r["HY"]["angle_rms"], r["HY_polished"]["angle_rms"]
    hit = p["dlogp"] > 0.01 and p["bond_shift_rms_ma"] > 0.1
    g = "held_out" if key in HELD else "calibration"
    groups[g].append((name, p["dlogp"], p["bond_shift_rms_ma"], b0, b1, a0, a1, hit))
for g, rows in groups.items():
    print(f"\n=== {g} ({len(rows)} rows): gain log p | bond shift RMS mA | bond RMS vs reference before -> after | angle deg")
    for name, dl, sh, b0, b1, a0, a1, hit in rows:
        print(f"  {name:28s} {dl:+9.5f} | {sh:6.3f} | {b0:7.3f} -> {b1:7.3f} ({b1 - b0:+.3f}) | {a0:.3f} -> {a1:.3f}{'  <-- affected' if hit else ''}")
    if rows:
        n = len(rows)
        print(f"  mean bond RMS {sum(r[3] for r in rows) / n:.3f} -> {sum(r[4] for r in rows) / n:.3f}; affected {sum(r[7] for r in rows)}/{n}; "
              f"better {sum(r[4] < r[3] - 1e-3 for r in rows)}, worse {sum(r[4] > r[3] + 1e-3 for r in rows)}")
(T / "summary139.json").write_text(json.dumps(groups, indent=1))
