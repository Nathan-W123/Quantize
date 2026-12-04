"""T-137 summary: per row, the best point (incl. t=0) of the hybrid's own log p (proxy) along the aligned lines to
ME's answer and to the data-only answer; flagged if some t > 0 gains > 0.01 in log p and the bond RMS vs the
reference changes by > 0.1 mA there (D-261)."""
import json
from pathlib import Path

T = Path(__file__).resolve().parent
flag = []
for f in sorted(T.glob("roots/n73_*/n73.json")):
    d = json.loads(f.read_text())
    name = f.parent.name[4:]
    cells = []
    for ln in ("to_ME", "to_data_only"):
        L = d["lines"].get(ln)
        if not L:
            cells.append(f"{ln}: missing")
            continue
        pts = L["pts"]
        p0 = [p for p in pts if p[0] == 0.0][0]
        best = max(pts, key=lambda p: p[1])
        db = best[2] - p0[2]
        hit = best[0] > 0 and best[1] > 0.01 and abs(db) > 0.1
        if hit:
            flag.append((name, ln, best))
        cells.append(f"{ln}: best t {best[0]:+.2f} dlogp {best[1]:+.4f} bond {p0[2]:.2f}->{best[2]:.2f}{'  <-- AFFECTED' if hit else ''}")
    term = d["term"].get("HY_base", {})
    print(f"{name:34s} {term.get('reason')} {term.get('iterations')} | " + " | ".join(cells))
print("affected:", flag if flag else "none")
