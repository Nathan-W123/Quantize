"""T-210 (measurement, no engine change): how often the current cloud check flags heavy-tailed clouds whose
widths are right (the mixture's true sd equals the analytic width)."""
import sys, json
import numpy as np
_ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / ".github")); sys.path.insert(0, str(_ROOT))
from backend.uncertainty_v2.bootstrap import BootstrapEngine as BE

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
rng = np.random.default_rng(20261227)
out = []
for p, w in ((0.0, 1.0), (0.03, 5.0), (0.05, 5.0), (0.03, 7.0), (0.05, 7.0)):
    true_sd = float(np.sqrt((1 - p) + p * w * w))
    for n in (20, 50, 100, 200):
        for m in (1, 9):
            names = [f"c{i}" for i in range(m)]
            coord_flags = narrow = any_flag = 0
            for _ in range(REPS):
                tail = rng.random((n, m)) < p
                q = rng.standard_normal((n, m)) * np.where(tail, w, 1.0)
                sd = q.std(axis=0, ddof=1)
                chk = BE._cloud_check(names, sd, [true_sd] * m, [true_sd] * m, q)
                d = chk["departs"]
                coord_flags += len(d); any_flag += bool(d)
                r = dict(zip(names, chk["ratio"]))
                narrow += sum(1 for nm in d if r[nm] < 1.0)
            out.append({"p": p, "w": w, "n": n, "m": m,
                        "coord_rate": coord_flags / (REPS * m),
                        "cloud_rate": any_flag / REPS,
                        "narrow_share": (narrow / coord_flags) if coord_flags else None})
            print(json.dumps(out[-1]), flush=True)
json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else "/dev/null", "w"), indent=1)
