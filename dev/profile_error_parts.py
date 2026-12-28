"""T-213 (measurement): profile the analytic water fixture in-process (one worker)
and report the time in the weighting's error parts. Usage: profile_error_parts.py <out_dir>"""
import sys, copy, contextlib, io, cProfile, pstats
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / ".github"), str(ROOT)]
import dev.analytic_water_backend  # noqa
import runner.run_generic as rg
from runner.usability import prepare_run_directory, validate_config
cfgp = ROOT / "dev/configs/water_analytic_endtoend.yaml"
cfg = yaml.safe_load(cfgp.read_text())
if len(sys.argv) > 2: exec(sys.argv[2])
real_ms = rg.run_multistart
rg.run_multistart = lambda *a, **k: real_ms(*a, **{**k, "max_workers": 1})
cfg["output"] = {"root": sys.argv[1], "artifacts": False}
validate_config(cfg); prepare_run_directory(cfg, cfgp)
pr = cProfile.Profile()
with contextlib.redirect_stdout(io.StringIO()):
    pr.enable(); rg.main(cfg, refresh_hessian=True); pr.disable()
st = pstats.Stats(pr)
tot = st.total_tt
rows = {}
for (f, ln, fn), (cc, nc, tt, ct, callers) in st.stats.items():
    if fn in ("weighting_covariance", "constant_error_parts", "_effective_sigma", "stacked",
              "_weighting_factor", "_correlated_weighting_applies", "main", "whitening_active",
              "error_correlation", "_correction_sigma", "_component_weights"):
        rows[fn] = rows.get(fn, (0, 0.0)); rows[fn] = (rows[fn][0] + nc, rows[fn][1] + ct)
for fn, (n, ct) in sorted(rows.items(), key=lambda kv: -kv[1][1]):
    print(f"{fn:32s} calls {n:7d} cumulative {ct:8.3f} s")
