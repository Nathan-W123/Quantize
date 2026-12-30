"""S2: what changes if the vibrational corrections are computed at the shifted minimum instead of the theory's own.

    python -I scripts/paper_shifted_corrections.py run <results_dir> <hf|b3lyp> <molecule> <out_dir>   (quantum: 4(3N-6) + 2 Hessians)
    python -I scripts/paper_shifted_corrections.py table <results_dir> <out_dir>

``run`` builds the corrections twice with the program's own code: at the theory minimum on the real surface, which must
return the run's, and at the shifted minimum on the shifted surface E', where that surface is stationary. ``table`` refits
the hybrid's quadratic surface to the constants with the difference added. No verdict rests on it.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_benchmark as pb  # noqa: E402
import paper_controls as pc  # noqa: E402

SAME = 2e-5          # the rebuilt corrections must return the run's to this share of a constant


def corrections(backend, x, z) -> np.ndarray:
    """The vibrational correction (MHz) of every fitted constant, from the Hessians of ``backend`` about ``x``,
    each following its principal axis to the order the axes have at the fit's answer."""
    from backend.spectral.harmonic_alpha import _entry_delta, assign_table_to_geometry, build_correction_table_from_hessian
    hessian = lambda q: np.asarray(backend.run_hessian(q).hessian_bohr, dtype=float)  # noqa: E731
    isos = [{"name": str(k), "masses": list(m)} for k, m in enumerate(z["masses"])]
    with contextlib.redirect_stdout(io.StringIO()):
        made, _ = build_correction_table_from_hessian(hessian(x), x, isos, hessian_fn=hessian)
        made, _ = assign_table_to_geometry(made, x, z["coords_answer"], isos)
    return np.array([_entry_delta(made[str(int(s))]["ABC"[int(a)]]) for s, a in zip(z["constant_species"], z["constant_axis"])], dtype=float)


def breakdown(mol, z, measured) -> np.ndarray:
    """The placeholder for the breakdown of the Born-Oppenheimer approximation (MHz) the runs add, up to 5e-5 of a constant."""
    from backend.spectral.correction_models import bob_delta_b, get_builtin_bob_params
    with contextlib.redirect_stdout(io.StringIO()):
        u = get_builtin_bob_params(list(mol.elems), None)
    return np.array([bob_delta_b(list(mol.elems), z["masses"][int(s)], "ABC"[int(a)], u, b)[0]
                     for s, a, b in zip(z["constant_species"], z["constant_axis"], measured)])


def run(folder: Path, level: str, key: str, dest: Path) -> dict:
    mol, (method, basis) = pc.molecules()[key], pb.LEVELS[level]      # first: it puts the engine on the path
    from backend.registry import get_backend
    from backend.spectral.bond_offset_tilt import TiltedBackend
    inp = pc.Inputs(folder / f"{level}_{key}_hybrid_inputs.npz", mol.elems)
    z = inp.z
    if not len(z["tilt_pairs"]):
        raise SystemExit(f"{level} {key}: the surface was not shifted")
    c0 = pb._cpu_seconds()
    with contextlib.redirect_stdout(io.StringIO()):
        real = get_backend("pyscf_hf")(elems=list(mol.elems), method=method, basis=basis)
        shifted = TiltedBackend(real, z["tilt_pairs"], z["tilt_ha_per_bohr"])
        force = float(np.abs(shifted.run_gradient(z["coords_tilted_minimum"]).gradient_bohr).max())
    if force > 5e-4:
        raise SystemExit(f"{level} {key}: the shifted surface is not stationary at the saved minimum ({force:.1e} Ha/bohr)")
    old, new = corrections(real, z["coords_theory"], z), corrections(shifted, z["coords_tilted_minimum"], z)
    measured = inp.measured_mhz(mol)
    own = z["target_mhz"] - measured - z["electronic_mhz"] - breakdown(mol, z, measured)
    off = float(np.max(np.abs(own - old) / np.abs(z["target_mhz"])))
    if off > SAME:
        raise SystemExit(f"{level} {key}: the corrections rebuilt at the theory minimum differ from the run's by {100 * off:.4f}% of a constant")
    out = {"key": key, "level": level, "commit": json.loads((folder / f"{level}_{key}_hybrid.json").read_text())["provenance"]["commit"],
           "old_mhz": old.tolist(), "new_mhz": new.tolist(), "rebuilt_differs": off, "largest_force_ha_per_bohr": force, "cpu_seconds": pb._cpu_seconds() - c0}
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{level}_{key}_shifted.json").write_text(json.dumps(out, indent=1))
    return out


def table(folder: Path, dest: Path) -> str:
    pool = pc.molecules()
    lines = ["| level | molecule | largest change of a constant (%): A | B | C | weights | largest change of a bond (mA) | bond RMS (mA) of the hybrid on its quadratic surface | with the corrections of the shifted minimum |",
             "|---|---|---:|---:|---:|---|---:|---:|---:|"]
    for p in sorted(dest.glob("*_shifted.json")):
        s = json.loads(p.read_text())
        mol, stem = pool[s["key"]], f"{s['level']}_{s['key']}_hybrid"
        if json.loads((folder / f"{stem}.json").read_text())["provenance"]["commit"] != s["commit"]:
            raise SystemExit(f"{p.name}: made from the run of another commit")
        inp = pc.Inputs(folder / f"{stem}_inputs.npz", mol.elems)
        move = np.array(s["new_mhz"]) - np.array(s["old_mhz"])
        share = 100 * move / inp.z["target_mhz"]
        big = [share[inp.z["constant_axis"] == a] for a in range(3)]
        cells = " | ".join(f"{v[np.argmax(np.abs(v))]:+.3f}" if len(v) else "-" for v in big)
        for w, words in (("0.1%", "Eq. (7)"), ("shared", "shared-error")):
            f = 1e-3 if w == "0.1%" else w
            a, b = (inp.fit(inp.data(f, target=inp.z["target_mhz"] + d), inp.surface()) for d in (0.0, move))
            now, then = (mol.internal_coordinates(q) for q in (a, b))
            most = max(((abs(then[n] - now[n]), n) for n in mol.bonds))
            lines.append(f"| {s['level']} | {s['key']} | {cells} | {words} | {1e3 * most[0]:.2f} ({most[1]}) | {pb.score_coords(mol, a)['bond_rms_ma']:.3f} | {pb.score_coords(mol, b)['bond_rms_ma']:.3f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "run":
        done = run(Path(sys.argv[2]).resolve(), sys.argv[3], sys.argv[4], Path(sys.argv[5]).resolve())
        print(f"{done['level']} {done['key']}: done, {done['cpu_seconds']:.0f} s CPU")
    elif len(sys.argv) == 4 and sys.argv[1] == "table":
        print(table(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()))
    else:
        raise SystemExit(__doc__)
