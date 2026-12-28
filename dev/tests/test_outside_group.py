"""A run says when its answer is outside the point group its fit was held to (T-222, B14).

Under a stated group start 1 is fitted as given (symmetrize_starts, D-277);
the fit projects each trial step onto the group. From a start off the group
every projected step can be rejected, and the run reported the start, outside
the group, as converged (T-221). Nothing here changes an answer: the run, its
report and the uncertainty bundle now say so.
"""
import contextlib
import copy
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
import cli  # noqa: E402
from backend.multistart import (OUTSIDE_GROUP_TOL_ANG, outside_group_note,  # noqa: E402
                                outside_group_record)
from backend.symmetry import create_symmetry  # noqa: E402

BASE = yaml.safe_load((_ROOT / "dev" / "configs" / "water_analytic_endtoend.yaml").read_text())
EL = ["O", "H", "H"]


def _water(r1, r2, deg=104.0):
    t = np.radians(deg) / 2
    return np.array([[0, 0, 0], [r1 * np.sin(t), r1 * np.cos(t), 0],
                     [-r2 * np.sin(t), r2 * np.cos(t), 0]], dtype=float)


OFF = _water(1.0, 0.92)       # T-222 probe: FAST_DEBUG, no corrections, 0/42 accepted
ON = _water(0.96, 0.96)


# ── the record ──────────────────────────────────────────────────────────────

def test_no_group_held_is_no_record():
    assert outside_group_record(None, OFF) is None


def test_an_answer_in_the_group_is_no_record():
    sym = create_symmetry("C2v", EL, ON)
    assert outside_group_record(sym, ON, [{"accepted": True}]) is None
    assert outside_group_record(sym, sym.symmetrize(OFF)) is None


def test_an_answer_off_the_group_is_recorded_with_its_distance_and_steps():
    sym = create_symmetry("C2v", EL, OFF)
    off = float(np.max(np.linalg.norm(sym.symmetrize(OFF) - OFF, axis=1)))
    hist = [{"accepted": False}] * 5 + [{"accepted": True}] * 2
    rec = outside_group_record(sym, OFF, hist)
    assert rec == {"point_group": "C2v", "max_atom_off_ang": pytest.approx(off),
                   "n_accepted": 2, "n_iterations": 7}
    assert off > 0.03


def test_the_tolerance_is_a_tenth_of_a_milliangstrom():
    assert OUTSIDE_GROUP_TOL_ANG == 1e-4
    sym = create_symmetry("C2v", EL, ON)
    for d, recorded in ((1.0e-4, False), (4.0e-4, True)):   # one H moved by d: d/2 off
        x = ON.copy()
        x[1, 1] += d
        assert (outside_group_record(sym, x) is not None) == recorded


def test_non_finite_coords_are_no_record():
    sym = create_symmetry("C2v", EL, ON)
    x = ON.copy()
    x[1, 1] = np.nan
    assert outside_group_record(sym, x) is None


def test_the_tolerance_is_an_atom_s_distance_from_the_group():
    sym = create_symmetry("C2v", EL, ON)
    # Moving one H by d puts it d/2 from the group: the projection shares
    # the move between the two H.
    for scale, recorded in ((1.0, False), (4.0, True)):
        x = ON.copy()
        x[1, 1] += scale * OUTSIDE_GROUP_TOL_ANG
        off = float(np.max(np.linalg.norm(sym.symmetrize(x) - x, axis=1)))
        assert (outside_group_record(sym, x) is not None) == (off > OUTSIDE_GROUP_TOL_ANG) == recorded


def test_a_failing_projection_is_no_record():
    class Broken:
        point_group = "C2v"

        def symmetrize(self, x):
            raise RuntimeError("boom")
    assert outside_group_record(Broken(), OFF) is None


def test_the_note_says_when_no_step_was_accepted():
    rec = {"point_group": "C3v", "max_atom_off_ang": 0.0424, "n_accepted": 0, "n_iterations": 42}
    note = outside_group_note(rec)
    assert note.startswith("the answer is outside the point group its fit was held to (C3v)")
    assert "0.0424 A from the nearest structure its C3v constraint allows" in note
    assert "accepted none of its 42 steps, so it is the start as given, not a fit" in note
    assert note.endswith("Give a start in C3v.")
    assert "accepted none" not in outside_group_note(dict(rec, n_accepted=3))
    assert "accepted none" not in outside_group_note(dict(rec, n_iterations=0))


# ── quantize run, its report, its rebuild ───────────────────────────────────

def _config(tmp_path, start, name):
    cfg = copy.deepcopy(BASE)
    cfg.update(name=name, preset="FAST_DEBUG",
               geometry={"method": "coords", "coords_angstrom": start.tolist()},
               rovibrational_corrections={"mode": "none"},
               output={"root": str(tmp_path / "runs"), "artifacts": True})
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def _main(argv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = cli.main(argv)
    return code, out.getvalue()


def _run_dir(tmp_path, name):
    hits = sorted((tmp_path / "runs").glob(f"*_{name}"))
    assert len(hits) == 1, hits
    return hits[0]


def test_a_run_off_its_stated_group_says_so_everywhere(tmp_path, monkeypatch):
    code, out = _main(["run", str(_config(tmp_path, OFF, "woff"))], tmp_path, monkeypatch)
    assert code in (0, None), "the exit status is unchanged"
    assert "[woff] warning: the answer is outside the point group its fit was held to (C2v)" in out
    assert "accepted none of its" in out
    run = _run_dir(tmp_path, "woff")
    md = (run / "report.md").read_text(encoding="utf-8")
    assert "- Warning: The answer is outside the point group its fit was held to (C2v)" in md
    assert "outside the point group its fit was held to (C2v)" in (run / "report.html").read_text(
        encoding="utf-8")
    rec = json.loads((run / "report_payload.json").read_text(encoding="utf-8"))["best"]["outside_group"]
    assert rec["point_group"] == "C2v" and rec["n_accepted"] == 0 and rec["max_atom_off_ang"] > 0.03
    # A rebuilt report keeps it.
    (run / "report.md").unlink()
    code, _ = _main(["report", str(run)], tmp_path, monkeypatch)
    assert code in (0, None)
    assert "- Warning: The answer is outside the point group" in (run / "report.md").read_text(
        encoding="utf-8")


def test_a_converged_fit_from_off_the_group_says_nothing(tmp_path, monkeypatch):
    # 0.97/0.95 is 0.016 A off C2v, but its fit accepts steps (each projected):
    # the record is the answer's, not the start's (T-222 verifier).
    code, out = _main(["run", str(_config(tmp_path, _water(0.97, 0.95), "wconv"))],
                      tmp_path, monkeypatch)
    assert code in (0, None)
    assert "outside the point group" not in out
    run = _run_dir(tmp_path, "wconv")
    assert json.loads((run / "report_payload.json").read_text(encoding="utf-8"))["best"][
        "outside_group"] is None


def test_only_the_selected_answer_is_warned_about(tmp_path, monkeypatch):
    # BALANCED from 1.00/0.92: start 1 fails as given, a nudged start that
    # accepts steps is selected (T-222 verifier, seed 17).
    path = _config(tmp_path, OFF, "wbal")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg.update(preset="BALANCED", rng_seed=17)
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    code, out = _main(["run", str(path)], tmp_path, monkeypatch)
    assert code in (0, None)
    run = _run_dir(tmp_path, "wbal")
    best = json.loads((run / "report_payload.json").read_text(encoding="utf-8"))["best"]
    assert best["idx"] != 1 and best["outside_group"] is None
    assert "outside the point group" not in out


def test_a_run_in_its_stated_group_says_nothing(tmp_path, monkeypatch):
    code, out = _main(["run", str(_config(tmp_path, ON, "won"))], tmp_path, monkeypatch)
    assert code in (0, None)
    assert "outside the point group" not in out
    run = _run_dir(tmp_path, "won")
    assert "outside the point group" not in (run / "report.md").read_text(encoding="utf-8")
    assert json.loads((run / "report_payload.json").read_text(encoding="utf-8"))["best"][
        "outside_group"] is None


# ── quantize uncertainty ─────────────────────────────────────────────────────

def _bundle(tmp_path):
    hits = list((tmp_path / "runs").rglob("uncertainty_run_summary.json"))
    assert len(hits) == 1, hits
    return json.loads(hits[0].read_text(encoding="utf-8"))


@pytest.mark.parametrize("start, flagged", [(OFF, True), (ON, False)], ids=["off", "on"])
def test_the_uncertainty_bundle_says_so(start, flagged, tmp_path, monkeypatch):
    path = _config(tmp_path, start, "wunc")
    code, out = _main(["uncertainty", str(path), "--mode", "bootstrap", "--samples", "2",
                       "--workers", "1", "--seed", "3"], tmp_path, monkeypatch)
    b = _bundle(tmp_path)
    # The off start's refits are refused (exit 3, as before this change).
    assert code == b["exit_status"] == (3 if flagged else 0), out[-2000:]
    msgs = [w for w in b["warnings"] if "outside the point group" in w]
    if flagged:
        assert b["outside_group"]["point_group"] == "C2v"
        assert len(msgs) == 1 and msgs[0].endswith("The widths describe that start.")
        assert "accepted none of its" in msgs[0]
        assert "[uncertainty] warning: the answer is outside the point group" in out
    else:
        assert b["outside_group"] is None and not msgs
