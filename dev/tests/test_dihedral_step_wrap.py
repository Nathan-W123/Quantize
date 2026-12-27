"""A symmetrised internal step reads each dihedral as far as it moved (T-204).

With symmetry on, the internal step is re-read after symmetrising as
q_trial - q_curr. A dihedral at +-180 deg that barely moved read 2 pi there
(eclipsed ethane: |dx_n| 8.886 for a 6e-15 A step), and that step fed the
model's predicted change (which gates a split step under
enforce_quantum_descent), the step-size convergence test, the Cartesian
fallback's trigger and the history, which the split bootstrap's
trust-limited test reads. The joint step's ratio test reads the realised
step, which was already wrapped, so no default fit's acceptance changes. The
re-read step's dihedral parts beyond pi are now wrapped.

The fits are H-O-O-H on a valence force field, no quantum chemistry.
"""

from __future__ import annotations

import contextlib
import io
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent / ".github"))
sys.path.insert(0, str(_HERE.parent.parent))

import test_plateau_capped_step as T  # noqa: E402  (registers the H-O-O-H backend)

Q, HOOH, SP = T.Q, T.HOOH, T.SP

_TRUE = HOOH._geometry(180.0, dr=0.0)
_ISOS = []
for _iso in HOOH.ISOS:
    _m = np.asarray(_iso["masses"], float)
    _abc = SP._rotational_constants(_TRUE, _m)
    _ISOS.append(dict(name=_iso["name"], masses=list(_m), obs_constants=[float(_abc[1]), float(_abc[2])],
                      sigma_constants=[0.05, 0.05], alpha_constants=[0.0, 0.0], component_indices=[1, 2]))


def _trans_fit(monkeypatch=None, wrap=True, spy=None, **kw):
    """Trans H-O-O-H (C2h) with dihedrals, from O-H bonds 0.004 A off."""
    if monkeypatch is not None:
        real = Q.MolecularOptimizer.__dict__["_dihedral_steps_wrapped"].__func__

        def patched(dq, cs):
            if spy is not None:
                spy.append((np.array(dq, float), len(cs.active_coords()), [ic.kind for ic in cs.active_coords()]))
            return real(dq, cs) if wrap else np.array(dq, float).ravel()
        monkeypatch.setattr(Q.MolecularOptimizer, "_dihedral_steps_wrapped", staticmethod(patched))
    with contextlib.redirect_stdout(io.StringIO()):
        opt = Q.MolecularOptimizer(elems=["H", "O", "O", "H"], coords=HOOH._geometry(180.0, dr=0.004),
                                   isotopologues=_ISOS, quantum_backend="test_valence_hooh", max_iter=60,
                                   coordinate_mode="internal", ic_use_dihedrals=True, **kw)
        x = np.asarray(opt.run(), float)
    return opt, x


def _full_turns(opt):
    return [i for i, e in enumerate(opt.history) if max(e["dx_range_norm"], e["dx_null_norm"]) > np.pi]


def test_unwrapped_a_dihedral_at_180_read_a_full_turn(monkeypatch):
    # The defect, with the wrap taken out: an accepted ~1e-5 A step read
    # 2 pi, and the model predicted a change 4 orders too large for it.
    opt, _ = _trans_fit(monkeypatch, wrap=False)
    assert opt.symmetry is not None
    rows = _full_turns(opt)
    assert rows and any(opt.history[i]["accepted"] for i in rows)
    assert all(opt.history[i]["step_norm"] < 1e-4 for i in rows)
    assert max(abs(opt.history[i]["model_delta"]) for i in rows) > 0.1


@pytest.mark.parametrize("objective", ["joint", "split"])
def test_every_step_reads_what_moved(objective):
    # The split refits' history is what the bootstrap's trust-limited test reads.
    opt, _ = _trans_fit(objective_mode=objective)
    assert not _full_turns(opt)
    assert max(max(e["dx_range_norm"], e["dx_null_norm"]) for e in opt.history) < 1e-2
    assert max(abs(e["model_delta"] or 0.0) for e in opt.history) < 1e-3


def test_the_wrap_moves_nothing_but_the_turn(monkeypatch):
    calls = []
    wrapped, xw = _trans_fit(monkeypatch, spy=calls)
    monkeypatch.undo()
    raw, xr = _trans_fit(monkeypatch, wrap=False)
    assert wrapped.termination == raw.termination
    assert np.array_equal(xw, xr)
    # every re-read step is the length of the coordinate set and has dihedrals
    assert calls and all(dq.size == n and "dihedral" in kinds for dq, n, kinds in calls)
    # where no dihedral read a full turn the step is bit-identical
    turns = set(_full_turns(raw))
    for i, (a, b) in enumerate(zip(wrapped.history, raw.history)):
        if i not in turns:
            assert (a["dx_range_norm"], a["dx_null_norm"], a["model_delta"]) == \
                   (b["dx_range_norm"], b["dx_null_norm"], b["model_delta"])


def test_the_cap_test_reads_the_history_step(monkeypatch):
    real = Q.MolecularOptimizer.__dict__["_step_at_trust_cap"].__func__
    calls = T._spy(monkeypatch)
    opt, _ = _trans_fit()
    calls = list(calls)
    # a step that converges the fit ends it before the plateau test
    assert len(opt.history) - 1 <= len(calls) <= len(opt.history)
    tiny = 0
    for (accepted, r, n, tr, ntr), e in zip(calls, opt.history):
        assert (r, n) == (e["dx_range_norm"], e["dx_null_norm"])
        if accepted and e["step_norm"] < 1e-4:
            tiny += 1
            assert not real(accepted, r, n, tr, ntr)
    assert tiny, "premise: an accepted tiny step (the one that read a full turn unwrapped)"


# ── The Cartesian fallback's trigger ───────────────────────────────────────

def test_a_refused_step_that_read_a_turn_is_retaken_in_cartesians(monkeypatch):
    # The fallback retakes a refused internal step whose back-transform error
    # passes 0.1 |dp|: with dp reading 2 pi the bar was >= 0.63 and the retake
    # was skipped on exactly those rows (T-204 verifier). Here every internal
    # step is refused and reports a 1e-2 back-transform error.
    real_bt = Q.apply_internal_step
    monkeypatch.setattr(Q, "apply_internal_step", lambda *a, **k: (real_bt(*a, **k)[0], 1e-2))
    real_ratio = Q.MolecularOptimizer._joint_step_ratio

    def ratio(self, r0, r1, J, dp, *a):
        return (False, -1.0) if np.size(dp) != 12 else real_ratio(self, r0, r1, J, dp, *a)
    monkeypatch.setattr(Q.MolecularOptimizer, "_joint_step_ratio", ratio)
    real_fb = Q.MolecularOptimizer._cartesian_fallback_step
    rows = []

    def fb(self, *a, **k):
        rows.append(len(self.history))
        return real_fb(self, *a, **k)
    monkeypatch.setattr(Q.MolecularOptimizer, "_cartesian_fallback_step", fb)

    def fit(wrap):
        rows.clear()
        orig = Q.MolecularOptimizer.__dict__["_dihedral_steps_wrapped"]
        if not wrap:
            monkeypatch.setattr(Q.MolecularOptimizer, "_dihedral_steps_wrapped",
                                staticmethod(lambda dq, cs: np.array(dq, float).ravel()))
        with contextlib.redirect_stdout(io.StringIO()):
            opt = Q.MolecularOptimizer(elems=["H", "O", "O", "H"], coords=HOOH._geometry(180.0, dr=-0.03),
                                       isotopologues=_ISOS, quantum_backend="test_valence_hooh", max_iter=6,
                                       coordinate_mode="internal", ic_use_dihedrals=True, ic_cartesian_fallback=True)
            opt.run()
        monkeypatch.setattr(Q.MolecularOptimizer, "_dihedral_steps_wrapped", orig)
        return list(rows), opt
    raw_rows, _ = fit(wrap=False)
    rows_now, opt = fit(wrap=True)
    assert set(raw_rows) < set(rows_now), "premise: unwrapped, some refused rows skipped the retake"
    assert rows_now == list(range(len(opt.history)))
