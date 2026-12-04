"""The normal-mode cubic's progress line counts Hessians as the build does (N54).

It said "about 2(3N-6) Hessian evaluations" for every molecule; a linear one
has 3N-5 vibrational modes, so fluoroacetylene's 14 were reported as 12. The
count now follows the rigid-mode rule the build itself uses
(centrifugal_distortion.rigid_mode_count). Message only: no number moves.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / ".github"))
sys.path.insert(0, str(_ROOT))

import dev.analytic_water_backend  # noqa: F401,E402  (registers analytic_water)
from backend.quantize import MolecularOptimizer  # noqa: E402
from backend.registry import get_backend  # noqa: E402
from backend.spectral.harmonic_alpha import normal_mode_hessian_derivatives  # noqa: E402

M = {"H": 1.00782503207, "C": 12.0, "N": 14.0030740048, "O": 15.99491461956, "F": 18.99840316273}


def _bare(elems, coords):
    """Just the attributes the helper reads; no fit is set up."""
    opt = object.__new__(MolecularOptimizer)
    opt.elems = list(elems)
    opt.coords = np.asarray(coords, dtype=float)
    opt._raw_isotopologues = [{"name": "parent", "masses": [M[e] for e in elems]}]
    return opt


def test_linear_molecule_counts_two_per_3n_minus_5():
    # H-C#C-F on the z axis: 4 atoms, 7 vibrational modes, 14 Hessians.
    coords = [[0, 0, -1.70], [0, 0, -0.64], [0, 0, 0.56], [0, 0, 1.84]]
    assert _bare(["H", "C", "C", "F"], coords)._normal_mode_cubic_hessians() == 14


def test_bent_molecules_count_two_per_3n_minus_6():
    water = [[0.0, 0.0, 0.0], [0.0, 0.757, 0.587], [0.0, -0.757, 0.587]]
    assert _bare(["O", "H", "H"], water)._normal_mode_cubic_hessians() == 6
    # HNCO: H-N-C bent, its atoms up to ~0.3 A off the axis -- six rigid modes, 12 Hessians.
    hnco = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.21], [0.0, 0.90, -0.42], [0.0, -0.10, 2.37]]
    assert _bare(["N", "C", "H", "O"], hnco)._normal_mode_cubic_hessians() == 12


def test_count_matches_the_build_on_water():
    """The line's number is what normal_mode_hessian_derivatives spends."""
    be = get_backend("analytic_water")(elems=["O", "H", "H"])
    x = np.array([[0.0, 0.0, 0.0], [0.0, 0.7572, 0.5865], [0.0, -0.7572, 0.5865]])
    h0 = np.asarray(be.run_hessian(x).hessian_bohr, float)
    calls = []

    def hfn(c):
        calls.append(1)
        return np.asarray(be.run_hessian(c).hessian_bohr, float)

    normal_mode_hessian_derivatives(hfn, x, h0, [M["O"], M["H"], M["H"]])
    assert len(calls) == _bare(["O", "H", "H"], x)._normal_mode_cubic_hessians() == 6


def test_the_printed_line_carries_the_count(capsys):
    """The progress line itself, from a real table build (analytic water surface).

    The line prints where the table is built at the fit's own Hessian:
    corrections_at_theory_minimum=False, or the fallback when the minimum is
    not stationary or not a minimum. The default path (D-182) prints none.
    """
    x = np.array([[0.0, 0.0, 0.0], [0.0, 0.7572, 0.5865], [0.0, -0.7572, 0.5865]])
    iso = {"name": "H2-16O", "masses": [M["O"], M["H"], M["H"]],
           "obs_constants": [835840.3, 435351.7, 278138.7], "sigma_constants": [0.2, 0.2, 0.2],
           "alpha_constants": [0.0, 0.0, 0.0], "component_indices": [0, 1, 2]}
    opt = MolecularOptimizer(elems=["O", "H", "H"], coords=x, isotopologues=[iso],
                             quantum_backend="analytic_water", harmonic_from_hessian=True,
                             anharmonic_from_hessian=True, coordinate_mode="cartesian",
                             corrections_at_theory_minimum=False)
    capsys.readouterr()
    opt._run_hessian()
    opt._apply_harmonic_alpha_corrections()
    out = capsys.readouterr().out
    assert "along the normal modes (about 6 Hessian evaluations)" in out, out
