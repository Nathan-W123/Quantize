"""The in-repo rotational g-tensor (London orbitals, core PySCF only; T-173).

pyscf-properties' values are checked by test_electronic_g_isotopes.py and
test_accuracy_upgrades.py, which now run with or without that package. These
tests hold the in-repo code to physics any correct implementation obeys
(D-343): the London-orbital magnetizability does not depend on where the
molecule sits, far-apart atoms have no g, a large basis agrees with the
common-origin formula, and the measured D2O tensor is reproduced within the
validation bar.
"""
import numpy as np
import pytest

pytest.importorskip("pyscf")

from pyscf import gto, scf  # noqa: E402

import backend.spectral.electronic_g as EG  # noqa: E402

M_O, M_H, M_D = 15.99491462, 1.00782503, 2.01410178


def _water(r=0.95785, deg=104.508):
    h = np.radians(deg) / 2.0
    return np.array([[0.0, 0.0, 0.0], [r * np.sin(h), r * np.cos(h), 0.0],
                     [-r * np.sin(h), r * np.cos(h), 0.0]])


def _rhf(elems, coords, basis):
    mol = gto.M(atom=[(e, tuple(x)) for e, x in zip(elems, coords)], basis=basis,
                unit="Angstrom", verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-11)


def test_magnetizability_does_not_depend_on_where_the_molecule_sits():
    """London orbitals have no gauge origin: translate the molecule and xi must
    not move. A common-origin magnetizability moves by tens of atomic units
    here, so any missing or mis-signed London term shows."""
    c = _water() + np.array([0.1, -0.2, 0.05])
    a = EG._magnetizability_giao(_rhf("OHH", c, "6-31g*"))
    b = EG._magnetizability_giao(_rhf("OHH", c + np.array([2.0, -1.5, 3.0]), "6-31g*"))
    assert np.abs(a - b).max() < 1e-6
    assert np.abs(a - a.T).max() < 1e-6
    # HF/6-31G* water: diamagnetic, about -2.9 au on each axis
    assert np.all(np.diag(a) < -2.5) and np.all(np.diag(a) > -3.3)


def test_far_apart_neutral_atoms_have_almost_no_g():
    """Two He atoms 8 A apart: each atom's electrons follow its nucleus, so the
    electronic term cancels the nuclear one. The nuclear term alone is ~0.5."""
    c = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 8.0]])
    g = EG.rotational_g_tensor(["He", "He"], c, np.array([4.00260325] * 2),
                               basis="cc-pvdz", implementation="giao")
    assert abs(g["B"]) < 0.005
    assert g["C"] == pytest.approx(g["B"], abs=1e-6)


def test_large_basis_agrees_with_the_common_origin_formula():
    """Same physics, different gauge. The common-origin expression converges
    slowly (D-342): from aug-cc-pVTZ to aug-cc-pVQZ water's g_aa still moves
    2.3%. So the London-orbital value must lie within the common origin's own
    last basis step, i.e. where the common origin is heading."""
    m = np.array([M_O, M_D, M_D])
    mf_tz, mf_qz = _rhf("OHH", _water(), "aug-cc-pvtz"), _rhf("OHH", _water(), "aug-cc-pvqz")
    giao = np.diag(EG._rotational_g_giao(mf_qz, m))
    co_tz = np.diag(EG._rotational_g_common_origin(mf_tz, m))
    co_qz = np.diag(EG._rotational_g_common_origin(mf_qz, m))
    assert np.all(np.abs(giao - co_qz) <= np.abs(co_qz - co_tz) + 5e-4)


@pytest.mark.parametrize("comp, measured", [("A", 0.3253), ("B", 0.36009), ("C", 0.32513)])
def test_d2o_against_measurement(comp, measured):
    """Measured D2O (Water-d2 in dev/g_tensor_references.py), within D-341's 15%."""
    g = EG.rotational_g_tensor(["O", "H", "H"], _water(), np.array([M_O, M_D, M_D]),
                               basis="6-31g", implementation="giao")
    assert g[comp] == pytest.approx(measured, rel=0.15)


def test_isotopologues_share_one_scf_and_match_single_calls():
    """g_tensors_for_isotopologues computes the electronic part once per
    molecule; the answers must equal the one-species-at-a-time route."""
    c = _water()
    isos = [{"name": "h2o", "masses": [M_O, M_H, M_H]},
            {"name": "hdo", "masses": [M_O, M_H, M_D]}]
    both = EG.g_tensors_for_isotopologues(["O", "H", "H"], c, isos, basis="6-31g",
                                          implementation="giao")
    for iso in isos:
        one = EG.rotational_g_tensor(["O", "H", "H"], c, np.array(iso["masses"]),
                                     basis="6-31g", implementation="giao")
        for k in "ABC":
            assert both[iso["name"]][k] == pytest.approx(one[k], abs=1e-6)


def test_unsupported_methods_are_refused_not_approximated():
    for kw in ({"method": "b3lyp"}, {"multiplicity": 3}):
        with pytest.raises(NotImplementedError):
            EG.rotational_g_tensor(["O", "H", "H"], _water(), np.array([M_O, M_H, M_H]),
                                   basis="6-31g", implementation="giao", **kw)


def test_asymmetric_isotopologue_is_labelled_on_its_own_principal_axes():
    """HDO's principal axes are rotated from H2O's. Rotate the raw tensor with
    axes computed here from the masses (not through inertia_paf) and the
    labelled values must match: an unweighted or wrong-species inertia tensor
    passes every symmetric-molecule test and fails this one (T-173 verifier)."""
    c = _water() + np.array([0.3, -0.2, 0.1])
    m = np.array([M_O, M_H, M_D])
    raw = EG._rotational_g_giao(_rhf("OHH", c, "6-31g"), m)
    rel = c - (m[:, None] * c).sum(axis=0) / m.sum()
    inertia = sum(mi * (np.dot(r, r) * np.eye(3) - np.outer(r, r)) for mi, r in zip(m, rel))
    _, axes = np.linalg.eigh(inertia)                     # ascending moments: A, B, C
    want = np.diag(axes.T @ (0.5 * (raw + raw.T)) @ axes)
    got = EG.rotational_g_tensor(["O", "H", "H"], c, m, basis="6-31g", implementation="giao")
    assert [got[k] for k in "ABC"] == pytest.approx(list(want), abs=1e-5)
    # and the off-diagonal ab element is large enough for a wrong frame to show
    assert abs((axes.T @ raw @ axes)[0, 1]) > 0.01


def test_far_from_the_origin_gives_the_same_g():
    c = _water()
    m = np.array([M_O, M_H, M_D])
    near = EG.rotational_g_tensor(["O", "H", "H"], c, m, basis="6-31g", implementation="giao")
    far = EG.rotational_g_tensor(["O", "H", "H"], c + 300.0, m, basis="6-31g", implementation="giao")
    for k in "ABC":
        assert far[k] == pytest.approx(near[k], abs=1e-6)


def test_elements_beyond_krypton_are_refused():
    with pytest.raises(NotImplementedError):
        EG.rotational_g_tensor(["H", "I"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.61]]),
                               np.array([1.00782503, 126.904473]), basis="def2-svp",
                               implementation="giao")

