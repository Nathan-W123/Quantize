"""Rotational g-tensor, so the electronic correction stops being zero.

``resolve_corrections`` has always known how to apply the electronic
correction to a rotational constant,

    delta_elec = -(m_e / m_p) * g_alpha * B_obs

but nothing in this repository could produce ``g_alpha``. Absent a supplied
g-tensor the code correctly refuses to guess and reports zero with a sigma wide
enough to cover |g| <= 0.7, which is honest but leaves a known, computable
term on the table. STRFIT added the electronic correction to its r_e^SE
evaluation in July 2025; the field includes it.

This module computes it. With ``pyscf-properties`` installed it uses that
package's rotational g-tensor; without it, :func:`_rotational_g_giao`
computes the same quantity from core PySCF alone, with London orbitals so
that small bases are usable (closed-shell HF; T-173, D-343).

A common gauge origin at the centre of mass is exact in a complete basis but
converges slowly, worst for heavy atoms off the centre of mass, whose core
electrons the basis cannot carry round with the nucleus: OCS at HF comes out
+0.080 at aug-cc-pVQZ against -0.0287 measured (D-342). London orbitals
carry each basis function's own gauge, which removes that.

Frame
-----
The g-tensor is returned by the property code in the input Cartesian frame.
A rotational constant belongs to a principal axis, so the tensor is rotated
into the principal axis frame with the engine's own ``inertia_paf`` and then
labelled A/B/C by increasing moment of inertia -- the same ordering
``rotational_constants_mhz`` uses. Doing this by hand from the input frame is
the obvious way to silently mislabel two components.

Why a patch is needed
---------------------
``pyscf-properties`` 0.1.0 is the only distribution of PySCF's rotational
g-tensor and it predates a change in ``lib.krylov``: its CPHF response closure
reshapes the trial vectors to ``(3, nmo, nocc)``, hardcoding the three
components of the perturbation, while krylov now hands it a variable number of
trial vectors. Every call dies with a reshape error. :func:`_patch_cphf_vind`
replaces that one closure with a component-count-agnostic version; the physics
is untouched.
"""

from __future__ import annotations

from functools import reduce

import numpy as np

from backend.spectral.centrifugal_distortion import inertia_paf

#: Set once, the first time a g-tensor is requested.
_PATCHED = False


def _patch_cphf_vind() -> None:
    """Make pyscf-properties' CPHF response closure accept any vector count."""
    global _PATCHED
    if _PATCHED:
        return
    from pyscf import lib
    from pyscf.prop.nmr import rhf as nmr_rhf

    def gen_vind(mf, mo_coeff, mo_occ):
        vresp = mf.gen_response(singlet=True, hermi=2)
        orbo = mo_coeff[:, mo_occ > 0]
        nocc = orbo.shape[1]
        _, nmo = mo_coeff.shape

        def vind(mo1):
            mo1 = np.asarray(mo1).reshape(-1, nmo, nocc)
            dm1 = [reduce(np.dot, (mo_coeff, x * 2, orbo.T.conj())) for x in mo1]
            dm1 = np.asarray([d1 - d1.conj().T for d1 in dm1])
            v1mo = lib.einsum("xpq,pi,qj->xij", vresp(dm1),
                              mo_coeff.conj(), orbo)
            return v1mo.reshape(mo1.shape[0], -1)

        return vind

    nmr_rhf.gen_vind = gen_vind
    _PATCHED = True


def rotational_g_tensor(elems, coords_ang, masses_amu, method="hf",
                        basis="6-31g", charge=0, multiplicity=1,
                        implementation="auto"):
    """Diagonal rotational g values in the principal axis frame.

    Returns ``{"A": g_aa, "B": g_bb, "C": g_cc}``, the dict shape
    ``resolve_corrections`` expects for its ``g_tensor`` argument. A is the
    axis of smallest moment of inertia, matching the A/B/C ordering used
    everywhere else in the engine.

    ``implementation``: "auto" uses pyscf-properties when it is installed and
    the in-repo London-orbital code otherwise; "giao" or "pyscf-properties"
    forces one. The in-repo code is closed-shell HF only.

    Costs one extra SCF plus a CPHF solve -- cheap next to the Hessians the
    correction table already needs.
    """
    rotational_gtensor = _property_code(implementation, method, multiplicity)
    if rotational_gtensor is None:
        _check_elements(elems)
    coords = np.asarray(coords_ang, dtype=float)
    masses = np.asarray(masses_amu, dtype=float)
    mf = _converged_scf(elems, coords, masses, method, basis, charge, multiplicity)
    if rotational_gtensor is not None:
        g_input_frame = np.asarray(rotational_gtensor.RHF(mf).kernel(), dtype=float)
    else:
        g_input_frame = _rotational_g_giao(mf, masses)
    return _principal_axis_g(g_input_frame, coords, masses)


def _property_code(implementation, method, multiplicity):
    """pyscf-properties' rotational_gtensor module, or None for the in-repo code."""
    impl = str(implementation).strip().lower()
    if impl not in ("auto", "giao", "pyscf-properties"):
        raise ValueError(f"implementation must be auto, giao or pyscf-properties; got {implementation!r}")
    if impl != "giao":
        try:
            from pyscf.prop import rotational_gtensor
        except ImportError:
            if impl == "pyscf-properties":
                raise
        else:
            _patch_cphf_vind()
            return rotational_gtensor
    if str(method).lower() not in ("hf", "rhf", "scf"):
        raise NotImplementedError(
            "rotational g-tensor: the in-repo London-orbital code supports "
            f"method='hf' only, not {method!r}")
    if int(multiplicity) != 1:
        raise NotImplementedError("rotational g-tensor: closed-shell molecules only")
    return None


def _check_elements(elems):
    """The in-repo code is all-electron and non-relativistic: beyond Kr a basis
    is usually built for an effective core potential, which would otherwise
    run silently all-electron (HI with def2-SVP gives g_perp +2.6)."""
    from pyscf.data import elements
    heavy = [e for e in elems if elements.charge(e) > 36]
    if heavy:
        raise NotImplementedError(
            f"rotational g-tensor: elements beyond Kr are not supported in-repo ({sorted(set(heavy))})")


def _converged_scf(elems, coords, masses, method, basis, charge, multiplicity):
    from pyscf import dft, gto, scf
    # g is translation invariant, but far from the coordinate origin the
    # London-orbital terms amplify the SCF's residual error (drift ~ distance
    # squared: 7e-5 in g at 100 A with the default tolerance; T-173 verifier),
    # so the molecule is moved to its centre of mass and converged tightly.
    coords = np.asarray(coords, dtype=float)
    m = np.asarray(masses, dtype=float)
    coords = coords - (m[:, None] * coords).sum(axis=0) / m.sum()
    mol = gto.M(atom=[(e, tuple(xyz)) for e, xyz in zip(elems, coords)],
                basis=basis, charge=int(charge), spin=int(multiplicity) - 1,
                unit="Angstrom", verbose=0)
    # The g-tensor is mass-dependent: pyscf's rotational_gtensor divides by the
    # inertia tensor it builds from mol's own masses, and it asks for those with
    # isotope_avg=True -- standard atomic weights, so chlorine comes out at
    # 35.45 rather than as either isotope, and a deuterated species is computed
    # as though it were protiated. Neither is what this engine wants: the
    # electronic correction is applied per isotopologue, and isotopic
    # differences are precisely where the structural information lives, so a
    # g that cannot tell the isotopologues apart injects error into the
    # quantity being fitted.
    #
    # nucprop overrides the mass table whatever isotope_avg is set to, and it
    # is the only hook that does. (The in-repo code takes the masses directly.)
    mol.nucprop = {i + 1: {"mass": float(m)} for i, m in enumerate(masses)}
    if str(method).lower() in ("hf", "rhf", "scf"):
        mf = scf.RHF(mol)
    else:
        mf = dft.RKS(mol)
        mf.xc = str(method)
    mf.max_cycle = max(int(getattr(mf, "max_cycle", 50)), 200)
    mf.conv_tol = min(float(getattr(mf, "conv_tol", 1e-9)), 1e-11)
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"SCF did not converge for the g-tensor "
                           f"({method}/{basis})")
    return mf


def _principal_axis_g(g_input_frame, coords, masses):
    g_input_frame = 0.5 * (g_input_frame + g_input_frame.T)
    # Rotate into the principal axis frame. inertia_paf returns eigenvalues in
    # increasing order with V's columns the corresponding axes, so column 0 is
    # the A axis.
    _, v_paf, _ = inertia_paf(coords, masses)
    g_paf = v_paf.T @ g_input_frame @ v_paf
    return {k: float(g_paf[i, i]) for i, k in enumerate(("A", "B", "C"))}


def _inertia_and_nuclear(mol, masses_amu):
    """Centre of mass (bohr), inertia tensor (m_e bohr^2) and the nuclear term
    N = sum_K Z_K (R_K^2 1 - R_K R_K), both about the centre of mass."""
    from pyscf.data import nist
    masses = np.asarray(masses_amu, dtype=float)
    xyz = mol.atom_coords()
    com = (masses[:, None] * xyz).sum(axis=0) / masses.sum()
    rel = xyz - com
    eye = np.eye(3)
    inertia = nist.AMU2AU * sum(
        m * (np.dot(r, r) * eye - np.outer(r, r)) for m, r in zip(masses, rel))
    nuclear = sum(z * (np.dot(r, r) * eye - np.outer(r, r))
                  for z, r in zip(mol.atom_charges(), rel))
    return com, inertia, nuclear


def _g_from_parts(inertia, nuclear, electronic):
    """g = M_p (N + electronic) I^-1. A linear molecule has no moment about its
    axis and no rotation about it, so g along the axis is undefined: only the
    nonzero moments are inverted and 0 is reported there (the references give
    g_perp alone for these)."""
    from pyscf.data import nist
    m_p = nist.PROTON_MASS_AU * nist.AMU2AU            # m_p / m_e
    w, v = np.linalg.eigh(inertia)
    inv_w = np.where(w > 1e-8 * w.max(), 1.0 / np.where(w > 0, w, 1.0), 0.0)
    return m_p * (nuclear + electronic) @ (v * inv_w) @ v.T


def _exact_exchange_fraction(mf):
    """The exact-exchange fraction, 1 for HF. KS functionals are refused: the
    London-orbital terms of the XC functional itself are not implemented, and
    computing without them would be silently wrong. The exchange terms carry
    this factor so that a KS version needs only those terms added."""
    if not hasattr(mf, "xc"):
        return 1.0
    raise NotImplementedError(
        "rotational g-tensor: the in-repo London-orbital code supports HF only "
        "(the XC functional's London-orbital terms are not implemented); "
        "use method='hf' or install pyscf-properties")


def _magnetizability_giao(mf):
    """Closed-shell HF magnetizability (atomic units) with London orbitals.

    xi_ab = -d2E/dB_a dB_b at B = 0, every basis function carrying the phase
    exp(-i A(R_mu).r), so the result does not depend on a gauge origin. In the
    conventions pinned against grid quadrature (D-343), with
    G_a,mn(r) = 1/2 ((R_m - R_n) x r)_a:

      S^a  = i <G_a>                         = -i int1e_igovlp
      h^a  = i (<G_a h0> - 1/2 <r_n x grad>) = -i (igkin + ignuc + giao_irjxp/2)
      (mn|ls)^a = i [(G mn|ls) + (mn|G ls)], (G mn|ls) = -int2e_ig1
      S^ab = ggovlp, h^ab = ggkin + ggnuc + sym(grjxp)/2 + (r_n^2 1 - r_n r_n)/4
      (mn|ls)^ab from int2e_gg1 and int2e_g1g2

    and E^ab = Tr D h^ab + 1/2 Tr D G^ab[D] - Tr W S^ab + Tr D^b F0^a - Tr W^b S^a,
    with D^b from the coupled-perturbed equations including the S^b terms and
    W = D F D / 2 differentiated in full. Every first-order quantity is i times
    a real antisymmetric matrix; the code works with those real parts.
    """
    from pyscf.scf import cphf, jk

    mol = mf.mol
    hyb = _exact_exchange_fraction(mf)
    c, e, occ = mf.mo_coeff, mf.mo_energy, mf.mo_occ
    o, v = occ > 0, occ == 0
    c_o, c_v = c[:, o], c[:, v]
    e_o = e[o]
    nvir, nocc = c_v.shape[1], c_o.shape[1]
    dm = 2.0 * c_o @ c_o.T
    fock = mf.get_fock(dm=dm)
    w_dm = 2.0 * (c_o * e_o) @ c_o.T

    s1 = -mol.intor("int1e_igovlp", comp=3)
    h1 = -(mol.intor("int1e_igkin", comp=3) + mol.intor("int1e_ignuc", comp=3)) \
        - 0.5 * mol.intor("int1e_giao_irjxp", comp=3)
    if mol.has_ecp():
        raise NotImplementedError("rotational g-tensor: ECPs are not supported")
    vj1, vk1 = jk.get_jk(mol, (dm, dm), ("ijkl,lk->s1ij", "ijkl,jk->s1il"),
                         "int2e_ig1", "a4ij", 3, hermi=0)
    j1 = -np.asarray(vj1)
    k1 = -np.asarray(vk1)
    k1 = k1 - k1.transpose(0, 2, 1)
    f0 = h1 + j1 - 0.5 * hyb * k1                      # integral part of F^a

    def exchange(d):                                   # K[d], d real antisymmetric
        return np.asarray(mf.get_k(mol, d, hermi=2))

    def fvind(u):
        u = np.asarray(u).reshape(-1, nvir, nocc)
        d = np.asarray([2.0 * c_v @ x @ c_o.T for x in u])
        d = d - d.transpose(0, 2, 1)
        kk = exchange(d).reshape(d.shape)
        return (-0.5 * hyb * np.einsum("xpq,pa,qi->xai", kk, c_v, c_o)).reshape(len(u), -1)

    s1_mo = np.einsum("xpq,pi,qj->xij", s1, c, c)
    d_oo = np.asarray([c_o @ (-2.0 * x[np.ix_(o, o)]) @ c_o.T for x in s1_mo])
    k_oo = exchange(d_oo).reshape(d_oo.shape)
    rhs = (-np.einsum("xpq,pa,qi->xai", f0, c_v, c_o)
           + 0.5 * hyb * np.einsum("xpq,pa,qi->xai", k_oo, c_v, c_o)
           + s1_mo[:, v][:, :, o] * e_o[None, None, :])
    # cphf.solve finds (e_a - e_i) x + fvind(x) = -h1
    u, _ = cphf.solve(fvind, e, occ, -rhs, max_cycle=100, tol=1e-9)
    u = np.asarray(u).reshape(3, nvir, nocc)
    d_vo = np.asarray([2.0 * c_v @ x @ c_o.T for x in u])
    d1 = d_oo + d_vo - d_vo.transpose(0, 2, 1)
    f1 = f0 - 0.5 * hyb * exchange(d1).reshape(d1.shape)

    n = mol.nao
    s2 = mol.intor("int1e_ggovlp", comp=9).reshape(3, 3, n, n)
    grj = mol.intor("int1e_grjxp", comp=9).reshape(3, 3, n, n)
    rr = mol.intor("int1e_rr_origj", comp=9).reshape(3, 3, n, n)
    r2 = mol.intor("int1e_r2_origj")
    h2 = (mol.intor("int1e_ggkin", comp=9) + mol.intor("int1e_ggnuc", comp=9)).reshape(3, 3, n, n) \
        + 0.5 * (grj + grj.transpose(1, 0, 2, 3)) \
        + 0.25 * (np.eye(3)[:, :, None, None] * r2 - rr)
    vj2, vk2 = jk.get_jk(mol, (dm, dm), ("ijkl,lk->s1ij", "ijkl,jk->s1il"),
                         "int2e_gg1", "s4", 9, hermi=0)
    vk12 = jk.get_jk(mol, dm, "ijkl,jk->s1il", "int2e_g1g2", "aa4", 9, hermi=0)
    vj2 = np.asarray(vj2).reshape(3, 3, n, n)
    vk2 = np.asarray(vk2).reshape(3, 3, n, n)
    vk12 = np.asarray(vk12).reshape(3, 3, n, n)
    e2 = (np.einsum("abmn,nm->ab", h2, dm)
          + np.einsum("abmn,nm->ab", vj2, dm)
          - 0.5 * hyb * np.einsum("abmn,nm->ab", vk2, dm)
          - 0.25 * hyb * np.einsum("abmn,nm->ab", vk12 + vk12.transpose(1, 0, 2, 3), dm)
          - np.einsum("abmn,nm->ab", s2, w_dm))
    for b in range(3):
        w1 = 0.5 * (d1[b] @ fock @ dm + dm @ f1[b] @ dm + dm @ fock @ d1[b])
        e2[:, b] += np.einsum("mn,amn->a", d1[b], f0) - np.einsum("mn,amn->a", w1, s1)
    return -0.5 * (e2 + e2.T)


def _rotational_g_giao(mf, masses_amu, xi=None):
    """Rotational g-tensor of a converged closed-shell SCF, from core PySCF only.

    In atomic units, about the isotopologue's centre of mass,

        g = M_p (N - Q - 4 xi) I^-1

    with N the nuclear term, Q = <sum_i (r_i^2 1 - r_i r_i)> the electrons'
    second moment, xi the London-orbital magnetizability and I the inertia
    tensor from ``masses_amu``. This is the common-origin expression
    g = M_p (N + 2 E2) I^-1 (E2 the paramagnetic second-order energy in L)
    with the paramagnetic term taken as xi - xi_dia(COM): xi is gauge-origin
    free and converges quickly with basis, the diamagnetic part is a plain
    expectation value, and so the slow common-origin convergence is avoided
    (D-342, D-343). Returns the 3x3 tensor in the input frame.
    """
    mol = mf.mol
    com, inertia, nuclear = _inertia_and_nuclear(mol, masses_amu)
    dm = mf.make_rdm1()
    with mol.with_common_orig(com):
        rr = mol.intor("int1e_rr", comp=9).reshape(3, 3, mol.nao, mol.nao)
    q = np.einsum("abmn,nm->ab", rr, dm)
    second_moment = np.trace(q) * np.eye(3) - q
    if xi is None:
        xi = _magnetizability_giao(mf)
    return _g_from_parts(inertia, nuclear, -second_moment - 4.0 * xi)


def _rotational_g_common_origin(mf, masses_amu):
    """The same tensor with a common gauge origin at the centre of mass:
    g = M_p (N + 2 E2) I^-1, E2 the coupled-HF paramagnetic energy. Exact in a
    complete basis but slow to converge (6-31G water +19%, OCS of the wrong
    sign even at aug-cc-pVQZ, D-342); kept only as an independent check of the
    London-orbital code in a large basis."""
    from pyscf.scf import cphf

    mol = mf.mol
    com, inertia, nuclear = _inertia_and_nuclear(mol, masses_amu)
    hyb = _exact_exchange_fraction(mf)
    with mol.with_common_orig(com):
        lr = mol.intor("int1e_cg_irxp", comp=3)       # <r x grad>, real antisymmetric
    occ = mf.mo_occ
    c_o = mf.mo_coeff[:, occ > 0]
    c_v = mf.mo_coeff[:, occ == 0]
    nvir, nocc = c_v.shape[1], c_o.shape[1]
    lr_vo = np.einsum("xpq,pa,qi->xai", lr, c_v, c_o)

    def fvind(u):
        u = np.asarray(u).reshape(-1, nvir, nocc)
        d = np.asarray([2.0 * c_v @ x @ c_o.T for x in u])
        d = d - d.transpose(0, 2, 1)
        kk = np.asarray(mf.get_k(mol, d, hermi=2)).reshape(d.shape)
        return (-0.5 * hyb * np.einsum("xpq,pa,qi->xai", kk, c_v, c_o)).reshape(len(u), -1)

    u, _ = cphf.solve(fvind, mf.mo_energy, occ, -lr_vo, max_cycle=100, tol=1e-9)
    u = np.asarray(u).reshape(3, nvir, nocc)
    e2 = -2.0 * np.einsum("xai,yai->xy", lr_vo, u)
    return _g_from_parts(inertia, nuclear, 2.0 * 0.5 * (e2 + e2.T))


def g_tensors_for_isotopologues(elems, coords_ang, isotopologues, method="hf",
                                basis="6-31g", charge=0, multiplicity=1,
                                implementation="auto"):
    """``{species name: {"A","B","C"}}`` -- one g-tensor per isotopologue.

    The rotational g-tensor divides by the inertia tensor, so it is as
    isotope-dependent as a rotational constant is: at HF/6-31g water's g_bb is
    +0.682 for H2-16O and +0.341 for D2-16O. Since the electronic correction is
    applied species by species, and isotopic differences are what carry the
    structural information, reusing the parent's g for every substituted
    species puts an isotope-shaped error into exactly the quantity being
    fitted.

    With pyscf-properties this costs one SCF and one response solve per
    species. The in-repo code does both once per molecule: the electronic
    structure and the magnetizability do not depend on the nuclear masses
    (the magnetizability is gauge-origin free), so only the centre of mass,
    the inertia tensor, the nuclear term and the electrons' second moment
    about the centre of mass are recomputed per species, which are cheap.
    """
    rotational_gtensor = _property_code(implementation, method, multiplicity)
    coords = np.asarray(coords_ang, dtype=float)
    species = [(str(iso.get("name", "iso")), np.asarray(iso["masses"], dtype=float))
               for iso in isotopologues if iso.get("masses") is not None]
    out = {}
    if rotational_gtensor is not None:
        for name, masses in species:
            out[name] = rotational_g_tensor(
                elems, coords, masses, method=method, basis=basis, charge=charge,
                multiplicity=multiplicity, implementation=implementation)
        return out
    if not species:
        return out
    _check_elements(elems)
    mf = _converged_scf(elems, coords, species[0][1], method, basis, charge, multiplicity)
    xi = _magnetizability_giao(mf)
    for name, masses in species:
        out[name] = _principal_axis_g(_rotational_g_giao(mf, masses, xi=xi), coords, masses)
    return out
