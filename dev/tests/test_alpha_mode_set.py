"""Every isotopologue of one Hessian keeps the same vibrational modes (T-201).

Mass-weighting cannot change how many of a Hessian's curvatures are positive
(Sylvester's law of inertia), so where the rigid-body block is clean every
isotopologue keeps the same modes. Off a stationary point it is not clean: the
gradient leaks into the rotations, the Eckart projection removes that leak
with each isotopologue's own masses, and a soft mode moves by an amount that
depends on them. Near a torsion's inflection point that decides the mode's
sign. In eclipsed methanol's refit one Hessian gave CH3OD a real 78.6 cm-1
torsion and the other three isotopologues an imaginary one; only CH3OD kept
it, and its 1/omega moved CH3OD's alpha_A by 8820 MHz between two Hessians.

build_correction_table_from_hessian now leaves such a mode out of every
isotopologue -- only where the leak is the reason, which it tells by the counts
agreeing once the rigid block is removed without mass weighting. A mode on
either side of the cutoff by its own mass shift, and a geometry linear for one
isotopologue and bent for another, keep their old treatment. Where every
isotopologue keeps the same modes it calls compute_harmonic_alpha once per
isotopologue exactly as before.

The surface is an analytic H-O-O-H valence force field with a two-fold torsion
V/2 (1 + cos 2 tau) (inflection at 45 deg), the two O-H bonds held 0.005 A off
their minimum in opposite directions for a gradient, so the test needs no
electronic structure.
"""

import numpy as np
import pytest

from backend.spectral import harmonic_alpha as HA

_AJ_TO_HARTREE = 1.0 / 4.3597447222071
_BOHR_A = 0.529177210903
M_H, M_D, M_O = 1.00782503207, 2.01410177812, 15.99491461956
ISOS = [
    {"name": "HOOH", "masses": [M_H, M_O, M_O, M_H]},
    {"name": "HOOD", "masses": [M_H, M_O, M_O, M_D]},
    {"name": "DOOH", "masses": [M_D, M_O, M_O, M_H]},
    {"name": "DOOD", "masses": [M_D, M_O, M_O, M_D]},
]
Q_EQ = np.array([0.97, 1.45, 0.97, np.radians(100.0), np.radians(100.0)])
K = np.array([8.0, 4.0, 8.0, 0.8, 0.8])        # aJ/A^2 and aJ/rad^2
V_TORSION = 0.05                                # aJ


def _geometry(tau_deg, dr=0.005):
    th, tau = np.radians(100.0), np.radians(tau_deg)
    o1, o2 = np.zeros(3), np.array([1.45, 0.0, 0.0])
    h1 = o1 + (0.97 + dr) * np.array([np.cos(th), np.sin(th), 0.0])
    h2 = o2 + (0.97 - dr) * np.array(
        [-np.cos(th), np.sin(th) * np.cos(tau), np.sin(th) * np.sin(tau)])
    return np.array([h1, o1, o2, h2])


def _energy_aj(x, v=V_TORSION):
    h1, o1, o2, h2 = np.asarray(x, dtype=float).reshape(4, 3)
    b0, b1, b2 = h1 - o1, o2 - o1, h2 - o2

    def angle(u, v):
        return np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))

    q = np.array([np.linalg.norm(b0), np.linalg.norm(b1), np.linalg.norm(b2),
                  angle(b0, b1), angle(-b1, b2)])
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    tau = np.arctan2(np.linalg.norm(b1) * (b0 @ n2), n1 @ n2)
    d = q - Q_EQ
    return 0.5 * float(np.sum(K * d * d)) + 0.5 * v * (1.0 + np.cos(2.0 * tau))


def _hessian(coords, h=1e-3, v=V_TORSION):
    x0 = np.asarray(coords, dtype=float).ravel()
    n = x0.size
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            e = np.zeros(n); e[i] = h
            f = np.zeros(n); f[j] = h
            H[i, j] = H[j, i] = (
                _energy_aj(x0 + e + f, v) - _energy_aj(x0 + e - f, v)
                - _energy_aj(x0 - e + f, v) + _energy_aj(x0 - e - f, v)) / (4 * h * h)
    return H * _AJ_TO_HARTREE * _BOHR_A ** 2


def _kept_modes(hess, coords, masses):
    omega, _ = HA._normal_modes(HA._project_rigid_mw(hess, coords, masses), masses,
                                n_rigid=HA._rigid_mode_count(coords, masses))
    return omega[omega >= 50.0]


@pytest.fixture(scope="module")
def at_inflection():
    x = _geometry(46.0)
    return x, _hessian(x)


def test_the_soft_mode_here_is_kept_by_some_isotopologues_and_not_others(at_inflection):
    # The case the rule is for: DOOH's projected torsion is imaginary, the
    # other three have it real (one Hessian, four mass sets).
    x, H = at_inflection
    kept = {iso["name"]: _kept_modes(H, x, iso["masses"]) for iso in ISOS}
    assert {k: v.size for k, v in kept.items()} == {"HOOH": 6, "HOOD": 6, "DOOH": 5, "DOOD": 6}
    assert all(kept[k][0] < 250.0 for k in ("HOOH", "HOOD", "DOOD"))


def test_a_mode_one_isotopologue_lacks_is_left_out_of_all_of_them(at_inflection):
    x, H = at_inflection
    table, info = HA.build_correction_table_from_hessian(H, x, ISOS)
    drops = info["mode_set_drops"]
    assert sorted(drops) == ["DOOD", "HOOD", "HOOH"]
    for iso in ISOS:
        name, m = iso["name"], iso["masses"]
        kept = _kept_modes(H, x, m)
        want = HA.compute_harmonic_alpha(H, x, m, drop_lowest=1 if name in drops else 0)
        if name in drops:
            assert drops[name] == pytest.approx([kept[0]], rel=1e-12)
            assert want[3]["n_vib"] == 5 and want[3]["dropped_low_modes_cm"] == drops[name]
        for comp in ("A", "B", "C"):
            assert table[name][comp]["alpha_sum_mhz"] == want[0][comp]
            assert table[name][comp]["sigma_mhz"] == 0.5 * want[2][comp]
    assert info["n_vib"] == 5
    # And it is the soft mode that went: every isotopologue's correction now
    # comes from the same five, so HOOD's and DOOH's (mirror images, one Hessian
    # projected with each's masses) are no longer thousands of MHz apart.
    plain = {iso["name"]: HA.compute_harmonic_alpha(H, x, iso["masses"])[0]["A"] for iso in ISOS}
    assert abs(plain["HOOD"] - plain["DOOH"]) > 1000.0
    assert abs(table["HOOD"]["A"]["alpha_sum_mhz"] - table["DOOH"]["A"]["alpha_sum_mhz"]) < 100.0


@pytest.mark.parametrize("tau_deg", [30.0, 90.0])
def test_where_every_isotopologue_keeps_the_same_modes_nothing_changes(tau_deg, monkeypatch):
    # 30 deg: the torsion is imaginary for all four, so all four leave it out
    # already; 90 deg: it is real for all four.
    x = _geometry(tau_deg)
    H = _hessian(x)
    n = {iso["name"]: _kept_modes(H, x, iso["masses"]).size for iso in ISOS}
    assert set(n.values()) == ({5} if tau_deg == 30.0 else {6})
    real = HA.compute_harmonic_alpha
    calls = []

    def counting(*a, **k):
        calls.append(k.get("drop_lowest", 0))
        return real(*a, **k)

    monkeypatch.setattr(HA, "compute_harmonic_alpha", counting)
    table, info = HA.build_correction_table_from_hessian(H, x, ISOS)
    assert calls == [0, 0, 0, 0] and info["mode_set_drops"] == {}
    for iso in ISOS:
        want = real(H, x, iso["masses"])
        for comp in ("A", "B", "C"):
            assert table[iso["name"]][comp]["alpha_sum_mhz"] == want[0][comp]
            assert table[iso["name"]][comp]["sigma_mhz"] == 0.5 * want[2][comp]


def test_drop_lowest_leaves_out_the_lowest_modes_that_pass_the_cutoff():
    x = _geometry(90.0)
    H = _hessian(x)
    m = ISOS[0]["masses"]
    omega = _kept_modes(H, x, m)
    base = HA.compute_harmonic_alpha(H, x, m)
    assert HA.compute_harmonic_alpha(H, x, m, drop_lowest=0) == base
    assert base[3]["dropped_low_modes_cm"] == []
    for k in (1, 2):
        got = HA.compute_harmonic_alpha(H, x, m, drop_lowest=k)
        assert got[3]["n_vib"] == 6 - k
        assert got[3]["dropped_low_modes_cm"] == pytest.approx(list(omega[:k]), rel=1e-12)
        assert got[0]["A"] != base[0]["A"]
    # Modes under min_freq_cm are not counted: with the cutoff above the
    # lowest mode, one more left out is the second-lowest.
    cut = 0.5 * (omega[0] + omega[1])
    got = HA.compute_harmonic_alpha(H, x, m, min_freq_cm=cut, drop_lowest=1)
    assert got[3]["n_vib"] == 4
    assert got[3]["dropped_low_modes_cm"] == pytest.approx([omega[1]], rel=1e-12)


def test_a_torsion_replacement_named_by_index_keeps_its_mode_past_a_drop():
    # Its indices count the modes that pass the cutoff; leaving out the lowest
    # moves the others down one, and the replacement must follow them.
    x = _geometry(90.0)
    H = _hessian(x)
    m = ISOS[0]["masses"]
    rep = HA.TorsionReplacement(alpha_mhz={"A": 0.0, "B": 0.0, "C": 0.0}, mode_indices=(1,))
    moved = HA.TorsionReplacement(alpha_mhz={"A": 0.0, "B": 0.0, "C": 0.0}, mode_indices=(0,))
    omega = _kept_modes(H, x, m)
    cut = 0.5 * (omega[0] + omega[1])
    # Leaving out the lowest by drop_lowest is leaving it out by the cutoff.
    by_drop = HA.compute_harmonic_alpha(H, x, m, drop_lowest=1, torsion_replacement=rep)
    by_cut = HA.compute_harmonic_alpha(H, x, m, min_freq_cm=cut, torsion_replacement=moved)
    assert by_drop[0] == by_cut[0] and by_drop[2] == by_cut[2]
    # A replacement whose mode was the one left out replaces nothing.
    gone = HA.TorsionReplacement(alpha_mhz={"A": 0.0, "B": 0.0, "C": 0.0}, mode_indices=(0,))
    plain = HA.compute_harmonic_alpha(H, x, m, min_freq_cm=cut)
    got = HA.compute_harmonic_alpha(H, x, m, drop_lowest=1, torsion_replacement=gone)
    assert got[0] == plain[0]


def test_the_engine_says_which_modes_it_left_out(at_inflection, monkeypatch, capsys):
    # The table builder's report reaches the run's output, one line per
    # isotopologue, with the frequency left out.
    from backend import quantize as Q

    x, H = at_inflection
    _, info = HA.build_correction_table_from_hessian(H, x, ISOS)
    real = HA.build_correction_table_from_hessian
    seen = {}

    def spy(*a, **k):
        out = real(*a, **k)
        seen.update(out[1]["mode_set_drops"])
        return out

    monkeypatch.setattr(HA, "build_correction_table_from_hessian", spy)
    opt = Q.MolecularOptimizer.__new__(Q.MolecularOptimizer)
    _run_report(opt, H, x, monkeypatch)
    printed = capsys.readouterr().out
    assert seen == info["mode_set_drops"]
    for name, modes in seen.items():
        line = next(l for l in printed.splitlines() if f"[harmonic-alpha] {name}: left out its" in l)
        assert f"{modes[0]:.1f} cm-1 mode(s)" in line
        assert "does not determine it" in line
    assert "DOOH: left out" not in printed


def _run_report(opt, H, x, monkeypatch):
    """Drive _apply_harmonic_alpha_corrections far enough to print its report."""
    import types

    from backend import quantize as Q

    opt.coords = np.asarray(x, dtype=float)
    opt.elems = ["H", "O", "O", "H"]
    opt._raw_isotopologues = [dict(i) for i in ISOS]
    opt.quantum = types.SimpleNamespace(_hessian_bohr=H)
    opt._hessian_ref_coords = None
    opt._backend = None
    opt._anharmonic_from_hessian = False
    opt._harmonic_sigma_fraction = 0.02
    opt._anharmonic_fd_delta_ang = 0.01
    opt._nonconvergent_policy = "warn"
    opt._harmonic_scheme = "watson"
    opt._cubic_scheme = "normal_mode"
    opt._freq_scale = 1.0
    opt._lam_freq_cm = 0.0
    opt._torsion_replacement = None
    opt._prev_harmonic_alpha_sum = {}
    opt._correction_level = None
    opt._corr_backend = None
    monkeypatch.setattr(Q.MolecularOptimizer, "_real_surface_hessian",
                        lambda self, h, at: h, raising=False)

    class _Stop(Exception):
        pass

    def stop(*_a, **_k):
        raise _Stop

    monkeypatch.setattr("backend.spectral.correction_models.parse_correction_table", stop)
    try:
        opt._apply_harmonic_alpha_corrections()
    except _Stop:
        pass


def test_the_rule_holds_with_the_cubic_term(at_inflection):
    # The normal-mode cubic field is sampled once with the reference
    # isotopologue's modes and reused for the rest; an isotopologue that
    # leaves a mode out is decomposed in it like one that never had it.
    x, H = at_inflection
    table, info = HA.build_correction_table_from_hessian(H, x, ISOS, hessian_fn=_hessian)
    assert sorted(info["mode_set_drops"]) == ["DOOD", "HOOD", "HOOH"]
    assert info["n_vib"] == 5 and set(info["anharmonic_statuses"]) == {"cubic_nm"}
    plain, _ = HA.build_correction_table_from_hessian(H, x, ISOS)
    for name in ("HOOH", "HOOD", "DOOD"):
        for comp in ("A", "B", "C"):
            v = table[name][comp]["alpha_sum_mhz"]
            assert np.isfinite(v) and np.isfinite(table[name][comp]["sigma_mhz"])
            assert v != plain[name][comp]["alpha_sum_mhz"]



# ── Where the counts differ for an honest reason, nothing changes ───────────

def _unchanged(H, x, isos):
    table, info = HA.build_correction_table_from_hessian(H, x, isos)
    assert info["mode_set_drops"] == {}
    for iso in isos:
        want = HA.compute_harmonic_alpha(H, x, iso["masses"])
        for comp in table[iso["name"]]:
            assert table[iso["name"]][comp]["alpha_sum_mhz"] == want[0][comp]
    return table


def test_a_mode_on_either_side_of_the_cutoff_by_its_mass_shift_is_kept():
    # At a stationary point (no gradient, no leak) with a torsion soft enough
    # that DOOD's falls under 50 cm-1 and the others' do not: an honest mass
    # effect, which keeps its old treatment.
    x = _geometry(90.0, dr=0.0)
    H = _hessian(x, v=0.0005)
    n = [_kept_modes(H, x, iso["masses"]).size for iso in ISOS]
    assert n == [6, 6, 6, 5]
    _unchanged(H, x, ISOS)


_HCN_ISOS = [
    {"name": "HCN", "masses": [M_H, 12.0, 14.00307400443]},
    {"name": "DCN", "masses": [M_D, 12.0, 14.00307400443]},
    {"name": "H13CN", "masses": [M_H, 13.00335483507, 14.00307400443]},
]


def _hcn_energy(x):
    h, c, n = np.asarray(x, dtype=float).reshape(3, 3)
    r1, r2 = np.linalg.norm(h - c), np.linalg.norm(n - c)
    th = np.arccos(np.clip((h - c) @ (n - c) / r1 / r2, -1, 1))
    return 0.5 * 6.0 * (r1 - 1.07) ** 2 + 0.5 * 18.0 * (r2 - 1.15) ** 2 + 0.5 * 0.25 * (np.pi - th) ** 2


def test_a_geometry_linear_for_one_isotopologue_and_bent_for_another_keeps_both_bends():
    # HCN bent 0.74 deg: by each isotopologue's own principal axes DCN is
    # linear (two bends) and HCN, H13CN bent (one bend, one rotation). The
    # counts differ by the rigid count, not by the leak: DCN keeps both bends.
    t = np.radians(0.74)
    x = np.array([[-1.07 * np.cos(t), 1.07 * np.sin(t), 0.0], [0.0, 0.0, 0.0], [1.15, 0.0, 0.0]])
    x0, n, h = x.ravel(), 9, 1e-4
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            e = np.zeros(n); e[i] = h
            f = np.zeros(n); f[j] = h
            H[i, j] = H[j, i] = (_hcn_energy(x0 + e + f) - _hcn_energy(x0 + e - f)
                                 - _hcn_energy(x0 - e + f) + _hcn_energy(x0 - e - f)) / (4 * h * h)
    H *= _AJ_TO_HARTREE * _BOHR_A ** 2
    assert [HA._rigid_mode_count(x, iso["masses"]) for iso in _HCN_ISOS] == [6, 5, 6]
    table = _unchanged(H, x, _HCN_ISOS)
    assert table["DCN"]["B"]["alpha_sum_mhz"] == pytest.approx(
        table["DCN"]["C"]["alpha_sum_mhz"], abs=0.1)


def test_an_isotopologue_left_with_no_modes_still_says_which_went():
    x = _geometry(90.0)
    H = _hessian(x)
    m = ISOS[0]["masses"]
    omega = _kept_modes(H, x, m)
    got = HA.compute_harmonic_alpha(H, x, m, drop_lowest=omega.size)
    assert got[3]["n_vib"] == 0 and got[3]["anharmonic_status"] == "no_modes"
    assert got[3]["dropped_low_modes_cm"] == pytest.approx(list(omega), rel=1e-12)


# ── The recompute is the first call with drop_lowest and nothing else ───────

_REP = HA.TorsionReplacement(alpha_mhz={"A": 1000.0, "B": 10.0, "C": 5.0}, freq_cm=1.0)


@pytest.mark.parametrize("kw", [
    {"torsion_replacement": _REP},
    {"lam_freq_cm": 1000.0},
    {"freq_scale": 0.9},
    {"harmonic_scheme": "eigenvalue_fd"},
    {"sigma_fraction": 0.05, "fd_delta": 0.04},
], ids=["torsion_replacement", "lam_freq_cm", "freq_scale", "harmonic_scheme", "sigma_fd"])
def test_the_recompute_keeps_every_other_setting(kw, at_inflection):
    x, H = at_inflection
    table, info = HA.build_correction_table_from_hessian(H, x, ISOS, **kw)
    drops = info["mode_set_drops"]
    assert sorted(drops) == ["DOOD", "HOOD", "HOOH"]
    for iso in ISOS:
        want = HA.compute_harmonic_alpha(H, x, iso["masses"], drop_lowest=1 if iso["name"] in drops else 0, **kw)
        for comp in ("A", "B", "C"):
            assert table[iso["name"]][comp]["alpha_sum_mhz"] == want[0][comp]
            assert table[iso["name"]][comp]["sigma_mhz"] == 0.5 * want[2][comp]


def test_drop_lowest_goes_by_the_scaled_frequency():
    # A per-mode freq_scale can put mode 0 above mode 1; the mode left out is
    # the lowest after scaling.
    x = _geometry(90.0)
    H = _hessian(x)
    m = ISOS[0]["masses"]
    om = _kept_modes(H, x, m)
    fs = np.ones(om.size); fs[0] = 1.5 * om[1] / om[0]
    got = HA.compute_harmonic_alpha(H, x, m, freq_scale=fs, drop_lowest=1)
    assert got[3]["dropped_low_modes_cm"] == pytest.approx([om[1]], rel=1e-12)


def test_a_replacement_index_counts_only_the_modes_that_pass_the_cutoff():
    # Mode 0 under the cutoff, index 1 names the third mode; leaving out the
    # second moves it to index 0, and the replacement follows it.
    x = _geometry(90.0)
    H = _hessian(x)
    m = ISOS[0]["masses"]
    om = _kept_modes(H, x, m)
    rep = HA.TorsionReplacement(alpha_mhz={"A": 0.0, "B": 0.0, "C": 0.0}, mode_indices=(1,))
    got = HA.compute_harmonic_alpha(H, x, m, min_freq_cm=0.5 * (om[0] + om[1]),
                                    drop_lowest=1, torsion_replacement=rep)
    freqs = got[3]["frequencies_cm"]
    assert [freqs[k] for k in got[3]["torsion_replaced_modes"]] == pytest.approx([om[2]], rel=1e-12)


def test_a_replacement_index_below_the_dropped_mode_stays():
    # With mode 0 scaled above mode 1, the mode left out sits at position 1:
    # index 0 must not move.
    x = _geometry(90.0)
    H = _hessian(x)
    m = ISOS[0]["masses"]
    om = _kept_modes(H, x, m)
    fs = np.ones(om.size); fs[0] = 1.5 * om[1] / om[0]
    rep = HA.TorsionReplacement(alpha_mhz={"A": 0.0, "B": 0.0, "C": 0.0}, mode_indices=(0,))
    got = HA.compute_harmonic_alpha(H, x, m, freq_scale=fs, drop_lowest=1, torsion_replacement=rep)
    freqs = got[3]["frequencies_cm"]
    assert [freqs[k] for k in got[3]["torsion_replaced_modes"]] == pytest.approx([om[0] * fs[0]], rel=1e-12)


def test_an_isotopologue_without_masses_is_still_skipped(at_inflection):
    x, H = at_inflection
    table, info = HA.build_correction_table_from_hessian(H, x, [{"name": "none", "masses": []}] + ISOS)
    assert "none" not in table and sorted(info["mode_set_drops"]) == ["DOOD", "HOOD", "HOOH"]


def test_two_isotopologues_are_enough(at_inflection):
    x, H = at_inflection
    _, info = HA.build_correction_table_from_hessian(H, x, [ISOS[0], ISOS[2]])
    assert sorted(info["mode_set_drops"]) == ["HOOH"]


def test_each_isotopologue_drops_down_to_the_fewest(monkeypatch):
    # Bookkeeping: counts 6, 6, 4, 5 (the leak agreed to be the cause) leave
    # out 2, 2, 0 and 1 modes.
    counts = {"HOOH": 6, "HOOD": 6, "DOOH": 4, "DOOD": 5}
    by_masses = {tuple(iso["masses"]): iso["name"] for iso in ISOS}
    calls = []

    def fake(hess, coords, masses, drop_lowest=0, **_):
        name = by_masses[tuple(masses)]
        calls.append((name, drop_lowest))
        n = counts[name] - drop_lowest
        out = {"A": float(n), "B": float(n), "C": float(n)}
        return out, out, out, {"n_vib": n, "dropped_low_modes_cm": [100.0 + k for k in range(drop_lowest)]}

    monkeypatch.setattr(HA, "compute_harmonic_alpha", fake)
    monkeypatch.setattr(HA, "_mode_count_without_leak", lambda *a: 4)
    x = _geometry(90.0)
    table, info = HA.build_correction_table_from_hessian(np.zeros((12, 12)), x, ISOS)
    assert calls[4:] == [("HOOH", 2), ("HOOD", 2), ("DOOD", 1)]
    assert {k: len(v) for k, v in info["mode_set_drops"].items()} == {"HOOH": 2, "HOOD": 2, "DOOD": 1}
    assert info["n_vib"] == 4 and all(table[n]["A"]["alpha_sum_mhz"] == 4.0 for n in counts)


@pytest.mark.parametrize("scale", [1.0, 0.85, "per-mode"])
def test_the_leak_free_count_counts_as_the_analysis_does(scale):
    # At a stationary point there is no leak, so the unweighted count must be
    # the analysis's own, scaling included: 0.85 takes HOOD's and DOOH's
    # 55 cm-1 torsion under the cutoff.
    x = _geometry(90.0, dr=0.0)
    H = _hessian(x, v=0.0005)
    fs = np.r_[0.85, np.ones(5)] if scale == "per-mode" else scale
    got = [HA._mode_count_without_leak(H, x, iso["masses"], 50.0, fs) for iso in ISOS]
    want = [HA.compute_harmonic_alpha(H, x, iso["masses"], freq_scale=fs)[3]["n_vib"] for iso in ISOS]
    assert got == want
    assert want == ([6, 6, 6, 5] if scale == 1.0 else [6, 5, 5, 5])
