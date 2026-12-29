"""A real quantum-chemistry backend, via PySCF.

Registers ``pyscf_hf`` so configs can use genuine electronic structure -- SCF
energies with analytic gradients and Hessians -- rather than the analytic model
surfaces in dev/analytic_water_backend.py. PySCF is pip-installable, so this
works where Psi4 and ORCA are not available.

Method and basis come from the config's ``quantum.method`` / ``quantum.basis``
via the standard backend kwargs, defaulting to RHF/STO-3G. Small bases are
deliberately allowed: they carry large, well-understood geometry errors, which
is what you want when testing whether spectroscopy can correct a biased prior.

Cost scales sharply with basis. On fluorobenzene (12 atoms): STO-3G is about
0.3 s per SCF and 26 s per analytic Hessian; 6-31G is 1 s and 68 s.

Correlated methods
------------------
``method`` also accepts "mp2", "ccsd" and "ccsd(t)". Energies and gradients are
analytic; PySCF has no analytic Hessian for any of them, so the Hessian is a
central finite difference of the analytic gradient, costing 6N gradient
evaluations. That is what decides whether a correlated force field is
reachable, and the answer depends sharply on the molecule. Measured here, for
one cubic force field under the normal-mode scheme (2 x n_vib Hessians, each
6N gradients):

    water / cc-pVTZ              58 bf    MP2  1.3 s/grad   ->  MP2  <0.1 h
                                          CCSD  20 s/grad   ->  CCSD  0.6 h
    formyl fluoride / cc-pVTZ   104 bf    MP2 10.7 s/grad   ->  MP2   0.9 h
                                          CCSD  72 s/grad   ->  CCSD  5.7 h

MP2/cc-pVTZ is therefore affordable through about five atoms, CCSD only for
three, and CCSD(T)/cc-pVTZ -- the level quantize.py names as its ORCA default
-- is out of reach on this hardware for anything but a triatomic. The published
error budget for the semi-experimental method puts an MP2/cc-pVTZ cubic force
field at about 0.21% error in the alpha sum against CCSD(T)/cc-pVTZ's 0.09%, so
MP2 is a real rung on the ladder rather than a consolation prize.

The gradient is analytic in every case, so ``optimise`` is cheap at all four
methods even where the Hessian is not.

WHERE THE TIME ACTUALLY GOES, measured rather than assumed (2026-11-09,
cProfile over a full water fit at HF/6-31G with the Hessians already warm):

    total                       1.78 s
      run_hessian               1.01 s   <- pyscf
      run_gradient              0.61 s   <- pyscf
      SCF kernel                0.72 s   <- pyscf
      integrals (intor/get_jk)  0.52 s   <- pyscf
      Quantize's own Python      0.002 s

So essentially all of it is quantum chemistry, and the engine's own code does
not register. THE EFFICIENCY LEVER IS THE NUMBER OF QM CALLS, NOT THE SPEED OF
ANY PYTHON IN THIS REPOSITORY. Two things follow, and they are written down
here because both are easy to get wrong in opposite directions:

1. Do not micro-optimise the numpy in the correction chain. Measured,
   coriolis_alpha_cm is 0.46 ms at 18 modes against Hessians of 0.1-10 s, so
   vectorising its triple loop would buy something like 0.05 s across a
   multi-hour run while rewriting physics that is currently derived and
   verified. That is a cost, not a saving.

2. The QM call pattern here is already minimal, so do not "fix" it either.
   Verified by counting real SCF runs: a gradient and a Hessian at the SAME
   geometry share one SCF (1 run, 2 cache hits), and a repeated gradient at
   that geometry drops from 0.907 s to 0.095 s. The _cache holds one geometry
   because the optimiser revisits the current point for both, _last_dm chains
   the converged density into the NEXT geometry, and the benchmark asks for a
   fresh Hessian only every tenth step.

What was genuinely being recomputed was Hessians across SEPARATE RUNS, which
is what backend/spectral/hessian_cache.py now fixes.
"""

from __future__ import annotations

import inspect
import warnings
from pathlib import Path

import numpy as np

from backend.base_backend import GradientResult, HessianResult, QuantumBackend
from backend.registry import register_backend

warnings.filterwarnings("ignore", module="pyscf")


#: Methods built on an RHF reference instead of being a DFT functional.
_CORRELATED = ("mp2", "ccsd", "ccsd(t)", "ccsd_t")

#: Correlated methods have analytic gradients in PySCF but no analytic Hessian,
#: so run_hessian falls back to central differences of the gradient. The step
#: is in Bohr and is the usual compromise: large enough that the gradient's own
#: convergence noise does not dominate the difference, small enough that the
#: cubic term stays negligible.
_FD_STEP_BOHR = 0.01

#: SCF and coupled-cluster convergence used whenever a gradient is about to be
#: finite-differenced. PySCF's defaults (conv_tol 1e-9, and conv_tol_grad its
#: square root, ~3e-5) are set for energies, not for differencing: a gradient
#: good to 3e-5 Hartree/Bohr, differenced over 2 x 0.01 Bohr, leaves ~1.5e-3
#: Hartree/Bohr^2 of noise in the Hessian. Against water's analytic HF Hessian
#: that showed up as 5% on the whole matrix and 9% on the bend -- the softest
#: mode, where the absolute noise is the largest fraction of the eigenvalue.
#: Tightening by three orders fixes it; see test_pyscf_correlated_backend.py,
#: which pins the agreement.
_TIGHT_SCF_CONV = 1e-11
_TIGHT_SCF_CONV_GRAD = 1e-9
_TIGHT_CC_CONV = 1e-9

#: How far any one Cartesian may move from the starting geometry during
#: ``optimise``, in Angstrom. Bounds L-BFGS-B's otherwise unbounded first step.
#: 0.5 Ang is roughly ten times the largest displacement a real optimisation
#: from a sensible guess makes (ozone's MP2 run moves 0.038 Ang), and far short
#: of the 1.0 Ang excursion that broke CCSD(T) on ozone.
_OPT_MAX_DISPLACEMENT_ANG = 0.5


def _usable_cpus() -> int:
    """CPUs this process may run on (its affinity mask where the platform has
    one; os.cpu_count() reports the host's, which a container can exceed)."""
    import os
    fn = getattr(os, "process_cpu_count", None)
    if fn is not None:
        return int(fn() or 1)
    try:
        return len(os.sched_getaffinity(0)) or 1
    except AttributeError:
        return int(os.cpu_count() or 1)


def _worker_split(n_geoms: int, workers: int) -> tuple[int, int]:
    """run_hessians' split: (worker processes, threads each) for ``n_geoms``
    geometries over ``workers``. One function for the computation and for its
    cache key (cache_environment), since the threads change the last bits."""
    from pyscf import lib
    n_work = max(1, min(int(workers), int(n_geoms), _usable_cpus()))
    return n_work, max(1, int(lib.num_threads()) // n_work)


def _guess_arrays(dm):
    """A density pyscf tags with its orbitals, as plain arrays (None for none):
    {"dm", "mo_coeff", "mo_occ"} as present."""
    if dm is None:
        return None
    out = {"dm": np.array(dm, dtype=float, copy=True)}
    for k in ("mo_coeff", "mo_occ"):
        v = getattr(dm, k, None)
        if v is not None:
            out[k] = np.array(v, dtype=float, copy=True)
    return out


def _tagged_dm(arrays):
    """_guess_arrays' inverse: the density, tagged with the orbitals given."""
    dm = np.array(arrays["dm"], dtype=float, copy=True)
    tags = {k: np.array(v, dtype=float, copy=True) for k, v in arrays.items() if k != "dm"}
    if not tags:
        return dm
    from pyscf import lib
    return lib.tag_array(dm, **tags)


@register_backend
class PySCFBackend(QuantumBackend):
    """RHF (or DFT) energies, gradients and Hessians from PySCF."""

    name = "pyscf_hf"
    supports_parallel = False           # PySCF already threads internally
    #: Can run frozen-core MP2 (``method="mp2", frozen_core=True``), which the
    #: opt-in MP2 bond targets need (bond_offset_tilt.reference_backend_problem).
    frozen_core_mp2 = True
    #: For output.cache_dir (backend/quantum_cache.py, D-473): the attributes
    #: that are state carried from one call to the next, not settings. Every
    #: other attribute is a setting and goes in the cache key, so a new
    #: setting is keyed without being listed here. The worker script computes
    #: run_hessians and backend/quantum.py holds the ANG_TO_BOHR the
    #: finite-difference Hessian divides by: both are in the key's code part.
    CACHE_STATE_ATTRS = ("_cache", "_last_dm", "_mf_origin", "_replay", "last_optimise")
    CACHE_CODE_FILES = (
        str(Path(__file__).resolve().with_name("pyscf_hessian_worker.py")),
        str(Path(inspect.getsourcefile(QuantumBackend)).resolve().with_name("quantum.py")),
    )

    def __init__(self, elems=None, method: str = "hf", basis: str = "sto-3g",
                 charge: int = 0, multiplicity: int = 1, frozen_core: bool = False,
                 scf_conv_tol: float | None = None, **_kwargs):
        self.elems = list(elems or [])
        self.method = str(method or "hf").strip().lower()
        #: MP2 only: leave the chemical core uncorrelated (pyscf's set_frozen),
        #: the usual frozen-core MP2. Off by default, which keeps every
        #: existing MP2 run all-electron. The MP2 bond targets
        #: (bond_offset_tilt, bond_targets: mp2) ask for it.
        self.frozen_core = bool(frozen_core)
        if self.frozen_core and self.method != "mp2":
            raise ValueError(f"frozen_core is implemented for mp2 only, not {self.method!r}")
        #: SCF energy tolerance when not differencing a Hessian (None keeps
        #: pyscf's default, 1e-9). An MP2 gradient converged to 1e-5 Ha/Ang
        #: needs a tighter SCF than the default gives (T-148 used 1e-10).
        self.scf_conv_tol = None if scf_conv_tol is None else float(scf_conv_tol)
        #: Correlated methods are built on an RHF reference rather than being
        #: an exchange-correlation functional, so they branch before the DFT
        #: path. Anything not named here is still handed to dft.RKS as an xc
        #: string, which is what lets arbitrary functionals through untouched.
        self.correlated = self.method in _CORRELATED
        #: Tighten SCF/CC convergence only while a gradient is being
        #: differenced. _fd_hessian switches this on for its sweep and restores
        #: it afterwards.
        #:
        #: It must NOT be on by default for correlated methods, which was the
        #: first version. Tight convergence is reachable near a minimum and
        #: often is not at the distorted geometries an optimiser visits on its
        #: way there, so demanding 1e-12 everywhere made optimise() abort with
        #: "SCF did not converge even with the second-order solver" and killed
        #: a five-molecule benchmark at its first geometry. The tolerance
        #: exists for the difference quotient, and only the difference quotient
        #: needs it.
        self._tight = False
        self.basis = str(basis or "sto-3g").strip() or "sto-3g"
        self.charge = int(charge)
        self.spin = int(multiplicity) - 1
        self._cache: dict[bytes, object] = {}
        #: Converged density from the last geometry, reused as the SCF guess
        #: at the next one. Kept outside _cache because the cache holds a
        #: single geometry while this is deliberately carried across them.
        self._last_dm = None
        #: Where the held mean field came from: (geometry, the guess its SCF
        #: started from, as arrays, the tight flag). For output.cache_dir
        #: (cache_state), which keys on it.
        self._mf_origin = None
        #: A held mean field a cached result stands for (restore_cache_state):
        #: the same triple, rebuilt by _mean_field when a call needs it.
        self._replay = None

    # ── the carried state, for output.cache_dir (D-473) ─────────────────────

    def cache_state(self) -> dict:
        """What this backend carries from one call to the next, as arrays:
        everything besides its settings that decides what the next call
        returns. That is the SCF guess (the density it last converged and the
        orbitals pyscf tags it with, mo_coeff and mo_occ, which its DFT SCF
        reads), and, while it holds a mean field, where that came from (its
        geometry, the guess its SCF started from, and the tight flag), since
        a call at that geometry reuses it instead of running an SCF. Empty
        for a fresh backend, and after a finite-difference Hessian, which
        clears both. The cache keys each call on this and restores it after
        a hit, so a cached run computes what an uncached one would: the
        density alone, untagged, moved the next gradient by 2e-15 Ha/bohr,
        no guess by 1e-7 (b3lyp/6-31g(d) water)."""
        out = {f"guess_{k}": v for k, v in (_guess_arrays(self._last_dm) or {}).items()}
        held = self._mf_origin if self._cache else self._replay
        if held is not None:
            coords, g0, tight = held
            out["held_coords"] = np.array(coords, dtype=float, copy=True)
            out["held_tight"] = np.asarray(1.0 if tight else 0.0)
            out.update({f"held_guess_{k}": np.array(v, dtype=float, copy=True) for k, v in (g0 or {}).items()})
        return out

    def cache_environment(self, batch_size=None, workers=None) -> dict:
        """What besides its inputs changes this backend's last bits, for the
        cache key (D-475), on top of the machine's (quantum_cache.machine):
        the OpenMP threads pyscf runs with, since its reductions add in
        another order (1 against 2 threads moved water's Hessian by up to
        1.4e-12), and pyscf's configuration (MAX_MEMORY steers in-core
        against direct integrals; a config file can change grids and
        tolerances). For run_hessians (``batch_size`` given) the threads each
        worker gets, from _worker_split, instead of this process's."""
        import json as _json

        import pyscf.__config__ as _cfg
        from pyscf import lib
        conf = {k: v for k, v in sorted(vars(_cfg).items())
                if not k.startswith("__") and k not in ("TMPDIR", "conf_file", "VERBOSE")}
        env = {"pyscf_config": _json.loads(_json.dumps(conf, sort_keys=True, default=repr))}
        if batch_size is None:
            env["pyscf_threads"] = int(lib.num_threads())
        else:
            env["worker_threads"] = _worker_split(batch_size, workers)[1]
        return env

    def restore_cache_state(self, state) -> None:
        """Take on ``state`` (from cache_state) as if the call that left it had
        run here. A held mean field cannot be restored, so its origin is kept
        instead and the next call at its geometry rebuilds it by the same SCF
        from the same guess (_mean_field)."""
        state = state or {}
        guess = {k[len("guess_"):]: v for k, v in state.items() if k.startswith("guess_")}
        self._last_dm = _tagged_dm(guess) if guess else None
        self._cache = {}
        self._mf_origin = None
        if "held_coords" in state:
            g0 = {k[len("held_guess_"):]: v for k, v in state.items() if k.startswith("held_guess_")}
            self._replay = (np.array(state["held_coords"], dtype=float, copy=True), g0 or None,
                            bool(float(state["held_tight"])))
        else:
            self._replay = None

    # ── internals ────────────────────────────────────────────────────────────

    def _mean_field(self, coords_ang):
        from pyscf import dft, gto, scf

        coords = np.asarray(coords_ang, dtype=float)
        key = coords.round(10).tobytes()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        # The mean field a cached result stands for (restore_cache_state,
        # D-473): rebuilt at its own geometry from its own guess under its own
        # tolerance, which is the mean field an uncached run would hold here.
        guess, tight = self._last_dm, self._tight
        # Kept until an SCF succeeds: a failed one leaves an uncached run's
        # held mean field in place, so it leaves this too.
        replay = self._replay
        if replay is not None and replay[0].round(10).tobytes() == key:
            coords = np.array(replay[0], dtype=float, copy=True)
            guess = _tagged_dm(replay[1]) if replay[1] else None
            tight = replay[2]
        origin = (coords.copy(), _guess_arrays(guess), bool(tight))

        mol = gto.M(
            atom=[(e, tuple(xyz)) for e, xyz in zip(self.elems, coords)],
            basis=self.basis, charge=self.charge, spin=self.spin,
            unit="Angstrom", verbose=0,
        )
        if self.method in ("hf", "rhf", "scf") or self.correlated:
            mf = scf.RHF(mol)
        else:
            mf = dft.RKS(mol)
            mf.xc = self.method
        # Larger bases need more cycles than the default, and an optimiser
        # visits distorted geometries where the default DIIS path stalls.
        mf.max_cycle = max(int(getattr(mf, "max_cycle", 50)), 200)
        if tight:
            mf.conv_tol = _TIGHT_SCF_CONV
            mf.conv_tol_grad = _TIGHT_SCF_CONV_GRAD
        elif self.scf_conv_tol is not None:
            mf.conv_tol = self.scf_conv_tol
        if guess is not None:
            # Chain the density from the previous geometry. Successive points
            # in an optimisation or a finite-difference Hessian are close, so
            # the converged density is a far better guess than the default
            # superposition of atomic densities.
            try:
                mf.kernel(dm0=guess)
            except Exception:  # noqa: BLE001 - fall back to the plain guess
                mf.kernel()
        else:
            mf.kernel()
        if not mf.converged:
            # Second-order (Newton) SCF. Slower per iteration and needs a
            # starting density, but it converges cases where DIIS oscillates,
            # which is what a triple-zeta basis at a displaced geometry does.
            # Measured: b3lyp/cc-pvtz on water aborted the whole benchmark here
            # before this fallback existed.
            try:
                mf = mf.newton()
                mf.max_cycle = 100
                mf.kernel()
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"PySCF SCF did not converge ({self.method}/{self.basis}); "
                    f"second-order fallback also failed: {exc}"
                ) from exc
        if not mf.converged:
            raise RuntimeError(
                f"PySCF SCF did not converge ({self.method}/{self.basis}) "
                "even with the second-order solver"
            )
        self._last_dm = mf.make_rdm1()
        # One geometry at a time; the optimizer revisits the current point for
        # gradient and Hessian, and holding every past geometry would grow
        # without bound over a long run.
        self._cache = {key: mf}
        self._mf_origin = origin
        self._replay = None
        return mf

    def _correlated(self, mf):
        """The post-SCF object for a correlated method, converged.

        Returns (object, total energy, gradient callable).

        CCSD(T) has no object of its own in PySCF: the (T) correction is an
        energy added to a converged CCSD. The trap is that the CCSD object's
        own ``nuc_grad_method`` then returns the CCSD gradient, so folding the
        triples into the energy and taking derivatives from that object gives
        CCSD(T) energies with CCSD forces -- frequencies identical to CCSD to
        every printed digit, under a label that says otherwise. Measured on
        water, the true CCSD(T) gradient differs from the CCSD one by 5.2e-05
        Hartree/Bohr, which is small but is exactly the quantity the
        correction chain is sensitive to. The gradient is therefore taken from
        pyscf.grad.ccsd_t rather than from the CCSD object.
        """
        from pyscf import cc, mp

        if self.method == "mp2":
            obj = mp.MP2(mf)
            if self.frozen_core:
                obj.set_frozen()
            obj.kernel()
            return obj, float(obj.e_tot), obj.nuc_grad_method().kernel

        obj = cc.CCSD(mf)
        # The same treatment the mean field already gets, and for the same
        # reason: PySCF's default of 50 CC iterations is not enough at the
        # displaced, symmetry-broken geometries a finite-difference Hessian
        # visits, especially with the tight amplitude tolerance that Hessian
        # needs.
        #
        # Measured on ozone at cc-pVDZ, one FD displacement (+0.0053 Ang) off
        # its CCSD(T) minimum, with conv_tol 1e-9:
        #
        #     max_cycle  50 -> did NOT converge, 10.1 s
        #     max_cycle 200 -> converged,        11.3 s
        #
        # and E_corr agrees to eight decimals across every converged setting,
        # so this buys convergence for about a second and changes no answer.
        # Before this, a CCSD(T) correction for ozone died inside the FD
        # Hessian after the optimisation had already succeeded.
        obj.max_cycle = max(int(getattr(obj, "max_cycle", 50)), 200)
        if self._tight:
            obj.conv_tol = _TIGHT_CC_CONV
            obj.conv_tol_normt = _TIGHT_CC_CONV
        obj.kernel()
        if not obj.converged:
            raise RuntimeError(
                f"PySCF CCSD did not converge ({self.method}/{self.basis})"
            )
        if self.method in ("ccsd(t)", "ccsd_t"):
            from pyscf.grad import ccsd_t as ccsd_t_grad
            return (obj, float(obj.e_tot + obj.ccsd_t()),
                    ccsd_t_grad.Gradients(obj).kernel)
        return obj, float(obj.e_tot), obj.nuc_grad_method().kernel

    @property
    def is_dft(self) -> bool:
        """True when the mean field is Kohn-Sham (an exchange-correlation
        functional), so its energy depends on an integration grid."""
        return not (self.method in ("hf", "rhf", "scf") or self.correlated)

    def _energy_gradient(self, coords_ang, grid_response: bool = False):
        """(energy, flat gradient in Hartree/Bohr) at one geometry.

        One path for every method, so the optimiser and the finite-difference
        Hessian below do not each need to know whether they are looking at a
        mean field or a correlated wavefunction.

        ``grid_response`` adds, for a DFT mean field, the derivative of the
        integration grid's weights -- without it the gradient is not the
        derivative of the energy (see optimise). Ignored for HF and the
        correlated methods, which have no grid.
        """
        mf = self._mean_field(coords_ang)
        if not self.correlated:
            gm = mf.nuc_grad_method()
            if grid_response and self.is_dft:
                gm.grid_response = True
            grad = gm.kernel()
            return float(mf.e_tot), np.asarray(grad, dtype=float).ravel()
        _obj, e_tot, grad_fn = self._correlated(mf)
        return e_tot, np.asarray(grad_fn(), dtype=float).ravel()

    # ── QuantumBackend interface ─────────────────────────────────────────────

    def run_gradient(self, coords_ang) -> GradientResult:
        """Energy and gradient for the fit.

        For DFT this includes the grid-weight response, as optimise() does,
        so it is the derivative of the energy being fitted; run_hessian
        returns the same gradient. pyscf's default leaves the response out:
        at the B3LYP/6-31G(d) theory geometries the two differ by up to
        4.4e-4 Ha/Ang (3.3e-4 without the rigid-motion part), which moves the
        centre of a fit without a prior target (the CLI's, x - H^-1 g) by up
        to 0.27 mAng in a bond. With the response, two CLI fits (formyl
        fluoride, fluoroethane) moved up to 0.14 mAng in a bond; timed
        through the CLI, formyl fluoride no slower and fluoroethane 4.5%
        (its repeats differ by 4%). On since D-164 (the user's call; D-59
        had flagged it). A Cartesian-mode fit with a prior target uses
        neither gradient (the prior takes H (x - target) in their place).
        The Hessian itself still has no grid response (see D-55).
        """
        energy, grad = self._energy_gradient(coords_ang, grid_response=True)
        return GradientResult(energy=energy, gradient_bohr=grad)

    def run_hessian(self, coords_ang) -> HessianResult:
        if self.correlated:
            return self._fd_hessian(coords_ang)
        mf = self._mean_field(coords_ang)
        gm = mf.nuc_grad_method()
        if self.is_dft:
            gm.grid_response = True                   # as run_gradient (D-164)
        grad = gm.kernel()
        hess = mf.Hessian().kernel()                  # (N, N, 3, 3) Hartree/Bohr^2
        n = len(self.elems)
        hess_flat = np.asarray(hess, dtype=float).transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
        return HessianResult(
            energy=float(mf.e_tot),
            gradient_bohr=np.asarray(grad, dtype=float).ravel(),
            hessian_bohr=0.5 * (hess_flat + hess_flat.T),
        )

    def run_hessians(self, coords_list, workers: int = 2) -> list:
        """Hessians at several geometries, ``workers`` at a time in separate
        processes (opt-in hessian_workers, T-181; the normal-mode cubic's
        displaced Hessians reach it through build_correction_table_from_hessian's
        hessian_map).

        The threads this process would use (pyscf.lib.num_threads) are split
        evenly between the workers. Measured on 4 CPUs, B3LYP/6-31G(d) benzene:
        one Hessian 174 s at 4 threads, two at once at 2 threads each 227-232 s
        (116 s per Hessian), four at 1 thread 471-526 s -- pyscf's threads stop
        paying past two here, separate processes do not.

        Every SCF starts from this backend's current density (the last geometry
        it converged, normally the reference point the steps are taken from),
        so each result is the same whichever worker computes it; the sequential
        path instead chains each guess from the geometry before, so the two
        agree to SCF convergence, not to the last digit. This backend's own
        state (density, cached mean field) is left as it was. Any worker that
        fails raises, with the end of its output.
        """
        import json
        import os
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        from pyscf import lib

        geoms = [np.asarray(c, dtype=float).reshape(len(self.elems), 3) for c in coords_list]
        if not geoms:
            return []
        n_work, threads = _worker_split(len(geoms), workers)
        spec = {"elems": list(self.elems), "method": self.method, "basis": self.basis,
                "charge": self.charge, "multiplicity": self.spin + 1,
                "frozen_core": self.frozen_core, "scf_conv_tol": self.scf_conv_tol}
        dm0 = self._last_dm
        root = str(Path(__file__).resolve().parent.parent)
        worker = str(Path(__file__).resolve().parent / "pyscf_hessian_worker.py")
        flags = ["-I"] if sys.flags.isolated else []
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), QUANTIZE_HESSIAN_PARENT=str(os.getpid()))
        chunks = [list(range(w, len(geoms), n_work)) for w in range(n_work)]
        results = [None] * len(geoms)
        with tempfile.TemporaryDirectory(prefix="quantize_hess_") as tmp:
            procs = []
            failed = []
            try:
                for w, idx in enumerate(chunks):
                    job = os.path.join(tmp, f"job_{w}.npz")
                    out = os.path.join(tmp, f"out_{w}.npz")
                    np.savez(job, spec=np.array(json.dumps(spec)),
                             dm0=np.asarray(dm0, dtype=float) if dm0 is not None else np.zeros(0),
                             has_dm0=np.bool_(dm0 is not None),
                             coords=np.asarray([geoms[i] for i in idx]))
                    log = open(os.path.join(tmp, f"log_{w}.txt"), "w")
                    try:
                        p = subprocess.Popen([sys.executable, *flags, worker, root, job, out],
                                             stdout=log, stderr=subprocess.STDOUT, env=env)
                    except BaseException:
                        log.close()
                        raise
                    procs.append((p, log, out, idx, w))
                waited = [p.wait() for p, *_ in procs]
            except BaseException:
                # Interrupted (KeyboardInterrupt, an error while starting or
                # waiting): stop every worker started so far before leaving,
                # so none keeps computing.
                for p, *_ in procs:
                    if p.poll() is None:
                        p.kill()
                for p, *_ in procs:
                    p.wait()
                raise
            finally:
                for _, log, *_ in procs:
                    log.close()
            for (p, log, out, idx, w), rc in zip(procs, waited):
                if rc != 0 or not os.path.exists(out):
                    tail = Path(os.path.join(tmp, f"log_{w}.txt")).read_text()[-2000:]
                    failed.append(f"worker {w} (exit {rc}):\n{tail}")
                    continue
                z = np.load(out, allow_pickle=False)
                for k, i in enumerate(idx):
                    results[i] = HessianResult(energy=float(z["energy"][k]),
                                               gradient_bohr=np.array(z["gradient"][k]),
                                               hessian_bohr=np.array(z["hessian"][k]))
            if failed:
                raise RuntimeError("PySCF Hessian worker failed: " + "\n".join(failed))
        return results

    def _fd_hessian(self, coords_ang) -> HessianResult:
        """Central finite difference of the analytic gradient.

        6N gradient evaluations, which for a correlated method is the whole
        cost of the thing -- see this module's docstring for where that stops
        being affordable.

        The displacement is applied in Angstrom because that is the backend's
        coordinate unit, while the gradient comes back per Bohr, so the
        difference quotient carries one ANG_TO_BOHR to land in Hartree/Bohr^2.
        The result is symmetrised: the two halves differ only by
        finite-difference noise, and averaging them is the cheapest way to stop
        that noise reaching the normal-mode analysis as an asymmetry it will
        otherwise interpret as an imaginary frequency.
        """
        from backend.quantum import ANG_TO_BOHR

        coords = np.asarray(coords_ang, dtype=float)
        n3 = coords.size
        step_ang = _FD_STEP_BOHR / ANG_TO_BOHR

        # Every gradient in this sweep is about to be differenced, including
        # the reference one, so the cached mean field from a looser setting is
        # not reusable. Clear it rather than silently differencing a mixture.
        was_tight = self._tight
        self._tight = True
        if not was_tight:
            self._cache = {}
            self._last_dm = None
            self._mf_origin = self._replay = None
        try:
            return self._fd_hessian_inner(coords, n3, step_ang)
        finally:
            self._tight = was_tight
            if not was_tight:
                self._cache = {}
                self._last_dm = None
                self._mf_origin = self._replay = None

    def _fd_hessian_inner(self, coords, n3, step_ang) -> HessianResult:
        from backend.quantum import ANG_TO_BOHR

        energy, grad0 = self._energy_gradient(coords)
        hess = np.zeros((n3, n3))
        flat = coords.ravel().copy()
        for i in range(n3):
            plus = flat.copy();  plus[i] += step_ang
            minus = flat.copy(); minus[i] -= step_ang
            _, gp = self._energy_gradient(plus.reshape(coords.shape))
            _, gm = self._energy_gradient(minus.reshape(coords.shape))
            hess[i] = (gp - gm) / (2.0 * step_ang) / ANG_TO_BOHR

        # The displaced geometries evicted the reference point from the cache,
        # so restore it: the caller usually asks for the gradient next.
        self._mean_field(coords)
        return HessianResult(
            energy=energy,
            gradient_bohr=grad0,
            hessian_bohr=0.5 * (hess + hess.T),
        )

    # ── Convenience for the "theory alone" leg ───────────────────────────────

    def optimise(self, coords_ang, max_steps: int = 200, gtol: float = 2e-5,
                 max_displacement_ang: float = _OPT_MAX_DISPLACEMENT_ANG):
        """Relax the geometry on the PES alone, with no experimental input.

        L-BFGS-B on Cartesians using the analytic gradient. PySCF's own driver
        needs geomeTRIC, which has no wheel here, and for a rigid aromatic this
        converges perfectly well without one.

        EVERY COORDINATE IS BOXED, and that is not cosmetic. L-BFGS-B's first
        trial step is a plain gradient step with no curvature information, and
        with a large initial gradient it can overshoot enormously. Measured on
        ozone at CCSD(T)/cc-pVDZ: step 0 at r = 1.233 Ang, step 1 at
        r = 2.215 Ang with the angle collapsed from 120 to 85 degrees -- a
        nearly dissociated molecule. CCSD does not converge there, the backend
        raised, and the whole benchmark run died on its second energy
        evaluation.

        A box of ``max_displacement_ang`` around the STARTING geometry is
        enough to stop that. It costs nothing in practice because a geometry
        optimisation from a sensible guess moves atoms by hundredths of an
        Angstrom, not tenths; ozone's MP2 optimisation travels 0.038 Ang per
        atom at most. A bound that is actually reached means the guess was
        wrong or the surface is not what was expected, so it is reported rather
        than silently returned.

        A DFT optimisation runs on the gradient WITH the grid-weight response,
        the exact derivative of the energy it minimises. pyscf leaves that term
        out by default, and without it L-BFGS-B's line search stops on its
        energy tolerance wherever the energy stops falling: the B3LYP/6-31G(d)
        benchmark geometries were left at |g| up to 3.2e-4 Ha/Ang against a
        gtol of 2e-5, bonds up to 0.24 mAng from the energy's minimum
        (decisions D-57); with it all twelve converge (regenerated at the
        default gtol: <= 2.0e-5 Ha/Ang), and formyl fluoride's bonds come
        out nearer a converged grid's (0.093 -> 0.052 mAng RMS). A gradient
        costs about the same; an optimisation takes about twice as many
        (vinyl fluoride: 109 evaluations against 58).

        The result's convergence is checked, not assumed: ``last_optimise``
        records the stop reason, iterations and final |g| (Ha/Ang, the
        largest component), and a run that ended above gtol is reported.

        This matters more the more expensive the method. An excursion to a
        dissociated geometry wastes one SCF at HF and can waste minutes, or
        fail outright, at CCSD(T) -- which is exactly where robustness is worth
        most.
        """
        from scipy.optimize import minimize

        from backend.quantum import ANG_TO_BOHR

        start = np.asarray(coords_ang, dtype=float)
        shape = start.shape
        x0 = start.ravel()

        grid_response = bool(self.is_dft)

        def fun(flat):
            energy, grad_bohr = self._energy_gradient(flat.reshape(shape),
                                                      grid_response=grid_response)
            # Hartree/Bohr -> Hartree/Angstrom
            return energy, grad_bohr * ANG_TO_BOHR

        d = abs(float(max_displacement_ang))
        bounds = [(v - d, v + d) for v in x0] if d > 0 else None

        sol = minimize(
            fun, x0, jac=True, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": max_steps, "gtol": gtol, "ftol": 1e-14},
        )
        if bounds is not None:
            hit = np.abs(sol.x - x0) > d - 1e-9
            if np.any(hit):
                print(f"  [optimise] WARNING: {int(np.sum(hit))} of {x0.size} "
                      f"coordinates reached the +/-{d} Ang step bound, so this "
                      f"geometry is at the edge of the trust region rather "
                      f"than at a stationary point. The starting guess is "
                      f"probably wrong for this level of theory.", flush=True)
        g_max = float(np.abs(np.asarray(sol.jac, dtype=float)).max())
        converged = g_max <= float(gtol)
        self.last_optimise = {"message": str(sol.message), "iterations": int(sol.nit),
                              "g_max_ha_per_ang": g_max, "gtol": float(gtol),
                              "grid_response": grid_response, "converged": converged}
        if not converged:
            print(f"  [optimise] WARNING: the optimisation did not converge: "
                  f"|g| {g_max:.1e} Ha/Ang against gtol {float(gtol):.1e} after "
                  f"{int(sol.nit)} iterations ({sol.message}).", flush=True)
        return sol.x.reshape(shape)
