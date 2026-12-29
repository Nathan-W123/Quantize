"""
SVD subspace optimizer for hybrid spectroscopic / quantum structure determination.

Operates in any parameter space p (Cartesian x or internal q):

  Cartesian mode (coordinate_mode="cartesian"):
    J  : (3k × 3N)   stacked rotational-constant Jacobian [MHz/Å]
    p  : (3N,)        Cartesian coordinates [Å]
    dp : (3N,)        Cartesian step returned by step()

  Internal-coordinate mode (coordinate_mode="internal"):
    J  : (3k × n_q)  spectral Jacobian in internal-coordinate space [MHz/Å or MHz/rad]
    p  : (n_q,)       internal coordinates [Å, rad]
    dp : (n_q,)       internal-coordinate step returned by step()
    The caller is responsible for converting dp → dx via apply_internal_step().

Decomposes J to separate:
  Range space  — parameter directions that move rotational constants;
                 the experimental step Δp_range drives these toward observed values.
  Null space   — parameter directions invisible to rotational constants;
                 the quantum step Δp_null performs damped-Newton energy minimisation
                 here, governed entirely by the QC gradient and Hessian.

Combined step:  Δp = Δp_range + Δp_null  (clipped to trust radius).
"""

import numpy as np


#: Curvature below this fraction of the largest eigenvalue is a rigid mode,
#: not a vibration. The threshold has to be relative: translations and
#: rotations come out of a numerical Hessian at ~1e-8 Hartree/Ang^2, which
#: clears an absolute 1e-8 cut, and averaging those zeros into lam_bar
#: understates the typical curvature. Measured on water, two of the five
#: values that passed the old absolute cut were rigid modes, putting lam_bar
#: 1.67x too low and so making alpha_q 1.67x too weak -- the prior came out
#: 1.29x looser than the sigma_x the caller asked for.
_CURVATURE_FLOOR_REL = 1e-6


class SubspaceOptimizer:
    """
    Parameters
    ----------
    sv_threshold : float
        Rank cutoff: singular values below sv_threshold * σ_max are treated as
        null-space directions.  Default 1e-3.
    trust_radius : float
        Maximum allowed step norm in Angstroms.  Default 0.1 Å.
    lambda_damp : float
        Levenberg–Marquardt regularisation added to the null-space Hessian.
        Prevents blow-up when the Hessian has near-zero eigenvalues.  Default 1e-4.
    quantum_prior_sigma_ang : float or None
        Displacement, in Angstroms, over which the quantum surface is trusted —
        roughly the geometry error of the electronic-structure method. When set,
        it replaces the ``alpha_quantum`` heuristics with a calibrated weight
        that puts the quantum prior and the spectral chi-square on a common
        scale, so growing correction uncertainty genuinely returns authority to
        theory. Only meaningful with ``objective_mode="joint"``; the split
        objective hands each range-space direction entirely to the data.
        Default None (legacy heuristic behaviour).
    null_hessian_floor : float
        Eigenvalue floor applied to the projected null-space Hessian before
        the Newton solve.  Clips curvature that is numerically zero at the
        scale of the problem, preventing floating-point noise from producing a
        spuriously large null-space step.  Units match the Hessian eigenvalue
        units (energy / coordinate²); adjust if the optimizer is run at a very
        different scale (e.g. cm⁻¹/Ų vs. MHz/Ų).  Default 1e-8.
    """

    def __init__(
        self,
        sv_threshold=1e-3,
        sv_min_abs=0.0,
        trust_radius=0.1,
        null_trust_radius=None,
        lambda_damp=1e-4,
        objective_mode="split",
        isotropic_prior_sigma_ang=None,
        alpha_quantum=1.0,
        dynamic_quantum_weight=True,
        quantum_weight_beta=2.0,
        quantum_weight_min=0.25,
        quantum_weight_max=5.0,
        use_internal_preconditioner=False,
        null_hessian_floor=1e-8,
        quantum_prior_sigma_ang=None,
        match_prior_bond_widths=True,
    ):
        self.sv_threshold = sv_threshold
        self.sv_min_abs = max(0.0, float(sv_min_abs))
        self.trust_radius = trust_radius
        self.null_trust_radius = (
            float(null_trust_radius) if null_trust_radius is not None else 0.5 * float(trust_radius)
        )
        self.lambda_damp = lambda_damp
        self.null_hessian_floor = float(null_hessian_floor)
        self.objective_mode = objective_mode
        #: Width of a genuine per-coordinate Gaussian prior, in Angstrom. None
        #: disables it and leaves the curvature-weighted prior alone.
        self.isotropic_prior_sigma_ang = isotropic_prior_sigma_ang
        self.alpha_quantum = float(alpha_quantum)
        self.dynamic_quantum_weight = bool(dynamic_quantum_weight)
        self.quantum_weight_beta = float(quantum_weight_beta)
        self.quantum_weight_min = float(quantum_weight_min)
        self.quantum_weight_max = float(quantum_weight_max)
        self.use_internal_preconditioner = use_internal_preconditioner
        self.quantum_prior_sigma_ang = (
            None if quantum_prior_sigma_ang is None else float(quantum_prior_sigma_ang)
        )
        #: Set the calibrated weight so the prior's RMS bond-stretch width is
        #: sigma_x (decision D-170); False restores 1 / (1/2 lambda_bar sigma_x^2).
        #: See _calibrated_alpha_q.
        self.match_prior_bond_widths = bool(match_prior_bond_widths)
        #: Unit bond-stretch rows (n_bonds, 3N) at the geometry the Hessian was
        #: computed at, in the Hessian's frame; MolecularOptimizer sets them
        #: with each new Hessian. None: the lambda_bar formula is used.
        self.prior_bond_rows = None
        #: What the last calibrated weight was matched on (N46): matched,
        #: n_bonds, factor against the lambda_bar weight, reason when not.
        self.last_prior_weight_match = None

    # ── Decomposition ─────────────────────────────────────────────────────────

    def decompose(self, J):
        """
        Full SVD of J (3k × 3N).

        Returns
        -------
        U    : (3k, 3k)   left singular vectors
        s    : (min(3k,3N),)  singular values, descending
        Vt   : (3N, 3N)   right singular vectors (rows)
        rank : int         number of experimentally constrained directions
        """
        U, s, Vt = np.linalg.svd(J, full_matrices=True)
        # No rows (every spectral row dropped, as a diverged fit can leave
        # it) has no singular values: rank 0, not an IndexError.
        if s.size and s[0] > 0:
            cutoff = max(self.sv_threshold * s[0], self.sv_min_abs)
            rank = int(np.sum(s > cutoff))
        else:
            rank = 0
        return U, s, Vt, rank

    # ── Range-space step (experimental) ──────────────────────────────────────

    def range_step(self, U, s, Vt, rank, residual):
        """
        Least-squares step in the experimental range space.

        Δp_range = V_r Σ_r⁻¹ U_r^T Δν

        Parameters
        ----------
        residual : (m,)   observed − calculated [observable units]

        Returns
        -------
        dp_range : (n_p,)  parameter step in range space
        """
        if rank == 0:
            return np.zeros(Vt.shape[1])
        s_r = s[:rank]
        U_r = U[:, :rank]    # (3k, rank)
        V_r = Vt[:rank].T    # (3N, rank)
        return V_r @ (U_r.T @ residual / s_r)

    # ── Null-space step (quantum) ─────────────────────────────────────────────

    def null_step(self, Vt, rank, gradient, hessian):
        """
        Damped-Newton step in the quantum null space.

        Δp_null = −V_⊥ (V_⊥^T H V_⊥ + λI)⁻¹ V_⊥^T g

        Parameters
        ----------
        gradient : (n_p,)      energy gradient in parameter space
        hessian  : (n_p, n_p)  energy Hessian in parameter space

        Returns
        -------
        dp_null : (n_p,)  parameter step in null space
        """
        n = Vt.shape[1]
        if rank >= n:
            return np.zeros(n)
        V_null = Vt[rank:].T                             # (3N, 3N−rank)
        g_null = V_null.T @ gradient                     # (3N−rank,)
        H_null = V_null.T @ hessian @ V_null             # (3N−rank, 3N−rank)
        # Stabilize indefinite/near-singular null-space curvature.
        evals, evecs = np.linalg.eigh(H_null)
        evals = np.maximum(evals, self.null_hessian_floor)
        H_null_spd = evecs @ np.diag(evals) @ evecs.T
        H_reg  = H_null_spd + self.lambda_damp * np.eye(H_null.shape[0])
        dq     = np.linalg.solve(H_reg, -g_null)
        return V_null @ dq

    # ── Combined step ─────────────────────────────────────────────────────────

    def _apply_internal_preconditioner(self, dx, B):
        if B is None or B.size == 0:
            return dx
        BBt = B @ B.T
        reg = 1e-8 * np.eye(BBt.shape[0])
        q = np.linalg.solve(BBt + reg, B @ dx)
        return B.T @ q

    def _spd_hessian(self, hessian):
        """Floor the Hessian's eigenvalues so the prior can only pull, never push.

        The prior term alpha_q*H is a quadratic model of the quantum surface
        around the current geometry. Along an eigenvector with negative
        curvature that model is an inverted parabola, and solving with it moves
        *away* from the quantum minimum -- the prior becomes repulsive in
        exactly the directions where the surface is least trustworthy.

        This is not hypothetical. The hybrid sits off theory's minimum by
        construction, and the Cartesian Hessian is only free of rotational
        curvature *at* a stationary point; away from one it is indefinite, with
        the negative eigenvalues lying almost entirely (measured overlap 0.985)
        in the translation/rotation block. `null_step` has always floored its
        projected Hessian for this reason; the joint step needs it too, and now
        more, since it is the default.

        The floor is relative to the largest eigenvalue, so it carries the
        Hessian's units and holds up across the many orders of magnitude these
        problems span.
        """
        H = np.asarray(hessian, dtype=float)
        H = 0.5 * (H + H.T)
        evals, evecs = np.linalg.eigh(H)
        if evals.size == 0:
            return H
        scale = float(np.max(np.abs(evals)))
        if not np.isfinite(scale) or scale <= 0.0:
            return H
        floor = self.null_hessian_floor * scale
        if float(evals.min()) >= floor:
            return H
        return evecs @ np.diag(np.maximum(evals, floor)) @ evecs.T

    def _joint_step(self, J, residual, gradient, hessian, alpha_q,
                    prior_displacement=None, curvature_correction=None,
                    subspace=None):
        """MAP step: (JᵀJ + α_q H + P + λI + K) dp = Jᵀr − α_q g − P (x − x_target).

        ``subspace`` (S, n_p x k), when given, restricts the step to
        dp = S y and solves the same quadratic model over y alone:
        (Sᵀ M S) y = Sᵀ b, with M and b the full system above. With a point
        group imposed the caller passes the group's symmetric directions
        (MolecularOptimizer.symmetric_subspace_step). Solving over every
        direction and then symmetrising stops where the symmetric part of
        M⁻¹ b vanishes, not where the symmetric part of the gradient does,
        and the two differ whenever an isotopologue breaks the group: pyridine
        with its [2-13C] and [2-2H] species stopped 0.027 posterior widths
        (0.22 mA) from its own optimum, and 16 of 16 bootstrap refits stopped
        0.19-0.89 widths away and were refused (D-479).

        Unlike the split step this has no hard range/null partition, so the
        quantum surface retains influence over every direction in proportion to
        its curvature and the spectral block's weight. That is what lets the
        result fall back toward theory as the spectral targets lose credibility.

        ``curvature_correction`` (K) is the spectral curvature JᵀJ misses along
        the directions the Gauss-Newton check flags
        (MolecularOptimizer._step_curvature_correction), in this step's
        parameters. It is added after the eigenvalue floor and outside the
        damping's scale, so it changes neither: added before the floor it
        also lifted the floor and inflated the damping (T-65).
        """
        JTJ = J.T @ J
        rhs = J.T @ residual - alpha_q * gradient
        prior = alpha_q * self._spd_hessian(hessian)

        # Isotropic prior precision, P = I / sigma_x^2.
        #
        # sigma_x is documented as the displacement over which the level of
        # theory is trusted, but alpha_q H is not that prior -- it is a
        # curvature-weighted one, which asserts the theory is more reliable
        # along stiff directions. The two differ most exactly where it
        # matters: a coordinate the rotational constants barely see.
        #
        # Measured on acetyl fluoride, whose C1-C2 stretch joins two heavy
        # atoms near the centre of mass and so hardly moves the moments of
        # inertia: four of its five bonds come out at 2.46 mA RMS while C1-C2
        # runs to -18.49, because the fit is free to push the direction it
        # cannot see in order to satisfy the ones it can. chi-square per degree
        # of freedom is 0.83, so nothing internal flags it -- the data is
        # self-consistent and simply wrong about that bond.
        #
        # MEASURED, AND IT DOES NOT WORK ON THIS SET. On acetyl fluoride,
        # switching it on moved C1-C2 from -18.49 to -19.51 mA and the other
        # four bonds from 2.46 to 4.12: worse in both places. Two reasons, and
        # together they close the idea off rather than invite tuning.
        #
        # The prior's own C1-C2 is -8.11 mA out, so a perfect pin caps the bond
        # at 8 mA of error, not zero -- the offsets never corrected it because
        # C-C was the one bond class whose calibration had mixed signs (mean
        # -11.75 mA over -18.8 to +4.1, where every other class was unanimous).
        # And it cannot reach even that: acetyl fluoride's A constants carry
        # sigma_eff of 0.5-2.8 MHz, putting the data's precision along C1-C2 at
        # 1e4-1e5 per Angstrom squared against this term's 2.7e4. Tightening
        # sigma_x enough to win would assert the prior is good to about 2 mA
        # when it measurably is not.
        #
        # Left in, off by default, because the formulation is right even though
        # the numbers here are not: that bond is an information limit, and a
        # calibration set large enough to give C-C a trustworthy offset would
        # change the first reason.
        #
        # A genuine Gaussian prior of width sigma_x per coordinate has
        # precision 1/sigma_x^2 and is added directly, not through alpha_q:
        # J is already sigma-normalised, so a displacement of sigma_x costs
        # exactly one chi-square unit, which is the same convention alpha_q is
        # calibrated to. It is negligible wherever the data is informative --
        # measured, the spectral precision there is two to three orders larger
        # -- and competitive only in the directions that have nothing else
        # holding them.
        if (self.isotropic_prior_sigma_ang is not None
                and prior_displacement is not None):
            sig = float(self.isotropic_prior_sigma_ang)
            if sig > 0.0:
                p_iso = 1.0 / (sig * sig)
                disp = np.asarray(prior_displacement, dtype=float).ravel()
                if disp.size == JTJ.shape[0]:
                    prior = prior + p_iso * np.eye(JTJ.shape[0])
                    rhs = rhs - p_iso * disp
        A = JTJ + prior
        n = max(A.shape[0], 1)
        # lambda_damp is a dimensionless relative damping. An absolute constant
        # cannot regularise this matrix: ‖JᵀJ‖ carries the units of the
        # observables over the parameters and the 1/sigma² weighting, so it
        # ranges over many orders of magnitude between problems, and a fixed
        # 1e-4 is silently negligible against it.
        #
        # It must be scaled by the PRIOR block, not by ‖A‖. ‖A‖ is dominated by
        # the data block wherever the data is informative, and using it sets the
        # damping from the data's magnitude everywhere -- including directions
        # the data cannot see at all. In those directions the equation reduces to
        # (alpha_q*H + lambda*I) dp = -alpha_q*g, so a lambda carrying the data's
        # scale swamps the prior and the step is decided by regularisation rather
        # than by the quantum surface. With tight sigma on the observations that
        # factor reaches ~500, which silently disables the theory half of the
        # hybrid exactly where it is the only source of information.
        #
        # Scaling by the prior is also sufficient to regularise: the six rigid
        # modes are null in JᵀJ and in H alike, and both Jᵀr and g are orthogonal
        # to them, so any positive lambda resolves that singularity. Jᵀr is
        # orthogonal to them only because the Cartesian caller removes the
        # rigid part of J (MolecularOptimizer._rigid_free_jacobian): with
        # nothing but lambda and the eigenvalue floor holding these directions,
        # a finite-difference Jacobian's leak of 1.5e-5 into them made
        # fluoroacetylene's steps 95% rigid (T-38).
        scale = np.linalg.norm(prior) / n
        if not np.isfinite(scale) or scale <= 0.0:
            scale = np.linalg.norm(A) / n
        if not np.isfinite(scale) or scale <= 0.0:
            scale = 1.0
        A = A + self.lambda_damp * scale * np.eye(A.shape[0])
        if curvature_correction is not None and np.shape(curvature_correction) == A.shape:
            A = A + np.asarray(curvature_correction, dtype=float)
        if subspace is not None:
            S = np.asarray(subspace, dtype=float)
            if S.ndim != 2 or S.shape[0] != A.shape[0]:
                raise ValueError(f"subspace must have {A.shape[0]} rows, got shape {S.shape}")
            if S.shape[1] == 0:
                return np.zeros(A.shape[0])
            A_s = S.T @ A @ S
            rhs_s = S.T @ rhs
            try:
                y = np.linalg.solve(A_s, rhs_s)
            except np.linalg.LinAlgError:
                y = np.linalg.pinv(A_s) @ rhs_s
            return S @ y
        try:
            return np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            # H carries six zero modes (translations/rotations), so A can still
            # be singular to working precision.
            return np.linalg.pinv(A) @ rhs

    def effective_quantum_weight(self, J, rank, hessian=None):
        """Weight the quantum block actually carries in the objective.

        Public because anything that reports on the fit -- a covariance, a
        posterior, a log-probability -- has to weight the two halves the same
        way the step did. Reading ``alpha_quantum`` directly gives the legacy
        heuristic, which is not what the joint objective minimises whenever
        ``quantum_prior_sigma_ang`` is set (the default), so a covariance built
        from it would describe a different problem than the one that was solved.
        """
        return self._effective_quantum_weight(J, rank, hessian=hessian)

    def _effective_quantum_weight(self, J, rank, hessian=None):
        """
        Dynamic quantum dominance factor.
        Stronger when spectral constraints are sparse relative to coordinate space.

        When ``quantum_prior_sigma_ang`` is set, alpha_q is instead derived from
        it and ignores the heuristics below — see :meth:`_calibrated_alpha_q`.
        """
        if self.quantum_prior_sigma_ang is not None and hessian is not None:
            return self._calibrated_alpha_q(hessian)
        if not self.dynamic_quantum_weight:
            return self.alpha_quantum
        n_params = max(1, J.shape[1])  # 3N coordinates
        rank_frac = float(rank) / float(n_params)
        scale = 1.0 + self.quantum_weight_beta * max(0.0, 1.0 - rank_frac)
        alpha_eff = self.alpha_quantum * scale
        return float(np.clip(alpha_eff, self.quantum_weight_min, self.quantum_weight_max))

    def _calibrated_alpha_q(self, hessian):
        """Put the quantum prior on the same statistical footing as the data.

        The spectral block is a sum of squared sigma-normalised residuals, so it
        is dimensionless. The quantum block is an energy. Adding them with
        alpha_quantum = 1.0 compares a chi-square to Hartrees, and the spectral
        side wins by whatever factor the units happen to produce — for water
        about 3e5, irrespective of how uncertain the targets are. That is why an
        honest sigma cannot hand authority back to theory on its own.

        Reading the quantum term as a Gaussian prior on geometry centred at the
        theory minimum, E ~ 1/2 dp^T H dp, one prior standard deviation must cost
        1/2 chi-square units. With sigma_x the displacement over which the theory
        surface is trusted and lambda_bar a typical curvature,

            E_scale = 1/2 * lambda_bar * sigma_x^2,   alpha_q = 1 / E_scale

        so alpha_quantum becomes an interpretable statement about how good the
        electronic structure method is, in Angstroms.

        BOND WIDTHS EQUAL SIGMA_X (match_prior_bond_widths, the default; D-170).
        sigma_x is the level's typical bond error, but the prior the formula
        above sets is tighter along bonds, which are stiffer than the typical
        mode: the prior's RMS bond width sqrt(b^T (alpha_q H)^+ b) came out
        0.77 sigma_x at HF/6-31G and 0.65 sigma_x at B3LYP/6-31G(d) on the nine
        benchmark molecules (0.59-1.03 by molecule; scratchpad t82/
        implied_width.py). With the bond rows set, alpha_q is chosen so that
        the mean over bonds of b^T (alpha_q H)^+ b is sigma_x^2:

            alpha_q = mean_b(b^T H^+ b) / sigma_x^2

        (lambda_bar cancels), H^+ taken over the same positive-curvature
        subspace lambda_bar averages. Nothing is fitted: each molecule's factor
        comes from its own Hessian and connectivity.
        """
        H = 0.5 * (hessian + hessian.T)
        rows = self.prior_bond_rows
        if not self.match_prior_bond_widths:
            why = "the match is off (match_prior_bond_widths: false)"
        elif rows is None or rows.ndim != 2 or rows.shape[0] == 0:
            why = "no covalent bond at the Hessian's geometry"
        elif rows.shape[1] != H.shape[0]:
            why = "the bond rows do not fit this Hessian"
        else:
            why = None
        use_bonds = why is None
        if use_bonds:
            evals, evecs = np.linalg.eigh(H)
        else:
            evals = np.linalg.eigvalsh(H)
        keep = evals > _CURVATURE_FLOOR_REL * max(float(np.max(np.abs(evals))), 1.0)
        positive = evals[keep]
        self.last_prior_weight_match = {"matched": False, "n_bonds": 0, "factor": None,
                                        "reason": why}
        if positive.size == 0:
            self.last_prior_weight_match["reason"] = "no positive curvature"
            return self.alpha_quantum
        sigma_x = float(self.quantum_prior_sigma_ang)
        lam_bar = float(np.mean(positive))
        e_scale = 0.5 * lam_bar * sigma_x * sigma_x
        alpha_lam = None if e_scale <= 0.0 else float(self.alpha_quantum / e_scale)
        if use_bonds:
            proj = rows @ evecs[:, keep]
            mean_var = float(np.mean(np.sum(proj * proj / positive, axis=1)))
            if mean_var > 0.0 and sigma_x > 0.0:
                alpha = float(self.alpha_quantum * mean_var / (sigma_x * sigma_x))
                self.last_prior_weight_match = {
                    "matched": True, "n_bonds": int(rows.shape[0]),
                    "factor": None if alpha_lam is None else alpha / alpha_lam,
                    "reason": None}
                return alpha
            self.last_prior_weight_match["reason"] = "no positive curvature along the bonds"
        if alpha_lam is None:
            return self.alpha_quantum
        return alpha_lam

    def step(self, J, residual, gradient, hessian, B=None,
             prior_displacement=None, weight_hessian=None,
             curvature_correction=None, subspace=None):
        """
        Full hybrid step in whatever parameter space J is defined over.

        ``weight_hessian`` is the Hessian the calibrated quantum weight is
        taken from, when that is not ``hessian`` itself. Internal-coordinate
        mode passes the projected CARTESIAN Hessian here: alpha_q converts an
        energy into chi-square units through sigma_x, which is in Angstrom,
        so its typical curvature has to be in Hartree/Angstrom^2. The q-space
        Hessian mixes Hartree/Angstrom^2 with Hartree/rad^2, and its mean
        positive eigenvalue is not even continuous in the geometry: on formyl
        fluoride it gave alpha_q = 3438, 76 and 1.4 at 0, 1e-4 and 1e-3
        Angstrom out of plane, where the Cartesian one stays at 1911-1931.

        Parameters
        ----------
        J        : (m, n_p)  stacked Jacobian [observable / parameter unit]
                   Cartesian mode: (3k, 3N) in MHz/Å
                   Internal mode : (3k, n_q) in MHz/Å or MHz/rad
        residual : (m,)     observed − calculated [same observable unit]
        gradient : (n_p,)   energy gradient in parameter space
                   Cartesian: Hartree/Å;  Internal: already transformed via B+^T gx
        hessian  : (n_p, n_p) energy Hessian in parameter space
                   Cartesian: Hartree/Ų; Internal: B+^T Hx B+
        subspace : (n_p, k) or None  directions the joint step is restricted
                   to (see _joint_step); the split step does not take one.

        Returns
        -------
        dp          : (n_p,)  parameter step (trust-radius clipped)
                      Cartesian mode: Cartesian step dx [Å]
                      Internal mode : internal step dq [Å, rad] — caller back-transforms
        rank        : int     SVD rank
        s           : array   full singular-value spectrum
        alpha_q_eff : float   effective quantum weight used
        Vt          : (n_p, n_p) right singular vectors (reuse to avoid recomputing SVD)
        """
        U, s, Vt, rank = self.decompose(J)
        alpha_q_eff = self._effective_quantum_weight(
            J, rank, hessian=hessian if weight_hessian is None else weight_hessian)
        if self.objective_mode == "joint":
            dp = self._joint_step(J, residual, gradient, hessian, alpha_q_eff,
                                  prior_displacement=prior_displacement,
                                  curvature_correction=curvature_correction,
                                  subspace=subspace)
        else:
            if subspace is not None:
                raise ValueError("a restricted step (subspace) is for the joint objective only")
            dp_range = self.range_step(U, s, Vt, rank, residual)
            dp_null = self.null_step(Vt, rank, gradient, hessian)
            # Numerical safeguard: keep quantum correction strictly in J-null space.
            dp_null = self.null_projector(Vt, rank) @ dp_null
            dp_null = alpha_q_eff * dp_null
            # The null step is part of the whole step, so its cap is never
            # above the whole step's. With the whole radius set below the
            # null one (only when null_trust_radius is given explicitly: left
            # unset it is half the whole radius, and autoconfig, the
            # guardrails and adapt_lambda scale both alike), the scaled null
            # step filled the whole step and cutting that to the radius cut
            # the range step with it, 500x at 1e-4 A: split water zigzagged at
            # the cap without fitting the data, and its refits passed a
            # restart 4.5-8.6 posterior widths short of where the fit
            # converges. It does not make a small radius safe: isocyanic acid
            # (HF/6-31G, split, whole 1e-3 A) still stops on the plateau rule
            # 100 MHz from its data, against 2.4 MHz at the default radii.
            null_cap = min(float(self.null_trust_radius), float(self.trust_radius))
            null_norm = np.linalg.norm(dp_null)
            if null_norm > null_cap:
                dp_null *= null_cap / null_norm
            dp = dp_range + dp_null

        if self.use_internal_preconditioner:
            dp = self._apply_internal_preconditioner(dp, B)

        norm = np.linalg.norm(dp)
        if norm > self.trust_radius:
            dp *= self.trust_radius / norm

        return dp, rank, s, alpha_q_eff, Vt

    def adapt_lambda(self, accepted, min_lambda=1e-8, max_lambda=1e2):
        """
        Simple trust-style damping adaptation: reduce lambda when step is accepted,
        increase when rejected/no progress.
        """
        if accepted:
            self.lambda_damp = max(min_lambda, self.lambda_damp * 0.5)
        else:
            self.lambda_damp = min(max_lambda, self.lambda_damp * 2.0)
            self.trust_radius = max(1e-4, self.trust_radius * 0.5)
            self.null_trust_radius = max(1e-4, self.null_trust_radius * 0.5)

    # ── Projectors (diagnostic / master use) ─────────────────────────────────

    @staticmethod
    def null_projector(Vt, rank):
        """P_null = I − V_r V_r^T  —  projects onto null space of J."""
        n = Vt.shape[1]
        V_r = Vt[:rank].T
        return np.eye(n) - V_r @ V_r.T

    @staticmethod
    def range_projector(Vt, rank):
        """P_range = V_r V_r^T  —  projects onto range space of J."""
        V_r = Vt[:rank].T
        return V_r @ V_r.T
