"""Do the five accuracy upgrades actually make the numbers better?

Four things were identified as missing from the engine and are implemented
here; this script switches each on and measures, on the same molecules, at the
same level of theory, against the same references as the existing mixed-
estimation benchmark, so the answer is a delta and not an anecdote.

    offsets  bond-class offsets on the quantum prior      backend.spectral.bond_offsets
    elec     electronic (rotational g-tensor) correction  backend.spectral.electronic_g
    lam      large-amplitude modes carried as sigma       harmonic_alpha.lam_freq_cm
    corr     VPT2 corrections at a level of their own     hessian_fn at another level

Each configuration reports all three legs -- theory alone, mixed estimation,
hybrid -- because two of these upgrades (offsets, corr) change the inputs every
method sees, so they should move the baselines too. An upgrade that improved
only the hybrid would be suspicious.

Leave-one-out
-------------
The offsets are measured on the benchmark molecules, so scoring a molecule with
an offset table that saw it is circular. Every molecule is corrected using
offsets pooled from the *other* molecules only, and a bond class with no other
member is left uncorrected. That makes the reported gain a lower bound on what
a table calibrated on an external set would give, and never an artefact.

The pool also holds nine calibration-only references
(dev.monofluoro_references.CALIBRATION_ONLY, each with an r_e or r_e^SE inside
the 0.5 mA bar). They are measured, never fitted or scored. Methyl chloride,
hydrogen cyanide and hydrogen peroxide give C-Cl, C-N, O-H and O-O -- each
seen in one scored molecule -- a second member; six C-S molecules (Penocchio
et al. 2016: thiirane, thioketene, three thiadiazoles, isothiocyanic acid;
CALIBRATION_CS) give C-S, which no scored molecule has, its only members. An
entry is left out at a level whose minimum is a different conformer (HF/6-31G
puts H2O2 trans-planar and isothiocyanic acid linear). N-H still has one
member. calibration=scored runs the earlier pool, into its own results
file.

    python scripts/accuracy_upgrades_benchmark.py [method=hf] [basis=6-31g]
                                                  [configs=base,offsets,all]
                                                  [calibration=extended|scored]
                                                  [scored=benchmark|validation]
                                                  [molecule_key ...]

Validation set
--------------
scored=validation scores dev.validation_references.VALIDATION_SET instead of the
nine: molecules with a semi-experimental equilibrium structure inside the
0.5 mA bar that no default or calibration here has seen (D-154). Their offsets
come from the whole pool above, since none of them is in it, so a bond class
the pool lacks (C-S, O-S) is left uncorrected. Rows go to
accuracy_upgrades_<level>[_calscored]_validation.json and never share a file,
or a summary table, with the nine; ``--table scored=validation`` prints theirs.
(Not ``set=``: scripts/monofluoro_benchmark.py, imported here, reads that from
the command line itself.)

What each offset was pooled from
--------------------------------
A bond class is an element pair, so a bond can take its offset from bonds of
another kind (backlog N41: pyrimidine's aromatic C-N from isocyanic acid's N=C
and hydrogen cyanide's C#N). Every offsets row therefore carries
``offsets_class_diagnostic``, from
backend.spectral.bond_offsets.leave_one_out_class_diagnostic: per class
applied to the molecule, how many bonds the offset averaged and the range of
their theory lengths, and per bond of the molecule its own theory length, its
distance from the nearest and furthest of those members, how many lie within
the tolerance, and whether none does. Each bond with none prints one line
starting ``[offsets] <molecule key> <bond> (<class>)`` before the molecule's
fits (wording in class_diagnostic_warnings). It is a record only: no offset,
prior or fit changes.

Shape of each answer
--------------------
The scores average symmetry-equivalent internal coordinates, so a structure
can score well with the wrong shape: the offsets answers for pyrimidine,
thiophene and thiazole came out puckered 0.04-0.19 A out of plane (T-118),
unseen by every score and by ``bond_pair_spread_ma``. Every row therefore
carries ``shape`` (shape_fields): for the prior, the ME answer and the hybrid
answer, the aligned Cartesian RMSD to the reference (and to r_e where one is
published) and the point group the structure actually has, beside the theory
minimum's own group (both detected at SHAPE_SYMMETRY_TOL_ANG, 0.005 A). A
hybrid answer that lacks an operation of the theory minimum's group prints
``[SYMMETRY LOWERED <theory> -> <answer>]`` on its line.
A record only: no fit changes.

Results
-------
All-bond RMS in mA against the published references, each leg at its own best
configuration. Run ``--table`` to regenerate this from the cached JSON rather
than trusting the transcription; an earlier hand-assembled version of this
table had drifted from its own data, and its MEAN row did not reproduce from
the rows above it.

Scoring each leg independently matters. Picking one row per molecule -- the
configuration where the hybrid happens to do best -- lets the hybrid choose the
settings the other two are then scored under, and that alone moves the
mixed-estimation mean at RHF from 9.84 to 11.10 mA. The margins below are the
ones that survive giving every method its best case.

Regenerated 2026-11-21 from reports/accuracy_upgrades: RHF rows at ba67cfe,
which projects rigid motions out of the alpha term's Hessian (decisions D-52)
and imposes the translational sum rule on every Hessian the engine consumes
(D-55); B3LYP rows at 4614cd0, which also re-optimises the B3LYP theory
geometries on the energy's own gradient (D-57; it touches nothing at RHF).
Not run: `elec` and `all` (they need pyscf.prop), and at B3LYP the torsion and
offsets+torsion rows of fluoroethane and acetyl fluoride (a single scan
outlasts the 2-hour job limit):

                              RHF/6-31G             B3LYP/6-31G(d)
                         theory    ME  hybrid    theory    ME  hybrid
  vinyl fluoride           5.71  6.56    6.34      4.14  4.92    5.16
  acetyl fluoride          6.44  7.96    7.28      6.77  5.53    6.42
  fluoroethane            10.05  8.12    7.01      6.62  6.16    6.58
  formyl fluoride          9.28  7.08    7.15      3.92  0.98    2.40
  fluoroacetylene          4.96  4.53    4.36      3.27  3.32    2.07
  chlorofluoromethane      5.79  4.26    5.43     10.79  8.85    8.14
  water                    8.14  0.17    0.56      1.08  0.79    0.05
  ozone                   21.03  1.73    1.69      7.58  0.86    0.03
  isocyanic acid          22.10 48.17   18.04      3.53  4.76    2.93
  MEAN                    10.39  9.84    6.43      5.30  4.02    3.75

The hybrid is best of the three on 4/9 at RHF and 5/9 at B3LYP, beats mixed
estimation on 6/9 and 5/9 and theory alone on 7/9 and 8/9, and improves from
RHF to B3LYP on eight of nine molecules -- by a factor of 11 on water -- the
exception being chlorofluoromethane (5.43 -> 8.14) -- its bond offsets, not
the level: at B3LYP the C-Cl offset (methyl chloride's) under-corrects it by
12.8 mA and the C-F offset over-corrects by 5.85, a combination two Cl
isotopologues cannot see (scripts/archive/chlorofluoromethane_level_gap.py).
The
calibration pool (2026-11-20) moved the offset rows: chlorofluoromethane's C-Cl
and isocyanic acid's C-N now get a correction, which took their RHF offsets
hybrid from 20.14 and 21.62 to 5.42 and 8.14 (at b29cec3, 5.43 and 28.56;
below), but mixed estimation gains too and takes chlorofluoromethane and
formyl fluoride from the hybrid, which is why its win counts at RHF fell from
6/9 and 8/9.

Isocyanic acid's RHF offsets fit (also its offsets+bob, +defect, +cd, +track
and +torsion rows) used to sit near an edge: at 8.14 mA its first pass's
reduced chi-square was 3.47, under the 4.0 at which the chi-square rescale
re-weights the data, and at a threshold of 3.0 it read 13.48 (backlog N19).
That fit stood on a contaminated alpha: at the offset geometry the raw
Hessian's rotational block is not zero, and a 0.7% rotation leaking into the
H-N-C bend put alpha_B off by about 100 MHz. With rigid motions projected out
the same fit reads 28.56 mA at chi-square 1.85, which takes isocyanic acid's
best RHF hybrid row to track_direct's 18.04 and the RHF best-of hybrid mean
from 5.34 to 6.43, win counts unchanged. Off a stationary point the harmonic
force field is not unique, so that row depends on the recipe: an unweighted
Cartesian projection gives 23.20 and alpha taken at the stationary geometry
23.36. Isocyanic acid's track_direct, tracked off-stationary too, went from
22.13 to 18.04, and the offsets family's mixed-estimation leg from 59.78 to
54.34; every other RHF row moved by 0.09 mA or less on every leg, every B3LYP
row by 0.28 or less (isocyanic acid's offsets family: mixed estimation 5.67 ->
5.39, hybrid 3.71 -> 3.49). No reduced
chi-square of the rerun lies between 3 and 5, so no row is decided by the
threshold; on the low side only two B3LYP fits have checks between 1/5 and
1/3, water's base family (0.218) and ozone's offsets family (0.227), where the
extra refit stops at the row's model-error floor and moves it by < 1e-5 mA
(measured at thresholds 3.0 and 5.0 before D-52, at chi-squares within 1e-3;
the sum rule, D-55, leaves those checks where they were). Rechecked at
03e7d03 (T-29): isocyanic acid's RHF offsets fit reads 1.853, water's
B3LYP base 0.2175 and ozone's B3LYP offsets 0.2267, and with the rescale
off altogether those two B3LYP rows move by 9e-10 and 1e-5 mA. Rows from a
rerun at or after T-29's commit carry their checks (chi2_rescale_checks:
reduced chi-square, dof, and what each check did), so a fit near 4 or 1/4
shows in the results file without instrumenting the engine.

The sum rule matters at B3LYP only. pyscf's analytic RKS Hessian has no
grid-weight response, so at its default grid every B3LYP Hessian here
breaks it (row sums 2e-4 to 1.9e-2 Ha/bohr^2); imposing it brought the
harmonic alpha of formyl fluoride, ozone and chlorofluoromethane to within
0.032 / 0.012 / 0.006 MHz of a converged grid (projection alone 0.40 / 0.49
/ 0.82). Every B3LYP row moves by 0.05 mA or less except
chlorofluoromethane's (up to 0.32 against its effective reference), which
move toward its r_e by 0.29 (base, 9.24 -> 8.95) and 0.08 (offsets, 5.99 ->
5.91) at ba67cfe: its two Cl isotopologues leave the fit leaning on the prior's
curvature, and the
default grid had its two lowest modes 5 and 2 cm^-1 too stiff. RHF
Hessians satisfy the rule to ~1e-9: 131 of 135 RHF rows move by < 1e-4 mA,
ozone's track_direct by 1.3e-4 and fluoroacetylene's three tracked rows by
up to 0.04 (their fits have two nearby solutions; track_quadratic flips
between 13.63 and 13.59).

The B3LYP theory geometries -- the theory column and the prior's centres --
are re-optimised at 4614cd0 (D-57). pyscf's DFT gradient leaves out the
grid-weight response, so it is not the derivative of the energy the
optimiser minimises, and L-BFGS-B had stopped where the energy stopped
falling: up to 16x above its gtol (vinyl fluoride, |g| 3.2e-4 Ha/A), bonds
up to 0.24 mA (worst bond) from the energy's minimum. On the grid-response
gradient all twelve converge (|g| <= 2.0e-5), and formyl fluoride's bonds
land nearer the level-9 grid's minimum (0.093 -> 0.052 mA RMS). On a row,
the theory leg moves by up to 0.12 (formyl fluoride's base row, 5.54 ->
5.66; in the best-of table above at most 0.08, vinyl fluoride 4.22 ->
4.14), mixed estimation by up to 0.35 (chlorofluoromethane, whose own
geometry moved < 0.01 mA; the best-of ME column at most 0.28, fluoroethane
6.44 -> 6.16), the hybrid by 0.065 or less against the primary references
and 0.068 against r_e (chlorofluoromethane's offsets family, 5.91 -> 5.98).
Fluoroethane's best-of hybrid now beats theory alone by 0.04 (6.58 against
6.62; mixed estimation's 6.16 beats both; at the base configuration theory
still edges it, 6.620 against 6.622), which is the 7/9 -> 8/9.

At B3LYP, ozone's offsets row
moves toward its r_s reference (0.03; 1.43 with the earlier pool, at an older
vintage) and away from its r_e (1.03; 0.37 then): the O-O offset comes from hydrogen peroxide's single bond. With the base configuration alone (`configs=base`) the means are
21.47 / 17.35 / 11.03 at RHF and 9.20 / 5.45 / 4.58 at B3LYP.

Where theory alone still beats the hybrid -- vinyl fluoride at both levels,
acetyl fluoride at RHF -- the margin is 0.6-1.0 mA, below the
resolution of those molecules' r_s / effective references. Vinyl fluoride now
has an r_e (Piccardo et al. 2015), and against it the hybrid beats theory at
both levels: base configuration 11.39 against 17.98 at RHF (where mixed
estimation's 10.70 is ahead of both), 3.34 against 5.83 at B3LYP, where it is
the best of the three. (Its old margin was partly its
data: the 1968 constants' deuterated A values were wrong by up to 2%.)

Against the molecules with an r_e the hybrid is sub-mA where the theory is
good enough: water 0.05 and ozone 0.07 mA at B3LYP (base configuration; ozone
scored against Tyuterev's r_e, not its r_s reference, whose Costain floor is
4.1 mA). The base-configuration water figure has held since 14125f3, and a
wider sigma_x makes it worse (0.403 at 0.010, 0.753 at 0.020), so the
per-level width is the right one.

Centrifugal distortion as fit data: a bit-exact no-op, for want of data
-----------------------------------------------------------------------
The ``cd`` and ``offsets+cd`` configurations switch distortion constants on as
fit rows. Measured against ``base`` and ``offsets`` at RHF/6-31G, all nine
molecules, at one code vintage so the comparison is clean:

                         base     cd        offsets  offsets+cd
  vinyl fluoride        18.33  18.33           6.73        6.73
  acetyl fluoride       14.11  14.11           7.46        7.46
  fluoroethane          10.11  10.11           7.22        7.22
  formyl fluoride        7.16   7.16           7.33        7.33
  fluoroacetylene       13.59  13.59           4.42        4.42
  chlorofluoromethane   13.39  13.39          20.15       20.15
  water                  0.56   0.56           0.65        0.65
  ozone                  1.70   1.70           1.71        1.71
  isocyanic acid        23.98  23.98          21.62       21.62
  MEAN                  11.44  11.44           8.59        8.59

(Vinyl fluoride's figures here predate its 2026-11-19 constants; in the
regenerated rows cd still equals base exactly, 14.27 mA at RHF. The offsets
columns predate the 2026-11-20 calibration pool; in the regenerated rows
offsets+cd still equals offsets, mean 7.64 mA at RHF at ba67cfe.)

Largest difference anywhere: 8e-9 mA. That is solver noise, not a small
effect. The reason is that ``cd_residuals_mhz`` skips any isotopologue without
a ``cd_observed`` block, and no reference molecule in this repository carries
observed distortion constants -- so there are zero CD rows and the switch
cannot do anything. It is correctly built and correctly inert.

An earlier reading of this said CD *helped*, mean 12.75 -> 11.44. That was
entirely a code-vintage artefact: the cached ``base`` rows predated the
harmonic-term correction, and their mixed-estimation column -- which cannot
depend on ``fit_cd`` at all -- disagreed with the same-vintage rows by up to
3.4 mA. ME agreeing exactly between ``base`` and ``cd`` is the check that says
the comparison above is at one vintage; it is worth re-running whenever a
cached row is compared against a fresh one.

So the gate on this feature is data, not code: published DJ/DJK/DK for the
reference molecules, with the reduction and representation they were fitted
in. Until then ``fit_cd_constants=True`` prints a warning saying it will do
nothing (see MolecularOptimizer and
dev/tests/test_centrifugal_distortion.py). Expect a small gain when the data
arrives, in any case: distortion constants are determined mostly by the force
field at the geometry rather than by the geometry, which is why they are
normally used to validate a force field rather than to locate atoms.
"""

from __future__ import annotations

import atexit
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
for _p in (_ROOT / ".github", _ROOT):
    sys.path.insert(0, str(_p))

import dev.pyscf_backend  # noqa: F401,E402  (registers "pyscf_hf")
from backend.quantize import MolecularOptimizer  # noqa: E402
from backend.registry import get_backend  # noqa: E402
from backend.spectral.bond_offsets import (  # noqa: E402
    class_diagnostic_warnings,
    leave_one_out_class_diagnostic,
    leave_one_out_offsets,
    measure_offsets,
    measure_theory_lengths,
    offset_corrected_geometry,
    prior_sigma_for_molecule,
)
from backend.spectral.correction_models import (  # noqa: E402
    electronic_delta_b,
    get_builtin_bob_params,
)
from backend.spectral.electronic_g import (  # noqa: E402
    g_tensors_for_isotopologues,
)
from backend.spectral.hessian_cache import HessianCache  # noqa: E402
from backend.spectral.harmonic_alpha import (  # noqa: E402
    MULTIREFERENCE_SIGMA_SCALE,
    build_correction_table_from_hessian,
    self_consistent_correction_table,
)
from dev.monofluoro_references import (  # noqa: E402
    CALIBRATION_ONLY,
    ISOCYANIC_ACID,
    MOLECULES,
    MOLECULES_SET2,
    OZONE,
    WATER_SET,
)
from dev.validation_references import VALIDATION_SET  # noqa: E402
from backend.symmetry import detect_symmetry, group_order  # noqa: E402
from scripts.force_field_diagnostics import (  # noqa: E402
    frequency_disagreement,
    geometry_disagreement,
    multireference_diagnostic,
)
from scripts.mixed_estimation_baseline import (  # noqa: E402
    _SIGMA_X_BY_LEVEL,
    corrected_targets,
    mixed_estimation_fit,
    rms_angle_error,
    rms_bond_error,
)
from scripts.monofluoro_benchmark import build_isotopologues, start_geometry  # noqa: E402

METHOD, BASIS = "hf", "6-31g"
HARMONIC_SCHEME = "watson"
CORR_METHOD, CORR_BASIS = None, None
#: Distance gate for expansion-point tracking, in Angstrom. Raised on the
#: command line to measure where each scheme actually stops working, which is
#: the only way the default can be set from evidence rather than guessed.
TRACK_MAX = None
#: Weight on the distortion rows relative to the rotational constants. 1.0
#: trusts them as stated; the sweep below is what says whether that is right.
CD_WEIGHT = 1.0
#: Stamped into every result row so vintages can never be compared by accident.
#: Filled in main() once git has been consulted.
VINTAGE = "unknown"
WANT_CONFIGS: list[str] = []
#: Where --table reads the results JSON from (results=<dir>); the run's own
#: output folder by default.
RESULTS_DIR = None
HESSIAN_CACHE = True
RUN_DIAGNOSTICS = True
#: The bond-offsets pool. By default it is the scored molecules plus the
#: calibration-only references (dev.monofluoro_references.CALIBRATION_ONLY),
#: which are measured, never fitted or scored, and give C-Cl, C-N, O-H and O-O
#: a second member (decisions D-36 to D-38) and C-S its members (D-275). calibration=scored restores the
#: earlier pool, the scored molecules alone; its rows go to a separate results
#: file (see main()), so the two pools' rows never share one.
EXTENDED_CALIBRATION = True
#: Which molecules are scored: "benchmark", the nine, or "validation",
#: dev.validation_references.VALIDATION_SET. The offsets pool is the same
#: either way; validation molecules are scored only, never pooled.
SCORED_SET = "benchmark"
_args: list[str] = []
for _tok in sys.argv[1:]:
    if _tok.startswith("method="):
        METHOD = _tok.split("=", 1)[1]
    elif _tok.startswith("basis="):
        BASIS = _tok.split("=", 1)[1]
    elif _tok.startswith("corr_method="):
        CORR_METHOD = _tok.split("=", 1)[1]
    elif _tok.startswith("corr_basis="):
        CORR_BASIS = _tok.split("=", 1)[1]
    elif _tok.startswith("cd_weight="):
        CD_WEIGHT = float(_tok.split("=", 1)[1])
    elif _tok.startswith("track_max="):
        TRACK_MAX = float(_tok.split("=", 1)[1])
    elif _tok.startswith("harmonic="):
        HARMONIC_SCHEME = _tok.split("=", 1)[1]
    elif _tok == "no_diagnostics":
        RUN_DIAGNOSTICS = False
    elif _tok == "no_hessian_cache":
        HESSIAN_CACHE = False
    elif _tok.startswith("calibration="):
        _cal = _tok.split("=", 1)[1]
        if _cal not in ("extended", "scored"):
            raise SystemExit(f"calibration= must be extended or scored, got {_cal!r}")
        EXTENDED_CALIBRATION = _cal == "extended"
    elif _tok.startswith("scored="):
        SCORED_SET = _tok.split("=", 1)[1]
        if SCORED_SET not in ("benchmark", "validation"):
            raise SystemExit(f"scored= must be benchmark or validation, got {SCORED_SET!r}")
    elif _tok.startswith("configs="):
        WANT_CONFIGS = _tok.split("=", 1)[1].split(",")
    elif _tok.startswith("results="):
        RESULTS_DIR = Path(_tok.split("=", 1)[1])
    else:
        _args.append(_tok)

SIGMA_X_ANG = _SIGMA_X_BY_LEVEL.get((METHOD.lower(), BASIS.lower()), 0.020)

#: Frequency below which a mode is treated as large-amplitude. Methyl torsions
#: in this set land at 200-300 cm-1; the next modes up are ordinary bends well
#: above 400, so the threshold is not sitting on top of a cluster.
LAM_FREQ_CM = 350.0

#: Grid points for a relaxed torsional scan in the "torsion" configuration.
#: 12 over a full turn resolves harmonics up to order 6, so for a three-fold
#: rotor it carries V3 and V6 and nothing it cannot distinguish; see
#: torsion_scan_qm on why asking for more aliases rather than refuses.
TORSION_SCAN_POINTS = 12

#: Run the force-field trust diagnostics. On by default: the cross-level
#: frequency check is free wherever base and corr both run, and the
#: multireference probe is one cc-pVDZ MP2 calculation. Pass
#: `no_diagnostics` to skip them.
#:
#: They exist because this benchmark reported ozone at 7.86 mA from an MP2
#: force field whose antisymmetric stretch is 101% high, with nothing to say
#: so. A result and the reason to distrust it belong on the same row.
#:
#: Declared above the argument loop and set by it; assigning it here too would
#: clobber the flag, the same way HESSIAN_CACHE was briefly clobbered.

#: Where Hessians are cached between runs, and whether to. On by default: a
#: Hessian is a deterministic function of (level, elements, geometry), so a hit
#: is the same matrix the run would have computed, and the only cost of the
#: cache is disk. Pass `no_hessian_cache` to turn it off for a clean timing.
#: HESSIAN_CACHE itself is declared above the argument loop and set by it --
#: assigning it here too would clobber the flag, since this block runs after.
HESSIAN_CACHE_DIR = _ROOT / "output" / "hessian_cache"

#: Harmonic frequency scale factor. 1.0 disables it. Left off by default:
#: measured against water's experimental harmonic frequencies, RHF/6-31G is
#: 11% stiff on the bend (1829.4 against 1649) but only 1.5% on the stretches
#: (3903.5 against 3832), so a single factor cannot fit both and tuning one on
#: this set would be fitting the answer. The hook is here because alpha is very
#: sensitive to it -- with the corrected harmonic term water's alpha_B moves
#: from -5366 to -1331 MHz between scales of 1.00 and 0.89, a factor of four
#: from an 11% frequency change -- so it belongs to any serious attempt at the
#: correction bias, with per-mode factors from an external frequency set rather
#: than a scalar guessed here.
FREQ_SCALE = 1.0

#: Fractional uncertainty on a computed g value. The OCS cross-check puts
#: RHF/6-31G at -0.0345 against an experimental -0.028 and RHF/cc-pVTZ at
#: -0.0272, so a small basis is good to roughly 25% on g. The electronic
#: correction is linear in g, so that carries straight through.
SIGMA_G_FRACTION = 0.30

#: Which upgrades each configuration enables.
CONFIGS = {
    "base":    {"offsets": False, "elec": False, "lam": False, "corr": False},
    "offsets": {"offsets": True,  "elec": False, "lam": False, "corr": False},
    "elec":    {"offsets": False, "elec": True,  "lam": False, "corr": False},
    "lam":     {"offsets": False, "elec": False, "lam": True,  "corr": False},
    "corr":    {"offsets": False, "elec": False, "lam": False, "corr": True},
    "all":     {"offsets": True,  "elec": True,  "lam": True,  "corr": False},
    "all+corr": {"offsets": True, "elec": True,  "lam": True,  "corr": True},
    # Measured best pairing: offsets carry the gain, while elec and lam each
    # cost more than they return on this set (ozone 2.32 -> 3.23 to the RHF
    # g-tensor, isocyanic acid 18.73 -> 29.12 to the large-amplitude widening).
    #
    # The corr half of this was measured and does nothing. Corrections at
    # B3LYP/6-31G(d) over an RHF/6-31G geometry, on the four molecules the
    # diagnosis pointed at, moved the hybrid +0.43 mA and mixed estimation
    # -0.33 mA -- both inside the noise, against a predicted ~20% gain from
    # RHF's 11%-high bend frequency and the 1/omega^2 in both tau and alpha.
    #
    # The decisive one is isocyanic acid, where mixed estimation with honest
    # sigmas sits at 63.97 mA against pure theory's 26.28: the corrected
    # targets there are badly biased, and B3LYP corrections move that to
    # 63.64. So the bias is not in the force field. What is left is the data
    # itself -- two isotopologues, measured in 1950 -- and the r_s reference
    # the fit is scored against while the engine targets r_e.
    "offsets+corr": {"offsets": True, "elec": False, "lam": False, "corr": True},
    # Born-Oppenheimer breakdown, with the module's built-in u-parameters.
    # Small in absolute terms -- about -13.6/-7.1/-4.6 MHz on water's A/B/C
    # against correction sigmas of 950-1500 -- but isotope-dependent, and
    # isotopic differences are where the structural information is, so the
    # effect on geometry need not track the sigma ratio.
    #
    # MEASURED, AND IT CHANGES NOTHING HERE. Across all nine molecules and both
    # configurations, 18 rows at B3LYP/6-31G(d): the hybrid moved by 0.000 mA
    # on every one, and mixed estimation by at most 0.29 (one fluoroethane row,
    # mean -0.02). Water is the decisive case -- two thirds hydrogen, which
    # carries the largest built-in u-parameter at 0.015 against oxygen's 0.002
    # -- and it moved 0.00. If BOB does not move water it does not move
    # anything in this set.
    #
    # So the repair in bob_delta_b was worth making, since a correction that
    # silently returns zero is a liability whether or not it currently bites,
    # but it is not a lever on accuracy at this level. It becomes one only when
    # correction sigmas fall to single-digit MHz, which is the sub-mA regime
    # the module's own warning refers to.
    "bob": {"offsets": False, "elec": False, "lam": False, "corr": False,
            "bob": True},
    "offsets+bob": {"offsets": True, "elec": False, "lam": False,
                    "corr": False, "bob": True},
    # Widen sigma by how badly each species' correction failed the inertial-
    # defect test. See rovib_corrections.apply_defect_bias_scale: the probe's
    # *ratio* is what carries the signal, and the earlier attempt to use its
    # absolute residual as a sigma floor damaged the molecules whose
    # corrections work.
    "defect": {"offsets": False, "elec": False, "lam": False, "corr": False,
               "defect_scale": True},
    "offsets+defect": {"offsets": True, "elec": False, "lam": False,
                       "corr": False, "defect_scale": True},
    # The correction's expansion point follows where the fit lands.
    #
    # alpha is expanded at the quantum minimum and then frozen, but the joint
    # objective exists to move the geometry off that minimum. Measured on
    # water at B3LYP/cc-pVTZ the optimiser travels -2.97 mA, and alpha is not
    # flat over that: d(corr)/dr is +273.5 MHz/mA on A, so the frozen
    # correction is applied ~787 MHz from where it belongs, against a
    # correction error of 2825. Two extra alpha evaluations buy it back.
    #
    # Mixed estimation deliberately does NOT get this. It has no geometry
    # variable to track -- the correction is applied to the data before any
    # fitting -- so handing it a tracked table would be scoring it on
    # something it cannot do.
    "track": {"offsets": False, "elec": False, "lam": False, "corr": False,
              "track": True},
    "offsets+track": {"offsets": True, "elec": False, "lam": False,
                      "corr": False, "track": True},
    # The three ways of carrying alpha to the fitted geometry, so they can be
    # compared on the same molecules rather than argued about. "track" is
    # "track_linear" under its original name and is kept so the measurements
    # already on file stay addressable.
    "track_direct": {"offsets": False, "elec": False, "lam": False,
                     "corr": False, "track": True, "scheme": "direct"},
    "track_quadratic": {"offsets": False, "elec": False, "lam": False,
                        "corr": False, "track": True, "scheme": "quadratic"},
    # Centrifugal distortion as fit data, the switch that has been built and
    # off since it was written. The constants come from the Hessian the
    # corrections already need, so the only cost is their own model error.
    "cd": {"offsets": False, "elec": False, "lam": False, "corr": False,
           "fit_cd": True},
    "offsets+cd": {"offsets": True, "elec": False, "lam": False, "corr": False,
                   "fit_cd": True},
    # The torsional mode treated explicitly instead of perturbatively.
    #
    # Compare against "lam", not against "base": both act on exactly the same
    # modes -- everything below LAM_FREQ_CM, since the replacement is handed
    # the same freq_cm -- and they are the two answers to the same problem. A
    # methyl torsion sits at 100-250 cm^-1 with a zero-point amplitude of tens
    # of degrees, and alpha goes as 1/omega, so it is both one of the largest
    # terms in the sum and the one VPT2 is least entitled to. "lam" keeps the
    # perturbative value and widens sigma to its full size, an honest refusal
    # that leaves the suspect number in the value. "torsion" computes the
    # contribution from a relaxed scan and puts that in instead.
    #
    # Only acetyl fluoride and fluoroethane have rotors; find_rotors reports
    # none for the other seven, and those molecules fall back to the
    # untreated table so the row is still comparable.
    "torsion": {"offsets": False, "elec": False, "lam": False, "corr": False,
                "torsion": True},
    "offsets+torsion": {"offsets": True, "elec": False, "lam": False,
                        "corr": False, "torsion": True},
}
for _cfg in CONFIGS.values():
    _cfg.setdefault("bob", False)
    _cfg.setdefault("defect_scale", False)
    _cfg.setdefault("track", False)
    _cfg.setdefault("scheme", "linear")
    _cfg.setdefault("fit_cd", False)
    _cfg.setdefault("torsion", False)


def code_vintage() -> str:
    """The commit this result was produced by, or "dirty"/"unknown".

    WHY THIS EXISTS. Results accumulate in one JSON across many runs, and a
    configuration already present is skipped rather than recomputed. That makes
    the file a mix of vintages, and comparing a cached row against a fresh one
    silently compares two different programs.

    It has already produced a wrong published conclusion. Switching
    centrifugal-distortion constants on as fit data appeared to improve the
    nine-molecule mean from 12.75 to 11.44 mA. It does nothing at all -- the
    switch is a bit-exact no-op for want of observed constants -- and the
    entire apparent gain was that the cached ``base`` rows predated a
    correction to the harmonic alpha term. The tell was that those rows'
    mixed-estimation column, which cannot depend on the switch under test,
    disagreed with the fresh rows by up to 3.4 mA.

    A dirty tree returns "<sha>-dirty": an uncommitted edit means the row
    cannot be reproduced from any commit, and saying so is more useful than
    attributing it to the last one.
    """
    import subprocess
    try:
        sha = subprocess.run(
            ["git", "-C", str(_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(_ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


def warn_on_mixed_vintages(out: dict, current: str) -> None:
    """Say loudly when a results file mixes code vintages.

    Not an error: re-running nine molecules to refresh one row is often not
    what the user wants, and an older row is still a valid record of what that
    code did. What is never acceptable is comparing across vintages without
    knowing it, so the warning names the rows and what to do about them.
    """
    stale: dict[str, list[str]] = {}
    for key, rec in out.items():
        for cfg, entry in rec.items():
            seen = entry.get("code_vintage") if isinstance(entry, dict) else None
            if seen != current:
                stale.setdefault(seen or "unstamped", []).append(f"{key}:{cfg}")
    if not stale:
        return
    print(f"\n  [vintage] this run is {current}; the results file also holds:")
    for vintage, rows in sorted(stale.items()):
        shown = ", ".join(rows[:4]) + (" ..." if len(rows) > 4 else "")
        print(f"            {vintage:<18} {len(rows):>3} rows   {shown}")
    print("            DO NOT compare across these. Delete the stale rows and")
    print("            re-run them, or compare only within one vintage. A"
          " cached row")
    print("            from older code has already produced one wrong"
          " conclusion here;")
    print("            see code_vintage() for which.\n")


def electronic_shifted_isotopologues(isos, g_tensor, total_mass_amu):
    """Isotopologues with the electronic correction folded into the constants.

    Both methods are handed the same numbers this way, rather than one of them
    applying the correction internally and the other not. The correction is
    ``delta = -(m_e/m_p)*g*B0``, added to B0 exactly as ``resolve_corrections``
    would, and its own uncertainty goes into sigma in quadrature.
    """
    out = []
    for iso in isos:
        new = dict(iso)
        obs = np.asarray(iso["obs_constants"], dtype=float).copy()
        sig = np.asarray(iso["sigma_constants"], dtype=float).copy()
        # g_tensor is species-keyed: the tensor is isotope-dependent, so the
        # parent's g is the wrong number for every substituted species.
        g_here = g_tensor.get(str(iso.get("name", "iso")), {})
        for k, comp in enumerate(np.asarray(iso["component_indices"], dtype=int)):
            g_val = g_here.get("ABC"[int(comp)])
            if g_val is None or not np.isfinite(g_val):
                continue
            delta = electronic_delta_b(float(obs[k]), total_mass_amu,
                                       g_value=float(g_val))
            obs[k] = float(obs[k]) + delta
            sig[k] = float(np.hypot(sig[k], abs(delta) * SIGMA_G_FRACTION))
        new["obs_constants"] = obs
        new["sigma_constants"] = sig
        out.append(new)
    return out


def bond_pair_spread_ma(mol, coords) -> float:
    """Largest length difference (mA) between symmetry-equivalent bonds.

    Zero for a structure with its reference's symmetry. The bond scores
    (rms_bond_error) average each name's equivalent pairs, so a broken
    structure can score well; this is the number that shows it. NaN when
    the structure has a non-finite coordinate (a failed fit), never 0.
    """
    x = np.asarray(coords, dtype=float)
    if not np.all(np.isfinite(x)):
        return float("nan")
    spreads = [0.0]
    for pairs in mol.bonds.values():
        lengths = [float(np.linalg.norm(x[j] - x[i])) for i, j in pairs]
        spreads.append(max(lengths) - min(lengths))
    return 1000.0 * max(spreads)


#: Tolerance (A) for the point groups in shape_fields. The fitter detects its
#: own group at backend.symmetry.DETECT_TOL_ANG (0.05 A), which notices a ring
#: folded out of plane only from about 0.025 A, and the T-118 puckered answers
#: sat at 0.84-0.99 of that threshold. At 0.005 A a 0.0026 A fold is seen, and
#: every theory minimum (both levels) and every reference of the 22 molecules
#: here keeps the group it has at 0.05 A (checked 2026-12-02, T-119).
SHAPE_SYMMETRY_TOL_ANG = 0.005


def lacks_symmetry_of(theory_pg: str, answer_pg: str) -> bool:
    """True when a structure detected as ``answer_pg`` lacks an operation of
    ``theory_pg``: a different group that is not larger (group_order), with
    Dinf_h counted above Cinf_v (both are infinite). A bent molecule turned
    linear, or any strict supergroup, is not a lowering."""
    if answer_pg == theory_pg:
        return False
    if (theory_pg, answer_pg) == ("Cinf_v", "Dinf_h"):
        return False
    return bool(group_order(answer_pg) <= group_order(theory_pg))


def structure_shape(mol, coords) -> dict:
    """The whole shape of one structure, which the scores above cannot see.

    The bond and angle scores compare symmetry-averaged internal coordinates,
    and bond_pair_spread_ma compares equivalent bonds in plane; none of them
    sees a ring folded out of its plane. The offsets answers for pyrimidine,
    thiophene and thiazole were puckered 0.04-0.19 A out of plane at both
    levels while scoring as well as flat ones (T-118). So each structure also
    carries its aligned Cartesian RMSD to the reference (mA; best proper
    rotation, aligned_rmsd), to the r_e structure where one is published, and
    the point group it actually has (backend.symmetry.detect_symmetry at
    SHAPE_SYMMETRY_TOL_ANG, ten times tighter than the fitter's own detection).
    A non-finite structure (a failed fit) gives NaN and no group, never 0.
    """
    x = np.asarray(coords, dtype=float)
    if not np.all(np.isfinite(x)):
        return {"aligned_rmsd_ma": float("nan"), "point_group": None}
    out = {"aligned_rmsd_ma": 1000.0 * aligned_rmsd(x, mol.geometry),
           "point_group": detect_symmetry(list(mol.elems), x,
                                          tol=SHAPE_SYMMETRY_TOL_ANG)[0]}
    re_geom = getattr(mol, "equilibrium_geometry", None)
    if re_geom is not None:
        out["aligned_rmsd_ma_vs_re"] = 1000.0 * aligned_rmsd(x, re_geom)
    return out


def shape_fields(mol, theory_coords, prior, me_geom, hyb) -> dict:
    """A row's shape record: structure_shape for each leg (prior, ME, hybrid)
    and the theory minimum's own point group (both at SHAPE_SYMMETRY_TOL_ANG).
    ``hybrid_symmetry_lowered`` is true when the answer lacks an operation of
    the theory minimum's group (lacks_symmetry_of), None when the answer is
    not finite. A lowered
    group is a warning, not an error: a molecule can be less symmetric than
    its level of theory says, but in this set none is, and every lowering
    seen so far came from the prior (T-118)."""
    th_pg = detect_symmetry(list(mol.elems), np.asarray(theory_coords, dtype=float),
                            tol=SHAPE_SYMMETRY_TOL_ANG)[0]
    legs = {"theory": structure_shape(mol, prior),
            "me": structure_shape(mol, me_geom),
            "hybrid": structure_shape(mol, hyb)}
    hpg = legs["hybrid"]["point_group"]
    lowered = None if hpg is None else lacks_symmetry_of(th_pg, hpg)
    return {"theory_minimum_point_group": th_pg, **legs,
            "hybrid_symmetry_lowered": lowered}


def residual_rms_sigma(isos, coords_ang) -> float:
    """How well does this geometry reproduce the constants, in sigma units?

    Needed because the primary score for most of this set is a DISTANCE from a
    published effective structure, and a distance is only an error if the
    reference is the right answer. Measured on the six molecules that have an
    r_0 reference and enough observables to determine a geometry, it is not:
    the engine's own data-only fit reproduces the constants BETTER than the
    published structure does, in six cases out of six, while sitting 2.8 to
    21.3 mAng away from it (median 6.2).

      molecule           dist mAng   engine rms/sig   published rms/sig
      vinyl fluoride         21.3        0.37             0.98
      acetyl fluoride         5.1        0.04             0.37
      fluoroethane            7.3        0.04             0.75
      formyl fluoride         2.8        0.16             0.69
      fluoroacetylene         5.2        0.02             0.10
      ethylene oxide          9.3        0.02             2.19

    So the rotational constants admit a family of structures several mAng
    wide -- which is the underdetermination this engine's prior exists to
    resolve -- and the published r_0 is one choice inside it, not its centre.
    A median 6.2 mAng degeneracy is about eight times the hybrid's own
    corrected error on water, so distance-from-r_0 cannot resolve the
    engine's accuracy at all.

    Recording this per row lets a reader see when the reference fits the data
    worse than the engine's answer does, which is exactly when the reported
    "error" is not one. Costs one residual evaluation and no quantum
    chemistry.
    """
    from backend.spectral.spectral import SpectralEngine
    try:
        eng = SpectralEngine([dict(d) for d in isos])
        _J, rw = eng.stacked(np.asarray(coords_ang, dtype=float),
                             want_jacobian=False)
        rw = np.asarray(rw, dtype=float)
        if rw.size == 0:
            return float("nan")
        return float(np.sqrt(np.sum(rw ** 2) / rw.size))
    except Exception:
        # A diagnostic must never take down the run it qualifies.
        return float("nan")


class _CachedHessianBackend:
    """A fit's quantum backend whose Hessians come from the run's
    ``hessian_fn`` -- the memory- and disk-cached one the correction table
    was built with -- while energy and gradient are still computed at the
    geometry asked for.

    Every hybrid_fit built its own optimizer and backend and so recomputed
    the Hessian at the prior that table_for had just computed: 70-74% of each
    fit's wall time at HF/6-31G (acetyl fluoride 9.7 -> 2.6 s), once per
    configuration and molecule, and again on every pass of a tracked one.
    The cached and a fresh Hessian differ by SCF noise (2-5e-12 relative),
    which moves the fitted geometry by at most 2.4e-11 A.
    """

    def __init__(self, inner, hessian_fn):
        self._inner = inner
        self._hessian_fn = hessian_fn

    def run_hessian(self, coords_ang):
        from backend.base_backend import HessianResult
        g = self._inner.run_gradient(coords_ang)
        return HessianResult(energy=g.energy, gradient_bohr=g.gradient_bohr,
                             hessian_bohr=np.asarray(self._hessian_fn(coords_ang), dtype=float))

    def __getattr__(self, name):
        # Only for what this class does not define; never for the dunder
        # lookups copy and pickle make before _inner exists (that recursed).
        if name.startswith("__") or name in ("_inner", "_hessian_fn"):
            raise AttributeError(name)
        return getattr(self._inner, name)


def hybrid_fit(mol, isos, prior_coords, ctbl, sigma_x_ang,
               defect_scale=False, fit_cd=False, cd_weight=1.0, hessian_fn=None,
               info=None):
    """The engine's answer, with the prior centred and widened as handed.

    ``info``, a dict if given, receives the fit's chi-square rescale checks
    (MolecularOptimizer.chi2_rescale_checks) under "chi2_rescale_checks".

    ``prior_target_coords`` is what makes the prior's centre follow
    ``prior_coords``. Without it the quantum term is the level of theory's own
    gradient, so the prior's minimum stays at the level of theory's minimum
    however the starting structure is chosen, and a bias-corrected prior is
    discarded on the first step -- measured on vinyl fluoride as 18.01 mA
    against 7.95 with the centre moved.

    Passing it unconditionally is deliberate. Where the prior *is* the theory
    geometry the two agree anyway, since g is zero at that minimum and
    H (x - x_theory) is its harmonic expansion, so the base configuration is
    not quietly running a different prior from the others.
    """
    opt = MolecularOptimizer(
        elems=list(mol.elems), coords=np.asarray(prior_coords, dtype=float),
        isotopologues=isos, quantum_backend="pyscf_hf",
        orca_method=METHOD, orca_basis=BASIS, coordinate_mode="cartesian",
        use_autoconfig=False, max_iter=40, hess_recalc_every=10,
        correction_table=ctbl, quantum_prior_sigma_ang=float(sigma_x_ang),
        prior_target_coords=np.asarray(prior_coords, dtype=float),
        defect_bias_scale=bool(defect_scale),
        # Distortion constants as fit data. They are computed from the same
        # Hessian the corrections come from, so turning them on costs nothing
        # extra -- the question is only whether the extra rows help or whether
        # their own model error outweighs the information they carry.
        harmonic_cd_from_hessian=bool(fit_cd),
        fit_cd_constants=bool(fit_cd),
        cd_weight=float(cd_weight) if fit_cd else 0.0,
        chi2_rescale=True, chi2_rescale_max_passes=3)
    if hessian_fn is not None:
        # The geometry level's Hessians, cached: see _CachedHessianBackend.
        opt._backend = _CachedHessianBackend(opt._backend, hessian_fn)
    with contextlib.redirect_stdout(io.StringIO()):
        coords = opt.run()
    if info is not None:
        # The rescale's checks (reduced chi-square, dof, what each did), so a
        # row near one of its switch points shows in the results file (N19).
        info["chi2_rescale_checks"] = [dict(c) for c in opt.chi2_rescale_checks]
    return coords


def torsion_replacement_for(mol, coords_ang, backend, freq_cm=LAM_FREQ_CM,
                            n_points=TORSION_SCAN_POINTS):
    """A computed torsional contribution for ``mol``, or None if it has no rotor.

    The rotor is found from connectivity rather than hand-entered per
    molecule: four transposed atom indices give a well-formed scan of the
    wrong coordinate with nothing in the output to say so. ``freq_cm`` is
    LAM_FREQ_CM, so the replaced modes are exactly the ones the "lam"
    configuration widens, which is what makes the two rows comparable.

    The scan runs at the level of whichever backend is handed in, at the
    geometry the correction is being expanded about, because the potential a
    torsional average needs is that level's own.
    """
    from backend.spectral.centrifugal_distortion import normal_modes
    from backend.torsion.internal_rotation import (
        find_rotors,
        torsional_mode_overlaps,
    )
    from backend.torsion.torsion_lam_integration import torsion_replacement_from_scan
    from backend.torsion.torsion_scan_qm import relaxed_torsion_scan, spec_from_scan

    coords = np.asarray(coords_ang, dtype=float)
    rotors = find_rotors(coords, list(mol.elems))
    if not rotors:
        return None, {"reason": "no internal rotor found"}

    rotor = rotors[0]
    masses = np.asarray(mol.masses, dtype=float)

    # WHICH MODE IS REPLACED, decided by projection and not by frequency.
    # Handing the replacement a freq_cm cutoff makes it cover every mode below
    # that, which is safe only while the torsion is the only one down there.
    # It is, for both rotor molecules at HF/6-31G -- 149.0 and 260.3 cm^-1 with
    # nothing else under 350 -- but a low skeletal bend in some other molecule
    # would have had its alpha removed and never added back. Projecting the
    # normal modes onto a rigid rotation of the top names the mode instead:
    # overlap 0.997 for both, with 0.999 of the torsional motion inside the
    # vibrational space.
    with contextlib.redirect_stdout(io.StringIO()):
        omega_cm, L_mw = normal_modes(backend.run_hessian(coords).hessian_bohr,
                                      masses)
    overlaps, ov_info = torsional_mode_overlaps(
        coords, masses, L_mw, rotor["frame_atom"], rotor["top_atom"],
        rotor["top_indices"])
    if ov_info["best_overlap"] < 0.7:
        return None, {"reason": "no normal mode is clearly the torsion",
                      "best_overlap": ov_info["best_overlap"],
                      "best_mode_cm": float(omega_cm[ov_info["best"]])}
    with contextlib.redirect_stdout(io.StringIO()):
        scan, scan_info = relaxed_torsion_scan(
            backend._energy_gradient, coords, list(mol.elems),
            rotor["dihedral"], n_points=int(n_points),
            top_indices=rotor["top_indices"])
        spec, spec_info = spec_from_scan(
            coords, masses, list(mol.elems), scan,
            frame_atom=rotor["frame_atom"], top_atom=rotor["top_atom"],
            symmetry_number=rotor["symmetry_number"],
            top_indices=rotor["top_indices"])
        replacement, _ = torsion_replacement_from_scan(
            list(mol.elems), scan, spec, coords, masses,
            symmetry_number=rotor["symmetry_number"],
            mode_indices=(int(ov_info["best"]),), freq_cm=float(freq_cm))

    # A scan whose constraint slipped is a potential at unknown angles, which
    # would be worse than no treatment because it would look like one.
    if not scan_info["dihedral_within_tol"]:
        return None, {"reason": "scan constraint slipped",
                      "max_dihedral_error_deg": scan_info["max_dihedral_error_deg"]}
    return replacement, {
        "rotor": {k: v for k, v in rotor.items() if k != "top_indices"},
        "top_indices": list(rotor["top_indices"]),
        "barrier_cm": scan_info["barrier_cm"],
        "F_cm": float(spec.F), "rho": float(spec.rho),
        "all_converged": bool(scan_info["all_converged"]),
        "max_dihedral_error_deg": float(scan_info["max_dihedral_error_deg"]),
        "n_harmonics_used": spec_info["n_harmonics_used"],
        "mode_index": int(ov_info["best"]),
        "mode_freq_cm": float(omega_cm[ov_info["best"]]),
        "mode_overlap": float(ov_info["best_overlap"]),
        "torsional_motion_captured": float(ov_info["captured"]),
        "modes_below_freq_cm": int(sum(1 for w in omega_cm if w < float(freq_cm))),
        "alpha_mhz": {k: float(v) for k, v in replacement.alpha_mhz.items()},
        "sigma_mhz": {k: float(v) for k, v in replacement.sigma_mhz.items()},
        "freq_cm": float(freq_cm),
    }


def theory_geometries(pool):
    """Theory geometry per molecule, plus each one's bond-class offsets.

    Cached to disk: it is the same optimisation for every configuration, and
    the leave-one-out table needs all of them before any molecule can be run.
    """
    tag = f"{METHOD}_{BASIS}".replace("/", "-").replace("(", "").replace(")", "")
    cache_path = _ROOT / "output" / f"theory_geometries_{tag}.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) \
        if cache_path.exists() else {}
    for mol in pool:
        if mol.key in cache:
            continue
        backend = get_backend("pyscf_hf")(elems=list(mol.elems),
                                          method=METHOD, basis=BASIS)
        with contextlib.redirect_stdout(io.StringIO()):
            coords = backend.optimise(start_geometry(mol))
        cache[mol.key] = {
            "coords": np.asarray(coords, dtype=float).tolist(),
            "offsets": {k: list(map(float, v))
                        for k, v in measure_offsets(mol, coords).items()},
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        print(f"  [theory] {mol.key}", flush=True)
    return cache


#: A calibration entry counts at a level only if that level's minimum is the
#: reference's conformer: an offset measured on another conformer is not a
#: bond-length bias. HF/6-31G optimises H2O2 trans-planar (H-O-O-H 179.8 deg
#: against r_e 113.5), 0.274 A from the reference after alignment; every
#: ordinary theory-vs-reference difference on the benchmark set is 0.004 -
#: 0.034 A (scored molecules too, except HF isocyanic acid's 30-degree angle,
#: 0.150, which is scored and so not subject to this).
CALIBRATION_CONFORMER_TOL_ANG = 0.10


def aligned_rmsd(a, b) -> float:
    """RMSD between two structures after the best rigid superposition."""
    a = np.asarray(a, dtype=float) - np.mean(a, axis=0)
    b = np.asarray(b, dtype=float) - np.mean(b, axis=0)
    U, _s, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    return float(np.sqrt(np.mean(np.sum((a @ R - b) ** 2, axis=1))))


def usable_calibration(calibration, theory: dict,
                       tol_ang: float = CALIBRATION_CONFORMER_TOL_ANG) -> list:
    """The calibration entries whose theory minimum is the reference's shape."""
    keep = []
    for mol in calibration:
        d = aligned_rmsd(theory[mol.key]["coords"], mol.geometry)
        if d <= tol_ang:
            keep.append(mol)
        else:
            print(f"  [calibration] {mol.key} left out: its {METHOD}/{BASIS} "
                  f"minimum is {d:.3f} A from the reference shape "
                  f"(> {tol_ang:.2f}), a different conformer", flush=True)
    return keep


def offsets_pool(theory: dict, keys) -> dict:
    """Per-molecule bond offsets for exactly ``keys``, from the theory cache.

    The cache is shared between runs and can hold molecules a run does not
    use (calibration-only entries, absent from a calibration=scored run), so the
    pool is chosen by key, never by whatever the cache happens to contain.
    """
    return {k: {c: [float(x) for x in v] for c, v in theory[k]["offsets"].items()}
            for k in keys}


def pool_theory_lengths(theory: dict, mols) -> dict:
    """Theory bond lengths of exactly ``mols``, from the theory cache's geometries.

    Keyed like ``offsets_pool(theory, [m.key for m in mols])`` and aligned with
    it entry for entry (backend.spectral.bond_offsets.measure_theory_lengths),
    for the offsets class diagnostic. Computed from the cached coordinates; the
    cache itself is not touched.
    """
    return {m.key: measure_theory_lengths(m, theory[m.key]["coords"]) for m in mols}


def benchmark_pool() -> list:
    """The nine scored benchmark molecules, which are also the offsets pool."""
    return (list(MOLECULES) + list(MOLECULES_SET2)
            + [WATER_SET[0], OZONE, ISOCYANIC_ACID])


def scored_molecules(scored_set: str | None = None) -> list:
    """The molecules a run scores: the pool itself, or the validation set."""
    which = SCORED_SET if scored_set is None else scored_set
    return list(VALIDATION_SET) if which == "validation" else benchmark_pool()


def results_path(root: Path, tag: str, extended: bool | None = None,
                 scored_set: str | None = None) -> Path:
    """Where one level's rows live. Rows fitted against a different offsets
    pool, or of a different scored set, never share a file: nothing in a row
    on its own would let a table tell them apart."""
    ext = EXTENDED_CALIBRATION if extended is None else extended
    which = SCORED_SET if scored_set is None else scored_set
    cal_tag = "" if ext else "_calscored"
    set_tag = "_validation" if which == "validation" else ""
    return Path(root) / f"accuracy_upgrades_{tag}{cal_tag}{set_tag}.json"


def main() -> None:
    global VINTAGE
    VINTAGE = code_vintage()
    pool = benchmark_pool()
    scored = scored_molecules()
    wanted = _args or [m.key for m in scored]
    configs = [c for c in (WANT_CONFIGS or ["base", "offsets", "elec", "lam", "all"])
               if c in CONFIGS]

    tag = f"{METHOD}_{BASIS}".replace("/", "-").replace("(", "").replace(")", "")
    out_path = results_path(_ROOT / "output", tag)

    # ONE RUN PER RESULTS FILE. Every run loads the whole file at startup, adds
    # rows and writes the whole thing back after each molecule. Two runs on the
    # same tag therefore do not interleave -- the second to write silently
    # discards whatever the first added since it loaded. The tag depends only on
    # method and basis, so two runs that differ in `configs` (which is exactly
    # how one would try to add a configuration to an existing set) collide.
    #
    # Nearly done by hand while an MP2 run was in flight, which is the only
    # reason this guard exists. The lock carries the pid so a stale one left by
    # a killed run can be told from a live one and cleared.
    # One lock per level, not per results file: a default and a
    # calibration=scored run at the same level write different results
    # files but rewrite the same theory-geometry cache, whole.
    lock_path = _ROOT / "output" / f"accuracy_upgrades_{tag}.lock"
    if lock_path.exists():
        holder = lock_path.read_text(encoding="utf-8").strip()
        pid = holder.split()[0] if holder else ""
        alive = False
        if pid.isdigit():
            try:
                os.kill(int(pid), 0)
                alive = True
            except (OSError, ProcessLookupError):
                alive = False
        if alive:
            raise SystemExit(
                f"another run already holds {out_path.name} ({holder}).\n"
                f"Results files are rewritten whole, so a second run would "
                f"discard the first one's rows. Wait for it, or use a "
                f"different method=/basis= tag.\n"
                f"If that process is gone, delete {lock_path}."
            )
        print(f"  [lock] clearing stale lock from {holder}")
        lock_path.unlink()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(f"{os.getpid()} {' '.join(sys.argv[1:])}",
                         encoding="utf-8")
    atexit.register(lambda: lock_path.unlink(missing_ok=True))

    out = json.loads(out_path.read_text(encoding="utf-8")) \
        if out_path.exists() else {}

    print(f"  {METHOD.upper()}/{BASIS}, sigma_x = {SIGMA_X_ANG} A")
    print(f"  configs: {', '.join(configs)}")
    print(f"  code vintage: {VINTAGE}")
    warn_on_mixed_vintages(out, VINTAGE)
    if CORR_METHOD or CORR_BASIS:
        print(f"  corrections level: {CORR_METHOD or METHOD}/{CORR_BASIS or BASIS}")
    print()

    calibration = list(CALIBRATION_ONLY) if EXTENDED_CALIBRATION else []
    if calibration:
        print(f"  offsets pool adds (calibration only): "
              f"{', '.join(m.key for m in calibration)}")
    pool_keys = {m.key for m in pool + calibration}
    held_out = [m for m in scored if m.key not in pool_keys]
    if held_out:
        print(f"  scoring the validation set (never pooled): "
              f"{', '.join(m.key for m in held_out)}")
    theory = theory_geometries(pool + calibration + held_out)
    calibration = usable_calibration(calibration, theory)
    per_molecule_offsets = offsets_pool(
        theory, [m.key for m in pool + calibration])
    leaked = set(per_molecule_offsets) & {m.key for m in held_out}
    if leaked:
        raise SystemExit(f"validation molecules in the offsets pool: {sorted(leaked)}")
    # The same pool's theory lengths, for the class diagnostic only.
    per_molecule_lengths = pool_theory_lengths(theory, pool + calibration)

    for mol in scored:
        if mol.key not in wanted:
            continue
        rec = out.setdefault(mol.key, {})
        todo = [c for c in configs if c not in rec]
        if not todo:
            continue
        t0 = time.time()

        theory_coords = np.asarray(theory[mol.key]["coords"], dtype=float)
        backend = get_backend("pyscf_hf")(elems=list(mol.elems),
                                          method=METHOD, basis=BASIS)
        # Two cache layers. The dict is the per-molecule one this script has
        # always had; the disk cache behind it survives the process, which is
        # what makes an interrupted run resumable. See hessian_cache on why a
        # Hessian is keyed by level, elements and geometry but NOT by mass --
        # one cached matrix serves every isotopologue, which is most of the
        # saving.
        hess_cache: dict = {}
        hess_disk = HessianCache(HESSIAN_CACHE_DIR, method=METHOD, basis=BASIS,
                                 elements=list(mol.elems),
                                 enabled=HESSIAN_CACHE)
        _hess_disk_fn = hess_disk.wrap(
            lambda c, _b=backend: _b.run_hessian(c).hessian_bohr)

        def hessian_fn(coords_ang, _c=hess_cache, _f=_hess_disk_fn):
            key = np.asarray(coords_ang, dtype=float).round(9).tobytes()
            if key not in _c:
                _c[key] = _f(coords_ang)
            return _c[key]

        # The correction level, when it is allowed to differ from the geometry
        # level. Corrections converge with basis and correlation treatment far
        # faster than geometries do, so the usual practice is to compute alpha
        # somewhere cheaper than the structure -- here the structure is the
        # cheap thing and the correction is the one worth improving.
        corr_backend = None
        corr_cache: dict = {}
        corr_geom = None
        if CORR_METHOD or CORR_BASIS:
            corr_backend = get_backend("pyscf_hf")(
                elems=list(mol.elems), method=CORR_METHOD or METHOD,
                basis=CORR_BASIS or BASIS)
            # VPT2 expands about a stationary point. A force field from one
            # level evaluated at another level's geometry is not at one: there
            # is a residual gradient, the normal-mode analysis is contaminated
            # by it, and alpha is computed from frequencies that are not the
            # force field's own. An earlier version of this script did exactly
            # that -- B3LYP/6-31G(d) Hessians at the RHF/6-31G geometry -- and
            # reported that the correction level does not matter, which was an
            # artefact of the protocol rather than a result.
            #
            # So the correction level gets its own minimum. alpha is a property
            # of a force field and the masses, not of whatever geometry the fit
            # is being started from, and it is applied to the observed B_0
            # either way.
            with contextlib.redirect_stdout(io.StringIO()):
                corr_geom = corr_backend.optimise(start_geometry(mol))

        # The expensive one. A correlated level has no analytic Hessian, so
        # each costs 6N gradients and the normal_mode cubic scheme needs
        # 2*n_vib of them -- about 288 MP2/cc-pVTZ gradients, an hour, for
        # formyl fluoride. Twice in one session that hour was lost to an
        # interruption because the only cache was in memory.
        corr_disk = HessianCache(HESSIAN_CACHE_DIR,
                                 method=CORR_METHOD or METHOD,
                                 basis=CORR_BASIS or BASIS,
                                 elements=list(mol.elems),
                                 enabled=HESSIAN_CACHE)
        _corr_disk_fn = corr_disk.wrap(
            lambda c, _b=corr_backend: _b.run_hessian(c).hessian_bohr)

        def corr_hessian_fn(coords_ang, _c=corr_cache, _f=_corr_disk_fn):
            key = np.asarray(coords_ang, dtype=float).round(9).tobytes()
            if key not in _c:
                _c[key] = _f(coords_ang)
            return _c[key]

        # Offsets, leave-one-out, and the geometry they produce.
        loo = leave_one_out_offsets(per_molecule_offsets, mol.key)
        offset_coords = offset_corrected_geometry(mol, theory_coords, loo)
        # Removing the bias narrows the prior, so sigma_x has to follow it or
        # the optimiser keeps treating a corrected prior as a loose one. Bond
        # by bond, because a class leave-one-out could not calibrate is not
        # narrowed at all -- quoting the corrected spread for it claimed a
        # precision the prior did not have and cost chlorofluoromethane
        # 13.16 -> 19.71 mA. Still leave-one-out, so the width is never
        # informed by the answer.
        sigma_x_offset = prior_sigma_for_molecule(
            mol, per_molecule_offsets, mol.key)
        # What each class offset above was pooled from, by theory length. A
        # record and a warning only: no offset, prior or width reads it.
        offsets_diag = leave_one_out_class_diagnostic(
            mol, theory_coords, per_molecule_lengths, mol.key)
        if any(CONFIGS[c]["offsets"] for c in todo):
            for line in class_diagnostic_warnings(mol.key, offsets_diag, loo):
                print(f"  {line}", flush=True)

        # A correction table per (geometry, lam) pair actually needed. The
        # Hessian cache is shared, so the second lam variant is nearly free.
        tables: dict = {}

        # Torsional replacements, one per (geometry, level). The scan is the
        # expensive part, so it is computed once and shared by every
        # configuration that asks for it.
        torsions: dict = {}

        def torsion_for(coords, corr, _t=torsions):
            at = np.asarray(corr_geom if corr else coords, dtype=float)
            key = (at.round(8).tobytes(), bool(corr))
            if key not in _t:
                be = corr_backend if corr else backend
                _t[key] = torsion_replacement_for(mol, at, be)
            return _t[key]

        def table_for(coords, lam, corr, torsion=False, _tabs=tables):
            # When the corrections come from another level they are evaluated
            # at that level's own equilibrium, not at `coords`.
            at = np.asarray(corr_geom if corr else coords, dtype=float)
            key = (at.round(8).tobytes(), bool(lam), bool(corr), bool(torsion))
            if key not in _tabs:
                hfn = corr_hessian_fn if corr else hessian_fn
                isos_local = build_isotopologues(mol, None)
                replacement = torsion_for(coords, corr)[0] if torsion else None
                # ACT ON THE PROBE, don't just record it. nm_sigma_fraction is
                # a literature VPT2 scale from well-behaved closed-shell
                # molecules; measured against the correction's own spread over
                # three bases it covers water on every constant (1.28x-4.76x)
                # and covers ozone on NONE of them (0.84x, 0.44x, 0.37x). The
                # probe separates those two cases, so where it fires the
                # uncertainty is widened rather than left overconfident.
                _mr = (diag.get("multireference") or {}) if RUN_DIAGNOSTICS else {}
                _sig_scale = (MULTIREFERENCE_SIGMA_SCALE
                              if _mr.get("flagged") else 1.0)
                with contextlib.redirect_stdout(io.StringIO()):
                    _tabs[key] = build_correction_table_from_hessian(
                        hfn(at), at, isos_local, hessian_fn=hfn,
                        sigma_scale=_sig_scale,
                        cubic_scheme="normal_mode",
                        lam_freq_cm=LAM_FREQ_CM if lam else 0.0,
                        freq_scale=FREQ_SCALE,
                        harmonic_scheme=HARMONIC_SCHEME,
                        torsion_replacement=replacement)
            return _tabs[key]

        # FORCE-FIELD TRUST, once per molecule. The multireference probe is a
        # property of the molecule, not of a configuration, so it is computed
        # once; the cross-level frequency check needs both force fields and so
        # only exists when a correction level differs from the geometry level.
        diag = {}
        if RUN_DIAGNOSTICS:
            with contextlib.redirect_stdout(io.StringIO()):
                diag["multireference"] = multireference_diagnostic(
                    list(mol.elems), theory_coords)
                if corr_backend is not None:
                    from backend.spectral.centrifugal_distortion import normal_modes
                    masses = np.asarray(mol.masses, dtype=float)
                    om_base, _ = normal_modes(hessian_fn(theory_coords), masses)
                    om_corr, _ = normal_modes(corr_hessian_fn(corr_geom), masses)
                    diag["frequency_disagreement"] = frequency_disagreement(
                        om_base, om_corr,
                        f"{METHOD}/{BASIS}",
                        f"{CORR_METHOD or METHOD}/{CORR_BASIS or BASIS}")
                    diag["freqs_base_cm"] = np.sort(np.asarray(om_base, float)).tolist()
                    diag["freqs_corr_cm"] = np.sort(np.asarray(om_corr, float)).tolist()
                    # Do the two levels agree on the SHAPE, not just the
                    # frequencies? HF/6-31G puts isocyanic acid's H-N-C angle
                    # 30.34 deg from its published value where B3LYP is 1.14
                    # deg away, and nothing here noticed. It needs no
                    # reference: the two optimised geometries disagree by
                    # 29.19 deg on that coordinate, which is 8.6x the worst
                    # ordinary disagreement anywhere on this set.
                    diag["geometry_disagreement"] = geometry_disagreement(
                        theory_coords, corr_geom, list(mol.elems),
                        bonds=mol.bonds, angles=mol.angles,
                        label_a=f"{METHOD}/{BASIS}",
                        label_b=f"{CORR_METHOD or METHOD}/{CORR_BASIS or BASIS}")
            flags = [k for k, v in diag.items()
                     if isinstance(v, dict) and v.get("flagged")]
            if flags:
                print(f"  [trust] {mol.name}: FORCE FIELD SUSPECT "
                      f"({', '.join(flags)})", flush=True)
                for k in flags:
                    print(f"          {diag[k]['reason']}", flush=True)

        g_tensor = None
        for name in todo:
            cfg = CONFIGS[name]
            prior = offset_coords if cfg["offsets"] else theory_coords
            sigma_x = sigma_x_offset if cfg["offsets"] else SIGMA_X_ANG
            isos = build_isotopologues(mol, None)

            bob_params = None
            if cfg["bob"]:
                with contextlib.redirect_stdout(io.StringIO()):
                    bob_params = get_builtin_bob_params(list(mol.elems), None)
            if cfg["elec"]:
                if g_tensor is None:
                    with contextlib.redirect_stdout(io.StringIO()):
                        g_tensor = g_tensors_for_isotopologues(
                            list(mol.elems), theory_coords, isos,
                            method=METHOD, basis=BASIS)
                isos = electronic_shifted_isotopologues(
                    isos, g_tensor, float(np.sum(np.asarray(mol.masses))))

            if cfg["corr"] and corr_backend is None:
                raise SystemExit(
                    "configs including 'corr' need corr_method=/corr_basis= "
                    "so the correction level differs from the geometry level")
            ctbl, info = table_for(prior, cfg["lam"], cfg["corr"],
                                   torsion=cfg["torsion"])
            torsion_info = (torsion_for(prior, cfg["corr"])[1]
                            if cfg["torsion"] else None)
            targets = corrected_targets(mol, isos, ctbl,
                                        bob_params=bob_params,
                                        coords_ang=prior,
                                        defect_bias_scale=cfg["defect_scale"])

            # Both methods get the same prior centre and the same width; the
            # comparison is about mechanism, not about who was told to trust
            # the theory more. Mixed estimation is always handed the untracked
            # table: tracking is a property of having a geometry variable in
            # the objective, which it does not have.
            me_geom, _chi2 = mixed_estimation_fit(mol, targets, prior, sigma_x)
            if cfg["track"]:
                at = np.asarray(corr_geom if cfg["corr"] else prior, dtype=float)
                hfn_track = corr_hessian_fn if cfg["corr"] else hessian_fn

                def _fit(table, _p=prior, _s=sigma_x, _c=cfg, info=None):
                    return hybrid_fit(mol, isos, _p, table, _s,
                                      defect_scale=_c["defect_scale"],
                                      fit_cd=_c["fit_cd"], cd_weight=CD_WEIGHT,
                                      hessian_fn=hessian_fn, info=info)

                with contextlib.redirect_stdout(io.StringIO()):
                    tracked, track_info = self_consistent_correction_table(
                        hfn_track, at, isos, _fit,
                        scheme=cfg["scheme"],
                        **({"max_distance_ang": TRACK_MAX}
                           if TRACK_MAX is not None else {}),
                        cubic_scheme="normal_mode",
                        lam_freq_cm=LAM_FREQ_CM if cfg["lam"] else 0.0,
                        freq_scale=FREQ_SCALE,
                        harmonic_scheme=HARMONIC_SCHEME,
                        torsion_replacement=(torsion_for(prior, cfg["corr"])[0]
                                             if cfg["torsion"] else None))
                fit_info = {}
                hyb = _fit(tracked, info=fit_info)
                ctbl = tracked
            else:
                track_info = None
                fit_info = {}
                hyb = hybrid_fit(mol, isos, prior, ctbl, sigma_x,
                                 defect_scale=cfg["defect_scale"],
                                 fit_cd=cfg["fit_cd"], cd_weight=CD_WEIGHT,
                                 hessian_fn=hessian_fn, info=fit_info)

            _re_geom = getattr(mol, "equilibrium_geometry", None)
            entry = {
                #: The commit that produced this row. Compare only within one
                #: vintage; see code_vintage().
                "code_vintage": VINTAGE,
                "theory_rms_ma": rms_bond_error(mol, prior)[0],
                "me_rms_ma": rms_bond_error(mol, me_geom)[0],
                "hybrid_rms_ma": rms_bond_error(mol, hyb)[0],
                "theory_rms_deg": rms_angle_error(mol, prior)[0],
                "me_rms_deg": rms_angle_error(mol, me_geom)[0],
                "hybrid_rms_deg": rms_angle_error(mol, hyb)[0],
                # The bond scores above average each name's symmetry-equivalent
                # pairs, so they cannot see a structure whose equivalent bonds
                # differ. This is the largest such difference (mA) in each
                # leg's structure; the theory geometries' own is <= 0.022.
                # (The offsets prior once broke pyrimidine's and thiophene's
                # rings by 96-217 mA, unseen by the scores; T-78.)
                "bond_pair_spread_ma": {
                    "theory": bond_pair_spread_ma(mol, prior),
                    "me": bond_pair_spread_ma(mol, me_geom),
                    "hybrid": bond_pair_spread_ma(mol, hyb)},
                # The whole shape, which neither the averaged scores nor the
                # pair spread can see (an out-of-plane fold): each leg's
                # aligned RMSD to the reference and its point group, against
                # the theory minimum's (shape_fields; T-118). Report only.
                "shape": shape_fields(mol, theory_coords, prior, me_geom, hyb),
                # The hybrid fit's chi-square rescale checks: a check near 4
                # or 1/4 means the threshold could decide this row (N19).
                "chi2_rescale_checks": fit_info.get("chi2_rescale_checks"),
                # WHAT THE ERROR IS MEASURED AGAINST. Only an r_e reference
                # scores the engine alone: it is the quantity the engine
                # targets. An r_s or effective reference carries a
                # vibrational-averaging offset from r_e, so part of any error
                # against it belongs to the yardstick -- which is why ozone's
                # 1.00 mA sits at the resolution of its reference rather than
                # of the engine. Recorded per row because that caveat was
                # previously only a paragraph in this file's docstring, and a
                # number read out of the JSON carried no trace of it.
                # Why this number might not be trustworthy, on the same row
                # as the number. "force_field_suspect" true means at least one
                # diagnostic fired; the detail says which and why.
                "force_field_suspect": bool(any(
                    isinstance(v, dict) and v.get("flagged")
                    for v in diag.values())),
                "force_field_diagnostics": diag or None,
                "reference_type": str(getattr(mol, "structure_type", "effective")),
                # IS THE YARDSTICK ITSELF A GOOD FIT TO THESE CONSTANTS?
                #
                # The primary score above is a distance from the published
                # structure, and a distance is an error only if that structure
                # is the right answer. On the six molecules with an r_0
                # reference and enough observables, it is not: the engine's own
                # data-only fit reproduces the constants better than the
                # published structure in all six, while sitting a median 6.2
                # mAng away -- eight times the hybrid's own corrected error on
                # water. See residual_rms_sigma for the table.
                #
                # So these two numbers are what make the score readable. When
                # reference_rms_sigma exceeds hybrid_rms_sigma, the engine fit
                # the data better than the yardstick does and the reported
                # "error" is degeneracy, not accuracy.
                "reference_rms_sigma": residual_rms_sigma(isos, mol.geometry),
                "hybrid_rms_sigma": residual_rms_sigma(isos, hyb),
                "reference_is_equilibrium": bool(
                    getattr(mol, "structure_type", "effective") == "r_e"),
                # Scored against the published EQUILIBRIUM structure as well,
                # wherever one exists, because that is the quantity the engine
                # targets. Ozone is the case that shows why it matters: its two
                # references are 1.06 mA apart, so the same fit scores ~1.0 mA
                # against its r_s structure and far less against its r_e one.
                # Null where no r_e structure is published, which is seven of
                # the nine molecules and the honest state of the art here.
                **({} if _re_geom is None else {
                    "hybrid_rms_ma_vs_re": rms_bond_error(mol, hyb, _re_geom)[0],
                    "me_rms_ma_vs_re": rms_bond_error(mol, me_geom, _re_geom)[0],
                    "theory_rms_ma_vs_re": rms_bond_error(mol, prior, _re_geom)[0],
                    "hybrid_rms_deg_vs_re": rms_angle_error(mol, hyb, _re_geom)[0],
                    "re_source": str(getattr(mol, "geometry_re_source", "")
                                     or mol.structure_source),
                }),
                "n_species": len(isos),
                "sigma_x_ang": float(sigma_x),
                # How far the fit travelled off the expansion point, and so
                # how far the correction had to be tracked. Reported because a
                # tracked run that moved nothing and an untracked run are the
                # same run, and without this they are indistinguishable after
                # the fact.
                "track_distances_ang": (
                    [float(d) for d in track_info["distances_ang"]]
                    if track_info else None),
                "track_scheme": track_info["scheme"] if track_info else None,
                "fit_cd": bool(cfg["fit_cd"]),
                # What the torsional treatment actually did, or why it did
                # nothing. A row that silently fell back to the untreated
                # table and a row that was treated must be distinguishable
                # after the fact; cd_observed taught that lesson already.
                "torsion": bool(cfg["torsion"]),
                "torsion_applied": bool(cfg["torsion"] and torsion_info is not None
                                        and "rotor" in torsion_info),
                "torsion_info": torsion_info,
                "cd_weight": float(CD_WEIGHT) if cfg["fit_cd"] else 0.0,
                "track_skipped_beyond_ang": (
                    track_info["skipped_beyond_ang"] if track_info else None),
                "track_unstable_modes": (
                    list(track_info["unstable_modes"])
                    if track_info and track_info["unstable_modes"] else None),
                "corr_level": (f"{CORR_METHOD or METHOD}/{CORR_BASIS or BASIS}"
                               if cfg["corr"] else f"{METHOD}/{BASIS}"),
                "bob": bool(cfg["bob"]),
                "defect_scale": bool(cfg["defect_scale"]),
                "harmonic_scheme": HARMONIC_SCHEME,
                "lam_modes_cm": sorted({round(w, 1) for v in info.get("lam", {}).values()
                                        for w in v.get("modes_cm", [])}),
                "g_tensor": g_tensor if cfg["elec"] else None,
                "g_per_isotopologue": bool(cfg["elec"]),
                "loo_offsets_ma": {k: round(v * 1000.0, 2) for k, v in loo.items()}
                                  if cfg["offsets"] else None,
                # Which molecules the offsets were pooled from: rows of the
                # two pools must never be compared as if they were one.
                "offsets_pool": sorted(per_molecule_offsets) if cfg["offsets"] else None,
                # How many bonds each class offset averaged, their theory
                # lengths against this molecule's own, and which bonds have no
                # member within the tolerance (leave_one_out_class_diagnostic).
                "offsets_class_diagnostic": offsets_diag if cfg["offsets"] else None,
                # "validation": a molecule outside the pool, scored with the
                # whole pool's offsets rather than a leave-one-out table.
                "scored_set": SCORED_SET,
            }
            rec[name] = entry
            out[mol.key] = rec
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
            # The reference type rides on the printed line too. "vs r_e" is
            # the engine's own error; anything else shares the error with the
            # yardstick, and a figure read off a terminal should say which.
            _ref = str(getattr(mol, "structure_type", "effective"))
            _extra = ("" if _re_geom is None or _ref == "r_e"
                      else f"   (vs r_e {entry['hybrid_rms_ma_vs_re']:5.2f})")
            if entry.get("force_field_suspect"):
                _extra += "   [FORCE FIELD SUSPECT]"
            if entry["shape"]["hybrid_symmetry_lowered"]:
                _extra += (f"   [SYMMETRY LOWERED {entry['shape']['theory_minimum_point_group']}"
                           f" -> {entry['shape']['hybrid']['point_group']}]")
            print(f"  {mol.name:<22} {name:<9} theory {entry['theory_rms_ma']:6.2f}"
                  f"   ME {entry['me_rms_ma']:6.2f}"
                  f"   hybrid {entry['hybrid_rms_ma']:6.2f} mA"
                  f"   vs {_ref}{_extra}", flush=True)
        print(f"    ({(time.time() - t0) / 60:.1f} min)", flush=True)

    print(f"\n  written to {out_path}")


#: Molecule order used by the summary table.
_TABLE_ORDER = [
    "vinyl_fluoride", "acetyl_fluoride", "fluoroethane", "formyl_fluoride",
    "fluoroacetylene", "chlorofluoromethane", "water", "ozone",
    "isocyanic_acid",
]


def table_order(scored_set: str | None = None) -> list[str]:
    """Row order of the summary table for one scored set."""
    which = SCORED_SET if scored_set is None else scored_set
    return ([m.key for m in VALIDATION_SET] if which == "validation"
            else list(_TABLE_ORDER))

#: Levels the summary table reports, as (label, output-file tag).
_TABLE_LEVELS = [("RHF/6-31G", "hf_6-31g"), ("B3LYP/6-31G(d)", "b3lyp_6-31gd")]


def summary_rows(tables: dict, configs=None, order=None) -> dict:
    """Per level and molecule, (theory, ME, hybrid) all-bond RMS in mA, each
    leg at its own best configuration among ``configs`` (every configuration
    on file when None), with the vintages and configuration count used."""
    legs = ("theory_rms_ma", "me_rms_ma", "hybrid_rms_ma")
    out = {}
    for label, data in tables.items():
        rows, vintages, n_cfg = {}, set(), set()
        for key in (table_order() if order is None else order):
            recs = {c: v for c, v in (data.get(key) or {}).items()
                    if (configs is None or c in configs) and isinstance(v, dict)
                    and all(leg in v for leg in legs)}
            if not recs:
                continue
            rows[key] = tuple(min(v[leg] for v in recs.values()) for leg in legs)
            vintages |= {str(v.get("code_vintage", "unstamped")) for v in recs.values()}
            n_cfg |= set(recs)
        out[label] = {"rows": rows, "vintages": sorted(vintages), "configs": sorted(n_cfg)}
    return out


def print_summary_table(configs=None, results_dir=None) -> None:
    """Regenerate the results table in this module's docstring from the JSON.

    Each leg is reported at its own best configuration, independently. Picking
    one row per molecule -- the row where the hybrid does best -- would let the
    hybrid choose the settings the other two are then scored under, which
    flatters it: the mixed-estimation mean at RHF goes from 9.84 to 11.10 mA
    (rows at ba67cfe).

    The best of N configurations is still a selection, for all three legs,
    and it grows with N; ``configs=base`` gives the one-setting table, with no
    selection at all. The header names the configurations and code vintages
    the numbers come from, and says so when the vintages are mixed.
    """
    root = Path(results_dir) if results_dir is not None else _ROOT / "output"
    tables = {}
    for label, tag in _TABLE_LEVELS:
        path = results_path(root, tag)
        tables[label] = json.loads(path.read_text(encoding="utf-8")) \
            if path.exists() else {}
    order = table_order()
    summary = summary_rows(tables, configs, order)

    for label, _ in _TABLE_LEVELS:
        info = summary[label]
        how = ("one configuration, " + info["configs"][0] if len(info["configs"]) == 1
               else f"best of {len(info['configs'])} configurations per leg")
        print(f"  {label}: {how}; code vintage {', '.join(info['vintages']) or '-'}"
              + ("   MIXED VINTAGES: do not compare" if len(info["vintages"]) > 1 else ""))
    head = " " * 23
    for label, _ in _TABLE_LEVELS:
        head += f"{label:^24s}"
    print(head)
    print(" " * 23 + 2 * f"{'theory':>8s}{'ME':>6s}{'hybrid':>8s}  ")

    for key in order:
        line = f"  {key.replace('_', ' '):<21s}"
        for label, _ in _TABLE_LEVELS:
            vals = summary[label]["rows"].get(key)
            if vals is None:
                line += f"{'-':>8s}{'-':>6s}{'-':>8s}  "
                continue
            line += f"{vals[0]:8.2f}{vals[1]:6.2f}{vals[2]:8.2f}  "
        print(line)
    line = f"  {'MEAN':<21s}"
    for label, _ in _TABLE_LEVELS:
        rows = list(summary[label]["rows"].values())
        n = max(len(rows), 1)
        means = [sum(r[i] for r in rows) / n for i in range(3)]
        line += f"{means[0]:8.2f}{means[1]:6.2f}{means[2]:8.2f}  "
    print(line)
    for label, _ in _TABLE_LEVELS:
        rows = list(summary[label]["rows"].values())
        if rows:
            best = sum(r[2] < min(r[0], r[1]) for r in rows)
            over_me = sum(r[2] < r[1] for r in rows)
            over_th = sum(r[2] < r[0] for r in rows)
            print(f"  {label}: hybrid best of three on {best}/{len(rows)}, beats mixed "
                  f"estimation on {over_me}/{len(rows)}, theory on {over_th}/{len(rows)}")


if __name__ == "__main__":
    if "--table" in sys.argv:
        print_summary_table(WANT_CONFIGS or None, RESULTS_DIR)
    else:
        main()
