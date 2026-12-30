"""The six molecules of the paper's blind test (decision D-516).

The list and the rule that made it were written down before any calculation on
these molecules: every candidate of a literature search whose published
equilibrium structure has each distinct bond fitted, bonds to hydrogen included,
with vibrational corrections from MP2 or better, and whose constants are all
free to read. They are scored once, by the settings of the paper's main runs,
and never averaged with the validation set. Neither the class offsets nor any
setting has seen them.

They are kept apart from dev.validation_references because their references are
less certain than that set's bar (RE_REFERENCE_MAX_UNCERTAINTY_MA) asks for:

* cyclopropenone states 1.2 mA (one standard deviation) and propadienylidene
  about 1 mA (the authors' estimate), so means are also given without the two;
* pyruvic acid's source prints no uncertainty;
* methacrylonitrile's 0.8 mA is two standard deviations, 0.4 at one, and its
  source holds one angle at a computed value;
* cyclopentadiene (0.35 mA) and peroxyformic acid (0.3 mA) do not state the
  level of theirs.

Each entry was transcribed from the sources by one reader and typed again from
the page images by a second, with no difference.
"""

from __future__ import annotations

from dataclasses import replace

from dev.validation_molecules import (
    cyclopentadiene,
    cyclopropenone,
    methacrylonitrile,
    peroxyformic_acid,
    propadienylidene,
    pyruvic_acid,
)
from dev.validation_references import reference_molecule

ENTRY_MODULES = (cyclopentadiene, cyclopropenone, methacrylonitrile, peroxyformic_acid, propadienylidene, pyruvic_acid)
ENTRIES = {m.ENTRY["key"]: m.ENTRY for m in ENTRY_MODULES}

#: Smith 2023 (thesis), Fig. 6.6 caption: the structure's uncertainties are 2-sigma (C2-C4, 0.8 mA).
ONE_SIGMA_UNCERTAINTY_MA = {"methacrylonitrile": 0.4}
NOT_SCORED = {"methacrylonitrile": methacrylonitrile.NOT_IN_STRUCTURE_FIT}
#: The references that state 1 mA or more: means are also given without them.
COARSE = ("cyclopropenone", "propadienylidene")


def _blind(entry: dict):
    mol = reference_molecule(entry)
    # Two conventions of the validation set. A species the authors left out of their own structure is not
    # scored: two of methacrylonitrile's 34. A constant the source held fixed is no measurement, so it is
    # absent: A0 of cyclopropenone's 18O species.
    fixed = {sp["label"]: sp["printed_sigma_mhz"] for sp in entry["species"] if sp.get("printed_sigma_mhz")}
    species = []
    for sp in mol.species:
        if sp.label in fixed:
            sigma = fixed[sp.label]
            sp = replace(sp, abc_mhz=tuple(None if s is None else v for v, s in zip(sp.abc_mhz, sigma)), measured_sigma_mhz=tuple(sigma))
        if sp.label not in NOT_SCORED.get(mol.key, ()):
            species.append(sp)
    return replace(mol, species=species, geometry_re_uncertainty_ma=ONE_SIGMA_UNCERTAINTY_MA.get(mol.key, mol.geometry_re_uncertainty_ma))


BLIND_SET = [_blind(e) for e in ENTRIES.values()]
