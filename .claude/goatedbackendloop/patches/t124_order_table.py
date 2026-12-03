"""(T-124, N1) The hand bond-order table, fixed to ONE convention before the automatic step is run.

Convention: a bond's order is its Kekule order where the ring (or chain) has one Kekule
structure; 1.5 where a six-membered aromatic ring has two (pyridine, pyrimidine); 1.5 for
ozone's O-O (two structures). Default 1 for any named bond not listed.
Changes from T-121/T-123's ORDER (t122/h_cc/offsets.py), made 2026-12-03 ~09:30 UTC before
the prototype existed:
  thiophene C3-C4 1.5 -> 1   (Kekule: C2=C3, C4=C5; the T-123 check's finding)
  thiazole  N3-C4 1.5 -> 1   (Kekule: C2=N3, C4=C5; same reading; no effect on any offset)
  C-S references (t116/csref.py) had no entries; assigned by chemistry: thiirane S-C 1,
  thioketene S-C 2 (H2C=C=S), thiadiazoles' ring C-S 1, isothiocyanic acid C-S 2 (H-N=C=S).
The C-C references' ORDER_CC (t122/ccref) is unchanged.
"""
ORDER = {
    "vinyl_fluoride": {"C1=C2": 2}, "acetyl_fluoride": {"C1=O": 2}, "formyl_fluoride": {"C=O": 2},
    "fluoroacetylene": {"C#C": 3}, "ozone": {"O-O": 1.5}, "isocyanic_acid": {"N-C": 2, "C-O": 2},
    "hydrogen_cyanide": {"C-N": 3}, "formaldehyde": {"C=O": 2}, "thioformaldehyde": {"C=S": 2},
    "ketene": {"C1=C2": 2, "C1=O": 2}, "sulfur_dioxide": {"S-O": 2},
    "pyrimidine": {"C2-N1": 1.5, "N1-C6": 1.5, "C4-C5": 1.5},
    "thiophene": {"C2-C3": 2, "C3-C4": 1},
    "thiazole": {"C2-N3": 2, "N3-C4": 1, "C4-C5": 2},
    "formic_acid": {"C=O": 2},
    "acrolein": {"C2=C3": 2, "C1=O": 2},
    "pyridine": {"N-C2": 1.5, "C2-C3": 1.5, "C3-C4": 1.5},
    "maleic_anhydride": {"C1=C2": 2, "C3=O7": 2},
    # C-S references (T-116), by chemistry
    "thiirane": {"S-C": 1}, "thioketene": {"S-C": 2}, "thiadiazole_134": {"S-C": 1},
    "thiadiazole_123": {"C-S": 1}, "thiadiazole_124": {"C-S": 1}, "isothiocyanic_acid": {"C-S": 2},
    # C-C references (T-123), = ccref.ORDER_CC
    "allene": {"C=C": 2}, "cis_chfchcl": {"C1=C2": 2},
    "cyclobutene": {"C1=C2": 2, "C2-C3": 1, "C3-C4": 1},
    "trans_glyoxal": {"C-C": 1}, "diacetylene": {"C-C": 1},
}


def order(key, name):
    return ORDER.get(key, {}).get(name, 1)
