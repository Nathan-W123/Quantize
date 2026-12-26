"""One worker process for PySCFBackend.run_hessians (opt-in hessian_workers, T-181).

    python pyscf_hessian_worker.py <repo root> <job.npz> <out.npz>

The job file holds the backend's settings (JSON), the reference density every
SCF here starts from, and the geometries; the worker computes each analytic
Hessian in turn with run_hessian and writes the energies, gradients and
Hessians, in order. Its own threads come from OMP_NUM_THREADS, which
run_hessians sets. A separate script rather than a multiprocessing pool: a
spawned pool re-imports the caller's main module, which re-runs any script
that has no ``if __name__ == "__main__"`` guard, and a forked one can hang on
the parent's OpenMP threads.
"""

import json
import os
import sys
from pathlib import Path


def _die_with_parent():
    """Ask the kernel to SIGTERM this worker when its parent dies (an
    interrupted or killed fit), so workers are not left computing; Linux only,
    elsewhere a no-op. The fit's pid comes in QUANTIZE_HESSIAN_PARENT: if that
    process is already gone by the time the request is made (it died while this
    worker started), exit at once. Liveness, not equality with the parent's pid,
    so a launcher between the two (a wrapper script that does not exec) is not
    taken for a dead fit."""
    try:
        import ctypes
        import signal
        if ctypes.CDLL(None).prctl(1, int(signal.SIGTERM)) != 0:     # PR_SET_PDEATHSIG
            return
    except (OSError, AttributeError):
        return
    parent = os.environ.get("QUANTIZE_HESSIAN_PARENT")
    if parent:
        try:
            os.kill(int(parent), 0)
        except ProcessLookupError:
            os._exit(3)
        except (PermissionError, ValueError):
            pass


def main(argv):
    _die_with_parent()
    root, job, out = argv[1], argv[2], argv[3]
    sys.path[:0] = [str(Path(root) / ".github"), str(Path(root))]
    import numpy as np

    from dev.pyscf_backend import PySCFBackend

    z = np.load(job, allow_pickle=False)
    spec = json.loads(str(z["spec"]))
    dm0 = np.array(z["dm0"]) if bool(z["has_dm0"]) else None
    be = PySCFBackend(**spec)
    energies, grads, hessians = [], [], []
    for coords in np.asarray(z["coords"], dtype=float):
        # Every geometry starts from the same density, so a result does not
        # depend on which worker ran it or in what order.
        be._cache = {}
        be._last_dm = None if dm0 is None else dm0.copy()
        r = be.run_hessian(coords)
        energies.append(float(r.energy))
        grads.append(np.asarray(r.gradient_bohr, dtype=float))
        hessians.append(np.asarray(r.hessian_bohr, dtype=float))
    tmp = out + ".tmp.npz"
    np.savez(tmp, energy=np.asarray(energies), gradient=np.asarray(grads), hessian=np.asarray(hessians))
    os.replace(tmp, out)


if __name__ == "__main__":
    main(sys.argv)
