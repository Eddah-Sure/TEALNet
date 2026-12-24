"""Space-group and Wyckoff labels of a crystal, computed with spglib.

For every atom TEAL uses the Wyckoff letter, the multiplicity of its position in
the conventional cell and the number of free positional parameters (0-3), which
is the trace of the averaged stabiliser (the site projector).
"""
from __future__ import annotations

import numpy as np

from .constants import N_SG, N_WYCK, WYCK_LETTERS

def _ds_get(ds, key):
    return ds[key] if isinstance(ds, dict) else getattr(ds, key)

def letter_index(w):
    """Wyckoff letter -> 0..26 (a..z, then the 27th letter)."""
    i = WYCK_LETTERS.find(str(w)[:1])
    return i if i >= 0 else N_WYCK - 1

def compute_symmetry_labels(Z, frac, L, symprec=0.1):
    """Per-atom symmetry labels of one crystal from spglib, in the input atom order.

    Returns None if spglib fails, otherwise a dict
        sg     space group, 0-based (number - 1)
        wyck   Wyckoff letter index per atom
        mult   Wyckoff multiplicity per atom IN THE CONVENTIONAL CELL
        nfree  free parameters of the site (0..3) per atom
    """
    import spglib
    Z = [int(z) for z in Z]
    L = np.asarray(L, dtype=np.float64).reshape(3, 3)
    frac = np.asarray(frac, dtype=np.float64).reshape(-1, 3)
    n = len(Z)
    try:
        ds = spglib.get_symmetry_dataset((L, frac, Z), symprec=symprec)
    except Exception:
        return None
    if ds is None:
        return None
    sg = int(_ds_get(ds, 'number'))
    letters = list(_ds_get(ds, 'wyckoffs'))
    eq = np.asarray(_ds_get(ds, 'equivalent_atoms'), dtype=np.int64)
    rots = np.asarray(_ds_get(ds, 'rotations'), dtype=np.float64).reshape(-1, 3, 3)
    trans = np.asarray(_ds_get(ds, 'translations'), dtype=np.float64).reshape(-1, 3)
    n_std = len(_ds_get(ds, 'std_types'))
    if len(letters) != n or len(eq) != n or n_std == 0:
        return None
    orbit = np.bincount(eq, minlength=n)[eq]
    mult = np.maximum(np.rint(orbit * (n_std / n)).astype(np.int64), 1)
    tol = max(1.5 * symprec, 1e-3)
    dof_rep = {}
    for r in np.unique(eq):
        img = np.einsum('kij,j->ki', rots, frac[r]) + trans
        d = img - frac[r]
        d -= np.rint(d)
        stab = np.linalg.norm(d @ L, axis=1) < tol
        if not stab.any():
            stab = np.zeros(len(rots), dtype=bool)
            stab[0] = True
        dof_rep[int(r)] = int(np.clip(np.rint(np.trace(rots[stab].mean(0))), 0, 3))
    nfree = np.array([dof_rep[int(e)] for e in eq], dtype=np.int64)
    wyck = np.array([letter_index(w) for w in letters], dtype=np.int64)
    return {'sg': int(np.clip(sg, 1, N_SG)) - 1, 'wyck': wyck, 'mult': mult, 'nfree': nfree}


__all__ = ["letter_index", "compute_symmetry_labels"]
