"""Periodic geometry: exact k-nearest-neighbour search and lattice features."""
from __future__ import annotations

import numpy as np

from .constants import PAD_DIST

def periodic_knn(frac, L, k, cutoff, max_images=12, budget=6_000_000):
    """The k nearest atoms of every atom over ALL periodic images, exactly.

    frac (n,3) fractional coordinates, L (3,3) lattice with the vectors as rows.
    Returns nbr (n,k) int32 = index j of the neighbour and vec (n,k,3) float32 =
    Cartesian r_j - r_i, sorted by distance. Slots without a neighbour inside `cutoff`
    hold index 0 and a vector of length PAD_DIST.

    The number of images searched along each lattice direction is floor(cutoff / h) + 1,
    h being the spacing of the lattice planes of that direction, which is enough to reach
    every pair closer than `cutoff` whatever the shape of the cell."""
    frac = np.asarray(frac, dtype=np.float64).reshape(-1, 3) % 1.0
    L = np.asarray(L, dtype=np.float64).reshape(3, 3)
    n = len(frac)
    h = 1.0 / np.maximum(np.linalg.norm(np.linalg.inv(L), axis=0), 1e-12)
    m = np.minimum(np.floor(cutoff / h).astype(int) + 1, max_images)
    ax = [np.arange(-q, q + 1) for q in m]
    shifts = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3).astype(np.float64)
    S = len(shifts)
    zero = int(np.flatnonzero((shifts == 0).all(1))[0])
    nbr = np.zeros((n, k), dtype=np.int32)
    vec = np.zeros((n, k, 3), dtype=np.float32)
    vec[..., 0] = PAD_DIST
    kk = min(k, n * S - 1)
    if kk <= 0:
        return nbr, vec
    rows = max(1, budget // (n * S * 3))
    for lo in range(0, n, rows):
        hi = min(n, lo + rows)
        df = frac[None, :, :] - frac[lo:hi, None, :]                        # (R,n,3)  f_j - f_i
        cart = (df[:, :, None, :] + shifts[None, None]) @ L                 # (R,n,S,3)
        d = np.linalg.norm(cart, axis=-1)
        d[np.arange(hi - lo), np.arange(lo, hi), zero] = np.inf             # the atom itself
        d = d.reshape(hi - lo, n * S)
        idx = np.argpartition(d, kk - 1, axis=1)[:, :kk]
        dk = np.take_along_axis(d, idx, 1)
        order = np.argsort(dk, axis=1, kind='stable')
        idx, dk = np.take_along_axis(idx, order, 1), np.take_along_axis(dk, order, 1)
        v = np.take_along_axis(cart.reshape(hi - lo, n * S, 3), idx[..., None], 1)
        ok = dk < cutoff
        nbr[lo:hi, :kk] = np.where(ok, idx // S, 0)
        vec[lo:hi, :kk] = np.where(ok[..., None], v, vec[lo:hi, :kk])
    return nbr, vec

def _lattice_features(L, n_atoms):
    lens = np.linalg.norm(L, axis=1)
    def ang(i, j):
        return np.degrees(np.arccos(np.clip(L[i] @ L[j] / (lens[i] * lens[j] + 1e-12), -1, 1)))
    vpa = abs(np.linalg.det(L)) / max(n_atoms, 1)
    return np.array([*np.log(np.maximum(lens, 1e-3)), ang(1, 2), ang(0, 2), ang(0, 1),
                     np.log(max(vpa, 1e-3))], dtype=np.float32)

def lattice_features(Z, frac, L, mode='reduced', symprec=0.1):
    """(7,): log a, log b, log c, alpha, beta, gamma, log volume per atom.

    mode 'raw'      the cell as given (v2). A supercell or a conventional cell of the same
                    crystal gives a different vector.
    mode 'reduced'  the Niggli-reduced primitive cell found by spglib: one vector per
                    crystal, whatever cell it was written in. Falls back to 'raw' if
                    spglib cannot reduce the cell."""
    L = np.asarray(L, dtype=np.float64).reshape(3, 3)
    n = len(Z)
    raw = _lattice_features(L, n)
    if mode != 'reduced':
        return raw
    try:
        import spglib
        cell = spglib.standardize_cell((L, np.asarray(frac, dtype=np.float64), [int(z) for z in Z]),
                                       to_primitive=True, no_idealize=True, symprec=symprec)
        Lp = np.asarray(cell[0], dtype=np.float64) if cell is not None else L
        Lr = spglib.niggli_reduce(Lp, eps=1e-5)
        if Lr is None or abs(np.linalg.det(Lr)) < 1e-6:
            return raw
        out = _lattice_features(np.asarray(Lr, dtype=np.float64), 1)
        out[6] = raw[6]                                   # volume per atom does not depend on the cell
        return out
    except Exception:
        return raw


__all__ = ["periodic_knn", "lattice_features"]
