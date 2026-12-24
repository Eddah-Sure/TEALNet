"""Prediction for new structures (pymatgen ``Structure`` objects or CIF files)."""
from __future__ import annotations

import numpy as np
import torch

from .constants import N_SG, N_WYCK
from .data import collate, to_device
from .geometry import lattice_features, periodic_knn
from .symmetry import compute_symmetry_labels

def structure_to_item(structure, z_to_idx, cfg, labels=True):
    """pymatgen Structure -> one dataset-style item. With labels=True the space group
    and Wyckoff letters come from spglib, exactly as for the training set."""
    Z = [sp.Z for sp in structure.species]
    missing = sorted({z for z in Z if z not in z_to_idx})
    if missing:
        raise ValueError(f"elements {missing} are not in the model's vocabulary")
    n = len(Z)
    frac = (np.asarray(structure.frac_coords) % 1.0).astype(np.float32)
    L = np.asarray(structure.lattice.matrix, dtype=np.float32)
    nbr, vec = periodic_knn(frac, L, cfg.k, cfg.cutoff)
    item = {'Z': np.array(Z), 'types': np.array([z_to_idx[z] for z in Z], dtype=np.int64),
            'frac': frac, 'L': L, 'nbr': nbr, 'vec': vec,
            'lat': lattice_features(Z, frac, L, cfg.lattice, cfg.symprec),
            'sg': N_SG, 'wyck': np.full(n, N_WYCK, dtype=np.int64), 'y': float('nan'), 'lab_ok': False}
    if labels:
        lab = compute_symmetry_labels(Z, frac, L, cfg.symprec)
        if lab is not None:
            item.update(sg=lab['sg'], wyck=lab['wyck'], mult=lab['mult'], nfree=lab['nfree'], lab_ok=True)
    return item

@torch.no_grad()
def predict_structures(net, structures, device, labels=True, batch_size=64):
    """Property predictions (real units) for a list of pymatgen Structures."""
    net.eval()
    z_to_idx = {int(z): i for i, z in enumerate(net.atomic_numbers.tolist())}
    items = [structure_to_item(s, z_to_idx, net.cfg, labels) for s in structures]
    out = []
    for i in range(0, len(items), batch_size):
        b = to_device(collate(items[i:i + batch_size]), device)
        out.append(net.predict(b, labels=labels).cpu())
    return torch.cat(out).numpy()


def predict_cif(checkpoint, paths, device=None, labels=True, batch_size=64):
    """Load a checkpoint and predict the target for a list of CIF files.

    Returns a numpy array in the units of the training target. ``labels`` is
    'full', 'sg', 'none' or a bool (True = 'full', False = 'none').
    """
    from pymatgen.core import Structure

    from .checkpoint import load_checkpoint
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    net = load_checkpoint(checkpoint, device)
    structures = [Structure.from_file(p) for p in paths]
    return predict_structures(net, structures, device, labels=labels, batch_size=batch_size)


__all__ = ["structure_to_item", "predict_structures", "predict_cif"]
