"""Dataset, batching and training-split statistics.

Expected layout (one folder per split)::

    <root>/<split>/<split>.npz          # key 'graph_dict': {material_id: record}
    <root>/<split>/<split>.csv          # one row per crystal, target column(s)
    <root>/<split>/<split>_config.json  # optional, 'element_properties'

See ``docs/data_format.md`` for the fields of a record.
"""
from __future__ import annotations

import os
import pickle
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

try:
    from tqdm import tqdm
except ImportError:                                   # keep the package usable without tqdm
    def tqdm(it=None, **kw):
        return it

from .constants import N_SG, N_WYCK, PAD_DIST
from .geometry import lattice_features, periodic_knn
from .symmetry import compute_symmetry_labels

def _scalar(v, default=None):
    return default if v is None else np.asarray(v).ravel()[0]

SG_COLUMNS = ('space_group', 'spacegroup', 'spacegroup.number', 'spacegroup_number',
              'space_group_number', 'sg_number', 'sg')

class CrystalDataset(Dataset):
    """One item per crystal, every atom of the cell kept. Labels, neighbours and lattice
    features are computed once and cached in `cache_dir`."""

    def __init__(self, root, split, target, max_atoms=None, symprec=0.1, label_source='spglib',
                 cache_dir=None, k=16, cutoff=8.0, lattice='reduced'):
        path = os.path.join(root, split)
        with np.load(os.path.join(path, f"{split}.npz"), allow_pickle=True) as f:
            graphs = f['graph_dict'].item()
        df = pd.read_csv(os.path.join(path, f"{split}.csv"))
        if target not in df.columns:
            raise ValueError(f"target '{target}' is not a column of {split}.csv; "
                             f"columns: {list(df.columns)}")
        by_id = 'material_id' in df.columns
        if by_id:
            df = df.set_index('material_id')
            df = df[~df.index.duplicated()]
        sg_col = next((c for c in SG_COLUMNS if c in df.columns), None)
        self.split, self.items, self.ids = split, [], []
        skipped = 0
        n_lab = n_fail = n_agree = 0
        lab_cache, lab_path, lab_dirty = {}, None, False
        geo_cache, geo_path, geo_dirty = {}, None, False
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            lab_path = os.path.join(cache_dir, f"symlabels_{split}_sp{symprec:g}.pkl")
            geo_path = os.path.join(cache_dir, f"geometry_{split}_k{k}_rc{cutoff:g}_{lattice}_sp{symprec:g}.pkl")
            if label_source == 'spglib' and os.path.exists(lab_path):
                with open(lab_path, 'rb') as fh:
                    lab_cache = pickle.load(fh)
            if os.path.exists(geo_path):
                with open(geo_path, 'rb') as fh:
                    geo_cache = pickle.load(fh)
        for kk, (name, g) in enumerate(tqdm(graphs.items(), total=len(graphs),
                                           desc=f"  {split}", leave=False)):
            try:
                row = df.loc[name] if by_id else df.iloc[kk]
                csv_sg = int(row[sg_col]) if sg_col and pd.notna(row[sg_col]) else 1
                item = self._parse(g, float(row[target]), csv_sg)
            except (KeyError, ValueError, IndexError, np.linalg.LinAlgError):
                skipped += 1
                continue
            n = len(item['Z'])
            if max_atoms and n > max_atoms:
                skipped += 1
                continue
            if label_source == 'spglib':
                lab = lab_cache.get(name, 0)
                if lab == 0 or (lab is not None and len(lab['wyck']) != n):
                    lab = compute_symmetry_labels(item['Z'], item['frac'], item['L'], symprec)
                    lab_cache[name] = lab
                    lab_dirty = True
                if lab is None:
                    item.update(sg=N_SG, wyck=np.full(n, N_WYCK, dtype=np.int64), lab_ok=False)
                    n_fail += 1
                else:
                    item.update(sg=lab['sg'], wyck=lab['wyck'], mult=lab['mult'],
                                nfree=lab['nfree'], lab_ok=True)
                    n_lab += 1
                    n_agree += int(lab['sg'] == item['csv_sg'])
            geo = geo_cache.get(name)
            if geo is None or len(geo[0]) != n:
                nbr, vec = periodic_knn(item['frac'], item['L'], k, cutoff)
                geo = (nbr, vec, lattice_features(item['Z'], item['frac'], item['L'], lattice, symprec))
                geo_cache[name] = geo
                geo_dirty = True
            item.update(nbr=geo[0], vec=geo[1], lat=geo[2])
            self.items.append(item)
            self.ids.append(name)
        if not self.items:
            raise RuntimeError(f"no usable crystals in {path}")
        for dirty, pth, obj in ((lab_dirty, lab_path, lab_cache), (geo_dirty, geo_path, geo_cache)):
            if dirty and pth:
                with open(pth + '.tmp', 'wb') as fh:
                    pickle.dump(obj, fh, protocol=4)
                os.replace(pth + '.tmp', pth)
        n = np.array([len(it['Z']) for it in self.items])
        deg = np.mean([(np.linalg.norm(it['vec'], axis=-1) < cutoff).sum(1).mean() for it in self.items])
        print(f"  [{split}] {len(self.items)} crystals ({skipped} skipped), "
              f"atoms per cell: mean {n.mean():.1f}, max {n.max()}; "
              f"neighbours within {cutoff:g} A: mean {deg:.1f} of {k}")
        if label_source == 'spglib':
            nl = max(n_lab, 1)
            nfr = np.concatenate([it['nfree'] for it in self.items if it['lab_ok']]) if n_lab else np.zeros(1)
            agree = (f"group agrees with CSV column '{sg_col}' for {100.0 * n_agree / nl:.1f}%" if sg_col
                     else "no space-group column in the CSV to compare with")
            print(f"           symmetry labels (spglib, symprec {symprec:g}): {n_lab} ok, {n_fail} failed; "
                  f"{agree}; atoms by free parameters 0/1/2/3: "
                  + "/".join(f"{100.0 * np.mean(nfr == q):.0f}%" for q in range(4)))

    @staticmethod
    def _parse(g, y, csv_sg):
        Z = np.asarray(g['node_features']).reshape(-1).astype(np.int64)
        n = len(Z)
        L = np.asarray(g['lattice_matrix'], dtype=np.float64)
        if L.size != 9:
            raise ValueError("lattice_matrix is not 3x3")
        L = L.reshape(3, 3)
        if 'frac_coords' in g:
            frac = np.asarray(g['frac_coords'], dtype=np.float64).reshape(-1, 3)
        else:
            frac = np.asarray(g['cart_coords'], dtype=np.float64).reshape(-1, 3) @ np.linalg.inv(L)
        if n == 0 or len(frac) != n or not np.isfinite(y) or abs(np.linalg.det(L)) < 1e-6:
            raise ValueError("bad record")

        def per_atom(key, default):
            v = g.get(key)
            v = np.asarray(v).reshape(-1) if v is not None else np.empty(0)
            return v.astype(np.int64) if len(v) == n else np.full(n, default, dtype=np.int64)

        mined = int(_scalar(g.get('space_group'), 1))
        ok = g.get('symmetry_ok')
        ok = bool(_scalar(ok)) if ok is not None else mined > 1
        sg = mined if ok else csv_sg
        return {'Z': Z, 'frac': (frac % 1.0).astype(np.float32), 'L': L.astype(np.float32),
                'sg': int(np.clip(sg, 1, N_SG)) - 1,
                'wyck': np.clip(per_atom('wyckoff_indices', 0), 0, N_WYCK - 1),
                'mult': np.maximum(per_atom('wyckoff_multiplicity', 1), 1),
                'nfree': np.clip(per_atom('wyckoff_n_free', 3), 0, 3),
                'y': float(y), 'csv_sg': int(np.clip(csv_sg, 1, N_SG)) - 1, 'lab_ok': True}

    def apply_vocab(self, z_to_idx):
        for it in self.items:
            it['types'] = np.array([z_to_idx[int(z)] for z in it['Z']], dtype=np.int64)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

def collate(items):
    """Pad to the largest crystal of the batch. mask marks real atoms."""
    B, N = len(items), max(len(it['types']) for it in items)
    K = items[0]['nbr'].shape[1]
    types = torch.zeros(B, N, dtype=torch.long)
    wyck = torch.zeros(B, N, dtype=torch.long)
    nbr = torch.zeros(B, N, K, dtype=torch.long)
    vec = torch.zeros(B, N, K, 3)
    vec[..., 0] = PAD_DIST
    mask = torch.zeros(B, N, dtype=torch.bool)
    for b, it in enumerate(items):
        n = len(it['types'])
        types[b, :n] = torch.as_tensor(it['types'])
        wyck[b, :n] = torch.as_tensor(it['wyck'])
        nbr[b, :n] = torch.as_tensor(it['nbr'].astype(np.int64))
        vec[b, :n] = torch.as_tensor(it['vec'])
        mask[b, :n] = True
    return {'types': types, 'wyck': wyck, 'nbr': nbr, 'vec': vec, 'mask': mask,
            'lat': torch.as_tensor(np.stack([it['lat'] for it in items])),
            'sg': torch.tensor([it['sg'] for it in items], dtype=torch.long),
            'lab_ok': torch.tensor([it.get('lab_ok', True) for it in items], dtype=torch.bool),
            'y': torch.tensor([it['y'] for it in items], dtype=torch.float32)}

def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}

def compute_statistics(ds, atomic_numbers, elem_feat):
    """Everything the model takes from the training split, as tables (numpy)."""
    ys = np.array([it['y'] for it in ds.items], dtype=np.float64)
    lf = np.stack([it['lat'] for it in ds.items]).astype(np.float64)
    # (space group, Wyckoff letter) -> [log2 multiplicity / 8, free parameters / 3]
    # taken as the most frequent value over all labelled atoms of the training split
    wk = np.zeros((N_SG + 1, N_WYCK + 1, 2), dtype=np.float32)
    cm, cf = defaultdict(Counter), defaultdict(Counter)
    for it in ds.items:
        if not it.get('lab_ok', True):
            continue
        for w, m, f in set(zip(it['wyck'].tolist(), it['mult'].tolist(), it['nfree'].tolist())):
            cm[(it['sg'], w)][m] += 1
            cf[(it['sg'], w)][f] += 1
    for (s, w), c in cm.items():
        wk[s, w, 0] = np.log2(max(c.most_common(1)[0][0], 1)) / 8.0
        wk[s, w, 1] = cf[(s, w)].most_common(1)[0][0] / 3.0
    return {'y_mean': ys.mean(), 'y_std': max(ys.std(), 1e-6),
            'lat_mean': lf.mean(0), 'lat_std': np.maximum(lf.std(0), 1e-3),
            'wk_feat': wk, 'elem_feat': np.asarray(elem_feat, dtype=np.float32),
            'atomic_numbers': np.asarray(atomic_numbers, dtype=np.int64)}


__all__ = ["CrystalDataset", "collate", "to_device", "compute_statistics", "SG_COLUMNS"]
