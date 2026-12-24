"""Metrics: MAE, RMSE, R^2 in the three label modes, and error by cell size."""
from __future__ import annotations

import numpy as np
import torch

from .data import to_device

@torch.no_grad()
def evaluate(net, loader, device, labels=True, amp=False):
    """MAE, RMSE, R^2 in real units, plus the predictions."""
    net.eval()
    ys, ps = [], []
    for batch in loader:
        b = to_device(batch, device)
        with torch.autocast(device.type, enabled=amp):
            ps.append(net.predict(b, labels=labels).float().cpu())
        ys.append(b['y'].cpu())
    y, p = torch.cat(ys).double().numpy(), torch.cat(ps).double().numpy()
    err = p - y
    return {'mae': float(np.abs(err).mean()), 'rmse': float(np.sqrt((err ** 2).mean())),
            'r2': float(1.0 - (err ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))}, y, p

def size_report(n_atoms, y, p, edges=(1, 5, 10, 20, 30, 40, 60, 10 ** 6)):
    """MAE by number of atoms in the cell: where the error of a split comes from."""
    n_atoms, err = np.asarray(n_atoms), np.abs(np.asarray(p) - np.asarray(y))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (n_atoms >= lo) & (n_atoms < hi)
        if m.any():
            rows.append({'atoms': f"{lo}-{hi - 1}" if hi < 10 ** 6 else f">={lo}", 'crystals': int(m.sum()),
                         'mae': float(err[m].mean()), 'median_ae': float(np.median(err[m]))})
    return rows


__all__ = ["evaluate", "size_report"]
