"""Saving and loading self-contained TEAL checkpoints.

Checkpoints written by the original ``AtomPropertyNet v3`` notebook cell
(``atom_property.pt``) have the same layout and load unchanged.
"""
from __future__ import annotations

from dataclasses import asdict, fields

import torch

from .model import TEAL, Config

def save_checkpoint(path, net):
    torch.save({'cfg': asdict(net.cfg), 'model': net.state_dict()}, path)

def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    known = {f.name for f in fields(Config)}
    net = TEAL(Config(**{k: v for k, v in ck['cfg'].items() if k in known})).to(device)
    net.load_state_dict(ck['model'])
    return net.eval()


__all__ = ["save_checkpoint", "load_checkpoint"]
