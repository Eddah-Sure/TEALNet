import numpy as np

import teal
from conftest import rutile


def test_rutile_labels():
    Z, frac, L = rutile()
    lab = teal.compute_symmetry_labels(Z, frac, L, symprec=0.1)
    assert lab["sg"] == 136 - 1
    letters = ["abcdefghijklmnopqrstuvwxyzA"[w] for w in lab["wyck"]]
    assert letters[:2] == ["a", "a"] and set(letters[2:]) == {"f"}
    assert list(lab["mult"]) == [2, 2, 4, 4, 4, 4]
    assert list(lab["nfree"]) == [0, 0, 1, 1, 1, 1]       # trace of the site projector


def test_masking_rates():
    import torch
    torch.manual_seed(0)
    B = 20000
    batch = {"sg": torch.zeros(B, dtype=torch.long), "wyck": torch.zeros(B, 3, dtype=torch.long),
             "lab_ok": torch.ones(B, dtype=torch.bool)}
    wyck, sg = teal.hide_labels(batch, 0.30, 0.15)
    all_masked = (sg == teal.N_SG).float().mean().item()
    w_only = ((wyck[:, 0] == teal.N_WYCK) & (sg != teal.N_SG)).float().mean().item()
    assert abs(all_masked - 0.30) < 0.015 and abs(w_only - 0.15) < 0.015
