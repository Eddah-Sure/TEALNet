"""The invariance audit of the paper: rotation, translation, permutation, supercell."""
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

import teal
from conftest import rutile


def predict(net, Z, frac, L, labels):
    from pymatgen.core import Lattice, Structure
    s = Structure(Lattice(L), [int(z) for z in Z], frac)
    return float(teal.predict_structures(net, [s], "cpu", labels=labels)[0])


@pytest.mark.parametrize("labels", ["full", "sg", "none"])
def test_invariances(small_model, labels):
    """Rotation, permutation and supercell: exact in every label mode. Translation: exact
    in 'sg' and 'none'; for 'full' see test_wyckoff_letters_depend_on_origin."""
    Z, frac, L = rutile()
    ref = predict(small_model, Z, frac, L, labels)
    R = Rotation.from_euler("xyz", [0.3, 1.1, -0.7]).as_matrix()
    perm = np.random.default_rng(0).permutation(len(Z))
    sc_frac = np.vstack([frac * [.5, 1, 1], frac * [.5, 1, 1] + [.5, 0, 0]])
    cases = {
        "rotation": (Z, frac, L @ R.T),
        "translation (Wyckoff-preserving)": (Z, (frac + [0.0, 0.0, 1.0 / 3.0]) % 1.0, L) if labels == "full"
        else (Z, (frac + [0.17, 0.41, 0.73]) % 1.0, L),
        "permutation": (Z[perm], frac[perm], L),
        "supercell": (np.tile(Z, 2), sc_frac, L * [[2], [1], [1]]),
    }
    for name, (z, f, l) in cases.items():
        assert abs(predict(small_model, z, f, l, labels) - ref) < 1e-5, name


def test_label_modes_differ_but_run(small_model):
    Z, frac, L = rutile()
    out = {m: predict(small_model, Z, frac, L, m) for m in ("full", "sg", "none")}
    assert all(np.isfinite(v) for v in out.values())
    assert out["full"] != out["none"]          # the labels do reach the network


def test_wyckoff_letters_depend_on_origin(small_model):
    """Known limitation, documented in the README.

    Wyckoff letters are defined only up to the Euclidean normaliser of the space group:
    spglib labels rutile 'a a f f f f' or 'b b g g g g' depending on where the origin
    falls. In 'full' mode the prediction can therefore change under a translation that
    moves the origin; 'sg' and 'none' are exactly translation invariant.
    """
    Z, frac, L = rutile()
    shifted = (frac + [0.0, 0.0, 0.5]) % 1.0
    la = teal.compute_symmetry_labels(Z, frac, L)["wyck"]
    lb = teal.compute_symmetry_labels(Z, shifted, L)["wyck"]
    assert list(la) != list(lb)                                    # a,f  ->  b,g
    for mode in ("sg", "none"):
        assert abs(predict(small_model, Z, frac, L, mode) - predict(small_model, Z, shifted, L, mode)) < 1e-5
