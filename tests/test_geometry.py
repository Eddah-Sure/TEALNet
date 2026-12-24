import numpy as np

import teal
from teal.constants import PAD_DIST
from conftest import rutile


def brute_force_knn(frac, L, k, cutoff, m=3):
    """Reference: all images in a (2m+1)^3 block, plain sort."""
    shifts = np.array([[i, j, l] for i in range(-m, m + 1) for j in range(-m, m + 1) for l in range(-m, m + 1)])
    out = []
    for i in range(len(frac)):
        d = []
        for j in range(len(frac)):
            for s in shifts:
                v = (frac[j] + s - frac[i]) @ L
                r = np.linalg.norm(v)
                if r > 1e-8:
                    d.append(r)
        d = np.sort(d)[:k]
        out.append(np.where(d < cutoff, d, PAD_DIST))
    return np.array(out)


def test_knn_matches_brute_force_on_rutile():
    Z, frac, L = rutile()
    nbr, vec = teal.periodic_knn(frac, L, 16, 8.0)
    ref = brute_force_knn(frac, L, 16, 8.0)
    assert np.allclose(np.linalg.norm(vec, axis=-1), ref, atol=1e-4)


def test_knn_is_exact_in_a_sheared_cell():
    # a strongly sheared description of a simple cubic lattice: a fixed 27-cell search fails here
    L = np.array([[3.0, 0, 0], [9.0, 3.0, 0], [0, 0, 3.0]])
    frac = np.array([[0.0, 0.0, 0.0]])
    nbr, vec = teal.periodic_knn(frac, L, 6, 8.0)
    assert np.allclose(np.sort(np.linalg.norm(vec, axis=-1)), 3.0, atol=1e-5)


def test_lattice_features_ignore_the_cell():
    Z, frac, L = rutile()
    f1 = teal.lattice_features(Z, frac, L, "reduced")
    # same crystal in a sheared basis (det U = 1) and as a 1x1x2 supercell
    U = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]])
    f2 = teal.lattice_features(Z, (frac @ np.linalg.inv(U)) % 1.0, U @ L, "reduced")
    sc = np.vstack([frac * [1, 1, .5], frac * [1, 1, .5] + [0, 0, .5]])
    f3 = teal.lattice_features(np.tile(Z, 2), sc, L * [[1], [1], [2]], "reduced")
    assert np.allclose(f1, f2, atol=1e-4) and np.allclose(f1, f3, atol=1e-4)
    raw = teal.lattice_features(Z, (frac @ np.linalg.inv(U)) % 1.0, U @ L, "raw")
    assert not np.allclose(f1, raw, atol=1e-3)            # the raw cell does depend on it
