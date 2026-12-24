"""Write a small synthetic dataset in the layout TEAL reads, for smoke tests and CI.

    python scripts/make_toy_dataset.py --out data/toy --n 120

Crystals are built from six common prototypes (rock salt, CsCl, rutile, fluorite,
perovskite, zincblende) with random elements and lattice constants. The target is a
smooth made-up function of composition and volume per atom; it is NOT a physical
formation energy and the toy data are only meant to exercise the code.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

PROTOTYPES = {
    # name: (space group number, lattice type, [(site, frac coords)], a range)
    "rocksalt":   (225, "cubic", [("A", [0, 0, 0]), ("A", [0, .5, .5]), ("A", [.5, 0, .5]), ("A", [.5, .5, 0]),
                                  ("B", [.5, .5, .5]), ("B", [.5, 0, 0]), ("B", [0, .5, 0]), ("B", [0, 0, .5])], (4.0, 6.0)),
    "cscl":       (221, "cubic", [("A", [0, 0, 0]), ("B", [.5, .5, .5])], (3.0, 4.5)),
    "rutile":     (136, "tetragonal", [("A", [0, 0, 0]), ("A", [.5, .5, .5]),
                                       ("B", [.305, .305, 0]), ("B", [.695, .695, 0]),
                                       ("B", [.195, .805, .5]), ("B", [.805, .195, .5])], (4.3, 4.9)),
    "fluorite":   (225, "cubic", [("A", [0, 0, 0]), ("A", [0, .5, .5]), ("A", [.5, 0, .5]), ("A", [.5, .5, 0])]
                   + [("B", list(np.array(p) + .25)) for p in ([0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0],
                                                              [.5, .5, .5], [.5, 0, 0], [0, .5, 0], [0, 0, .5])], (5.0, 6.0)),
    "perovskite": (221, "cubic", [("A", [0, 0, 0]), ("C", [.5, .5, .5]),
                                  ("B", [.5, .5, 0]), ("B", [.5, 0, .5]), ("B", [0, .5, .5])], (3.7, 4.2)),
    "zincblende": (216, "cubic", [("A", [0, 0, 0]), ("A", [0, .5, .5]), ("A", [.5, 0, .5]), ("A", [.5, .5, 0]),
                                  ("B", [.25, .25, .25]), ("B", [.25, .75, .75]), ("B", [.75, .25, .75]),
                                  ("B", [.75, .75, .25])], (5.0, 6.2)),
}
CATIONS = [3, 11, 12, 19, 20, 22, 26, 29, 30, 38, 56]
ANIONS = [8, 9, 16, 17, 34, 35]


def make_crystal(rng):
    name = rng.choice(list(PROTOTYPES))
    sg, kind, sites, (lo, hi) = PROTOTYPES[name]
    a = rng.uniform(lo, hi)
    L = np.diag([a, a, a * (0.65 if kind == "tetragonal" else 1.0)])
    species = {"A": int(rng.choice(CATIONS)), "B": int(rng.choice(ANIONS)), "C": int(rng.choice(CATIONS))}
    Z = np.array([species[s] for s, _ in sites], dtype=np.int64)
    frac = np.array([f for _, f in sites], dtype=np.float64) % 1.0
    vpa = abs(np.linalg.det(L)) / len(Z)
    y = -0.08 * np.mean(np.abs(np.diff(np.sort(Z)))) / 10 - 0.02 * vpa + 0.05 * rng.normal()
    return {"node_features": Z, "lattice_matrix": L, "frac_coords": frac}, float(y), sg


def write_split(root, split, n, rng):
    os.makedirs(os.path.join(root, split), exist_ok=True)
    graphs, rows = {}, []
    for i in range(n):
        g, y, sg = make_crystal(rng)
        mid = f"toy-{split}-{i}"
        graphs[mid] = g
        rows.append({"material_id": mid, "formation_energy_per_atom": y, "space_group": sg})
    np.savez(os.path.join(root, split, f"{split}.npz"), graph_dict=np.array(graphs, dtype=object))
    pd.DataFrame(rows).to_csv(os.path.join(root, split, f"{split}.csv"), index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="data/toy")
    ap.add_argument("--n", type=int, default=120, help="training crystals; val and test get n/4 each")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    for split, n in (("train", a.n), ("val", max(a.n // 4, 4)), ("test", max(a.n // 4, 4))):
        write_split(a.out, split, n, rng)
    print(f"wrote toy dataset to {a.out}")


if __name__ == "__main__":
    main()
