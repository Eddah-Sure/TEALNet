import os
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import teal  # noqa: E402


@pytest.fixture(scope="session")
def toy_root(tmp_path_factory):
    out = tmp_path_factory.mktemp("toy")
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "make_toy_dataset.py"),
                    "--out", str(out), "--n", "40", "--seed", "1"], check=True)
    return str(out)


def rutile():
    """Rutile TiO2 (P4_2/mnm), the running example of the paper."""
    a, c, x = 4.594, 2.959, 0.305
    L = np.diag([a, a, c])
    frac = np.array([[0, 0, 0], [.5, .5, .5], [x, x, 0], [1 - x, 1 - x, 0],
                     [.5 - x, .5 + x, .5], [.5 + x, .5 - x, .5]])
    Z = np.array([22, 22, 8, 8, 8, 8])
    return Z, frac, L


@pytest.fixture
def small_model():
    """A small randomly initialised TEAL with neutral statistics, vocabulary {O, Ti}."""
    torch.manual_seed(0)
    atomic_numbers = [8, 22]
    cfg = teal.Config(num_types=2, hidden=32, edge_hidden=16, tri_hidden=8, layers=2)
    net = teal.TEAL(cfg).eval()
    rng = np.random.default_rng(0)
    stats = {"y_mean": 0.0, "y_std": 1.0, "lat_mean": np.zeros(7), "lat_std": np.ones(7),
             "wk_feat": rng.normal(size=(teal.N_SG + 1, teal.N_WYCK + 1, 2)).astype(np.float32),
             "elem_feat": teal.element_features(atomic_numbers),
             "atomic_numbers": np.array(atomic_numbers)}
    net.install(stats)
    return net
