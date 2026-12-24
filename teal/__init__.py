"""TEAL: a label-agnostic Token, Edge, Angle and Lattice network for crystal
property prediction.

Quick start::

    from teal import load_checkpoint, predict_structures
    net = load_checkpoint("runs/mp20/teal.pt", "cpu")
    y = predict_structures(net, [structure], "cpu", labels="none")
"""
from .checkpoint import load_checkpoint, save_checkpoint
from .constants import N_SG, N_WYCK
from .data import CrystalDataset, collate, compute_statistics, to_device
from .elements import element_features
from .evaluation import evaluate, size_report
from .geometry import lattice_features, periodic_knn
from .inference import predict_cif, predict_structures, structure_to_item
from .model import TEAL, AtomPropertyNet, Config
from .symmetry import compute_symmetry_labels
from .training import hide_labels, train

__version__ = "1.0.0"

__all__ = [
    "TEAL", "AtomPropertyNet", "Config",
    "CrystalDataset", "collate", "compute_statistics", "to_device",
    "element_features", "compute_symmetry_labels", "periodic_knn", "lattice_features",
    "train", "hide_labels", "evaluate", "size_report",
    "save_checkpoint", "load_checkpoint",
    "structure_to_item", "predict_structures", "predict_cif",
    "N_SG", "N_WYCK", "__version__",
]
