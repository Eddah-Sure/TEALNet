"""End-to-end: train, resume, evaluate and predict through the CLI on toy data."""
import json
import os

import pandas as pd
import torch

import teal
from teal.cli import main

SMALL = ["--hidden", "32", "--edge-hidden", "16", "--tri-hidden", "8", "--layers", "2",
         "--batch-size", "8", "--num-workers", "0"]


def test_train_resume_evaluate_predict(toy_root, tmp_path):
    out = str(tmp_path / "run")
    main(["train", "--data-root", toy_root, "--out-dir", out, "--epochs", "2", *SMALL])
    m = json.load(open(os.path.join(out, "metrics.json")))
    for key in ("val_full", "val_sg", "val_none", "test_full", "test_sg", "test_none"):
        assert key in m["metrics"]
    for f in ("teal.pt", "teal_last.pt", "test_predictions.csv", "test_predictions_none.csv"):
        assert os.path.exists(os.path.join(out, f))

    # resume to 3 epochs continues from the saved state
    main(["train", "--data-root", toy_root, "--out-dir", out, "--epochs", "3", "--resume", *SMALL])
    assert torch.load(os.path.join(out, "teal_last.pt"), weights_only=False)["epoch"] == 3

    # evaluate reproduces the test MAE written at the end of training
    s = main(["evaluate", "--data-root", toy_root, "--out-dir", out, "--num-workers", "0"])
    m = json.load(open(os.path.join(out, "metrics.json")))
    assert abs(s["test_full"]["mae"] - m["metrics"]["test_full"]["mae"]) < 1e-6

    # predict from a CIF
    from pymatgen.core import Lattice, Structure
    cif = str(tmp_path / "nacl.cif")
    Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [.5, .5, .5]]).to(filename=cif)
    csv = str(tmp_path / "pred.csv")
    main(["predict", cif, "--ckpt", os.path.join(out, "teal.pt"), "--output", csv])
    assert len(pd.read_csv(csv)) == 3


def test_backwards_compatible_name():
    assert teal.AtomPropertyNet is teal.TEAL
