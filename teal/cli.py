"""Command-line interface.

    teal train    --data-root data/MP20 --out-dir runs/mp20
    teal train    --data-root data/MPTS52 --out-dir runs/mpts52 --epochs 150
    teal train    ... --resume                       # continue an interrupted run
    teal evaluate --data-root data/MP20 --ckpt runs/mp20/teal.pt
    teal predict  --ckpt runs/mp20/teal.pt a.cif b.cif [--labels none]

The training command reproduces the original ``AtomPropertyNet v3`` notebook cell:
same defaults, same log format, same outputs (checkpoint, metrics.json and
val/test prediction CSVs in the three label modes).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import __version__
from .checkpoint import load_checkpoint
from .data import CrystalDataset, collate, compute_statistics
from .elements import element_features
from .evaluation import evaluate, size_report
from .inference import predict_structures
from .model import TEAL, Config
from .training import train

LABEL_MODES = ("full", "sg", "none")


# ----------------------------------------------------------------------------- helpers
def _device(name):
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def _ckpt_path(args):
    return args.ckpt or os.path.join(args.out_dir, "teal.pt")


def _load_splits(args, splits=("train", "val", "test")):
    """Datasets of the requested splits and the merged element properties."""
    data, props = {}, {}
    cache_dir = args.cache_dir or args.out_dir
    for split in splits:
        if os.path.exists(os.path.join(args.data_root, split, f"{split}.npz")):
            data[split] = CrystalDataset(args.data_root, split, args.target, args.max_atoms,
                                         symprec=args.symprec, label_source=args.label_source,
                                         cache_dir=cache_dir, k=args.k, cutoff=args.cutoff,
                                         lattice=args.lattice)
        cfg_json = os.path.join(args.data_root, split, f"{split}_config.json")
        if os.path.exists(cfg_json):
            with open(cfg_json) as f:
                for kk, v in (json.load(f).get("element_properties") or {}).items():
                    props.setdefault(str(kk), v)
    return data, props


def _loader(ds, args, device, shuffle):
    if ds is None:
        return None
    return DataLoader(ds, args.batch_size, shuffle=shuffle, collate_fn=collate,
                      num_workers=args.num_workers, pin_memory=device.type == "cuda",
                      persistent_workers=args.num_workers > 0,
                      drop_last=shuffle and len(ds) > args.batch_size)


def _report(net, data, loaders, args, device):
    """Evaluate val/test in the three label modes, write prediction CSVs; return summary."""
    summary = {}
    for split, ld in loaders:
        if ld is None:
            continue
        for labels in LABEL_MODES:
            m, y, p = evaluate(net, ld, device, labels=labels, amp=args.amp)
            summary[f"{split}_{labels}"] = m
            print(f"  {split:5s} labels {labels:5s}: "
                  f"MAE {m['mae']:.4f}  RMSE {m['rmse']:.4f}  R2 {m['r2']:.4f}")
            n_atoms = [len(it['Z']) for it in data[split].items]
            suffix = '' if labels == 'full' else f'_{labels}'
            pd.DataFrame({'material_id': data[split].ids, 'n_atoms': n_atoms, 'y_true': y,
                          'y_pred': p}).to_csv(os.path.join(args.out_dir, f'{split}_predictions{suffix}.csv'),
                                               index=False)
            if labels == 'full':
                summary[f"{split}_by_size"] = size_report(n_atoms, y, p)
                print("        by cell size: " + "  ".join(
                    f"{r['atoms']}: {r['mae']:.4f} (n={r['crystals']})" for r in summary[f"{split}_by_size"]))
    return summary


# ----------------------------------------------------------------------------- commands
def cmd_train(args):
    device = _device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = _ckpt_path(args)
    if args.arch == 'v2':                                  # ablation: v2 network on the new pipeline
        args.k, args.lattice, args.num_rbf = 12, 'raw', 32
        args.no_edge_update = args.no_angles = args.no_atom_readout = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print("Loading data...")
    data, props = _load_splits(args)
    if 'train' not in data:
        raise SystemExit(f"no train split under {args.data_root}")
    atomic_numbers = sorted({int(z) for ds in data.values() for it in ds.items for z in it['Z']})
    z_to_idx = {z: i for i, z in enumerate(atomic_numbers)}
    for ds in data.values():
        ds.apply_vocab(z_to_idx)
    print(f"  {len(atomic_numbers)} elements")

    cfg = Config(num_types=len(atomic_numbers), hidden=args.hidden, edge_hidden=args.edge_hidden,
                 layers=args.layers, num_rbf=args.num_rbf, k=args.k, cutoff=args.cutoff,
                 edge_update=not args.no_edge_update, angles=not args.no_angles,
                 k_angle=args.k_angle, tri_hidden=args.tri_hidden,
                 atom_readout=not args.no_atom_readout, dropout=args.dropout, lattice=args.lattice,
                 label_drop=args.label_drop, wyck_drop=args.wyck_drop, symprec=args.symprec,
                 pool=args.pool)
    stats = compute_statistics(data['train'], atomic_numbers, element_features(atomic_numbers, props))
    net = TEAL(cfg).to(device)
    net.install(stats)
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"  parameters: {n_params:,}   target mean {stats['y_mean']:+.3f}, std {stats['y_std']:.3f}")

    tr_l = _loader(data.get('train'), args, device, True)
    va_l = _loader(data.get('val'), args, device, False)
    te_l = _loader(data.get('test'), args, device, False)

    print("\nTraining")
    t0 = time.time()
    train(net, tr_l, va_l if va_l is not None else te_l, args.epochs, args.lr, device, ckpt,
          patience=args.patience, ema_decay=args.ema_decay, weight_decay=args.weight_decay,
          pos_noise=args.pos_noise, amp=args.amp, resume=args.resume)
    train_time = time.time() - t0

    net = load_checkpoint(ckpt, device)
    summary = _report(net, data, (('val', va_l), ('test', te_l)), args, device)
    with open(os.path.join(args.out_dir, 'metrics.json'), 'w') as f:
        json.dump({'model': f"TEAL-{__version__}{' (arch v2)' if args.arch == 'v2' else ''}",
                   'config': asdict(cfg), 'target': args.target, 'seed': args.seed,
                   'n_params': n_params, 'train_seconds': train_time, 'metrics': summary,
                   'val': summary.get('val_full'), 'test': summary.get('test_full')}, f, indent=2)
    print(f"\nwrote {ckpt}, metrics.json, val/test_predictions.csv in {args.out_dir}")
    return net


def cmd_evaluate(args):
    """Evaluate a trained checkpoint on the val/test splits of a data root."""
    device = _device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    net = load_checkpoint(_ckpt_path(args), device)
    cfg = net.cfg
    # the graph settings must match the checkpoint, whatever was given on the command line
    args.k, args.cutoff, args.lattice, args.symprec = cfg.k, cfg.cutoff, cfg.lattice, cfg.symprec
    data, _ = _load_splits(args, splits=args.splits)
    z_to_idx = {int(z): i for i, z in enumerate(net.atomic_numbers.tolist())}
    for split, ds in data.items():
        keep = [i for i, it in enumerate(ds.items) if all(int(z) in z_to_idx for z in it['Z'])]
        if len(keep) < len(ds.items):
            print(f"  [{split}] {len(ds.items) - len(keep)} crystals with elements unknown to the model dropped")
            ds.items = [ds.items[i] for i in keep]
            ds.ids = [ds.ids[i] for i in keep]
        ds.apply_vocab(z_to_idx)
    loaders = [(s, _loader(data.get(s), args, device, False)) for s in args.splits]
    summary = _report(net, data, loaders, args, device)
    with open(os.path.join(args.out_dir, 'eval_metrics.json'), 'w') as f:
        json.dump({'checkpoint': _ckpt_path(args), 'metrics': summary}, f, indent=2)
    return summary


def cmd_predict(args):
    from pymatgen.core import Structure
    device = _device(args.device)
    net = load_checkpoint(args.ckpt, device)
    structs = [Structure.from_file(p) for p in args.files]
    modes = LABEL_MODES if args.labels == 'all' else (args.labels,)
    rows = []
    for labels in modes:
        pred = predict_structures(net, structs, device, labels=labels)
        print(f"\npredicted target (labels: {labels}):")
        for path, s, v in zip(args.files, structs, pred):
            print(f"  {os.path.basename(path):30s} {s.composition.reduced_formula:12s} {v:+.4f}")
            rows.append({'file': path, 'formula': s.composition.reduced_formula, 'labels': labels,
                         'prediction': float(v)})
    if args.output:
        pd.DataFrame(rows).to_csv(args.output, index=False)
        print(f"\nwrote {args.output}")


# ----------------------------------------------------------------------------- parser
def _add_data_args(p, required=True):
    p.add_argument("--data-root", required=required, help="folder with train/ val/ test/ subfolders")
    p.add_argument("--target", default="formation_energy_per_atom", help="CSV column to predict")
    p.add_argument("--out-dir", default="runs/teal")
    p.add_argument("--cache-dir", default=None, help="labels / neighbour cache; default: <out-dir>")
    p.add_argument("--ckpt", default=None, help="default: <out-dir>/teal.pt")
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--amp", action="store_true", help="mixed precision (GPU)")
    p.add_argument("--k", type=int, default=16, help="neighbours per atom")
    p.add_argument("--cutoff", type=float, default=8.0)
    p.add_argument("--lattice", default="reduced", choices=["reduced", "raw"],
                   help="cell used for the graph token: Niggli-reduced primitive cell, or as given")
    p.add_argument("--symprec", type=float, default=0.1, help="spglib tolerance for the labels")
    p.add_argument("--label-source", default="spglib", choices=["spglib", "mined"],
                   help="spglib: recompute labels per atom; mined: read the npz keys (legacy)")
    p.add_argument("--max-atoms", type=int, default=None, help="drop larger cells")


def build_parser():
    ap = argparse.ArgumentParser(prog="teal", description="TEAL crystal property prediction.")
    ap.add_argument("--version", action="version", version=f"teal {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train a model on a data root")
    _add_data_args(t)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--patience", type=int, default=0, help="early stopping; 0 = off")
    t.add_argument("--resume", action="store_true", help="continue from <ckpt>_last.pt if it exists")
    t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--weight-decay", type=float, default=1e-5)
    t.add_argument("--ema-decay", type=float, default=0.999)
    t.add_argument("--dropout", type=float, default=0.0)
    t.add_argument("--pos-noise", type=float, default=0.0,
                   help="training only: Gaussian jitter of atom positions, Angstrom (try 0.02-0.05)")
    t.add_argument("--arch", default="v3", choices=["v3", "v2"],
                   help="v2: switch off every architectural change (ablation baseline)")
    t.add_argument("--hidden", type=int, default=256)
    t.add_argument("--edge-hidden", type=int, default=128)
    t.add_argument("--layers", type=int, default=4)
    t.add_argument("--num-rbf", type=int, default=48)
    t.add_argument("--k-angle", type=int, default=8, help="neighbours used in the angle term")
    t.add_argument("--tri-hidden", type=int, default=64, help="width of the angle term")
    t.add_argument("--no-edge-update", action="store_true")
    t.add_argument("--no-angles", action="store_true")
    t.add_argument("--no-atom-readout", action="store_true")
    t.add_argument("--label-drop", type=float, default=0.3,
                   help="share of training crystals whose symmetry labels are hidden")
    t.add_argument("--wyck-drop", type=float, default=0.15,
                   help="extra share of training crystals with only the Wyckoff letters hidden")
    t.add_argument("--pool", default="mean", choices=["mean", "sum"],
                   help="mean for intensive targets (per atom), sum for extensive")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="evaluate a checkpoint on val/test")
    _add_data_args(e)
    e.add_argument("--splits", nargs="+", default=["val", "test"])
    e.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("predict", help="predict for CIF files")
    p.add_argument("files", nargs="+", help="CIF (or any pymatgen-readable) structure files")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--labels", default="all", choices=["all", *LABEL_MODES])
    p.add_argument("--output", default=None, help="optional CSV with the predictions")
    p.add_argument("--device", default=None)
    p.set_defaults(func=cmd_predict)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    main()
