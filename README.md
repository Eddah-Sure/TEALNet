# TEAL — Tokens, Edges, Angles, Lattice

**A label-agnostic graph network for crystal property prediction under random and time-ordered splits.**

TEAL maps a crystal structure to a scalar property (here the DFT formation energy per atom). It is a compact message-passing network over atom tokens, edge states and a graph token, without attention, with an exact periodic neighbour graph, a three-body angular term and a Niggli-reduced lattice token. Space-group and Wyckoff labels are optional inputs: the network is trained with structured label masking, so **one set of weights predicts with full labels, with the space group only, or with no labels at all**.

<p align="center"><img src="docs/img/architecture.png" width="90%" alt="TEAL architecture"></p>

> TEAL was called *AtomPropertyNet v3* in earlier drafts and notebooks. The code here is the `AtomPropertyNet v3` notebook cell reorganised into a package; it is numerically identical (see [Provenance](#provenance)), and checkpoints written by the notebook load unchanged.

## Results

Formation energy per atom on the derived MP-20 (random split) and MPTS-52 (chronological split) benchmarks, all models retrained from their official code on identical crystals, splits and budgets (single runs, seed 0; meV/atom, lower is better).

| Dataset | Model | Params (M) | s / epoch | Val MAE | Test MAE | Test RMSE |
|---|---|---:|---:|---:|---:|---:|
| MP-20 | Matformer | 2.88 | 113 | 25.4 | 25.4 | 43.6 |
| | iComFormer | 4.97 | 130 | 24.8 | 24.8 | 42.6 |
| | CartNet | 2.50 | 54 | **16.9** | **16.4** | **29.0** |
| | **TEAL** | 3.71 | 54 | 21.8 | 21.4 | 38.7 |
| MPTS-52 | Matformer | 2.88 | 192 | 39.3 | 38.3 | 66.5 |
| | CartNet | 2.50 | 95 | **27.1** | **26.2** | **52.8** |
| | **TEAL** (150 epochs) | 3.71 | 92 | 37.2 | 35.3 | 69.7 |

The three label modes of TEAL agree within 0.3 meV/atom on both benchmarks (MP-20 test: 21.4 / 21.4 / 21.5 for full / sg / none). See the paper for the error by cell size, training dynamics and the full protocol. Raw logs of all eight runs are in [`paper/logs/`](paper/logs).

## Installation

```bash
git clone https://github.com/<your-username>/TEAL.git
cd TEAL
pip install -e .              # core: numpy, pandas, torch, spglib
pip install -e ".[predict]"   # + pymatgen, for predicting from CIF files
pip install -e ".[dev]"       # + pytest, scipy, matplotlib, for tests and figures
```

For a CPU-only or a specific CUDA build of PyTorch, install `torch` first following [pytorch.org](https://pytorch.org/get-started/locally/).

## Quick start

```bash
python scripts/make_toy_dataset.py --out data/toy           # tiny synthetic dataset
teal train --data-root data/toy --out-dir runs/toy --epochs 3 --num-workers 0
```

## Usage

### Training

```bash
teal train --data-root data/MP20   --out-dir runs/mp20   --epochs 100
teal train --data-root data/MPTS52 --out-dir runs/mpts52 --epochs 150
teal train ... --resume          # continue an interrupted run from <out-dir>/teal_last.pt
teal train ... --amp             # mixed precision on a GPU
```

The data layout is described in [`docs/data_format.md`](docs/data_format.md). Each run writes to `--out-dir`:

| file | content |
|---|---|
| `teal.pt` | best checkpoint (EMA weights + config + training statistics), self-contained |
| `teal_last.pt` | full training state for `--resume` |
| `metrics.json` | val/test MAE, RMSE, R² in the three label modes, error by cell size, config |
| `{val,test}_predictions{,_sg,_none}.csv` | per-crystal predictions with `n_atoms` |
| `symlabels_*.pkl`, `geometry_*.pkl` | caches of labels and neighbour lists (reused on restart) |

The checkpoint kept is the one with the lowest validation MAE averaged over the three label modes, evaluated with the exponential moving average of the weights.

### Evaluation and prediction

```bash
teal evaluate --data-root data/MP20 --ckpt runs/mp20/teal.pt --out-dir runs/mp20_eval
teal predict  a.cif b.cif --ckpt runs/mp20/teal.pt                 # all three label modes
teal predict  a.cif --ckpt runs/mp20/teal.pt --labels none --output pred.csv
```

Use `--labels none` for distorted, unrelaxed or generated structures, whose space group depends on the tolerance of the symmetry finder.

### Python API

```python
import teal
net = teal.load_checkpoint("runs/mp20/teal.pt", "cpu")
y = teal.predict_structures(net, [structure], "cpu", labels="none")   # pymatgen Structures
```

See [`examples/python_api.py`](examples/python_api.py) and [`examples/colab_quickstart.md`](examples/colab_quickstart.md).

### Main options

| option | default | meaning |
|---|---|---|
| `--k`, `--cutoff` | 16, 8.0 Å | neighbours per atom (exact periodic search) and cut-off |
| `--k-angle`, `--tri-hidden` | 8, 64 | neighbours and width of the three-body term |
| `--hidden`, `--edge-hidden`, `--layers` | 256, 128, 4 | token widths and depth |
| `--label-drop`, `--wyck-drop` | 0.30, 0.15 | share of crystals with all labels / only Wyckoff letters masked |
| `--symprec` | 0.1 Å | spglib tolerance for the labels |
| `--lattice` | `reduced` | graph token from the Niggli-reduced primitive cell (`raw`: as stored) |
| `--pool` | `mean` | `mean` for intensive targets, `sum` for extensive ones |
| `--pos-noise`, `--dropout` | 0, 0 | regularisation (implemented, off in the paper) |
| `--no-angles`, `--no-edge-update`, `--no-atom-readout`, `--arch v2` | off | ablations; see `scripts/ablations.sh` |

## How the symmetry labels enter

<p align="center"><img src="docs/img/crystallographic_inputs.png" width="90%" alt="Crystallographic inputs"></p>

For every atom TEAL uses the Wyckoff letter, the multiplicity of the position and its number of free parameters (the trace of the site projector), all from spglib. The graph token combines the space group with the Niggli-reduced lattice, so it does not depend on the cell in which a structure is stored. During training a share of crystals has its labels replaced by a `[MASK]` token:

<p align="center"><img src="docs/img/label_masking.png" width="80%" alt="Label masking and inference modes"></p>

## Repository layout

```
teal/
  constants.py     vocabulary sizes, mask ids
  elements.py      element descriptor tables
  symmetry.py      spglib labels: space group, Wyckoff letter, multiplicity, free parameters
  geometry.py      exact periodic k-NN search, Niggli-reduced lattice features
  data.py          CrystalDataset (with caching), collate, training-split statistics
  model.py         Config, AngleUpdate, MessageLayer, TEAL
  training.py      label masking, position jitter, schedule, EMA, training loop
  evaluation.py    metrics in the three label modes, error by cell size
  checkpoint.py    self-contained checkpoints
  inference.py     prediction for pymatgen Structures / CIF files
  cli.py           `teal train | evaluate | predict`
scripts/           toy data, paper runs, ablations
tests/             geometry, symmetry, invariance and end-to-end tests
paper/logs/        raw training logs of all eight runs of the paper
paper/figures/     parse_logs.py -> logs.json -> make_figures.py (data figures of the paper)
docs/              data format, figures
```

## Reproducing the paper

```bash
bash scripts/train_mp20.sh   data/MP20       # 100 epochs, seed 0
bash scripts/train_mpts52.sh data/MPTS52     # 150 epochs, seed 0
cd paper/figures && python parse_logs.py && python make_figures.py   # figures from the logs
```

`parse_logs.py` turns the logs in `paper/logs/` into `logs.json`, from which `make_figures.py` rebuilds every data figure of the paper. The baselines (Matformer, iComFormer, CartNet) were run from their official repositories at commits `9fd3055`, `594e8ba` and `1c79404` through adapters that are not part of this repository.

## Tests

```bash
pytest -q
```

The tests check the periodic neighbour search against brute force (including a strongly sheared cell), the rutile labels (`2a`, `4f`, free-parameter counts 0 and 1), lattice features under basis changes and supercells, the masking rates, invariance of the predictions to rotation, translation, permutation and supercell replication, and a full train → resume → evaluate → predict cycle on toy data.

## Known limitations

- **Wyckoff letters depend on the choice of origin.** They are defined only up to the Euclidean normaliser of the space group: spglib labels rutile `a a f f f f` or `b b g g g g` depending on where the origin falls. In `full` mode a translation that moves the origin can therefore change the prediction slightly; the `sg` and `none` modes are exactly translation invariant, and rotations, permutations and supercells leave all three modes unchanged (see `tests/test_invariance.py`). A canonical choice of letters over the normaliser is a natural extension.
- All results of the paper are single runs (seed 0); differences below about 1 meV/atom are not resolved.
- Only the formation energy was studied; other targets are supported by `--target` and `--pool` but untested.

## Provenance

This package is the `AtomPropertyNet v3` cell of the project notebook, split into modules along its own sections. Every function and class body is copied unchanged; the only edits are the class name (`TEAL`, with `AtomPropertyNet` kept as an alias), the command-line interface (subcommands, no Colab default paths) and the default checkpoint name (`teal.pt`). Trained side by side with the same seed and settings, the notebook cell and this package produce identical weights, predictions and epoch logs, and the default configuration has the 3,710,210 parameters reported in the paper.

## Citation

```bibtex
@article{sure2026teal,
  title  = {TEAL: a label-agnostic token, edge, angle and lattice network for crystal
            formation-energy prediction under random and time-ordered splits},
  author = {Sure, E. K. and Wu, X. and Qian, Q.},
  year   = {2026},
  note   = {In preparation}
}
```

## License

MIT — see [LICENSE](LICENSE).
