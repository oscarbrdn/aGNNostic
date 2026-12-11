# aGNNostic

A GNN for Orientation-agnostic Statistical Tests of Isotropy in the CMB.

Given sets of spherical-harmonic coefficients `a_lm` from two or more models, `aGNNostic`

1. computes the **multipole vectors** (MVs) of every realisation (with [`polymv`](https://github.com/oliveirara/polymv)),
2. turns them into a **k-nearest-neighbour graph** that only knows about multipole order and angles between MV axes (so it cannot depend on the orientation of the sky), and
3. trains a **graph transformer** to tell the models apart. The test accuracy is the figure of merit.

You choose `lmax`, the number of intra- and inter-multipole neighbours, whether to include the
power spectrum `C_l`, and you can generate an isotropic ΛCDM reference for any cosmological
parameters to compare your model against.

[![arXiv](https://img.shields.io/badge/arXiv-2612.17108-b31b1b.svg)](https://arxiv.org/abs/2612.17108)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## What is inside the graph

| | |
|---|---|
| **Nodes** | the `l` multipole vectors of every `l ∈ [2, lmax]`, as axes (`v ~ -v`) |
| **Node features** | `[l_norm]` (baseline) or `[l_norm, C_l / C_l^th]` (C_l variant), `l_norm = (l-2)/(lmax-2)` |
| **Edges** | each node → its `k_intra` nearest neighbours of the same `l`, and its `k_inter` nearest of `l+1` (both directions) |
| **Edge features** | `[arccos abs(v_i·v_j), flag]`, flag 0 = same `l`, 1 = `l → l+1` |

Only `l`, angles between axes and (optionally) `C_l` enter, so the graph is invariant under
rotations and reflections of the sky by construction (checked in `tests/test_graph.py`).

**Baseline vs C_l variant.** For an isotropic Gaussian field the distribution of MVs does not
depend on `C_l`. The *baseline* therefore sees only the correlation structure between modes.
The *C_l variant* also sees the power, relative to a reference spectrum `C_l^th` that you choose.
Use the **same** `C_l^th` for every class.

## Installation

There are two steps: first `polymv` (which is not on PyPI), then this package. Use one
environment for both. Tested with Python 3.13 on Linux; `polymv` supports Python 3.12–3.13 and
Unix-like systems (on Windows use WSL).

### 1. polymv (multipole vectors)

`polymv` is a Cython/C package that needs the MPSolve library, which its installer compiles for
you. You need [conda or mamba](https://github.com/conda-forge/miniforge) and a C compiler. The
installer creates the environment, installs the dependencies from conda-forge, compiles MPSolve
into `~/.local` and installs `polymv`:

```bash
git clone https://github.com/oliveirara/polymv.git
cd polymv
make install PYTHON_ENV=agnnostic PYTHON_VERSION=3.12 PKG_MANAGER=conda   # or PKG_MANAGER=mamba
conda activate agnnostic
```

Check it (the version should be 2.0.0 or newer):

```bash
python -m pip show polymv
python -c "from polymv import polymv, utils; print('polymv OK')"
```

If you already have an environment with `polymv` (e.g. you installed it for another project),
skip this step and use that environment. If the import fails with
`libmps.so.3: cannot open shared object file`, MPSolve is in `~/.local/lib`; add it to the
library path (and put the line in your `~/.bashrc`):

```bash
export LD_LIBRARY_PATH=$HOME/.local/lib:$LD_LIBRARY_PATH
```

The full instructions and a note on supported platforms are in the
[`polymv` README](https://github.com/oliveirara/polymv#%EF%B8%8F-installation).

### 2. aGNNostic

In the same environment:

```bash
git clone https://github.com/oscarbrdn/aGNNostic.git
cd aGNNostic
pip install -e ".[lcdm,plots]"        # lcdm = CAMB, plots = matplotlib
python -m pip show agnnostic          # name, version, author, home page
python -m pytest                      # ~15 s; the tests need polymv
python examples/quickstart.py         # ~15 s, tiny end-to-end run
```

PyTorch and `torch_geometric` are installed by pip; if you need a specific CUDA build, install them
first following their own documentation.

## Tested with

Python 3.13.2, `numpy 2.4.3`, `scipy 1.17.1`, `healpy 1.19.0`, `torch 2.7.1`,
`torch_geometric 2.7.0`, `camb 1.6.5`, `polymv 2.0.0` (see `requirements-tested.txt`). The test suite
also passes with newer releases of these packages. Older versions have not been tested.

## Input format

`agnnostic` expects a **complex NumPy array of shape `(N, n_alm)` in HEALPix ordering**, i.e. what
`healpy` uses: for every `m ≥ 0` all `l ≥ m`, from `l = 0` to `lmax`; `n_alm = (lmax+1)(lmax+2)/2`.
Entries with `l < 2` are ignored.

```python
alm = hp.map2alm(my_map, lmax=30)            # already in HEALPix ordering
np.save("data/my_alm.npy", alm[None])        # shape (1, n_alm); stack many realisations along axis 0
```

* Full-sky maps only (no masks). If you pass a cut-sky map, inpaint it first.
* Use the same units as `C_l^th` (the default CAMB reference is in µK²). A warning is raised if
  `C_l / C_l^th` is far from 1 on average.
* If your coefficients use the **paper ordering** (`l`-ordered, all `m`, from `l = 2`:
  `[2,-2],[2,-1],…,[2,2],[3,-3],…`) convert them with
  `agnnostic.lm_all_to_healpy` or pass `--ordering lm_all` to the CLI.
* Higher `lmax` in the file than you want to analyse? Pass `--lmax` (the rest is dropped).

## Usage

### 1. ΛCDM reference for your parameters

```bash
agnnostic lcdm --lmax 20 --n 100000 --seed 1 \
    --H0 67.5 --ombh2 0.022 --omch2 0.122 --ns 0.965 --As 2e-9 \
    --out data/lcdm_alm.npy --save-cl data/lcdm_cl.npy
```

This stores the CAMB `C_l` (µK²) and `n` isotropic Gaussian realisations. The default
parameters are those used in the paper (close to, but not exactly, the Planck 2018 best fit).

### 2. Graphs

```bash
# your model, C_l variant (normalised by the LCDM spectrum)
agnnostic graphs --alm data/my_alm.npy  --label 0 --cl-th data/lcdm_cl.npy --out data/model_graphs.pt \
    --lmax 20 --k-intra 8 --k-inter 8 --n-jobs 4
# the reference
agnnostic graphs --alm data/lcdm_alm.npy --label 1 --cl-th data/lcdm_cl.npy --out data/lcdm_graphs.pt \
    --lmax 20 --k-intra 8 --k-inter 8 --n-jobs 4
```

Leave out `--cl-th` for the baseline (node feature `l_norm` only). Both datasets must use the same
`lmax`, `k` and node features.

### 3. Train

Edit `configs/default.yaml` (paths, and any hyper-parameter) and run

```bash
agnnostic train --config configs/default.yaml            # 20 epochs
agnnostic train --config configs/default.yaml --epochs 50  # override from the command line
```

Outputs, in `output.dir`: `accuracies.tsv` (loss, train and test accuracy per epoch),
`model.pt`, `config_used.yaml`, and every `save_every` epochs the normalised confusion matrix, the
class probabilities of the test set and (if matplotlib is installed) their histogram.
The test accuracy against chance (0.5 for two balanced classes) is what quantifies how
distinguishable the models are.

### Python API

```python
import agnnostic as ag
from agnnostic.lcdm import camb_cl

cl = camb_cl(20, H0=70, ombh2=0.0224, omch2=0.12, ns=0.96, As=2.1e-9)
ref = ag.lcdm_alms(cl, lmax=20, n=1000, seed=0)
graphs = ag.build_graphs(ref, lmax=20, label=1, cl_th=cl, k_intra=8, k_inter=8)
```

## Options

| Option | Where | Default | Notes |
|---|---|---|---|
| `lmax` | `--lmax` | input's | multipoles above are dropped; `lmin` is fixed to 2 (`polymv` starts at `l = 2`) |
| `k_intra`, `k_inter` | `--k-intra`, `--k-inter` | 8, 8 | capped by the number of available nodes |
| C_l feature | `--cl-th file.npy` | off | `C_l^th` indexed by `l`, same units as the `a_lm` |
| random rotation | `--rotate-seed` | off | rotates each map before computing the MVs. It **cannot change the graph** (it is invariant); the option exists to verify that |
| pooling | `model.pooling` | `global` | `multipole` pools per `l`; works with and without `C_l` |
| C_l in the network | `model.use_cl` | `auto` | `false` forces the baseline architecture on graphs that carry `C_l` |
| hyper-parameters | `train.*` | paper values | lr 5e-4, weight decay 1e-5, batch 32, 20 epochs (`--epochs N` overrides) |

## Notes on reproducibility and differences with the scripts of the paper

This repository contains the method, not the paper's data or covariance matrices.

Known limitations: full-sky only; an antipodal-collapse tolerance of `1e-6` in `|v_i·v_j|`;
MV root finding has finite numerical precision at high `l`. Statements about which physical
effects are detectable depend on the models you compare and are not made by this code.

## Cite

If you use `aGNNostic` in your work, please cite the paper:

> Marzal Bardón, Ó. & Carrón Duque, J. (2026). *Testing Statistical Isotropy in the Cosmic Microwave Background with aGNNostic*. [arXiv:2612.17108](https://arxiv.org/abs/2612.17108)

```bibtex
@misc{marzalbardon2026testingstatisticalisotropycosmic,
      title={Testing Statistical Isotropy in the Cosmic Microwave Background with aGNNostic},
      author={Óscar Marzal Bardón and Javier Carrón Duque},
      year={2026},
      eprint={2612.17108},
      archivePrefix={arXiv},
      primaryClass={astro-ph.CO},
      url={https://arxiv.org/abs/2612.17108},
}
```

Please also cite `polymv` (Oliveira, Pereira & Quartin 2020; see the
[`polymv` README](https://github.com/oliveirara/polymv#-citation)), which computes the multipole vectors.
