# DeCoMO

**Decoupling Consensus and Modality-Specific Representations for Confidence-Guided Multi-Omics Clustering**

DeCoMO integrates paired single-cell multi-omics measurements—such as gene expression, chromatin accessibility, and surface protein abundance—for unsupervised cell clustering. It combines dual-branch representation disentanglement, consensus-entropy-gated fusion, and geometry-aware optimal transport.

For each modality, differential projection separates shared cluster assignments from modality-specific embeddings. Cross-modal alignment enforces consistency across shared branches while filtering nearest-neighbor graphs to preserve local topology in modality-specific embeddings. The Shannon entropy of the consensus distribution adaptively gates attention-weighted modality-specific features into the fused representation, and debiased Sinkhorn divergence jointly optimizes final clustering.


## Requirements

The package versions pinned in [requirements.txt](requirements.txt) are:

| Package | Version |
| --- | --- |
| PyTorch | 2.6.0 |
| NumPy | 2.2.5 |
| SciPy | 1.15.3 |
| scikit-learn | 1.7.2 |
| h5py | 3.14.0 |
| threadpoolctl | 3.5.0 |

The code has been tested with Python 3.10. CPU execution is supported. To use an NVIDIA GPU, install a CUDA-compatible PyTorch 2.6.0 build for your environment.

## Installation

Download or clone the repository, then run the following commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, replace the activation command with:

```powershell
.venv\Scripts\Activate.ps1
```

## Quick start

Place `GSE100866.h5` in `data/GSE100866.h5`, then run:

```bash
python train.py --dataset gse100866
```

By default, training runs 50 pretraining epochs and 200 joint training epochs, writing checkpoints, predictions, and metrics under `results/gse100866/`. The `auto` device setting uses CUDA when available and otherwise uses the CPU.

To run on the CPU:

```bash
python train.py --dataset gse100866 --device cpu --output results/gse100866_cpu
```

To run on an NVIDIA GPU:

```bash
python train.py --dataset gse100866 --device cuda --output results/gse100866_cuda
```

For a short execution check:

```bash
python train.py --dataset gse100866 --epochs 5 --pretrain-epochs 2 --output results/gse100866_check
```

The command-line interface supports the following core options (run `python train.py --help` for full options):

| Option | Description |
| --- | --- |
| `--dataset` | Dataset preset defined in [dataset.py](dataset.py). |
| `--data-path` | Path to a custom `.h5` or `.h5ad` file. |
| `--modality-keys` | Ordered matrix keys for a custom file; defaults to `X1 X2 ...`. |
| `--kinds` | Modality type per matrix (required with `--data-path`). |
| `--label-key` | Reference label key for a custom file; defaults to `Y`. |
| `--epochs` | Override total training epochs (default: `250`). |
| `--pretrain-epochs` | Override pretraining epochs (default: `50`, strictly less than `--epochs`). |
| `--device` | Override the device: `auto`, `cpu`, or `cuda`. |
| `--output` | Override the output directory (default: `results`). |

Relative paths passed on the command line are resolved relative to the current working directory.

## Data

### GSE100866 example

The `gse100866` preset expects `data/GSE100866.h5`, containing 1,182 paired cells across six reference cell types:

| HDF5 key | Shape | Contents |
| --- | --- | --- |
| `X1` | 1,182 × 33,514 | RNA counts |
| `X2` | 1,182 × 10 | Surface protein counts |
| `Y` | 1,182 | Reference annotations |

### Using another dataset

Store two or more row-aligned cell-by-feature matrices (dense or CSR/CSC sparse) and reference labels in a single `.h5` or `.h5ad` file, then pass `--data-path`, `--modality-keys`, `--kinds`, and `--label-key`:

```bash
python train.py --data-path data/cells.h5ad --modality-keys X obsm/atac \
    --kinds logged_rna atac --label-key obs/cell_type
```

List `--kinds` in the same order as `--modality-keys`, choosing from `rna` (library-size normalized + `log1p`), `logged_rna` (log-normalized RNA), `atac` (TF-IDF), `protein` (`log1p`), or `prepared` (preprocessed `float32` features).

## Code structure

```text
DeCoMO/
├── train.py
├── evaluation.py
├── dataset.py
├── model.py
├── losses.py
├── transport.py
├── requirements.txt
└── README.md
```
