# ZI-GMR-Lap: Topology-Aware Zero-Inflated Mixture Clustering

Supplementary code for the manuscript:

> **Topology-Aware Zero-Inflated Mixture Clustering with Graph-Laplacian
> Regularization for Telecommunications Behavioral Data**
>
> Rizik Al-Sayyed — The University of Jordan

This repository provides a self-contained Python implementation of the
**ZI-GMR-Lap** clustering method and scripts to reproduce the experimental
results reported in Tables 2–3 of the manuscript.

---

## Repository Structure

```
zi_gmr_reproducibility/
├── src/zi_gmr/           # Core library
│   ├── __init__.py
│   ├── model.py           # ZIGMRLap estimator (Algorithm 1–3)
│   ├── metrics.py         # Internal cluster-quality metrics
│   ├── graph_utils.py     # Adjacency / Laplacian construction
│   ├── preprocessing.py   # Feature transforms
│   └── utils.py           # Random seeds, splits, I/O helpers
├── scripts/
│   ├── reproduce_results.py       # Table 2 reproduction (telecom datasets)
│   ├── run_ablation.py            # Ablation study runner
│   ├── run_table3_extended.py     # Table 3 extended baselines runner
│   ├── prepare_baron_pancreas.py  # Download & preprocess Baron scRNA-seq
│   └── run_baron_pancreas.py      # Baron scRNA-seq experiment + ARI/NMI
├── configs/               # Per-dataset hyper-parameter grids
│   ├── nd.yaml
│   ├── rm.yaml
│   └── tim.yaml
├── data/                  # Place dataset CSV + edge files here
├── output/                # Auto-generated results
├── setup.py
├── requirements.txt
└── README.md
```

## Datasets

Four datasets are used in the paper — three from telecommunications and one
from single-cell genomics:

| Dataset   | Rows    | Features | Description                              |
|-----------|---------|----------|------------------------------------------|
| **ND**    |  8,310  | 24       | Network-activity call records            |
| **RM**    | 63,977  | 18       | Regional mobile cell-level behaviour     |
| **TIM**   | 223,771 | 34       | Telecom Italia metropolitan-grid traffic |
| **Baron** |  ~8,500 | 2,000    | Human pancreas scRNA-seq (14 cell types) |

**Telecom datasets** — place the following files in `data/`:

- `nd_processed_for_rerun.csv`, `nd_graph_prior_edges.csv`
- `rm_cell_processed_v12.csv`, `rm_cell_graph_prior_v12.csv`
- `tim_processed_for_rerun.csv`, `tim_graph_prior_edges.csv`

**Baron Pancreas scRNA-seq** — downloaded automatically:

```bash
# Download & preprocess (requires scanpy, anndata)
pip install scanpy anndata
python scripts/prepare_baron_pancreas.py --data-dir data/

# Run experiments with ARI/NMI evaluation
python scripts/run_baron_pancreas.py --data-dir data/ --output-dir output/
```

The Baron dataset (GEO accession GSE84133) contains ~8,500 human pancreatic
cells with 14 ground-truth cell types.  The preprocessing script selects
2,000 highly variable genes, builds a 15-NN graph in PCA space, and computes
the zero-mask based on per-cell gene-dropout fraction.

## Quick Start

```bash
# 1. Install
pip install -e .

# 2. Place data files in data/

# 3. Reproduce results (all datasets)
python scripts/reproduce_results.py --data-dir data/ --output-dir output/

# 4. Smoke-test with reduced grids
python scripts/reproduce_results.py --data-dir data/ --output-dir output/ --quick
```

### Command-Line Options

| Flag                | Default | Description                                 |
|---------------------|---------|---------------------------------------------|
| `--data-dir`        | `data`  | Folder containing CSV + edge-list files     |
| `--output-dir`      | `output`| Folder for results                          |
| `--datasets`        | all     | Subset: `ND`, `RM`, `TIM`                   |
| `--n-restarts`      | 5       | EM restarts for ZI-GMR-Lap                  |
| `--shrinkage-alpha` | 0.3     | Covariance shrinkage coefficient            |
| `--max-em-iters`    | 100     | Maximum EM iterations per restart           |
| `--quick`           | off     | Use smaller hyper-parameter grids           |

## Output

The script writes to `output/`:

- `summary_all_datasets.csv` — mean ± std across seeds for every method × dataset
- `<DS>/per_seed_results.csv` — per-dataset per-seed detail
- `table2.tex` — LaTeX table (Table 2 in the manuscript)

## Method Overview

**ZI-GMR-Lap** combines three mechanisms:

1. **Zero-inflation (hurdle gate)** — a deterministic binary mask separates
   structurally zero rows from active rows, avoiding the need for a
   mixture component to absorb degenerate observations.

2. **Gaussian mixture with covariance shrinkage** — full-covariance GMM
   with optional shrinkage (`α · diag + (1−α) · full`) for numerical
   stability on high-dimensional telecom features.

3. **Graph-Laplacian regularisation** — a penalty `λ · tr(R⊤ L R)`
   encourages topologically adjacent entities to share soft cluster
   assignments, solved via conjugate gradient on the nonzero submatrix.

Hyper-parameters (*K*, *λ*) are selected on a held-out validation split
using **MeanRankSelector** (mean rank across Silhouette, DBI, CH, and
modularity *Q*).

### Evaluation Protocol

- **Chronological 60/20/20 split** (train / validation / test)
- Tuning on validation; final metrics on test with 5 random seeds
- **Dual-space evaluation**: Silhouette computed in both **X-space** (feature
  vectors) and **R-space** (responsibility vectors); DBI, CH in X-space
- For ZI-GMR-Lap: R-space is the native posterior responsibility matrix
- For baselines: pseudo-responsibilities via softmax(−‖x − μ_k‖²/τ)
- Modularity *Q* on the graph-prior adjacency

### Baselines (Table 2)

KMeans, GMM, Agglomerative (Ward), Spectral Clustering, DBSCAN, OPTICS.

Each baseline is tuned over its own hyper-parameter grid on the same
validation split with MeanRankSelector.

> **Note on density methods**: DBSCAN and OPTICS require *O(n²)* pairwise
> distance computation.  On TIM (224K rows), this exceeds typical workstation
> memory and is automatically skipped by the script.

## Pre-computed Results

The `output/` directory contains the results reported in the manuscript,
produced on a Windows 10 workstation with Python 3.14 and scikit-learn 1.6.
To verify, re-run the script and compare against the provided CSV files.

## Requirements

- Python ≥ 3.9
- NumPy, Pandas, SciPy, scikit-learn, PyYAML, joblib
- scanpy, anndata (for the Baron Pancreas experiment only)

## Citation

If you use this code, please cite:

```bibtex
@article{alsayyed2026zigmrlap,
  title   = {Topology-Aware Zero-Inflated Mixture Clustering with
             Graph-Laplacian Regularization for Telecommunications
             Behavioral Data},
  author  = {Al-Sayyed, Rizik},
  journal = {Knowledge and Information Systems},
  year    = {2026}
}
```

## License

This code is provided for academic reproducibility.  Please contact the
author for licensing inquiries.
