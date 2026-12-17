#!/usr/bin/env python3
"""Extended baseline runner for Table 3 — ZI-GMR-Lap manuscript.

Runs extended clustering baselines on all three datasets (ND, RM, TIM).
Table 3 uses the ORIGINAL 4-metric protocol (Sil, DBI, CH, Q)
with 10 runs and 95% CI for direct comparison with broader literature.

Methods implemented:
  Community detection:
    - Leiden (leidenalg)
    - HDBSCAN (hdbscan or sklearn >= 1.3)
  Deep / graph-based:
    - GAE   — Graph Autoencoder (PyTorch Geometric)
    - VGAE  — Variational GAE (PyTorch Geometric)
    - AGC   — Adaptive Graph Convolution (PyTorch Geometric)
    - DCRN  — Deep Clustering via Redundancy-free Network (PyTorch)
    - SGL   — Spectral Graph Learning (PyTorch Geometric)

Dependencies
------------
Required for all methods:
    pip install numpy pandas scipy scikit-learn

Community detection:
    pip install leidenalg python-igraph
    pip install hdbscan   # or sklearn >= 1.3

Deep methods (optional — skipped if unavailable):
    pip install torch torch-geometric

Usage
-----
    python scripts/run_table3_extended.py --data-dir data/ --output-dir output/

Outputs
-------
    output/table3_results.csv           – Per-seed per-dataset results
    output/table3_summary.csv           – Macro-averaged (mean ± std)
    output/tables/table3_macro.tex      – LaTeX for macro-averaged Table 3
    output/tables/table3_nd.tex         – LaTeX for ND
    output/tables/table3_rm.tex         – LaTeX for RM
    output/tables/table3_tim.tex        – LaTeX for TIM
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

# ---------------------------------------------------------------------------
# Ensure the package is importable
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_SRC_DIR = _SCRIPT_DIR.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from zi_gmr.graph_utils import (
    build_adjacency_from_edge_list,
    laplacian_from_adjacency,
    lift_entity_edges_to_rows,
)
from zi_gmr.metrics import modularity_from_adjacency, safe_internal_metrics
from zi_gmr.model import ZIGMRLap
from zi_gmr.preprocessing import fit_transform_features
from zi_gmr.utils import (
    chronological_split_indices,
    ensure_dir,
    set_random_seed,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# ===================================================================
# Check optional dependencies
# ===================================================================

_HAS_LEIDEN = False
try:
    import igraph as ig
    import leidenalg
    _HAS_LEIDEN = True
except ImportError:
    pass

_HAS_HDBSCAN = False
try:
    import hdbscan as _hdbscan_lib
    _HAS_HDBSCAN = True
except ImportError:
    try:
        from sklearn.cluster import HDBSCAN as _sklearn_hdbscan
        _HAS_HDBSCAN = True
    except ImportError:
        pass

_HAS_TORCH = False
_HAS_PYG = False
try:
    import torch
    _HAS_TORCH = True
    try:
        import torch_geometric
        _HAS_PYG = True
    except ImportError:
        pass
except ImportError:
    pass


# ===================================================================
# Constants
# ===================================================================

N_RUNS = 10  # Table 3 uses 10 runs
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20
MAX_AGGLOMERATIVE_FIT_ROWS = 4000
SILHOUETTE_SAMPLE_SIZE = 5000

# -- Dataset specifications (identical to reproduce_results.py) -----------

DATASET_SPECS = {
    "ND": {
        "features_file": "nd_processed_for_rerun.csv",
        "edges_file": "nd_graph_prior_edges.csv",
        "timestamp_col": "window_start",
        "entity_col": "user_id",
        "edge_src": "u",
        "edge_dst": "v",
        "zero_mask_rule": "nonzero_call_count",
        "count_columns": [
            "total_calls", "nonzero_call_count", "unique_contacts",
        ],
        "duration_columns": [
            "total_duration", "max_duration",
        ],
        "categorical_columns": ["hour", "day_of_week", "is_weekend"],
        "exclude_columns": [
            "user_id", "window_start",
            "zero_call_count", "mean_duration", "duration_per_call",
        ],
        "zi_k_grid": [15, 20, 25, 30, 40],
        "baseline_k_grid": list(range(2, 21)),
        "lambda_grid": [0.0, 0.0001, 0.0003, 0.001, 0.003],
    },
    "RM": {
        "features_file": "rm_cell_processed_v12.csv",
        "edges_file": "rm_cell_graph_prior_v12.csv",
        "timestamp_col": "timestamp",
        "entity_col": "node_id",
        "edge_src": "cell_u",
        "edge_dst": "cell_v",
        "zero_mask_rule": "zero_duration_flag",
        "count_columns": [
            "call_count", "zero_call_count", "nonzero_call_count",
            "unique_cells",
        ],
        "duration_columns": [
            "total_duration", "mean_duration", "max_duration",
            "duration_per_call",
        ],
        "categorical_columns": ["hour", "day_of_week", "is_weekend", "area_id"],
        "exclude_columns": [
            "timestamp", "caller", "callee", "pair_id", "node_id",
        ],
        "zi_k_grid": [10, 12, 15, 18, 20],
        "baseline_k_grid": list(range(2, 21)),
        "lambda_grid": [0.1, 0.2, 0.3, 0.4, 0.6],
    },
    "TIM": {
        "features_file": "tim_processed_for_rerun.csv",
        "edges_file": "tim_graph_prior_edges.csv",
        "timestamp_col": "datetime",
        "entity_col": "square_id",
        "edge_src": "u_square_id",
        "edge_dst": "v_square_id",
        "zero_mask_rule": "total_activity",
        "count_columns": [
            "sms_in", "sms_out", "call_in", "call_out", "internet",
            "total_sms", "total_calls", "total_activity",
        ],
        "duration_columns": [],
        "categorical_columns": ["hour", "day_of_week", "is_weekend"],
        "exclude_columns": [
            "datetime", "square_id",
        ],
        "zi_k_grid": [2, 3, 4, 5, 6],
        "baseline_k_grid": list(range(2, 21)),
        "lambda_grid": [0.4, 0.7, 1.0, 1.3, 1.6],
    },
}


# ===================================================================
# Helpers (same infrastructure as reproduce_results.py)
# ===================================================================

def slice_laplacian(lap, idx):
    if lap is None:
        return None
    return lap[idx][:, idx].tocsr()

def slice_adjacency(adj, idx):
    if adj is None:
        return None
    return adj[idx][:, idx].tocsr()

def cross_slice(mat, row_idx, col_idx):
    if mat is None:
        return None
    return mat[row_idx][:, col_idx].tocsr()

def compute_zero_mask(df: pd.DataFrame, spec: dict) -> np.ndarray:
    rule = spec["zero_mask_rule"]
    if "zero_mask" in df.columns:
        return df["zero_mask"].to_numpy(dtype=bool)
    if rule in df.columns:
        return (df[rule].fillna(0).to_numpy(dtype=float) <= 0)
    raise ValueError(f"Cannot compute zero mask: column '{rule}' not found")

def nearest_neighbor_label_transfer(x_ref, labels_ref, x_new):
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(x_ref)
    _, neighbor_idx = nn.kneighbors(x_new)
    return np.asarray(labels_ref)[neighbor_idx.ravel()]

def subsample_rows(x, max_rows, seed=42):
    n = x.shape[0]
    if n <= max_rows:
        return x, np.arange(n)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=max_rows, replace=False))
    return x[idx], idx

def eval_labels_table3(labels, x, adjacency=None, method_name="", random_state=42):
    """Evaluate clustering with the Table 3 protocol (single-space Sil, DBI, CH, Q).

    Table 3 uses a single Silhouette score (X-space) for compatibility
    with the extended baselines literature.
    """
    unique = np.unique(labels[labels >= 0])
    n_unique = len(unique)

    if n_unique < 2 or n_unique >= len(labels):
        m = {
            "silhouette": float("nan"),
            "dbi": float("nan"),
            "ch": float("nan"),
        }
    else:
        sample_size = None
        if len(labels) > SILHOUETTE_SAMPLE_SIZE:
            sample_size = SILHOUETTE_SAMPLE_SIZE
        try:
            sil = float(silhouette_score(
                x, labels,
                sample_size=sample_size,
                random_state=random_state if sample_size else None,
            ))
        except Exception:
            sil = float("nan")

        x_metrics = safe_internal_metrics(x, labels)
        m = {
            "silhouette": sil,
            "dbi": x_metrics.get("dbi", float("nan")),
            "ch": x_metrics.get("ch", float("nan")),
        }

    # Modularity Q
    if adjacency is not None and n_unique >= 2:
        try:
            m["modularity_q"] = modularity_from_adjacency(labels, adjacency)
        except Exception:
            m["modularity_q"] = float("nan")
    else:
        m["modularity_q"] = float("nan")

    m["method"] = method_name
    m["n_clusters"] = int(n_unique)
    return m


class MeanRankSelector:
    def __init__(self):
        self.records = []

    def add(self, params: dict, metrics: dict):
        self.records.append({"params": params, **metrics})

    def best(self) -> dict | None:
        if not self.records:
            return None
        df = pd.DataFrame(self.records)
        rank_cols = []
        for col in ["silhouette", "ch", "modularity_q"]:
            if col in df.columns:
                df[f"_r_{col}"] = df[col].rank(ascending=False, na_option="bottom")
                rank_cols.append(f"_r_{col}")
        for col in ["dbi"]:
            if col in df.columns:
                df[f"_r_{col}"] = df[col].rank(ascending=True, na_option="bottom")
                rank_cols.append(f"_r_{col}")
        if not rank_cols:
            return self.records[0]
        df["_mean_rank"] = df[rank_cols].mean(axis=1)
        best_idx = int(df["_mean_rank"].idxmin())
        return self.records[best_idx]


# ===================================================================
# Method implementations
# ===================================================================

def run_leiden(x_train, x_test, adj_train, adj_test, seed, k_grid):
    """Leiden community detection on the graph structure."""
    if not _HAS_LEIDEN:
        return None

    # Build igraph from adjacency
    adj = adj_train
    rows, cols = adj.nonzero()
    # Only upper triangle to avoid double edges
    mask = rows < cols
    rows, cols = rows[mask], cols[mask]
    weights = np.array(adj[rows, cols]).ravel()

    g = ig.Graph(n=adj.shape[0], edges=list(zip(rows.tolist(), cols.tolist())),
                 directed=False)
    if len(weights) > 0:
        g.es["weight"] = weights.tolist()

    # Tune resolution
    selector = MeanRankSelector()
    for res in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
        try:
            partition = leidenalg.find_partition(
                g, leidenalg.RBConfigurationVertexPartition,
                resolution_parameter=res,
                seed=seed,
                weights="weight" if g.ecount() > 0 else None,
            )
            train_labels = np.array(partition.membership)
            if len(np.unique(train_labels)) < 2:
                continue
            val_labels_nn = nearest_neighbor_label_transfer(
                x_train, train_labels,
                x_test[:min(1000, len(x_test))]  # quick eval
            )
            selector.add({"resolution": res}, safe_internal_metrics(
                x_test[:min(1000, len(x_test))], val_labels_nn))
        except Exception:
            pass

    best = selector.best()
    if best is None:
        return None

    res = best["params"]["resolution"]
    partition = leidenalg.find_partition(
        g, leidenalg.RBConfigurationVertexPartition,
        resolution_parameter=res,
        seed=seed,
        weights="weight" if g.ecount() > 0 else None,
    )
    train_labels = np.array(partition.membership)
    test_labels = nearest_neighbor_label_transfer(x_train, train_labels, x_test)
    return test_labels


def run_hdbscan(x_train, x_test, seed):
    """HDBSCAN clustering."""
    if not _HAS_HDBSCAN:
        return None

    # Subsample for large datasets
    x_sub, sub_idx = subsample_rows(x_train, MAX_AGGLOMERATIVE_FIT_ROWS, seed)

    selector = MeanRankSelector()
    for min_cluster_size in [5, 10, 25, 50, 100]:
        for min_samples in [5, 10]:
            try:
                try:
                    clusterer = _hdbscan_lib.HDBSCAN(
                        min_cluster_size=min_cluster_size,
                        min_samples=min_samples,
                    )
                except NameError:
                    clusterer = _sklearn_hdbscan(
                        min_cluster_size=min_cluster_size,
                        min_samples=min_samples,
                    )
                sub_labels = clusterer.fit_predict(x_sub)
                if len(np.unique(sub_labels[sub_labels >= 0])) < 2:
                    continue
                if len(sub_idx) < len(x_train):
                    train_labels = nearest_neighbor_label_transfer(
                        x_sub, sub_labels, x_train)
                else:
                    train_labels = sub_labels
                # Quick val eval
                val_labels = nearest_neighbor_label_transfer(
                    x_train, train_labels,
                    x_test[:min(1000, len(x_test))]
                )
                if len(np.unique(val_labels[val_labels >= 0])) < 2:
                    continue
                selector.add(
                    {"min_cluster_size": min_cluster_size, "min_samples": min_samples},
                    safe_internal_metrics(x_test[:min(1000, len(x_test))], val_labels),
                )
            except Exception:
                pass

    best = selector.best()
    if best is None:
        return None

    bp = best["params"]
    try:
        clusterer = _hdbscan_lib.HDBSCAN(
            min_cluster_size=bp["min_cluster_size"],
            min_samples=bp["min_samples"],
        )
    except NameError:
        clusterer = _sklearn_hdbscan(
            min_cluster_size=bp["min_cluster_size"],
            min_samples=bp["min_samples"],
        )
    sub_labels = clusterer.fit_predict(x_sub)
    if len(sub_idx) < len(x_train):
        train_labels = nearest_neighbor_label_transfer(x_sub, sub_labels, x_train)
    else:
        train_labels = sub_labels
    test_labels = nearest_neighbor_label_transfer(x_train, train_labels, x_test)
    return test_labels


# ---------------------------------------------------------------------------
# Deep methods — PyTorch Geometric based
# ---------------------------------------------------------------------------

def _build_pyg_data(x, adj):
    """Convert numpy features + scipy sparse adjacency to PyG Data object."""
    if not _HAS_PYG:
        return None
    import torch
    from torch_geometric.data import Data

    rows, cols = adj.nonzero()
    edge_index = torch.tensor(np.vstack([rows, cols]), dtype=torch.long)
    x_t = torch.tensor(x, dtype=torch.float32)
    return Data(x=x_t, edge_index=edge_index)


def run_gae(x_train, x_test, adj_train, adj_test, seed, n_clusters=None):
    """Graph Autoencoder — learns node embeddings, then KMeans."""
    if not _HAS_PYG:
        return None

    import torch
    from torch_geometric.nn import GCNConv, GAE as PyGGAE

    class GCNEncoder(torch.nn.Module):
        def __init__(self, in_dim, hidden_dim, out_dim):
            super().__init__()
            self.conv1 = GCNConv(in_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, out_dim)

        def forward(self, x, edge_index):
            x = torch.relu(self.conv1(x, edge_index))
            return self.conv2(x, edge_index)

    data = _build_pyg_data(x_train, adj_train)
    if data is None:
        return None

    torch.manual_seed(seed)
    in_dim = x_train.shape[1]
    hidden_dim = min(128, in_dim * 2)
    out_dim = min(32, in_dim)

    encoder = GCNEncoder(in_dim, hidden_dim, out_dim)
    model = PyGGAE(encoder)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    model.train()
    for epoch in range(200):
        optimizer.zero_grad()
        z = model.encode(data.x, data.edge_index)
        loss = model.recon_loss(z, data.edge_index)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        z_train = model.encode(data.x, data.edge_index).numpy()

    # Cluster embeddings
    if n_clusters is None:
        n_clusters = 5
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    train_labels = km.fit_predict(z_train)
    test_labels = nearest_neighbor_label_transfer(x_train, train_labels, x_test)
    return test_labels


def run_vgae(x_train, x_test, adj_train, adj_test, seed, n_clusters=None):
    """Variational Graph Autoencoder — learns node embeddings, then KMeans."""
    if not _HAS_PYG:
        return None

    import torch
    from torch_geometric.nn import GCNConv, VGAE as PyGVGAE

    class VGCNEncoder(torch.nn.Module):
        def __init__(self, in_dim, hidden_dim, out_dim):
            super().__init__()
            self.conv1 = GCNConv(in_dim, hidden_dim)
            self.conv_mu = GCNConv(hidden_dim, out_dim)
            self.conv_logstd = GCNConv(hidden_dim, out_dim)

        def forward(self, x, edge_index):
            x = torch.relu(self.conv1(x, edge_index))
            return self.conv_mu(x, edge_index), self.conv_logstd(x, edge_index)

    data = _build_pyg_data(x_train, adj_train)
    if data is None:
        return None

    torch.manual_seed(seed)
    in_dim = x_train.shape[1]
    hidden_dim = min(128, in_dim * 2)
    out_dim = min(32, in_dim)

    encoder = VGCNEncoder(in_dim, hidden_dim, out_dim)
    model = PyGVGAE(encoder)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    model.train()
    for epoch in range(200):
        optimizer.zero_grad()
        z = model.encode(data.x, data.edge_index)
        loss = model.recon_loss(z, data.edge_index) + (1 / data.num_nodes) * model.kl_loss()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        z_train = model.encode(data.x, data.edge_index).numpy()

    if n_clusters is None:
        n_clusters = 5
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    train_labels = km.fit_predict(z_train)
    test_labels = nearest_neighbor_label_transfer(x_train, train_labels, x_test)
    return test_labels


def run_agc(x_train, x_test, adj_train, adj_test, seed, n_clusters=None):
    """Adaptive Graph Convolution — multi-hop feature smoothing + spectral clustering."""
    if not _HAS_TORCH:
        return None

    import torch

    # AGC smooths features using powers of the normalized adjacency
    # then applies spectral clustering on the smoothed features
    n = adj_train.shape[0]
    # Normalized adjacency: D^{-1/2} A D^{-1/2}
    degree = np.array(adj_train.sum(axis=1)).ravel()
    degree[degree == 0] = 1
    d_inv_sqrt = sparse.diags(1.0 / np.sqrt(degree))
    a_norm = d_inv_sqrt @ adj_train @ d_inv_sqrt

    # Multi-hop smoothing
    x_smooth = x_train.copy()
    best_k_hops = 3
    for _ in range(best_k_hops):
        x_smooth = a_norm @ x_smooth

    # Spectral clustering on smoothed features
    from sklearn.cluster import SpectralClustering
    x_sub, sub_idx = subsample_rows(x_smooth, MAX_AGGLOMERATIVE_FIT_ROWS, seed)

    if n_clusters is None:
        n_clusters = 5

    try:
        sc = SpectralClustering(
            n_clusters=n_clusters, affinity="nearest_neighbors",
            n_neighbors=10, random_state=seed,
        )
        sub_labels = sc.fit_predict(x_sub)
        if len(sub_idx) < len(x_smooth):
            train_labels = nearest_neighbor_label_transfer(x_sub, sub_labels, x_smooth)
        else:
            train_labels = sub_labels
        test_labels = nearest_neighbor_label_transfer(x_train, train_labels, x_test)
        return test_labels
    except Exception:
        return None


def run_dcrn(x_train, x_test, adj_train, adj_test, seed, n_clusters=None):
    """DCRN — Deep Clustering via Redundancy-free Network.

    Simplified implementation: dual GCN encoders with decorrelation loss.
    """
    if not _HAS_PYG:
        return None

    import torch
    from torch_geometric.nn import GCNConv

    class DualGCN(torch.nn.Module):
        def __init__(self, in_dim, hidden_dim, out_dim):
            super().__init__()
            # View 1: standard GCN
            self.conv1_1 = GCNConv(in_dim, hidden_dim)
            self.conv1_2 = GCNConv(hidden_dim, out_dim)
            # View 2: different initialisation
            self.conv2_1 = GCNConv(in_dim, hidden_dim)
            self.conv2_2 = GCNConv(hidden_dim, out_dim)

        def forward(self, x, edge_index):
            z1 = torch.relu(self.conv1_1(x, edge_index))
            z1 = self.conv1_2(z1, edge_index)
            z2 = torch.relu(self.conv2_1(x, edge_index))
            z2 = self.conv2_2(z2, edge_index)
            return z1, z2

    data = _build_pyg_data(x_train, adj_train)
    if data is None:
        return None

    torch.manual_seed(seed)
    in_dim = x_train.shape[1]
    hidden_dim = min(128, in_dim * 2)
    out_dim = min(32, in_dim)

    model = DualGCN(in_dim, hidden_dim, out_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    model.train()
    for epoch in range(200):
        optimizer.zero_grad()
        z1, z2 = model(data.x, data.edge_index)
        # Reconstruction loss (both views reconstruct adjacency)
        adj_pred1 = torch.sigmoid(z1 @ z1.t())
        adj_pred2 = torch.sigmoid(z2 @ z2.t())
        adj_dense = torch.sparse_coo_tensor(
            data.edge_index, torch.ones(data.edge_index.shape[1]),
            (data.num_nodes, data.num_nodes)
        ).to_dense()
        recon_loss = (
            torch.nn.functional.binary_cross_entropy(adj_pred1, adj_dense)
            + torch.nn.functional.binary_cross_entropy(adj_pred2, adj_dense)
        )
        # Decorrelation loss
        z1_norm = (z1 - z1.mean(0)) / (z1.std(0) + 1e-8)
        z2_norm = (z2 - z2.mean(0)) / (z2.std(0) + 1e-8)
        cross_corr = (z1_norm.t() @ z2_norm) / z1.shape[0]
        decorr_loss = (cross_corr ** 2).sum()
        loss = recon_loss + 0.1 * decorr_loss
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        z1, z2 = model(data.x, data.edge_index)
        z_combined = ((z1 + z2) / 2).numpy()

    if n_clusters is None:
        n_clusters = 5
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    train_labels = km.fit_predict(z_combined)
    test_labels = nearest_neighbor_label_transfer(x_train, train_labels, x_test)
    return test_labels


def run_sgl(x_train, x_test, adj_train, adj_test, seed, n_clusters=None):
    """SGL — Spectral Graph Learning.

    Simplified implementation: learn a refined graph via feature similarity,
    then spectral clustering on the refined graph.
    """
    if not _HAS_TORCH:
        return None

    from sklearn.cluster import SpectralClustering

    # SGL refines the graph structure by combining original adjacency
    # with feature-similarity-derived edges
    n = adj_train.shape[0]
    n_sub = min(n, MAX_AGGLOMERATIVE_FIT_ROWS)
    x_sub, sub_idx = subsample_rows(x_train, n_sub, seed)
    adj_sub = adj_train[sub_idx][:, sub_idx].tocsr() if n > n_sub else adj_train

    # Feature-similarity graph (k-NN)
    nn = NearestNeighbors(n_neighbors=10)
    nn.fit(x_sub)
    knn_graph = nn.kneighbors_graph(x_sub, mode="distance")
    # Convert distances to similarities
    knn_sim = knn_graph.copy()
    knn_sim.data = np.exp(-knn_sim.data ** 2 / (2 * np.median(knn_sim.data) ** 2 + 1e-10))

    # Combine: refined = alpha * original + (1-alpha) * feature-similarity
    alpha = 0.5
    if adj_sub.nnz > 0:
        refined = alpha * adj_sub + (1 - alpha) * knn_sim
    else:
        refined = knn_sim

    # Spectral clustering on refined graph
    if n_clusters is None:
        n_clusters = 5
    try:
        from sklearn.cluster import SpectralClustering
        sc = SpectralClustering(
            n_clusters=n_clusters, affinity="precomputed",
            random_state=seed,
        )
        # Make symmetric
        refined_sym = (refined + refined.T) / 2
        refined_dense = np.array(refined_sym.todense()) if sparse.issparse(refined_sym) else refined_sym
        sub_labels = sc.fit_predict(refined_dense)

        if len(sub_idx) < n:
            train_labels = nearest_neighbor_label_transfer(x_sub, sub_labels, x_train)
        else:
            train_labels = sub_labels
        test_labels = nearest_neighbor_label_transfer(x_train, train_labels, x_test)
        return test_labels
    except Exception:
        return None


# ===================================================================
# Main pipeline
# ===================================================================

def run_dataset(
    ds_name: str,
    spec: dict,
    data_dir: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> list[dict]:
    """Run all Table 3 methods for one dataset."""
    print(f"\n{'='*60}")
    print(f"  Table 3 Extended Baselines — Dataset: {ds_name}")
    print(f"{'='*60}")

    # -- Load data ---------------------------------------------------------
    feat_path = data_dir / spec["features_file"]
    edge_path = data_dir / spec["edges_file"]
    if not feat_path.exists():
        print(f"  [SKIP] Features file not found: {feat_path}")
        return []
    if not edge_path.exists():
        print(f"  [SKIP] Edges file not found: {edge_path}")
        return []

    df = pd.read_csv(feat_path)
    edges_df = pd.read_csv(edge_path)

    ts_col = spec["timestamp_col"]
    if ts_col in df.columns:
        df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
        df = df.sort_values(ts_col).reset_index(drop=True)

    n_rows = len(df)
    print(f"  Rows: {n_rows:,}  |  Edge rows: {len(edges_df):,}")

    # -- Zero mask ---------------------------------------------------------
    zero_mask_all = compute_zero_mask(df, spec)

    # -- Feature transform -------------------------------------------------
    exclude = spec["exclude_columns"] + ["zero_mask"]
    x_all, preproc = fit_transform_features(
        df, spec["count_columns"], spec["duration_columns"],
        spec["categorical_columns"], exclude,
    )
    print(f"  Features after transform: {x_all.shape[1]}")

    # -- Graph construction ------------------------------------------------
    row_edges = lift_entity_edges_to_rows(
        df,
        entity_col=spec["entity_col"],
        time_col=spec["timestamp_col"],
        edges=edges_df,
        src_col=spec["edge_src"],
        dst_col=spec["edge_dst"],
        weight_col="weight",
        max_pairs_per_edge=60,
    )
    if len(row_edges) > 0:
        adjacency = build_adjacency_from_edge_list(row_edges, n_nodes=n_rows)
    else:
        adjacency = build_adjacency_from_edge_list(
            pd.DataFrame({"source": [], "target": [], "weight": []}), n_nodes=n_rows
        )
    print(f"  Graph: {adjacency.nnz // 2:,} edges")

    # -- Chronological split -----------------------------------------------
    train_idx, val_idx, test_idx = chronological_split_indices(
        n_rows, TRAIN_FRAC, VAL_FRAC
    )
    x_train, x_val, x_test = x_all[train_idx], x_all[val_idx], x_all[test_idx]
    zm_train = zero_mask_all[train_idx]
    zm_val = zero_mask_all[val_idx]
    zm_test = zero_mask_all[test_idx]
    lap_train = slice_laplacian(laplacian_from_adjacency(adjacency, normalized=False), train_idx)
    lap_val = slice_laplacian(laplacian_from_adjacency(adjacency, normalized=False), val_idx)
    adj_train = slice_adjacency(adjacency, train_idx)
    adj_test = slice_adjacency(adjacency, test_idx)
    ref_idx = np.concatenate([train_idx, val_idx])
    adj_cross = cross_slice(adjacency, test_idx, ref_idx)
    x_ref = x_all[ref_idx]
    zm_ref = zero_mask_all[ref_idx]
    lap_ref = slice_laplacian(laplacian_from_adjacency(adjacency, normalized=False), ref_idx)

    print(f"  Split: train={len(train_idx):,} val={len(val_idx):,} test={len(test_idx):,}")

    all_results = []
    seeds = list(range(42, 42 + N_RUNS))  # 10 seeds: 42..51

    # K grid for methods that need it — tune on validation
    k_grid = spec["baseline_k_grid"]

    # ==================================================================
    # 0. ZI-GMR-Lap (reference — same as Table 2 but with 10 runs)
    # ==================================================================
    print("\n  [ZI-GMR-Lap] Tuning (reference)...")
    zi_k_grid = spec["zi_k_grid"]
    lambda_grid = spec["lambda_grid"]
    if args.quick:
        zi_k_grid = zi_k_grid[:2]
        lambda_grid = lambda_grid[:2]

    selector = MeanRankSelector()
    laplacian = laplacian_from_adjacency(adjacency, normalized=False)
    for k in zi_k_grid:
        for lam in lambda_grid:
            try:
                model = ZIGMRLap(
                    n_components=k, lambda_reg=lam,
                    covariance_type="full_shrunk",
                    shrinkage_alpha=args.shrinkage_alpha,
                    reg_covar=1e-6, max_em_iters=args.max_em_iters,
                    em_tol=1e-4, n_restarts=1, random_state=42,
                )
                model.fit(x_train, zm_train, lap_train, x_val, zm_val, lap_val)
                R_val = model.predict_proba(x_val, zm_val, lap_val)
                val_labels = np.argmax(R_val, axis=1)
                val_metrics = safe_internal_metrics(x_val, val_labels)
                adj_v = slice_adjacency(adjacency, val_idx)
                if adj_v is not None and len(np.unique(val_labels)) >= 2:
                    try:
                        val_metrics["modularity_q"] = modularity_from_adjacency(val_labels, adj_v)
                    except Exception:
                        pass
                selector.add({"k": k, "lambda": lam}, val_metrics)
            except Exception as exc:
                print(f"    k={k} lam={lam}: {exc}")

    best_zi = selector.best()
    if best_zi:
        bp = best_zi["params"]
        print(f"  [ZI-GMR-Lap] Best: k={bp['k']} lam={bp['lambda']}")
        for seed in seeds:
            try:
                model = ZIGMRLap(
                    n_components=bp["k"], lambda_reg=bp["lambda"],
                    covariance_type="full_shrunk",
                    shrinkage_alpha=args.shrinkage_alpha,
                    reg_covar=1e-6, max_em_iters=args.max_em_iters,
                    em_tol=1e-4, n_restarts=args.n_restarts, random_state=seed,
                )
                model.fit(x_train, zm_train, lap_train, x_val, zm_val, lap_val)
                if adj_cross is not None:
                    R_test = model.predict_reference(
                        x_ref, zm_ref, lap_ref, x_test, zm_test, adj_cross)
                    test_labels = np.argmax(R_test, axis=1)
                else:
                    R_test = model.predict_proba(x_test, zm_test,
                        slice_laplacian(laplacian, test_idx))
                    test_labels = np.argmax(R_test, axis=1)
                m = eval_labels_table3(test_labels, x_test, adj_test, "ZI-GMR-Lap", seed)
                m["seed"] = seed
                m["dataset"] = ds_name
                all_results.append(m)
            except Exception as exc:
                print(f"    seed={seed}: {exc}")

    # Best K from ZI-GMR-Lap for deep methods that need K
    best_deep_k = bp["k"] if best_zi else 5

    # ==================================================================
    # 1. Leiden
    # ==================================================================
    if _HAS_LEIDEN:
        print("  [Leiden] Running...")
        for seed in seeds:
            try:
                labels = run_leiden(x_train, x_test, adj_train, adj_test, seed, k_grid)
                if labels is not None:
                    m = eval_labels_table3(labels, x_test, adj_test, "Leiden*", seed)
                    m["seed"] = seed
                    m["dataset"] = ds_name
                    all_results.append(m)
                    print(f"    seed={seed}: Sil={m['silhouette']:.4f} K={m['n_clusters']}")
            except Exception as exc:
                print(f"    seed={seed}: FAILED — {exc}")
    else:
        print("  [Leiden] SKIPPED — leidenalg not installed")

    # ==================================================================
    # 2. HDBSCAN
    # ==================================================================
    if _HAS_HDBSCAN:
        print("  [HDBSCAN] Running...")
        for seed in seeds:
            try:
                labels = run_hdbscan(x_train, x_test, seed)
                if labels is not None:
                    m = eval_labels_table3(labels, x_test, adj_test, "HDBSCAN*", seed)
                    m["seed"] = seed
                    m["dataset"] = ds_name
                    all_results.append(m)
                    print(f"    seed={seed}: Sil={m['silhouette']:.4f} K={m['n_clusters']}")
            except Exception as exc:
                print(f"    seed={seed}: FAILED — {exc}")
    else:
        print("  [HDBSCAN] SKIPPED — hdbscan not installed")

    # ==================================================================
    # 3. GAE
    # ==================================================================
    if _HAS_PYG:
        print("  [GAE] Running...")
        for seed in seeds:
            try:
                labels = run_gae(x_train, x_test, adj_train, adj_test, seed, best_deep_k)
                if labels is not None:
                    m = eval_labels_table3(labels, x_test, adj_test, "GAE", seed)
                    m["seed"] = seed
                    m["dataset"] = ds_name
                    all_results.append(m)
                    print(f"    seed={seed}: Sil={m['silhouette']:.4f} K={m['n_clusters']}")
            except Exception as exc:
                print(f"    seed={seed}: FAILED — {exc}")
    else:
        print("  [GAE] SKIPPED — torch-geometric not installed")

    # ==================================================================
    # 4. VGAE
    # ==================================================================
    if _HAS_PYG:
        print("  [VGAE] Running...")
        for seed in seeds:
            try:
                labels = run_vgae(x_train, x_test, adj_train, adj_test, seed, best_deep_k)
                if labels is not None:
                    m = eval_labels_table3(labels, x_test, adj_test, "VGAE", seed)
                    m["seed"] = seed
                    m["dataset"] = ds_name
                    all_results.append(m)
                    print(f"    seed={seed}: Sil={m['silhouette']:.4f} K={m['n_clusters']}")
            except Exception as exc:
                print(f"    seed={seed}: FAILED — {exc}")
    else:
        print("  [VGAE] SKIPPED — torch-geometric not installed")

    # ==================================================================
    # 5. AGC
    # ==================================================================
    if _HAS_TORCH:
        print("  [AGC] Running...")
        for seed in seeds:
            try:
                labels = run_agc(x_train, x_test, adj_train, adj_test, seed, best_deep_k)
                if labels is not None:
                    m = eval_labels_table3(labels, x_test, adj_test, "AGC", seed)
                    m["seed"] = seed
                    m["dataset"] = ds_name
                    all_results.append(m)
                    print(f"    seed={seed}: Sil={m['silhouette']:.4f} K={m['n_clusters']}")
            except Exception as exc:
                print(f"    seed={seed}: FAILED — {exc}")
    else:
        print("  [AGC] SKIPPED — torch not installed")

    # ==================================================================
    # 6. DCRN
    # ==================================================================
    if _HAS_PYG:
        print("  [DCRN] Running...")
        for seed in seeds:
            try:
                labels = run_dcrn(x_train, x_test, adj_train, adj_test, seed, best_deep_k)
                if labels is not None:
                    m = eval_labels_table3(labels, x_test, adj_test, "DCRN*", seed)
                    m["seed"] = seed
                    m["dataset"] = ds_name
                    all_results.append(m)
                    print(f"    seed={seed}: Sil={m['silhouette']:.4f} K={m['n_clusters']}")
            except Exception as exc:
                print(f"    seed={seed}: FAILED — {exc}")
    else:
        print("  [DCRN] SKIPPED — torch-geometric not installed")

    # ==================================================================
    # 7. SGL
    # ==================================================================
    if _HAS_TORCH:
        print("  [SGL] Running...")
        for seed in seeds:
            try:
                labels = run_sgl(x_train, x_test, adj_train, adj_test, seed, best_deep_k)
                if labels is not None:
                    m = eval_labels_table3(labels, x_test, adj_test, "SGL", seed)
                    m["seed"] = seed
                    m["dataset"] = ds_name
                    all_results.append(m)
                    print(f"    seed={seed}: Sil={m['silhouette']:.4f} K={m['n_clusters']}")
            except Exception as exc:
                print(f"    seed={seed}: FAILED — {exc}")
    else:
        print("  [SGL] SKIPPED — torch not installed")

    return all_results


def generate_latex(summary: pd.DataFrame, output_dir: Path):
    """Generate LaTeX table files matching the manuscript format."""
    tables_dir = ensure_dir(output_dir / "tables")

    method_order = ["ZI-GMR-Lap", "Leiden*", "HDBSCAN*", "GAE", "VGAE", "AGC", "DCRN*", "SGL"]

    def fmt_val(mean, std, is_ch=False, bold=False):
        """Format mean ± std for per-dataset tables."""
        if np.isnan(mean):
            return "--"
        if is_ch:
            # CH uses adaptive format: >100 → .1f, else .4f
            fmt_m = f"{mean:.1f}" if abs(mean) > 100 else f"{mean:.4f}"
            fmt_s = f"{std:.1f}" if abs(mean) > 100 else f"{std:.4f}"
        else:
            fmt_m = f"{mean:.4f}"
            fmt_s = f"{std:.4f}"
        s = f"{fmt_m} $\\pm$ {fmt_s}"
        if bold:
            s = f"\\textbf{{{s}}}"
        return s

    def fmt_macro(mean, is_ch=False, bold=False):
        """Format value for macro table (no ±)."""
        if np.isnan(mean):
            return "--"
        if is_ch:
            fmt_v = f"{mean:.1f}" if abs(mean) > 100 else f"{mean:.2f}"
        else:
            fmt_v = f"{mean:.4f}"
        if bold:
            fmt_v = f"\\textbf{{{fmt_v}}}"
        return fmt_v

    # Per-dataset tables
    for ds in ["ND", "RM", "TIM"]:
        ds_df = summary[summary["dataset"] == ds].copy()
        if ds_df.empty:
            continue

        # Find best per metric (only among non-NaN)
        valid_sil = ds_df["silhouette_mean"].dropna()
        valid_dbi = ds_df["dbi_mean"].dropna()
        valid_ch = ds_df["ch_mean"].dropna()
        valid_q = ds_df["modularity_q_mean"].dropna()
        best_sil = valid_sil.max() if len(valid_sil) else float("nan")
        best_dbi = valid_dbi.min() if len(valid_dbi) else float("nan")
        best_ch = valid_ch.max() if len(valid_ch) else float("nan")
        best_q = valid_q.max() if len(valid_q) else float("nan")

        lines = []
        for method in method_order:
            mdf = ds_df[ds_df["method"] == method]
            if mdf.empty:
                continue
            r = mdf.iloc[0]

            sil_bold = np.isfinite(r["silhouette_mean"]) and abs(r["silhouette_mean"] - best_sil) < 1e-6
            dbi_bold = np.isfinite(r["dbi_mean"]) and abs(r["dbi_mean"] - best_dbi) < 1e-6
            ch_bold = np.isfinite(r["ch_mean"]) and abs(r["ch_mean"] - best_ch) < 1e-6
            q_bold = np.isfinite(r["modularity_q_mean"]) and abs(r["modularity_q_mean"] - best_q) < 1e-6

            sil_s = fmt_val(r["silhouette_mean"], r["silhouette_std"], False, sil_bold)
            dbi_s = fmt_val(r["dbi_mean"], r["dbi_std"], False, dbi_bold)
            ch_s = fmt_val(r["ch_mean"], r["ch_std"], True, ch_bold)
            q_s = fmt_val(r["modularity_q_mean"], r["modularity_q_std"], False, q_bold)

            # Match existing format: 4-space indent, ZI-GMR-Lap in \textbf{}
            m_name = f"\\textbf{{{method}}}" if method == "ZI-GMR-Lap" else method
            lines.append(f"    {m_name} & {sil_s} & {dbi_s} & {ch_s} & {q_s} \\\\")

        lines.append(r"\bottomrule")
        tex_path = tables_dir / f"table3_{ds.lower()}.tex"
        tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"  LaTeX: {tex_path}")

    # Macro-averaged table (mean across datasets, no ±)
    macro_rows = []
    for method in method_order:
        mdf = summary[summary["method"] == method]
        if mdf.empty:
            continue
        macro_rows.append({
            "method": method,
            "silhouette_mean": mdf["silhouette_mean"].mean(),
            "dbi_mean": mdf["dbi_mean"].mean(),
            "ch_mean": mdf["ch_mean"].mean(),
            "modularity_q_mean": mdf["modularity_q_mean"].mean(),
        })

    if macro_rows:
        macro_df = pd.DataFrame(macro_rows)
        valid_sil = macro_df["silhouette_mean"].dropna()
        valid_dbi = macro_df["dbi_mean"].dropna()
        valid_ch = macro_df["ch_mean"].dropna()
        valid_q = macro_df["modularity_q_mean"].dropna()
        best_sil = valid_sil.max() if len(valid_sil) else float("nan")
        best_dbi = valid_dbi.min() if len(valid_dbi) else float("nan")
        best_ch = valid_ch.max() if len(valid_ch) else float("nan")
        best_q = valid_q.max() if len(valid_q) else float("nan")

        lines = []
        for _, r in macro_df.iterrows():
            sil_bold = np.isfinite(r["silhouette_mean"]) and abs(r["silhouette_mean"] - best_sil) < 1e-6
            dbi_bold = np.isfinite(r["dbi_mean"]) and abs(r["dbi_mean"] - best_dbi) < 1e-6
            ch_bold = np.isfinite(r["ch_mean"]) and abs(r["ch_mean"] - best_ch) < 1e-6
            q_bold = np.isfinite(r["modularity_q_mean"]) and abs(r["modularity_q_mean"] - best_q) < 1e-6

            sil_s = fmt_macro(r["silhouette_mean"], False, sil_bold)
            dbi_s = fmt_macro(r["dbi_mean"], False, dbi_bold)
            ch_s = fmt_macro(r["ch_mean"], True, ch_bold)
            q_s = fmt_macro(r["modularity_q_mean"], False, q_bold)

            method = r["method"]
            m_name = f"\\textbf{{{method}}}" if method == "ZI-GMR-Lap" else method
            lines.append(f"    {m_name} & {sil_s} & {dbi_s} & {ch_s} & {q_s} \\\\")

        lines.append(r"\bottomrule")
        tex_path = tables_dir / "table3_macro.tex"
        tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"  LaTeX (macro): {tex_path}")


def main():
    ap = argparse.ArgumentParser(
        description="Run Table 3 extended baselines for ZI-GMR-Lap."
    )
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--output-dir", type=str, default="output")
    ap.add_argument("--datasets", nargs="+", choices=["ND", "RM", "TIM"],
                    default=["ND", "RM", "TIM"])
    ap.add_argument("--n-restarts", type=int, default=5)
    ap.add_argument("--shrinkage-alpha", type=float, default=0.3)
    ap.add_argument("--max-em-iters", type=int, default=100)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = ensure_dir(args.output_dir)

    print("ZI-GMR-Lap Table 3 — Extended Baselines")
    print(f"  Data directory:   {data_dir}")
    print(f"  Output directory: {output_dir}")
    print(f"  Datasets:         {args.datasets}")
    print(f"  Runs per method:  {N_RUNS}")
    print(f"\n  Library availability:")
    print(f"    Leiden (leidenalg):        {'YES' if _HAS_LEIDEN else 'NO — pip install leidenalg python-igraph'}")
    print(f"    HDBSCAN:                   {'YES' if _HAS_HDBSCAN else 'NO — pip install hdbscan'}")
    print(f"    PyTorch:                   {'YES' if _HAS_TORCH else 'NO — pip install torch'}")
    print(f"    PyTorch Geometric:         {'YES' if _HAS_PYG else 'NO — pip install torch-geometric'}")
    print(f"    Deep methods (GAE/VGAE/DCRN): {'available' if _HAS_PYG else 'SKIPPED'}")
    print(f"    AGC/SGL:                   {'available' if _HAS_TORCH else 'SKIPPED'}")

    all_results = []
    for ds_name in args.datasets:
        spec = DATASET_SPECS[ds_name]
        set_random_seed(42)
        results = run_dataset(ds_name, spec, data_dir, output_dir, args)
        all_results.extend(results)

    if not all_results:
        print("\nNo results produced.")
        return

    # -- Save detailed results ---------------------------------------------
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(output_dir / "table3_results.csv", index=False)
    print(f"\nDetailed results: {output_dir / 'table3_results.csv'}")

    # -- Summary: mean ± std per method per dataset -----------------------
    metrics = ["silhouette", "dbi", "ch", "modularity_q", "n_clusters"]
    summary_rows = []
    for ds in results_df["dataset"].unique():
        ds_df = results_df[results_df["dataset"] == ds]
        for method in ds_df["method"].unique():
            mdf = ds_df[ds_df["method"] == method]
            row = {"dataset": ds, "method": method}
            for col in metrics:
                if col in mdf.columns:
                    vals = mdf[col].dropna()
                    row[f"{col}_mean"] = float(vals.mean()) if len(vals) > 0 else float("nan")
                    row[f"{col}_std"] = float(vals.std()) if len(vals) > 1 else 0.0
            summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "table3_summary.csv", index=False)
    print(f"Summary: {output_dir / 'table3_summary.csv'}")

    # -- Generate LaTeX tables ---------------------------------------------
    generate_latex(summary, output_dir)

    # -- Print summary table -----------------------------------------------
    print("\n" + "=" * 80)
    print("  Table 3 Summary (macro-averaged across datasets)")
    print("=" * 80)
    for method in results_df["method"].unique():
        mdf = results_df[results_df["method"] == method]
        sil = mdf["silhouette"].mean()
        dbi = mdf["dbi"].mean()
        ch = mdf["ch"].mean()
        q = mdf["modularity_q"].mean()
        print(f"  {method:15s}  Sil={sil:.4f}  DBI={dbi:.4f}  CH={ch:.1f}  Q={q:.4f}")

    print("\nDone.")
    print("\nTo update the manuscript, copy the generated .tex files from")
    print(f"  {output_dir / 'tables'}/")
    print("to your Overleaf project's tables/ directory.")


if __name__ == "__main__":
    main()
