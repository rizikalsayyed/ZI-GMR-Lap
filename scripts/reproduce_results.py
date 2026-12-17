#!/usr/bin/env python3
"""Reproduce Table 2 results for ZI-GMR-Lap and all baselines.

This script runs the full experimental pipeline described in the manuscript
*Topology-Aware Zero-Inflated Mixture Clustering with Graph-Laplacian
Regularization for Telecommunications Behavioral Data*.

Usage
-----
    python scripts/reproduce_results.py --data-dir data/ --output-dir output/

The script expects pre-processed dataset CSV files and graph-prior edge lists
in ``data/``.  Results (per-seed metrics, summary CSV, and LaTeX tables) are
written to ``output/``.

Each method is tuned on the validation split and evaluated on the held-out
test split using a chronological 60/20/20 partition.

Evaluation Protocol
-------------------
All internal clustering metrics (Silhouette, DBI, CH) are computed in
the original feature space (X-space) on the held-out test partition.
When the test set exceeds 5,000 observations, Silhouette is estimated
on a random subsample of 5,000 points for computational efficiency.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import (
    DBSCAN,
    OPTICS,
    AgglomerativeClustering,
    KMeans,
    SpectralClustering,
)
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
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
from zi_gmr.preprocessing import fit_transform_features, transform_features
from zi_gmr.utils import (
    chronological_split_indices,
    ensure_dir,
    save_json,
    set_random_seed,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# ===================================================================
# Constants & dataset specifications
# ===================================================================

SEEDS = [42, 123, 456, 789, 1024]
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20
MAX_AGGLOMERATIVE_FIT_ROWS = 4000
SILHOUETTE_SAMPLE_SIZE = 5000  # subsample for Silhouette when n > 5000

# -- Dataset specifications ------------------------------------------------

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
        # ZI-GMR-Lap uses a wider K grid to explore finer structure;
        # baselines use the manuscript range K=2..20 (set below).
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
# Helper functions
# ===================================================================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Reproduce Table 2 results for ZI-GMR-Lap and baselines."
    )
    ap.add_argument(
        "--data-dir", type=str, default="data",
        help="Folder containing processed CSV files and graph-prior edge lists.",
    )
    ap.add_argument(
        "--output-dir", type=str, default="output",
        help="Folder for results.",
    )
    ap.add_argument(
        "--datasets", nargs="+", choices=["ND", "RM", "TIM"],
        default=["ND", "RM", "TIM"],
        help="Datasets to run.",
    )
    ap.add_argument(
        "--n-restarts", type=int, default=5,
        help="Number of EM restarts for ZI-GMR-Lap.",
    )
    ap.add_argument(
        "--shrinkage-alpha", type=float, default=0.3,
        help="Covariance shrinkage coefficient.",
    )
    ap.add_argument(
        "--max-em-iters", type=int, default=100,
        help="Maximum EM iterations.",
    )
    ap.add_argument(
        "--quick", action="store_true",
        help="Reduced grids for a smoke-test run.",
    )
    return ap.parse_args()


def slice_laplacian(lap, idx):
    if lap is None:
        return None
    return lap[idx][:, idx].tocsr()


def slice_adjacency(adj, idx):
    if adj is None:
        return None
    return adj[idx][:, idx].tocsr()


def cross_slice(mat, row_idx, col_idx):
    """Sparse slice connecting two partitions (rows x columns)."""
    if mat is None:
        return None
    return mat[row_idx][:, col_idx].tocsr()


def nearest_neighbor_label_transfer(x_ref, labels_ref, x_new):
    """1-NN label transfer for transductive methods."""
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(x_ref)
    _, neighbor_idx = nn.kneighbors(x_new)
    return np.asarray(labels_ref)[neighbor_idx.ravel()]


def subsample_rows(x, max_rows, seed=42):
    """Cap rows for O(n^2)-memory methods (e.g. Ward linkage)."""
    n = x.shape[0]
    if n <= max_rows:
        return x, np.arange(n)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=max_rows, replace=False))
    return x[idx], idx


def compute_zero_mask(df: pd.DataFrame, spec: dict) -> np.ndarray:
    """Compute the boolean zero-mask from the dataset-specific rule."""
    rule = spec["zero_mask_rule"]
    if "zero_mask" in df.columns:
        return df["zero_mask"].to_numpy(dtype=bool)
    if rule in df.columns:
        return (df[rule].fillna(0).to_numpy(dtype=float) <= 0)
    raise ValueError(f"Cannot compute zero mask: column '{rule}' not found")


# ------------------------------------------------------------------
# R-space helpers
# ------------------------------------------------------------------

SOFTMAX_TAU = 1.0  # temperature for pseudo-responsibility construction


def labels_to_pseudo_responsibilities(labels, x):
    """Convert hard labels to soft pseudo-responsibilities via centroid distances.

    For each sample, compute distances to all cluster centroids, then apply
    softmax with temperature SOFTMAX_TAU.  This gives baselines a comparable
    R-space representation for Silhouette evaluation.
    """
    unique_labels = np.unique(labels[labels >= 0])
    k = len(unique_labels)
    if k < 2:
        return np.ones((len(labels), 1))
    centroids = np.zeros((k, x.shape[1]))
    label_map = {l: i for i, l in enumerate(unique_labels)}
    for l in unique_labels:
        mask = labels == l
        centroids[label_map[l]] = x[mask].mean(axis=0)
    dists = np.zeros((len(x), k))
    for i, c in enumerate(centroids):
        dists[:, i] = np.linalg.norm(x - c, axis=1)
    neg_d = -dists / max(SOFTMAX_TAU, 1e-12)
    neg_d -= neg_d.max(axis=1, keepdims=True)
    exp_d = np.exp(neg_d)
    R = exp_d / exp_d.sum(axis=1, keepdims=True)
    return R


def silhouette_in_R_space(labels, R, random_state=42):
    """Compute Silhouette score in responsibility (R) space."""
    unique = np.unique(labels[labels >= 0])
    if len(unique) < 2 or len(unique) >= len(labels):
        return float("nan")
    sample_size = None
    if len(labels) > SILHOUETTE_SAMPLE_SIZE:
        sample_size = SILHOUETTE_SAMPLE_SIZE
    try:
        return float(silhouette_score(
            R, labels,
            sample_size=sample_size,
            random_state=random_state if sample_size else None,
        ))
    except Exception:
        return float("nan")


# ------------------------------------------------------------------
# Evaluation: dual-space (X-space + R-space Silhouette)
# ------------------------------------------------------------------

def eval_labels(labels, x, adjacency=None, method_name="", random_state=42,
                R=None):
    """Compute clustering metrics in both X-space and R-space.

    - silhouette_x: Silhouette in feature space (standard)
    - silhouette_r: Silhouette in responsibility space
    - dbi, ch: Davies-Bouldin and Calinski-Harabasz in X-space
    - modularity_q: graph modularity
    """
    unique = np.unique(labels[labels >= 0])
    n_unique = len(unique)

    if n_unique < 2 or n_unique >= len(labels):
        m = {
            "silhouette_x": float("nan"),
            "silhouette_r": float("nan"),
            "dbi": float("nan"),
            "ch": float("nan"),
        }
    else:
        # X-space Silhouette — subsample for large datasets
        sample_size = None
        if len(labels) > SILHOUETTE_SAMPLE_SIZE:
            sample_size = SILHOUETTE_SAMPLE_SIZE
        try:
            sil_x = float(silhouette_score(
                x, labels,
                sample_size=sample_size,
                random_state=random_state if sample_size else None,
            ))
        except Exception:
            sil_x = float("nan")

        # R-space Silhouette
        if R is not None:
            sil_r = silhouette_in_R_space(labels, R, random_state)
        else:
            # Build pseudo-responsibilities for baselines
            R_pseudo = labels_to_pseudo_responsibilities(labels, x)
            sil_r = silhouette_in_R_space(labels, R_pseudo, random_state)

        x_metrics = safe_internal_metrics(x, labels)
        m = {
            "silhouette_x": sil_x,
            "silhouette_r": sil_r,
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
    """Select hyper-parameters by mean rank across multiple metrics."""

    def __init__(self):
        self.records = []

    def add(self, params: dict, metrics: dict):
        self.records.append({"params": params, **metrics})

    def best(self) -> dict | None:
        if not self.records:
            return None
        df = pd.DataFrame(self.records)
        rank_cols = []
        for col in ["silhouette", "silhouette_x", "silhouette_r", "ch", "modularity_q"]:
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
# Main pipeline
# ===================================================================

def run_dataset(
    ds_name: str,
    spec: dict,
    data_dir: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> pd.DataFrame:
    """Run the full pipeline for one dataset."""
    print(f"\n{'='*60}")
    print(f"  Dataset: {ds_name}")
    print(f"{'='*60}")

    # -- Load data ---------------------------------------------------------
    feat_path = data_dir / spec["features_file"]
    edge_path = data_dir / spec["edges_file"]
    if not feat_path.exists():
        print(f"  [SKIP] Features file not found: {feat_path}")
        return pd.DataFrame()
    if not edge_path.exists():
        print(f"  [SKIP] Edges file not found: {edge_path}")
        return pd.DataFrame()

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
    print(f"  Zero-mask rate: {zero_mask_all.mean():.1%}")

    # -- Feature transform -------------------------------------------------
    exclude = spec["exclude_columns"] + ["zero_mask"]
    x_all, preproc = fit_transform_features(
        df, spec["count_columns"], spec["duration_columns"],
        spec["categorical_columns"], exclude,
    )
    print(f"  Features after transform: {x_all.shape[1]}")

    # -- Graph construction ------------------------------------------------
    # Lift entity-level edges to row-level edges (time-aligned)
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
    laplacian = laplacian_from_adjacency(adjacency, normalized=False)
    print(f"  Graph: {adjacency.nnz // 2:,} edges (lifted from {len(edges_df)} entity edges)")

    # -- Chronological split -----------------------------------------------
    train_idx, val_idx, test_idx = chronological_split_indices(
        n_rows, TRAIN_FRAC, VAL_FRAC
    )
    x_train, x_val, x_test = x_all[train_idx], x_all[val_idx], x_all[test_idx]
    zm_train = zero_mask_all[train_idx]
    zm_val = zero_mask_all[val_idx]
    zm_test = zero_mask_all[test_idx]
    lap_train = slice_laplacian(laplacian, train_idx)
    lap_val = slice_laplacian(laplacian, val_idx)
    lap_test = slice_laplacian(laplacian, test_idx)
    adj_test = slice_adjacency(adjacency, test_idx)
    # Cross-partition adjacency for predict_reference (test -> train+val)
    ref_idx = np.concatenate([train_idx, val_idx])
    adj_cross = cross_slice(adjacency, test_idx, ref_idx)
    x_ref = x_all[ref_idx]
    zm_ref = zero_mask_all[ref_idx]
    lap_ref = slice_laplacian(laplacian, ref_idx)

    print(f"  Split: train={len(train_idx):,} val={len(val_idx):,} test={len(test_idx):,}")

    all_results = []

    # -- Grids -------------------------------------------------------------
    zi_k_grid = spec["zi_k_grid"]
    baseline_k_grid = spec["baseline_k_grid"]
    lambda_grid = spec["lambda_grid"]
    if args.quick:
        zi_k_grid = zi_k_grid[:2]
        baseline_k_grid = baseline_k_grid[:3]
        lambda_grid = lambda_grid[:2]

    # ==================================================================
    # 1. ZI-GMR-Lap  (uses zi_k_grid)
    # ==================================================================
    print("\n  [ZI-GMR-Lap] Tuning...")
    selector = MeanRankSelector()
    for k in zi_k_grid:
        for lam in lambda_grid:
            for cov_type in ["full_shrunk"]:
                try:
                    model = ZIGMRLap(
                        n_components=k,
                        lambda_reg=lam,
                        covariance_type=cov_type,
                        shrinkage_alpha=args.shrinkage_alpha,
                        reg_covar=1e-6,
                        max_em_iters=args.max_em_iters,
                        em_tol=1e-4,
                        n_restarts=1,
                        random_state=42,
                    )
                    model.fit(x_train, zm_train, lap_train, x_val, zm_val, lap_val)
                    R_val = model.predict_proba(x_val, zm_val, lap_val)
                    val_labels = np.argmax(R_val, axis=1)
                    val_metrics = safe_internal_metrics(x_val, val_labels)
                    # R-space Silhouette for tuning
                    val_metrics["silhouette_r"] = silhouette_in_R_space(
                        val_labels, R_val, random_state=42
                    )
                    adj_val = slice_adjacency(adjacency, val_idx)
                    if adj_val is not None and len(np.unique(val_labels)) >= 2:
                        try:
                            val_metrics["modularity_q"] = modularity_from_adjacency(
                                val_labels, adj_val
                            )
                        except Exception:
                            pass
                    selector.add(
                        {"k": k, "lambda": lam, "cov_type": cov_type},
                        val_metrics,
                    )
                except Exception as exc:
                    print(f"    k={k} lam={lam}: {exc}")

    best_zi = selector.best()
    if best_zi is None:
        print("  [ZI-GMR-Lap] No valid configuration found!")
    else:
        bp = best_zi["params"]
        print(f"  [ZI-GMR-Lap] Best: k={bp['k']} lam={bp['lambda']} cov={bp['cov_type']}")

        for seed in SEEDS:
            try:
                model = ZIGMRLap(
                    n_components=bp["k"],
                    lambda_reg=bp["lambda"],
                    covariance_type=bp["cov_type"],
                    shrinkage_alpha=args.shrinkage_alpha,
                    reg_covar=1e-6,
                    max_em_iters=args.max_em_iters,
                    em_tol=1e-4,
                    n_restarts=args.n_restarts,
                    random_state=seed,
                )
                model.fit(x_train, zm_train, lap_train, x_val, zm_val, lap_val)

                if adj_cross is not None:
                    R_test = model.predict_reference(
                        x_ref, zm_ref, lap_ref, x_test, zm_test, adj_cross
                    )
                    test_labels = np.argmax(R_test, axis=1)
                else:
                    R_test = model.predict_proba(x_test, zm_test, lap_test)
                    test_labels = np.argmax(R_test, axis=1)

                m = eval_labels(test_labels, x_test, adj_test, "ZI-GMR-Lap", seed,
                               R=R_test)
                m["seed"] = seed
                m["dataset"] = ds_name
                all_results.append(m)
            except Exception as exc:
                print(f"    seed={seed}: {exc}")

    # ==================================================================
    # 2. KMeans  (uses baseline_k_grid)
    # ==================================================================
    print("  [KMeans] Tuning...")
    selector = MeanRankSelector()
    for k in baseline_k_grid:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        km.fit(x_train)
        val_labels = km.predict(x_val)
        selector.add({"k": k}, safe_internal_metrics(x_val, val_labels))

    best_km = selector.best()
    if best_km:
        bk = best_km["params"]["k"]
        print(f"  [KMeans] Best k={bk}")
        for seed in SEEDS:
            km = KMeans(n_clusters=bk, n_init=10, random_state=seed)
            km.fit(x_train)
            test_labels = km.predict(x_test)
            m = eval_labels(test_labels, x_test, adj_test, "KMeans", seed)
            m["seed"] = seed
            m["dataset"] = ds_name
            all_results.append(m)

    # ==================================================================
    # 3. GMM  (uses baseline_k_grid)
    # ==================================================================
    print("  [GMM] Tuning...")
    selector = MeanRankSelector()
    for k in baseline_k_grid:
        try:
            gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=42)
            gmm.fit(x_train)
            val_labels = gmm.predict(x_val)
            selector.add({"k": k}, safe_internal_metrics(x_val, val_labels))
        except Exception:
            pass

    best_gmm = selector.best()
    if best_gmm:
        bk = best_gmm["params"]["k"]
        print(f"  [GMM] Best k={bk}")
        for seed in SEEDS:
            gmm = GaussianMixture(n_components=bk, covariance_type="full", random_state=seed)
            gmm.fit(x_train)
            test_labels = gmm.predict(x_test)
            m = eval_labels(test_labels, x_test, adj_test, "GMM", seed)
            m["seed"] = seed
            m["dataset"] = ds_name
            all_results.append(m)

    # ==================================================================
    # 4. Agglomerative Clustering  (uses baseline_k_grid)
    # ==================================================================
    print("  [Agglomerative] Tuning...")
    selector = MeanRankSelector()
    x_train_sub, sub_idx = subsample_rows(x_train, MAX_AGGLOMERATIVE_FIT_ROWS)
    for k in baseline_k_grid:
        try:
            agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
            train_labels = agg.fit_predict(x_train_sub)
            if len(sub_idx) < len(x_train):
                train_labels_full = nearest_neighbor_label_transfer(
                    x_train_sub, train_labels, x_train
                )
            else:
                train_labels_full = train_labels
            val_labels = nearest_neighbor_label_transfer(x_train, train_labels_full, x_val)
            selector.add({"k": k}, safe_internal_metrics(x_val, val_labels))
        except Exception:
            pass

    best_agg = selector.best()
    if best_agg:
        bk = best_agg["params"]["k"]
        print(f"  [Agglomerative] Best k={bk}")
        for seed in SEEDS:
            agg = AgglomerativeClustering(n_clusters=bk, linkage="ward")
            train_labels = agg.fit_predict(x_train_sub)
            if len(sub_idx) < len(x_train):
                train_labels_full = nearest_neighbor_label_transfer(
                    x_train_sub, train_labels, x_train
                )
            else:
                train_labels_full = train_labels
            test_labels = nearest_neighbor_label_transfer(x_train, train_labels_full, x_test)
            m = eval_labels(test_labels, x_test, adj_test, "Agglomerative", seed)
            m["seed"] = seed
            m["dataset"] = ds_name
            all_results.append(m)

    # ==================================================================
    # 5. Spectral Clustering  (uses baseline_k_grid)
    # ==================================================================
    print("  [Spectral] Tuning...")
    selector = MeanRankSelector()
    nn_grid = [5, 10, 20]
    for k in baseline_k_grid:
        for nn in nn_grid:
            try:
                sc = SpectralClustering(
                    n_clusters=k, affinity="nearest_neighbors",
                    n_neighbors=nn, random_state=42,
                )
                train_labels = sc.fit_predict(x_train_sub)
                if len(sub_idx) < len(x_train):
                    train_labels_full = nearest_neighbor_label_transfer(
                        x_train_sub, train_labels, x_train
                    )
                else:
                    train_labels_full = train_labels
                val_labels = nearest_neighbor_label_transfer(
                    x_train, train_labels_full, x_val
                )
                selector.add({"k": k, "nn": nn}, safe_internal_metrics(x_val, val_labels))
            except Exception:
                pass

    best_sc = selector.best()
    if best_sc:
        bp = best_sc["params"]
        print(f"  [Spectral] Best k={bp['k']} nn={bp['nn']}")
        for seed in SEEDS:
            try:
                sc = SpectralClustering(
                    n_clusters=bp["k"], affinity="nearest_neighbors",
                    n_neighbors=bp["nn"], random_state=seed,
                )
                train_labels = sc.fit_predict(x_train_sub)
                if len(sub_idx) < len(x_train):
                    train_labels_full = nearest_neighbor_label_transfer(
                        x_train_sub, train_labels, x_train
                    )
                else:
                    train_labels_full = train_labels
                test_labels = nearest_neighbor_label_transfer(
                    x_train, train_labels_full, x_test
                )
                m = eval_labels(test_labels, x_test, adj_test, "Spectral", seed)
                m["seed"] = seed
                m["dataset"] = ds_name
                all_results.append(m)
            except Exception:
                pass

    # -- Incremental save: protect results collected so far ----------------
    ds_dir = ensure_dir(output_dir / ds_name)
    if all_results:
        _tmp = pd.DataFrame(all_results)
        _tmp.to_csv(ds_dir / "per_seed_results.csv", index=False)
        print(f"\n  [checkpoint] Saved {len(_tmp)} rows (before density methods)")

    # -- Density methods: skip on large datasets (C-level OOM kills) ------
    DENSITY_MAX_TRAIN = 100_000  # DBSCAN/OPTICS need O(n^2) memory
    if x_train.shape[0] > DENSITY_MAX_TRAIN:
        print(f"\n  [DBSCAN] Skipped — training set ({x_train.shape[0]:,} rows) exceeds"
              f" {DENSITY_MAX_TRAIN:,} limit for density methods")
        print(f"  [OPTICS] Skipped — same reason")
    else:
        # ==============================================================
        # 6. DBSCAN
        # ==============================================================
        print("  [DBSCAN] Tuning...")
        selector = MeanRankSelector()
        eps_grid = [0.2, 0.5, 1.0, 2.0, 5.0]
        ms_grid = [5, 10, 20]
        for eps in eps_grid:
            for ms in ms_grid:
                try:
                    db = DBSCAN(eps=eps, min_samples=ms)
                    train_labels = db.fit_predict(x_train)
                    if len(np.unique(train_labels[train_labels >= 0])) < 2:
                        continue
                    val_labels = nearest_neighbor_label_transfer(x_train, train_labels, x_val)
                    selector.add(
                        {"eps": eps, "min_samples": ms},
                        safe_internal_metrics(x_val, val_labels),
                    )
                except Exception:
                    pass

        best_db = selector.best()
        if best_db:
            bp = best_db["params"]
            print(f"  [DBSCAN] Best eps={bp['eps']} ms={bp['min_samples']}")
            db = DBSCAN(eps=bp["eps"], min_samples=bp["min_samples"])
            train_labels = db.fit_predict(x_train)
            test_labels = nearest_neighbor_label_transfer(x_train, train_labels, x_test)
            for seed in SEEDS:
                m = eval_labels(test_labels, x_test, adj_test, "DBSCAN", seed)
                m["seed"] = seed
                m["dataset"] = ds_name
                all_results.append(m)

        # ==============================================================
        # 7. OPTICS
        # ==============================================================
        print("  [OPTICS] Tuning...")
        selector = MeanRankSelector()
        for ms in ms_grid:
            try:
                op = OPTICS(min_samples=ms)
                train_labels = op.fit_predict(x_train)
                if len(np.unique(train_labels[train_labels >= 0])) < 2:
                    continue
                val_labels = nearest_neighbor_label_transfer(x_train, train_labels, x_val)
                selector.add(
                    {"min_samples": ms},
                    safe_internal_metrics(x_val, val_labels),
                )
            except Exception:
                pass

        best_op = selector.best()
        if best_op:
            bp = best_op["params"]
            print(f"  [OPTICS] Best ms={bp['min_samples']}")
            op = OPTICS(min_samples=bp["min_samples"])
            train_labels = op.fit_predict(x_train)
            test_labels = nearest_neighbor_label_transfer(x_train, train_labels, x_test)
            for seed in SEEDS:
                m = eval_labels(test_labels, x_test, adj_test, "OPTICS", seed)
                m["seed"] = seed
                m["dataset"] = ds_name
                all_results.append(m)

    # -- Save per-dataset results (final) ----------------------------------
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(ds_dir / "per_seed_results.csv", index=False)
    print(f"\n  Saved {len(results_df)} result rows to {ds_dir / 'per_seed_results.csv'}")

    return results_df


def summarise_results(all_df: pd.DataFrame, output_dir: Path) -> None:
    """Compute mean +/- std across seeds, and write summary CSV + LaTeX."""
    if all_df.empty:
        return

    metrics = ["silhouette_x", "silhouette_r", "dbi", "ch", "modularity_q", "n_clusters"]
    summary_rows = []

    for ds in all_df["dataset"].unique():
        ds_df = all_df[all_df["dataset"] == ds]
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
    summary.to_csv(output_dir / "summary_all_datasets.csv", index=False)
    print(f"\nSummary saved to {output_dir / 'summary_all_datasets.csv'}")

    # -- Generate LaTeX snippet for each dataset ---------------------------
    for ds in all_df["dataset"].unique():
        ds_summary = summary[summary["dataset"] == ds].copy()
        if ds_summary.empty:
            continue
        latex_lines = [
            f"% Table 2 results for {ds} (auto-generated)",
            f"% Sil_X = X-space Silhouette; Sil_R = R-space Silhouette; DBI, CH in X-space",
            r"\begin{tabular}{l c c c c c c}",
            r"\toprule",
            r"Method & $K$ & Sil$_X$\,$\uparrow$ & Sil$_R$\,$\uparrow$ & DBI$\downarrow$ & CH$\uparrow$ & $Q$\,$\uparrow$ \\",
            r"\midrule",
        ]
        for _, r in ds_summary.iterrows():
            sil_x = f"{r['silhouette_x_mean']:.4f}" if np.isfinite(r.get("silhouette_x_mean", np.nan)) else "--"
            sil_r = f"{r['silhouette_r_mean']:.4f}" if np.isfinite(r.get("silhouette_r_mean", np.nan)) else "--"
            dbi = f"{r['dbi_mean']:.4f}" if np.isfinite(r.get("dbi_mean", np.nan)) else "--"
            ch = f"{r['ch_mean']:.1f}" if np.isfinite(r.get("ch_mean", np.nan)) else "--"
            mod = f"{r['modularity_q_mean']:.4f}" if np.isfinite(r.get("modularity_q_mean", np.nan)) else "--"
            ncl = f"{r['n_clusters_mean']:.0f}" if np.isfinite(r.get("n_clusters_mean", np.nan)) else "--"
            latex_lines.append(
                f"{r['method']} & {ncl} & {sil_x} & {sil_r} & {dbi} & {ch} & {mod} \\\\"
            )
        latex_lines.extend([r"\bottomrule", r"\end{tabular}"])
        tex_path = output_dir / f"table2_{ds.lower()}_results.tex"
        tex_path.write_text("\n".join(latex_lines), encoding="utf-8")
        print(f"  LaTeX table: {tex_path}")


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = ensure_dir(args.output_dir)

    print("ZI-GMR-Lap Reproducibility Script")
    print(f"  Data directory:   {data_dir}")
    print(f"  Output directory: {output_dir}")
    print(f"  Datasets:         {args.datasets}")
    print(f"  Seeds:            {SEEDS}")
    print(f"  EM restarts:      {args.n_restarts}")
    print(f"  Shrinkage alpha:  {args.shrinkage_alpha}")
    print(f"  Quick mode:       {args.quick}")
    print(f"  Evaluation:       Dual-space (Sil_X in feature space, Sil_R in responsibility space; DBI/CH in X-space)")

    all_frames = []
    for ds_name in args.datasets:
        spec = DATASET_SPECS[ds_name]
        set_random_seed(42)
        df = run_dataset(ds_name, spec, data_dir, output_dir, args)
        if not df.empty:
            all_frames.append(df)

    if all_frames:
        all_df = pd.concat(all_frames, ignore_index=True)
        all_df.to_csv(output_dir / "all_raw_results.csv", index=False)
        summarise_results(all_df, output_dir)
        print(f"\nAll raw results: {output_dir / 'all_raw_results.csv'}")
    else:
        print("\nNo datasets produced results.")

    print("\nDone.")


if __name__ == "__main__":
    main()
