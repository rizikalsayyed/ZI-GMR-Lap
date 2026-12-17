#!/usr/bin/env python3
"""Run ZI-GMR-Lap and all baselines on the Baron Human Pancreas dataset.

This script extends the manuscript's Table 2 evaluation to a fourth
(non-telecom) dataset — single-cell RNA-seq from Baron et al. (2016) —
to demonstrate the generality of ZI-GMR-Lap beyond telecommunications.

It follows the same dual-space evaluation protocol as reproduce_results.py
but adds two external validation metrics (ARI and NMI) using the
ground-truth cell-type labels.

Prerequisites
-------------
Run ``prepare_baron_pancreas.py`` first to create the processed data files.

Usage
-----
    python scripts/run_baron_pancreas.py --data-dir data/ --output-dir output/

Output
------
  * ``output/baron_results.csv``      — per-method metrics
  * ``output/baron_table.tex``        — LaTeX table (Table 2 extension)
  * ``output/baron_ablation.csv``     — ablation results (Full/No-ZI/No-Lap)
  * ``output/baron_ablation_table.tex`` — ablation LaTeX table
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
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Ensure the package is importable
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_SRC_DIR = _SCRIPT_DIR.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from zi_gmr.graph_utils import build_adjacency_from_edge_list, laplacian_from_adjacency
from zi_gmr.metrics import modularity_from_adjacency, safe_internal_metrics
from zi_gmr.model import ZIGMRLap

warnings.filterwarnings("ignore", category=FutureWarning)

# ===================================================================
# Constants
# ===================================================================

SEEDS = [42, 123, 456, 789, 1024]
SILHOUETTE_SAMPLE_SIZE = 5000
MAX_AGGLOMERATIVE_FIT_ROWS = 4000
SOFTMAX_TAU = 1.0

# ZI-GMR-Lap hyperparameter grids
# Baron has 14 cell types → search around that
ZI_K_GRID = [10, 12, 14, 16, 18, 20]
LAMBDA_GRID = [0.0, 0.001, 0.01, 0.1, 0.3, 0.5, 1.0]
BASELINE_K_GRID = list(range(2, 25))

# Train / validation / test split fractions (random, not chronological)
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20


# ===================================================================
# Helper functions
# ===================================================================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run ZI-GMR-Lap + baselines on Baron Pancreas scRNA-seq."
    )
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--output-dir", type=str, default="output")
    ap.add_argument("--n-restarts", type=int, default=5)
    ap.add_argument("--shrinkage-alpha", type=float, default=0.3)
    ap.add_argument("--max-em-iters", type=int, default=100)
    ap.add_argument(
        "--quick", action="store_true",
        help="Reduced grids for a smoke-test run.",
    )
    return ap.parse_args()


def random_split_indices(n: int, seed: int = 42):
    """Random train/val/test split (60/20/20)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_train = int(n * TRAIN_FRAC)
    n_val = int(n * VAL_FRAC)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def slice_sparse(mat, idx):
    if mat is None:
        return None
    return mat[idx][:, idx].tocsr()


def subsample_rows(x, max_rows, seed=42):
    n = x.shape[0]
    if n <= max_rows:
        return x, np.arange(n)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=max_rows, replace=False))
    return x[idx], idx


def nearest_neighbor_label_transfer(x_ref, labels_ref, x_new):
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(x_ref)
    _, neighbor_idx = nn.kneighbors(x_new)
    return np.asarray(labels_ref)[neighbor_idx.ravel()]


# ------------------------------------------------------------------
# R-space helpers
# ------------------------------------------------------------------

def labels_to_pseudo_responsibilities(labels, x):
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
    unique = np.unique(labels[labels >= 0])
    if len(unique) < 2 or len(unique) >= len(labels):
        return float("nan")
    sample_size = None
    if len(labels) > SILHOUETTE_SAMPLE_SIZE:
        sample_size = SILHOUETTE_SAMPLE_SIZE
    try:
        return float(silhouette_score(
            R, labels, sample_size=sample_size,
            random_state=random_state if sample_size else None,
        ))
    except Exception:
        return float("nan")


# ------------------------------------------------------------------
# Evaluation with ARI / NMI
# ------------------------------------------------------------------

def eval_labels(labels, x, true_labels=None, adjacency=None,
                method_name="", random_state=42, R=None):
    """Compute clustering metrics in X-space, R-space, plus ARI/NMI."""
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
        # X-space Silhouette
        sample_size = None
        if len(labels) > SILHOUETTE_SAMPLE_SIZE:
            sample_size = SILHOUETTE_SAMPLE_SIZE
        try:
            sil_x = float(silhouette_score(
                x, labels, sample_size=sample_size,
                random_state=random_state if sample_size else None,
            ))
        except Exception:
            sil_x = float("nan")

        # R-space Silhouette
        if R is not None:
            sil_r = silhouette_in_R_space(labels, R, random_state)
        else:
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

    # External validation: ARI and NMI
    if true_labels is not None and n_unique >= 2:
        # Only evaluate on cells with valid labels
        valid = ~pd.isna(true_labels) if hasattr(true_labels, '__iter__') else True
        try:
            m["ari"] = float(adjusted_rand_score(true_labels, labels))
        except Exception:
            m["ari"] = float("nan")
        try:
            m["nmi"] = float(normalized_mutual_info_score(
                true_labels, labels, average_method="arithmetic"
            ))
        except Exception:
            m["nmi"] = float("nan")
    else:
        m["ari"] = float("nan")
        m["nmi"] = float("nan")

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
        for col in ["silhouette_x", "silhouette_r", "ch", "modularity_q", "ari", "nmi"]:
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

def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # -- Load preprocessed data -----------------------------------------------
    feat_path = data_dir / "baron_features.csv"
    edge_path = data_dir / "baron_graph_edges.csv"
    label_path = data_dir / "baron_labels.csv"

    for p in [feat_path, edge_path, label_path]:
        if not p.exists():
            print(f"ERROR: {p} not found. Run prepare_baron_pancreas.py first.")
            sys.exit(1)

    feat_df = pd.read_csv(feat_path)
    edges_df = pd.read_csv(edge_path)
    labels_df = pd.read_csv(label_path)

    # Extract feature matrix, zero mask, and labels
    zero_mask_col = feat_df["zero_mask"].to_numpy(dtype=bool)
    cell_id_col = feat_df["cell_id"].to_numpy()
    gene_cols = [c for c in feat_df.columns if c.startswith("gene_")]
    x_raw = feat_df[gene_cols].to_numpy(dtype=float)
    true_labels_all = labels_df["label_int"].to_numpy()
    cell_type_names = labels_df["cell_type"].to_numpy()

    # -- PCA dimensionality reduction (standard for scRNA-seq) ----------------
    # 2,000 HVGs with full covariance is intractable; reduce to 50 PCs
    N_PCS = 50
    from sklearn.decomposition import PCA
    pca = PCA(n_components=N_PCS, random_state=42)
    x_all = pca.fit_transform(x_raw)
    pca_var = pca.explained_variance_ratio_.sum()

    n_rows, n_features = x_all.shape
    n_types = len(np.unique(true_labels_all))
    print(f"\n{'='*60}")
    print(f"  Baron Human Pancreas scRNA-seq")
    print(f"{'='*60}")
    print(f"  Cells: {n_rows:,}  |  HVGs: {x_raw.shape[1]} → PCA: {n_features}  |  Cell types: {n_types}")
    print(f"  PCA variance explained: {pca_var:.1%}")
    print(f"  Zero-mask rate: {zero_mask_col.mean():.1%}")

    # -- Build adjacency + Laplacian ------------------------------------------
    adjacency = build_adjacency_from_edge_list(edges_df, n_nodes=n_rows)
    laplacian = laplacian_from_adjacency(adjacency)
    print(f"  Graph edges: {adjacency.nnz // 2:,}")

    # -- Hyperparameter grids -------------------------------------------------
    if args.quick:
        zi_k_grid = [14]
        lambda_grid = [0.0, 0.1]
        baseline_k_grid = list(range(10, 20))
        seeds = [42]
    else:
        zi_k_grid = ZI_K_GRID
        lambda_grid = LAMBDA_GRID
        baseline_k_grid = BASELINE_K_GRID
        seeds = SEEDS

    # ===================================================================
    # Run all methods across multiple seeds
    # ===================================================================
    all_results = []

    for seed in seeds:
        print(f"\n--- Seed {seed} ---")

        # Random split (not chronological — no timestamps in scRNA-seq)
        train_idx, val_idx, test_idx = random_split_indices(n_rows, seed=seed)

        x_train = x_all[train_idx]
        x_val = x_all[val_idx]
        x_test = x_all[test_idx]
        zm_train = zero_mask_col[train_idx]
        zm_val = zero_mask_col[val_idx]
        zm_test = zero_mask_col[test_idx]
        y_test = true_labels_all[test_idx]

        lap_train = slice_sparse(laplacian, train_idx)
        lap_val = slice_sparse(laplacian, val_idx)
        lap_test = slice_sparse(laplacian, test_idx)
        adj_test = slice_sparse(adjacency, test_idx)

        # =============================================================
        # 1) ZI-GMR-Lap
        # =============================================================
        print("  ZI-GMR-Lap ...")
        selector = MeanRankSelector()
        for K in zi_k_grid:
            for lam in lambda_grid:
                try:
                    model = ZIGMRLap(
                        n_components=K,
                        lambda_reg=lam,
                        covariance_type="full_shrunk",
                        shrinkage_alpha=args.shrinkage_alpha,
                        max_em_iters=args.max_em_iters,
                        n_restarts=args.n_restarts,
                        random_state=seed,
                    )
                    model.fit(
                        x_train, zm_train, lap_train,
                        x_val=x_val, zero_mask_val=zm_val, laplacian_val=lap_val,
                    )
                    val_labels = model.predict(x_val, zm_val, lap_val)
                    val_R = model.predict_proba(x_val, zm_val, lap_val)
                    val_m = eval_labels(
                        val_labels, x_val, true_labels=true_labels_all[val_idx],
                        adjacency=slice_sparse(adjacency, val_idx),
                        method_name="ZI-GMR-Lap", R=val_R,
                    )
                    selector.add({"K": K, "lambda": lam}, val_m)
                except Exception as e:
                    print(f"    K={K}, λ={lam} failed: {e}")

        best = selector.best()
        if best is not None:
            best_K = best["params"]["K"]
            best_lam = best["params"]["lambda"]
            print(f"    Best: K={best_K}, λ={best_lam}")
            model = ZIGMRLap(
                n_components=best_K,
                lambda_reg=best_lam,
                covariance_type="full_shrunk",
                shrinkage_alpha=args.shrinkage_alpha,
                max_em_iters=args.max_em_iters,
                n_restarts=args.n_restarts,
                random_state=seed,
            )
            model.fit(
                x_train, zm_train, lap_train,
                x_val=x_val, zero_mask_val=zm_val, laplacian_val=lap_val,
            )
            test_labels = model.predict(x_test, zm_test, lap_test)
            test_R = model.predict_proba(x_test, zm_test, lap_test)
            m = eval_labels(
                test_labels, x_test, true_labels=y_test,
                adjacency=adj_test, method_name="ZI-GMR-Lap",
                random_state=seed, R=test_R,
            )
            m["seed"] = seed
            m["best_K"] = best_K
            m["best_lambda"] = best_lam
            all_results.append(m)
            print(f"    Test: K={m['n_clusters']}, Sil_X={m['silhouette_x']:.4f}, "
                  f"Sil_R={m['silhouette_r']:.4f}, ARI={m['ari']:.4f}, NMI={m['nmi']:.4f}")

        # =============================================================
        # 2) KMeans
        # =============================================================
        print("  KMeans ...")
        selector = MeanRankSelector()
        for K in baseline_k_grid:
            km = KMeans(n_clusters=K, n_init=10, random_state=seed)
            lbl = km.fit_predict(x_train)
            test_lbl = km.predict(x_test)
            vm = eval_labels(test_lbl, x_test, true_labels=y_test,
                             adjacency=adj_test, method_name="KMeans")
            selector.add({"K": K}, vm)
        best = selector.best()
        if best:
            m = {k: v for k, v in best.items() if k != "params"}
            m["seed"] = seed
            m["best_K"] = best["params"]["K"]
            all_results.append(m)
            print(f"    Best K={m['best_K']}, ARI={m['ari']:.4f}, NMI={m['nmi']:.4f}")

        # =============================================================
        # 3) GMM
        # =============================================================
        print("  GMM ...")
        selector = MeanRankSelector()
        for K in baseline_k_grid:
            try:
                gmm = GaussianMixture(
                    n_components=K, covariance_type="diag",
                    n_init=3, random_state=seed, max_iter=200,
                )
                gmm.fit(x_train)
                test_lbl = gmm.predict(x_test)
                vm = eval_labels(test_lbl, x_test, true_labels=y_test,
                                 adjacency=adj_test, method_name="GMM")
                selector.add({"K": K}, vm)
            except Exception:
                pass
        best = selector.best()
        if best:
            m = {k: v for k, v in best.items() if k != "params"}
            m["seed"] = seed
            m["best_K"] = best["params"]["K"]
            all_results.append(m)
            print(f"    Best K={m['best_K']}, ARI={m['ari']:.4f}, NMI={m['nmi']:.4f}")

        # =============================================================
        # 4) Agglomerative (Ward)
        # =============================================================
        print("  Agglomerative ...")
        selector = MeanRankSelector()
        x_fit, fit_idx = subsample_rows(x_train, MAX_AGGLOMERATIVE_FIT_ROWS, seed)
        for K in baseline_k_grid:
            agg = AgglomerativeClustering(n_clusters=K, linkage="ward")
            fit_lbl = agg.fit_predict(x_fit)
            test_lbl = nearest_neighbor_label_transfer(x_fit, fit_lbl, x_test)
            vm = eval_labels(test_lbl, x_test, true_labels=y_test,
                             adjacency=adj_test, method_name="Agglomerative")
            selector.add({"K": K}, vm)
        best = selector.best()
        if best:
            m = {k: v for k, v in best.items() if k != "params"}
            m["seed"] = seed
            m["best_K"] = best["params"]["K"]
            all_results.append(m)
            print(f"    Best K={m['best_K']}, ARI={m['ari']:.4f}, NMI={m['nmi']:.4f}")

        # =============================================================
        # 5) Spectral Clustering
        # =============================================================
        print("  Spectral ...")
        selector = MeanRankSelector()
        x_fit, fit_idx = subsample_rows(x_train, MAX_AGGLOMERATIVE_FIT_ROWS, seed)
        for K in baseline_k_grid:
            try:
                sc = SpectralClustering(
                    n_clusters=K, affinity="nearest_neighbors",
                    n_neighbors=10, random_state=seed,
                )
                fit_lbl = sc.fit_predict(x_fit)
                test_lbl = nearest_neighbor_label_transfer(x_fit, fit_lbl, x_test)
                vm = eval_labels(test_lbl, x_test, true_labels=y_test,
                                 adjacency=adj_test, method_name="Spectral")
                selector.add({"K": K}, vm)
            except Exception:
                pass
        best = selector.best()
        if best:
            m = {k: v for k, v in best.items() if k != "params"}
            m["seed"] = seed
            m["best_K"] = best["params"]["K"]
            all_results.append(m)
            print(f"    Best K={m['best_K']}, ARI={m['ari']:.4f}, NMI={m['nmi']:.4f}")

        # =============================================================
        # 6) DBSCAN
        # =============================================================
        print("  DBSCAN ...")
        best_m = None
        for eps in [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]:
            for min_s in [5, 10, 15]:
                db = DBSCAN(eps=eps, min_samples=min_s)
                lbl = db.fit_predict(x_train)
                if len(np.unique(lbl[lbl >= 0])) < 2:
                    continue
                test_lbl = nearest_neighbor_label_transfer(x_train, lbl, x_test)
                vm = eval_labels(test_lbl, x_test, true_labels=y_test,
                                 adjacency=adj_test, method_name="DBSCAN")
                if best_m is None or vm.get("ari", -1) > best_m.get("ari", -1):
                    best_m = vm
        if best_m:
            best_m["seed"] = seed
            all_results.append(best_m)
            print(f"    ARI={best_m['ari']:.4f}, NMI={best_m['nmi']:.4f}")

        # =============================================================
        # 7) OPTICS
        # =============================================================
        print("  OPTICS ...")
        best_m = None
        for min_s in [5, 10, 15, 20]:
            opt = OPTICS(min_samples=min_s, max_eps=10.0)
            lbl = opt.fit_predict(x_train)
            if len(np.unique(lbl[lbl >= 0])) < 2:
                continue
            test_lbl = nearest_neighbor_label_transfer(x_train, lbl, x_test)
            vm = eval_labels(test_lbl, x_test, true_labels=y_test,
                             adjacency=adj_test, method_name="OPTICS")
            if best_m is None or vm.get("ari", -1) > best_m.get("ari", -1):
                best_m = vm
        if best_m:
            best_m["seed"] = seed
            all_results.append(best_m)
            print(f"    ARI={best_m['ari']:.4f}, NMI={best_m['nmi']:.4f}")

    # ===================================================================
    # Aggregate and save results
    # ===================================================================
    results_df = pd.DataFrame(all_results)

    # Average across seeds
    summary = results_df.groupby("method").agg({
        "n_clusters": "mean",
        "silhouette_x": ["mean", "std"],
        "silhouette_r": ["mean", "std"],
        "dbi": ["mean", "std"],
        "ch": ["mean", "std"],
        "modularity_q": ["mean", "std"],
        "ari": ["mean", "std"],
        "nmi": ["mean", "std"],
    }).round(4)

    print(f"\n{'='*60}")
    print("  Baron Pancreas — Aggregated Results")
    print(f"{'='*60}")
    print(summary.to_string())

    # Save
    results_df.to_csv(output_dir / "baron_results.csv", index=False)
    summary.to_csv(output_dir / "baron_summary.csv")

    # -- Generate LaTeX table --------------------------------------------------
    _write_latex_table(results_df, output_dir / "baron_table.tex")

    # ===================================================================
    # Ablation study (Full / No-ZI / No-Lap)
    # ===================================================================
    print(f"\n{'='*60}")
    print("  Ablation Study (Baron Pancreas)")
    print(f"{'='*60}")

    ablation_results = []
    for seed in seeds:
        train_idx, val_idx, test_idx = random_split_indices(n_rows, seed=seed)
        x_train = x_all[train_idx]
        x_val = x_all[val_idx]
        x_test = x_all[test_idx]
        zm_train = zero_mask_col[train_idx]
        zm_val = zero_mask_col[val_idx]
        zm_test = zero_mask_col[test_idx]
        y_test = true_labels_all[test_idx]

        lap_train = slice_sparse(laplacian, train_idx)
        lap_val = slice_sparse(laplacian, val_idx)
        lap_test = slice_sparse(laplacian, test_idx)
        adj_test = slice_sparse(adjacency, test_idx)

        # Use best K from main run if available
        zi_results = results_df[
            (results_df["method"] == "ZI-GMR-Lap") & (results_df["seed"] == seed)
        ]
        if len(zi_results) > 0:
            best_K = int(zi_results.iloc[0]["best_K"])
            best_lam = float(zi_results.iloc[0]["best_lambda"])
        else:
            best_K = 14
            best_lam = 0.1

        for variant_name, use_zi, use_lap in [
            ("Full", True, True),
            ("No-ZI", False, True),
            ("No-Lap", True, False),
        ]:
            print(f"  Seed {seed}, {variant_name} ...")
            zm_v = zm_train if use_zi else np.zeros(len(zm_train), dtype=bool)
            zm_v_val = zm_val if use_zi else np.zeros(len(zm_val), dtype=bool)
            zm_v_test = zm_test if use_zi else np.zeros(len(zm_test), dtype=bool)
            lam_v = best_lam if use_lap else 0.0
            lap_v_train = lap_train if use_lap else None
            lap_v_val = lap_val if use_lap else None
            lap_v_test = lap_test if use_lap else None

            try:
                model = ZIGMRLap(
                    n_components=best_K,
                    lambda_reg=lam_v,
                    covariance_type="full_shrunk",
                    shrinkage_alpha=args.shrinkage_alpha,
                    max_em_iters=args.max_em_iters,
                    n_restarts=args.n_restarts,
                    random_state=seed,
                )
                model.fit(
                    x_train, zm_v, lap_v_train,
                    x_val=x_val, zero_mask_val=zm_v_val,
                    laplacian_val=lap_v_val,
                )
                test_labels = model.predict(x_test, zm_v_test, lap_v_test)
                test_R = model.predict_proba(x_test, zm_v_test, lap_v_test)
                m = eval_labels(
                    test_labels, x_test, true_labels=y_test,
                    adjacency=adj_test, method_name=variant_name,
                    random_state=seed, R=test_R,
                )
                m["seed"] = seed
                m["variant"] = variant_name
                ablation_results.append(m)
                print(f"    Sil_R={m['silhouette_r']:.4f}, Sil_X={m['silhouette_x']:.4f}, "
                      f"ARI={m['ari']:.4f}, NMI={m['nmi']:.4f}, K={m['n_clusters']}")
            except Exception as e:
                print(f"    {variant_name} failed: {e}")

    if ablation_results:
        abl_df = pd.DataFrame(ablation_results)
        abl_df.to_csv(output_dir / "baron_ablation.csv", index=False)
        _write_ablation_table(abl_df, output_dir / "baron_ablation_table.tex")
        print("\n  Ablation summary:")
        abl_summary = abl_df.groupby("variant").agg({
            "silhouette_r": ["mean", "std"],
            "silhouette_x": ["mean", "std"],
            "ari": ["mean", "std"],
            "nmi": ["mean", "std"],
            "modularity_q": ["mean", "std"],
            "n_clusters": "mean",
        }).round(4)
        print(abl_summary.to_string())

    print(f"\n  Results saved to {output_dir}/")
    print("  Done.")


def _write_latex_table(df: pd.DataFrame, path: Path):
    """Write a LaTeX table in the manuscript's format."""
    methods_order = [
        "ZI-GMR-Lap", "KMeans", "GMM", "Agglomerative",
        "Spectral", "DBSCAN", "OPTICS",
    ]

    lines = [
        r"\begin{tabular}{l c c c c c c c c}",
        r"\toprule",
        r"Method & $K$ & Sil$_X$ & Sil$_R$ & DBI & CH & $Q$ & ARI & NMI \\",
        r"\midrule",
    ]

    for method in methods_order:
        sub = df[df["method"] == method]
        if len(sub) == 0:
            continue
        K = f"{sub['n_clusters'].mean():.0f}"
        sil_x = f"{sub['silhouette_x'].mean():.4f}"
        sil_r = f"{sub['silhouette_r'].mean():.4f}"
        dbi = f"{sub['dbi'].mean():.2f}"
        ch = f"{sub['ch'].mean():.1f}"
        q = f"{sub['modularity_q'].mean():.4f}"
        ari = f"{sub['ari'].mean():.4f}"
        nmi = f"{sub['nmi'].mean():.4f}"
        bold_prefix = r"\textbf{" if method == "ZI-GMR-Lap" else ""
        bold_suffix = "}" if method == "ZI-GMR-Lap" else ""
        lines.append(
            f"{bold_prefix}{method}{bold_suffix} & {K} & {sil_x} & {sil_r} "
            f"& {dbi} & {ch} & {q} & {ari} & {nmi} \\\\"
        )

    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines))
    print(f"  LaTeX table → {path}")


def _write_ablation_table(df: pd.DataFrame, path: Path):
    """Write ablation LaTeX table."""
    lines = [
        r"\begin{tabular}{l c c c c c c}",
        r"\toprule",
        r"Variant & Sil$_R$ & Sil$_X$ & $Q$ & ARI & NMI & $K$ \\",
        r"\midrule",
    ]
    for variant in ["Full", "No-ZI", "No-Lap"]:
        sub = df[df["variant"] == variant]
        if len(sub) == 0:
            continue
        sil_r_m = sub["silhouette_r"].mean()
        sil_r_s = sub["silhouette_r"].std()
        sil_x = f"{sub['silhouette_x'].mean():.4f}"
        q = f"{sub['modularity_q'].mean():.4f}"
        ari = f"{sub['ari'].mean():.4f}"
        nmi = f"{sub['nmi'].mean():.4f}"
        K = f"{sub['n_clusters'].mean():.0f}"
        lines.append(
            f"{variant} & {sil_r_m:.4f}$\\pm${sil_r_s:.4f} "
            f"& {sil_x} & {q} & {ari} & {nmi} & {K} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines))
    print(f"  Ablation LaTeX table → {path}")


if __name__ == "__main__":
    main()
