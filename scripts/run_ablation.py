#!/usr/bin/env python3
"""Ablation study runner for ZI-GMR-Lap.

Runs three variants on each dataset (ND, RM, TIM):
  1. Full model   – ZI-GMR-Lap with both hurdle gate and Laplacian penalty
  2. No-ZI        – Remove hurdle gate (all observations go to GMM,
                     i.e. treat zero_mask as all-False), keep Laplacian
  3. No-Lap       – Remove Laplacian (set lambda_reg = 0), keep hurdle gate

Each variant uses the SAME best hyperparameters (K, cov_type) selected
by the full model on the validation split, except:
  - No-ZI  keeps the same K and lambda but disables the zero mask
  - No-Lap keeps the same K but forces lambda = 0

Usage
-----
    python scripts/run_ablation.py --data-dir data/ --output-dir output/

Outputs
-------
    output/ablation_results.csv    – Per-seed per-dataset Sil_R for each variant
    output/ablation_summary.csv    – Macro-averaged Sil_R per variant
    output/ablation_bar_values.txt – Values ready for the manuscript bar chart
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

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
# Constants — same as reproduce_results.py
# ===================================================================

SEEDS = [42, 123, 456, 789, 1024]
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20
SILHOUETTE_SAMPLE_SIZE = 5000

from sklearn.metrics import silhouette_score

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
# Helpers (copied from reproduce_results.py)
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

SOFTMAX_TAU = 1.0

def silhouette_in_R_space(labels, R, random_state=42):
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

def eval_labels(labels, x, adjacency=None, method_name="", random_state=42,
                R=None):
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

        if R is not None:
            sil_r = silhouette_in_R_space(labels, R, random_state)
        else:
            sil_r = float("nan")

        x_metrics = safe_internal_metrics(x, labels)
        m = {
            "silhouette_x": sil_x,
            "silhouette_r": sil_r,
            "dbi": x_metrics.get("dbi", float("nan")),
            "ch": x_metrics.get("ch", float("nan")),
        }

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
# Ablation pipeline
# ===================================================================

def run_ablation_dataset(
    ds_name: str,
    spec: dict,
    data_dir: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> list[dict]:
    """Run the full model and both ablated variants for one dataset."""
    print(f"\n{'='*60}")
    print(f"  Ablation Study — Dataset: {ds_name}")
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
    print(f"  Zero-mask rate: {zero_mask_all.mean():.1%}")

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
    laplacian = laplacian_from_adjacency(adjacency, normalized=False)
    print(f"  Graph: {adjacency.nnz // 2:,} edges")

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
    ref_idx = np.concatenate([train_idx, val_idx])
    adj_cross = cross_slice(adjacency, test_idx, ref_idx)
    x_ref = x_all[ref_idx]
    zm_ref = zero_mask_all[ref_idx]
    lap_ref = slice_laplacian(laplacian, ref_idx)

    print(f"  Split: train={len(train_idx):,} val={len(val_idx):,} test={len(test_idx):,}")

    zi_k_grid = spec["zi_k_grid"]
    lambda_grid = spec["lambda_grid"]
    if args.quick:
        zi_k_grid = zi_k_grid[:2]
        lambda_grid = lambda_grid[:2]

    # ==================================================================
    # Phase 1: Tune the full model (same as Table 2)
    # ==================================================================
    print("\n  [Phase 1] Tuning full ZI-GMR-Lap...")
    selector = MeanRankSelector()
    for k in zi_k_grid:
        for lam in lambda_grid:
            try:
                model = ZIGMRLap(
                    n_components=k,
                    lambda_reg=lam,
                    covariance_type="full_shrunk",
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
                    {"k": k, "lambda": lam, "cov_type": "full_shrunk"},
                    val_metrics,
                )
            except Exception as exc:
                print(f"    k={k} lam={lam}: {exc}")

    best_zi = selector.best()
    if best_zi is None:
        print("  [FATAL] No valid configuration found for full model!")
        return []

    bp = best_zi["params"]
    best_k = bp["k"]
    best_lam = bp["lambda"]
    print(f"  [Full] Best: k={best_k} lam={best_lam}")

    # ==================================================================
    # Phase 2: Run all three variants with the selected K
    # ==================================================================
    all_ablation_results = []

    # Variant definitions:
    #   Full    — normal zero_mask, normal lambda
    #   No-ZI   — zero_mask all False (no hurdle gate), normal lambda
    #   No-Lap  — normal zero_mask, lambda = 0
    variants = {
        "Full": {
            "lambda_reg": best_lam,
            "use_zero_mask": True,
            "description": "Full ZI-GMR-Lap",
        },
        "No-ZI": {
            "lambda_reg": best_lam,
            "use_zero_mask": False,
            "description": "Remove hurdle gate (all obs go to GMM)",
        },
        "No-Lap": {
            "lambda_reg": 0.0,
            "use_zero_mask": True,
            "description": "Remove Laplacian penalty (lambda=0)",
        },
    }

    for variant_name, vcfg in variants.items():
        print(f"\n  [{variant_name}] {vcfg['description']}")
        lam_v = vcfg["lambda_reg"]

        for seed in SEEDS:
            try:
                model = ZIGMRLap(
                    n_components=best_k,
                    lambda_reg=lam_v,
                    covariance_type="full_shrunk",
                    shrinkage_alpha=args.shrinkage_alpha,
                    reg_covar=1e-6,
                    max_em_iters=args.max_em_iters,
                    em_tol=1e-4,
                    n_restarts=args.n_restarts,
                    random_state=seed,
                )

                # Choose zero mask based on variant
                if vcfg["use_zero_mask"]:
                    zm_tr = zm_train
                    zm_v = zm_val
                    zm_t = zm_test
                    zm_r = zm_ref
                else:
                    # No-ZI: treat ALL observations as non-zero
                    zm_tr = np.zeros_like(zm_train, dtype=bool)
                    zm_v = np.zeros_like(zm_val, dtype=bool)
                    zm_t = np.zeros_like(zm_test, dtype=bool)
                    zm_r = np.zeros_like(zm_ref, dtype=bool)

                model.fit(x_train, zm_tr, lap_train, x_val, zm_v, lap_val)

                if adj_cross is not None:
                    R_test = model.predict_reference(
                        x_ref, zm_r, lap_ref, x_test, zm_t, adj_cross
                    )
                    test_labels = np.argmax(R_test, axis=1)
                else:
                    R_test = model.predict_proba(x_test, zm_t, lap_test)
                    test_labels = np.argmax(R_test, axis=1)

                m = eval_labels(test_labels, x_test, adj_test, variant_name, seed,
                               R=R_test)
                m["seed"] = seed
                m["dataset"] = ds_name
                m["variant"] = variant_name
                all_ablation_results.append(m)
                print(f"    seed={seed}: Sil_R={m['silhouette_r']:.4f}  "
                      f"Sil_X={m['silhouette_x']:.4f}  Q={m['modularity_q']:.4f}  K={m['n_clusters']}")
            except Exception as exc:
                print(f"    seed={seed}: FAILED — {exc}")

    return all_ablation_results


def main():
    ap = argparse.ArgumentParser(
        description="Run ablation study for ZI-GMR-Lap."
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

    print("ZI-GMR-Lap Ablation Study")
    print(f"  Data directory:   {data_dir}")
    print(f"  Output directory: {output_dir}")
    print(f"  Datasets:         {args.datasets}")
    print(f"  Seeds:            {SEEDS}")

    all_results = []
    for ds_name in args.datasets:
        spec = DATASET_SPECS[ds_name]
        set_random_seed(42)
        results = run_ablation_dataset(ds_name, spec, data_dir, output_dir, args)
        all_results.extend(results)

    if not all_results:
        print("\nNo results produced.")
        return

    # -- Save detailed results ---------------------------------------------
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(output_dir / "ablation_results.csv", index=False)
    print(f"\nDetailed results: {output_dir / 'ablation_results.csv'}")

    # -- Summary: mean Sil_R per variant per dataset -----------------------
    summary_rows = []
    for ds in results_df["dataset"].unique():
        ds_df = results_df[results_df["dataset"] == ds]
        for variant in ["Full", "No-ZI", "No-Lap"]:
            vdf = ds_df[ds_df["variant"] == variant]
            if vdf.empty:
                continue
            summary_rows.append({
                "dataset": ds,
                "variant": variant,
                "silhouette_r_mean": vdf["silhouette_r"].mean(),
                "silhouette_r_std": vdf["silhouette_r"].std(),
                "silhouette_x_mean": vdf["silhouette_x"].mean(),
                "modularity_q_mean": vdf["modularity_q"].mean(),
                "n_clusters_mean": vdf["n_clusters"].mean(),
            })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "ablation_summary.csv", index=False)
    print(f"Summary: {output_dir / 'ablation_summary.csv'}")

    # -- Macro-averaged values for the bar chart ---------------------------
    print("\n" + "=" * 60)
    print("  BAR CHART VALUES (macro-averaged Sil_R across datasets)")
    print("=" * 60)
    bar_lines = []
    for variant in ["Full", "No-ZI", "No-Lap"]:
        per_ds = []
        for ds in ["ND", "RM", "TIM"]:
            vdf = results_df[(results_df["dataset"] == ds) & (results_df["variant"] == variant)]
            if not vdf.empty:
                per_ds.append(vdf["silhouette_r"].mean())
        if per_ds:
            macro = np.mean(per_ds)
            line = f"  {variant:8s}  macro Sil_R = {macro:.4f}  (per-ds: {', '.join(f'{v:.4f}' for v in per_ds)})"
            print(line)
            bar_lines.append(line)

    # Save bar values to text file
    bar_path = output_dir / "ablation_bar_values.txt"
    bar_path.write_text("\n".join([
        "Ablation Bar Chart Values",
        "=" * 40,
        "Macro-averaged Sil_R across ND, RM, TIM",
        "",
    ] + bar_lines + [
        "",
        "Use these values to update the bar chart in Section 6.4 of the manuscript.",
        "Replace heights in the \\fill commands in the tikzpicture environment.",
    ]), encoding="utf-8")
    print(f"\nBar chart values: {bar_path}")

    # -- Per-dataset breakdown ---------------------------------------------
    print("\n  Per-Dataset Breakdown:")
    for ds in ["ND", "RM", "TIM"]:
        print(f"\n  {ds}:")
        for variant in ["Full", "No-ZI", "No-Lap"]:
            vdf = results_df[(results_df["dataset"] == ds) & (results_df["variant"] == variant)]
            if not vdf.empty:
                print(f"    {variant:8s}  Sil_R={vdf['silhouette_r'].mean():.4f} ± {vdf['silhouette_r'].std():.4f}"
                      f"  Sil_X={vdf['silhouette_x'].mean():.4f}"
                      f"  Q={vdf['modularity_q'].mean():.4f}"
                      f"  K={vdf['n_clusters'].mean():.0f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
