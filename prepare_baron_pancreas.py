#!/usr/bin/env python3
"""Download and preprocess the Baron Human Pancreas scRNA-seq dataset.

This script prepares the Baron et al. (2016) human pancreas dataset
for use with ZI-GMR-Lap.  It produces three files in ``data/``:

  * ``baron_features.csv``  — log-normalised HVG expression matrix
  * ``baron_graph_edges.csv`` — k-NN graph edge list (source, target, weight)
  * ``baron_labels.csv``      — ground-truth cell-type labels

Citation
--------
Baron, M. et al. (2016) A Single-Cell Transcriptomic Map of the Human
and Mouse Pancreas Reveals Inter- and Intra-cell Population Structure.
*Cell Systems* 3, 346-360.  GEO accession: GSE84133.

Usage
-----
    pip install scanpy anndata
    python scripts/prepare_baron_pancreas.py --data-dir data/ --n-hvg 2000 --n-neighbors 15
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import scanpy as sc
    import anndata as ad
except ImportError:
    print("ERROR: scanpy and anndata are required.")
    print("  pip install scanpy anndata")
    sys.exit(1)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Prepare Baron Human Pancreas scRNA-seq dataset for ZI-GMR-Lap."
    )
    ap.add_argument(
        "--data-dir", type=str, default="data",
        help="Output directory for processed files.",
    )
    ap.add_argument(
        "--n-hvg", type=int, default=2000,
        help="Number of highly-variable genes to select (default 2000).",
    )
    ap.add_argument(
        "--n-neighbors", type=int, default=15,
        help="Number of nearest neighbours for the k-NN graph (default 15).",
    )
    ap.add_argument(
        "--zero-frac-threshold", type=float, default=0.97,
        help="Cells with gene-zero fraction above this are structural zeros (default 0.97).",
    )
    ap.add_argument(
        "--min-genes", type=int, default=200,
        help="Minimum expressed genes per cell for QC (default 200).",
    )
    ap.add_argument(
        "--min-cells", type=int, default=3,
        help="Minimum cells expressing a gene for QC (default 3).",
    )
    ap.add_argument(
        "--local-h5ad", type=str, default=None,
        help="Path to a local .h5ad file (skips download).",
    )
    return ap.parse_args()


def download_baron_pancreas() -> "ad.AnnData":
    """Download Baron human pancreas data from HuggingFace.

    Primary source: HuggingFace ``autoencodix/pancreas-fang`` dataset
    which provides an h5ad file with 8 569 cells × 20 125 genes and
    ground-truth ``assigned_cluster`` labels.

    Falls back to GEO (GSE84133) if HuggingFace is unreachable.
    """
    # ----- Try HuggingFace (primary) -----
    try:
        from huggingface_hub import hf_hub_download
        print("  Downloading Baron Pancreas from HuggingFace (autoencodix/pancreas-fang) ...")
        path = hf_hub_download(
            repo_id="autoencodix/pancreas-fang",
            repo_type="dataset",
            filename="pancreas.h5ad",
        )
        adata = ad.read_h5ad(path)
        print(f"    Downloaded: {adata.shape[0]} cells × {adata.shape[1]} genes")
        return adata
    except ImportError:
        print("    huggingface_hub not installed, trying GEO ...")
    except Exception as e:
        print(f"    HuggingFace download failed ({e}), trying GEO ...")

    # ----- Fallback: GEO direct download -----
    import urllib.request
    import gzip
    import io

    print("  Trying GEO download (GSE84133) ...")
    url = (
        "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE84133"
        "&format=file"
        "&file=GSE84133%5FGenerateTable%5F4%2Ecsv%2Egz"
    )
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=120) as response:
            compressed = response.read()
        raw_bytes = gzip.decompress(compressed)
        df = pd.read_csv(io.BytesIO(raw_bytes), index_col=0)
        adata = ad.AnnData(X=df.values.T.astype(np.float32))
        adata.obs_names = df.columns.tolist()
        adata.var_names = df.index.tolist()
        print(f"    Downloaded: {adata.shape[0]} cells × {adata.shape[1]} genes")
        return adata
    except Exception as e:
        print(f"    GEO download also failed ({e})")

    raise RuntimeError(
        "Could not download Baron pancreas data.\n"
        "Option 1: pip install huggingface_hub   (then re-run)\n"
        "Option 2: Manually download pancreas.h5ad from\n"
        "  https://huggingface.co/datasets/autoencodix/pancreas-fang\n"
        "  and place it in data/ as baron_pancreas.h5ad\n"
        "  then re-run with:  --local-h5ad data/baron_pancreas.h5ad"
    )


def load_baron_from_local(path: str) -> "ad.AnnData":
    """Load from a local copy of the GEO CSV or h5ad file."""
    p = Path(path)
    if p.suffix == ".h5ad":
        return ad.read_h5ad(p)
    # CSV format: genes × cells
    df = pd.read_csv(p, index_col=0)
    adata = ad.AnnData(X=df.values.T.astype(np.float32))
    adata.obs_names = df.columns.tolist()
    adata.var_names = df.index.tolist()
    return adata


def extract_cell_type_labels(adata: "ad.AnnData") -> np.ndarray:
    """Extract ground-truth cell-type labels.

    The Baron GEO CSV encodes cell type in the ``assigned_cluster``
    column if present, otherwise we fall back to parsing from the
    observation names or trying common column names.
    """
    # Check common annotation columns
    for col in ["assigned_cluster", "cell_type", "celltype", "CellType", "label"]:
        if col in adata.obs.columns:
            return adata.obs[col].values

    # Baron GEO CSV: a separate annotation file is sometimes bundled.
    # If not available, raise an error — the user must supply labels.
    raise ValueError(
        "No cell-type labels found in adata.obs. "
        "Please ensure the dataset includes an 'assigned_cluster' or 'cell_type' column."
    )


def main():
    args = parse_args()
    out_dir = Path(args.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Download / load data ------------------------------------------------
    if args.local_h5ad is not None:
        print(f"  Loading from user-supplied h5ad: {args.local_h5ad}")
        adata = ad.read_h5ad(args.local_h5ad)
    else:
        local_raw = out_dir / "baron_raw.csv.gz"
        local_h5ad = out_dir / "baron_pancreas.h5ad"

        if local_h5ad.exists():
            print("  Loading from local h5ad ...")
            adata = ad.read_h5ad(local_h5ad)
        elif local_raw.exists():
            print("  Loading from local CSV ...")
            adata = load_baron_from_local(str(local_raw))
        else:
            adata = download_baron_pancreas()

    print(f"  Raw shape: {adata.shape[0]} cells × {adata.shape[1]} genes")

    # --- Cell-type labels (before filtering) ---------------------------------
    # For Baron GEO CSV: labels are in a separate annotation table
    # We need to handle the case where labels are not yet attached
    has_labels = False
    for col in ["assigned_cluster", "cell_type", "celltype", "CellType", "label"]:
        if col in adata.obs.columns:
            has_labels = True
            label_col = col
            break

    if not has_labels:
        # Try downloading the Baron annotation file
        print("  Labels not in adata.obs — downloading annotation table ...")
        try:
            import urllib.request
            import gzip
            import io

            ann_url = (
                "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE84133"
                "&format=file"
                "&file=GSE84133%5FGenerateTable%5F3%2Ecsv%2Egz"
            )
            req = urllib.request.Request(ann_url)
            with urllib.request.urlopen(req, timeout=120) as response:
                compressed = response.read()
            raw_bytes = gzip.decompress(compressed)
            ann_df = pd.read_csv(io.BytesIO(raw_bytes))
            # Annotation table has "assigned_cluster" column
            if "assigned_cluster" in ann_df.columns:
                # Match by cell barcode / index
                adata.obs["assigned_cluster"] = ann_df["assigned_cluster"].values
                label_col = "assigned_cluster"
                has_labels = True
                print(f"    Found {adata.obs[label_col].nunique()} cell types")
        except Exception as e:
            print(f"    Could not download annotations: {e}")

    if not has_labels:
        raise RuntimeError(
            "Cannot find cell-type labels. Please ensure the dataset "
            "has an 'assigned_cluster' or 'cell_type' column in obs."
        )

    # --- Quality control -----------------------------------------------------
    print("\n  Quality control ...")
    n_before = adata.shape[0]
    sc.pp.filter_cells(adata, min_genes=args.min_genes)
    sc.pp.filter_genes(adata, min_cells=args.min_cells)
    n_after = adata.shape[0]
    print(f"    Cells: {n_before} → {n_after}  |  Genes: {adata.shape[1]}")

    # --- Zero-mask -----------------------------------------------------------
    # Compute per-cell zero fraction on raw counts
    if hasattr(adata.X, "toarray"):
        x_dense = adata.X.toarray()
    else:
        x_dense = np.asarray(adata.X)
    gene_zero_frac = (x_dense == 0).mean(axis=1)
    zero_mask = gene_zero_frac > args.zero_frac_threshold
    print(f"    Zero-mask (gene-zero fraction > {args.zero_frac_threshold}): "
          f"{zero_mask.sum()} / {len(zero_mask)} cells ({zero_mask.mean():.1%})")

    # --- Normalisation -------------------------------------------------------
    print("  Normalising ...")
    # Store raw counts for reference
    adata.layers["counts"] = adata.X.copy()

    # Library-size normalisation + log1p (standard scanpy pipeline)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # --- Highly variable genes -----------------------------------------------
    print(f"  Selecting top {args.n_hvg} highly variable genes ...")
    sc.pp.highly_variable_genes(adata, n_top_genes=args.n_hvg, flavor="seurat_v3",
                                 layer="counts")
    adata = adata[:, adata.var.highly_variable].copy()
    print(f"    Shape after HVG selection: {adata.shape}")

    # --- Standardise features ------------------------------------------------
    # Z-score for clustering (standard in scRNA-seq clustering papers)
    sc.pp.scale(adata, max_value=10)

    # --- Build k-NN graph ----------------------------------------------------
    print(f"  Building {args.n_neighbors}-NN graph ...")
    sc.pp.pca(adata, n_comps=min(50, adata.shape[1] - 1))
    sc.pp.neighbors(adata, n_neighbors=args.n_neighbors, n_pcs=min(50, adata.shape[1] - 1))

    # Extract edge list from the connectivities graph
    conn = adata.obsp["connectivities"]
    if hasattr(conn, "tocoo"):
        coo = conn.tocoo()
    else:
        from scipy.sparse import coo_matrix
        coo = coo_matrix(conn)

    # Keep upper triangle only (undirected graph)
    mask = coo.row < coo.col
    edges_df = pd.DataFrame({
        "source": coo.row[mask],
        "target": coo.col[mask],
        "weight": coo.data[mask].astype(float),
    })
    print(f"    Edges: {len(edges_df):,}")

    # --- Prepare feature matrix for ZI-GMR-Lap -------------------------------
    if hasattr(adata.X, "toarray"):
        x_final = adata.X.toarray()
    else:
        x_final = np.asarray(adata.X)

    # Build feature CSV: each row is a cell, columns are HVGs
    feature_cols = [f"gene_{i}" for i in range(x_final.shape[1])]
    feat_df = pd.DataFrame(x_final, columns=feature_cols)
    feat_df["cell_id"] = np.arange(len(feat_df))
    feat_df["zero_mask"] = zero_mask.astype(int)

    # --- Labels CSV ----------------------------------------------------------
    labels = adata.obs[label_col].values
    labels_df = pd.DataFrame({
        "cell_id": np.arange(len(labels)),
        "cell_type": labels,
    })
    # Encode as integers for ARI/NMI computation
    unique_types = sorted(set(labels))
    type_to_int = {t: i for i, t in enumerate(unique_types)}
    labels_df["label_int"] = labels_df["cell_type"].map(type_to_int)

    # --- Save ----------------------------------------------------------------
    feat_path = out_dir / "baron_features.csv"
    edge_path = out_dir / "baron_graph_edges.csv"
    label_path = out_dir / "baron_labels.csv"

    feat_df.to_csv(feat_path, index=False)
    edges_df.to_csv(edge_path, index=False)
    labels_df.to_csv(label_path, index=False)

    print(f"\n  Saved:")
    print(f"    Features : {feat_path}  ({feat_df.shape[0]} cells × {x_final.shape[1]} genes)")
    print(f"    Edges    : {edge_path}  ({len(edges_df):,} edges)")
    print(f"    Labels   : {label_path}  ({len(unique_types)} cell types: {unique_types})")
    print(f"    Zero-mask rate: {zero_mask.mean():.1%}")
    print(f"\n  Dataset summary:")
    print(f"    Cells: {feat_df.shape[0]}")
    print(f"    HVGs:  {x_final.shape[1]}")
    print(f"    Cell types: {len(unique_types)}")
    for t in unique_types:
        count = (labels == t).sum()
        print(f"      {t}: {count} ({count/len(labels):.1%})")


if __name__ == "__main__":
    main()
