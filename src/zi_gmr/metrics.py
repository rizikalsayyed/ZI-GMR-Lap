"""Internal clustering evaluation metrics for ZI-GMR-Lap."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def safe_internal_metrics(x: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute Silhouette, DBI, and CH scores, returning NaN on degenerate partitions.

    A partition is degenerate when it contains fewer than 2 clusters or
    when each cluster is a singleton.
    """
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(labels):
        return {"silhouette": float("nan"), "dbi": float("nan"), "ch": float("nan")}
    return {
        "silhouette": float(silhouette_score(x, labels)),
        "dbi": float(davies_bouldin_score(x, labels)),
        "ch": float(calinski_harabasz_score(x, labels)),
    }


def modularity_from_adjacency(labels: np.ndarray, adjacency) -> float:
    """Compute Newman modularity Q from a sparse adjacency matrix and labels."""
    import networkx as nx

    if adjacency.shape[0] != len(labels):
        raise ValueError("adjacency and labels size mismatch")
    g = nx.from_scipy_sparse_array(adjacency)
    communities = []
    for c in np.unique(labels):
        communities.append(set(np.where(labels == c)[0].tolist()))
    if g.number_of_edges() == 0:
        return float("nan")
    return float(nx.algorithms.community.modularity(g, communities))
