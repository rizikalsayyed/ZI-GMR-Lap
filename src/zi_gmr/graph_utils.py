"""Graph construction and Laplacian utilities for ZI-GMR-Lap."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import csr_matrix


def build_adjacency_from_edge_list(
    edges: pd.DataFrame, n_nodes: int | None = None
) -> csr_matrix:
    """Build a symmetric adjacency matrix from an edge list DataFrame.

    Parameters
    ----------
    edges : pd.DataFrame
        Must contain ``source`` and ``target`` columns (integer node indices).
        An optional ``weight`` column provides edge weights (default 1.0).
    n_nodes : int, optional
        Matrix dimension.  Inferred from the data if not given.

    Returns
    -------
    csr_matrix
        Symmetric adjacency matrix with zero diagonal.
    """
    required = {"source", "target"}
    if not required.issubset(edges.columns):
        raise ValueError("edges must contain 'source' and 'target' columns")

    weights = (
        edges["weight"].to_numpy(dtype=float)
        if "weight" in edges.columns
        else np.ones(len(edges), dtype=float)
    )
    src = edges["source"].to_numpy(dtype=int)
    dst = edges["target"].to_numpy(dtype=int)

    if n_nodes is None:
        n_nodes = int(max(src.max(initial=0), dst.max(initial=0)) + 1)

    a = sparse.coo_matrix((weights, (src, dst)), shape=(n_nodes, n_nodes)).tocsr()
    a = a + a.T  # symmetrise
    a.setdiag(0.0)
    a.eliminate_zeros()
    return a


def lift_entity_edges_to_rows(
    df: pd.DataFrame,
    entity_col: str,
    time_col: str | None,
    edges: pd.DataFrame,
    src_col: str,
    dst_col: str,
    weight_col: str = "weight",
    max_pairs_per_edge: int = 60,
) -> pd.DataFrame:
    """Lift entity-level edges to row-level edges (time-aligned).

    Given edges between entities (users, cells, etc.), produce edges between
    DataFrame row indices.  When *time_col* is provided, only rows that share
    the same timestamp are paired; otherwise, a sampled pairing is used.

    Returns a DataFrame with columns ``source``, ``target``, ``weight``
    suitable for :func:`build_adjacency_from_edge_list`.
    """
    out_src: list[int] = []
    out_dst: list[int] = []
    out_w: list[float] = []

    if time_col is not None and time_col in df.columns:
        df2 = (
            df[[entity_col, time_col]]
            .reset_index()
            .rename(columns={"index": "row_id"})
            .sort_values([entity_col, time_col, "row_id"])
        )
        grouped: dict = {}
        for (entity, timestamp), g in df2.groupby([entity_col, time_col], sort=False):
            grouped.setdefault(entity, {})[timestamp] = g["row_id"].to_numpy(dtype=int)

        for _, r in edges.iterrows():
            u = r[src_col]
            v = r[dst_col]
            by_time_u = grouped.get(u)
            by_time_v = grouped.get(v)
            if not by_time_u or not by_time_v:
                continue
            common_times = sorted(set(by_time_u).intersection(by_time_v))
            if not common_times:
                continue
            if len(common_times) > max_pairs_per_edge:
                keep = np.linspace(0, len(common_times) - 1, max_pairs_per_edge).astype(int)
                common_times = [common_times[i] for i in np.unique(keep)]
            w = float(r[weight_col]) if weight_col in edges.columns else 1.0
            emitted = 0
            for timestamp in common_times:
                for ra in by_time_u[timestamp]:
                    for rb in by_time_v[timestamp]:
                        if emitted >= max_pairs_per_edge:
                            break
                        ra_int, rb_int = int(ra), int(rb)
                        if ra_int == rb_int:
                            continue
                        out_src.extend([ra_int, rb_int])
                        out_dst.extend([rb_int, ra_int])
                        out_w.extend([w, w])
                        emitted += 1
                    if emitted >= max_pairs_per_edge:
                        break
                if emitted >= max_pairs_per_edge:
                    break
        return pd.DataFrame({"source": out_src, "target": out_dst, "weight": out_w})

    # No time column: sampled pairing
    grouped_notimed: dict = {}
    for entity, idx in df.groupby(entity_col).indices.items():
        grouped_notimed[entity] = np.array(sorted(idx), dtype=int)

    for _, r in edges.iterrows():
        u = r[src_col]
        v = r[dst_col]
        rows_u = grouped_notimed.get(u)
        rows_v = grouped_notimed.get(v)
        if rows_u is None or rows_v is None or len(rows_u) == 0 or len(rows_v) == 0:
            continue
        w = float(r[weight_col]) if weight_col in edges.columns else 1.0
        m = min(len(rows_u), len(rows_v), max_pairs_per_edge)
        if m <= 0:
            continue
        iu = np.linspace(0, len(rows_u) - 1, m).astype(int)
        iv = np.linspace(0, len(rows_v) - 1, m).astype(int)
        for a, b in zip(iu, iv):
            ra_int, rb_int = int(rows_u[a]), int(rows_v[b])
            if ra_int == rb_int:
                continue
            out_src.extend([ra_int, rb_int])
            out_dst.extend([rb_int, ra_int])
            out_w.extend([w, w])

    return pd.DataFrame({"source": out_src, "target": out_dst, "weight": out_w})


def laplacian_from_adjacency(
    a: csr_matrix, normalized: bool = False
) -> csr_matrix:
    """Compute the graph Laplacian L = D - A.

    Parameters
    ----------
    a : csr_matrix
        Symmetric adjacency matrix.
    normalized : bool
        If True, return the symmetric normalised Laplacian
        D^{-1/2} L D^{-1/2}.

    Returns
    -------
    csr_matrix
    """
    degrees = np.asarray(a.sum(axis=1)).ravel()
    d = sparse.diags(degrees)
    lap = d - a

    if not normalized:
        return lap.tocsr()

    inv_sqrt = np.zeros_like(degrees, dtype=float)
    mask = degrees > 0
    inv_sqrt[mask] = 1.0 / np.sqrt(degrees[mask])
    d_inv_sqrt = sparse.diags(inv_sqrt)
    return (d_inv_sqrt @ lap @ d_inv_sqrt).tocsr()


def simplex_projection_rowwise(r: np.ndarray) -> np.ndarray:
    """Project each row of *r* onto the probability simplex.

    Uses the algorithm of Duchi et al. (2008).
    """
    out = np.empty_like(r)
    for i in range(r.shape[0]):
        v = r[i]
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - 1
        ind = np.arange(1, len(v) + 1)
        cond = u - cssv / ind > 0
        if not np.any(cond):
            theta = 0.0
        else:
            rho = ind[cond][-1]
            theta = cssv[cond][-1] / rho
        out[i] = np.maximum(v - theta, 0.0)
        s = out[i].sum()
        if s <= 0:
            out[i] = np.full_like(v, 1.0 / len(v))
        else:
            out[i] /= s
    return out
