"""ZI-GMR-Lap: Zero-Inflated Gaussian Mixture with Graph-Laplacian Regularization.

This module implements the full ZI-GMR-Lap model as described in the manuscript,
including:
  * Hurdle gate (deterministic zero-inflation via a binary zero-mask)
  * Gaussian mixture components with optional covariance shrinkage
  * Graph-Laplacian smoothing of responsibilities restricted to hurdle-admissible
    support (zero rows stay fixed at the structural-zero component)
  * Log-space responsibility evaluation for numerical stability
  * EM with multiple restarts
  * Out-of-sample responsibility refinement via predict_reference (Algorithm 3)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.cluster import KMeans

from .graph_utils import simplex_projection_rowwise
from .metrics import safe_internal_metrics


@dataclass
class FitHistory:
    """Training history container."""

    train_objective: list[float]
    val_scores: list[dict[str, float]]


class ZIGMRLap:
    """ZI-GMR-Lap clustering model.

    Uses a dedicated structural-zero component and K Gaussian components for
    non-zero samples.  Responsibilities are smoothed via the graph system
    (I + 2λL) R = Q  on nonzero rows only, then row-wise simplex projection
    ensures valid probability distributions.

    Parameters
    ----------
    n_components : int
        Number of Gaussian mixture components (K).
    lambda_reg : float
        Graph-Laplacian regularisation strength.
    covariance_type : str
        ``"diag"``, ``"full"``, or ``"full_shrunk"`` (full with ridge shrinkage).
    shrinkage_alpha : float
        Shrinkage coefficient when ``covariance_type="full_shrunk"``.
        Applied as ``C_k ← (1 - α) C_k + α diag(diag(C_k))``.
    reg_covar : float
        Regularisation added to the diagonal of every covariance matrix.
    max_em_iters : int
        Maximum number of EM iterations.
    em_tol : float
        Convergence tolerance on the training objective.
    cg_tol : float
        Tolerance for the conjugate-gradient linear solver.
    cg_max_iters : int
        Maximum CG iterations per column.
    early_stopping_patience : int
        Stop if validation silhouette does not improve for this many steps.
    n_restarts : int
        Number of random EM restarts; the restart with the lowest final
        training objective is kept.
    random_state : int
        Base random seed.
    """

    def __init__(
        self,
        n_components: int,
        lambda_reg: float = 0.1,
        covariance_type: str = "diag",
        shrinkage_alpha: float = 0.0,
        reg_covar: float = 1e-6,
        max_em_iters: int = 50,
        em_tol: float = 1e-4,
        cg_tol: float = 1e-6,
        cg_max_iters: int = 500,
        early_stopping_patience: int = 5,
        n_restarts: int = 1,
        random_state: int = 42,
    ) -> None:
        if n_components < 2:
            raise ValueError("n_components must be >= 2")

        # Handle "full_shrunk" as "full" + shrinkage
        self._effective_cov_type = covariance_type
        if covariance_type == "full_shrunk":
            self._effective_cov_type = "full"
            if shrinkage_alpha <= 0.0:
                shrinkage_alpha = 0.3  # manuscript default

        self.n_components = n_components
        self.lambda_reg = float(lambda_reg)
        self.covariance_type = covariance_type
        self.shrinkage_alpha = float(shrinkage_alpha)
        self.reg_covar = float(reg_covar)
        self.max_em_iters = int(max_em_iters)
        self.em_tol = float(em_tol)
        self.cg_tol = float(cg_tol)
        self.cg_max_iters = int(cg_max_iters)
        self.early_stopping_patience = int(early_stopping_patience)
        self.n_restarts = max(1, int(n_restarts))
        self.random_state = int(random_state)

        # Fitted parameters
        self.pi0_: float | None = None
        self.pi_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.covariances_: np.ndarray | None = None
        self.history_: FitHistory | None = None
        self.best_val_score_: float | None = None

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _initialize(self, x: np.ndarray, zero_mask: np.ndarray) -> None:
        rng = np.random.default_rng(self.random_state)
        n, d = x.shape
        nonzero_idx = np.where(~zero_mask)[0]
        if len(nonzero_idx) < self.n_components:
            raise ValueError(
                "Not enough non-zero samples to initialise mixture components"
            )

        self.pi0_ = float(zero_mask.mean())
        self.pi_ = np.full(
            self.n_components, (1.0 - self.pi0_) / self.n_components, dtype=float
        )

        x_nz = x[nonzero_idx]
        km = KMeans(
            n_clusters=self.n_components, n_init=10, random_state=self.random_state
        )
        labels = km.fit_predict(x_nz)
        self.means_ = km.cluster_centers_.astype(float)
        self.covariances_ = np.zeros((self.n_components, d, d), dtype=float)
        for k in range(self.n_components):
            group = x_nz[labels == k]
            if len(group) <= 1:
                base = np.eye(d) * (1.0 + self.reg_covar)
            else:
                cov = np.cov(group, rowvar=False)
                if cov.ndim == 0:
                    cov = np.array([[float(cov)]])
                if d == 1:
                    cov = np.array([[float(cov)]])
                if self._effective_cov_type == "diag":
                    cov = np.diag(np.diag(np.atleast_2d(cov)))
                base = np.atleast_2d(cov)
            base = base + np.eye(d) * self.reg_covar
            self.covariances_[k] = base

    # ------------------------------------------------------------------
    # Gaussian densities — log-space for numerical stability
    # ------------------------------------------------------------------

    def _gaussian_logpdf(
        self, x: np.ndarray, mean: np.ndarray, cov: np.ndarray
    ) -> np.ndarray:
        """Log-pdf of a multivariate Gaussian, with jitter fallback."""
        try:
            return np.asarray(
                multivariate_normal.logpdf(x, mean=mean, cov=cov, allow_singular=False),
                dtype=float,
            )
        except Exception:
            jitter = max(float(self.reg_covar), 1e-5)
            cov2 = np.asarray(cov, dtype=float) + np.eye(cov.shape[0]) * jitter
            return np.asarray(
                multivariate_normal.logpdf(x, mean=mean, cov=cov2, allow_singular=True),
                dtype=float,
            )

    # ------------------------------------------------------------------
    # E-step — local posteriors (support-preserving)
    # ------------------------------------------------------------------

    def _local_posteriors(self, x: np.ndarray, zero_mask: np.ndarray) -> np.ndarray:
        """Compute unnormalised local posteriors Q.

        Zero-mask rows get Q[i,0] = 1 and Q[i,1:] = 0.
        Nonzero rows get Q[i,0] = 0 and Q[i,k] = pi_k * N(x_i; mu_k, Sigma_k)
        normalised via log-sum-exp for stability.
        """
        assert self.pi0_ is not None and self.pi_ is not None
        assert self.means_ is not None and self.covariances_ is not None

        zero_mask = np.asarray(zero_mask, dtype=bool)
        q = np.zeros((x.shape[0], self.n_components + 1), dtype=float)
        q[zero_mask, 0] = 1.0

        nz = ~zero_mask
        if np.any(nz):
            x_nz = x[nz]
            logp = np.empty((int(np.sum(nz)), self.n_components), dtype=float)
            for k in range(self.n_components):
                logp[:, k] = (
                    np.log(max(float(self.pi_[k]), 1e-300))
                    + self._gaussian_logpdf(x_nz, self.means_[k], self.covariances_[k])
                )
            denom = logsumexp(logp, axis=1, keepdims=True)
            probs = np.exp(logp - denom)
            bad = ~np.isfinite(probs).all(axis=1)
            if np.any(bad):
                probs[bad] = 1.0 / self.n_components
            q[nz, 1:] = probs

        return q

    def _local_log_evidence(self, x: np.ndarray, zero_mask: np.ndarray) -> np.ndarray:
        """Log marginal evidence per row (used in the objective)."""
        assert self.pi0_ is not None and self.pi_ is not None
        assert self.means_ is not None and self.covariances_ is not None

        zero_mask = np.asarray(zero_mask, dtype=bool)
        out = np.empty(x.shape[0], dtype=float)
        out[zero_mask] = np.log(max(float(self.pi0_), 1e-300))

        nz = ~zero_mask
        if np.any(nz):
            x_nz = x[nz]
            logp = np.empty((int(np.sum(nz)), self.n_components), dtype=float)
            for k in range(self.n_components):
                logp[:, k] = (
                    np.log(max(float(self.pi_[k]), 1e-300))
                    + self._gaussian_logpdf(x_nz, self.means_[k], self.covariances_[k])
                )
            out[nz] = logsumexp(logp, axis=1)

        return np.nan_to_num(out, nan=-690.0, neginf=-690.0, posinf=690.0)

    # ------------------------------------------------------------------
    # Graph smoothing — support-preserving
    # ------------------------------------------------------------------

    def _smooth_responsibilities(
        self, q: np.ndarray, laplacian: sparse.spmatrix | None
    ) -> np.ndarray:
        """Graph-Laplacian smoothing restricted to nonzero (hurdle-admissible) rows.

        Zero-mask rows stay fixed at the structural-zero component.
        Nonzero rows' mixture responsibilities are smoothed by solving
        (I + 2λ L_nz) R_nz = Q_nz  for each mixture column, then row-wise
        simplex projected.
        """
        zero_rows = np.asarray(q[:, 0] > 0.5, dtype=bool)
        nonzero_rows = ~zero_rows

        r = np.zeros_like(q)
        if np.any(zero_rows):
            r[zero_rows, 0] = 1.0

        if np.any(nonzero_rows):
            q_mix = q[nonzero_rows, 1:]

            if laplacian is None or self.lambda_reg <= 0:
                mix = q_mix.copy()
            else:
                lap_nz = laplacian.tocsr()[nonzero_rows][:, nonzero_rows]
                a = (
                    sparse.eye(lap_nz.shape[0], format="csr")
                    + (2.0 * self.lambda_reg) * lap_nz
                )
                mix = np.zeros_like(q_mix)
                for c in range(q_mix.shape[1]):
                    sol, info = cg(
                        a,
                        q_mix[:, c],
                        rtol=self.cg_tol,
                        atol=0.0,
                        maxiter=self.cg_max_iters,
                    )
                    mix[:, c] = q_mix[:, c] if info != 0 else sol

            r[nonzero_rows, 1:] = simplex_projection_rowwise(mix)

        return r

    # ------------------------------------------------------------------
    # M-step — with optional covariance shrinkage
    # ------------------------------------------------------------------

    def _m_step(self, x: np.ndarray, r: np.ndarray) -> None:
        n, d = x.shape
        zero_resp = r[:, 0]
        comp_resp = r[:, 1:]
        nk = np.clip(comp_resp.sum(axis=0), 1e-12, None)
        n0 = float(np.clip(zero_resp.sum(), 1e-12, None))
        total = n0 + nk.sum()

        self.pi0_ = n0 / total
        self.pi_ = nk / total
        self.means_ = (comp_resp.T @ x) / nk[:, None]

        covs = np.zeros((self.n_components, d, d), dtype=float)
        for k in range(self.n_components):
            diff = x - self.means_[k]
            weighted = diff * comp_resp[:, [k]]
            cov = (weighted.T @ diff) / nk[k]
            if self._effective_cov_type == "diag":
                cov = np.diag(np.diag(cov))
            cov += np.eye(d) * self.reg_covar
            covs[k] = cov

        # Apply shrinkage for full_shrunk covariance type
        if self.shrinkage_alpha > 0.0 and self._effective_cov_type == "full":
            a = self.shrinkage_alpha
            for k in range(covs.shape[0]):
                covs[k] = (1.0 - a) * covs[k] + a * np.diag(np.diag(covs[k]))

        self.covariances_ = covs

    # ------------------------------------------------------------------
    # Training objective
    # ------------------------------------------------------------------

    def _objective(
        self,
        x: np.ndarray,
        zero_mask: np.ndarray,
        r: np.ndarray,
        laplacian: sparse.spmatrix | None,
    ) -> float:
        data_term = -float(np.sum(self._local_log_evidence(x, zero_mask)))
        smooth_term = 0.0
        if laplacian is not None and self.lambda_reg > 0:
            smooth_term = float(self.lambda_reg * np.trace(r.T @ (laplacian @ r)))
        return data_term + smooth_term

    # ------------------------------------------------------------------
    # Single EM run
    # ------------------------------------------------------------------

    def _fit_single(
        self,
        x_train: np.ndarray,
        zero_mask_train: np.ndarray,
        laplacian_train: sparse.spmatrix | None = None,
        x_val: np.ndarray | None = None,
        zero_mask_val: np.ndarray | None = None,
        laplacian_val: sparse.spmatrix | None = None,
    ) -> "ZIGMRLap":
        self._initialize(x_train, zero_mask_train)
        history = FitHistory(train_objective=[], val_scores=[])
        best_state: dict[str, Any] | None = None
        best_val = -np.inf
        patience_left = self.early_stopping_patience
        prev_obj: float | None = None

        for _ in range(self.max_em_iters):
            q = self._local_posteriors(x_train, zero_mask_train)
            r = self._smooth_responsibilities(q, laplacian_train)
            self._m_step(x_train, r)
            obj = self._objective(x_train, zero_mask_train, r, laplacian_train)
            history.train_objective.append(obj)

            val_metrics = {
                "silhouette": float("nan"),
                "dbi": float("nan"),
                "ch": float("nan"),
            }
            if x_val is not None and zero_mask_val is not None:
                val_labels = self.predict(x_val, zero_mask_val, laplacian_val)
                val_metrics = safe_internal_metrics(x_val, val_labels)
                score = val_metrics.get("silhouette", float("nan"))
                if np.isfinite(score) and score > best_val:
                    best_val = score
                    best_state = self._state_dict()
                    patience_left = self.early_stopping_patience
                else:
                    patience_left -= 1
            history.val_scores.append(val_metrics)

            if prev_obj is not None and abs(prev_obj - obj) < self.em_tol:
                break
            if x_val is not None and patience_left <= 0:
                break
            prev_obj = obj

        if best_state is not None:
            self._load_state_dict(best_state)
            self.best_val_score_ = best_val
        self.history_ = history
        return self

    # ------------------------------------------------------------------
    # Fit with restarts
    # ------------------------------------------------------------------

    def fit(
        self,
        x_train: np.ndarray,
        zero_mask_train: np.ndarray,
        laplacian_train: sparse.spmatrix | None = None,
        x_val: np.ndarray | None = None,
        zero_mask_val: np.ndarray | None = None,
        laplacian_val: sparse.spmatrix | None = None,
    ) -> "ZIGMRLap":
        """Fit ZI-GMR-Lap with EM, keeping the restart with lowest final objective."""
        if self.n_restarts <= 1:
            return self._fit_single(
                x_train, zero_mask_train, laplacian_train,
                x_val, zero_mask_val, laplacian_val,
            )

        base_seed = self.random_state
        best_obj, best_state, best_hist = np.inf, None, None

        for j in range(self.n_restarts):
            self.random_state = base_seed + 7919 * j
            try:
                self._fit_single(
                    x_train, zero_mask_train, laplacian_train,
                    x_val, zero_mask_val, laplacian_val,
                )
            except Exception:
                continue
            hist = self.history_
            obj = (
                hist.train_objective[-1]
                if hist is not None and hist.train_objective
                else np.inf
            )
            if np.isfinite(obj) and obj < best_obj:
                best_obj, best_state, best_hist = obj, self._state_dict(), hist

        self.random_state = base_seed
        if best_state is None:
            raise RuntimeError("All EM restarts failed")
        self._load_state_dict(best_state)
        self.random_state = base_seed
        self.history_ = best_hist
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_proba(
        self,
        x: np.ndarray,
        zero_mask: np.ndarray,
        laplacian: sparse.spmatrix | None = None,
    ) -> np.ndarray:
        """Return smoothed responsibilities R (n × K+1)."""
        q = self._local_posteriors(x, zero_mask)
        return self._smooth_responsibilities(q, laplacian)

    def predict(
        self,
        x: np.ndarray,
        zero_mask: np.ndarray,
        laplacian: sparse.spmatrix | None = None,
    ) -> np.ndarray:
        """Return hard cluster assignments."""
        r = self.predict_proba(x, zero_mask, laplacian)
        return np.argmax(r, axis=1)

    def predict_reference(
        self,
        x_ref: np.ndarray,
        zmask_ref: np.ndarray,
        lap_ref: sparse.spmatrix | None,
        x_new: np.ndarray,
        zmask_new: np.ndarray,
        adj_cross: sparse.spmatrix,
    ) -> np.ndarray:
        """Out-of-sample responsibility refinement (Algorithm 3).

        Propagates from the already-fitted reference responsibilities across
        cross-partition edges::

            r_tilde = (q + 2λ Σ_j w_vj r_ref_j) / (1 + 2λ d_v)

        Parameters
        ----------
        x_ref, zmask_ref, lap_ref
            Reference partition (e.g. train or train+val).
        x_new, zmask_new
            New partition to assign (e.g. test).
        adj_cross
            Adjacency block connecting new rows (rows) to reference rows
            (columns).  Shape: (n_new, n_ref).

        Returns
        -------
        np.ndarray
            Responsibility matrix for the new partition (n_new × K+1).
        """
        r_ref = self.predict_proba(x_ref, zmask_ref, lap_ref)
        q_new = self._local_posteriors(x_new, zmask_new)
        r_new = np.zeros_like(q_new)

        zero_rows = np.asarray(zmask_new, dtype=bool)
        nonzero_rows = ~zero_rows

        if np.any(zero_rows):
            r_new[zero_rows, 0] = 1.0

        if np.any(nonzero_rows):
            idx_nz = np.where(nonzero_rows)[0]
            adj_nz = adj_cross[idx_nz].tocsr()
            lam = self.lambda_reg

            d_v = np.asarray(adj_nz.sum(axis=1)).ravel()
            weighted_ref = adj_nz @ r_ref[:, 1:]
            q_block = q_new[idx_nz, 1:]

            denom = (1.0 + 2.0 * lam * d_v)[:, None]
            numer = q_block + 2.0 * lam * weighted_ref
            r_tilde = numer / denom

            r_new[idx_nz, 1:] = simplex_projection_rowwise(r_tilde)

        return r_new

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def _state_dict(self) -> dict[str, Any]:
        return {
            "n_components": self.n_components,
            "lambda_reg": self.lambda_reg,
            "covariance_type": self.covariance_type,
            "shrinkage_alpha": self.shrinkage_alpha,
            "reg_covar": self.reg_covar,
            "max_em_iters": self.max_em_iters,
            "em_tol": self.em_tol,
            "cg_tol": self.cg_tol,
            "cg_max_iters": self.cg_max_iters,
            "early_stopping_patience": self.early_stopping_patience,
            "n_restarts": self.n_restarts,
            "random_state": self.random_state,
            "pi0_": self.pi0_,
            "pi_": self.pi_,
            "means_": self.means_,
            "covariances_": self.covariances_,
            "best_val_score_": self.best_val_score_,
        }

    def _load_state_dict(self, state: dict[str, Any]) -> None:
        for key, value in state.items():
            setattr(self, key, value)
        # Recompute effective cov type
        if self.covariance_type == "full_shrunk":
            self._effective_cov_type = "full"
        else:
            self._effective_cov_type = self.covariance_type

    def save(self, path: str) -> None:
        """Persist the model to disk."""
        joblib.dump(self._state_dict(), path)

    @classmethod
    def load(cls, path: str) -> "ZIGMRLap":
        """Load a persisted model."""
        state = joblib.load(path)
        obj = cls(
            n_components=state["n_components"],
            lambda_reg=state["lambda_reg"],
            covariance_type=state["covariance_type"],
            shrinkage_alpha=state.get("shrinkage_alpha", 0.0),
            reg_covar=state["reg_covar"],
            max_em_iters=state["max_em_iters"],
            em_tol=state["em_tol"],
            cg_tol=state["cg_tol"],
            cg_max_iters=state["cg_max_iters"],
            early_stopping_patience=state["early_stopping_patience"],
            n_restarts=state.get("n_restarts", 1),
            random_state=state["random_state"],
        )
        obj._load_state_dict(state)
        return obj
