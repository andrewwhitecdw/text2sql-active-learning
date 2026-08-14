# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
GP regression and Algorithm 1 (Stratified Greedy Heteroscedastic MI) for the paper.

The paper proposes one method: Algorithm 1, which selects a batch of K
queries by greedily maximising the ratio of conditional variances under a
partition matroid constraint (one query per semantic cluster).

Score for candidate x at iteration j:

    δ_x = Var(Y_x | Y_S) / Var(Y_x | Y_{S̄})

where
    S   = already-selected subset (starts empty each round)
    S̄  = C \ (S ∪ {x}), the remaining unannotated pool

Both variances are computed under the posterior covariance Σ_CC
(GP posterior over the candidate pool C conditioned on existing labels D_n)
and heteroscedastic noise Λ = diag(σ²(x)):

    Numerator   = Σ_xx + σ²(x) − Σ_{xS}  (Σ_{SS}  + Λ_S )⁻¹ Σ_{Sx}
    Denominator = Σ_xx + σ²(x) − Σ_{xS̄} (Σ_{S̄S̄} + Λ_{S̄})⁻¹ Σ_{S̄x}

The denominator is computed efficiently via the Schur-complement identity:

    Var(Y_x | Y_{C'\{x}}) = 1 / [(Σ_{C'C'} + Λ_{C'})⁻¹]_{xx}

where C' = C \ S is the remaining pool at iteration j.  This requires only
one matrix inversion per iteration (not one per candidate).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

from .embedding_kernel import IsotropicSEKernel, MaternKernel, RFFKernel, log_marginal_likelihood


# ---------------------------------------------------------------------------
# GP state
# ---------------------------------------------------------------------------

@dataclass
class GPState:
    X_train: NDArray[np.float64]
    y_train: NDArray[np.float64]
    L: NDArray[np.float64]       # Cholesky of (K_nn + noise·I)
    alpha: NDArray[np.float64]   # (K + noise·I)⁻¹ (y − μ₀)
    log_marginal_lik: float


# ---------------------------------------------------------------------------
# GP regression
# ---------------------------------------------------------------------------

class GPActiveLearner:
    """
    Gaussian process regression for fitting SQL-correctness over embedding space.

    Provides:
      - fit / predict / posterior_variance  — standard GP inference
      - posterior_covariance_matrix         — Σ_CC needed by Algorithm 1
    """

    def __init__(
        self,
        kernel: IsotropicSEKernel | MaternKernel | RFFKernel | None = None,
        noise_var: float = 0.05,
        mean: float = 0.5,
        optimize_hyperparams: bool = True,
        jitter: float = 1e-6,
    ):
        self.kernel = kernel or MaternKernel(nu=0.5, length_scale=1.3, output_scale=1.0)
        self.noise_var = noise_var
        self.mean = mean
        self.optimize_hyperparams = optimize_hyperparams
        self.jitter = jitter
        self._state: GPState | None = None

    # ------------------------------------------------------------------ fit

    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64]) -> "GPActiveLearner":
        if self.optimize_hyperparams and isinstance(self.kernel, (IsotropicSEKernel, MaternKernel)):
            self._optimize_hyperparams(X, y)

        n = len(y)
        y_c = y - self.mean
        K = self.kernel(X) + (self.noise_var + self.jitter) * np.eye(n)

        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            K += 1e-4 * np.eye(n)
            L = np.linalg.cholesky(K)

        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_c))
        log_ml = log_marginal_likelihood(X, y_c, self.kernel, self.noise_var)
        self._state = GPState(X_train=X, y_train=y, L=L, alpha=alpha, log_marginal_lik=log_ml)
        return self

    def _optimize_hyperparams(self, X, y):
        def neg_log_ml(params):
            log_l, log_sf, log_noise = params
            self.kernel.length_scale = float(np.exp(log_l))
            self.kernel.output_scale = float(np.exp(log_sf))
            try:
                return -log_marginal_likelihood(X, y - self.mean, self.kernel, float(np.exp(log_noise)))
            except np.linalg.LinAlgError:
                return 1e10

        best_val, best_p = np.inf, [np.log(self.kernel.length_scale),
                                     np.log(self.kernel.output_scale),
                                     np.log(self.noise_var)]
        rng = np.random.default_rng(42)
        for _ in range(10):
            res = minimize(neg_log_ml, rng.uniform([-1, -1, -4], [2, 1, -1]),
                           method="L-BFGS-B", bounds=[(-3, 3), (-2, 2), (-6, 0)])
            if res.fun < best_val:
                best_val, best_p = res.fun, res.x.tolist()

        log_l, log_sf, log_noise = best_p
        self.kernel.length_scale = float(np.exp(log_l))
        self.kernel.output_scale = float(np.exp(log_sf))
        self.noise_var = float(np.exp(log_noise))

    # --------------------------------------------------------------- predict

    def predict(self, X_star: NDArray[np.float64], return_std: bool = True):
        assert self._state is not None, "Call fit() first"
        s = self._state
        k_star = self.kernel(X_star, s.X_train)
        mu = self.mean + k_star @ s.alpha

        if not return_std:
            return mu

        v = np.linalg.solve(s.L, k_star.T)
        var = np.maximum(self.kernel.diag(X_star) - np.sum(v**2, axis=0), 0.0)
        return mu, np.sqrt(var)

    def posterior_variance(self, X_star: NDArray[np.float64]) -> NDArray[np.float64]:
        _, std = self.predict(X_star)
        return std ** 2

    # ----------------------------------------- posterior covariance for Alg 1

    def posterior_covariance_matrix(self, X_pool: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Compute the GP posterior covariance matrix Σ_CC for the candidate pool.

        Σ_CC = K(C,C) − K(C,D) [K(D,D) + Λ_n]⁻¹ K(D,C)

        This is the "assumed base covariance matrix" that Algorithm 1 uses.

        Returns
        -------
        sigma_cc : (m, m) ndarray  — posterior covariance of pool given D_n
        """
        assert self._state is not None, "Call fit() first"
        s = self._state

        K_pp = self.kernel(X_pool)                    # (m, m)
        K_pd = self.kernel(X_pool, s.X_train)         # (m, n)
        V = np.linalg.solve(s.L, K_pd.T)             # (n, m)
        sigma_cc = K_pp - V.T @ V                     # (m, m)
        # Ensure PSD
        np.fill_diagonal(sigma_cc, np.maximum(np.diag(sigma_cc), 0.0))
        return sigma_cc


# ---------------------------------------------------------------------------
# Algorithm 1 — paper's proposed method
# ---------------------------------------------------------------------------

def algorithm1_matroid_mi(
    sigma_cc: NDArray[np.float64],
    pool_noise: NDArray[np.float64],
    cluster_labels: NDArray[np.int_],
    K: int,
    jitter: float = 1e-8,
) -> list[int]:
    """
    Algorithm 1: Stratified Greedy Algorithm for Heteroscedastic MI
    under Misspecification (Section 3 of the paper).

    Parameters
    ----------
    sigma_cc : (m, m)
        Posterior covariance matrix Σ_CC for the candidate pool C
        (already conditioned on existing labeled data D_n).
    pool_noise : (m,)
        Heteroscedastic noise σ²(x) for each pool point.
    cluster_labels : (m,) int
        Cluster assignment of each pool point (partition matroid).
        Values need not be contiguous; any integer labels are accepted.
        If the number of unique clusters is less than K, the constraint is
        relaxed after all clusters are exhausted (unconstrained greedy remainder).
    K : int
        Number of points to select.
    jitter : float
        Added to diagonal of M' for numerical stability.

    Returns
    -------
    selected : list[int]
        Indices (into pool) of the K selected points, one per cluster.
    """
    if np.ndim(pool_noise) != 1:
        raise ValueError("pool_noise must be a one-dimensional array")
    m = len(pool_noise)

    if np.ndim(sigma_cc) != 2 or sigma_cc.shape[0] != sigma_cc.shape[1]:
        raise ValueError("sigma_cc must be a square matrix")
    if sigma_cc.shape[0] != m:
        raise ValueError(
            f"sigma_cc shape {sigma_cc.shape} does not match pool size {m}"
        )
    if np.ndim(cluster_labels) != 1 or len(cluster_labels) != m:
        raise ValueError(
            "cluster_labels must be a one-dimensional array of length len(pool_noise)"
        )
    if K <= 0:
        raise ValueError("K must be a positive integer")

    # Build cluster -> pool indices map
    clusters: dict[int, list[int]] = {}
    for i, c in enumerate(cluster_labels):
        clusters.setdefault(int(c), []).append(i)

    selected: list[int] = []          # S (pool indices chosen so far)
    selected_set: set[int] = set()
    available_clusters: set[int] = set(clusters.keys())

    # Precompute full noise-augmented covariance M = Σ_CC + Λ_C (used for denominator)
    M_full = sigma_cc + np.diag(pool_noise)   # (m, m)

    for _ in range(K):
        # Valid candidates: one per remaining cluster.
        # If all clusters are exhausted (K > n_clusters), fall back to any
        # remaining pool point — unconstrained greedy continuation.
        if available_clusters:
            valid_cands = [i for cid in available_clusters for i in clusters[cid]]
        else:
            valid_cands = [i for i in range(m) if i not in selected_set]

        if not valid_cands:
            break

        # ----- Denominator (Schur complement, computed once per iteration) -----
        # C' = C \ S  (remaining pool after removing already-selected)
        remaining = [i for i in range(m) if i not in selected_set]

        M_prime = M_full[np.ix_(remaining, remaining)]
        M_prime += jitter * np.eye(len(remaining))

        try:
            L_prime = np.linalg.cholesky(M_prime)
            # diag of M_prime⁻¹: [M'^{-1}]_{ii} = ||L'^{-1}[:,i]||²
            L_prime_inv_cols = solve_triangular(L_prime, np.eye(len(remaining)), lower=True)
            diag_Mprime_inv = np.sum(L_prime_inv_cols ** 2, axis=0)   # (|C'|,)
        except np.linalg.LinAlgError:
            # Fallback: direct inverse
            try:
                diag_Mprime_inv = np.diag(np.linalg.inv(M_prime))
            except np.linalg.LinAlgError:
                diag_Mprime_inv = np.full(len(remaining), 1.0)

        # local index map: pool index → index in remaining
        local_idx = {pool_i: loc for loc, pool_i in enumerate(remaining)}

        # ----- Numerator (sequential Schur complement for S) -----
        # Build Cholesky of (Σ_SS + Λ_S) incrementally
        if len(selected) > 0:
            S_idx = np.array(selected)
            M_S = sigma_cc[np.ix_(S_idx, S_idx)] + np.diag(pool_noise[S_idx])
            M_S += jitter * np.eye(len(S_idx))
            try:
                cho_S = cho_factor(M_S, lower=True)
                cho_S_ok = True
            except np.linalg.LinAlgError:
                cho_S_ok = False
        else:
            cho_S_ok = False

        # ----- Score each valid candidate -----
        best_delta = -np.inf
        best_x = valid_cands[0]

        for x_idx in valid_cands:
            sigma_xx_noise = sigma_cc[x_idx, x_idx] + pool_noise[x_idx]

            # Numerator: Var(Y_x | Y_S)
            if cho_S_ok:
                sigma_xS = sigma_cc[x_idx, selected]          # (|S|,)
                rhs = cho_solve(cho_S, sigma_xS)
                numerator = sigma_xx_noise - float(sigma_xS @ rhs)
            else:
                numerator = sigma_xx_noise

            numerator = max(numerator, 1e-12)

            # Denominator: 1 / [M'^{-1}]_{local_x, local_x}
            loc = local_idx.get(x_idx, None)
            if loc is not None and diag_Mprime_inv[loc] > 0:
                denominator = 1.0 / diag_Mprime_inv[loc]
            else:
                denominator = sigma_xx_noise   # fallback

            denominator = max(denominator, 1e-12)

            delta = numerator / denominator

            if delta > best_delta:
                best_delta = delta
                best_x = x_idx

        # Add best_x to S
        selected.append(best_x)
        selected_set.add(best_x)

        # Remove the cluster of best_x from available
        for cid in list(available_clusters):
            if best_x in clusters[cid]:
                available_clusters.discard(cid)
                break

    return selected
