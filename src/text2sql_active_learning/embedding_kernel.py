# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Kernel functions for GP regression over pre-trained embedding spaces.

The key idea: a pre-trained embedding map phi: Q -> R^d defines a kernel
K(q, q') = K_base(phi(q), phi(q')) on the question space. The GP prior
f ~ GP(0, K) places mass on functions smooth w.r.t. embedding distance,
which is exactly the implicit assumption of the existing L2-distance
threshold retrieval heuristic.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Base kernel implementations (operate on embedding vectors, not raw questions)
# ---------------------------------------------------------------------------

class IsotropicSEKernel:
    """
    Squared-exponential (RBF) kernel with a single length scale.

    K(x, x') = sigma_f^2 * exp(-||x - x'||^2 / (2 * l^2))

    This is the continuous relaxation of the existing hard threshold rule:
      use example i  <=>  ||phi(q) - phi(q_i)||_2 <= tau
    A single length scale l ~ tau / sqrt(2) plays the same role.

    Parameters
    ----------
    length_scale : float
        Controls how quickly correlation decays with distance.
        Corresponds to ~tau/sqrt(2) where tau is the Milvus threshold.
    output_scale : float
        Marginal prior variance (sigma_f^2).
    """

    def __init__(self, length_scale: float = 1.0, output_scale: float = 1.0):
        if length_scale <= 0:
            raise ValueError("length_scale must be positive")
        if output_scale <= 0:
            raise ValueError("output_scale must be positive")
        self.length_scale = length_scale
        self.output_scale = output_scale

    def __call__(
        self,
        X: NDArray[np.float64],
        X2: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        if X2 is None:
            X2 = X
        sq_dists = (
            np.sum(X**2, axis=1, keepdims=True)
            + np.sum(X2**2, axis=1)
            - 2.0 * X @ X2.T
        )
        sq_dists = np.maximum(sq_dists, 0.0)
        return self.output_scale * np.exp(-sq_dists / (2.0 * self.length_scale**2))

    def diag(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.full(len(X), self.output_scale)


class MaternKernel:
    """
    Matern kernel with smoothness nu in {0.5, 1.5, 2.5}.
    """

    def __init__(
        self,
        length_scale: float = 1.0,
        output_scale: float = 1.0,
        nu: float = 1.5,
    ):
        if length_scale <= 0:
            raise ValueError("length_scale must be positive")
        if output_scale <= 0:
            raise ValueError("output_scale must be positive")
        if nu not in (0.5, 1.5, 2.5):
            raise ValueError("nu must be 0.5, 1.5, or 2.5")
        self.length_scale = length_scale
        self.output_scale = output_scale
        self.nu = nu

    def __call__(
        self,
        X: NDArray[np.float64],
        X2: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        if X2 is None:
            X2 = X
        sq_dists = (
            np.sum(X**2, axis=1, keepdims=True)
            + np.sum(X2**2, axis=1)
            - 2.0 * X @ X2.T
        )
        r = np.sqrt(np.maximum(sq_dists, 0.0)) / self.length_scale

        if self.nu == 0.5:
            K = self.output_scale * np.exp(-r)
        elif self.nu == 1.5:
            K = self.output_scale * (1.0 + np.sqrt(3.0) * r) * np.exp(-np.sqrt(3.0) * r)
        else:  # nu == 2.5
            K = self.output_scale * (1.0 + np.sqrt(5.0) * r + 5.0 / 3.0 * r**2) * np.exp(-np.sqrt(5.0) * r)
        return K

    def diag(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.full(len(X), self.output_scale)


# ---------------------------------------------------------------------------
# Random Fourier Feature (RFF) approximation for scalability
# ---------------------------------------------------------------------------

class RFFKernel:
    """
    Random Fourier Feature approximation to the isotropic SE kernel.

    For d = 2048 and n >= 100, exact GP costs O(n^3). RFF reduces this to
    O(n * R^2) where R << n (typically R=500 gives <1% approximation error).

    The approximation: K(x, x') ≈ z(x)^T z(x') where
        z(x) = sqrt(2/R) * cos(Omega^T x + b)
        Omega ~ N(0, I / l^2)     (spectral density of SE kernel)
        b     ~ Uniform[0, 2*pi]
    """

    def __init__(
        self,
        n_components: int = 500,
        length_scale: float = 1.0,
        output_scale: float = 1.0,
        random_state: int = 42,
    ):
        if not isinstance(n_components, int) or n_components <= 0:
            raise ValueError("n_components must be a positive integer")
        if length_scale <= 0:
            raise ValueError("length_scale must be positive")
        if output_scale <= 0:
            raise ValueError("output_scale must be positive")
        self.n_components = n_components
        self.length_scale = length_scale
        self.output_scale = output_scale
        self.rng = np.random.default_rng(random_state)
        self._omega: NDArray[np.float64] | None = None
        self._b: NDArray[np.float64] | None = None

    def fit(self, d: int) -> "RFFKernel":
        self._omega = self.rng.standard_normal((d, self.n_components)) / self.length_scale
        self._b = self.rng.uniform(0, 2 * np.pi, self.n_components)
        return self

    def transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._omega is None:
            self.fit(X.shape[1])
        projection = X @ self._omega + self._b
        return np.sqrt(2.0 * self.output_scale / self.n_components) * np.cos(projection)

    def __call__(
        self,
        X: NDArray[np.float64],
        X2: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        Z = self.transform(X)
        if X2 is None:
            return Z @ Z.T
        Z2 = self.transform(X2)
        return Z @ Z2.T

    def diag(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        Z = self.transform(X)
        return np.sum(Z**2, axis=1)


# ---------------------------------------------------------------------------
# Marginal likelihood for kernel hyperparameter selection
# ---------------------------------------------------------------------------

def log_marginal_likelihood(
    X: NDArray[np.float64],
    y: NDArray[np.float64],
    kernel: IsotropicSEKernel,
    noise_var: float,
) -> float:
    """
    Compute log p(y | X, theta) = -0.5 y^T K_inv y - 0.5 log|K| - n/2 log(2pi).
    Used for Type-II maximum likelihood hyperparameter selection.
    """
    n = len(y)
    K = kernel(X) + noise_var * np.eye(n)
    L = np.linalg.cholesky(K + 1e-8 * np.eye(n))
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    log_lik = (
        -0.5 * y @ alpha
        - np.sum(np.log(np.diag(L)))
        - 0.5 * n * np.log(2 * np.pi)
    )
    return float(log_lik)
