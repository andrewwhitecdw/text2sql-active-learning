# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Smoke tests — verify that the package imports and core kernel math is sane."""
import numpy as np

from text2sql_active_learning.embedding_kernel import (
    IsotropicSEKernel,
    MaternKernel,
    RFFKernel,
    log_marginal_likelihood,
)


def test_import_package():
    import text2sql_active_learning
    assert text2sql_active_learning.__version__


def test_se_kernel_psd_and_diag():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((10, 4))
    K = IsotropicSEKernel(length_scale=1.5, output_scale=2.0)
    M = K(X)
    assert M.shape == (10, 10)
    assert np.allclose(M, M.T)
    assert np.allclose(np.diag(M), K.diag(X))
    eigs = np.linalg.eigvalsh(M + 1e-9 * np.eye(10))
    assert eigs.min() >= -1e-6


def test_matern_kernel_diag():
    X = np.random.default_rng(1).standard_normal((6, 3))
    for nu in (0.5, 1.5, 2.5):
        K = MaternKernel(length_scale=1.0, output_scale=1.0, nu=nu)
        assert np.allclose(np.diag(K(X)), K.diag(X))


def test_rff_approximates_se():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((50, 8))
    se = IsotropicSEKernel(length_scale=2.0, output_scale=1.0)
    rff = RFFKernel(n_components=2000, length_scale=2.0, output_scale=1.0, random_state=0)
    K_exact = se(X)
    K_approx = rff(X)
    assert np.max(np.abs(K_exact - K_approx)) < 0.05


def test_log_marginal_likelihood_finite():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((8, 3))
    y = rng.standard_normal(8)
    ll = log_marginal_likelihood(X, y, IsotropicSEKernel(1.0, 1.0), noise_var=0.1)
    assert np.isfinite(ll)
