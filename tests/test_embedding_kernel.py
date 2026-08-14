# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for embedding kernel helpers."""

import numpy as np
import pytest

from text2sql_active_learning.embedding_kernel import (
    IsotropicSEKernel,
    MaternKernel,
    _squared_distances,
)


def test_squared_distances_basic():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    X2 = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    D2 = _squared_distances(X, X2)
    expected = np.array([[0.0, 2.0], [1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    np.testing.assert_allclose(D2, expected, atol=1e-12)
    assert np.all(D2 >= 0.0)


def test_squared_distances_clips_roundoff():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((20, 8))
    D2 = _squared_distances(X, X)
    assert np.all(D2 >= 0.0)
    np.testing.assert_allclose(np.diag(D2), 0.0, atol=1e-12)


def test_kernels_match_inline_formula():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((10, 4))
    X2 = rng.standard_normal((7, 4))
    for Kernel in (IsotropicSEKernel, MaternKernel):
        k = Kernel(length_scale=0.7, output_scale=2.0)
        K = k(X, X2)
        sq = (
            np.sum(X**2, axis=1, keepdims=True)
            + np.sum(X2**2, axis=1)
            - 2.0 * X @ X2.T
        )
        sq = np.maximum(sq, 0.0)
        if isinstance(k, IsotropicSEKernel):
            expected = k.output_scale * np.exp(-sq / (2.0 * k.length_scale**2))
        else:
            r = np.sqrt(sq) / k.length_scale
            expected = k.output_scale * (1.0 + np.sqrt(3.0) * r) * np.exp(-np.sqrt(3.0) * r)
        np.testing.assert_allclose(K, expected, atol=1e-12)
