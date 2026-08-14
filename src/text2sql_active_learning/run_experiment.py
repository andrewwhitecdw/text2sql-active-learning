# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
run_experiment.py — Empirical validation for the paper.

Two evaluations:

  1. RETRIEVAL SIMULATION (~2 min, no LLM):
     Real embeddings (d=2048). Five acquisition strategies evaluated
     via oracle SemanticScore over K-NN retrieved bank. Produces:
       results/sim_results.csv
       results/learning_curves_sim.png
       results/efficiency_sim.png

  2. END-TO-END LLM EVALUATION (~25 min, requires NGC_API_KEY):
     meta/llama-3.1-70b-instruct generates SQL from few-shot context.
     SQL scored with standalone sql_evaluator.py.
     Produces:
       results/llm_results.csv
       results/learning_curves_llm.png

Methods:
  random      — uniform random sampling
  uncertainty — logistic regression uncertainty sampling
  threshold   — dist-to-threshold heuristic (greedy coverage)
  proposed    — Algorithm 1 (Stratified Greedy Heteroscedastic MI, paper Section 3)

Display names used in all outputs:
  Random | Uncertainty Sampling | Dist-to-Threshold | SHARP

Usage
-----
  # Fast retrieval simulation (no LLM):
  python run_experiment.py --sim-only --db /path/to/milvus.db

  # Skip simulation, run LLM evaluation only:
  python run_experiment.py --llm-only --db /path/to/milvus.db

  # Append another LLM run (tightens bootstrap CI):
  python run_experiment.py --append  --db /path/to/milvus.db

  # Full pipeline:
  python run_experiment.py --db /path/to/milvus.db

  # Realistic GP experiment (LLM-scored labels drive GP training):
  python run_experiment.py --realistic --db /path/to/milvus.db

Milvus DB
---------
The experiment requires a Milvus Lite database (SQLite-backed .db file).
Build your own collection with the schema described in README.md, then pass
the path via --db (or MILVUS_DB_PATH env var) and the collection names via
--collection / --ddl-collection (or MILVUS_COLLECTION / MILVUS_DDL_COLLECTION).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Load .env from the current working directory before reading any os.environ values.
try:
    from dotenv import load_dotenv
    load_dotenv(Path.cwd() / ".env")
except ImportError:
    pass

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import SpectralClustering
from sklearn.linear_model import LogisticRegression

CODE_DIR = Path.cwd()
RESULTS_DIR = CODE_DIR / "results"

from .embedding_kernel import MaternKernel
from .gp_active_learner import GPActiveLearner, algorithm1_matroid_mi
from .sql_evaluator import semantic_score, compute_metrics, compute_component_match

# Pre-computed heteroscedastic noise priors from estimate_noise_prior.py.
# Keys are string row indices; values are σ²(x) = max(NOISE_MIN, 0.5 * cluster_var).
# Falls back to None when the file is absent (estimate_noise is used instead).
_NOISE_PRIOR_PATH = RESULTS_DIR / "noise_prior.json"
_noise_prior: dict[str, float] | None = None

def _load_noise_prior() -> dict[str, float] | None:
    global _noise_prior
    if _noise_prior is not None:
        return _noise_prior
    if _NOISE_PRIOR_PATH.exists():
        with open(_NOISE_PRIOR_PATH) as f:
            _noise_prior = json.load(f)["noise_by_row_idx"]
        print(f"Loaded noise prior: {len(_noise_prior)} pool points from {_NOISE_PRIOR_PATH.name}")
    return _noise_prior

# ---------------------------------------------------------------------------
# Milvus DB configuration — set via CLI args or environment variables.
# Call configure_milvus() before running experiments.
# ---------------------------------------------------------------------------

MILVUS_DB            = os.environ.get("MILVUS_DB_PATH",       str(CODE_DIR / "milvus.db"))
MILVUS_COLLECTION    = os.environ.get("MILVUS_COLLECTION",    "text2sql_examples")
MILVUS_DDL_COLLECTION = os.environ.get("MILVUS_DDL_COLLECTION", "text2sql_ddl")


def configure_milvus(db: str, collection: str, ddl_collection: str) -> None:
    global MILVUS_DB, MILVUS_COLLECTION, MILVUS_DDL_COLLECTION
    MILVUS_DB             = db
    MILVUS_COLLECTION     = collection
    MILVUS_DDL_COLLECTION = ddl_collection


def configure_domains(rows: list[dict], config_path: str | None = None) -> None:
    """Set domain config from a JSON file, or auto-detect from DB rows.

    Auto-detection rules
    --------------------
    seed_domain    : domain with the most examples (natural cold-start bias)
    sim_test_sizes : min(10, max(4, count // 5)) per domain  (~20%, capped)
    llm_domains    : all domains found in the DB
    llm_test_sizes : same formula applied to llm_domains

    Config file fields (all optional — missing ones fall back to auto-detection):

        {
          "seed_domain":    "my_domain",
          "sim_test_sizes": {"my_domain": 10, "other": 8},
          "llm_domains":    ["my_domain"],
          "llm_test_sizes": {"my_domain": 10}
        }

    See example_config.json for a full template.
    """
    global SEED_DOMAIN, SIM_TEST_SIZES, LLM_DOMAINS, LLM_TEST_SIZES, TEST_SIZES

    if not rows:
        raise ValueError("configure_domains() requires at least one row")

    from collections import Counter
    domain_counts = Counter(r["analysis"] for r in rows)
    all_domains   = sorted(domain_counts.keys())

    def _auto_test_size(n: int) -> int:
        return min(10, max(4, n // 5))

    cfg: dict = {}
    if config_path:
        with open(config_path) as f:
            cfg = json.load(f)
        print(f"  Loaded domain config from {config_path}")

    SEED_DOMAIN = cfg.get(
        "seed_domain",
        max(domain_counts, key=domain_counts.get),
    )

    SIM_TEST_SIZES = cfg.get(
        "sim_test_sizes",
        {d: _auto_test_size(domain_counts[d]) for d in all_domains},
    )
    TEST_SIZES = SIM_TEST_SIZES

    LLM_DOMAINS = tuple(cfg.get("llm_domains", all_domains))

    LLM_TEST_SIZES = cfg.get(
        "llm_test_sizes",
        {d: _auto_test_size(domain_counts[d]) for d in LLM_DOMAINS},
    )

    print(f"  Seed domain  : {SEED_DOMAIN}")
    print(f"  All domains  : {all_domains}")
    print(f"  Sim test sizes: {SIM_TEST_SIZES}")
    print(f"  LLM domains  : {list(LLM_DOMAINS)}")


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

# Domain config — overwritten by configure_domains() after data is loaded.
# Do not edit these directly; use a config JSON file instead (see example_config.json).
SEED_DOMAIN    = ""
SIM_TEST_SIZES: dict[str, int] = {}
LLM_DOMAINS:   tuple           = ()
LLM_TEST_SIZES: dict[str, int] = {}
TEST_SIZES:     dict[str, int] = {}   # kept in sync with SIM_TEST_SIZES

SEED_SIZE   = 5
BATCH_SIZE  = 5
N_ROUNDS    = 9       # 5 + 9*5 = 50 = MAX_LABELED
N_SEEDS     = 5
MAX_LABELED = 50
RNG_SEED    = 42

# K used in retrieval: same for ALL methods and ALL evaluation modes.
# This ensures the comparison isolates annotation-selection quality.
K_RETRIEVAL = 5
K_SIM       = 5       # alias used in retrieval simulation

DOMAIN_COVERAGE_THRESHOLD = 0.5   # SemanticScore >= this -> domain is "covered"
GP_NOISE_VAR    = 0.05
NOISE_MIN       = 0.03    # σ²_min for heteroscedastic noise estimation
NOISE_SCALE     = 0.5     # weight on GP posterior variance
PCA_COMPONENTS  = 30      # project to intrinsic manifold before GP/clustering (d_I ≈ 18)
CLUSTER_FACTOR  = 3       # n_clusters = CLUSTER_FACTOR * batch (more choice per domain)

SIM_METHODS        = ["random", "uncertainty", "threshold", "proposed"]
GP_PRED_METHODS    = ["random", "threshold", "proposed"]
LLM_METHODS        = ["random", "threshold", "proposed"]
REALISTIC_METHODS  = ["random", "proposed"]

DISPLAY = {
    "random":      "Random",
    "uncertainty": "Uncertainty Sampling",
    "threshold":   "Dist-to-Threshold",
    "proposed":    "SHARP",
}

LLM_BASE_URL = os.environ.get(
    "LLM_BASE_URL",
    "https://integrate.api.nvidia.com/v1",
)
LLM_MODEL       = os.environ.get("LLM_MODEL", "meta/llama-3.1-70b-instruct")
LLM_MAX_WORKERS = 8


# ===========================================================================
# 1. DATA LOADING & SPLITS
# ===========================================================================

def load_training_data() -> list[dict]:
    from pymilvus import MilvusClient
    tmp = "/tmp/milvus_paper_exp.db"
    shutil.copy2(MILVUS_DB, tmp)
    client = MilvusClient(tmp)
    rows = client.query(
        collection_name=MILVUS_COLLECTION,
        output_fields=["id", "text", "sql", "analysis", "vector"],
        limit=500,
    )
    from collections import Counter
    print(f"Loaded {len(rows)} examples: {dict(Counter(r['analysis'] for r in rows))}")
    print(f"Embedding dim: {len(rows[0]['vector'])}")
    return rows


def build_splits(rows, rng, test_sizes: dict | None = None):
    """Returns (seed_idx, pool_idx, test_idx, test_domains).

    test_domains[i] is the domain string for test_idx[i], used for
    macro-averaged scoring (each domain weighted equally regardless of size).
    test_sizes overrides the global TEST_SIZES when provided.
    """
    _test_sizes = test_sizes if test_sizes is not None else TEST_SIZES
    by_domain: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_domain.setdefault(r["analysis"], []).append(i)

    test_idx, test_domains, remaining = [], [], {}
    for domain, idxs in by_domain.items():
        n_test = _test_sizes.get(domain, 0)
        shuf = rng.permutation(idxs).tolist()
        test_idx.extend(shuf[:n_test])
        test_domains.extend([domain] * n_test)
        remaining[domain] = shuf[n_test:]

    seed_cands = remaining[SEED_DOMAIN]
    seed_idx = seed_cands[:SEED_SIZE]
    remaining[SEED_DOMAIN] = seed_cands[SEED_SIZE:]

    pool_idx = [i for idxs in remaining.values() for i in idxs]
    pool_idx = rng.permutation(pool_idx).tolist()

    from collections import Counter
    print(f"Test set: {dict(Counter(rows[i]['analysis'] for i in test_idx))} (n={len(test_idx)})")
    print(f"Seed: {len(seed_idx)} × {SEED_DOMAIN} | Pool: {len(pool_idx)}")
    return seed_idx, pool_idx, test_idx, test_domains


# ===========================================================================
# 2. GP LABELS (structural proxy)
# ===========================================================================

def compute_gp_labels(all_sql: list[str], test_sql: list[str]) -> NDArray:
    """
    Label each pool example by its best match to any test SQL.

    Using max (not mean) removes the domain-frequency bias: with 15 supply_gap
    test examples vs 2 avc_gpu, mean labels make supply_gap 7.5× more valuable
    than avc_gpu, causing the GP to systematically exploit the majority domain.
    Max gives each example the same scale regardless of domain frequency.
    """
    print("Pre-computing GP labels (max semantic_score vs test set)...")
    labels = np.array([
        float(np.max([semantic_score(s, t) for t in test_sql]))
        for s in all_sql
    ])
    print(f"  Labels: [{labels.min():.3f}, {labels.max():.3f}], mean={labels.mean():.3f}")
    return labels


# ===========================================================================
# 3. HETEROSCEDASTIC NOISE ESTIMATION  σ²(x)
# ===========================================================================

def estimate_noise(
    pool_vectors: NDArray,
    labeled_vectors: NDArray,
    labeled_scores: NDArray,
    k_neighbors: int = 5,
) -> NDArray:
    """
    Estimate σ²(x) for each pool point from local label variance.

    Points at domain boundaries or with inconsistent SQL patterns across
    their neighbourhood get higher σ²(x), causing Algorithm 1 to deprioritise
    them (the variance ratio δ_x → 1 when σ²(x) dominates both sides).
    """
    if len(labeled_vectors) < 2:
        return np.full(len(pool_vectors), NOISE_MIN)

    sq = (
        np.sum(pool_vectors ** 2, axis=1, keepdims=True)
        + np.sum(labeled_vectors ** 2, axis=1)
        - 2.0 * pool_vectors @ labeled_vectors.T
    )
    l2 = np.sqrt(np.maximum(sq, 0.0))

    global_var = float(np.var(labeled_scores)) if len(labeled_scores) >= 2 else 0.0
    noise = np.full(len(pool_vectors), NOISE_MIN + NOISE_SCALE * global_var)

    k = min(k_neighbors, len(labeled_scores))
    for i in range(len(pool_vectors)):
        nn_scores = labeled_scores[np.argsort(l2[i])[:k]]
        if len(nn_scores) >= 2:
            noise[i] = NOISE_MIN + NOISE_SCALE * float(np.var(nn_scores))

    return noise


# ===========================================================================
# 4. RETRIEVAL EVALUATION
# ===========================================================================

def evaluate_retrieval(
    labeled_vectors: NDArray, labeled_sql: list[str],
    test_vectors: NDArray, test_sql: list[str],
    test_domains: list[str],
    k_retrieval: int = K_RETRIEVAL,
) -> float:
    """
    Worst-case (min) domain SemanticScore: average within each domain, then take
    the minimum across domains.

    Min-domain weighting directly tests the partition matroid guarantee: Algorithm 1
    must ensure every semantic cluster has at least one good labeled example. A
    method that saturates one domain while leaving another uncovered will score 0
    on that domain and thus receive a low min-domain score.
    """
    sq = (
        np.sum(test_vectors ** 2, axis=1, keepdims=True)
        + np.sum(labeled_vectors ** 2, axis=1)
        - 2.0 * test_vectors @ labeled_vectors.T
    )
    l2 = np.sqrt(np.maximum(sq, 0.0))
    domain_scores: dict[str, list[float]] = {}
    for i in range(len(test_vectors)):
        nn  = np.argsort(l2[i])[:k_retrieval]
        s   = max(semantic_score(labeled_sql[j], test_sql[i]) for j in nn)
        domain_scores.setdefault(test_domains[i], []).append(s)
    return float(np.min([np.mean(v) for v in domain_scores.values()]))


def evaluate_domain_coverage(
    labeled_vectors: NDArray, labeled_sql: list[str],
    test_vectors: NDArray, test_sql: list[str],
    test_domains: list[str],
    k_retrieval: int = K_RETRIEVAL,
) -> tuple[int, float]:
    """
    Returns (n_domains_covered, non_seed_score).

    n_domains_covered: number of distinct test domains for which at least one
        test query achieves SemanticScore >= DOMAIN_COVERAGE_THRESHOLD from the
        labeled bank.
    non_seed_score: mean SemanticScore over test queries NOT in SEED_DOMAIN.
    """
    sq = (
        np.sum(test_vectors ** 2, axis=1, keepdims=True)
        + np.sum(labeled_vectors ** 2, axis=1)
        - 2.0 * test_vectors @ labeled_vectors.T
    )
    l2 = np.sqrt(np.maximum(sq, 0.0))

    domains_covered: set[str] = set()
    non_seed_scores: list[float] = []

    for i in range(len(test_vectors)):
        nn = np.argsort(l2[i])[:k_retrieval]
        s  = max(semantic_score(labeled_sql[j], test_sql[i]) for j in nn)
        if s >= DOMAIN_COVERAGE_THRESHOLD:
            domains_covered.add(test_domains[i])
        if test_domains[i] != SEED_DOMAIN:
            non_seed_scores.append(s)

    n_covered  = len(domains_covered)
    non_seed   = float(np.mean(non_seed_scores)) if non_seed_scores else 0.0
    return n_covered, non_seed


# ===========================================================================
# 5. ACQUISITION STRATEGIES
# ===========================================================================

def _pca_reduce(labeled_vectors: NDArray, pool_vectors: NDArray) -> tuple[NDArray, NDArray]:
    from sklearn.decomposition import PCA
    all_vecs = np.vstack([labeled_vectors, pool_vectors])
    n_comp = min(PCA_COMPONENTS, all_vecs.shape[0] - 1, all_vecs.shape[1])
    pca = PCA(n_components=n_comp, random_state=42)
    reduced = pca.fit_transform(all_vecs)
    return reduced[:len(labeled_vectors)], reduced[len(labeled_vectors):]


def _make_gp_median_heuristic(X_lab: NDArray, X_pool: NDArray) -> GPActiveLearner:
    """
    GP with Matérn-1/2 kernel and median-heuristic length scale on PCA-reduced space.

    Matérn-1/2 (the Exponential kernel) is chosen for safe over-parametrisation:
    its RKHS contains all rougher functions, guaranteeing the true SQL-correctness
    surface lies within the assumed RKHS regardless of its actual smoothness.
    An SE kernel (infinitely smooth RKHS) could exclude the true surface entirely.

    Hyperparameter optimization is unreliable with <50 points in 30-d:
    the log-marginal-likelihood landscape is nearly flat, and L-BFGS-B finds
    degenerate solutions (l→0 or l→∞) that collapse Algorithm 1's score.

    Median heuristic: l = sqrt(median pairwise sq-dist / 2), computed on a
    random subsample of labeled+pool points.
    """
    all_X = np.vstack([X_lab, X_pool])
    n_sample = min(300, len(all_X))
    rng = np.random.default_rng(0)
    idx = rng.choice(len(all_X), n_sample, replace=False)
    Xs = all_X[idx]
    sq = np.sum((Xs[:, None] - Xs[None, :]) ** 2, axis=-1)
    sq_vals = sq[sq > 0]
    l = float(np.sqrt(np.median(sq_vals) / 2)) if len(sq_vals) > 0 else 1.0
    return GPActiveLearner(
        kernel=MaternKernel(nu=0.5, length_scale=l, output_scale=1.0),
        noise_var=GP_NOISE_VAR,
        optimize_hyperparams=False,
    )


def acquire_random(pool_size: int, batch: int, rng: np.random.Generator) -> list[int]:
    return rng.choice(pool_size, size=min(batch, pool_size), replace=False).tolist()


def acquire_uncertainty(
    pool_vectors: NDArray, labeled_vectors: NDArray,
    labeled_scores: NDArray, batch: int,
) -> list[int]:
    y = (labeled_scores >= 0.3).astype(int)
    if len(np.unique(y)) < 2:
        return list(range(min(batch, len(pool_vectors))))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(max_iter=1000, C=0.5).fit(labeled_vectors, y)
    proba = clf.predict_proba(pool_vectors)[:, 1]
    return np.argsort(-(1.0 - np.abs(proba - 0.5) * 2.0))[:batch].tolist()


def acquire_threshold(
    pool_vectors: NDArray, labeled_vectors: NDArray, batch: int,
) -> list[int]:
    sq = (
        np.sum(pool_vectors ** 2, axis=1, keepdims=True)
        + np.sum(labeled_vectors ** 2, axis=1)
        - 2.0 * pool_vectors @ labeled_vectors.T
    )
    nn_dists = np.sqrt(np.maximum(sq, 0.0)).min(axis=1)
    return np.argsort(-nn_dists)[:batch].tolist()


def acquire_proposed(
    pool_vectors: NDArray,
    labeled_vectors: NDArray,
    labeled_scores: NDArray,
    batch: int,
    pool_domains: list[str] | None = None,
    pool_row_indices: list[int] | None = None,
) -> list[int]:
    """
    Proposed method: Algorithm 1 from the paper.

    Steps:
      1. PCA-reduce embeddings to intrinsic dimension (~30) so the kernel
         produces meaningful covariance (avoids distance concentration in 2048-d)
      2. Fit GP with median-heuristic length scale → compute Σ_CC over pool
      3. σ²(x): use pre-computed LLM self-consistency prior (noise_prior.json)
         when available and pool_row_indices is provided; fall back to k-NN
         score variance otherwise.
      4. Partition: when pool_domains is provided, use domain labels directly
         as partition matroid clusters (one pick per domain per batch).
         Fallback: spectral-cluster pool into K*CLUSTER_FACTOR clusters on the
         k-NN affinity graph in PCA-30 space.
      5. Run Algorithm 1 (stratified greedy heteroscedastic MI)
    """
    K = batch
    m = len(pool_vectors)

    if m <= K:
        return list(range(m))

    # 1. Project to low-dimensional manifold
    X_lab_r, X_pool_r = _pca_reduce(labeled_vectors, pool_vectors)

    # 2. GP with median-heuristic length scale → posterior covariance Σ_CC
    gp = _make_gp_median_heuristic(X_lab_r, X_pool_r)
    gp.fit(X_lab_r, labeled_scores)
    sigma_cc = gp.posterior_covariance_matrix(X_pool_r)   # (m, m)

    # 3. Heteroscedastic noise σ²(x): prefer pre-computed LLM self-consistency
    #    prior (genuinely aleatoric); fall back to k-NN score variance.
    prior = _load_noise_prior()
    if prior is not None and pool_row_indices is not None:
        pool_noise = np.array([
            prior.get(str(idx), NOISE_MIN)
            for idx in pool_row_indices
        ], dtype=np.float64)
    else:
        pool_noise = estimate_noise(X_pool_r, X_lab_r, labeled_scores)

    # 4. Partition matroid clusters
    if pool_domains is not None:
        # Use known domain labels directly: one selection per domain per batch.
        unique_doms = sorted(set(pool_domains))
        dom_to_int  = {d: i for i, d in enumerate(unique_doms)}
        cluster_labels = np.array([dom_to_int[d] for d in pool_domains], dtype=int)
    else:
        n_clusters = min(m, K * CLUSTER_FACTOR)
        n_nbrs = min(10, m - 1)
        sc = SpectralClustering(
            n_clusters=n_clusters,
            affinity="nearest_neighbors",
            n_neighbors=n_nbrs,
            assign_labels="kmeans",
            random_state=42,
            n_jobs=-1,
        )
        cluster_labels = sc.fit_predict(X_pool_r).astype(int)

    # 5. Algorithm 1
    return algorithm1_matroid_mi(sigma_cc, pool_noise, cluster_labels, K)


# ===========================================================================
# 6. INTRINSIC DIMENSION (Levina-Bickel MLE)
# ===========================================================================

def estimate_intrinsic_dim(X: NDArray, k: int = 10) -> float:
    sq = (
        np.sum(X ** 2, axis=1, keepdims=True)
        + np.sum(X ** 2, axis=1)
        - 2.0 * X @ X.T
    )
    np.fill_diagonal(sq, np.inf)
    l2 = np.sqrt(np.maximum(sq, 0.0))

    dims = []
    for i in range(len(X)):
        nn = np.sort(l2[i])[:k]
        if nn[-1] == 0:
            continue
        ratios = np.log(nn[-1] / nn[:-1])
        ratios = ratios[ratios > 0]
        if len(ratios):
            dims.append((k - 1) / np.sum(ratios))

    return float(np.mean(dims)) if dims else float("nan")


# ===========================================================================
# 7. RETRIEVAL SIMULATION (4 methods, no LLM)
# ===========================================================================

def _sim_one_seed(rows: list[dict], rng: np.random.Generator) -> dict:
    """Single-seed retrieval simulation. Returns raw per-round score lists."""
    all_vecs = np.array([r["vector"] for r in rows], dtype=np.float64)
    all_sql  = [r["sql"] for r in rows]

    seed_idx, pool_idx, test_idx, test_domains = build_splits(rows, rng)
    test_vecs = all_vecs[test_idx]
    test_sql  = [all_sql[i] for i in test_idx]
    gp_labels = compute_gp_labels(all_sql, test_sql)

    labeled  = {m: list(seed_idx) for m in SIM_METHODS}
    pool     = {m: list(pool_idx) for m in SIM_METHODS}
    scores   = {m: [] for m in SIM_METHODS}
    cov_hist = {m: [] for m in SIM_METHODS}
    ns_hist  = {m: [] for m in SIM_METHODS}
    n_hist: list[int] = []

    def _eval(m):
        lab          = labeled[m]
        lab_vecs     = all_vecs[lab]
        lab_sql_list = [all_sql[i] for i in lab]
        score        = evaluate_retrieval(lab_vecs, lab_sql_list, test_vecs, test_sql,
                                          test_domains, k_retrieval=K_SIM)
        cov, ns_val  = evaluate_domain_coverage(lab_vecs, lab_sql_list, test_vecs,
                                                 test_sql, test_domains, k_retrieval=K_SIM)
        return score, cov, ns_val

    for m in SIM_METHODS:
        s, c, ns_val = _eval(m)
        scores[m].append(s)
        cov_hist[m].append(c)
        ns_hist[m].append(ns_val)
    n_hist.append(len(seed_idx))

    for rnd in range(1, N_ROUNDS + 1):
        for m in SIM_METHODS:
            p = pool[m]
            if not p:
                scores[m].append(scores[m][-1])
                cov_hist[m].append(cov_hist[m][-1])
                ns_hist[m].append(ns_hist[m][-1])
                continue
            lab   = labeled[m]
            X_lab = all_vecs[lab];  X_pool = all_vecs[p];  y_lab = gp_labels[lab]
            b     = min(BATCH_SIZE, len(p))
            if m == "random":
                chosen = acquire_random(len(p), b, rng)
            elif m == "uncertainty":
                chosen = acquire_uncertainty(X_pool, X_lab, y_lab, b)
            elif m == "threshold":
                chosen = acquire_threshold(X_pool, X_lab, b)
            else:
                pool_doms = [rows[i]["analysis"] for i in p]
                chosen = acquire_proposed(X_pool, X_lab, y_lab, b,
                                          pool_domains=pool_doms, pool_row_indices=p)
            for idx in sorted(chosen, reverse=True):
                labeled[m].append(pool[m].pop(idx))
            s, c, ns_val = _eval(m)
            scores[m].append(s)
            cov_hist[m].append(c)
            ns_hist[m].append(ns_val)
        n_hist.append(len(labeled[SIM_METHODS[0]]))

    scores["n_labeled"] = n_hist
    for m in SIM_METHODS:
        scores[m + "_cov"] = cov_hist[m]
        scores[m + "_ns"]  = ns_hist[m]
    return scores


def run_retrieval_simulation(rows: list[dict]) -> dict:
    """
    Multi-seed retrieval simulation (N_SEEDS runs).

    Returns per-method mean/std learning curves and AUC over all seeds.
    Results dict format:
        results[m]["mean"]  — list of mean scores per round
        results[m]["std"]   — list of std scores per round
        results[m]["auc"]   — scalar, area under mean curve / max budget
        results["n_labeled"] — list of n_labeled values (from seed 0)
    """
    seed_results = []
    for s in range(N_SEEDS):
        print(f"\n  --- Seed {s+1}/{N_SEEDS} ---")
        rng = np.random.default_rng(RNG_SEED + s)
        seed_results.append(_sim_one_seed(rows, rng))

    n_labeled = seed_results[0]["n_labeled"]
    agg: dict = {"n_labeled": n_labeled}
    for m in SIM_METHODS:
        runs = np.array([sr[m] for sr in seed_results])  # (N_SEEDS, T)
        mean = runs.mean(axis=0).tolist()
        std  = runs.std(axis=0).tolist()
        auc  = float(np.trapezoid(mean, n_labeled) / n_labeled[-1])

        cov_runs = np.array([sr[m + "_cov"] for sr in seed_results])
        cov_mean = cov_runs.mean(axis=0).tolist()
        cov_std  = cov_runs.std(axis=0).tolist()
        cov_auc  = float(np.trapezoid(cov_mean, n_labeled) / n_labeled[-1])

        ns_runs  = np.array([sr[m + "_ns"] for sr in seed_results])
        ns_mean  = ns_runs.mean(axis=0).tolist()
        ns_std   = ns_runs.std(axis=0).tolist()

        agg[m] = {
            "mean": mean, "std": std, "auc": auc,
            "cov_mean": cov_mean, "cov_std": cov_std, "cov_auc": cov_auc,
            "ns_mean": ns_mean, "ns_std": ns_std,
        }
        print(f"  {DISPLAY[m]:28s}  AUC={auc:.4f}  final={mean[-1]:.3f}±{std[-1]:.3f}"
              f"  domains={cov_mean[-1]:.1f}/{len(TEST_SIZES)}")
    return agg


def _log_sim(rnd, n, scores):
    row = " | ".join(f"{DISPLAY[m]}={scores[m][-1]:.3f}" for m in SIM_METHODS)
    print(f"  Round {rnd:2d} (n={n:3d}): {row}")


# ===========================================================================
# 8. GP PREDICTION SIMULATION
# ===========================================================================

def run_gp_prediction_simulation(rows: list[dict], rng: np.random.Generator) -> dict:
    """
    Evaluate GP prediction accuracy on a held-out pool split using
    domain-stratified max-RMSE.

    Setup
    -----
    - Hold out 20 % of pool as a fixed evaluation set (never queried)
    - Run active learning on the remaining 80 % (active pool)
    - After each round, fit GP on labeled set in fixed PCA-30 space and
      evaluate max-domain RMSE on the held-out split
    """
    from sklearn.decomposition import PCA

    MIN_DOMAIN_SAMPLES = 4   # skip domains with too few holdout points for RMSE

    all_vecs = np.array([r["vector"] for r in rows], dtype=np.float64)
    all_sql  = [r["sql"] for r in rows]

    seed_idx, pool_idx, test_idx, _test_domains = build_splits(rows, rng)
    test_sql  = [all_sql[i] for i in test_idx]
    gp_labels = compute_gp_labels(all_sql, test_sql)

    # Hold out 20 % of pool for evaluation; record domain per holdout point
    pool_arr  = np.array(pool_idx)
    perm      = rng.permutation(len(pool_arr))
    n_holdout = max(15, len(pool_arr) // 5)
    holdout_idx     = pool_arr[perm[:n_holdout]].tolist()
    active_pool_idx = pool_arr[perm[n_holdout:]].tolist()
    holdout_labels  = gp_labels[np.array(holdout_idx)]
    holdout_domains = [rows[i]["analysis"] for i in holdout_idx]

    print(f"  GP-Pred eval: active pool={len(active_pool_idx)}, "
          f"held-out={len(holdout_idx)}, seed={len(seed_idx)}")
    from collections import Counter
    print(f"  Holdout domain counts: {dict(Counter(holdout_domains))}")

    # Fix PCA basis across all rounds (fit once on everything the methods can see)
    all_known_vecs = all_vecs[seed_idx + active_pool_idx]
    n_comp = min(PCA_COMPONENTS, all_known_vecs.shape[0] - 1)
    pca = PCA(n_components=n_comp, random_state=42).fit(all_known_vecs)
    holdout_vecs_r = pca.transform(all_vecs[holdout_idx])
    holdout_domains_arr = np.array(holdout_domains)

    def _eval_gp(lab_idx: list[int]) -> tuple[float, float]:
        X_lab = pca.transform(all_vecs[lab_idx])
        y_lab = gp_labels[np.array(lab_idx)]
        gp = _make_gp_median_heuristic(X_lab, holdout_vecs_r)
        gp.fit(X_lab, y_lab)
        y_pred = gp.predict(holdout_vecs_r, return_std=False)

        domain_rmses = []
        for dom in np.unique(holdout_domains_arr):
            mask = holdout_domains_arr == dom
            if mask.sum() < MIN_DOMAIN_SAMPLES:
                continue
            y_d  = holdout_labels[mask]
            yp_d = y_pred[mask]
            domain_rmses.append(float(np.sqrt(np.mean((y_d - yp_d) ** 2))))

        rmse = float(np.max(domain_rmses)) if domain_rmses else \
               float(np.sqrt(np.mean((holdout_labels - y_pred) ** 2)))
        mse  = float(np.mean((holdout_labels - y_pred) ** 2))
        return rmse, mse

    labeled = {m: list(seed_idx)         for m in GP_PRED_METHODS}
    pool    = {m: list(active_pool_idx)  for m in GP_PRED_METHODS}
    results = {m: {"rmse": [], "mse": []}  for m in GP_PRED_METHODS}
    n_hist: list[int] = []

    # Round 0 — seed only
    for m in GP_PRED_METHODS:
        rmse, mse = _eval_gp(labeled[m])
        results[m]["rmse"].append(rmse)
        results[m]["mse"].append(mse)
    n_hist.append(len(seed_idx))
    _log_gp_pred(0, n_hist[-1], results)

    for rnd in range(1, N_ROUNDS + 1):
        for m in GP_PRED_METHODS:
            p = pool[m]
            if not p:
                for k in ("rmse", "mse"):
                    results[m][k].append(results[m][k][-1])
                continue

            lab    = labeled[m]
            X_lab_raw  = all_vecs[lab]
            X_pool_raw = all_vecs[p]
            y_lab      = gp_labels[np.array(lab)]
            b          = min(BATCH_SIZE, len(p))

            if m == "random":
                chosen = acquire_random(len(p), b, rng)
            elif m == "threshold":
                chosen = acquire_threshold(X_pool_raw, X_lab_raw, b)
            else:
                pool_doms = [rows[i]["analysis"] for i in p]
                chosen = acquire_proposed(X_pool_raw, X_lab_raw, y_lab, b,
                                          pool_domains=pool_doms, pool_row_indices=p)

            for idx in sorted(chosen, reverse=True):
                labeled[m].append(pool[m].pop(idx))

            rmse, mse = _eval_gp(labeled[m])
            results[m]["rmse"].append(rmse)
            results[m]["mse"].append(mse)

        n_hist.append(len(labeled[GP_PRED_METHODS[0]]))
        _log_gp_pred(rnd, n_hist[-1], results)

    results["n_labeled"] = n_hist
    return results


def _log_gp_pred(rnd, n, results):
    row = " | ".join(
        f"{DISPLAY[m]}: RMSE={results[m]['rmse'][-1]:.3f}" for m in GP_PRED_METHODS
    )
    print(f"Round {rnd:2d} (n={n:3d}): {row}")


# ===========================================================================
# 9. LLM EVALUATION
# ===========================================================================

# All methods use the same system prompt for a fair comparison.
_SYSTEM = (
    "You are a SQL generation assistant. "
    "Given few-shot question/SQL examples and a new question, output only the SQL query."
)


def _make_client():
    from openai import OpenAI
    key = os.environ.get("NGC_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise EnvironmentError(
            "Set NGC_API_KEY (NVIDIA API) or OPENAI_API_KEY before running LLM evaluation."
        )
    return OpenAI(base_url=LLM_BASE_URL, api_key=key)


def _extract_sql(text: str) -> str:
    # Markdown code block
    md_match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return md_match.group(1).strip() if md_match else text.strip()


def _build_prompt(q, few_qs, few_ss, ddl):
    parts = ([f"Table definitions:\n{ddl}"] if ddl else [])
    parts += [f"Question: {fq}\nSQL: {fs}" for fq, fs in zip(few_qs, few_ss)]
    parts.append(f"Question: {q}\nSQL:")
    return [{"role": "system", "content": _SYSTEM},
            {"role": "user",   "content": "\n\n".join(parts)}]


def _score_one(client, tq, tgt, lab_vecs, lab_qs, lab_sqls, tv, ddl,
               k_retrieval: int = K_RETRIEVAL):
    diffs = lab_vecs - tv[np.newaxis, :]
    l2 = np.sqrt((diffs**2).sum(axis=1))
    neighbors = np.argsort(l2)[:k_retrieval].tolist()

    msgs = _build_prompt(tq, [lab_qs[j] for j in neighbors], [lab_sqls[j] for j in neighbors],
                         ddl)
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL, messages=msgs, temperature=0.0, top_p=1.0, max_tokens=512
        )
        gen = _extract_sql(resp.choices[0].message.content or "")
    except Exception as e:
        print(f"    LLM error: {e}")
        gen = ""

    cm_result = compute_component_match(gen, tgt)
    tm, cm, _ = compute_metrics(gen, tgt)
    return {
        "semantic_score":   cm_result["component_score"],
        "table_match":      float(tm),
        "column_coverage":  cm,
    }


def evaluate_llm(client, lab_vecs, lab_qs, lab_sqls, test_vecs, test_qs, test_sqls, ddl,
                 test_domains: list[str] | None = None,
                 k_retrieval: int = K_RETRIEVAL):
    def _si(i):
        return _score_one(client, test_qs[i], test_sqls[i], lab_vecs, lab_qs, lab_sqls,
                          test_vecs[i], ddl, k_retrieval=k_retrieval)
    with ThreadPoolExecutor(max_workers=LLM_MAX_WORKERS) as pool:
        dicts = list(pool.map(_si, range(len(test_vecs))))
    out = {k: float(np.mean([d[k] for d in dicts])) for k in dicts[0]}
    non_seed_mask = (
        [dom != SEED_DOMAIN for dom in test_domains]
        if test_domains is not None else [True] * len(dicts)
    )
    if test_domains is not None:
        ns = [d["semantic_score"] for d, keep in zip(dicts, non_seed_mask) if keep]
        out["non_seed_score"] = float(np.mean(ns)) if ns else 0.0
    out["_per_query"] = {
        mk: [float(d.get(mk, 0.0)) for d in dicts]
        for mk in ("semantic_score", "table_match", "column_coverage")
    }
    out["_per_query"]["non_seed_mask"] = non_seed_mask
    return out


def _load_ddl(tmp_db):
    try:
        from pymilvus import MilvusClient
        c = MilvusClient(tmp_db)
        cols = c.list_collections()
        dc = next((x for x in cols if "ddl" in x.lower()), None)
        if not dc:
            return ""
        rows = c.query(collection_name=dc, output_fields=["ddl"], limit=100)
        return "\n\n".join(r.get("ddl", "") for r in rows if r.get("ddl"))[:5000]
    except Exception:
        return ""


def run_llm_experiment(rows: list[dict], rng: np.random.Generator) -> dict:
    # Restrict to Databricks-only domains to avoid cross-dialect SQL mismatch.
    rows = [r for r in rows if r["analysis"] in LLM_DOMAINS]
    from collections import Counter
    print(f"LLM eval domains: {dict(Counter(r['analysis'] for r in rows))}")

    all_vecs = np.array([r["vector"] for r in rows], dtype=np.float64)
    all_sql  = [r["sql"]  for r in rows]
    all_text = [r["text"] for r in rows]

    seed_idx, pool_idx, test_idx, test_domains = build_splits(rows, rng,
                                                              test_sizes=LLM_TEST_SIZES)
    test_vecs  = all_vecs[test_idx]
    test_sql   = [all_sql[i]  for i in test_idx]
    test_text  = [all_text[i] for i in test_idx]

    tmp = "/tmp/milvus_paper_llm.db"
    shutil.copy2(MILVUS_DB, tmp)
    ddl = _load_ddl(tmp)
    print(f"DDL: {'loaded' if ddl else 'not found'}")

    gp_labels = compute_gp_labels(all_sql, test_sql)
    client = _make_client()

    labeled = {m: list(seed_idx) for m in LLM_METHODS}
    pool    = {m: list(pool_idx) for m in LLM_METHODS}
    results = {m: [] for m in LLM_METHODS}
    n_hist: list[int] = []

    n0 = len(seed_idx)
    print(f"\nRound  0 (n={n0}): evaluating seed with LLM...")
    for m in LLM_METHODS:
        lab = labeled[m]
        r = evaluate_llm(client, all_vecs[lab], [all_text[i] for i in lab],
                         [all_sql[i] for i in lab], test_vecs, test_text, test_sql, ddl,
                         test_domains=test_domains, k_retrieval=K_RETRIEVAL)
        results[m].append(r)
    n_hist.append(n0)
    _log_llm(0, n0, results)

    rnd = 0
    while True:
        rnd += 1
        n_cur = len(labeled[LLM_METHODS[0]])
        if n_cur >= MAX_LABELED or not pool[LLM_METHODS[0]]:
            break
        b = min(BATCH_SIZE, MAX_LABELED - n_cur, len(pool[LLM_METHODS[0]]))

        print(f"\nRound {rnd:2d} (n={n_cur+b})...")
        for m in LLM_METHODS:
            p = pool[m]
            if not p:
                results[m].append(results[m][-1])
                continue
            lab = labeled[m]
            X_lab  = all_vecs[lab]
            X_pool = all_vecs[p]
            y_lab  = gp_labels[lab]
            bb     = min(b, len(p))

            if m == "random":
                chosen = acquire_random(len(p), bb, rng)
            elif m == "threshold":
                chosen = acquire_threshold(X_pool, X_lab, bb)
            else:
                pool_doms = [rows[i]["analysis"] for i in p]
                chosen = acquire_proposed(X_pool, X_lab, y_lab, bb,
                                          pool_domains=pool_doms, pool_row_indices=p)

            for idx in sorted(chosen, reverse=True):
                labeled[m].append(pool[m].pop(idx))

            lab = labeled[m]
            r = evaluate_llm(client, all_vecs[lab], [all_text[i] for i in lab],
                             [all_sql[i] for i in lab], test_vecs, test_text, test_sql, ddl,
                             test_domains=test_domains, k_retrieval=K_RETRIEVAL)
            results[m].append(r)

        n_hist.append(len(labeled[LLM_METHODS[0]]))
        _log_llm(rnd, n_hist[-1], results)

    results["n_labeled"] = n_hist
    return results


def _log_llm(rnd, n, results):
    parts = [f"{DISPLAY[m]}: sem={results[m][-1]['semantic_score']:.3f}"
             f" ns={results[m][-1].get('non_seed_score', 0.0):.3f}"
             for m in LLM_METHODS]
    print(f"Round {rnd:2d} (n={n:3d}): " + " | ".join(parts))


# ===========================================================================
# 9b. REALISTIC GP EXPERIMENT
#     Labels come from actual LLM scoring (production formula), not oracle
#     structural similarity.
#
#     Scoring formula:
#       f(x) = 0.3 + 0.7 * col_cov   if table_match
#            = 0.2 * col_cov          otherwise
# ===========================================================================

def _score_production(pred_sql: str, ref_sql: str) -> float:
    """Production scoring: 0.3+0.7*col_cov if table_match, else 0.2*col_cov."""
    table_match, column_coverage, _ = compute_metrics(pred_sql, ref_sql)
    return (0.3 + 0.7 * column_coverage) if table_match else (0.2 * column_coverage)


def _label_one_realistic(
    client,
    question: str,
    ref_sql: str,
    query_vec: NDArray,
    context_vecs: NDArray,
    context_qs: list[str],
    context_sqls: list[str],
    ddl: str,
    k: int = 5,
) -> float:
    """Score one example: LLM generates SQL given k-NN few-shot context, compared to ref."""
    if len(context_vecs) > 0:
        diffs = context_vecs - query_vec[np.newaxis, :]
        l2 = np.sqrt((diffs ** 2).sum(axis=1))
        neighbors = np.argsort(l2)[:k].tolist()
        few_qs  = [context_qs[j]   for j in neighbors]
        few_ss  = [context_sqls[j] for j in neighbors]
    else:
        few_qs, few_ss = [], []

    msgs = _build_prompt(question, few_qs, few_ss, ddl)
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL, messages=msgs, temperature=0.0, top_p=1.0, max_tokens=512,
        )
        gen = _extract_sql(resp.choices[0].message.content or "")
    except Exception as e:
        print(f"    LLM error: {e}")
        gen = ""
    return _score_production(gen, ref_sql)


def _label_batch_realistic(
    client,
    indices: list[int],
    all_rows: list[dict],
    all_vecs: NDArray,
    context_vecs: NDArray,
    context_qs: list[str],
    context_sqls: list[str],
    ddl: str,
) -> list[float]:
    """Label a batch of examples in parallel using current labeled set as context."""
    def _worker(idx):
        r = all_rows[idx]
        return _label_one_realistic(
            client, r["text"], r["sql"], all_vecs[idx],
            context_vecs, context_qs, context_sqls, ddl,
        )
    with ThreadPoolExecutor(max_workers=LLM_MAX_WORKERS) as pool:
        return list(pool.map(_worker, indices))


def run_realistic_experiment(rows: list[dict], rng: np.random.Generator) -> dict:
    """
    Realistic GP-training active learning experiment.

    Unlike run_llm_experiment (oracle GP labels from structural SQL similarity),
    here labels f(x) are computed by calling the LLM on each labeled example
    and scoring the generated SQL against the Milvus ground-truth SQL. The GP
    is trained on these real, noisy observations and drives Algorithm 1's
    acquisition.

    Methods compared:
      random   — random acquisition; LLM labels collected but GP not used for selection
      proposed — Algorithm 1; GP is refitted on real labels after every round
    """
    rows = [r for r in rows if r["analysis"] in LLM_DOMAINS]
    from collections import Counter
    print(f"Realistic GP eval domains: {dict(Counter(r['analysis'] for r in rows))}")

    all_vecs = np.array([r["vector"] for r in rows], dtype=np.float64)

    seed_idx, pool_idx, test_idx, test_domains = build_splits(
        rows, rng, test_sizes=LLM_TEST_SIZES
    )
    test_vecs  = all_vecs[test_idx]
    test_sql   = [rows[i]["sql"]  for i in test_idx]
    test_text  = [rows[i]["text"] for i in test_idx]

    tmp = "/tmp/milvus_paper_realistic.db"
    shutil.copy2(MILVUS_DB, tmp)
    ddl = _load_ddl(tmp)
    print(f"DDL: {'loaded' if ddl else 'not found'} ({len(ddl)} chars)")

    client = _make_client()

    labeled:     dict[str, list[int]]          = {m: list(seed_idx) for m in REALISTIC_METHODS}
    pool_rem:    dict[str, list[int]]          = {m: list(pool_idx) for m in REALISTIC_METHODS}
    real_labels: dict[str, dict[int, float]]   = {m: {}             for m in REALISTIC_METHODS}
    results:     dict[str, list]               = {m: []             for m in REALISTIC_METHODS}
    n_hist: list[int] = []

    # --- Round 0: label seed set with empty context (cold start) ---
    n0 = len(seed_idx)
    print(f"\nRound  0 (n={n0}): labeling seed with LLM (empty context)...")
    empty_vecs = np.zeros((0, all_vecs.shape[1]), dtype=np.float64)
    for m in REALISTIC_METHODS:
        seed_scores = _label_batch_realistic(
            client, seed_idx, rows, all_vecs,
            empty_vecs, [], [], ddl,
        )
        for idx, sc in zip(seed_idx, seed_scores):
            real_labels[m][idx] = sc
        print(f"  [{m}] seed scores: mean={float(np.mean(seed_scores)):.3f}"
              f"  {[f'{sc:.3f}' for sc in seed_scores]}")

    # Evaluate test quality after seed round
    for m in REALISTIC_METHODS:
        lab = labeled[m]
        r   = evaluate_llm(
            client, all_vecs[lab], [rows[i]["text"] for i in lab],
            [rows[i]["sql"] for i in lab], test_vecs, test_text, test_sql, ddl,
            test_domains=test_domains, k_retrieval=K_RETRIEVAL,
        )
        results[m].append(r)
    n_hist.append(n0)
    _log_realistic(0, n0, results)

    # --- Active learning rounds ---
    rnd = 0
    while True:
        rnd += 1
        n_cur = len(labeled[REALISTIC_METHODS[0]])
        if n_cur >= MAX_LABELED or not pool_rem[REALISTIC_METHODS[0]]:
            break
        b = min(BATCH_SIZE, MAX_LABELED - n_cur, len(pool_rem[REALISTIC_METHODS[0]]))

        print(f"\nRound {rnd:2d} (n={n_cur + b})...")
        for m in REALISTIC_METHODS:
            p   = pool_rem[m]
            lab = labeled[m]
            if not p:
                results[m].append(results[m][-1])
                continue
            bb = min(b, len(p))

            # --- Acquisition ---
            if m == "random":
                chosen = acquire_random(len(p), bb, rng)
            else:
                X_lab  = all_vecs[lab]
                X_pool = all_vecs[p]
                y_lab  = np.array([real_labels[m][i] for i in lab], dtype=np.float64)
                pool_doms = [rows[i]["analysis"] for i in p]
                chosen = acquire_proposed(
                    X_pool, X_lab, y_lab, bb,
                    pool_domains=pool_doms, pool_row_indices=p,
                )

            new_indices = [p[c] for c in chosen]

            # --- Label selected examples using current labeled set as context ---
            ctx_vecs  = all_vecs[lab]
            ctx_qs    = [rows[i]["text"] for i in lab]
            ctx_sqls  = [rows[i]["sql"]  for i in lab]
            new_scores = _label_batch_realistic(
                client, new_indices, rows, all_vecs,
                ctx_vecs, ctx_qs, ctx_sqls, ddl,
            )
            for idx, sc in zip(new_indices, new_scores):
                real_labels[m][idx] = sc
            print(f"  [{m}] new scores: {[f'{sc:.3f}' for sc in new_scores]}")

            # Update labeled / pool
            for c in sorted(chosen, reverse=True):
                labeled[m].append(pool_rem[m].pop(c))

            # --- Evaluate test set ---
            lab_now = labeled[m]
            r       = evaluate_llm(
                client, all_vecs[lab_now], [rows[i]["text"] for i in lab_now],
                [rows[i]["sql"] for i in lab_now], test_vecs, test_text, test_sql, ddl,
                test_domains=test_domains, k_retrieval=K_RETRIEVAL,
            )
            results[m].append(r)

        n_hist.append(len(labeled[REALISTIC_METHODS[0]]))
        _log_realistic(rnd, n_hist[-1], results)

    results["n_labeled"] = n_hist
    return results


def _log_realistic(rnd, n, results):
    parts = [f"{DISPLAY[m]}: sem={results[m][-1]['semantic_score']:.3f}"
             f" ns={results[m][-1].get('non_seed_score', 0.0):.3f}"
             for m in REALISTIC_METHODS]
    print(f"Round {rnd:2d} (n={n:3d}): " + " | ".join(parts))


# ===========================================================================
# 10. SAVING RESULTS
# ===========================================================================

def save_gp_pred_results(results: dict) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    csv_path = RESULTS_DIR / "gp_pred_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["n_labeled"]
        for m in GP_PRED_METHODS:
            header += [f"{DISPLAY[m]}_rmse", f"{DISPLAY[m]}_mse"]
        writer.writerow(header)
        for i, n in enumerate(results["n_labeled"]):
            row = [n]
            for m in GP_PRED_METHODS:
                row += [f"{results[m]['rmse'][i]:.4f}", f"{results[m]['mse'][i]:.4f}"]
            writer.writerow(row)
    print(f"Saved: {csv_path}")

    # efficiency summary — for RMSE lower is better; target = 1.2 × best final RMSE
    eff_path   = RESULTS_DIR / "gp_pred_efficiency.csv"
    best_final = min(results[m]["rmse"][-1] for m in GP_PRED_METHODS)
    target     = best_final * 1.2
    with open(eff_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Method", "Labels to RMSE target", "Final RMSE"])
        for m in GP_PRED_METHODS:
            reached = next(
                (results["n_labeled"][i] for i, v in enumerate(results[m]["rmse"]) if v <= target),
                None,
            )
            writer.writerow([
                DISPLAY[m],
                reached if reached is not None else "Not reached",
                f"{results[m]['rmse'][-1]:.4f}",
            ])
    print(f"Saved: {eff_path}")


def save_sim_results(results: dict) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    # --- CSV ---
    csv_path = RESULTS_DIR / "sim_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["n_labeled"]
        for m in SIM_METHODS:
            header += [
                f"{DISPLAY[m]}_mean", f"{DISPLAY[m]}_std",
                f"{DISPLAY[m]}_cov_mean", f"{DISPLAY[m]}_cov_std",
                f"{DISPLAY[m]}_ns_mean",  f"{DISPLAY[m]}_ns_std",
            ]
        writer.writerow(header)
        for i, n in enumerate(results["n_labeled"]):
            row = [n]
            for m in SIM_METHODS:
                row += [
                    f"{results[m]['mean'][i]:.4f}", f"{results[m]['std'][i]:.4f}",
                    f"{results[m]['cov_mean'][i]:.2f}", f"{results[m]['cov_std'][i]:.2f}",
                    f"{results[m]['ns_mean'][i]:.4f}",  f"{results[m]['ns_std'][i]:.4f}",
                ]
            writer.writerow(row)
    print(f"Saved: {csv_path}")

    # --- efficiency summary CSV (domain discovery) ---
    n_labeled       = results["n_labeled"]
    n_domains_total = len(TEST_SIZES)
    eff_path        = RESULTS_DIR / "sim_efficiency.csv"
    with open(eff_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Method", "Labels to all domains", "Final domains covered",
                         "Cov AUC", "Final NS-Score", "Final min-domain score", "AUC"])
        for m in SIM_METHODS:
            cov_mean = results[m]["cov_mean"]
            reached  = next((n_labeled[i] for i, v in enumerate(cov_mean)
                             if v >= n_domains_total), None)
            writer.writerow([
                DISPLAY[m],
                reached if reached is not None else "Not reached",
                f"{cov_mean[-1]:.2f}",
                f"{results[m]['cov_auc']:.4f}",
                f"{results[m]['ns_mean'][-1]:.4f}",
                f"{results[m]['mean'][-1]:.4f}",
                f"{results[m]['auc']:.4f}",
            ])
    print(f"Saved: {eff_path}")


def save_llm_results(results: dict, seed: int = RNG_SEED, append: bool = False) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    # --- semantic score CSV ---
    csv_path = RESULTS_DIR / "llm_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        metric_keys = ["semantic_score", "non_seed_score", "table_match", "column_coverage"]
        header = ["n_labeled"]
        for m in LLM_METHODS:
            for mk in metric_keys:
                header.append(f"{DISPLAY[m]}_{mk}")
        writer.writerow(header)
        for i, n in enumerate(results["n_labeled"]):
            row = [n]
            for m in LLM_METHODS:
                for mk in metric_keys:
                    row.append(f"{results[m][i].get(mk, 0.0):.4f}")
            writer.writerow(row)
    print(f"Saved: {csv_path}")

    # --- per-query scores for bootstrap CI (multi-run) ---
    pq_path = RESULTS_DIR / "llm_per_query.json"
    new_run = {
        "seed":      seed,
        "n_labeled": results["n_labeled"],
        "per_query": {m: [r.get("_per_query", {}) for r in results[m]] for m in LLM_METHODS},
    }
    if append and pq_path.exists():
        with open(pq_path) as f:
            existing = json.load(f)
        if "runs" not in existing:
            existing = {"runs": [{"seed": RNG_SEED, "n_labeled": existing["n_labeled"],
                                  "per_query": existing["per_query"]}]}
        existing["runs"].append(new_run)
        payload = existing
    else:
        payload = {"runs": [new_run]}
    with open(pq_path, "w") as f:
        json.dump(payload, f)
    n_runs = len(payload["runs"])
    print(f"Saved: {pq_path}  ({n_runs} run{'s' if n_runs != 1 else ''})")


# ===========================================================================
# 11. PLOTTING
# ===========================================================================

def _colors():
    return {
        "random":      "#6b7280",   # gray
        "uncertainty": "#3b82f6",   # blue
        "threshold":   "#f97316",   # orange
        "proposed":    "#dc2626",   # red (highlight proposed method)
    }


def _ls():
    return {"random": "--", "uncertainty": "-.", "threshold": ":", "proposed": "-"}


def plot_sim(results: dict) -> None:
    import matplotlib.pyplot as plt
    RESULTS_DIR.mkdir(exist_ok=True)

    colors          = _colors()
    ls              = _ls()
    n               = results["n_labeled"]
    n_domains_total = len(TEST_SIZES)

    # --- Primary: Domains Covered + Non-Seed Domain Score (2-panel) ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    for m in SIM_METHODS:
        cov_mean = results[m]["cov_mean"]
        cov_std  = results[m]["cov_std"]
        ax.plot(n, cov_mean, label=DISPLAY[m],
                color=colors[m], linestyle=ls[m], linewidth=2.2, marker="o", markersize=4)
        ax.fill_between(n,
                        [max(0.0, v - s) for v, s in zip(cov_mean, cov_std)],
                        [min(n_domains_total, v + s) for v, s in zip(cov_mean, cov_std)],
                        color=colors[m], alpha=0.15)
    ax.axhline(n_domains_total, color="black", linestyle=":", linewidth=1.2, alpha=0.6,
               label=f"All {n_domains_total} domains")
    ax.set_ylim(0, n_domains_total + 0.5)
    ax.set_yticks(range(n_domains_total + 1))
    ax.set_xlabel("Number of labeled examples", fontsize=12)
    ax.set_ylabel("Domains Covered", fontsize=12)
    ax.set_title(f"Domain Discovery vs. Budget ({N_SEEDS} seeds)", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    for m in SIM_METHODS:
        ns_mean = results[m]["ns_mean"]
        ns_std  = results[m]["ns_std"]
        ax.plot(n, ns_mean, label=DISPLAY[m],
                color=colors[m], linestyle=ls[m], linewidth=2.2, marker="o", markersize=4)
        ax.fill_between(n,
                        [max(0.0, v - s) for v, s in zip(ns_mean, ns_std)],
                        [v + s for v, s in zip(ns_mean, ns_std)],
                        color=colors[m], alpha=0.15)
    ax.set_xlabel("Number of labeled examples", fontsize=12)
    ax.set_ylabel("Non-Seed Domain Score", fontsize=12)
    ax.set_title(f"Generalization beyond Seed Domain ({N_SEEDS} seeds)", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.suptitle("Domain Discovery: Active Learning for Few-Shot Annotation", fontsize=13, y=1.02)
    plt.tight_layout()
    p = RESULTS_DIR / "learning_curves_sim.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p}")

    # --- Reference: Min-domain SemanticScore ---
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in SIM_METHODS:
        mean = results[m]["mean"]
        std  = results[m]["std"]
        ax.plot(n, mean, label=DISPLAY[m],
                color=colors[m], linestyle=ls[m], linewidth=2.2, marker="o", markersize=4)
        ax.fill_between(n,
                        [max(0.0, v - s) for v, s in zip(mean, std)],
                        [v + s for v, s in zip(mean, std)],
                        color=colors[m], alpha=0.15)
    ax.set_xlabel("Number of labeled examples", fontsize=12)
    ax.set_ylabel("Min-Domain SemanticScore (↑ better)", fontsize=12)
    ax.set_title(f"Worst-Case Domain Score ({N_SEEDS} seeds)", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    p = RESULTS_DIR / "learning_curves_sim_min_domain.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p}")

    # --- Efficiency bar chart: labels to reach (n_domains - 1) coverage ---
    cov_target = n_domains_total - 1
    eff_vals = [
        next((n[i] for i, v in enumerate(results[m]["cov_mean"])
              if v >= cov_target), None)
        for m in SIM_METHODS
    ]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(
        [DISPLAY[m] for m in SIM_METHODS],
        [e if e is not None else n[-1] for e in eff_vals],
        color=[colors[m] for m in SIM_METHODS],
        alpha=0.85,
    )
    ax.set_xlabel(f"Labeled examples to cover {cov_target} domains", fontsize=11)
    ax.set_title("Domain Discovery Efficiency", fontsize=12)
    for bar, val in zip(bars, eff_vals):
        label = str(val) if val is not None else "N/A"
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                label, va="center", fontsize=10)
    plt.tight_layout()
    p = RESULTS_DIR / "efficiency_sim.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p}")


def _bootstrap_ci(scores: list[float], n_boot: int = 2000):
    """Bootstrap ±1 SE band for the mean. Returns (mean, lo, hi)."""
    arr = np.array(scores)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    rng  = np.random.default_rng(0)
    boot = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    se   = float(boot.std())
    mean = float(arr.mean())
    return mean, mean - se, mean + se


def plot_llm(results: dict) -> None:
    import matplotlib.pyplot as plt
    RESULTS_DIR.mkdir(exist_ok=True)

    colors = _colors()
    ls     = _ls()
    n      = results["n_labeled"]

    # Load per-query scores (multi-run) for bootstrap CI if available
    pq_path = RESULTS_DIR / "llm_per_query.json"
    runs = None
    if pq_path.exists():
        with open(pq_path) as f:
            pq_json = json.load(f)
        if "runs" not in pq_json:
            runs = [{"per_query": pq_json["per_query"]}]
        else:
            runs = pq_json["runs"]

    metric_keys   = ["semantic_score", "non_seed_score", "table_match", "column_coverage"]
    metric_titles = {
        "semantic_score":  "SemanticScore (all domains)",
        "non_seed_score":  "Non-Seed Domain Score",
        "table_match":     "Table Match Rate",
        "column_coverage": "Column Coverage",
    }

    # Pre-compute pooled means + CI bands across all runs
    n_rounds = len(n)
    curves: dict = {}  # curves[m][mk] = (means, lo, hi)
    if runs is not None:
        for m in LLM_METHODS:
            curves[m] = {}
            for mk in metric_keys:
                means, lo_list, hi_list = [], [], []
                for i_rnd in range(n_rounds):
                    pooled: list[float] = []
                    for run in runs:
                        pq_rnd = run["per_query"].get(m, [{}] * n_rounds)[i_rnd]
                        if mk == "non_seed_score":
                            mask = pq_rnd.get("non_seed_mask", [])
                            sc   = [s for s, keep in zip(pq_rnd.get("semantic_score", []), mask) if keep]
                        else:
                            sc = pq_rnd.get(mk, [])
                        pooled.extend(sc)
                    mean, lo, hi = _bootstrap_ci(pooled)
                    means.append(mean)
                    lo_list.append(lo)
                    hi_list.append(hi)
                curves[m][mk] = (means, lo_list, hi_list)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for ax, mk in zip(axes, metric_keys):
        for m in LLM_METHODS:
            if runs is not None:
                means, lo_list, hi_list = curves[m][mk]
            else:
                means = [d.get(mk, 0.0) for d in results[m]]
                lo_list = hi_list = None
            ax.plot(n, means, label=DISPLAY[m], color=colors[m], linestyle=ls[m],
                    linewidth=2.2, marker="o", markersize=5)
            if lo_list is not None:
                ax.fill_between(n, lo_list, hi_list, color=colors[m], alpha=0.15)

        ax.set_xlabel("Labeled examples", fontsize=11)
        ax.set_ylabel(metric_titles[mk], fontsize=11)
        ax.set_title(metric_titles[mk], fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    n_runs  = len(runs) if runs is not None else 0
    ci_note = f" (shaded = ±1 bootstrap SE, {n_runs} run{'s' if n_runs != 1 else ''})" if runs else ""
    plt.suptitle(f"End-to-End LLM Evaluation — {LLM_MODEL}{ci_note}", fontsize=12, y=1.02)
    plt.tight_layout()
    p = RESULTS_DIR / "learning_curves_llm.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p}")


# ===========================================================================
# 12. CONSOLE SUMMARIES
# ===========================================================================

def print_sim_summary(results: dict) -> None:
    n_labeled       = results["n_labeled"]
    n_domains_total = len(TEST_SIZES)
    print(f"\n{'='*84}")
    print(f"Retrieval Simulation — Domain Discovery  ({N_SEEDS} seeds)")
    print(f"{'='*84}")
    print(f"  {'Method':<28}  {'Domains':>9}  {'CovAUC':>8}  {'NS-Score':>9}  "
          f"{'MinD':>8}  {'AUC':>8}")
    print(f"  {'-'*72}")
    for m in SIM_METHODS:
        cov_mean = results[m]["cov_mean"]
        ns_mean  = results[m]["ns_mean"]
        mean     = results[m]["mean"]
        reached  = next((n_labeled[i] for i, v in enumerate(cov_mean)
                         if v >= n_domains_total), None)
        _lbl = f"n={reached}" if reached is not None else "N/A"
        print(f"  {DISPLAY[m]:<28}  {cov_mean[-1]:>5.1f}/{n_domains_total}"
              f"  {results[m]['cov_auc']:>8.4f}  {ns_mean[-1]:>9.3f}"
              f"  {mean[-1]:>8.3f}  {results[m]['auc']:>8.4f}"
              f"  ({_lbl})")


def print_llm_summary(results: dict) -> None:
    print(f"\n{'='*65}")
    print("LLM Evaluation — SemanticScore")
    print(f"{'='*65}")
    header = f"  {'n':>6}" + "".join(f"  {DISPLAY[m]:>24}" for m in LLM_METHODS)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for i, n in enumerate(results["n_labeled"]):
        row = f"  {n:>6}" + "".join(
            f"  {results[m][i]['semantic_score']:>24.3f}" for m in LLM_METHODS
        )
        print(row)


def plot_gp_pred(results: dict) -> None:
    import matplotlib.pyplot as plt
    RESULTS_DIR.mkdir(exist_ok=True)

    colors = _colors()
    ls     = _ls()
    n      = results["n_labeled"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, metric, ylabel, title in [
        (axes[0], "rmse", "Max-Domain RMSE (↓ better)", "GP Prediction RMSE on Held-Out Pool"),
        (axes[1], "mse",  "MSE",                        "GP Prediction MSE on Held-Out Pool"),
    ]:
        for m in GP_PRED_METHODS:
            ax.plot(n, results[m][metric], label=DISPLAY[m],
                    color=colors[m], linestyle=ls[m], linewidth=2.2,
                    marker="o", markersize=4)
        ax.set_xlabel("Number of labeled examples", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    plt.suptitle("GP Prediction Quality vs Annotation Budget", fontsize=12, y=1.01)
    plt.tight_layout()
    p = RESULTS_DIR / "gp_pred_sim.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p}")


def print_gp_pred_summary(results: dict) -> None:
    n_labeled  = results["n_labeled"]
    best_final = min(results[m]["rmse"][-1] for m in GP_PRED_METHODS)
    target     = best_final * 1.2
    print(f"\n{'='*65}")
    print(f"GP Prediction Simulation — Max-Domain RMSE (lower is better)")
    print(f"Target RMSE ≤ {target:.3f}  (1.2 × best final {best_final:.3f})")
    print(f"{'='*65}")
    print(f"  {'Method':<28}  {'To target':>10}  {'Final RMSE':>12}  {'Final MSE':>10}")
    print(f"  {'-'*65}")
    for m in GP_PRED_METHODS:
        reached = next(
            (n_labeled[i] for i, v in enumerate(results[m]["rmse"]) if v <= target), None
        )
        lbl = f"{reached:3d}" if reached is not None else "N/A"
        print(f"  {DISPLAY[m]:<28}  {lbl:>10}  "
              f"{results[m]['rmse'][-1]:>12.3f}  {results[m]['mse'][-1]:>10.4f}")


def save_realistic_results(results: dict) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    csv_path = RESULTS_DIR / "realistic_results.csv"
    metric_keys = ["semantic_score", "non_seed_score", "table_match", "column_coverage"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["n_labeled"]
        for m in REALISTIC_METHODS:
            for mk in metric_keys:
                header.append(f"{DISPLAY[m]}_{mk}")
        writer.writerow(header)
        for i, n in enumerate(results["n_labeled"]):
            row = [n]
            for m in REALISTIC_METHODS:
                for mk in metric_keys:
                    row.append(f"{results[m][i].get(mk, 0.0):.4f}")
            writer.writerow(row)
    print(f"Saved: {csv_path}")


def plot_realistic(results: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns = results["n_labeled"]
    colors = {"random": "#aaaaaa", "proposed": "#2266cc"}
    markers = {"random": "s", "proposed": "o"}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for m in REALISTIC_METHODS:
        sem    = [r["semantic_score"]          for r in results[m]]
        ns_sc  = [r.get("non_seed_score", 0.0) for r in results[m]]
        axes[0].plot(ns, sem,   label=DISPLAY[m], color=colors[m],
                     marker=markers[m], markersize=4)
        axes[1].plot(ns, ns_sc, label=DISPLAY[m], color=colors[m],
                     marker=markers[m], markersize=4)

    for ax, title in zip(axes, ["SemanticScore (all domains)", "Non-Seed Domain Score"]):
        ax.set_xlabel("Labeled examples")
        ax.set_ylabel("Score")
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle(
        "Realistic GP Experiment: LLM-Scored Labels + GP-Guided Acquisition", fontsize=13
    )
    fig.tight_layout()
    out = RESULTS_DIR / "learning_curves_realistic.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def print_realistic_summary(results: dict) -> None:
    print("\nRealistic GP Experiment Summary")
    print(f"  {'Method':<28}  {'Final sem':>10}  {'Final ns':>10}")
    print("  " + "-" * 52)
    for m in REALISTIC_METHODS:
        last = results[m][-1]
        print(f"  {DISPLAY[m]:<28}  {last['semantic_score']:>10.3f}"
              f"  {last.get('non_seed_score', 0.0):>10.3f}")


# ===========================================================================
# ENTRY POINT
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="SHARP: Stratified Heteroscedastic Active Retrieval on a Partitioned manifold."
    )
    parser.add_argument("--sim-only", action="store_true",
                        help="Run only retrieval simulation (no LLM calls)")
    parser.add_argument("--llm-only", action="store_true",
                        help="Skip simulation, re-run LLM evaluation only (requires API key)")
    parser.add_argument("--append", action="store_true",
                        help="Append this LLM run to existing per-query JSON; implies --llm-only")
    parser.add_argument("--realistic", action="store_true",
                        help="Run realistic GP experiment: LLM-scored labels drive GP training")
    parser.add_argument(
        "--db",
        default=os.environ.get("MILVUS_DB_PATH", str(CODE_DIR / "milvus.db")),
        help="Path to Milvus Lite SQLite database (default: ./milvus.db or $MILVUS_DB_PATH)",
    )
    parser.add_argument(
        "--collection",
        default=os.environ.get("MILVUS_COLLECTION", "text2sql_examples"),
        help="Milvus collection name for SQL examples (default: text2sql_examples)",
    )
    parser.add_argument(
        "--ddl-collection",
        default=os.environ.get("MILVUS_DDL_COLLECTION", "text2sql_ddl"),
        help="Milvus collection name for DDL schemas (default: text2sql_ddl)",
    )
    parser.add_argument(
        "--config",
        default=None,
        metavar="PATH",
        help="Path to a JSON domain config file (see example_config.json). "
             "If omitted, domains and test sizes are auto-detected from the DB.",
    )
    args = parser.parse_args()

    configure_milvus(args.db, args.collection, args.ddl_collection)

    rng = np.random.default_rng(RNG_SEED)

    # --- Load data ---
    print("=== Loading training data ===")
    rows = load_training_data()
    all_vecs = np.array([r["vector"] for r in rows], dtype=np.float64)

    # --- Configure domains (auto-detect or from JSON config) ---
    print("\n=== Domain Configuration ===")
    configure_domains(rows, args.config)

    if args.append:
        args.llm_only = True

    # --- Realistic GP experiment (short-circuits the rest) ---
    if args.realistic:
        print("\n=== Realistic GP Experiment ===\n")
        realistic_res = run_realistic_experiment(rows, np.random.default_rng(RNG_SEED))
        print_realistic_summary(realistic_res)
        save_realistic_results(realistic_res)
        plot_realistic(realistic_res)
        print("\nAll results saved to:", RESULTS_DIR)
        sys.exit(0)

    if not args.llm_only:
        # --- Intrinsic dimension ---
        print("\n=== Intrinsic Dimension (Levina-Bickel MLE, k=10) ===")
        sample_idx = np.random.default_rng(0).choice(len(all_vecs), min(200, len(all_vecs)), replace=False)
        d_hat = estimate_intrinsic_dim(all_vecs[sample_idx], k=10)
        print(f"  Ambient d = {all_vecs.shape[1]}   Estimated d_I = {d_hat:.1f}")

        # --- Retrieval simulation ---
        print("\n=== Retrieval Simulation ===\n")
        sim_res = run_retrieval_simulation(rows)
        print_sim_summary(sim_res)
        save_sim_results(sim_res)
        plot_sim(sim_res)

        # --- GP prediction simulation ---
        print("\n=== GP Prediction Simulation ===\n")
        gp_pred_res = run_gp_prediction_simulation(rows, np.random.default_rng(RNG_SEED))
        print_gp_pred_summary(gp_pred_res)
        save_gp_pred_results(gp_pred_res)
        plot_gp_pred(gp_pred_res)

    if args.sim_only:
        print("\nDone (--sim-only).")
        sys.exit(0)

    # --- LLM evaluation ---
    pq_path = RESULTS_DIR / "llm_per_query.json"
    if args.append and pq_path.exists():
        with open(pq_path) as f:
            _existing = json.load(f)
        n_existing_runs = len(_existing["runs"]) if "runs" in _existing else 1
    else:
        n_existing_runs = 0
    llm_seed = RNG_SEED + n_existing_runs
    print(f"\n=== LLM Evaluation (seed={llm_seed}, run #{n_existing_runs}) ===\n")
    llm_res = run_llm_experiment(rows, np.random.default_rng(llm_seed))
    print_llm_summary(llm_res)
    save_llm_results(llm_res, seed=llm_seed, append=args.append)
    plot_llm(llm_res)

    print("\nAll results saved to:", RESULTS_DIR)


if __name__ == "__main__":
    main()
