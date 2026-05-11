# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
estimate_noise_prior.py — Pre-compute heteroscedastic noise priors σ²(x).

Rather than estimating σ²(x) from GP epistemic variance (which conflates
aleatoric and epistemic uncertainty), we measure the LLM's self-consistency
on each pool query at 0-shot (schema + question, no few-shot examples).

Algorithm
---------
1. Load pool embeddings from Milvus; hold out the same test split as the
   main experiment.
2. PCA-30 reduce pool embeddings (same transform as run_experiment.py).
3. Spectral-cluster pool into N_CLUSTERS clusters on the k-NN affinity graph.
4. For each cluster, randomly sample N_SAMPLE points.
5. For each sampled point, call the LLM M_RUNS times at temperature T=0.7
   with NO few-shot examples.  Measure the mean pairwise normalised edit
   distance across the M generated SQLs (syntactic diversity).  Using
   SemanticScore vs. ground truth is unreliable here: a 0-shot LLM that
   confidently produces the same *wrong* SQL gives near-zero score variance
   even for structurally hard queries.  Syntactic diversity is ground-truth-
   free and correctly signals when the model is structurally uncertain.
6. Per-point diversity: mean pairwise normalised edit distance ∈ [0, 1].
   Cluster σ²: mean of per-point diversities (not pooled, to avoid confounding
   f(x) variation across queries with within-query LLM stochasticity).
7. Assign each pool point its cluster σ², clamp to [σ²_min, ∞).
8. Save results/noise_prior.json.

Usage
-----
    export NGC_API_KEY=...
    python estimate_noise_prior.py --db /path/to/milvus.db [--clusters 30] [--samples 5] [--runs 5]

Total LLM calls: N_CLUSTERS × N_SAMPLE × M_RUNS  (default: 30 × 5 × 5 = 750)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path.cwd() / ".env")
except ImportError:
    pass

import numpy as np
from sklearn.cluster import SpectralClustering
from sklearn.decomposition import PCA

CODE_DIR    = Path.cwd()
RESULTS_DIR = CODE_DIR / "results"

# Mirror constants from run_experiment.py
NOISE_MIN      = 0.03
NOISE_SCALE    = 0.5
PCA_COMPONENTS = 30
SEED_SIZE      = 5

# Populated by _configure_domains() at runtime
SEED_DOMAIN:    str            = ""
SIM_TEST_SIZES: dict[str, int] = {}


def _configure_domains(rows: list[dict], config_path: str | None = None) -> None:
    """Mirror of run_experiment.configure_domains — same auto-detect logic."""
    global SEED_DOMAIN, SIM_TEST_SIZES
    import json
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

    SEED_DOMAIN    = cfg.get("seed_domain", max(domain_counts, key=domain_counts.get))
    SIM_TEST_SIZES = cfg.get(
        "sim_test_sizes",
        {d: _auto_test_size(domain_counts[d]) for d in all_domains},
    )
    print(f"  Seed domain: {SEED_DOMAIN} | Domains: {all_domains}")

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
LLM_MODEL    = os.environ.get("LLM_MODEL", "meta/llama-3.1-70b-instruct")
LLM_WORKERS  = 8

_SYSTEM_0SHOT = (
    "You are a SQL generation assistant. "
    "Given a natural language question, output only the SQL query with no explanation."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_rows(milvus_db: str, collection: str) -> list[dict]:
    tmp = "/tmp/milvus_noise_prior.db"
    shutil.copy2(milvus_db, tmp)
    from pymilvus import MilvusClient
    client = MilvusClient(tmp)
    rows = client.query(
        collection_name=collection,
        output_fields=["id", "text", "sql", "analysis", "vector"],
        limit=500,
    )
    print(f"Loaded {len(rows)} rows from Milvus.")
    return rows


def _build_splits(rows: list[dict], rng: np.random.Generator) -> tuple[list[int], list[int]]:
    """Return (seed_idx, pool_idx) using the same logic as run_experiment.py."""
    by_domain: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_domain.setdefault(r["analysis"], []).append(i)

    remaining: dict[str, list[int]] = {}
    for domain, idxs in by_domain.items():
        n_test = SIM_TEST_SIZES.get(domain, 0)
        shuf = rng.permutation(idxs).tolist()
        remaining[domain] = shuf[n_test:]

    seed_cands = remaining[SEED_DOMAIN]
    seed_idx   = seed_cands[:SEED_SIZE]
    remaining[SEED_DOMAIN] = seed_cands[SEED_SIZE:]

    pool_idx = [i for idxs in remaining.values() for i in idxs]
    return seed_idx, pool_idx


def _pca_reduce(all_vectors: np.ndarray, n_comp: int) -> np.ndarray:
    n = min(n_comp, all_vectors.shape[0] - 1, all_vectors.shape[1])
    pca = PCA(n_components=n, random_state=42)
    return pca.fit_transform(all_vectors)


def _spectral_cluster(X: np.ndarray, n_clusters: int) -> np.ndarray:
    n_nbrs = min(10, len(X) - 1)
    sc = SpectralClustering(
        n_clusters=n_clusters,
        affinity="nearest_neighbors",
        n_neighbors=n_nbrs,
        assign_labels="kmeans",
        random_state=42,
        n_jobs=-1,
    )
    return sc.fit_predict(X).astype(int)


def _make_client():
    from openai import OpenAI
    key = os.environ.get("NGC_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise EnvironmentError(
            "Set NGC_API_KEY (NVIDIA API) or OPENAI_API_KEY before running noise estimation."
        )
    return OpenAI(base_url=LLM_BASE_URL, api_key=key)


def _extract_sql(text: str) -> str:
    md = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return md.group(1).strip() if md else text.strip()


def _sql_diversity(sqls: list[str]) -> float:
    """Mean pairwise normalised edit distance across a list of SQL strings.

    Uses difflib.SequenceMatcher (stdlib) so there is no extra dependency.
    Returns 0.0 for a singleton or all-identical list; approaches 1.0 when
    every pair of strings is completely different.
    """
    import difflib
    n = len(sqls)
    if n < 2:
        return 0.0
    total, count = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            ratio = difflib.SequenceMatcher(None, sqls[i], sqls[j]).ratio()
            total += 1.0 - ratio   # normalised edit distance
            count += 1
    return total / count


def _generate_sql_0shot(client, question: str, temperature: float = 0.7) -> str:
    msgs = [
        {"role": "system", "content": _SYSTEM_0SHOT},
        {"role": "user",   "content": f"Question: {question}\nSQL:"},
    ]
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL, messages=msgs,
            temperature=temperature, top_p=0.95, max_tokens=512,
        )
        return _extract_sql(resp.choices[0].message.content or "")
    except Exception as e:
        print(f"  LLM error: {e}")
        return ""


def _estimate_point_variance(
    client, question: str,
    m_runs: int, temperature: float,
) -> float:
    """Run the LLM m_runs times and return mean pairwise SQL edit distance."""
    sqls = [_generate_sql_0shot(client, question, temperature) for _ in range(m_runs)]
    return _sql_diversity(sqls)


# ---------------------------------------------------------------------------
# Main estimation routine
# ---------------------------------------------------------------------------

def estimate_noise_prior(
    milvus_db: str,
    collection: str,
    config_path: str | None = None,
    n_clusters: int = 30,
    n_sample: int   = 5,
    m_runs: int     = 5,
    temperature: float = 0.7,
    rng_seed: int   = 42,
) -> dict:
    rng = np.random.default_rng(rng_seed)

    rows = _load_rows(milvus_db, collection)
    _configure_domains(rows, config_path)
    seed_idx, pool_idx = _build_splits(rows, rng)

    all_vecs  = np.array([r["vector"] for r in rows], dtype=np.float64)
    pool_vecs = all_vecs[pool_idx]

    print(f"Pool size: {len(pool_idx)} | Clusters: {n_clusters} | "
          f"Samples/cluster: {n_sample} | LLM runs/point: {m_runs}")
    print(f"Total LLM calls: {n_clusters * n_sample * m_runs}")

    # PCA-30 in pool space (no labeled data yet — we're pre-experiment)
    X_pool = _pca_reduce(pool_vecs, PCA_COMPONENTS)

    # Spectral clustering
    print("Clustering pool embeddings...")
    cluster_labels = _spectral_cluster(X_pool, n_clusters)
    clusters: dict[int, list[int]] = {}
    for loc, c in enumerate(cluster_labels):
        clusters.setdefault(int(c), []).append(loc)

    # Sample n_sample points per cluster
    sampled: dict[int, list[int]] = {}
    for cid, locs in clusters.items():
        k = min(n_sample, len(locs))
        sampled[cid] = rng.choice(locs, size=k, replace=False).tolist()

    total_sampled = sum(len(v) for v in sampled.values())
    print(f"Sampled {total_sampled} points across {len(sampled)} clusters.")

    client = _make_client()

    # Estimate per-point variance in parallel
    tasks: list[tuple[int, int]] = [
        (cid, loc)
        for cid, locs in sampled.items()
        for loc in locs
    ]

    point_var: dict[int, float] = {}  # local_pool_idx → variance

    def _run(args):
        cid, loc = args
        pool_row_idx = pool_idx[loc]
        q   = rows[pool_row_idx]["text"]
        var = _estimate_point_variance(client, q, m_runs, temperature)
        return cid, loc, var

    print(f"Running {len(tasks)} LLM estimation tasks (workers={LLM_WORKERS})...")
    completed = 0
    with ThreadPoolExecutor(max_workers=LLM_WORKERS) as executor:
        futures = {executor.submit(_run, t): t for t in tasks}
        for fut in as_completed(futures):
            cid, loc, var = fut.result()
            point_var[loc] = var
            completed += 1
            if completed % 10 == 0 or completed == len(tasks):
                print(f"  {completed}/{len(tasks)} done")

    # Cluster σ² = mean of per-point variances (not pooled)
    cluster_sigma2: dict[int, float] = {}
    for cid, locs in sampled.items():
        vars_ = [point_var[loc] for loc in locs if loc in point_var]
        cluster_sigma2[cid] = float(np.mean(vars_)) if vars_ else 0.0

    print("\nCluster σ² estimates:")
    for cid in sorted(cluster_sigma2):
        n_pts = len(clusters[cid])
        print(f"  cluster {cid:2d}: σ²={cluster_sigma2[cid]:.4f}  (n={n_pts})")

    # Assign to every pool point; clamp
    noise_by_pool_loc: dict[int, float] = {}
    for cid, locs in clusters.items():
        raw = cluster_sigma2.get(cid, 0.0)
        sigma2 = float(max(NOISE_MIN, NOISE_SCALE * raw))
        for loc in locs:
            noise_by_pool_loc[loc] = sigma2

    # Build output keyed by original row index (stable across script runs)
    noise_by_row_idx: dict[str, float] = {
        str(pool_idx[loc]): noise_by_pool_loc[loc]
        for loc in range(len(pool_idx))
    }

    result = {
        "noise_by_row_idx": noise_by_row_idx,
        "cluster_sigma2":   {str(k): v for k, v in cluster_sigma2.items()},
        "metadata": {
            "n_clusters":  n_clusters,
            "n_sample":    n_sample,
            "m_runs":      m_runs,
            "temperature": temperature,
            "rng_seed":    rng_seed,
            "pool_size":   len(pool_idx),
            "noise_min":   NOISE_MIN,
            "noise_scale": NOISE_SCALE,
        },
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "noise_prior.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")
    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Pre-compute heteroscedastic noise priors.")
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
        "--config",
        default=None,
        metavar="PATH",
        help="Path to a JSON domain config file (see example_config.json). "
             "If omitted, domains are auto-detected from the DB.",
    )
    parser.add_argument("--clusters", type=int, default=30,
                        help="Number of spectral clusters (default: 30)")
    parser.add_argument("--samples",  type=int, default=5,
                        help="Points sampled per cluster (default: 5)")
    parser.add_argument("--runs",     type=int, default=5,
                        help="LLM runs per sampled point (default: 5)")
    parser.add_argument("--temp",     type=float, default=0.7,
                        help="LLM sampling temperature (default: 0.7)")
    parser.add_argument("--seed",     type=int, default=42)
    args = parser.parse_args()

    estimate_noise_prior(
        milvus_db=args.db,
        collection=args.collection,
        config_path=args.config,
        n_clusters=args.clusters,
        n_sample=args.samples,
        m_runs=args.runs,
        temperature=args.temp,
        rng_seed=args.seed,
    )


if __name__ == "__main__":
    main()
