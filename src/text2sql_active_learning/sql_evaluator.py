# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Standalone SQL semantic evaluator for the active-learning paper experiments.

Mirrors the logic of SQLCorrectnessEvaluator.compute_metrics() from the TTYSC
backend (talk-to-supply-chain-backend/src/talk_to_supply_chain/functions/sql_evaluator_fn.py)
without requiring the full backend stack.

Key improvements over the heuristic in simulation.py:
  - CTE-aware table extraction (CTEs are excluded from the table set, matching
    backend behavior)
  - Best-of-two column alias strategies: tries both expression-based and alias-based
    matching and takes the higher score, exactly as the backend does
  - Produces (table_match, column_coverage, details) matching compute_metrics() contract

Primary metric reported in the paper:
  semantic_score = (0.3 + 0.7 * column_coverage) if table_match else (0.2 * column_coverage)
  This matches the production scoring formula used in the TTYSC evaluation pipeline.
"""

from __future__ import annotations

import logging
import re

import sqlglot
from sqlglot import exp

logger = logging.getLogger(__name__)
logging.getLogger("sqlglot").setLevel(logging.ERROR)

SQL_DIALECT = "databricks"


def _parse_sql(sql_query: str, dialect: str = SQL_DIALECT):
    try:
        return sqlglot.parse_one(sql_query, dialect=dialect)
    except Exception:
        return None


def extract_tables(sql_query: str, case_sensitive: bool = False) -> set[str]:
    """
    Extract real table names from a SQL query, excluding CTE-defined names.

    CTE names (e.g. WITH snap AS (...)) are virtual; including them produces
    false table-match failures when queries use different CTE names but query
    the same underlying tables.
    """
    tables: set[str] = set()
    parsed = _parse_sql(sql_query)
    if parsed is None and "[" in sql_query:
        parsed = _parse_sql(sql_query, dialect="tsql")
    if parsed is None:
        return tables

    cte_names: set[str] = set()
    for cte in parsed.find_all(exp.CTE):
        name = cte.alias
        if name:
            cte_names.add(name if case_sensitive else name.lower())

    for table in parsed.find_all(exp.Table):
        name = table.name
        if name:
            key = name if case_sensitive else name.lower()
            if key not in cte_names:
                tables.add(key)

    return tables


def _extract_select_columns(
    sql_query: str,
    ignore_aliases: bool = True,
    case_sensitive: bool = False,
) -> list[str]:
    """
    Extract column names from the outermost SELECT clause.

    When ignore_aliases=True, aliased expressions expose the underlying column
    name (e.g. SELECT col AS alias -> "col"). When False, the alias is used
    for simple columns.
    """
    columns: list[str] = []
    parsed = _parse_sql(sql_query)
    if parsed is None and "[" in sql_query:
        parsed = _parse_sql(sql_query, dialect="tsql")
    if parsed is None:
        return columns

    if not isinstance(parsed, exp.Select):
        return columns

    for expression in parsed.expressions:
        col_name = None
        if isinstance(expression, exp.Star):
            columns.append("*")
        elif isinstance(expression, exp.Alias):
            if ignore_aliases:
                if isinstance(expression.this, exp.Column):
                    col_name = expression.this.name
                else:
                    col_name = str(expression.this)
            else:
                if isinstance(expression.this, exp.Column):
                    col_name = expression.this.name
                else:
                    col_name = expression.alias
        elif isinstance(expression, exp.Column):
            col_name = expression.name
        else:
            col_name = str(expression)

        if col_name:
            columns.append(col_name if case_sensitive else col_name.lower())

    return columns


def _column_coverage(
    predicted_sql: str,
    ground_truth_sql: str,
    ignore_aliases: bool,
) -> tuple[float, list[str], list[str], set[str], set[str]]:
    pred_cols = _extract_select_columns(predicted_sql, ignore_aliases=ignore_aliases)
    gt_cols = _extract_select_columns(ground_truth_sql, ignore_aliases=ignore_aliases)

    pred_set = set(pred_cols)
    gt_set = set(gt_cols)

    if gt_set:
        covered = gt_set & pred_set
        ratio = len(covered) / len(gt_set)
    else:
        covered = set()
        ratio = 1.0

    return ratio, pred_cols, gt_cols, covered, gt_set


def compute_metrics(
    predicted_sql: str,
    ground_truth_sql: str,
) -> tuple[bool, float, dict]:
    """
    Compute Table Match and Column Coverage for a predicted vs ground-truth SQL pair.

    Mirrors SQLCorrectnessEvaluator.compute_metrics() from the TTYSC backend.

    Returns
    -------
    table_match : bool
        True if the predicted and ground-truth table sets are identical.
    column_coverage : float
        Fraction of ground-truth SELECT columns present in predicted SELECT.
        Takes the best of expression-based and alias-based matching strategies.
    details : dict
        Breakdown for logging/inspection.
    """
    pred_tables = extract_tables(predicted_sql)
    gt_tables = extract_tables(ground_truth_sql)
    table_match = pred_tables == gt_tables

    # Try both alias strategies; keep the higher column coverage
    expr_result = _column_coverage(predicted_sql, ground_truth_sql, ignore_aliases=True)
    alias_result = _column_coverage(predicted_sql, ground_truth_sql, ignore_aliases=False)

    if alias_result[0] >= expr_result[0]:
        column_coverage, pred_cols, gt_cols, covered, gt_set = alias_result
    else:
        column_coverage, pred_cols, gt_cols, covered, gt_set = expr_result

    details = {
        "predicted_tables": sorted(pred_tables),
        "ground_truth_tables": sorted(gt_tables),
        "table_match": table_match,
        "predicted_select_columns": pred_cols,
        "ground_truth_select_columns": gt_cols,
        "column_coverage_ratio": column_coverage,
        "covered_columns": sorted(covered),
        "missing_columns": sorted(gt_set - set(pred_cols)),
    }

    return table_match, column_coverage, details


def semantic_score(predicted_sql: str, ground_truth_sql: str) -> float:
    """
    Combined SQL semantic match score using the production formula:
        score = 0.3 + 0.7 * column_coverage   if table_match
                0.2 * column_coverage           otherwise

    This is the primary metric reported in the paper's empirical section.
    It rewards correct table selection with a 0.3 baseline and penalizes
    wrong-table predictions more severely than column mismatches.
    """
    table_match, column_coverage, _ = compute_metrics(predicted_sql, ground_truth_sql)
    if table_match:
        return 0.3 + 0.7 * column_coverage
    return 0.2 * column_coverage


# ---------------------------------------------------------------------------
# Component Match (Spider-style)
# ---------------------------------------------------------------------------

def _extract_groupby_cols(parsed) -> set[str]:
    group = parsed.find(exp.Group)
    if group is None:
        return set()
    cols: set[str] = set()
    for expr in group.expressions:
        cols.add(expr.name.lower() if isinstance(expr, exp.Column) else str(expr).lower())
    return cols


def _extract_orderby_cols(parsed) -> set[str]:
    order = parsed.find(exp.Order)
    if order is None:
        return set()
    cols: set[str] = set()
    for ordered in order.expressions:
        # exp.Ordered wraps the expression with ASC/DESC; unwrap it
        inner = ordered.this if isinstance(ordered, exp.Ordered) else ordered
        cols.add(inner.name.lower() if isinstance(inner, exp.Column) else str(inner).lower())
    return cols


def _normalize(node) -> str:
    """Stringify a sqlglot node and collapse whitespace for stable comparison."""
    if node is None:
        return ""
    return re.sub(r"\s+", " ", str(node).lower().strip())


def compute_component_match(
    predicted_sql: str,
    ground_truth_sql: str,
) -> dict:
    """
    Spider-style component match between predicted and ground-truth SQL.

    Each component is scored independently:
      - select  : set-match on SELECT column names (best of alias strategies,
                  same logic as compute_metrics)
      - from    : exact set-match on real table names (CTE-aware)
      - groupby : exact set-match on GROUP BY column names
      - orderby : exact set-match on ORDER BY column names (direction ignored)
      - having  : exact string match after whitespace normalisation (conservative)
      - where   : exact string match after whitespace normalisation (conservative)

    Returns
    -------
    dict with keys:
      select_match   : bool
      from_match     : bool
      groupby_match  : bool   (True when both clauses are absent)
      orderby_match  : bool
      having_match   : bool
      where_match    : bool
      component_score: float  — mean of the six binary matches
      details        : dict   — raw extracted values for inspection
    """
    pred_parsed = _parse_sql(predicted_sql)
    gt_parsed   = _parse_sql(ground_truth_sql)

    # --- SELECT ---
    expr_result  = _column_coverage(predicted_sql, ground_truth_sql, ignore_aliases=True)
    alias_result = _column_coverage(predicted_sql, ground_truth_sql, ignore_aliases=False)
    cm, pred_cols, gt_cols, covered, gt_set = (
        alias_result if alias_result[0] >= expr_result[0] else expr_result
    )
    select_match = (cm == 1.0)

    # --- FROM ---
    pred_tables = extract_tables(predicted_sql)
    gt_tables   = extract_tables(ground_truth_sql)
    from_match  = pred_tables == gt_tables

    # --- GROUP BY ---
    pred_gb = _extract_groupby_cols(pred_parsed) if pred_parsed else set()
    gt_gb   = _extract_groupby_cols(gt_parsed)   if gt_parsed   else set()
    groupby_match = pred_gb == gt_gb

    # --- ORDER BY ---
    pred_ob = _extract_orderby_cols(pred_parsed) if pred_parsed else set()
    gt_ob   = _extract_orderby_cols(gt_parsed)   if gt_parsed   else set()
    orderby_match = pred_ob == gt_ob

    # --- HAVING ---
    pred_having = _normalize(pred_parsed.find(exp.Having) if pred_parsed else None)
    gt_having   = _normalize(gt_parsed.find(exp.Having)   if gt_parsed   else None)
    having_match = pred_having == gt_having

    # --- WHERE ---
    pred_where = _normalize(pred_parsed.find(exp.Where) if pred_parsed else None)
    gt_where   = _normalize(gt_parsed.find(exp.Where)   if gt_parsed   else None)
    where_match = pred_where == gt_where

    matches = [select_match, from_match, groupby_match, orderby_match,
               having_match, where_match]
    component_score = sum(matches) / len(matches)

    return {
        "select_match":     select_match,
        "from_match":       from_match,
        "groupby_match":    groupby_match,
        "orderby_match":    orderby_match,
        "having_match":     having_match,
        "where_match":      where_match,
        "component_score":  component_score,
        "details": {
            "pred_select_cols":  pred_cols,
            "gt_select_cols":    list(gt_set),
            "covered_cols":      sorted(covered),
            "pred_tables":       sorted(pred_tables),
            "gt_tables":         sorted(gt_tables),
            "pred_groupby":      sorted(pred_gb),
            "gt_groupby":        sorted(gt_gb),
            "pred_orderby":      sorted(pred_ob),
            "gt_orderby":        sorted(gt_ob),
            "pred_having":       pred_having,
            "gt_having":         gt_having,
            "pred_where":        pred_where,
            "gt_where":          gt_where,
        },
    }
