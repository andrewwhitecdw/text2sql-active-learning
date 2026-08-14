# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from text2sql_active_learning.sql_evaluator import semantic_score


def test_semantic_score_table_match_full_coverage():
    # Correct table + all columns -> 0.3 + 0.7*1.0 = 1.0
    assert semantic_score("SELECT col FROM t1", "SELECT col FROM t1") == 1.0


def test_semantic_score_table_match_no_coverage():
    # Correct table + no columns -> baseline 0.3
    assert semantic_score("SELECT other FROM t1", "SELECT col FROM t1") == 0.3


def test_semantic_score_wrong_table_full_column_coverage():
    # Wrong table + full column overlap -> 0.2 * 1.0 = 0.2
    assert semantic_score("SELECT col FROM t2", "SELECT col FROM t1") == 0.2


def test_semantic_score_wrong_table_no_coverage():
    # Wrong table + no columns -> 0.2 * 0.0 = 0.0
    assert semantic_score("SELECT other FROM t2", "SELECT col FROM t1") == 0.0
