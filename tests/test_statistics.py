"""
tests/test_statistics.py
========================
pytest suite for the SciPy Statistics and Outlier Detection module (Step 8).

Tests:
- compute_contingency_table and compute_cramers_v
- chi_square_test with dependent and independent categorical data
- detect_outliers_zscore with planted extreme anomalies
- detect_outliers_iqr boundary calculations
- detect_ticket_outliers multi-metric inspection
- run_statistical_analysis SQLite integration
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.statistics import (
    chi_square_test,
    compute_contingency_table,
    compute_cramers_v,
    detect_outliers_iqr,
    detect_outliers_zscore,
    detect_ticket_outliers,
    run_statistical_analysis,
)
from db.crud import create_category, create_ticket
from db.database import get_connection, initialise_database


@pytest.fixture()
def sample_contingency_df() -> pd.DataFrame:
    """Return a DataFrame with strong category-to-urgency association."""
    # Billing tickets are all critical/high, General inquiries are all low
    rows = []
    for _ in range(30):
        rows.append({"category_name": "Billing", "urgency": "critical", "status": "open"})
    for _ in range(30):
        rows.append({"category_name": "Billing", "urgency": "high", "status": "open"})
    for _ in range(40):
        rows.append({"category_name": "General Inquiry", "urgency": "low", "status": "resolved"})
    return pd.DataFrame(rows)


@pytest.fixture()
def temp_stats_db(tmp_path: Path) -> Path:
    """Create a temporary SQLite DB populated with tickets for statistical testing."""
    db_file = tmp_path / "test_stats.db"
    initialise_database(db_file)
    conn = get_connection(db_file)

    cat_billing = create_category(conn, "Billing")
    cat_general = create_category(conn, "General")

    # Add sample tickets with varied urgencies and sentiment scores
    for i in range(20):
        create_ticket(
            conn,
            subject=f"Billing issue {i}",
            body="Charged incorrectly on monthly bill",
            category_id=cat_billing,
            urgency="critical" if i % 2 == 0 else "high",
            sentiment_score=-0.8,
            priority_score=60.0,
        )

    for i in range(20):
        create_ticket(
            conn,
            subject=f"General question {i}",
            body="What are the store hours?",
            category_id=cat_general,
            urgency="low",
            sentiment_score=0.4,
            priority_score=15.0,
        )

    # Insert an extreme outlier ticket (unusually long text and priority)
    create_ticket(
        conn,
        subject="Extremely long verbose complaint",
        body="This is an abnormally long ticket text. " * 30,
        category_id=cat_billing,
        urgency="critical",
        sentiment_score=-0.95,
        priority_score=120.0,
    )

    conn.close()
    return db_file


# ===========================================================================
# Chi-Square Tests
# ===========================================================================

class TestChiSquareStatistics:
    def test_compute_contingency_table(self, sample_contingency_df: pd.DataFrame) -> None:
        """compute_contingency_table should produce valid cross-tabulation."""
        table = compute_contingency_table(sample_contingency_df, "category_name", "urgency")
        assert not table.empty
        assert table.loc["Billing", "critical"] == 30
        assert table.loc["General Inquiry", "low"] == 40

    def test_compute_contingency_table_empty(self) -> None:
        """compute_contingency_table on empty DataFrame returns empty DataFrame."""
        assert compute_contingency_table(pd.DataFrame()).empty

    def test_compute_cramers_v(self) -> None:
        """compute_cramers_v should return a float in [0.0, 1.0]."""
        matrix = np.array([[50, 0], [0, 50]])  # Perfect association
        v = compute_cramers_v(matrix)
        assert 0.99 <= v <= 1.0

        zero_matrix = np.zeros((2, 2))
        assert compute_cramers_v(zero_matrix) == 0.0

    def test_chi_square_test_significant(self, sample_contingency_df: pd.DataFrame) -> None:
        """Chi-Square test on dependent data should reject independence (p < 0.05)."""
        res = chi_square_test(sample_contingency_df, "category_name", "urgency")
        assert res["is_significant"] is True
        assert res["p_value"] < 0.05
        assert res["chi2_statistic"] > 0
        assert res["degrees_of_freedom"] > 0
        assert res["cramers_v"] > 0.5

    def test_chi_square_test_insufficient_data(self) -> None:
        """Chi-Square test on dataframe with 1 category should return safe defaults."""
        df_single = pd.DataFrame([{"category_name": "Billing", "urgency": "high"}])
        res = chi_square_test(df_single, "category_name", "urgency")
        assert res["is_significant"] is False
        assert res["chi2_statistic"] == 0.0
        assert res["p_value"] == 1.0


# ===========================================================================
# Outlier Detection Tests
# ===========================================================================

class TestOutlierDetection:
    def test_detect_outliers_zscore(self) -> None:
        """Z-score method should flag extreme values placed beyond 3 standard deviations."""
        # 100 values near 0 and one extreme anomaly at 100.0
        normal_data = [0.0] * 50 + [1.0] * 50
        normal_data.append(100.0)
        s = pd.Series(normal_data)

        mask = detect_outliers_zscore(s, threshold=3.0)
        assert bool(mask.iloc[-1]) is True  # The 100.0 value is an outlier
        assert bool(mask.iloc[0]) is False

    def test_detect_outliers_zscore_empty_or_constant(self) -> None:
        """Series with zero variance or small length should return all False."""
        s_const = pd.Series([5.0, 5.0, 5.0])
        mask = detect_outliers_zscore(s_const)
        assert not mask.any()

    def test_detect_outliers_iqr(self) -> None:
        """IQR method should flag values outside 1.5 * IQR bounds."""
        data = [10, 11, 12, 10, 11, 12, 10, 11, 12, 100]  # 100 is an upper outlier
        s = pd.Series(data)
        mask = detect_outliers_iqr(s, factor=1.5)
        assert bool(mask.iloc[-1]) is True
        assert bool(mask.iloc[0]) is False

    def test_detect_outliers_iqr_empty(self) -> None:
        """IQR on short series should return all False."""
        s = pd.Series([1, 2])
        mask = detect_outliers_iqr(s)
        assert not mask.any()

    def test_detect_ticket_outliers(self) -> None:
        """detect_ticket_outliers should identify length, sentiment, and priority anomalies."""
        df = pd.DataFrame([
            {"ticket_id": 1, "subject": "Short", "body": "Short body", "sentiment_score": 0.0, "priority_score": 20.0},
            {"ticket_id": 2, "subject": "Normal", "body": "Normal body", "sentiment_score": 0.1, "priority_score": 25.0},
            {"ticket_id": 3, "subject": "Normal2", "body": "Normal body 2", "sentiment_score": -0.1, "priority_score": 22.0},
            {"ticket_id": 4, "subject": "Normal3", "body": "Normal body 3", "sentiment_score": 0.05, "priority_score": 24.0},
            {"ticket_id": 5, "subject": "Extreme", "body": "Huge body " * 100, "sentiment_score": -0.99, "priority_score": 250.0},
        ])

        report = detect_ticket_outliers(df, z_threshold=2.0, iqr_factor=1.5)
        assert "length_outliers" in report
        assert "sentiment_outliers" in report
        assert "priority_outliers" in report
        # The extreme ticket (id=5) should be identified in length or priority
        assert 5 in report["length_outliers"]["ticket_ids"] or 5 in report["priority_outliers"]["ticket_ids"]


# ===========================================================================
# Database Integration Tests
# ===========================================================================

class TestStatisticsIntegration:
    def test_run_statistical_analysis(self, temp_stats_db: Path) -> None:
        """run_statistical_analysis should compute chi-square and outlier reports from SQLite."""
        report = run_statistical_analysis(temp_stats_db)
        assert report["total_tickets"] == 41
        assert "chi_square_category_vs_urgency" in report
        assert "chi_square_category_vs_status" in report
        assert "outliers" in report

        chi_res = report["chi_square_category_vs_urgency"]
        assert chi_res["sample_size"] == 41
        assert chi_res["is_significant"] is True  # Billing vs General was structured with strong association

    def test_run_statistical_analysis_empty_db(self, tmp_path: Path) -> None:
        """run_statistical_analysis on empty DB should return safely without error."""
        empty_db = tmp_path / "empty.db"
        initialise_database(empty_db)
        report = run_statistical_analysis(empty_db)
        assert report["total_tickets"] == 0
