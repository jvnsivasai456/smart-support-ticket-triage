"""
tests/test_eda.py
=================
pytest suite for the Exploratory Data Analysis (EDA) module (Step 4).

Tests:
- load_tickets_dataframe
- compute_category_distribution
- compute_urgency_distribution
- compute_status_distribution
- compute_sentiment_summary
- compute_top_keywords_per_category
- compute_temporal_trends
- Chart generation functions and file outputs
- run_eda end-to-end
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from analysis.eda import (
    load_tickets_dataframe,
    compute_category_distribution,
    compute_urgency_distribution,
    compute_status_distribution,
    compute_sentiment_summary,
    compute_top_keywords_per_category,
    compute_temporal_trends,
    plot_category_distribution,
    plot_urgency_distribution,
    plot_sentiment_by_category,
    plot_tickets_over_time,
    generate_all_eda_charts,
    run_eda,
)
from db.database import initialise_database, get_connection
from db.crud import create_category, create_ticket


@pytest.fixture()
def sample_eda_df() -> pd.DataFrame:
    """Return a representative DataFrame for unit testing EDA functions."""
    return pd.DataFrame([
        {
            "ticket_id": 1,
            "subject": "Double charged on subscription",
            "body": "I was billed twice for my plan.",
            "category_name": "Billing",
            "urgency": "high",
            "status": "open",
            "sentiment_score": -0.65,
            "created_at": pd.Timestamp("2025-01-15 10:00:00"),
        },
        {
            "ticket_id": 2,
            "subject": "Refund received thank you",
            "body": "Thank you for the quick resolution and help.",
            "category_name": "Billing",
            "urgency": "low",
            "status": "resolved",
            "sentiment_score": 0.75,
            "created_at": pd.Timestamp("2025-01-20 12:30:00"),
        },
        {
            "ticket_id": 3,
            "subject": "App crashes on startup",
            "body": "The app terminates immediately after login.",
            "category_name": "Technical",
            "urgency": "critical",
            "status": "open",
            "sentiment_score": -0.40,
            "created_at": pd.Timestamp("2025-02-05 08:15:00"),
        },
        {
            "ticket_id": 4,
            "subject": "Where is my delivery",
            "body": "Tracking number has not updated in five days.",
            "category_name": "Shipping",
            "urgency": "medium",
            "status": "in_progress",
            "sentiment_score": -0.10,
            "created_at": pd.Timestamp("2025-02-10 14:00:00"),
        },
        {
            "ticket_id": 5,
            "subject": "General pricing inquiry",
            "body": "Do you have enterprise discounts available?",
            "category_name": "General Inquiry",
            "urgency": "low",
            "status": "open",
            "sentiment_score": 0.30,
            "created_at": pd.Timestamp("2025-03-01 16:45:00"),
        },
    ])


@pytest.fixture()
def temp_eda_db(tmp_path: Path) -> Path:
    """Create a temporary SQLite DB populated with test categories and tickets."""
    db_file = tmp_path / "test_eda.db"
    initialise_database(db_file)
    conn = get_connection(db_file)
    cat_billing = create_category(conn, "Billing")
    cat_tech = create_category(conn, "Technical")

    create_ticket(
        conn,
        subject="Invoice error",
        body="Wrong amount charged",
        category_id=cat_billing,
        urgency="high",
        status="open",
        sentiment_score=-0.5,
    )
    create_ticket(
        conn,
        subject="Login error",
        body="Cannot authenticate into system",
        category_id=cat_tech,
        urgency="critical",
        status="resolved",
        sentiment_score=-0.2,
    )
    conn.close()
    return db_file


# ===========================================================================
# Distribution and Summary Tests
# ===========================================================================

class TestEdaDistributions:
    def test_compute_category_distribution(self, sample_eda_df: pd.DataFrame) -> None:
        """Category distribution should correctly count tickets per category."""
        dist = compute_category_distribution(sample_eda_df)
        assert dist["Billing"] == 2
        assert dist["Technical"] == 1
        assert dist["Shipping"] == 1
        assert dist["General Inquiry"] == 1

    def test_compute_category_distribution_empty(self) -> None:
        """Empty DataFrame should return an empty Series."""
        empty_df = pd.DataFrame()
        dist = compute_category_distribution(empty_df)
        assert dist.empty

    def test_compute_urgency_distribution(self, sample_eda_df: pd.DataFrame) -> None:
        """Urgency distribution should count occurrences of each urgency level."""
        dist = compute_urgency_distribution(sample_eda_df)
        assert dist["low"] == 2
        assert dist["medium"] == 1
        assert dist["high"] == 1
        assert dist["critical"] == 1

    def test_compute_status_distribution(self, sample_eda_df: pd.DataFrame) -> None:
        """Status distribution should count occurrences of each status."""
        dist = compute_status_distribution(sample_eda_df)
        assert dist["open"] == 3
        assert dist["resolved"] == 1
        assert dist["in_progress"] == 1

    def test_compute_sentiment_summary(self, sample_eda_df: pd.DataFrame) -> None:
        """Sentiment summary should compute mean, median, min, max and category breakdowns."""
        summary = compute_sentiment_summary(sample_eda_df)
        assert "overall_mean" in summary
        assert "overall_median" in summary
        assert "by_category" in summary
        assert "by_urgency" in summary
        # Billing has (-0.65 + 0.75) / 2 = 0.05
        assert summary["by_category"]["Billing"] == 0.05
        assert summary["overall_min"] == -0.65
        assert summary["overall_max"] == 0.75

    def test_compute_sentiment_summary_empty(self) -> None:
        """Empty DataFrame should return clean defaults."""
        summary = compute_sentiment_summary(pd.DataFrame())
        assert summary["overall_mean"] == 0.0
        assert summary["by_category"] == {}

    def test_compute_top_keywords_per_category(self, sample_eda_df: pd.DataFrame) -> None:
        """Keywords function should extract frequent terms per category."""
        keywords = compute_top_keywords_per_category(sample_eda_df, top_n=3)
        assert "Billing" in keywords
        assert "Technical" in keywords
        # Each category keyword list should contain tuples of (word, count)
        assert all(isinstance(t, tuple) and len(t) == 2 for t in keywords["Billing"])

    def test_compute_temporal_trends(self, sample_eda_df: pd.DataFrame) -> None:
        """Temporal trends should aggregate volume and sentiment by month."""
        trend = compute_temporal_trends(sample_eda_df)
        assert not trend.empty
        assert set(trend.columns) == {"year_month", "ticket_count", "mean_sentiment"}
        # Sample spans Jan, Feb, Mar 2025
        assert len(trend) == 3


# ===========================================================================
# Chart Output Tests
# ===========================================================================

class TestChartGeneration:
    def test_plot_category_distribution_creates_file(
        self, sample_eda_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        """Category chart function should save a non-empty PNG file."""
        chart_path = tmp_path / "test_cat.png"
        result_path = plot_category_distribution(sample_eda_df, chart_path)
        assert result_path.exists()
        assert result_path.stat().st_size > 0

    def test_plot_urgency_distribution_creates_file(
        self, sample_eda_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        """Urgency chart function should save a non-empty PNG file."""
        chart_path = tmp_path / "test_urg.png"
        result_path = plot_urgency_distribution(sample_eda_df, chart_path)
        assert result_path.exists()
        assert result_path.stat().st_size > 0

    def test_plot_sentiment_by_category_creates_file(
        self, sample_eda_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        """Sentiment chart function should save a non-empty PNG file."""
        chart_path = tmp_path / "test_sent.png"
        result_path = plot_sentiment_by_category(sample_eda_df, chart_path)
        assert result_path.exists()
        assert result_path.stat().st_size > 0

    def test_plot_tickets_over_time_creates_file(
        self, sample_eda_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        """Timeline chart function should save a non-empty PNG file."""
        chart_path = tmp_path / "test_time.png"
        result_path = plot_tickets_over_time(sample_eda_df, chart_path)
        assert result_path.exists()
        assert result_path.stat().st_size > 0

    def test_generate_all_eda_charts(
        self, sample_eda_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        """generate_all_eda_charts should create all 4 standard charts."""
        charts = generate_all_eda_charts(sample_eda_df, tmp_path)
        assert len(charts) == 4
        for name, path in charts.items():
            assert Path(path).exists()
            assert Path(path).stat().st_size > 0


# ===========================================================================
# End-to-End Database Integration Tests
# ===========================================================================

class TestEdaIntegration:
    def test_load_tickets_dataframe(self, temp_eda_db: Path) -> None:
        """load_tickets_dataframe should load records from SQLite."""
        df = load_tickets_dataframe(temp_eda_db)
        assert len(df) == 2
        assert "category_name" in df.columns
        assert set(df["category_name"]) == {"Billing", "Technical"}

    def test_run_eda_end_to_end(self, temp_eda_db: Path, tmp_path: Path) -> None:
        """run_eda should process DB records and produce metrics and charts."""
        charts_dir = tmp_path / "charts"
        metrics = run_eda(temp_eda_db, charts_dir)

        assert metrics["total_tickets"] == 2
        assert metrics["category_distribution"]["Billing"] == 1
        assert metrics["category_distribution"]["Technical"] == 1
        assert len(metrics["charts"]) == 4
        for p in metrics["charts"].values():
            assert Path(p).exists()

    def test_run_eda_empty_db(self, tmp_path: Path) -> None:
        """run_eda on an empty database should handle gracefully without crashing."""
        empty_db = tmp_path / "empty.db"
        initialise_database(empty_db)
        metrics = run_eda(empty_db, tmp_path / "charts")
        assert metrics["total_tickets"] == 0
        assert metrics["charts"] == {}
