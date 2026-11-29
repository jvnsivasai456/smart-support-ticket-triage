"""Unit tests for the Streamlit dashboard helper functions and components."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from app import (
    STATUS_ICONS,
    URGENCY_ICONS,
    format_sentiment,
    load_tickets_dataframe,
)
from db.crud import create_ticket
from db.database import initialise_database


class TestAppHelpers:
    def test_format_sentiment_labels(self) -> None:
        """format_sentiment should return appropriate positive, negative, and neutral labels."""
        assert "Positive" in format_sentiment(0.65)
        assert "Negative" in format_sentiment(-0.45)
        assert "Neutral" in format_sentiment(0.0)
        assert "Neutral" in format_sentiment(None)

    def test_badge_mappings_coverage(self) -> None:
        """URGENCY_ICONS and STATUS_ICONS should cover all standard domain values."""
        for u in ("critical", "high", "medium", "low"):
            assert u in URGENCY_ICONS
        for s in ("open", "in_progress", "resolved", "closed"):
            assert s in STATUS_ICONS

    def test_load_tickets_dataframe(self, tmp_path: Path) -> None:
        """load_tickets_dataframe should return a populated DataFrame from SQLite."""
        db_file = tmp_path / "test_app_db.db"
        initialise_database(db_file)

        conn = sqlite3.connect(str(db_file))
        create_ticket(conn, subject="Test App Ticket", body="Body of test ticket", urgency="high")
        conn.close()

        df = load_tickets_dataframe(db_file)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert df.iloc[0]["subject"] == "Test App Ticket"
        assert df.iloc[0]["urgency"] == "high"

    def test_app_module_imports_cleanly(self) -> None:
        """Verify app module imports without syntax or import errors."""
        import app
        assert hasattr(app, "main")
        assert hasattr(app, "render_queue_tab")
        assert hasattr(app, "render_ingest_tab")
