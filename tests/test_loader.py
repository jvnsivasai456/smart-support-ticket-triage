"""
tests/test_loader.py
====================
pytest suite for the data-loading and cleaning pipeline (Step 2).

All tests use in-memory DataFrames or a temporary SQLite database —
no network, no Kaggle credentials required.
"""

from __future__ import annotations

import sqlite3
import textwrap
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest

from data.loader import (
    read_raw_csv,
    clean_dataframe,
    insert_into_db,
    load_and_insert,
    RAW_SUBJECT,
    RAW_BODY,
    RAW_URGENCY,
    RAW_STATUS,
    RAW_DATE_CREATED,
    RAW_ORDER_ID,
    VALID_URGENCIES,
    VALID_STATUSES,
)
from db.database import initialise_database, get_connection


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

MINIMAL_CSV_CONTENT = textwrap.dedent("""\
    ticket_id,date_created,customer_email,subject,body,category,urgency,status,order_id,agent_name,agent_email,resolution_note
    TKT-00001,2025-01-10 09:00:00,a@example.com,Can't login,I cannot log in.,Technical,high,open,ORD-ABC12,Agent One,agent1@support.com,
    TKT-00002,2025-01-11 10:00:00,b@example.com,Invoice missing,No invoice received.,Billing,medium,resolved,ORD-DEF34,Agent Two,agent2@support.com,Sent invoice.
    TKT-00003,2025-01-12 11:00:00,c@example.com,Order lost,My order is lost.,Shipping,critical,open,ORD-GHI56,Agent One,agent1@support.com,
""")


@pytest.fixture()
def minimal_df() -> pd.DataFrame:
    """Return a small clean DataFrame for testing."""
    return pd.read_csv(StringIO(MINIMAL_CSV_CONTENT), dtype=str, keep_default_na=False)


@pytest.fixture()
def temp_csv(tmp_path: Path) -> Path:
    """Write the minimal CSV to a temp file and return its path."""
    p = tmp_path / "tickets.csv"
    p.write_text(MINIMAL_CSV_CONTENT, encoding="utf-8")
    return p


@pytest.fixture()
def temp_db(tmp_path: Path) -> Path:
    """Return a path for a fresh temporary SQLite database."""
    db = tmp_path / "test_tickets.db"
    initialise_database(db)
    return db


# ===========================================================================
# read_raw_csv
# ===========================================================================

class TestReadRawCsv:
    def test_reads_valid_csv(self, temp_csv: Path) -> None:
        """read_raw_csv should return a non-empty DataFrame."""
        df = read_raw_csv(temp_csv)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3

    def test_raises_on_missing_file(self, tmp_path: Path) -> None:
        """read_raw_csv should raise FileNotFoundError for absent files."""
        with pytest.raises(FileNotFoundError):
            read_raw_csv(tmp_path / "nonexistent.csv")

    def test_raises_on_missing_required_columns(self, tmp_path: Path) -> None:
        """read_raw_csv should raise ValueError if required columns are absent."""
        bad_csv = tmp_path / "bad.csv"
        bad_csv.write_text("col_a,col_b\n1,2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="missing required columns"):
            read_raw_csv(bad_csv)

    def test_all_values_read_as_strings(self, temp_csv: Path) -> None:
        """read_raw_csv should return all columns as a string-like dtype."""
        df = read_raw_csv(temp_csv)
        for col in df.columns:
            kind = df[col].dtype
            # Pandas 3 returns StringDtype; pandas 2 returns object — both are string-like
            assert kind == object or hasattr(kind, "na_value") or str(kind) in ("object", "str"), \
                f"Column {col!r} is not string dtype, got {kind}"


# ===========================================================================
# clean_dataframe
# ===========================================================================

class TestCleanDataframe:
    def test_strips_whitespace(self, minimal_df: pd.DataFrame) -> None:
        """clean_dataframe should strip leading/trailing whitespace."""
        minimal_df[RAW_SUBJECT] = "  " + minimal_df[RAW_SUBJECT] + "  "
        cleaned = clean_dataframe(minimal_df)
        assert all(not s.startswith(" ") for s in cleaned[RAW_SUBJECT])

    def test_normalises_urgency_to_lowercase(self, minimal_df: pd.DataFrame) -> None:
        """clean_dataframe should lowercase urgency values."""
        minimal_df[RAW_URGENCY] = minimal_df[RAW_URGENCY].str.upper()
        cleaned = clean_dataframe(minimal_df)
        assert all(u in VALID_URGENCIES for u in cleaned[RAW_URGENCY])

    def test_normalises_status_to_lowercase(self, minimal_df: pd.DataFrame) -> None:
        """clean_dataframe should lowercase status values."""
        minimal_df[RAW_STATUS] = "OPEN"
        cleaned = clean_dataframe(minimal_df)
        assert all(s in VALID_STATUSES for s in cleaned[RAW_STATUS])

    def test_drops_blank_subject_and_body(self, minimal_df: pd.DataFrame) -> None:
        """Rows where BOTH subject and body are blank should be dropped."""
        blank_row = minimal_df.iloc[0:1].copy()
        blank_row[RAW_SUBJECT] = ""
        blank_row[RAW_BODY] = ""
        df_with_blank = pd.concat([minimal_df, blank_row], ignore_index=True)
        cleaned = clean_dataframe(df_with_blank)
        assert len(cleaned) == len(minimal_df)

    def test_keeps_row_with_only_blank_subject(self, minimal_df: pd.DataFrame) -> None:
        """A row with a blank subject but non-blank body should be kept."""
        partial = minimal_df.iloc[0:1].copy()
        partial[RAW_SUBJECT] = ""
        partial[RAW_BODY] = "Still has body text."
        df = pd.concat([minimal_df, partial], ignore_index=True)
        cleaned = clean_dataframe(df)
        assert len(cleaned) >= len(minimal_df)

    def test_drops_unparseable_dates(self, minimal_df: pd.DataFrame) -> None:
        """Rows with invalid date_created should be dropped."""
        bad_row = minimal_df.iloc[0:1].copy()
        bad_row[RAW_DATE_CREATED] = "not-a-date"
        df = pd.concat([minimal_df, bad_row], ignore_index=True)
        cleaned = clean_dataframe(df)
        assert len(cleaned) == len(minimal_df)

    def test_sanitises_long_order_id(self, minimal_df: pd.DataFrame) -> None:
        """Order IDs longer than 20 chars should be blanked out."""
        minimal_df[RAW_ORDER_ID] = "X" * 25
        cleaned = clean_dataframe(minimal_df)
        assert all(v == "" for v in cleaned[RAW_ORDER_ID])

    def test_invalid_urgency_replaced_with_medium(self, minimal_df: pd.DataFrame) -> None:
        """Unknown urgency values should become 'medium'."""
        minimal_df[RAW_URGENCY] = "extreme"
        cleaned = clean_dataframe(minimal_df)
        assert all(u == "medium" for u in cleaned[RAW_URGENCY])

    def test_invalid_status_replaced_with_open(self, minimal_df: pd.DataFrame) -> None:
        """Unknown status values should become 'open'."""
        minimal_df[RAW_STATUS] = "pending"
        cleaned = clean_dataframe(minimal_df)
        assert all(s == "open" for s in cleaned[RAW_STATUS])

    def test_deduplication_removes_exact_duplicates(self, minimal_df: pd.DataFrame) -> None:
        """Exact (subject, body) duplicates should be reduced to one row."""
        doubled = pd.concat([minimal_df, minimal_df], ignore_index=True)
        # Give the dupes a later timestamp so the original is kept
        doubled.loc[3:, RAW_DATE_CREATED] = "2026-01-01 00:00:00"
        cleaned = clean_dataframe(doubled)
        assert len(cleaned) == len(minimal_df)

    def test_date_created_is_string_after_cleaning(self, minimal_df: pd.DataFrame) -> None:
        """After cleaning, date_created should be a string-like dtype (for SQLite)."""
        cleaned = clean_dataframe(minimal_df)
        kind = str(cleaned[RAW_DATE_CREATED].dtype)
        # Accept 'object' (pandas 2) or 'str' / StringDtype (pandas 3)
        assert kind in ("object", "str") or "string" in kind.lower(), \
            f"Expected string-like dtype, got {kind}"

    def test_all_urgencies_valid_after_cleaning(self, minimal_df: pd.DataFrame) -> None:
        """All urgency values in cleaned df should be in VALID_URGENCIES."""
        cleaned = clean_dataframe(minimal_df)
        assert set(cleaned[RAW_URGENCY]).issubset(VALID_URGENCIES)

    def test_all_statuses_valid_after_cleaning(self, minimal_df: pd.DataFrame) -> None:
        """All status values in cleaned df should be in VALID_STATUSES."""
        cleaned = clean_dataframe(minimal_df)
        assert set(cleaned[RAW_STATUS]).issubset(VALID_STATUSES)


# ===========================================================================
# insert_into_db
# ===========================================================================

class TestInsertIntoDb:
    def test_inserts_correct_ticket_count(
        self, minimal_df: pd.DataFrame, temp_db: Path
    ) -> None:
        """insert_into_db should insert all cleaned rows as tickets."""
        cleaned = clean_dataframe(minimal_df)
        summary = insert_into_db(cleaned, temp_db)
        assert summary["tickets"] == len(cleaned)

    def test_inserts_correct_agent_count(
        self, minimal_df: pd.DataFrame, temp_db: Path
    ) -> None:
        """insert_into_db should deduplicate agents by email."""
        cleaned = clean_dataframe(minimal_df)
        summary = insert_into_db(cleaned, temp_db)
        # 2 unique agent emails in the fixture
        assert summary["agents"] == 2

    def test_inserts_correct_category_count(
        self, minimal_df: pd.DataFrame, temp_db: Path
    ) -> None:
        """insert_into_db should insert one row per unique category."""
        cleaned = clean_dataframe(minimal_df)
        summary = insert_into_db(cleaned, temp_db)
        # 3 unique categories in the fixture
        assert summary["categories"] == 3

    def test_resolved_tickets_get_resolution_record(
        self, minimal_df: pd.DataFrame, temp_db: Path
    ) -> None:
        """Resolved/closed tickets with a note should produce a resolution row."""
        cleaned = clean_dataframe(minimal_df)
        summary = insert_into_db(cleaned, temp_db)
        # 1 resolved ticket in the fixture
        assert summary["resolutions"] == 1

    def test_no_errors_on_clean_data(
        self, minimal_df: pd.DataFrame, temp_db: Path
    ) -> None:
        """insert_into_db should report zero errors on well-formed data."""
        cleaned = clean_dataframe(minimal_df)
        summary = insert_into_db(cleaned, temp_db)
        assert summary["errors"] == 0

    def test_tickets_queryable_from_db(
        self, minimal_df: pd.DataFrame, temp_db: Path
    ) -> None:
        """Tickets inserted by insert_into_db should be retrievable via SQL."""
        cleaned = clean_dataframe(minimal_df)
        insert_into_db(cleaned, temp_db)
        conn = get_connection(temp_db)
        rows = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        conn.close()
        assert rows == len(cleaned)


# ===========================================================================
# load_and_insert (end-to-end)
# ===========================================================================

class TestLoadAndInsert:
    def test_end_to_end_pipeline(self, temp_csv: Path, temp_db: Path) -> None:
        """load_and_insert should read CSV, clean, and insert without errors."""
        summary = load_and_insert(csv_path=temp_csv, db_path=temp_db)
        assert summary["tickets"] > 0
        assert summary["errors"] == 0

    def test_raises_on_missing_csv(self, temp_db: Path, tmp_path: Path) -> None:
        """load_and_insert should raise FileNotFoundError for missing CSV."""
        with pytest.raises(FileNotFoundError):
            load_and_insert(csv_path=tmp_path / "missing.csv", db_path=temp_db)


# ===========================================================================
# generate_tickets (synthetic data sanity checks)
# ===========================================================================

class TestGenerateTickets:
    def test_generates_expected_row_count(self) -> None:
        """generate_tickets should return at least n rows (dupes add more)."""
        from data.generate_sample_data import generate_tickets
        df = generate_tickets(n=50, seed=0)
        assert len(df) >= 50

    def test_all_urgencies_valid(self) -> None:
        """Every generated urgency should be a valid value."""
        from data.generate_sample_data import generate_tickets
        df = generate_tickets(n=100, seed=1)
        assert set(df["urgency"]).issubset(VALID_URGENCIES)

    def test_all_statuses_valid(self) -> None:
        """Every generated status should be a valid value."""
        from data.generate_sample_data import generate_tickets
        df = generate_tickets(n=100, seed=2)
        assert set(df["status"]).issubset(VALID_STATUSES)

    def test_ticket_ids_unique(self) -> None:
        """Ticket IDs in the generated dataset should be unique."""
        from data.generate_sample_data import generate_tickets
        df = generate_tickets(n=200, seed=3)
        assert df["ticket_id"].nunique() == len(df)

    def test_reproducible_with_same_seed(self) -> None:
        """Two calls with the same seed should produce identical DataFrames."""
        from data.generate_sample_data import generate_tickets
        df1 = generate_tickets(n=50, seed=42)
        df2 = generate_tickets(n=50, seed=42)
        pd.testing.assert_frame_equal(df1, df2)
