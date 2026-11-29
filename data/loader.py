"""
data/loader.py
==============
Loads the raw support-ticket CSV, validates it, cleans it,
and bulk-inserts all records into the SQLite database.

Cleaning steps applied
----------------------
1. Strip leading/trailing whitespace from all string columns.
2. Normalise ``urgency`` and ``status`` to lowercase.
3. Drop rows missing both ``subject`` and ``body``.
4. Coerce ``date_created`` to ISO-8601; drop unparseable rows.
5. Truncate ``order_id`` values that look malformed (> 20 chars or pure whitespace).
6. Deduplicate on (``subject``, ``body``) keeping the earliest row.
7. Insert categories, agents, and tickets into SQLite via the CRUD layer.

Usage
-----
    from data.loader import load_and_insert
    load_and_insert(csv_path="data/support_tickets_raw.csv")
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Optional

import pandas as pd

from db.database import get_connection, initialise_database, DEFAULT_DB_PATH
from db.crud import (
    create_agent,
    get_category_by_name,
    create_category,
    create_ticket,
    create_resolution,
    get_agent,
    list_agents,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Column name constants (matches generate_sample_data.py output)
# ---------------------------------------------------------------------------
RAW_TICKET_ID      = "ticket_id"
RAW_DATE_CREATED   = "date_created"
RAW_EMAIL          = "customer_email"
RAW_SUBJECT        = "subject"
RAW_BODY           = "body"
RAW_CATEGORY       = "category"
RAW_URGENCY        = "urgency"
RAW_STATUS         = "status"
RAW_ORDER_ID       = "order_id"
RAW_AGENT_NAME     = "agent_name"
RAW_AGENT_EMAIL    = "agent_email"
RAW_RESOLUTION     = "resolution_note"

REQUIRED_COLS: list[str] = [
    RAW_SUBJECT, RAW_BODY, RAW_CATEGORY, RAW_URGENCY, RAW_STATUS,
    RAW_AGENT_NAME, RAW_AGENT_EMAIL,
]

VALID_URGENCIES: set[str] = {"low", "medium", "high", "critical"}
VALID_STATUSES:  set[str] = {"open", "in_progress", "resolved", "closed"}


# ---------------------------------------------------------------------------
# Step 1 — read raw CSV
# ---------------------------------------------------------------------------

def read_raw_csv(csv_path: str | Path) -> pd.DataFrame:
    """Read the raw CSV into a DataFrame with minimal parsing.

    Args:
        csv_path: Path to the CSV file.

    Returns:
        Raw :class:`pandas.DataFrame`.

    Raises:
        FileNotFoundError: If *csv_path* does not exist.
        ValueError: If required columns are missing.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    logger.info("Read %d rows, %d columns from %s", len(df), len(df.columns), path)

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    return df


# ---------------------------------------------------------------------------
# Step 2 — clean
# ---------------------------------------------------------------------------

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning rules and return a cleaned DataFrame.

    Cleaning steps (in order):

    1. Strip whitespace from every string column.
    2. Lowercase ``urgency`` and ``status``.
    3. Drop rows where both ``subject`` and ``body`` are blank.
    4. Parse ``date_created`` → drop rows with unparseable dates.
    5. Sanitise ``order_id`` (blank out malformed values).
    6. Replace invalid ``urgency`` / ``status`` values with defaults.
    7. Deduplicate on (``subject``, ``body``) — keep earliest ``date_created``.

    Args:
        df: Raw DataFrame as returned by :func:`read_raw_csv`.

    Returns:
        Cleaned :class:`pandas.DataFrame` with a reset integer index.
    """
    original_len = len(df)

    # 1 — strip whitespace (pandas 3 uses StringDtype, not object, so include both)
    str_cols = df.select_dtypes(include=["object", "str"]).columns
    df[str_cols] = df[str_cols].apply(lambda s: s.str.strip())
    logger.debug("Stripped whitespace from %d string columns.", len(str_cols))

    # 2 — normalise enumerations
    df[RAW_URGENCY] = df[RAW_URGENCY].str.lower()
    df[RAW_STATUS]  = df[RAW_STATUS].str.lower()

    # 3 — drop rows with no meaningful text
    blank_mask = df[RAW_SUBJECT].eq("") & df[RAW_BODY].eq("")
    dropped_blank = blank_mask.sum()
    df = df[~blank_mask].copy()
    logger.info("Dropped %d rows with blank subject AND body.", dropped_blank)

    # 4 — parse dates
    df[RAW_DATE_CREATED] = pd.to_datetime(
        df[RAW_DATE_CREATED], format="mixed", errors="coerce"
    )
    bad_date_mask = df[RAW_DATE_CREATED].isna()
    dropped_dates = bad_date_mask.sum()
    df = df[~bad_date_mask].copy()
    logger.info("Dropped %d rows with unparseable date_created.", dropped_dates)
    # Reformat as ISO string for SQLite storage
    df[RAW_DATE_CREATED] = df[RAW_DATE_CREATED].dt.strftime("%Y-%m-%d %H:%M:%S")

    # 5 — sanitise order_id
    def _sanitise_order(val: str) -> str:
        if not val or len(val) > 20:
            return ""
        return val

    if RAW_ORDER_ID in df.columns:
        df[RAW_ORDER_ID] = df[RAW_ORDER_ID].apply(_sanitise_order)
    else:
        df[RAW_ORDER_ID] = ""

    # 6 — replace invalid enum values with safe defaults
    df.loc[~df[RAW_URGENCY].isin(VALID_URGENCIES), RAW_URGENCY] = "medium"
    df.loc[~df[RAW_STATUS].isin(VALID_STATUSES),   RAW_STATUS]  = "open"

    # 7 — deduplicate on (subject, body); keep earliest created_at
    before_dedup = len(df)
    df = (
        df.sort_values(RAW_DATE_CREATED)
          .drop_duplicates(subset=[RAW_SUBJECT, RAW_BODY], keep="first")
          .reset_index(drop=True)
    )
    dropped_dupes = before_dedup - len(df)
    logger.info(
        "Deduplication removed %d rows. Final cleaned count: %d / %d",
        dropped_dupes, len(df), original_len,
    )

    return df


# ---------------------------------------------------------------------------
# Step 3 — insert into SQLite
# ---------------------------------------------------------------------------

def _get_or_create_category(conn: sqlite3.Connection, name: str) -> int:
    """Return the category_id for *name*, creating the row if absent.

    Args:
        conn: Open database connection.
        name: Category name.

    Returns:
        ``category_id`` integer.
    """
    row = get_category_by_name(conn, name)
    if row:
        return row["category_id"]
    return create_category(conn, name)


def _get_or_create_agent(
    conn: sqlite3.Connection, name: str, email: str
) -> int:
    """Return the agent_id for *email*, creating the row if absent.

    Args:
        conn: Open database connection.
        name: Agent display name.
        email: Unique agent e-mail.

    Returns:
        ``agent_id`` integer.
    """
    for agent in list_agents(conn):
        if agent["email"] == email:
            return agent["agent_id"]
    return create_agent(conn, name, email)


def insert_into_db(
    df: pd.DataFrame,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, int]:
    """Bulk-insert cleaned ticket data into the SQLite database.

    For each row the function:
    * Upserts the category.
    * Upserts the agent.
    * Inserts the ticket.
    * If status is ``resolved`` or ``closed``, inserts a resolution record.

    Args:
        df: Cleaned DataFrame from :func:`clean_dataframe`.
        db_path: Path to the SQLite database.

    Returns:
        A summary dict with keys ``tickets``, ``categories``, ``agents``,
        ``resolutions``, ``errors``.
    """
    initialise_database(db_path)
    conn = get_connection(db_path)

    counters = {"tickets": 0, "categories": 0, "agents": 0, "resolutions": 0, "errors": 0}
    _cat_cache: dict[str, int] = {}
    _agent_cache: dict[str, int] = {}

    for _, row in df.iterrows():
        try:
            # Category
            cat_name = row[RAW_CATEGORY] or "General Inquiry"
            if cat_name not in _cat_cache:
                cat_id = _get_or_create_category(conn, cat_name)
                _cat_cache[cat_name] = cat_id
                counters["categories"] += 1
            cat_id = _cat_cache[cat_name]

            # Agent
            agent_email = row[RAW_AGENT_EMAIL]
            if agent_email not in _agent_cache:
                agent_id = _get_or_create_agent(conn, row[RAW_AGENT_NAME], agent_email)
                _agent_cache[agent_email] = agent_id
                counters["agents"] += 1
            agent_id = _agent_cache[agent_email]

            # Ticket
            ticket_id = create_ticket(
                conn,
                subject=row[RAW_SUBJECT],
                body=row[RAW_BODY],
                customer_email=row.get(RAW_EMAIL, "") or None,
                order_id=row.get(RAW_ORDER_ID, "") or None,
                category_id=cat_id,
                urgency=row[RAW_URGENCY],
                status=row[RAW_STATUS],
                assigned_agent=agent_id,
            )
            counters["tickets"] += 1

            # Resolution
            status = row[RAW_STATUS]
            note = row.get(RAW_RESOLUTION, "")
            if status in ("resolved", "closed") and note:
                create_resolution(conn, ticket_id, resolution_note=note, agent_id=agent_id)
                counters["resolutions"] += 1

        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipped row due to error: %s", exc)
            counters["errors"] += 1

    conn.close()
    logger.info(
        "Inserted — tickets:%d categories:%d agents:%d resolutions:%d errors:%d",
        counters["tickets"], counters["categories"],
        counters["agents"], counters["resolutions"], counters["errors"],
    )
    return counters


# ---------------------------------------------------------------------------
# Public convenience function
# ---------------------------------------------------------------------------

def load_and_insert(
    csv_path: str | Path = Path(__file__).parent / "support_tickets_raw.csv",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, int]:
    """End-to-end: read CSV → clean → insert into SQLite.

    Args:
        csv_path: Path to the raw CSV file.
        db_path: Path to the SQLite database.

    Returns:
        Insertion summary dict (see :func:`insert_into_db`).
    """
    df_raw = read_raw_csv(csv_path)
    df_clean = clean_dataframe(df_raw)
    return insert_into_db(df_clean, db_path)
