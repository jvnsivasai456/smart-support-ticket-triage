"""
db/database.py
==============
SQLite connection factory and schema bootstrapper for the
Smart Customer Support Ticket Triage System.

All public functions accept an optional *conn* parameter so callers
can share a single connection (useful inside transactions and tests).
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Resolve paths relative to this file so the module works regardless of cwd.
_HERE = Path(__file__).parent
SCHEMA_PATH: Path = _HERE / "schema.sql"
DEFAULT_DB_PATH: Path = _HERE / "tickets.db"


# ---------------------------------------------------------------------------
# Connection helpers
# ---------------------------------------------------------------------------

def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Return a SQLite connection with foreign-key support enabled.

    Args:
        db_path: Filesystem path to the SQLite database file.
                 Defaults to ``db/tickets.db`` beside this module.

    Returns:
        An open :class:`sqlite3.Connection` configured with
        ``detect_types=PARSE_DECLTYPES``, ``row_factory=sqlite3.Row``,
        and ``PRAGMA foreign_keys = ON``.
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(
        db_path,
        detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    logger.debug("Opened connection to %s", db_path)
    return conn


def initialise_database(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create all tables (and the update trigger) from *schema.sql*.

    Safe to call repeatedly — uses ``CREATE TABLE IF NOT EXISTS``.

    Args:
        db_path: Path to the target SQLite file.
    """
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        conn.executescript(schema_sql)
    logger.info("Database initialised at %s", db_path)
