"""
db/crud.py
==========
Create / Read / Update / Delete helpers for every table in the
Smart Customer Support Ticket Triage System database.

Design decisions
----------------
* Every function takes a ``conn`` parameter — no global state.
* Functions return plain ``dict`` objects (converted from ``sqlite3.Row``)
  so callers are not coupled to SQLite internals.
* Logging instead of print statements throughout.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    """Convert a :class:`sqlite3.Row` to a plain dictionary.

    Args:
        row: A SQLite row object, or ``None``.

    Returns:
        A plain :class:`dict`, or ``None`` if *row* is ``None``.
    """
    return dict(row) if row is not None else None


def _rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    """Convert a list of :class:`sqlite3.Row` objects to plain dicts.

    Args:
        rows: Sequence of SQLite row objects.

    Returns:
        List of plain :class:`dict` objects.
    """
    return [dict(r) for r in rows]


# ===========================================================================
# AGENTS
# ===========================================================================

def create_agent(
    conn: sqlite3.Connection,
    name: str,
    email: str,
    department: Optional[str] = None,
) -> int:
    """Insert a new agent and return the generated *agent_id*.

    Args:
        conn: Open database connection.
        name: Full name of the agent.
        email: Unique e-mail address for the agent.
        department: Optional department name.

    Returns:
        The ``agent_id`` of the newly created row.

    Raises:
        sqlite3.IntegrityError: If *email* already exists.
    """
    sql = """
        INSERT INTO agents (name, email, department)
        VALUES (?, ?, ?)
    """
    cur = conn.execute(sql, (name, email, department))
    conn.commit()
    agent_id: int = cur.lastrowid  # type: ignore[assignment]
    logger.info("Created agent id=%d name=%r", agent_id, name)
    return agent_id


def get_agent(conn: sqlite3.Connection, agent_id: int) -> dict[str, Any] | None:
    """Fetch a single agent by primary key.

    Args:
        conn: Open database connection.
        agent_id: Primary key of the agent.

    Returns:
        Agent row as a dict, or ``None`` if not found.
    """
    row = conn.execute(
        "SELECT * FROM agents WHERE agent_id = ?", (agent_id,)
    ).fetchone()
    return _row_to_dict(row)


def list_agents(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return all agents ordered by name.

    Args:
        conn: Open database connection.

    Returns:
        List of agent dicts.
    """
    rows = conn.execute("SELECT * FROM agents ORDER BY name").fetchall()
    return _rows_to_dicts(rows)


def update_agent(
    conn: sqlite3.Connection,
    agent_id: int,
    name: Optional[str] = None,
    department: Optional[str] = None,
) -> bool:
    """Partially update an agent record.

    Args:
        conn: Open database connection.
        agent_id: Primary key of the agent to update.
        name: New name (unchanged if ``None``).
        department: New department (unchanged if ``None``).

    Returns:
        ``True`` if exactly one row was updated, ``False`` otherwise.
    """
    fields: list[str] = []
    values: list[Any] = []
    if name is not None:
        fields.append("name = ?")
        values.append(name)
    if department is not None:
        fields.append("department = ?")
        values.append(department)
    if not fields:
        logger.warning("update_agent called with no changes for id=%d", agent_id)
        return False
    values.append(agent_id)
    sql = f"UPDATE agents SET {', '.join(fields)} WHERE agent_id = ?"
    cur = conn.execute(sql, values)
    conn.commit()
    updated = cur.rowcount == 1
    logger.info("update_agent id=%d updated=%s", agent_id, updated)
    return updated


def delete_agent(conn: sqlite3.Connection, agent_id: int) -> bool:
    """Delete an agent by primary key.

    Args:
        conn: Open database connection.
        agent_id: Primary key of the agent to delete.

    Returns:
        ``True`` if the row was deleted, ``False`` if not found.
    """
    cur = conn.execute("DELETE FROM agents WHERE agent_id = ?", (agent_id,))
    conn.commit()
    deleted = cur.rowcount == 1
    logger.info("delete_agent id=%d deleted=%s", agent_id, deleted)
    return deleted


# ===========================================================================
# CATEGORIES
# ===========================================================================

def create_category(
    conn: sqlite3.Connection,
    name: str,
    description: Optional[str] = None,
) -> int:
    """Insert a ticket category and return its *category_id*.

    Args:
        conn: Open database connection.
        name: Unique category name (e.g. ``"Billing"``).
        description: Optional longer description.

    Returns:
        The ``category_id`` of the new row.

    Raises:
        sqlite3.IntegrityError: If *name* already exists.
    """
    sql = "INSERT INTO categories (name, description) VALUES (?, ?)"
    cur = conn.execute(sql, (name, description))
    conn.commit()
    cat_id: int = cur.lastrowid  # type: ignore[assignment]
    logger.info("Created category id=%d name=%r", cat_id, name)
    return cat_id


def get_category(
    conn: sqlite3.Connection, category_id: int
) -> dict[str, Any] | None:
    """Fetch a single category by primary key.

    Args:
        conn: Open database connection.
        category_id: Primary key of the category.

    Returns:
        Category dict or ``None``.
    """
    row = conn.execute(
        "SELECT * FROM categories WHERE category_id = ?", (category_id,)
    ).fetchone()
    return _row_to_dict(row)


def get_category_by_name(
    conn: sqlite3.Connection, name: str
) -> dict[str, Any] | None:
    """Fetch a category by its unique name.

    Args:
        conn: Open database connection.
        name: Category name to look up (case-sensitive).

    Returns:
        Category dict or ``None``.
    """
    row = conn.execute(
        "SELECT * FROM categories WHERE name = ?", (name,)
    ).fetchone()
    return _row_to_dict(row)


def list_categories(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return all categories ordered by name.

    Args:
        conn: Open database connection.

    Returns:
        List of category dicts.
    """
    rows = conn.execute("SELECT * FROM categories ORDER BY name").fetchall()
    return _rows_to_dicts(rows)


def delete_category(conn: sqlite3.Connection, category_id: int) -> bool:
    """Delete a category; linked tickets will have ``category_id`` set to NULL.

    Args:
        conn: Open database connection.
        category_id: Primary key of the category to delete.

    Returns:
        ``True`` if deleted, ``False`` if not found.
    """
    cur = conn.execute(
        "DELETE FROM categories WHERE category_id = ?", (category_id,)
    )
    conn.commit()
    deleted = cur.rowcount == 1
    logger.info("delete_category id=%d deleted=%s", category_id, deleted)
    return deleted


# ===========================================================================
# TICKETS
# ===========================================================================

def create_ticket(
    conn: sqlite3.Connection,
    subject: str,
    body: str,
    customer_email: Optional[str] = None,
    order_id: Optional[str] = None,
    category_id: Optional[int] = None,
    urgency: str = "medium",
    status: str = "open",
    sentiment_score: Optional[float] = None,
    priority_score: Optional[float] = None,
    duplicate_of: Optional[int] = None,
    assigned_agent: Optional[int] = None,
) -> int:
    """Insert a new support ticket.

    Args:
        conn: Open database connection.
        subject: Short subject line.
        body: Full ticket body text.
        customer_email: Sender e-mail address (optional).
        order_id: Associated order identifier (optional).
        category_id: FK to :class:`categories` (optional).
        urgency: One of ``'low'``, ``'medium'``, ``'high'``, ``'critical'``.
        status: One of ``'open'``, ``'in_progress'``, ``'resolved'``, ``'closed'``.
        sentiment_score: Float in ``[-1.0, 1.0]`` (optional).
        priority_score: Computed priority weight (optional).
        duplicate_of: FK to parent ticket if this is a duplicate (optional).
        assigned_agent: FK to :class:`agents` (optional).

    Returns:
        The ``ticket_id`` of the new row.
    """
    sql = """
        INSERT INTO tickets (
            subject, body, customer_email, order_id,
            category_id, urgency, status,
            sentiment_score, priority_score,
            duplicate_of, assigned_agent
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    cur = conn.execute(
        sql,
        (
            subject, body, customer_email, order_id,
            category_id, urgency, status,
            sentiment_score, priority_score,
            duplicate_of, assigned_agent,
        ),
    )
    conn.commit()
    ticket_id: int = cur.lastrowid  # type: ignore[assignment]
    logger.info("Created ticket id=%d urgency=%s", ticket_id, urgency)
    return ticket_id


def get_ticket(conn: sqlite3.Connection, ticket_id: int) -> dict[str, Any] | None:
    """Fetch a single ticket by primary key.

    Args:
        conn: Open database connection.
        ticket_id: Primary key of the ticket.

    Returns:
        Ticket dict or ``None`` if not found.
    """
    row = conn.execute(
        "SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)
    ).fetchone()
    return _row_to_dict(row)


def list_tickets(
    conn: sqlite3.Connection,
    status: Optional[str] = None,
    urgency: Optional[str] = None,
    category_id: Optional[int] = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    """Return tickets with optional filters, ordered by priority_score DESC.

    Args:
        conn: Open database connection.
        status: Filter by ticket status (optional).
        urgency: Filter by urgency level (optional).
        category_id: Filter by category FK (optional).
        limit: Maximum number of rows to return (default 500).

    Returns:
        List of ticket dicts.
    """
    clauses: list[str] = []
    params: list[Any] = []
    if status:
        clauses.append("status = ?")
        params.append(status)
    if urgency:
        clauses.append("urgency = ?")
        params.append(urgency)
    if category_id is not None:
        clauses.append("category_id = ?")
        params.append(category_id)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    sql = f"""
        SELECT * FROM tickets
        {where}
        ORDER BY priority_score DESC NULLS LAST, created_at DESC
        LIMIT ?
    """
    rows = conn.execute(sql, params).fetchall()
    return _rows_to_dicts(rows)


def update_ticket(
    conn: sqlite3.Connection,
    ticket_id: int,
    **kwargs: Any,
) -> bool:
    """Partially update any column(s) of a ticket.

    Accepted keyword arguments mirror column names:
    ``subject``, ``body``, ``customer_email``, ``order_id``,
    ``category_id``, ``urgency``, ``status``,
    ``sentiment_score``, ``priority_score``,
    ``duplicate_of``, ``assigned_agent``.

    Args:
        conn: Open database connection.
        ticket_id: Primary key of the ticket to update.
        **kwargs: Column-name / new-value pairs.

    Returns:
        ``True`` if one row was updated, ``False`` otherwise.
    """
    allowed = {
        "subject", "body", "customer_email", "order_id",
        "category_id", "urgency", "status",
        "sentiment_score", "priority_score",
        "duplicate_of", "assigned_agent",
    }
    updates = {k: v for k, v in kwargs.items() if k in allowed}
    if not updates:
        logger.warning("update_ticket called with no valid fields for id=%d", ticket_id)
        return False
    fields = ", ".join(f"{k} = ?" for k in updates)
    values = list(updates.values()) + [ticket_id]
    cur = conn.execute(
        f"UPDATE tickets SET {fields} WHERE ticket_id = ?", values
    )
    conn.commit()
    updated = cur.rowcount == 1
    logger.info("update_ticket id=%d updated=%s fields=%s", ticket_id, updated, list(updates))
    return updated


def delete_ticket(conn: sqlite3.Connection, ticket_id: int) -> bool:
    """Delete a ticket (cascades to its resolution record).

    Args:
        conn: Open database connection.
        ticket_id: Primary key of the ticket to delete.

    Returns:
        ``True`` if deleted, ``False`` if not found.
    """
    cur = conn.execute("DELETE FROM tickets WHERE ticket_id = ?", (ticket_id,))
    conn.commit()
    deleted = cur.rowcount == 1
    logger.info("delete_ticket id=%d deleted=%s", ticket_id, deleted)
    return deleted


# ===========================================================================
# RESOLUTIONS
# ===========================================================================

def create_resolution(
    conn: sqlite3.Connection,
    ticket_id: int,
    resolution_note: Optional[str] = None,
    agent_id: Optional[int] = None,
) -> int:
    """Record a resolution for a ticket and set its status to ``'resolved'``.

    Args:
        conn: Open database connection.
        ticket_id: FK to the ticket being resolved.
        resolution_note: Free-text explanation of how the ticket was resolved.
        agent_id: FK to the agent who resolved it (optional).

    Returns:
        The ``resolution_id`` of the new row.

    Raises:
        sqlite3.IntegrityError: If a resolution already exists for *ticket_id*.
    """
    sql = """
        INSERT INTO resolutions (ticket_id, agent_id, resolution_note)
        VALUES (?, ?, ?)
    """
    cur = conn.execute(sql, (ticket_id, agent_id, resolution_note))
    # Also flip the ticket status
    conn.execute(
        "UPDATE tickets SET status = 'resolved' WHERE ticket_id = ?",
        (ticket_id,),
    )
    conn.commit()
    res_id: int = cur.lastrowid  # type: ignore[assignment]
    logger.info("Created resolution id=%d for ticket id=%d", res_id, ticket_id)
    return res_id


def get_resolution(
    conn: sqlite3.Connection, ticket_id: int
) -> dict[str, Any] | None:
    """Fetch the resolution for a given ticket.

    Args:
        conn: Open database connection.
        ticket_id: Ticket whose resolution is requested.

    Returns:
        Resolution dict or ``None``.
    """
    row = conn.execute(
        "SELECT * FROM resolutions WHERE ticket_id = ?", (ticket_id,)
    ).fetchone()
    return _row_to_dict(row)


def list_resolutions(
    conn: sqlite3.Connection, limit: int = 200
) -> list[dict[str, Any]]:
    """Return all resolutions ordered by most recent first.

    Args:
        conn: Open database connection.
        limit: Maximum rows to return (default 200).

    Returns:
        List of resolution dicts.
    """
    rows = conn.execute(
        "SELECT * FROM resolutions ORDER BY resolved_at DESC LIMIT ?", (limit,)
    ).fetchall()
    return _rows_to_dicts(rows)


def delete_resolution(conn: sqlite3.Connection, resolution_id: int) -> bool:
    """Delete a resolution record by its primary key.

    Args:
        conn: Open database connection.
        resolution_id: Primary key of the resolution to delete.

    Returns:
        ``True`` if deleted, ``False`` if not found.
    """
    cur = conn.execute(
        "DELETE FROM resolutions WHERE resolution_id = ?", (resolution_id,)
    )
    conn.commit()
    deleted = cur.rowcount == 1
    logger.info("delete_resolution id=%d deleted=%s", resolution_id, deleted)
    return deleted
