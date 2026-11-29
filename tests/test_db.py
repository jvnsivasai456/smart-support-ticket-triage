"""
tests/test_db.py
================
pytest suite for the database layer (Step 1).

Each test uses an **in-memory SQLite database** so there is no disk I/O
and tests are fully isolated from each other via the ``db_conn`` fixture.
"""

from __future__ import annotations

import sqlite3
import pytest

from db.database import initialise_database, get_connection
from db.crud import (
    # agents
    create_agent, get_agent, list_agents, update_agent, delete_agent,
    # categories
    create_category, get_category, get_category_by_name, list_categories, delete_category,
    # tickets
    create_ticket, get_ticket, list_tickets, update_ticket, delete_ticket,
    # resolutions
    create_resolution, get_resolution, list_resolutions, delete_resolution,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def db_conn():
    """Yield a fresh in-memory SQLite connection with schema applied."""
    conn = get_connection(":memory:")
    initialise_database.__wrapped__ = None  # hint for coverage tools
    # Manually apply schema to in-memory DB
    from pathlib import Path
    schema_sql = (Path(__file__).parent.parent / "db" / "schema.sql").read_text()
    conn.executescript(schema_sql)
    yield conn
    conn.close()


# ===========================================================================
# Agent CRUD
# ===========================================================================

class TestAgentCRUD:
    def test_create_agent_returns_id(self, db_conn: sqlite3.Connection) -> None:
        """create_agent should return a positive integer ID."""
        agent_id = create_agent(db_conn, "Alice", "alice@example.com", "Support")
        assert isinstance(agent_id, int)
        assert agent_id > 0

    def test_get_agent_round_trip(self, db_conn: sqlite3.Connection) -> None:
        """get_agent should return the row just inserted."""
        agent_id = create_agent(db_conn, "Bob", "bob@example.com")
        row = get_agent(db_conn, agent_id)
        assert row is not None
        assert row["name"] == "Bob"
        assert row["email"] == "bob@example.com"
        assert row["department"] is None

    def test_get_agent_missing_returns_none(self, db_conn: sqlite3.Connection) -> None:
        """get_agent with unknown ID should return None."""
        assert get_agent(db_conn, 99999) is None

    def test_list_agents(self, db_conn: sqlite3.Connection) -> None:
        """list_agents should return all inserted agents."""
        create_agent(db_conn, "Charlie", "charlie@example.com")
        create_agent(db_conn, "Diana", "diana@example.com")
        agents = list_agents(db_conn)
        names = [a["name"] for a in agents]
        assert "Charlie" in names
        assert "Diana" in names

    def test_update_agent_name(self, db_conn: sqlite3.Connection) -> None:
        """update_agent should change the name field."""
        agent_id = create_agent(db_conn, "Eve", "eve@example.com")
        result = update_agent(db_conn, agent_id, name="Eve Updated")
        assert result is True
        assert get_agent(db_conn, agent_id)["name"] == "Eve Updated"

    def test_update_agent_no_fields_returns_false(self, db_conn: sqlite3.Connection) -> None:
        """update_agent with no changes should return False."""
        agent_id = create_agent(db_conn, "Frank", "frank@example.com")
        assert update_agent(db_conn, agent_id) is False

    def test_delete_agent(self, db_conn: sqlite3.Connection) -> None:
        """delete_agent should remove the row."""
        agent_id = create_agent(db_conn, "Grace", "grace@example.com")
        assert delete_agent(db_conn, agent_id) is True
        assert get_agent(db_conn, agent_id) is None

    def test_delete_agent_missing_returns_false(self, db_conn: sqlite3.Connection) -> None:
        """delete_agent on unknown ID should return False."""
        assert delete_agent(db_conn, 99999) is False

    def test_duplicate_email_raises(self, db_conn: sqlite3.Connection) -> None:
        """Inserting two agents with the same email should raise IntegrityError."""
        create_agent(db_conn, "Hank", "hank@example.com")
        with pytest.raises(sqlite3.IntegrityError):
            create_agent(db_conn, "Hank2", "hank@example.com")


# ===========================================================================
# Category CRUD
# ===========================================================================

class TestCategoryCRUD:
    def test_create_and_get_category(self, db_conn: sqlite3.Connection) -> None:
        """create_category then get_category should round-trip correctly."""
        cat_id = create_category(db_conn, "Billing", "All billing issues")
        row = get_category(db_conn, cat_id)
        assert row is not None
        assert row["name"] == "Billing"

    def test_get_category_by_name(self, db_conn: sqlite3.Connection) -> None:
        """get_category_by_name should find a row by its unique name."""
        create_category(db_conn, "Technical")
        row = get_category_by_name(db_conn, "Technical")
        assert row is not None
        assert row["name"] == "Technical"

    def test_list_categories(self, db_conn: sqlite3.Connection) -> None:
        """list_categories returns all inserted categories."""
        create_category(db_conn, "Returns")
        create_category(db_conn, "Shipping")
        cats = list_categories(db_conn)
        names = [c["name"] for c in cats]
        assert "Returns" in names
        assert "Shipping" in names

    def test_delete_category(self, db_conn: sqlite3.Connection) -> None:
        """delete_category removes the row."""
        cat_id = create_category(db_conn, "Temp")
        assert delete_category(db_conn, cat_id) is True
        assert get_category(db_conn, cat_id) is None

    def test_duplicate_category_name_raises(self, db_conn: sqlite3.Connection) -> None:
        """Duplicate category names should raise IntegrityError."""
        create_category(db_conn, "Unique")
        with pytest.raises(sqlite3.IntegrityError):
            create_category(db_conn, "Unique")


# ===========================================================================
# Ticket CRUD
# ===========================================================================

class TestTicketCRUD:
    def _make_ticket(self, conn: sqlite3.Connection, **overrides) -> int:
        """Helper: insert a minimal ticket and return its ID."""
        defaults = dict(subject="Test Subject", body="Test body text")
        defaults.update(overrides)
        return create_ticket(conn, **defaults)

    def test_create_ticket_returns_id(self, db_conn: sqlite3.Connection) -> None:
        """create_ticket should return a positive integer."""
        ticket_id = self._make_ticket(db_conn)
        assert isinstance(ticket_id, int)
        assert ticket_id > 0

    def test_get_ticket_round_trip(self, db_conn: sqlite3.Connection) -> None:
        """get_ticket should return the inserted row."""
        ticket_id = self._make_ticket(
            db_conn,
            subject="Order missing",
            body="My order hasn't arrived.",
            customer_email="cust@example.com",
            order_id="ORD-123",
            urgency="high",
        )
        row = get_ticket(db_conn, ticket_id)
        assert row is not None
        assert row["subject"] == "Order missing"
        assert row["urgency"] == "high"
        assert row["order_id"] == "ORD-123"

    def test_get_ticket_missing_returns_none(self, db_conn: sqlite3.Connection) -> None:
        """get_ticket on unknown ID returns None."""
        assert get_ticket(db_conn, 99999) is None

    def test_list_tickets_no_filter(self, db_conn: sqlite3.Connection) -> None:
        """list_tickets with no filter returns all tickets."""
        self._make_ticket(db_conn, subject="T1")
        self._make_ticket(db_conn, subject="T2")
        tickets = list_tickets(db_conn)
        assert len(tickets) >= 2

    def test_list_tickets_filter_urgency(self, db_conn: sqlite3.Connection) -> None:
        """list_tickets filtered by urgency should return only matching rows."""
        self._make_ticket(db_conn, urgency="critical")
        self._make_ticket(db_conn, urgency="low")
        critical = list_tickets(db_conn, urgency="critical")
        assert all(t["urgency"] == "critical" for t in critical)

    def test_update_ticket_status(self, db_conn: sqlite3.Connection) -> None:
        """update_ticket should change the status field."""
        ticket_id = self._make_ticket(db_conn)
        result = update_ticket(db_conn, ticket_id, status="in_progress")
        assert result is True
        assert get_ticket(db_conn, ticket_id)["status"] == "in_progress"

    def test_update_ticket_no_valid_fields(self, db_conn: sqlite3.Connection) -> None:
        """update_ticket with no valid fields should return False."""
        ticket_id = self._make_ticket(db_conn)
        assert update_ticket(db_conn, ticket_id, nonexistent_col="x") is False

    def test_delete_ticket(self, db_conn: sqlite3.Connection) -> None:
        """delete_ticket removes the row."""
        ticket_id = self._make_ticket(db_conn)
        assert delete_ticket(db_conn, ticket_id) is True
        assert get_ticket(db_conn, ticket_id) is None

    def test_delete_ticket_missing_returns_false(self, db_conn: sqlite3.Connection) -> None:
        """delete_ticket on unknown ID returns False."""
        assert delete_ticket(db_conn, 99999) is False

    def test_invalid_urgency_raises(self, db_conn: sqlite3.Connection) -> None:
        """CHECK constraint should reject invalid urgency values."""
        with pytest.raises(sqlite3.IntegrityError):
            create_ticket(db_conn, subject="Bad", body="Bad urgency", urgency="extreme")


# ===========================================================================
# Resolution CRUD
# ===========================================================================

class TestResolutionCRUD:
    def _setup_ticket(self, conn: sqlite3.Connection) -> int:
        return create_ticket(conn, subject="Issue", body="Needs resolution")

    def test_create_resolution_and_flips_status(self, db_conn: sqlite3.Connection) -> None:
        """create_resolution should insert a record and set ticket status to 'resolved'."""
        ticket_id = self._setup_ticket(db_conn)
        res_id = create_resolution(db_conn, ticket_id, resolution_note="Fixed it")
        assert isinstance(res_id, int)
        assert get_ticket(db_conn, ticket_id)["status"] == "resolved"

    def test_get_resolution(self, db_conn: sqlite3.Connection) -> None:
        """get_resolution should return the right record for a ticket."""
        ticket_id = self._setup_ticket(db_conn)
        create_resolution(db_conn, ticket_id, resolution_note="Done")
        res = get_resolution(db_conn, ticket_id)
        assert res is not None
        assert res["resolution_note"] == "Done"

    def test_get_resolution_none_if_missing(self, db_conn: sqlite3.Connection) -> None:
        """get_resolution on a ticket with no resolution returns None."""
        ticket_id = self._setup_ticket(db_conn)
        assert get_resolution(db_conn, ticket_id) is None

    def test_list_resolutions(self, db_conn: sqlite3.Connection) -> None:
        """list_resolutions returns all inserted resolutions."""
        t1 = self._setup_ticket(db_conn)
        t2 = self._setup_ticket(db_conn)
        create_resolution(db_conn, t1)
        create_resolution(db_conn, t2)
        resos = list_resolutions(db_conn)
        assert len(resos) >= 2

    def test_delete_resolution(self, db_conn: sqlite3.Connection) -> None:
        """delete_resolution removes the record."""
        ticket_id = self._setup_ticket(db_conn)
        create_resolution(db_conn, ticket_id)
        res = get_resolution(db_conn, ticket_id)
        assert res is not None
        assert delete_resolution(db_conn, res["resolution_id"]) is True
        assert get_resolution(db_conn, ticket_id) is None

    def test_duplicate_resolution_raises(self, db_conn: sqlite3.Connection) -> None:
        """Creating two resolutions for the same ticket should raise IntegrityError."""
        ticket_id = self._setup_ticket(db_conn)
        create_resolution(db_conn, ticket_id)
        with pytest.raises(sqlite3.IntegrityError):
            create_resolution(db_conn, ticket_id)
