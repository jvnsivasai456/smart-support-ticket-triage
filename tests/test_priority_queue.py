"""
tests/test_priority_queue.py
============================
pytest suite for the Heap-based Priority Queue module (Step 7).

Tests:
- calculate_priority_score (urgency, sentiment, age, duplicate penalty)
- TicketPriorityQueue operations (push, pop, peek, pop_batch, to_sorted_list)
- FIFO tie-breaker on equal priorities
- Exception handling on empty queue
- build_queue_from_tickets factory
- update_db_priorities SQLite integration
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from algo.priority_queue import (
    TicketPriorityQueue,
    build_queue_from_tickets,
    calculate_priority_score,
    update_db_priorities,
)
from db.crud import create_category, create_ticket, get_ticket
from db.database import get_connection, initialise_database


@pytest.fixture()
def sample_tickets_list() -> list[dict]:
    """Return a diverse list of sample tickets with varying urgencies and sentiments."""
    now = datetime(2025, 11, 30, 12, 0, 0)
    return [
        {
            "ticket_id": 1,
            "subject": "Minor inquiry",
            "urgency": "low",
            "sentiment_score": 0.5,
            "created_at": now - timedelta(hours=1),
            "duplicate_of": None,
        },
        {
            "ticket_id": 2,
            "subject": "Critical system outage",
            "urgency": "critical",
            "sentiment_score": -0.8,
            "created_at": now - timedelta(hours=2),
            "duplicate_of": None,
        },
        {
            "ticket_id": 3,
            "subject": "Billing issue angry customer",
            "urgency": "high",
            "sentiment_score": -0.9,
            "created_at": now - timedelta(hours=5),
            "duplicate_of": None,
        },
        {
            "ticket_id": 4,
            "subject": "Duplicate report of outage",
            "urgency": "critical",
            "sentiment_score": -0.5,
            "created_at": now - timedelta(hours=1),
            "duplicate_of": 2,  # Duplicate of ticket 2
        },
    ]


@pytest.fixture()
def temp_priority_db(tmp_path: Path) -> Path:
    """Create a temporary SQLite DB populated with tickets."""
    db_file = tmp_path / "test_priority.db"
    initialise_database(db_file)
    conn = get_connection(db_file)

    cat_support = create_category(conn, "General")

    create_ticket(
        conn,
        subject="Password help",
        body="Forgot password",
        category_id=cat_support,
        urgency="low",
        sentiment_score=0.2,
    )
    create_ticket(
        conn,
        subject="Severe crash",
        body="Entire platform is down",
        category_id=cat_support,
        urgency="critical",
        sentiment_score=-0.7,
    )
    create_ticket(
        conn,
        subject="Payment error",
        body="Double charged $100",
        category_id=cat_support,
        urgency="high",
        sentiment_score=-0.4,
    )

    conn.close()
    return db_file


# ===========================================================================
# Priority Score Formula Tests
# ===========================================================================

class TestCalculatePriorityScore:
    def test_higher_urgency_yields_higher_score(self) -> None:
        """Critical urgency should score higher than low urgency with identical sentiment and age."""
        t_crit = {"urgency": "critical", "sentiment_score": 0.0}
        t_low = {"urgency": "low", "sentiment_score": 0.0}

        score_crit = calculate_priority_score(t_crit)
        score_low = calculate_priority_score(t_low)
        assert score_crit > score_low

    def test_negative_sentiment_boosts_score(self) -> None:
        """Negative sentiment should score higher than positive sentiment for the same urgency."""
        t_angry = {"urgency": "medium", "sentiment_score": -0.9}
        t_happy = {"urgency": "medium", "sentiment_score": 0.9}

        score_angry = calculate_priority_score(t_angry)
        score_happy = calculate_priority_score(t_happy)
        assert score_angry > score_happy

    def test_waiting_time_adds_bonus(self) -> None:
        """Older ticket should have a higher score due to waiting time bonus."""
        now = datetime(2025, 11, 30, 12, 0, 0)
        t_old = {
            "urgency": "medium",
            "sentiment_score": 0.0,
            "created_at": now - timedelta(hours=20),
        }
        t_new = {
            "urgency": "medium",
            "sentiment_score": 0.0,
            "created_at": now - timedelta(hours=1),
        }

        score_old = calculate_priority_score(t_old, reference_time=now)
        score_new = calculate_priority_score(t_new, reference_time=now)
        assert score_old > score_new

    def test_duplicate_penalty_applied(self) -> None:
        """Ticket with duplicate_of set should receive a significant score penalty."""
        t_primary = {"urgency": "high", "duplicate_of": None}
        t_duplicate = {"urgency": "high", "duplicate_of": 99}

        assert calculate_priority_score(t_primary) > calculate_priority_score(t_duplicate)


# ===========================================================================
# TicketPriorityQueue Data Structure Tests
# ===========================================================================

class TestTicketPriorityQueue:
    def test_push_and_pop_order(self, sample_tickets_list: list[dict]) -> None:
        """Tickets popped from queue must be strictly in descending priority order."""
        queue = TicketPriorityQueue()
        for t in sample_tickets_list:
            queue.push(t)

        assert len(queue) == len(sample_tickets_list)
        assert not queue.is_empty()

        popped_scores: list[float] = []
        while not queue.is_empty():
            ticket = queue.pop()
            popped_scores.append(ticket["priority_score"])

        # Verify strictly descending order
        assert popped_scores == sorted(popped_scores, reverse=True)

    def test_peek_does_not_mutate(self, sample_tickets_list: list[dict]) -> None:
        """peek should return top ticket without reducing queue length."""
        queue = TicketPriorityQueue()
        for t in sample_tickets_list:
            queue.push(t)

        initial_len = len(queue)
        top = queue.peek()
        assert top is not None
        assert len(queue) == initial_len
        # Top ticket should match what next pop returns
        popped = queue.pop()
        assert top["ticket_id"] == popped["ticket_id"]

    def test_empty_queue_behavior(self) -> None:
        """Empty queue should return None on peek and raise IndexError on pop."""
        queue = TicketPriorityQueue()
        assert queue.is_empty()
        assert queue.peek() is None

        with pytest.raises(IndexError, match="empty TicketPriorityQueue"):
            queue.pop()

    def test_pop_batch(self, sample_tickets_list: list[dict]) -> None:
        """pop_batch should dequeue up to the requested number of tickets."""
        queue = TicketPriorityQueue()
        for t in sample_tickets_list:
            queue.push(t)

        batch = queue.pop_batch(2)
        assert len(batch) == 2
        assert len(queue) == len(sample_tickets_list) - 2
        # First popped should have >= priority of second
        assert batch[0]["priority_score"] >= batch[1]["priority_score"]

    def test_to_sorted_list_preserves_queue(self, sample_tickets_list: list[dict]) -> None:
        """to_sorted_list should return ordered tickets without modifying queue state."""
        queue = TicketPriorityQueue()
        for t in sample_tickets_list:
            queue.push(t)

        sorted_list = queue.to_sorted_list()
        assert len(sorted_list) == len(sample_tickets_list)
        # Queue should still be full
        assert len(queue) == len(sample_tickets_list)
        # Scores in list must be in descending order
        scores = [t["priority_score"] for t in sorted_list]
        assert scores == sorted(scores, reverse=True)

    def test_fifo_tie_breaker_on_equal_priorities(self) -> None:
        """Tickets with identical priority score must be popped in FIFO order."""
        queue = TicketPriorityQueue()
        t1 = {"ticket_id": 101, "urgency": "medium"}
        t2 = {"ticket_id": 102, "urgency": "medium"}

        # Push both with identical explicit score
        queue.push(t1, priority_score=50.0)
        queue.push(t2, priority_score=50.0)

        # t1 was pushed first, so it should pop first
        first = queue.pop()
        second = queue.pop()
        assert first["ticket_id"] == 101
        assert second["ticket_id"] == 102


# ===========================================================================
# Database Integration Tests
# ===========================================================================

class TestPriorityDatabaseSync:
    def test_build_queue_from_tickets(self, sample_tickets_list: list[dict]) -> None:
        """build_queue_from_tickets should populate queue with all input tickets."""
        queue = build_queue_from_tickets(sample_tickets_list)
        assert len(queue) == len(sample_tickets_list)
        top = queue.pop()
        # Outage should be top ticket
        assert top["ticket_id"] == 2

    def test_update_db_priorities(self, temp_priority_db: Path) -> None:
        """update_db_priorities should calculate and persist priority_score in SQLite."""
        metrics = update_db_priorities(temp_priority_db)

        assert metrics["total_tickets"] == 3
        assert metrics["min_priority"] <= metrics["mean_priority"] <= metrics["max_priority"]
        assert metrics["top_ticket"] is not None

        # Verify that SQLite rows actually have priority_score populated
        conn = get_connection(temp_priority_db)
        rows = conn.execute("SELECT ticket_id, priority_score FROM tickets").fetchall()
        conn.close()

        for r in rows:
            assert r["priority_score"] is not None
            assert r["priority_score"] > 0.0

    def test_update_db_priorities_empty_db(self, tmp_path: Path) -> None:
        """update_db_priorities on empty DB should return zero counts safely."""
        empty_db = tmp_path / "empty.db"
        initialise_database(empty_db)
        metrics = update_db_priorities(empty_db)
        assert metrics["total_tickets"] == 0
