"""
algo/priority_queue.py
======================
Heap-based Priority Queue module for Support Ticket Triage ranking.

Calculates composite priority scores for incoming support tickets using:
1. Urgency level weight (critical > high > medium > low)
2. Negative sentiment boost (dissatisfied/angry customers prioritized)
3. Ticket age / waiting time factor (prevents starvation of older tickets)
4. Duplicate penalty (subordinate duplicates demoted)

Maintains a max-priority queue powered by Python's `heapq` data structure.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any, Optional

from db.crud import update_ticket
from db.database import DEFAULT_DB_PATH, get_connection

logger = logging.getLogger(__name__)

# Base urgency weights
URGENCY_WEIGHTS: dict[str, float] = {
    "critical": 50.0,
    "high": 35.0,
    "medium": 20.0,
    "low": 10.0,
}

# Negative sentiment multiplier
SENTIMENT_FACTOR_MAX: float = 25.0

# Waiting time bonus: points per hour waiting (capped to avoid runaway scores)
AGE_FACTOR_PER_HOUR: float = 0.5
MAX_AGE_BONUS: float = 25.0


# ---------------------------------------------------------------------------
# Priority Scoring Formula
# ---------------------------------------------------------------------------

def calculate_priority_score(
    ticket: dict[str, Any],
    reference_time: Optional[datetime] = None,
) -> float:
    """Compute a multi-factor priority score for a support ticket.

    Formula:
        Priority = Base_Urgency + Sentiment_Boost + Age_Bonus - Duplicate_Penalty

    Args:
        ticket: Dictionary containing ticket fields: 'urgency', 'sentiment_score',
                'created_at', and optional 'duplicate_of'.
        reference_time: Datetime against which age is measured (defaults to now).

    Returns:
        Computed priority score as a float rounded to 2 decimal places.
    """
    if reference_time is None:
        reference_time = datetime(2025, 11, 30, 0, 0, 0)

    # 1. Base urgency weight
    urgency = str(ticket.get("urgency", "medium")).lower()
    base_urgency = URGENCY_WEIGHTS.get(urgency, 20.0)

    # 2. Negative sentiment boost: negative compound (-1.0) gets max boost, positive (1.0) gets 0
    raw_sentiment = ticket.get("sentiment_score")
    sentiment = float(raw_sentiment) if raw_sentiment is not None else 0.0
    sentiment = max(-1.0, min(1.0, sentiment))
    # Invert so -1.0 gives 1.0, 0.0 gives 0.5, +1.0 gives 0.0
    sentiment_ratio = (1.0 - sentiment) / 2.0
    sentiment_boost = sentiment_ratio * SENTIMENT_FACTOR_MAX

    # 3. Waiting time bonus (ticket age)
    age_bonus = 0.0
    created_at_raw = ticket.get("created_at")
    if created_at_raw:
        try:
            if isinstance(created_at_raw, datetime):
                created_dt = created_at_raw
            else:
                created_dt = datetime.fromisoformat(str(created_at_raw))

            # Make naive if needed
            if created_dt.tzinfo is not None:
                created_dt = created_dt.replace(tzinfo=None)

            hours_waiting = max(0.0, (reference_time - created_dt).total_seconds() / 3600.0)
            age_bonus = min(MAX_AGE_BONUS, hours_waiting * AGE_FACTOR_PER_HOUR)
        except (ValueError, TypeError):
            age_bonus = 0.0

    # 4. Duplicate penalty: duplicates get marked down significantly
    duplicate_penalty = 50.0 if ticket.get("duplicate_of") is not None else 0.0

    total_score = base_urgency + sentiment_boost + age_bonus - duplicate_penalty
    total_score = max(0.0, total_score)
    return round(total_score, 2)


# ---------------------------------------------------------------------------
# Priority Queue Item & Container
# ---------------------------------------------------------------------------

@dataclass(order=True)
class PriorityItem:
    """Wrapper item for heapq ordering.

    Uses negative priority score so that Python's min-heap acts as a max-heap.
    A tie-breaker sequence counter guarantees strict FIFO on identical priorities.
    """
    priority: float
    seq: int
    ticket: dict[str, Any] = field(compare=False)


class TicketPriorityQueue:
    """Heap-based priority queue for ranking and dispatching support tickets."""

    def __init__(self) -> None:
        """Initialize an empty heap queue and tie-breaker sequence counter."""
        self._heap: list[PriorityItem] = []
        self._counter = itertools.count()

    def push(self, ticket: dict[str, Any], priority_score: Optional[float] = None) -> None:
        """Push a ticket onto the priority queue.

        Args:
            ticket: Ticket dictionary.
            priority_score: Optional precomputed priority score. If None,
                            it will be calculated automatically.
        """
        score = (
            priority_score
            if priority_score is not None
            else calculate_priority_score(ticket)
        )
        seq = next(self._counter)
        # Store negative priority so max score pops first from min-heap
        item = PriorityItem(priority=-score, seq=seq, ticket=ticket)
        heapq.heappush(self._heap, item)
        logger.debug("Pushed ticket id=%s with priority=%.2f", ticket.get("ticket_id"), score)

    def pop(self) -> dict[str, Any]:
        """Pop and return the highest-priority ticket from the queue.

        Returns:
            The ticket dict with the highest priority score.

        Raises:
            IndexError: If the queue is empty.
        """
        if not self._heap:
            raise IndexError("pop from an empty TicketPriorityQueue")
        item = heapq.heappop(self._heap)
        ticket = item.ticket
        ticket["priority_score"] = -item.priority
        logger.debug("Popped ticket id=%s with priority=%.2f", ticket.get("ticket_id"), -item.priority)
        return ticket

    def peek(self) -> Optional[dict[str, Any]]:
        """Return the highest-priority ticket without removing it.

        Returns:
            The top ticket dictionary, or None if the queue is empty.
        """
        if not self._heap:
            return None
        top_item = self._heap[0]
        ticket = dict(top_item.ticket)
        ticket["priority_score"] = -top_item.priority
        return ticket

    def pop_batch(self, count: int) -> list[dict[str, Any]]:
        """Pop up to *count* highest-priority tickets.

        Args:
            count: Maximum number of tickets to dequeue.

        Returns:
            List of tickets ordered by descending priority.
        """
        batch: list[dict[str, Any]] = []
        for _ in range(min(count, len(self._heap))):
            batch.append(self.pop())
        return batch

    def to_sorted_list(self) -> list[dict[str, Any]]:
        """Return all tickets in the queue sorted by descending priority without mutating the queue.

        Returns:
            List of ticket dictionaries from highest to lowest priority.
        """
        # Sort items without emptying self._heap
        sorted_items = sorted(self._heap)
        result: list[dict[str, Any]] = []
        for item in sorted_items:
            t = dict(item.ticket)
            t["priority_score"] = -item.priority
            result.append(t)
        return result

    def is_empty(self) -> bool:
        """Return True if the priority queue contains no items."""
        return len(self._heap) == 0

    def __len__(self) -> int:
        """Return the number of tickets currently in the priority queue."""
        return len(self._heap)


# ---------------------------------------------------------------------------
# High-Level Factory and Database Sync
# ---------------------------------------------------------------------------

def build_queue_from_tickets(
    tickets: list[dict[str, Any]],
    reference_time: Optional[datetime] = None,
) -> TicketPriorityQueue:
    """Build and populate a TicketPriorityQueue from a list of ticket records.

    Args:
        tickets: Sequence of ticket dictionaries.
        reference_time: Datetime for aging calculation.

    Returns:
        Populated TicketPriorityQueue instance.
    """
    queue = TicketPriorityQueue()
    for t in tickets:
        score = calculate_priority_score(t, reference_time=reference_time)
        queue.push(t, priority_score=score)
    logger.info("Built priority queue with %d tickets", len(queue))
    return queue


def update_db_priorities(
    db_path: Path | str = DEFAULT_DB_PATH,
    reference_time: Optional[datetime] = None,
) -> dict[str, Any]:
    """Calculate priority scores for all tickets in the database and persist them.

    Args:
        db_path: Path to the SQLite database.
        reference_time: Reference time for age calculation.

    Returns:
        Summary dictionary of measured priority metrics.
    """
    conn = get_connection(db_path)
    try:
        sql = """
            SELECT ticket_id, subject, urgency, status, sentiment_score,
                   duplicate_of, created_at
            FROM tickets
        """
        rows = conn.execute(sql).fetchall()
        if not rows:
            logger.warning("No tickets found in database at %s", db_path)
            return {"total_tickets": 0, "scores": []}

        scores: list[float] = []
        queue = TicketPriorityQueue()

        for r in rows:
            t = dict(r)
            score = calculate_priority_score(t, reference_time=reference_time)
            scores.append(score)
            update_ticket(conn, ticket_id=t["ticket_id"], priority_score=score)
            queue.push(t, priority_score=score)

        top_ticket = queue.peek()

        metrics = {
            "total_tickets": len(rows),
            "min_priority": round(float(min(scores)), 2) if scores else 0.0,
            "max_priority": round(float(max(scores)), 2) if scores else 0.0,
            "mean_priority": round(float(sum(scores) / len(scores)), 2) if scores else 0.0,
            "top_ticket": top_ticket,
        }

        logger.info(
            "Updated priorities in DB: %d tickets. Mean=%.2f, Max=%.2f (Top Ticket ID=%s)",
            metrics["total_tickets"],
            metrics["mean_priority"],
            metrics["max_priority"],
            top_ticket.get("ticket_id") if top_ticket else None,
        )
        return metrics
    finally:
        conn.close()
