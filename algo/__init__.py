# algo/__init__.py
"""Algorithms package — duplicate detection, priority queue, and ranking."""

from .duplicate_detector import (
    DEFAULT_SIMILARITY_THRESHOLD,
    DuplicateDetector,
    build_tfidf_index,
    compute_text_similarity,
    find_duplicate_pairs,
    flag_duplicates_in_db,
)
from .priority_queue import (
    AGE_FACTOR_PER_HOUR,
    MAX_AGE_BONUS,
    SENTIMENT_FACTOR_MAX,
    URGENCY_WEIGHTS,
    PriorityItem,
    TicketPriorityQueue,
    build_queue_from_tickets,
    calculate_priority_score,
    update_db_priorities,
)

__all__ = [
    # Duplicate detector
    "DEFAULT_SIMILARITY_THRESHOLD",
    "DuplicateDetector",
    "build_tfidf_index",
    "compute_text_similarity",
    "find_duplicate_pairs",
    "flag_duplicates_in_db",
    # Priority queue
    "AGE_FACTOR_PER_HOUR",
    "MAX_AGE_BONUS",
    "SENTIMENT_FACTOR_MAX",
    "URGENCY_WEIGHTS",
    "PriorityItem",
    "TicketPriorityQueue",
    "build_queue_from_tickets",
    "calculate_priority_score",
    "update_db_priorities",
]
