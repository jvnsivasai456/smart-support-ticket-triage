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

__all__ = [
    "DEFAULT_SIMILARITY_THRESHOLD",
    "DuplicateDetector",
    "build_tfidf_index",
    "compute_text_similarity",
    "find_duplicate_pairs",
    "flag_duplicates_in_db",
]
