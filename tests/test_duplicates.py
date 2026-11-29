"""
tests/test_duplicates.py
========================
pytest suite for the Duplicate Ticket Detection module (Step 6).

Tests:
- compute_text_similarity with identical, similar, and distinct texts
- build_tfidf_index dimensions and vectorizer
- find_duplicate_pairs pairwise thresholding
- DuplicateDetector stateful class (fit and find_duplicate)
- flag_duplicates_in_db database updates and integrity
"""

from __future__ import annotations

from pathlib import Path

import pytest

from algo.duplicate_detector import (
    DuplicateDetector,
    build_tfidf_index,
    compute_text_similarity,
    find_duplicate_pairs,
    flag_duplicates_in_db,
)
from db.crud import create_category, create_ticket, get_ticket
from db.database import get_connection, initialise_database


@pytest.fixture()
def temp_dup_db(tmp_path: Path) -> Path:
    """Create a temporary SQLite DB populated with known duplicate and distinct tickets."""
    db_file = tmp_path / "test_duplicates.db"
    initialise_database(db_file)
    conn = get_connection(db_file)

    cat_billing = create_category(conn, "Billing")
    cat_tech = create_category(conn, "Technical")

    # Ticket 1 (Original)
    t1 = create_ticket(
        conn,
        subject="Charged twice for subscription",
        body="I see two identical charges of $49 on my credit card statement.",
        category_id=cat_billing,
        urgency="high",
    )
    # Ticket 2 (Duplicate of Ticket 1)
    t2 = create_ticket(
        conn,
        subject="Charged twice for subscription",
        body="I see two identical charges of $49 on my credit card statement.",
        category_id=cat_billing,
        urgency="high",
    )
    # Ticket 3 (Distinct technical issue)
    t3 = create_ticket(
        conn,
        subject="Cannot reset user password",
        body="The password reset link expired before I could open it.",
        category_id=cat_tech,
        urgency="medium",
    )
    # Ticket 4 (Similar variation of Ticket 3)
    t4 = create_ticket(
        conn,
        subject="Password reset link expired",
        body="The password reset link expired before I could click it. Please assist.",
        category_id=cat_tech,
        urgency="medium",
    )

    conn.close()
    return db_file


# ===========================================================================
# Similarity Metric Tests
# ===========================================================================

class TestTextSimilarity:
    def test_identical_texts_have_high_similarity(self) -> None:
        """Identical texts should yield similarity near 1.0."""
        text = "I was charged twice on my credit card for invoice ORD-100"
        sim = compute_text_similarity(text, text)
        assert sim >= 0.99

    def test_paraphrased_texts_have_high_similarity(self) -> None:
        """Minor paraphrasing should retain similarity >= 0.70."""
        text1 = "My order has not arrived yet, tracking says delayed"
        text2 = "My order has not arrived, tracking status says delayed"
        sim = compute_text_similarity(text1, text2)
        assert sim >= 0.70

    def test_unrelated_texts_have_low_similarity(self) -> None:
        """Completely different topics should yield low similarity."""
        text1 = "How do I update my billing credit card?"
        text2 = "App crashes on iOS device during video upload"
        sim = compute_text_similarity(text1, text2)
        assert sim < 0.25

    def test_empty_text_returns_zero(self) -> None:
        """Empty or whitespace text should return 0.0 without error."""
        assert compute_text_similarity("", "Sample text") == 0.0
        assert compute_text_similarity("   ", "   ") == 0.0


# ===========================================================================
# Indexing & Pairwise Detection Tests
# ===========================================================================

class TestDuplicatePairs:
    def test_build_tfidf_index_shape(self) -> None:
        """build_tfidf_index should return vectorizer and non-empty CSR matrix."""
        texts = ["Refund request for order", "App crash on login screen", "Delivery delayed"]
        vectorizer, matrix = build_tfidf_index(texts)
        assert matrix.shape[0] == 3
        assert matrix.shape[1] > 0

    def test_find_duplicate_pairs_detects_duplicates(self) -> None:
        """find_duplicate_pairs should identify pairs above threshold."""
        ids = [101, 102, 103]
        texts = [
            "Double charge on my monthly subscription payment",
            "Double charge on my monthly subscription payment",  # Duplicate of 101
            "Where is my shipping package delivery tracking",      # Distinct
        ]

        dupes = find_duplicate_pairs(ids, texts, threshold=0.85)
        assert len(dupes) == 1
        assert dupes[0]["ticket_id"] == 102
        assert dupes[0]["duplicate_of"] == 101
        assert dupes[0]["similarity"] >= 0.85

    def test_find_duplicate_pairs_empty_or_single(self) -> None:
        """Function should handle 0 or 1 texts gracefully without crashing."""
        assert find_duplicate_pairs([], []) == []
        assert find_duplicate_pairs([1], ["Single text"]) == []


# ===========================================================================
# Stateful DuplicateDetector Class Tests
# ===========================================================================

class TestDuplicateDetectorClass:
    def test_detector_fit_and_query(self) -> None:
        """DuplicateDetector should match query against fitted corpus."""
        detector = DuplicateDetector(threshold=0.80)
        ids = [1, 2, 3]
        corpus = [
            "Refund not received for returned shoes",
            "Password reset email link expired",
            "Order package damaged during courier transit",
        ]
        detector.fit(ids, corpus)

        # Query very similar to ticket 1
        match = detector.find_duplicate("Refund not received for returned shoes")
        assert match is not None
        matched_id, score = match
        assert matched_id == 1
        assert score >= 0.80

        # Query distinct from any corpus item
        no_match = detector.find_duplicate("Can I get a student discount?")
        assert no_match is None

    def test_detector_empty_query_or_unfitted(self) -> None:
        """Unfitted detector or empty query should return None."""
        detector = DuplicateDetector()
        assert detector.find_duplicate("Some query") is None

        detector.fit([1], ["Some text"])
        assert detector.find_duplicate("") is None


# ===========================================================================
# Database Integration Tests
# ===========================================================================

class TestDatabaseDuplicateFlagging:
    def test_flag_duplicates_in_db_updates_rows(self, temp_dup_db: Path) -> None:
        """flag_duplicates_in_db should detect duplicates and update duplicate_of in SQLite."""
        summary = flag_duplicates_in_db(temp_dup_db, threshold=0.75)
        assert summary["total_tickets"] == 4
        assert summary["duplicates_found"] >= 1

        conn = get_connection(temp_dup_db)
        # Ticket 2 was exact duplicate of Ticket 1
        row_t2 = get_ticket(conn, 2)
        assert row_t2 is not None
        assert row_t2["duplicate_of"] == 1

        # Ticket 1 was the original, so duplicate_of is None
        row_t1 = get_ticket(conn, 1)
        assert row_t1 is not None
        assert row_t1["duplicate_of"] is None

        conn.close()

    def test_flag_duplicates_in_empty_db(self, tmp_path: Path) -> None:
        """Empty database should be handled safely without error."""
        empty_db = tmp_path / "empty.db"
        initialise_database(empty_db)
        summary = flag_duplicates_in_db(empty_db)
        assert summary["total_tickets"] == 0
        assert summary["duplicates_found"] == 0
