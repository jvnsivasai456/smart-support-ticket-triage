"""Unit and integration tests for the unified end-to-end TriagePipeline."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import numpy as np
import pytest

from algo.priority_queue import calculate_priority_score
from db.crud import create_agent, create_category, get_ticket, list_tickets
from db.database import initialise_database
from pipeline import TriagePipeline, get_triage_pipeline
from vision.ocr import create_sample_screenshot


@pytest.fixture
def temp_triage_env(tmp_path: Path) -> dict[str, Any]:
    """Create a temporary test database, seed categories, agents, and initialize pipeline."""
    db_file = tmp_path / "test_pipeline.db"
    initialise_database(db_file)
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_file))
    conn.row_factory = sqlite3.Row

    # Seed categories
    c1 = create_category(conn, "Billing", "Billing and charges")
    c2 = create_category(conn, "Technical", "Technical issues")
    c3 = create_category(conn, "Shipping", "Delivery and shipping")

    # Seed agent
    a1 = create_agent(conn, name="Alice Agent", email="alice@example.com", department="Billing")

    # Seed a couple of baseline tickets
    conn.execute(
        """
        INSERT INTO tickets (subject, body, customer_email, order_id, category_id, urgency, status, sentiment_score, priority_score)
        VALUES ('Double billed on invoice', 'I was charged twice for order #1111 on my card.', 'cust1@example.com', '#1111', ?, 'high', 'open', -0.65, 45.0)
        """,
        (c1,),
    )
    conn.commit()
    conn.close()

    # Seed baseline models from existing trained models if available
    from ml.classifier import DEFAULT_MODELS_DIR
    import shutil
    for model_name in ("category_model.joblib", "urgency_model.joblib"):
        src = DEFAULT_MODELS_DIR / model_name
        if src.exists():
            shutil.copy(src, models_dir / model_name)

    pipeline = TriagePipeline(
        db_path=db_file,
        models_dir=models_dir,
        duplicate_threshold=0.80,
    )
    pipeline.initialize(force_retrain=False)

    return {
        "pipeline": pipeline,
        "db_file": db_file,
        "models_dir": models_dir,
        "category_id": c1,
    }


class TestPipelineInitialization:
    def test_pipeline_initialization_state(self, temp_triage_env: dict[str, Any]) -> None:
        """Pipeline should mark itself initialized with non-empty duplicate index and priority queue."""
        pipeline: TriagePipeline = temp_triage_env["pipeline"]
        assert pipeline._is_initialized is True
        assert len(pipeline.duplicate_detector.ticket_ids) >= 1
        assert not pipeline.priority_queue.is_empty()

    def test_get_triage_pipeline_singleton(self, temp_triage_env: dict[str, Any]) -> None:
        """get_triage_pipeline should return valid TriagePipeline instance."""
        p = get_triage_pipeline(db_path=temp_triage_env["db_file"], models_dir=temp_triage_env["models_dir"])
        assert isinstance(p, TriagePipeline)


class TestSingleTicketTriage:
    def test_triage_ticket_basic(self, temp_triage_env: dict[str, Any]) -> None:
        """Triage a standard ticket and verify NLP extraction, priority score, and DB entry."""
        pipeline: TriagePipeline = temp_triage_env["pipeline"]
        db_file: Path = temp_triage_env["db_file"]

        result = pipeline.triage_ticket(
            subject="Cannot log in to my account",
            body="My password reset is broken for email user@test.com. Please help ASAP!",
            urgency="high",
            category_name="Technical",
            auto_save=True,
        )

        assert result["ticket_id"] > 0
        assert result["urgency"] == "high"
        assert result["category"] == "Technical"
        assert result["customer_email"] == "user@test.com"
        assert isinstance(result["sentiment_score"], float)
        assert result["priority_score"] > 0
        assert result["is_duplicate"] is False

        # Verify record exists in SQLite
        conn = sqlite3.connect(str(db_file))
        conn.row_factory = sqlite3.Row
        saved = get_ticket(conn, result["ticket_id"])
        conn.close()
        assert saved is not None
        assert saved["subject"] == "Cannot log in to my account"
        assert saved["urgency"] == "high"

    def test_triage_ticket_extracts_order_id_and_email(self, temp_triage_env: dict[str, Any]) -> None:
        """Triage should extract order ID and customer email from body if not supplied."""
        pipeline: TriagePipeline = temp_triage_env["pipeline"]

        result = pipeline.triage_ticket(
            subject="Refund request",
            body="I want a refund for Order #998877. Contact me at john.doe@work.com.",
            auto_save=True,
        )

        assert result["order_id"] == "#998877"
        assert result["customer_email"] == "john.doe@work.com"
        assert "#998877" in result["entities"]["order_ids"]
        assert "john.doe@work.com" in result["entities"]["emails"]

    def test_triage_ticket_duplicate_detection(self, temp_triage_env: dict[str, Any]) -> None:
        """Triage should detect duplicates when an incoming ticket closely matches an existing one."""
        pipeline: TriagePipeline = temp_triage_env["pipeline"]

        # First ticket
        t1 = pipeline.triage_ticket(
            subject="Delivery delayed package missing",
            body="My package for order #5555 has not arrived for three weeks. Where is it?",
            category_name="Shipping",
            auto_save=True,
        )
        assert t1["is_duplicate"] is False

        # Duplicate ticket with near-identical phrasing
        t2 = pipeline.triage_ticket(
            subject="Delivery delayed package missing",
            body="My package for order #5555 has not arrived for three weeks. Where is it?",
            category_name="Shipping",
            auto_save=True,
        )
        assert t2["is_duplicate"] is True
        assert t2["duplicate_of"] == t1["ticket_id"]
        assert t2["duplicate_similarity"] >= 0.80

    def test_triage_ticket_no_save(self, temp_triage_env: dict[str, Any]) -> None:
        """With auto_save=False, ticket is analyzed but not inserted into database."""
        pipeline: TriagePipeline = temp_triage_env["pipeline"]
        db_file: Path = temp_triage_env["db_file"]

        conn = sqlite3.connect(str(db_file))
        before_count = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        conn.close()

        result = pipeline.triage_ticket(
            subject="Preview inquiry",
            body="Just asking a quick question about pricing plans.",
            auto_save=False,
        )

        assert result["ticket_id"] == -1
        assert result["priority_score"] > 0

        conn = sqlite3.connect(str(db_file))
        after_count = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        conn.close()
        assert after_count == before_count


class TestScreenshotOCRIntegration:
    def test_triage_ticket_with_screenshot_attachment(
        self,
        temp_triage_env: dict[str, Any],
        tmp_path: Path,
    ) -> None:
        """Triage with image attachment should run OCR, extract text, and enrich entities."""
        pipeline: TriagePipeline = temp_triage_env["pipeline"]

        # Generate sample screenshot image
        img_path = tmp_path / "screenshot_test.png"
        lines = [
            "CRITICAL: Payment Gateway Failure",
            "Order ID: #774411",
            "Customer: billing@testcorp.com",
            "Amount: $350.00 on 2026-05-20",
        ]
        create_sample_screenshot(lines, output_path=img_path, width=700, height=300)

        result = pipeline.triage_ticket(
            subject="Billing system error attached",
            body="See screenshot for transaction details.",
            attachment_path=img_path,
            auto_save=True,
        )

        assert result["ocr_processed"] is True
        assert result["ocr_char_count"] > 0
        # Check that OCR entities were merged
        assert any("774411" in o for o in result["entities"]["order_ids"])
        assert any("billing@testcorp.com" in e for e in result["entities"]["emails"])


class TestBatchAndQueueOperations:
    def test_triage_batch(self, temp_triage_env: dict[str, Any]) -> None:
        """triage_batch should process multiple tickets and return results list."""
        pipeline: TriagePipeline = temp_triage_env["pipeline"]
        batch = [
            {"subject": "Batch ticket 1", "body": "Issue 1 details"},
            {"subject": "Batch ticket 2", "body": "Issue 2 details", "urgency": "critical"},
            {"subject": "Batch ticket 3", "body": "Issue 3 details", "urgency": "low"},
        ]
        results = pipeline.triage_batch(batch, auto_save=True)
        assert len(results) == 3
        assert all(r["ticket_id"] > 0 for r in results)

    def test_get_priority_queue_ordering(self, temp_triage_env: dict[str, Any]) -> None:
        """get_priority_queue should return tickets sorted in descending order of priority."""
        pipeline: TriagePipeline = temp_triage_env["pipeline"]

        # Insert a critical ticket and a low ticket
        pipeline.triage_ticket(
            subject="Server completely down!",
            body="Critical outage affecting everyone. Terrible failure!",
            urgency="critical",
            auto_save=True,
        )
        pipeline.triage_ticket(
            subject="Minor typo in docs",
            body="Found a typo on page 5. Not urgent, have a great day!",
            urgency="low",
            auto_save=True,
        )

        queue = pipeline.get_priority_queue(limit=10)
        assert len(queue) >= 2
        # Verify descending order of priority scores
        scores = [t["priority_score"] for t in queue]
        assert scores == sorted(scores, reverse=True)
