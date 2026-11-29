"""Central End-to-End Triage Pipeline module.

Orchestrates and connects all components of the Smart Customer Support Ticket Triage System:
1. Ingestion of ticket subject, body, customer info, and optional screenshot attachments.
2. Computer Vision / OCR preprocessing on screenshot attachments.
3. NLTK NLP text cleaning, entity extraction (order IDs, emails, dates, amounts), and VADER sentiment.
4. Scikit-learn TF-IDF + Logistic Regression classification for Category and Urgency.
5. Cosine similarity duplicate detection against the existing ticket knowledge base.
6. Heap-based multi-factor priority score calculation.
7. Agent workload auto-assignment.
8. SQLite persistence and priority queue management.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

from algo.duplicate_detector import DuplicateDetector, DEFAULT_SIMILARITY_THRESHOLD
from algo.priority_queue import (
    TicketPriorityQueue,
    build_queue_from_tickets,
    calculate_priority_score,
)
from db.crud import (
    create_category,
    create_ticket,
    get_category_by_name,
    get_ticket,
    list_agents,
    list_categories,
    list_tickets,
)
from db.database import DEFAULT_DB_PATH, get_connection, initialise_database
from ml.classifier import (
    DEFAULT_MODELS_DIR,
    load_model,
    predict_with_confidence,
    train_both_classifiers,
)
from nlp.cleaner import clean_text
from nlp.extractor import extract_all
from nlp.sentiment import analyse_sentiment
from vision.ocr import extract_data_from_screenshot, is_ocr_available

logger = logging.getLogger(__name__)


class TriagePipeline:
    """Stateful orchestrator coordinating NLP, ML, OCR, Deduplication, and Priority Queue."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        models_dir: Path | str = DEFAULT_MODELS_DIR,
        duplicate_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> None:
        """Initialize the triage pipeline.

        Args:
            db_path: Path to the SQLite tickets database.
            models_dir: Directory where trained joblib ML models are stored.
            duplicate_threshold: Cosine similarity cutoff for duplicate detection.
        """
        self.db_path = Path(db_path)
        self.models_dir = Path(models_dir)
        self.duplicate_threshold = duplicate_threshold

        self.category_model: Any = None
        self.urgency_model: Any = None
        self.duplicate_detector = DuplicateDetector(threshold=duplicate_threshold)
        self.priority_queue = TicketPriorityQueue()
        self._is_initialized = False

    def initialize(self, force_retrain: bool = False) -> TriagePipeline:
        """Load or train ML models, populate duplicate index, and build priority heap.

        Args:
            force_retrain: If True, retrains models on the database even if files exist.

        Returns:
            Self instance ready for real-time triage.
        """
        initialise_database(self.db_path)
        self._load_or_train_models(force_retrain=force_retrain)
        self._build_duplicate_index()
        self._build_priority_queue()
        self._is_initialized = True
        logger.info("TriagePipeline successfully initialized and online.")
        return self

    # -----------------------------------------------------------------------
    # Internal Setup Helpers
    # -----------------------------------------------------------------------

    def _load_or_train_models(self, force_retrain: bool = False) -> None:
        """Load serialized classification models from disk or train them from DB."""
        cat_model_path = self.models_dir / "category_model.joblib"
        urg_model_path = self.models_dir / "urgency_model.joblib"

        if not force_retrain and cat_model_path.exists() and urg_model_path.exists():
            try:
                self.category_model = load_model(cat_model_path)
                self.urgency_model = load_model(urg_model_path)
                logger.info("Loaded pre-trained Category and Urgency models from %s", self.models_dir)
                return
            except Exception as exc:
                logger.warning("Error loading models from disk (%s); falling back to training.", exc)

        # Check ticket count in DB before training
        conn = get_connection(self.db_path)
        try:
            count_row = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()
            ticket_count = count_row[0] if count_row else 0
        finally:
            conn.close()

        if ticket_count < 10:
            logger.warning("Database has only %d tickets (< 10); skipping model training.", ticket_count)
            return

        logger.info("Training Category and Urgency models on database data (%d tickets) …", ticket_count)
        try:
            summary = train_both_classifiers(db_path=self.db_path, models_dir=self.models_dir)
            self.category_model = summary.get("category_model")
            self.urgency_model = summary.get("urgency_model")
            logger.info("Models trained: %s", summary.get("metrics"))
        except Exception as exc:
            logger.warning("Model training on database encountered an issue (%s); continuing with heuristic defaults.", exc)

    def _build_duplicate_index(self) -> None:
        """Fit the DuplicateDetector with existing tickets from the database."""
        conn = get_connection(self.db_path)
        try:
            sql = "SELECT ticket_id, subject, body FROM tickets WHERE status != 'closed'"
            rows = conn.execute(sql).fetchall()
            if rows:
                ticket_ids = [r["ticket_id"] for r in rows]
                texts = [f"{r['subject']} {r['body']}" for r in rows]
                self.duplicate_detector.fit(ticket_ids=ticket_ids, texts=texts)
                logger.info("Duplicate index populated with %d active tickets", len(ticket_ids))
            else:
                self.duplicate_detector.fit(ticket_ids=[], texts=[])
        finally:
            conn.close()

    def _build_priority_queue(self) -> None:
        """Populate the in-memory heap queue with all open/in_progress tickets."""
        conn = get_connection(self.db_path)
        try:
            sql = """
                SELECT ticket_id, subject, urgency, sentiment_score,
                       priority_score, duplicate_of, created_at, status
                FROM tickets
                WHERE status IN ('open', 'in_progress')
            """
            rows = conn.execute(sql).fetchall()
            tickets_list = [dict(r) for r in rows]
            self.priority_queue = build_queue_from_tickets(tickets_list)
            logger.info("Priority queue populated with %d active tickets (Top score: %s)",
                        len(tickets_list),
                        self.priority_queue.peek().get("priority_score") if not self.priority_queue.is_empty() else 0.0)
        finally:
            conn.close()

    def _resolve_category_id(self, conn: Any, category_name: str) -> int:
        """Find category_id by name or insert a new category record."""
        existing = get_category_by_name(conn, category_name)
        if existing:
            return int(existing["category_id"])
        new_id = create_category(conn, name=category_name, description=f"{category_name} tickets")
        return int(new_id)

    def _find_available_agent(self, conn: Any, category_name: str) -> Optional[int]:
        """Find the most suitable available agent based on department or workload."""
        agents = list_agents(conn)
        if not agents:
            return None

        # Prioritize agent matching category department
        dept_agents = [a for a in agents if a.get("department") and a["department"].lower() == category_name.lower()]
        candidate_agents = dept_agents if dept_agents else agents

        # Pick agent with lowest number of active open tickets
        best_agent_id = None
        min_load = 999999
        for agent in candidate_agents:
            aid = agent["agent_id"]
            load_row = conn.execute(
                "SELECT COUNT(*) FROM tickets WHERE assigned_agent = ? AND status IN ('open', 'in_progress')",
                (aid,),
            ).fetchone()
            load = load_row[0] if load_row else 0
            if load < min_load:
                min_load = load
                best_agent_id = aid

        return best_agent_id

    # -----------------------------------------------------------------------
    # Core Pipeline Triage Execution
    # -----------------------------------------------------------------------

    def triage_ticket(
        self,
        subject: str,
        body: str,
        customer_email: Optional[str] = None,
        order_id: Optional[str] = None,
        urgency: Optional[str] = None,
        category_name: Optional[str] = None,
        attachment_path: Optional[Path | str] = None,
        auto_save: bool = True,
    ) -> dict[str, Any]:
        """Run the comprehensive end-to-end triage pipeline on an incoming ticket.

        Args:
            subject: Ticket subject line.
            body: Ticket detailed message body.
            customer_email: Sender's email address (optional, auto-extracted if empty).
            order_id: Known order ID (optional, auto-extracted if empty).
            urgency: Explicit urgency ('low', 'medium', 'high', 'critical'), or None to predict.
            category_name: Explicit category name, or None to predict.
            attachment_path: Optional path to a screenshot/image attachment for OCR.
            auto_save: Whether to persist the triaged record to SQLite and update the queue.

        Returns:
            Rich dictionary with all extracted entities, predictions, scores, and triage metadata.
        """
        if not self._is_initialized:
            self.initialize()

        # Stage 1: Screenshot Vision & OCR Preprocessing
        ocr_data: Optional[dict[str, Any]] = None
        ocr_extracted_text = ""
        if attachment_path:
            att_path = Path(attachment_path)
            if att_path.is_file():
                try:
                    ocr_data = extract_data_from_screenshot(att_path, preprocess=True)
                    ocr_extracted_text = ocr_data.get("text", "")
                    logger.info("Attachment OCR processed (%d characters extracted)", len(ocr_extracted_text))
                except Exception as exc:
                    logger.warning("OCR processing failed on %s: %s", att_path, exc)

        # Context text incorporates ticket body + OCR text from attachment
        full_context = f"{subject} {body} {ocr_extracted_text}".strip()

        # Stage 2: NLTK Text Cleaning & Entity Extraction
        cleaned_text = clean_text(full_context)
        entities = extract_all(full_context)

        # Merge entities from OCR if available
        if ocr_data and ocr_data.get("entities"):
            for key in ("order_ids", "emails", "dates", "amounts"):
                extra_items = ocr_data["entities"].get(key, [])
                merged = list(dict.fromkeys(entities.get(key, []) + extra_items))
                entities[key] = merged

        resolved_email = customer_email or (entities["emails"][0] if entities["emails"] else None)
        resolved_order = order_id or (entities["order_ids"][0] if entities["order_ids"] else None)

        # Stage 3: Sentiment Analysis (VADER)
        sentiment_info = analyse_sentiment(full_context)
        sentiment_score = sentiment_info["compound"]
        sentiment_label = sentiment_info["label"]

        # Stage 4: ML Classification (Category & Urgency)
        category_conf = 1.0
        urgency_conf = 1.0

        if category_name:
            final_category = category_name
        elif self.category_model:
            final_category, category_conf = predict_with_confidence(self.category_model, full_context)
        else:
            final_category = "General Inquiry"

        if urgency:
            final_urgency = str(urgency).lower()
        elif self.urgency_model:
            final_urgency, urgency_conf = predict_with_confidence(self.urgency_model, full_context)
        else:
            final_urgency = "medium"

        # Validate urgency adheres to DB constraint
        if final_urgency not in ("low", "medium", "high", "critical"):
            final_urgency = "medium"

        # Stage 5: Cosine Similarity Duplicate Detection
        dup_match = self.duplicate_detector.find_duplicate(full_context)
        is_duplicate = dup_match is not None
        duplicate_of = dup_match[0] if dup_match else None
        duplicate_similarity = dup_match[1] if dup_match else 0.0

        # Stage 6: Multi-Factor Priority Scoring
        temp_ticket_dict = {
            "urgency": final_urgency,
            "sentiment_score": sentiment_score,
            "duplicate_of": duplicate_of,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        priority_score = calculate_priority_score(temp_ticket_dict)

        # Stage 7: Database Persistence & Queue Enrollment
        ticket_id = -1
        assigned_agent_id = None
        assigned_agent_name = None

        if auto_save:
            conn = get_connection(self.db_path)
            try:
                category_id = self._resolve_category_id(conn, final_category)
                assigned_agent_id = self._find_available_agent(conn, final_category)
                if assigned_agent_id:
                    agent_row = conn.execute("SELECT name FROM agents WHERE agent_id = ?", (assigned_agent_id,)).fetchone()
                    assigned_agent_name = agent_row["name"] if agent_row else None

                ticket_id = create_ticket(
                    conn=conn,
                    subject=subject,
                    body=body,
                    customer_email=resolved_email,
                    order_id=resolved_order,
                    category_id=category_id,
                    urgency=final_urgency,
                    status="open",
                    sentiment_score=sentiment_score,
                    priority_score=priority_score,
                    duplicate_of=duplicate_of,
                    assigned_agent=assigned_agent_id,
                )
            finally:
                conn.close()

            # Update duplicate index with new ticket
            self.duplicate_detector.add_ticket(ticket_id, full_context)

            # Update priority queue
            ticket_for_queue = {
                "ticket_id": ticket_id,
                "subject": subject,
                "urgency": final_urgency,
                "sentiment_score": sentiment_score,
                "priority_score": priority_score,
                "duplicate_of": duplicate_of,
                "status": "open",
                "created_at": temp_ticket_dict["created_at"],
            }
            self.priority_queue.push(ticket_for_queue, priority_score=priority_score)

        result = {
            "ticket_id": ticket_id,
            "subject": subject,
            "body": body,
            "category": final_category,
            "category_confidence": category_conf,
            "urgency": final_urgency,
            "urgency_confidence": urgency_conf,
            "sentiment_score": sentiment_score,
            "sentiment_label": sentiment_label,
            "customer_email": resolved_email,
            "order_id": resolved_order,
            "entities": entities,
            "is_duplicate": is_duplicate,
            "duplicate_of": duplicate_of,
            "duplicate_similarity": duplicate_similarity,
            "priority_score": priority_score,
            "assigned_agent_id": assigned_agent_id,
            "assigned_agent_name": assigned_agent_name,
            "ocr_processed": ocr_data is not None,
            "ocr_char_count": len(ocr_extracted_text),
            "created_at": temp_ticket_dict["created_at"],
        }
        logger.info(
            "Triage completed: ID=%d, Category=%s (conf=%.2f), Urgency=%s, Priority=%.2f, Duplicate=%s",
            ticket_id,
            final_category,
            category_conf,
            final_urgency,
            priority_score,
            duplicate_of,
        )
        return result

    def triage_batch(
        self,
        tickets: list[dict[str, Any]],
        auto_save: bool = True,
    ) -> list[dict[str, Any]]:
        """Process a batch of incoming tickets through the triage pipeline.

        Args:
            tickets: List of ticket dictionaries with 'subject', 'body', etc.
            auto_save: Whether to persist each ticket to the database.

        Returns:
            List of triage result dictionaries.
        """
        results: list[dict[str, Any]] = []
        for t in tickets:
            res = self.triage_ticket(
                subject=t.get("subject", ""),
                body=t.get("body", ""),
                customer_email=t.get("customer_email"),
                order_id=t.get("order_id"),
                urgency=t.get("urgency"),
                category_name=t.get("category_name"),
                attachment_path=t.get("attachment_path"),
                auto_save=auto_save,
            )
            results.append(res)
        logger.info("Batch triage completed for %d tickets", len(results))
        return results

    def get_priority_queue(self, limit: int = 50) -> list[dict[str, Any]]:
        """Retrieve the top tickets ranked by priority from the priority heap.

        Args:
            limit: Maximum number of tickets to return.

        Returns:
            List of ticket dictionaries ordered from highest priority to lowest.
        """
        return self.priority_queue.to_sorted_list()[:limit]


# ---------------------------------------------------------------------------
# Global Pipeline Instance Accessor
# ---------------------------------------------------------------------------

_GLOBAL_PIPELINE: Optional[TriagePipeline] = None


def get_triage_pipeline(
    db_path: Path | str = DEFAULT_DB_PATH,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
) -> TriagePipeline:
    """Retrieve or lazily initialize the singleton TriagePipeline instance.

    Args:
        db_path: Path to SQLite database.
        models_dir: Directory containing trained models.

    Returns:
        Initialized :class:`TriagePipeline` instance.
    """
    global _GLOBAL_PIPELINE
    if _GLOBAL_PIPELINE is None:
        _GLOBAL_PIPELINE = TriagePipeline(db_path=db_path, models_dir=models_dir)
        _GLOBAL_PIPELINE.initialize()
    return _GLOBAL_PIPELINE
