"""
nlp/pipeline.py
===============
Applies the full NLP pipeline (clean → extract → sentiment) to every ticket
in the database and writes results back to the ``tickets`` table.

Usage
-----
    from nlp.pipeline import run_nlp_pipeline
    run_nlp_pipeline(db_path="db/tickets.db")
"""

from __future__ import annotations

import logging
from pathlib import Path

from db.database import get_connection, DEFAULT_DB_PATH
from db.crud import update_ticket
from nlp.cleaner import clean_text
from nlp.extractor import extract_all
from nlp.sentiment import score_compound

logger = logging.getLogger(__name__)


def process_ticket(subject: str, body: str) -> dict:
    """Run the NLP pipeline on a single ticket's text.

    Args:
        subject: Ticket subject line.
        body: Full ticket body text.

    Returns:
        Dict with keys:
        ``cleaned_text``, ``order_ids``, ``emails``, ``dates``,
        ``amounts``, ``sentiment_score``, ``sentiment_label``.
    """
    combined = f"{subject} {body}"

    cleaned = clean_text(combined)
    entities = extract_all(combined)

    from nlp.sentiment import analyse_sentiment
    sentiment = analyse_sentiment(combined)

    return {
        "cleaned_text":    cleaned,
        "order_ids":       entities["order_ids"],
        "emails":          entities["emails"],
        "dates":           entities["dates"],
        "amounts":         entities["amounts"],
        "sentiment_score": sentiment["compound"],
        "sentiment_label": sentiment["label"],
    }


def run_nlp_pipeline(
    db_path: Path | str = DEFAULT_DB_PATH,
    batch_size: int = 100,
) -> dict[str, int]:
    """Apply NLP to all tickets and write ``sentiment_score`` back to the DB.

    For each ticket the function:
    1. Concatenates ``subject`` + ``body``.
    2. Runs :func:`clean_text`.
    3. Runs :func:`extract_all` (results logged; order_id updated if blank).
    4. Scores sentiment via VADER and stores the compound score.

    Args:
        db_path: Path to the SQLite database.
        batch_size: Number of tickets to commit per transaction (unused here
                    but kept as a parameter for future batching).

    Returns:
        Summary dict with ``processed`` and ``errors`` counts.
    """
    conn = get_connection(db_path)
    rows = conn.execute(
        "SELECT ticket_id, subject, body, order_id FROM tickets"
    ).fetchall()

    counters = {"processed": 0, "errors": 0}

    for row in rows:
        try:
            ticket_id = row["ticket_id"]
            result = process_ticket(row["subject"], row["body"])

            # Persist sentiment score
            updates: dict = {"sentiment_score": result["sentiment_score"]}

            # Backfill order_id if the DB field is blank but extraction found one
            if not row["order_id"] and result["order_ids"]:
                updates["order_id"] = result["order_ids"][0]

            update_ticket(conn, ticket_id, **updates)
            counters["processed"] += 1

        except Exception as exc:  # noqa: BLE001
            logger.warning("NLP pipeline error on ticket_id=%s: %s", row["ticket_id"], exc)
            counters["errors"] += 1

    conn.close()
    logger.info(
        "NLP pipeline complete — processed=%d errors=%d",
        counters["processed"], counters["errors"],
    )
    return counters
