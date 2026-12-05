"""Shared dependencies, runtime path resolution, and singleton services for the API."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
from typing import Any, Optional

from algo.duplicate_detector import find_duplicate_pairs
from algo.priority_queue import calculate_priority_score
from chatbot.bot import ChatbotEngine
from data.generate_sample_data import generate_tickets
from data.loader import clean_dataframe
from db.database import DEFAULT_DB_PATH, get_connection, initialise_database
from ml.classifier import DEFAULT_MODELS_DIR, build_pipeline, save_model
from nlp.cleaner import clean_text
from nlp.extractor import extract_order_ids
from nlp.sentiment import score_compound
from pipeline import TriagePipeline

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = PROJECT_ROOT / "public"

_PIPELINE: Optional[TriagePipeline] = None
_CHATBOT: Optional[ChatbotEngine] = None


def reset_runtime_caches() -> None:
    """Clear cached singleton pipeline and chatbot instances (primarily for tests)."""
    global _PIPELINE, _CHATBOT
    _PIPELINE = None
    _CHATBOT = None


def seed_cloud_database(db_path: Path, models_dir: Path) -> None:
    """Populate a fresh /tmp SQLite database and fit baseline ML models in one pass.

    Args:
        db_path: Target SQLite database file path.
        models_dir: Target directory for serialized joblib ML models.
    """
    initialise_database(db_path)
    df = clean_dataframe(generate_tickets(n=250, seed=42))

    conn = get_connection(db_path)
    try:
        cat_map: dict[str, int] = {}
        agent_map: dict[str, int] = {}

        for cat in sorted(df["category"].dropna().unique()):
            conn.execute(
                "INSERT OR IGNORE INTO categories (name, description) VALUES (?, ?)",
                (cat, f"{cat} support tickets"),
            )
            row = conn.execute("SELECT category_id FROM categories WHERE name = ?", (cat,)).fetchone()
            cat_map[cat] = int(row["category_id"])

        for agent in sorted(df["agent_name"].dropna().unique()):
            email = f"{agent.lower().replace(' ', '.')}@support.local"
            conn.execute(
                "INSERT OR IGNORE INTO agents (name, email, department) VALUES (?, ?, ?)",
                (agent, email, "General"),
            )
            row = conn.execute("SELECT agent_id FROM agents WHERE name = ?", (agent,)).fetchone()
            agent_map[agent] = int(row["agent_id"])

        texts: list[str] = []
        cats: list[str] = []
        urgs: list[str] = []
        ticket_rows: list[dict[str, Any]] = []

        for idx, r in enumerate(df.to_dict(orient="records"), start=1):
            subject = str(r.get("subject") or "")
            body = str(r.get("body") or "")
            combined = f"{subject} {body}".strip()
            sent = score_compound(combined)
            orders = extract_order_ids(combined)
            order_id = orders[0] if orders else None
            urg = str(r.get("urgency") or "medium").lower()
            if urg not in ("low", "medium", "high", "critical"):
                urg = "medium"
            status = str(r.get("status") or "open").lower()
            if status not in ("open", "in_progress", "resolved", "closed"):
                status = "open"
            created_at = str(r.get("date_created") or "2026-11-28 12:00:00")
            cat_name = str(r.get("category") or "General Inquiry")
            agent_name = str(r.get("agent_name") or "")

            conn.execute(
                """
                INSERT INTO tickets (
                    subject, body, customer_email, order_id, category_id,
                    urgency, status, sentiment_score, priority_score,
                    assigned_agent, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    subject,
                    body,
                    r.get("customer_email"),
                    order_id,
                    cat_map.get(cat_name),
                    urg,
                    status,
                    sent,
                    0.0,
                    agent_map.get(agent_name),
                    created_at,
                ),
            )
            cleaned = clean_text(combined) or combined
            texts.append(cleaned)
            cats.append(cat_name)
            urgs.append(urg)
            ticket_rows.append({
                "ticket_id": idx,
                "text": combined,
                "urgency": urg,
                "sentiment_score": sent,
                "created_at": created_at,
                "duplicate_of": None,
            })

        dups = find_duplicate_pairs(
            [t["ticket_id"] for t in ticket_rows],
            [t["text"] for t in ticket_rows],
            threshold=0.85,
        )
        dup_map = {d["ticket_id"]: d["duplicate_of"] for d in dups}
        for t in ticket_rows:
            tid = t["ticket_id"]
            dup_of = dup_map.get(tid)
            t["duplicate_of"] = dup_of
            prio = calculate_priority_score(t)
            conn.execute(
                "UPDATE tickets SET duplicate_of = ?, priority_score = ? WHERE ticket_id = ?",
                (dup_of, prio, tid),
            )

        conn.commit()
    finally:
        conn.close()

    models_dir.mkdir(parents=True, exist_ok=True)
    if texts:
        cat_pipe = build_pipeline(ngram_range=(1, 2), c_param=1.0)
        cat_pipe.fit(texts, cats)
        save_model(cat_pipe, models_dir / "category_model.joblib")

        urg_pipe = build_pipeline(ngram_range=(1, 1), c_param=1.0)
        urg_pipe.fit(texts, urgs)
        save_model(urg_pipe, models_dir / "urgency_model.joblib")
    logger.info("Bootstrapped %d tickets and fitted baseline ML models in %s", len(ticket_rows), db_path)


def resolve_runtime_paths() -> tuple[Path, Path]:
    """Resolve writable database and models paths for local or Vercel execution.

    Returns:
        Tuple of ``(db_path, models_dir)``.
    """
    is_vercel = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))
    if not is_vercel and os.access(PROJECT_ROOT, os.W_OK) and DEFAULT_DB_PATH.exists():
        return DEFAULT_DB_PATH, DEFAULT_MODELS_DIR

    tmp_db = Path("/tmp/tickets.db")
    tmp_models = Path("/tmp/models")
    tmp_models.mkdir(parents=True, exist_ok=True)

    if not tmp_db.exists():
        if DEFAULT_DB_PATH.exists():
            shutil.copy2(DEFAULT_DB_PATH, tmp_db)
            logger.info("Copied seeded database to writable %s", tmp_db)
            if DEFAULT_MODELS_DIR.exists():
                for model_file in DEFAULT_MODELS_DIR.glob("*.joblib"):
                    shutil.copy2(model_file, tmp_models / model_file.name)
        else:
            seed_cloud_database(tmp_db, tmp_models)

    return tmp_db, tmp_models


def get_runtime_pipeline() -> TriagePipeline:
    """Lazily initialize and return the singleton TriagePipeline."""
    global _PIPELINE
    db_path, models_dir = resolve_runtime_paths()
    if _PIPELINE is None:
        initialise_database(db_path)
        _PIPELINE = TriagePipeline(db_path=db_path, models_dir=models_dir)
        _PIPELINE.initialize(force_retrain=False)
    return _PIPELINE


def get_runtime_chatbot() -> ChatbotEngine:
    """Lazily initialize and return the singleton ChatbotEngine."""
    global _CHATBOT
    db_path, _ = resolve_runtime_paths()
    if _CHATBOT is None:
        _CHATBOT = ChatbotEngine(db_path=db_path)
    return _CHATBOT
