"""FastAPI serverless backend for the Smart Customer Support Ticket Triage System on Vercel.

Adapts the local SQLite + ML/NLP/Chatbot/SciPy triage modules for Vercel's
serverless runtime by staging a writable copy of ``db/tickets.db`` in ``/tmp``
when running in a read-only environment and exposing clean JSON REST endpoints
paired with the static dashboard in ``public/``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from analysis.eda import (
    compute_category_distribution,
    compute_sentiment_summary,
    compute_status_distribution,
    compute_urgency_distribution,
    load_tickets_dataframe,
)
from analysis.statistics import run_statistical_analysis
from algo.duplicate_detector import find_duplicate_pairs
from algo.priority_queue import calculate_priority_score
from chatbot.bot import ChatbotEngine
from data.generate_sample_data import generate_tickets
from data.loader import clean_dataframe
from db.crud import create_resolution, update_ticket
from db.database import DEFAULT_DB_PATH, get_connection, initialise_database
from ml.classifier import DEFAULT_MODELS_DIR, build_pipeline, save_model
from nlp.cleaner import clean_text
from nlp.extractor import extract_order_ids
from nlp.sentiment import score_compound
from pipeline import TriagePipeline
from vision.ocr import is_ocr_available

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PUBLIC_DIR = _PROJECT_ROOT / "public"


def _seed_cloud_database(db_path: Path, models_dir: Path) -> None:
    """Populate a fresh /tmp SQLite database and fit baseline ML models in one fast pass."""
    initialise_database(db_path)
    df = clean_dataframe(generate_tickets(n=250, seed=42))

    conn = get_connection(db_path)
    try:
        cat_map: dict[str, int] = {}
        agent_map: dict[str, int] = {}

        for cat in sorted(df["category"].dropna().unique()):
            cur = conn.execute("INSERT OR IGNORE INTO categories (name, description) VALUES (?, ?)", (cat, f"{cat} support tickets"))
            row = conn.execute("SELECT category_id FROM categories WHERE name = ?", (cat,)).fetchone()
            cat_map[cat] = int(row["category_id"])

        for agent in sorted(df["agent_name"].dropna().unique()):
            email = f"{agent.lower().replace(' ', '.')}@support.local"
            conn.execute("INSERT OR IGNORE INTO agents (name, email, department) VALUES (?, ?, ?)", (agent, email, "General"))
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

    On Vercel's read-only deployment filesystem, copies the bundled pre-seeded
    ``db/tickets.db`` and ``ml/models/`` directory into ``/tmp`` on cold start,
    or seeds ``/tmp`` automatically if the binary artifacts are not bundled.

    Returns:
        Tuple of ``(db_path, models_dir)``.
    """
    is_vercel = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))
    if not is_vercel and os.access(_PROJECT_ROOT, os.W_OK) and DEFAULT_DB_PATH.exists():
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
            _seed_cloud_database(tmp_db, tmp_models)

    return tmp_db, tmp_models


_DB_PATH, _MODELS_DIR = resolve_runtime_paths()
_PIPELINE: Optional[TriagePipeline] = None
_CHATBOT: Optional[ChatbotEngine] = None


def get_runtime_pipeline() -> TriagePipeline:
    """Lazily initialize and return the singleton TriagePipeline."""
    global _PIPELINE
    if _PIPELINE is None:
        initialise_database(_DB_PATH)
        _PIPELINE = TriagePipeline(db_path=_DB_PATH, models_dir=_MODELS_DIR)
        _PIPELINE.initialize(force_retrain=False)
    return _PIPELINE


def get_runtime_chatbot() -> ChatbotEngine:
    """Lazily initialize and return the singleton ChatbotEngine."""
    global _CHATBOT
    if _CHATBOT is None:
        _CHATBOT = ChatbotEngine(db_path=_DB_PATH)
    return _CHATBOT


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------

class TicketTriageRequest(BaseModel):
    """Payload for submitting and triaging a new support ticket."""

    subject: str = Field(..., min_length=1, max_length=300)
    body: str = Field(..., min_length=1, max_length=10000)
    customer_email: Optional[str] = None
    order_id: Optional[str] = None
    urgency: Optional[str] = None
    category_name: Optional[str] = None


class TicketUpdateRequest(BaseModel):
    """Payload for updating an existing ticket's status and optional resolution note."""

    status: str = Field(..., pattern="^(open|in_progress|resolved|closed)$")
    resolution_note: Optional[str] = None


class ChatRequest(BaseModel):
    """Payload for rule-based chatbot natural language query."""

    query: str = Field(..., min_length=1, max_length=500)


# ---------------------------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Smart Customer Support Ticket Triage System",
    version="1.0.0",
    description="AI-powered ticket triage API with NLP, ML classification, cosine deduplication, heap priority ranking, SciPy analytics, and rule-based chatbot.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def serve_index() -> Any:
    """Serve the static web dashboard when running locally outside Vercel CDN."""
    index_file = _PUBLIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"status": "ok", "message": "Smart Customer Support Ticket Triage API"}


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Return system health, queue volume counts, and engine availability."""
    try:
        initialise_database(_DB_PATH)
        conn = get_connection(_DB_PATH)
        try:
            total_tickets = int(conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0])
            open_tickets = int(conn.execute("SELECT COUNT(*) FROM tickets WHERE status = 'open'").fetchone()[0])
            in_progress = int(conn.execute("SELECT COUNT(*) FROM tickets WHERE status = 'in_progress'").fetchone()[0])
            agents_count = int(conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0])
        finally:
            conn.close()

        return {
            "status": "healthy",
            "environment": os.environ.get("VERCEL_ENV", "local"),
            "ocr_available": is_ocr_available(),
            "total_tickets": total_tickets,
            "open_queue": open_tickets,
            "in_progress": in_progress,
            "active_agents": agents_count,
        }
    except Exception as exc:
        logger.exception("Health check failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/tickets")
def list_triaged_tickets(
    category: Optional[str] = Query(default=None),
    urgency: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default="active"),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=30, ge=1, le=200),
) -> dict[str, Any]:
    """Fetch priority-ranked tickets with dynamic filtering and KPI summary."""
    where_clauses: list[str] = []
    params: list[Any] = []

    if category and category != "All":
        where_clauses.append("c.name = ?")
        params.append(category)

    if urgency and urgency != "All":
        where_clauses.append("t.urgency = ?")
        params.append(urgency)

    if status == "active":
        where_clauses.append("t.status IN ('open', 'in_progress')")
    elif status and status != "All":
        where_clauses.append("t.status = ?")
        params.append(status)

    if search and search.strip():
        like = f"%{search.strip()}%"
        where_clauses.append("(t.subject LIKE ? OR t.body LIKE ? OR t.order_id LIKE ?)")
        params.extend([like, like, like])

    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    conn = get_connection(_DB_PATH)
    try:
        agg_sql = f"""
            SELECT
                COUNT(*) AS total_matches,
                COALESCE(AVG(t.priority_score), 0.0) AS mean_priority,
                SUM(CASE WHEN t.urgency = 'critical' THEN 1 ELSE 0 END) AS critical_count,
                SUM(CASE WHEN t.duplicate_of IS NOT NULL THEN 1 ELSE 0 END) AS duplicate_count
            FROM tickets t
            LEFT JOIN categories c ON t.category_id = c.category_id
            {where_sql}
        """
        agg = conn.execute(agg_sql, params).fetchone()

        rows_sql = f"""
            SELECT
                t.ticket_id,
                t.subject,
                t.body,
                t.customer_email,
                t.order_id,
                t.urgency,
                t.status,
                t.sentiment_score,
                t.priority_score,
                t.duplicate_of,
                t.created_at,
                c.name AS category_name,
                a.name AS agent_name
            FROM tickets t
            LEFT JOIN categories c ON t.category_id = c.category_id
            LEFT JOIN agents a ON t.assigned_agent = a.agent_id
            {where_sql}
            ORDER BY t.priority_score DESC, t.ticket_id DESC
            LIMIT ?
        """
        rows = conn.execute(rows_sql, [*params, limit]).fetchall()
        categories_rows = conn.execute("SELECT name FROM categories ORDER BY name").fetchall()
    finally:
        conn.close()

    return {
        "metrics": {
            "total_matches": int(agg["total_matches"] or 0),
            "mean_priority": round(float(agg["mean_priority"] or 0.0), 2),
            "critical_count": int(agg["critical_count"] or 0),
            "duplicate_count": int(agg["duplicate_count"] or 0),
        },
        "categories": [r["name"] for r in categories_rows],
        "tickets": [dict(r) for r in rows],
    }


@app.post("/api/tickets/triage")
def triage_new_ticket(payload: TicketTriageRequest) -> dict[str, Any]:
    """Run the full ML/NLP/Deduplication/Priority pipeline on a submitted ticket."""
    try:
        pipeline = get_runtime_pipeline()
        cat_arg = None if not payload.category_name or payload.category_name == "Auto-Detect (ML)" else payload.category_name
        urg_arg = None if not payload.urgency or payload.urgency == "Auto-Detect (ML)" else payload.urgency

        result = pipeline.triage_ticket(
            subject=payload.subject.strip(),
            body=payload.body.strip(),
            customer_email=payload.customer_email.strip() if payload.customer_email else None,
            order_id=payload.order_id.strip() if payload.order_id else None,
            urgency=urg_arg,
            category_name=cat_arg,
            auto_save=True,
        )
        logger.info("API triaged ticket id=%s category=%s urgency=%s", result["ticket_id"], result["category"], result["urgency"])
        return result
    except Exception as exc:
        logger.exception("Ticket triage failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Triage error: {exc}") from exc


@app.patch("/api/tickets/{ticket_id}")
def patch_ticket_status(ticket_id: int, payload: TicketUpdateRequest) -> dict[str, Any]:
    """Update ticket status and optionally create a resolution record."""
    conn = get_connection(_DB_PATH)
    try:
        updated = update_ticket(conn, ticket_id=ticket_id, status=payload.status)
        if not updated:
            raise HTTPException(status_code=404, detail=f"Ticket #{ticket_id} not found")

        if payload.status in ("resolved", "closed") and payload.resolution_note and payload.resolution_note.strip():
            existing_res = conn.execute("SELECT resolution_id FROM resolutions WHERE ticket_id = ?", (ticket_id,)).fetchone()
            if not existing_res:
                create_resolution(conn, ticket_id=ticket_id, resolution_note=payload.resolution_note.strip())

        logger.info("Updated ticket id=%d status=%s", ticket_id, payload.status)
        return {"ticket_id": ticket_id, "status": payload.status, "updated": True}
    finally:
        conn.close()


@app.post("/api/chat")
def query_chatbot(payload: ChatRequest) -> dict[str, Any]:
    """Execute a natural language triage query through the rule-based ChatbotEngine."""
    try:
        bot = get_runtime_chatbot()
        result = bot.ask(payload.query.strip())
        return {
            "intent": result["intent"],
            "response_text": result["response_text"],
            "count": result["count"],
            "tickets": result["tickets"],
        }
    except Exception as exc:
        logger.exception("Chatbot query failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Chatbot error: {exc}") from exc


@app.get("/api/analytics")
def get_analytics_summary() -> dict[str, Any]:
    """Return SciPy Chi-Square test results, outlier counts, and EDA distributions."""
    try:
        db_path, _ = resolve_runtime_paths()
        stats = run_statistical_analysis(db_path=db_path)
        df = load_tickets_dataframe(db_path=db_path)
        cat_dist = compute_category_distribution(df)
        urg_dist = compute_urgency_distribution(df)
        status_dist = compute_status_distribution(df)
        sentiment_sum = compute_sentiment_summary(df)

        return {
            "statistics": stats,
            "distributions": {
                "category": [{"category": str(k), "count": int(v)} for k, v in cat_dist.items()],
                "urgency": [{"urgency": str(k), "count": int(v)} for k, v in urg_dist.items()],
                "status": [{"status": str(k), "count": int(v)} for k, v in status_dist.items()],
                "sentiment": sentiment_sum,
            },
        }
    except Exception as exc:
        logger.exception("Analytics endpoint failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Analytics error: {exc}") from exc
