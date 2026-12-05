"""FastAPI backend for the Smart Customer Support Ticket Triage System.

Serves the modern 3-pane Helpdesk SPA (locally and on Vercel Serverless) and exposes
full REST endpoints for priority queue triage, multipart screenshot OCR ingestion,
ticket lifecycle management, agent workload tracking, rule-based chatbot queries,
and SciPy statistical analytics.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from algo.duplicate_detector import find_duplicate_pairs
from algo.priority_queue import calculate_priority_score
from analysis.eda import (
    compute_category_distribution,
    compute_sentiment_summary,
    compute_status_distribution,
    compute_urgency_distribution,
    load_tickets_dataframe,
)
from analysis.statistics import run_statistical_analysis
from chatbot.bot import ChatbotEngine
from data.generate_sample_data import generate_tickets
from data.loader import clean_dataframe
from db.crud import create_resolution, update_ticket
from db.database import DEFAULT_DB_PATH, get_connection, initialise_database
from ml.classifier import DEFAULT_MODELS_DIR, build_pipeline, save_model
from nlp.cleaner import clean_text
from nlp.extractor import extract_all, extract_order_ids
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


_PIPELINE: Optional[TriagePipeline] = None
_CHATBOT: Optional[ChatbotEngine] = None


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


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------

class TicketTriageRequest(BaseModel):
    """Payload for submitting and triaging a new support ticket via JSON."""

    subject: str = Field(..., min_length=1, max_length=300)
    body: str = Field(..., min_length=1, max_length=10000)
    customer_email: Optional[str] = None
    order_id: Optional[str] = None
    urgency: Optional[str] = None
    category_name: Optional[str] = None


class TicketUpdateRequest(BaseModel):
    """Payload for updating a ticket's status, urgency, agent, or resolution note."""

    status: Optional[str] = Field(default=None, pattern="^(open|in_progress|resolved|closed)$")
    urgency: Optional[str] = Field(default=None, pattern="^(low|medium|high|critical)$")
    assigned_agent: Optional[int] = None
    resolution_note: Optional[str] = None


class ChatRequest(BaseModel):
    """Payload for rule-based chatbot natural language query."""

    query: str = Field(..., min_length=1, max_length=500)


# ---------------------------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Smart Customer Support Ticket Triage System",
    version="2.0.0",
    description="Next-gen 3-pane Helpdesk API with NLP, ML classification, cosine deduplication, heap priority ranking, SciPy analytics, Vision OCR, and rule-based chatbot.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Local static file serving (Vercel serves public/** via Edge CDN automatically)
if not os.environ.get("VERCEL"):
    @app.get("/", include_in_schema=False)
    def serve_index() -> Any:
        """Serve the SPA entry page locally."""
        index_file = _PUBLIC_DIR / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return {"status": "ok", "message": "Smart Customer Support Ticket Triage API"}

    @app.get("/{asset_name}", include_in_schema=False)
    def serve_root_asset(asset_name: str) -> Any:
        """Serve root-level static assets (logo.svg, favicon.svg, app.js, styles.css) locally."""
        if asset_name in ("logo.svg", "favicon.svg", "app.js", "styles.css"):
            target = _PUBLIC_DIR / asset_name
            if target.is_file():
                return FileResponse(target)
        raise HTTPException(status_code=404, detail="Asset not found")

    @app.get("/charts/{chart_name}", include_in_schema=False)
    def serve_chart_asset(chart_name: str) -> Any:
        """Serve EDA chart PNGs locally."""
        target = (_PUBLIC_DIR / "charts" / chart_name).resolve()
        if target.parent == (_PUBLIC_DIR / "charts").resolve() and target.is_file():
            return FileResponse(target)
        raise HTTPException(status_code=404, detail="Chart not found")


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Return system health, queue volume counts, and engine availability."""
    try:
        db_path, _ = resolve_runtime_paths()
        initialise_database(db_path)
        conn = get_connection(db_path)
        try:
            total_tickets = int(conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0])
            open_tickets = int(conn.execute("SELECT COUNT(*) FROM tickets WHERE status = 'open'").fetchone()[0])
            in_progress = int(conn.execute("SELECT COUNT(*) FROM tickets WHERE status = 'in_progress'").fetchone()[0])
            resolved_tickets = int(conn.execute("SELECT COUNT(*) FROM tickets WHERE status IN ('resolved', 'closed')").fetchone()[0])
            critical_open = int(
                conn.execute("SELECT COUNT(*) FROM tickets WHERE urgency = 'critical' AND status IN ('open', 'in_progress')").fetchone()[0]
            )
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
            "resolved_tickets": resolved_tickets,
            "critical_open": critical_open,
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
    agent_id: Optional[int] = Query(default=None),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=60, ge=1, le=300),
) -> dict[str, Any]:
    """Fetch priority-ranked tickets with dynamic filtering and KPI summary."""
    db_path, _ = resolve_runtime_paths()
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
    elif status == "resolved_all":
        where_clauses.append("t.status IN ('resolved', 'closed')")
    elif status and status != "All":
        where_clauses.append("t.status = ?")
        params.append(status)

    if agent_id is not None:
        where_clauses.append("t.assigned_agent = ?")
        params.append(agent_id)

    if search and search.strip():
        like = f"%{search.strip()}%"
        where_clauses.append("(t.subject LIKE ? OR t.body LIKE ? OR t.order_id LIKE ? OR t.customer_email LIKE ?)")
        params.extend([like, like, like, like])

    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    conn = get_connection(db_path)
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
                t.assigned_agent,
                t.created_at,
                t.updated_at,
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
        agents_rows = conn.execute("SELECT agent_id, name, department FROM agents ORDER BY name").fetchall()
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
        "agents": [dict(r) for r in agents_rows],
        "tickets": [dict(r) for r in rows],
    }


@app.get("/api/tickets/{ticket_id}")
def get_ticket_detail(ticket_id: int) -> dict[str, Any]:
    """Fetch complete details, NLP entities, resolution history, and duplicates for one ticket."""
    db_path, _ = resolve_runtime_paths()
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT
                t.*,
                c.name AS category_name,
                a.name AS agent_name,
                a.email AS agent_email,
                a.department AS agent_department,
                r.resolution_note,
                r.resolved_at
            FROM tickets t
            LEFT JOIN categories c ON t.category_id = c.category_id
            LEFT JOIN agents a ON t.assigned_agent = a.agent_id
            LEFT JOIN resolutions r ON t.ticket_id = r.ticket_id
            WHERE t.ticket_id = ?
            """,
            (ticket_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Ticket #{ticket_id} not found")

        ticket = dict(row)
        child_dups = conn.execute(
            "SELECT ticket_id, subject, status, urgency FROM tickets WHERE duplicate_of = ? ORDER BY ticket_id DESC",
            (ticket_id,),
        ).fetchall()
        ticket["child_duplicates"] = [dict(d) for d in child_dups]
        ticket["entities"] = extract_all(f"{ticket.get('subject', '')} {ticket.get('body', '')}")
        return ticket
    finally:
        conn.close()


@app.post("/api/tickets/triage")
def triage_new_ticket(payload: TicketTriageRequest) -> dict[str, Any]:
    """Run the full ML/NLP/Deduplication/Priority pipeline on a JSON-submitted ticket."""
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


@app.post("/api/tickets/triage-upload")
async def triage_new_ticket_with_attachment(
    subject: str = Form(..., min_length=1, max_length=300),
    body: str = Form(..., min_length=1, max_length=10000),
    customer_email: Optional[str] = Form(default=None),
    order_id: Optional[str] = Form(default=None),
    urgency: Optional[str] = Form(default=None),
    category_name: Optional[str] = Form(default=None),
    attachment: Optional[UploadFile] = File(default=None),
) -> dict[str, Any]:
    """Triage a ticket submitted via multipart form with an optional screenshot image."""
    temp_path: Optional[Path] = None
    try:
        if attachment and attachment.filename:
            suffix = Path(attachment.filename).suffix or ".png"
            content = await attachment.read()
            if content:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(content)
                    temp_path = Path(tmp.name)

        pipeline = get_runtime_pipeline()
        cat_arg = None if not category_name or category_name == "Auto-Detect (ML)" else category_name
        urg_arg = None if not urgency or urgency == "Auto-Detect (ML)" else urgency

        result = pipeline.triage_ticket(
            subject=subject.strip(),
            body=body.strip(),
            customer_email=customer_email.strip() if customer_email else None,
            order_id=order_id.strip() if order_id else None,
            urgency=urg_arg,
            category_name=cat_arg,
            attachment_path=temp_path,
            auto_save=True,
        )
        return result
    except Exception as exc:
        logger.exception("Multipart ticket triage failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Triage upload error: {exc}") from exc
    finally:
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass


@app.patch("/api/tickets/{ticket_id}")
def patch_ticket_status(ticket_id: int, payload: TicketUpdateRequest) -> dict[str, Any]:
    """Update ticket status, urgency, assigned agent, and/or resolution note."""
    db_path, _ = resolve_runtime_paths()
    conn = get_connection(db_path)
    try:
        existing = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail=f"Ticket #{ticket_id} not found")

        updates: dict[str, Any] = {}
        if payload.status is not None:
            updates["status"] = payload.status
        if payload.urgency is not None:
            updates["urgency"] = payload.urgency
            ticket_dict = dict(existing)
            ticket_dict["urgency"] = payload.urgency
            updates["priority_score"] = calculate_priority_score(ticket_dict)
        if payload.assigned_agent is not None:
            updates["assigned_agent"] = payload.assigned_agent if payload.assigned_agent > 0 else None

        if updates:
            update_ticket(conn, ticket_id=ticket_id, **updates)

        if payload.status in ("resolved", "closed") and payload.resolution_note and payload.resolution_note.strip():
            existing_res = conn.execute("SELECT resolution_id FROM resolutions WHERE ticket_id = ?", (ticket_id,)).fetchone()
            if existing_res:
                conn.execute(
                    "UPDATE resolutions SET resolution_note = ? WHERE ticket_id = ?",
                    (payload.resolution_note.strip(), ticket_id),
                )
                conn.commit()
            else:
                create_resolution(conn, ticket_id=ticket_id, resolution_note=payload.resolution_note.strip())

        logger.info("Updated ticket id=%d fields=%s", ticket_id, list(updates.keys()))
        return {"ticket_id": ticket_id, "updated": True, **updates}
    finally:
        conn.close()


@app.get("/api/agents")
def list_agents_workload() -> dict[str, Any]:
    """Return all support agents with active, resolved, and total ticket counts."""
    db_path, _ = resolve_runtime_paths()
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT
                a.agent_id,
                a.name,
                a.email,
                a.department,
                COUNT(t.ticket_id) AS total_tickets,
                SUM(CASE WHEN t.status IN ('open', 'in_progress') THEN 1 ELSE 0 END) AS active_tickets,
                SUM(CASE WHEN t.status IN ('resolved', 'closed') THEN 1 ELSE 0 END) AS resolved_tickets,
                COALESCE(AVG(CASE WHEN t.status IN ('open', 'in_progress') THEN t.priority_score END), 0.0) AS avg_active_priority
            FROM agents a
            LEFT JOIN tickets t ON a.agent_id = t.assigned_agent
            GROUP BY a.agent_id
            ORDER BY active_tickets DESC, a.name ASC
            """
        ).fetchall()
        return {"agents": [dict(r) for r in rows]}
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
