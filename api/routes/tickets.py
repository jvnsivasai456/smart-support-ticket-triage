"""Ticket ingestion, priority queue listing, inspection, and mutation routes."""

from __future__ import annotations

import logging
from pathlib import Path
import tempfile
from typing import Any, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from algo.priority_queue import calculate_priority_score
from api import deps
from db.crud import create_resolution, update_ticket
from db.database import get_connection
from nlp.extractor import extract_all

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/tickets", tags=["Tickets"])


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


class BulkTicketUpdateRequest(BaseModel):
    """Payload for updating status, urgency, or assignee across multiple tickets."""

    ticket_ids: list[int] = Field(..., min_length=1, max_length=100)
    status: Optional[str] = Field(default=None, pattern="^(open|in_progress|resolved|closed)$")
    urgency: Optional[str] = Field(default=None, pattern="^(low|medium|high|critical)$")
    assigned_agent: Optional[int] = None


_SORT_CLAUSES: dict[str, str] = {
    "priority": "t.priority_score DESC, t.ticket_id DESC",
    "newest": "t.created_at DESC, t.ticket_id DESC",
    "oldest": "t.created_at ASC, t.ticket_id ASC",
    "sentiment": "t.sentiment_score ASC, t.priority_score DESC",
}


@router.get("")
def list_triaged_tickets(
    category: Optional[str] = Query(default=None),
    urgency: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default="active"),
    agent_id: Optional[int] = Query(default=None),
    search: Optional[str] = Query(default=None),
    sort: str = Query(default="priority", pattern="^(priority|newest|oldest|sentiment)$"),
    limit: int = Query(default=60, ge=1, le=300),
) -> dict[str, Any]:
    """Fetch priority-ranked tickets with dynamic filtering and KPI summary."""
    db_path, _ = deps.resolve_runtime_paths()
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

        order_sql = _SORT_CLAUSES.get(sort, _SORT_CLAUSES["priority"])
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
            ORDER BY {order_sql}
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


@router.get("/{ticket_id}")
def get_ticket_detail(ticket_id: int) -> dict[str, Any]:
    """Fetch complete details, NLP entities, resolution history, and duplicates for one ticket."""
    db_path, _ = deps.resolve_runtime_paths()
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


@router.post("/triage")
def triage_new_ticket(payload: TicketTriageRequest) -> dict[str, Any]:
    """Run the full ML/NLP/Deduplication/Priority pipeline on a JSON-submitted ticket."""
    try:
        pipeline = deps.get_runtime_pipeline()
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


@router.post("/triage-upload")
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

        pipeline = deps.get_runtime_pipeline()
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


@router.post("/bulk")
def bulk_update_tickets(payload: BulkTicketUpdateRequest) -> dict[str, Any]:
    """Batch update status, urgency, or assigned agent across selected tickets."""
    if payload.status is None and payload.urgency is None and payload.assigned_agent is None:
        raise HTTPException(status_code=400, detail="Provide status, urgency, or assigned_agent to update")

    db_path, _ = deps.resolve_runtime_paths()
    conn = get_connection(db_path)
    updated_ids: list[int] = []
    try:
        for tid in payload.ticket_ids:
            existing = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (tid,)).fetchone()
            if not existing:
                continue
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
                update_ticket(conn, ticket_id=tid, **updates)
                updated_ids.append(tid)
        logger.info("Bulk updated %d tickets", len(updated_ids))
        return {"updated_count": len(updated_ids), "ticket_ids": updated_ids}
    finally:
        conn.close()


@router.patch("/{ticket_id}")
def patch_ticket_status(ticket_id: int, payload: TicketUpdateRequest) -> dict[str, Any]:
    """Update ticket status, urgency, assigned agent, and/or resolution note."""
    db_path, _ = deps.resolve_runtime_paths()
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
