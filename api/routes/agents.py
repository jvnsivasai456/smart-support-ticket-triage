"""Support agent directory and workload balancing routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from api import deps
from db.database import get_connection

router = APIRouter(prefix="/api/agents", tags=["Agents"])


@router.get("")
def list_agents_workload() -> dict[str, Any]:
    """Return all support agents with active, resolved, and total ticket counts."""
    db_path, _ = deps.resolve_runtime_paths()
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
