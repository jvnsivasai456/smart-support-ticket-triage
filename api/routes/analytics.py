"""Health, EDA distribution, and SciPy statistical hypothesis testing routes."""

from __future__ import annotations

import logging
import os
from typing import Any

from fastapi import APIRouter, HTTPException

from analysis.eda import (
    compute_category_distribution,
    compute_sentiment_summary,
    compute_status_distribution,
    compute_urgency_distribution,
    load_tickets_dataframe,
)
from analysis.statistics import run_statistical_analysis
from api import deps
from db.database import get_connection, initialise_database
from vision.ocr import is_ocr_available

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Analytics & Health"])


@router.get("/health")
def health_check() -> dict[str, Any]:
    """Return system health, queue volume counts, and engine availability."""
    try:
        db_path, _ = deps.resolve_runtime_paths()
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


@router.get("/analytics")
def get_analytics_summary() -> dict[str, Any]:
    """Return SciPy Chi-Square test results, outlier counts, and EDA distributions."""
    try:
        db_path, _ = deps.resolve_runtime_paths()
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
