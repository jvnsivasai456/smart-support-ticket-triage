"""Unit and integration tests for the FastAPI backend and 3-pane SPA endpoints."""

from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Any

from fastapi.testclient import TestClient
import pytest

import api.deps as deps_mod
import api.server as server_mod
from db.crud import create_agent, create_category, create_ticket
from db.database import initialise_database


@pytest.fixture
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create a FastAPI TestClient backed by an isolated temporary SQLite database."""
    db_file = tmp_path / "api_test.db"
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    initialise_database(db_file)

    conn = sqlite3.connect(str(db_file))
    conn.row_factory = sqlite3.Row
    c_bill = create_category(conn, "Billing", "Billing issues")
    c_tech = create_category(conn, "Technical", "Technical support")
    a_bob = create_agent(conn, name="Bob Agent", email="bob@test.local", department="Billing")

    create_ticket(
        conn,
        subject="Invoice charged twice",
        body="Please refund $99.50 for order #12345 on 2026-12-01. Contact user@example.com.",
        customer_email="user@example.com",
        order_id="#12345",
        category_id=c_bill,
        urgency="critical",
        status="open",
        sentiment_score=-0.72,
        priority_score=71.5,
        assigned_agent=a_bob,
    )
    create_ticket(
        conn,
        subject="Login SSO timeout",
        body="Authentication returns 504 gateway timeout.",
        category_id=c_tech,
        urgency="high",
        status="in_progress",
        sentiment_score=-0.45,
        priority_score=52.0,
    )
    conn.close()

    monkeypatch.setattr(deps_mod, "resolve_runtime_paths", lambda: (db_file, models_dir))
    deps_mod.reset_runtime_caches()

    return TestClient(server_mod.app)


class TestApiEndpoints:
    def test_static_spa_and_logo_served(self, api_client: TestClient) -> None:
        """Root HTML, custom brand PNG logo, favicon, and timing telemetry should return 200 OK."""
        res_html = api_client.get("/")
        assert res_html.status_code == 200
        assert "Smart Triage" in res_html.text
        assert "X-Process-Time-Ms" in res_html.headers

        res_logo = api_client.get("/brand-logo.png")
        assert res_logo.status_code == 200
        assert res_logo.headers["content-type"].startswith("image/png")

        res_fav = api_client.get("/favicon.png")
        assert res_fav.status_code == 200
        assert res_fav.headers["content-type"].startswith("image/png")

    def test_health_endpoint(self, api_client: TestClient) -> None:
        """GET /api/health should return system status and accurate counts."""
        res = api_client.get("/api/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "healthy"
        assert data["total_tickets"] == 2
        assert data["open_queue"] == 1
        assert data["critical_open"] == 1
        assert data["active_agents"] == 1

    def test_list_and_filter_tickets(self, api_client: TestClient) -> None:
        """GET /api/tickets should support priority ordering and urgency filtering."""
        res = api_client.get("/api/tickets?urgency=critical")
        assert res.status_code == 200
        data = res.json()
        assert data["metrics"]["total_matches"] == 1
        assert data["tickets"][0]["subject"] == "Invoice charged twice"

    def test_get_ticket_detail_with_entities(self, api_client: TestClient) -> None:
        """GET /api/tickets/{id} should return full record and extracted NLP entities."""
        res = api_client.get("/api/tickets/1")
        assert res.status_code == 200
        data = res.json()
        assert data["ticket_id"] == 1
        assert "#12345" in data["entities"]["order_ids"]
        assert "user@example.com" in data["entities"]["emails"]

    def test_triage_new_ticket_and_patch(self, api_client: TestClient) -> None:
        """POST /api/tickets/triage and PATCH /api/tickets/{id} should persist updates."""
        triage_res = api_client.post(
            "/api/tickets/triage",
            json={
                "subject": "App crashes on export",
                "body": "Exporting CSV crashes every time for order #88776.",
                "category_name": "Technical",
                "urgency": "high",
            },
        )
        assert triage_res.status_code == 200
        triaged = triage_res.json()
        new_id = triaged["ticket_id"]
        assert new_id >= 3
        assert triaged["order_id"] == "#88776"

        patch_res = api_client.patch(
            f"/api/tickets/{new_id}",
            json={
                "status": "resolved",
                "urgency": "medium",
                "resolution_note": "Patched CSV exporter null guard.",
            },
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["updated"] is True

        detail = api_client.get(f"/api/tickets/{new_id}").json()
        assert detail["status"] == "resolved"
        assert detail["resolution_note"] == "Patched CSV exporter null guard."

    def test_agents_chatbot_and_analytics_endpoints(self, api_client: TestClient) -> None:
        """GET /api/agents, POST /api/chat, and GET /api/analytics should return valid payloads."""
        agents_res = api_client.get("/api/agents")
        assert agents_res.status_code == 200
        assert agents_res.json()["agents"][0]["name"] == "Bob Agent"

        chat_res = api_client.post("/api/chat", json={"query": "Show urgent billing tickets"})
        assert chat_res.status_code == 200
        assert chat_res.json()["intent"] == "LIST_TICKETS"
        assert chat_res.json()["count"] >= 1

        analytics_res = api_client.get("/api/analytics")
        assert analytics_res.status_code == 200
        analytics = analytics_res.json()
        assert analytics["statistics"]["total_tickets"] == 2
        assert len(analytics["distributions"]["category"]) == 2

    def test_sort_and_bulk_ticket_update(self, api_client: TestClient) -> None:
        """GET /api/tickets should support sort modes and POST /api/tickets/bulk should batch-update rows."""
        sorted_res = api_client.get("/api/tickets?sort=sentiment")
        assert sorted_res.status_code == 200
        tickets = sorted_res.json()["tickets"]
        assert len(tickets) == 2
        assert tickets[0]["sentiment_score"] <= tickets[1]["sentiment_score"]

        bulk_res = api_client.post(
            "/api/tickets/bulk",
            json={"ticket_ids": [1, 2], "status": "resolved"},
        )
        assert bulk_res.status_code == 200
        assert bulk_res.json()["updated_count"] == 2
        assert api_client.get("/api/tickets/1").json()["status"] == "resolved"
        assert api_client.get("/api/tickets/2").json()["status"] == "resolved"
