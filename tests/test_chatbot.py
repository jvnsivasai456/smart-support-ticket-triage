"""Unit and integration tests for the rule-based support ticket triage chatbot."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import pytest

from chatbot.bot import ChatbotEngine
from chatbot.parser import (
    extract_agent_name,
    extract_categories,
    extract_identifiers,
    extract_limit,
    extract_statuses,
    extract_time_filter,
    extract_urgencies,
    parse_query,
)
from db.crud import create_agent, create_category, create_ticket
from db.database import initialise_database


# ===========================================================================
# Parser Unit Tests
# ===========================================================================

class TestQueryParser:
    def test_parse_urgent_billing_this_week(self) -> None:
        """Parse 'Show urgent billing tickets this week' into categories, urgencies, time."""
        pq = parse_query("Show urgent billing tickets this week")
        assert pq.intent == "LIST_TICKETS"
        assert "Billing" in pq.categories
        assert any(u in pq.urgencies for u in ("critical", "high"))
        assert pq.time_label == "this week"
        assert pq.time_start is not None

    def test_parse_how_many_open_technical(self) -> None:
        """Parse 'How many open technical tickets?' into COUNT intent and filters."""
        pq = parse_query("How many open technical tickets?")
        assert pq.intent == "COUNT_TICKETS"
        assert "Technical" in pq.categories
        assert "open" in pq.statuses

    def test_parse_priority_queue(self) -> None:
        """Parse 'Show top 5 highest priority tickets' into PRIORITY_QUEUE intent and limit 5."""
        pq = parse_query("Show top 5 highest priority tickets")
        assert pq.intent == "PRIORITY_QUEUE"
        assert pq.limit == 5

    def test_parse_order_and_ticket_ids(self) -> None:
        """Parse order numbers and specific ticket IDs."""
        order_id, ticket_id = extract_identifiers("Where is order #93841?")
        assert order_id == "#93841"

        order_id2, ticket_id2 = extract_identifiers("Please check ticket #42 regarding shipment")
        assert ticket_id2 == 42

    def test_parse_agent_name(self) -> None:
        """Extract agent name target from query text."""
        assert extract_agent_name("Show tickets assigned to Alice Smith") == "Alice Smith"
        assert extract_agent_name("List all tickets by Bob") == "Bob"

    def test_parse_time_filters(self) -> None:
        """Verify date window boundaries for relative time phrases."""
        start, end, label = extract_time_filter("Show tickets created today")
        assert label == "today"
        assert start is not None and end is not None

        start_m, end_m, label_m = extract_time_filter("Tickets this month")
        assert label_m == "this month"

    def test_parse_help_intent(self) -> None:
        """'help', '?', 'what can you do' should map to HELP intent."""
        for text in ("help", "HELP", "?", "commands", "what can you do"):
            assert parse_query(text).intent == "HELP"


# ===========================================================================
# Chatbot Engine Integration Tests
# ===========================================================================

@pytest.fixture
def test_chatbot(tmp_path: Path) -> ChatbotEngine:
    """Fixture providing a populated test database and ChatbotEngine instance."""
    db_file = tmp_path / "test_chat.db"
    initialise_database(db_file)

    conn = sqlite3.connect(str(db_file))
    conn.row_factory = sqlite3.Row

    # Seed categories
    c_bill = create_category(conn, "Billing", "Billing & Payments")
    c_tech = create_category(conn, "Technical", "Bugs & Tech Issues")

    # Seed agents
    a1 = create_agent(conn, name="Bob Agent", email="bob@support.com", department="Billing")
    a2 = create_agent(conn, name="Sarah Tech", email="sarah@support.com", department="Technical")

    # Seed tickets
    create_ticket(
        conn,
        subject="Payment failed for subscription",
        body="Charge was declined on my Visa card for order #112233",
        customer_email="user1@example.com",
        order_id="#112233",
        category_id=c_bill,
        urgency="critical",
        status="open",
        sentiment_score=-0.75,
        priority_score=68.5,
        assigned_agent=a1,
    )
    create_ticket(
        conn,
        subject="Login error 500",
        body="Cannot authenticate via SSO",
        customer_email="user2@example.com",
        category_id=c_tech,
        urgency="high",
        status="open",
        sentiment_score=-0.40,
        priority_score=45.0,
        assigned_agent=a2,
    )
    create_ticket(
        conn,
        subject="Refund processed",
        body="Refund for order #4455 was completed",
        order_id="#4455",
        category_id=c_bill,
        urgency="low",
        status="resolved",
        sentiment_score=0.80,
        priority_score=10.0,
        assigned_agent=a1,
    )
    conn.close()

    return ChatbotEngine(db_path=db_file)


class TestChatbotEngine:
    def test_ask_list_urgent_billing(self, test_chatbot: ChatbotEngine) -> None:
        """Ask for urgent billing tickets and verify matches returned."""
        res = test_chatbot.ask("Show urgent billing tickets")
        assert res["intent"] == "LIST_TICKETS"
        assert res["count"] >= 1
        assert "Payment failed" in res["response_text"]
        assert any(t["subject"] == "Payment failed for subscription" for t in res["tickets"])

    def test_ask_count_open_technical(self, test_chatbot: ChatbotEngine) -> None:
        """Ask for volume count of open technical tickets."""
        res = test_chatbot.ask("How many open technical tickets?")
        assert res["intent"] == "COUNT_TICKETS"
        assert res["count"] == 1
        assert "1" in res["response_text"]

    def test_ask_priority_queue(self, test_chatbot: ChatbotEngine) -> None:
        """Ask for highest priority tickets in the queue."""
        res = test_chatbot.ask("Show top priority tickets")
        assert res["intent"] == "PRIORITY_QUEUE"
        assert res["count"] >= 1
        # Highest priority ticket should be listed first
        assert res["tickets"][0]["priority_score"] >= res["tickets"][-1]["priority_score"]

    def test_ask_ticket_details_found(self, test_chatbot: ChatbotEngine) -> None:
        """Ask for details on ticket #1."""
        res = test_chatbot.ask("Show details for ticket #1")
        assert res["intent"] == "TICKET_DETAILS"
        assert res["count"] == 1
        assert "Payment failed for subscription" in res["response_text"]
        assert "user1@example.com" in res["response_text"]

    def test_ask_ticket_details_not_found(self, test_chatbot: ChatbotEngine) -> None:
        """Ask for a non-existent ticket ID."""
        res = test_chatbot.ask("Show ticket #99999")
        assert res["intent"] == "TICKET_DETAILS"
        assert res["count"] == 0
        assert "not found" in res["response_text"].lower()

    def test_ask_statistics_summary(self, test_chatbot: ChatbotEngine) -> None:
        """Ask for system statistics and average sentiment."""
        res = test_chatbot.ask("What is the average sentiment?")
        assert res["intent"] == "STATISTICS"
        assert "Total Tickets Ingested" in res["response_text"]
        assert "Category Breakdown" in res["response_text"]

    def test_ask_agent_workload(self, test_chatbot: ChatbotEngine) -> None:
        """Ask for agent workload breakdown."""
        res = test_chatbot.ask("Show agent workload")
        assert res["intent"] == "AGENT_WORKLOAD"
        assert "Bob Agent" in res["response_text"]
        assert "Sarah Tech" in res["response_text"]

    def test_ask_help(self, test_chatbot: ChatbotEngine) -> None:
        """Ask for help command guide."""
        res = test_chatbot.ask("help")
        assert res["intent"] == "HELP"
        assert "Smart Ticket Triage Chatbot Help" in res["response_text"]
