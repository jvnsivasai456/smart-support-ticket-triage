"""Rule-based conversational query engine for support ticket triage inquiries.

Executes structured database lookups in SQLite based on parsed natural language intents,
formatting results into readable, actionable markdown responses.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from chatbot.parser import ParsedQuery, parse_query
from db.database import DEFAULT_DB_PATH, get_connection

logger = logging.getLogger(__name__)

# Emoji indicators for visual urgency cues
URGENCY_BADGES: dict[str, str] = {
    "critical": "🔴 CRITICAL",
    "high": "🟠 HIGH",
    "medium": "🟡 MEDIUM",
    "low": "🟢 LOW",
}

STATUS_BADGES: dict[str, str] = {
    "open": "📬 Open",
    "in_progress": "⚙️ In Progress",
    "resolved": "✅ Resolved",
    "closed": "📁 Closed",
}


class ChatbotEngine:
    """Conversational assistant for querying and triaging customer support tickets."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        """Initialize the ChatbotEngine.

        Args:
            db_path: Path to the SQLite support tickets database.
        """
        self.db_path = Path(db_path)

    def ask(self, query: str) -> dict[str, Any]:
        """Process a natural language user question and return a structured response.

        Args:
            query: User's question or search request.

        Returns:
            Dictionary containing:
            - 'intent': Detected intent string
            - 'response_text': Formatted markdown answer
            - 'tickets': List of matching ticket records
            - 'count': Number of matching tickets
            - 'parsed': ParsedQuery metadata
        """
        parsed = parse_query(query)
        logger.info("Chatbot received query: %r (Intent=%s)", query, parsed.intent)

        if parsed.intent == "HELP":
            return self._handle_help(parsed)
        if parsed.intent == "COUNT_TICKETS":
            return self._handle_count(parsed)
        if parsed.intent == "PRIORITY_QUEUE":
            return self._handle_priority_queue(parsed)
        if parsed.intent == "TICKET_DETAILS":
            return self._handle_ticket_details(parsed)
        if parsed.intent == "STATISTICS":
            return self._handle_statistics(parsed)
        if parsed.intent == "AGENT_WORKLOAD":
            return self._handle_agent_workload(parsed)

        # Default: LIST_TICKETS
        return self._handle_list_tickets(parsed)

    # -----------------------------------------------------------------------
    # Query Builders & DB Runners
    # -----------------------------------------------------------------------

    def _build_filter_clauses(
        self,
        parsed: ParsedQuery,
    ) -> tuple[list[str], list[Any]]:
        """Construct WHERE clauses and parameter bindings from parsed query criteria."""
        clauses: list[str] = []
        params: list[Any] = []

        if parsed.categories:
            placeholders = ",".join("?" for _ in parsed.categories)
            clauses.append(f"c.name IN ({placeholders})")
            params.extend(parsed.categories)

        if parsed.urgencies:
            placeholders = ",".join("?" for _ in parsed.urgencies)
            clauses.append(f"t.urgency IN ({placeholders})")
            params.extend(parsed.urgencies)

        if parsed.statuses:
            placeholders = ",".join("?" for _ in parsed.statuses)
            clauses.append(f"t.status IN ({placeholders})")
            params.extend(parsed.statuses)

        if parsed.time_start and parsed.time_end:
            clauses.append("t.created_at >= ? AND t.created_at <= ?")
            params.extend([parsed.time_start, parsed.time_end])
        elif parsed.time_start:
            clauses.append("t.created_at >= ?")
            params.append(parsed.time_start)

        if parsed.order_id:
            clauses.append("t.order_id LIKE ?")
            params.append(f"%{parsed.order_id.replace('#', '')}%")

        if parsed.agent_name:
            clauses.append("a.name LIKE ?")
            params.append(f"%{parsed.agent_name}%")

        if parsed.is_duplicate is True:
            clauses.append("t.duplicate_of IS NOT NULL")

        return clauses, params

    def _fetch_tickets(
        self,
        parsed: ParsedQuery,
        order_by: str = "t.priority_score DESC, t.ticket_id DESC",
    ) -> list[dict[str, Any]]:
        """Execute parameterized query to retrieve ticket rows from SQLite."""
        where_clauses, params = self._build_filter_clauses(parsed)
        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

        sql = f"""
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
            ORDER BY {order_by}
            LIMIT ?
        """
        params.append(parsed.limit)

        conn = get_connection(self.db_path)
        try:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # -----------------------------------------------------------------------
    # Intent Handlers
    # -----------------------------------------------------------------------

    def _handle_list_tickets(self, parsed: ParsedQuery) -> dict[str, Any]:
        """Handle ticket search and listing requests."""
        tickets = self._fetch_tickets(parsed)
        count = len(tickets)

        if count == 0:
            desc = self._describe_filters(parsed)
            response_text = f"No tickets found matching your criteria ({desc})."
            return {
                "intent": "LIST_TICKETS",
                "response_text": response_text,
                "tickets": [],
                "count": 0,
                "parsed": parsed,
            }

        lines = [
            f"### 📋 Found {count} Matching Ticket{'s' if count > 1 else ''}:",
            f"*{self._describe_filters(parsed)}*\n",
        ]

        for t in tickets:
            urg_badge = URGENCY_BADGES.get(t.get("urgency", ""), t.get("urgency", ""))
            status_badge = STATUS_BADGES.get(t.get("status", ""), t.get("status", ""))
            agent_str = f"Assigned: **{t['agent_name']}**" if t.get("agent_name") else "Unassigned"
            dup_str = f" *(Duplicate of #{t['duplicate_of']})*" if t.get("duplicate_of") else ""
            prio = t.get("priority_score", 0.0) or 0.0

            lines.append(
                f"- **Ticket #{t['ticket_id']}** — **{t['subject']}**\n"
                f"  • Category: `{t.get('category_name') or 'General'}` | Urgency: {urg_badge} | Priority: `{prio:.2f}`\n"
                f"  • Status: {status_badge} | {agent_str}{dup_str}"
            )

        return {
            "intent": "LIST_TICKETS",
            "response_text": "\n".join(lines),
            "tickets": tickets,
            "count": count,
            "parsed": parsed,
        }

    def _handle_count(self, parsed: ParsedQuery) -> dict[str, Any]:
        """Handle count and volume queries."""
        where_clauses, params = self._build_filter_clauses(parsed)
        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

        sql = f"""
            SELECT COUNT(*) AS total
            FROM tickets t
            LEFT JOIN categories c ON t.category_id = c.category_id
            LEFT JOIN agents a ON t.assigned_agent = a.agent_id
            {where_sql}
        """
        conn = get_connection(self.db_path)
        try:
            total_count = conn.execute(sql, params).fetchone()[0]
        finally:
            conn.close()

        desc = self._describe_filters(parsed)
        response_text = f"📊 There are **{total_count}** support tickets matching: *{desc}*."

        return {
            "intent": "COUNT_TICKETS",
            "response_text": response_text,
            "tickets": [],
            "count": total_count,
            "parsed": parsed,
        }

    def _handle_priority_queue(self, parsed: ParsedQuery) -> dict[str, Any]:
        """Handle queue ranking queries."""
        # Restrict to active tickets by default
        if not parsed.statuses:
            parsed.statuses = ["open", "in_progress"]

        tickets = self._fetch_tickets(parsed, order_by="t.priority_score DESC, t.ticket_id ASC")
        count = len(tickets)

        if count == 0:
            return {
                "intent": "PRIORITY_QUEUE",
                "response_text": "The active priority queue is currently empty! All active tickets resolved.",
                "tickets": [],
                "count": 0,
                "parsed": parsed,
            }

        lines = [
            f"### ⚡ Highest Priority Queue ({count} tickets):",
            "Ranked dynamically using base urgency, negative customer sentiment, and waiting time age bonus.\n",
        ]

        for rank, t in enumerate(tickets, 1):
            urg_badge = URGENCY_BADGES.get(t.get("urgency", ""), t.get("urgency", ""))
            prio = t.get("priority_score", 0.0) or 0.0
            sent = t.get("sentiment_score", 0.0) or 0.0
            agent = t.get("agent_name") or "Unassigned"

            lines.append(
                f"**#{rank}. Ticket #{t['ticket_id']}** (Priority: **`{prio:.2f}`**)\n"
                f"  • **{t['subject']}**\n"
                f"  • Urgency: {urg_badge} | Category: `{t.get('category_name')}` | Sentiment: `{sent:+.2f}` | Agent: **{agent}**"
            )

        return {
            "intent": "PRIORITY_QUEUE",
            "response_text": "\n".join(lines),
            "tickets": tickets,
            "count": count,
            "parsed": parsed,
        }

    def _handle_ticket_details(self, parsed: ParsedQuery) -> dict[str, Any]:
        """Handle specific ticket ID lookup."""
        if parsed.ticket_id is None:
            # Fallback to search if no specific ticket ID extracted
            return self._handle_list_tickets(parsed)

        sql = """
            SELECT
                t.*,
                c.name AS category_name,
                a.name AS agent_name,
                a.email AS agent_email,
                r.resolution_note,
                r.resolved_at
            FROM tickets t
            LEFT JOIN categories c ON t.category_id = c.category_id
            LEFT JOIN agents a ON t.assigned_agent = a.agent_id
            LEFT JOIN resolutions r ON t.ticket_id = r.ticket_id
            WHERE t.ticket_id = ?
        """
        conn = get_connection(self.db_path)
        try:
            row = conn.execute(sql, (parsed.ticket_id,)).fetchone()
            ticket = dict(row) if row else None
        finally:
            conn.close()

        if not ticket:
            return {
                "intent": "TICKET_DETAILS",
                "response_text": f"❌ Ticket **#{parsed.ticket_id}** was not found in the database.",
                "tickets": [],
                "count": 0,
                "parsed": parsed,
            }

        urg_badge = URGENCY_BADGES.get(ticket.get("urgency", ""), ticket.get("urgency", ""))
        status_badge = STATUS_BADGES.get(ticket.get("status", ""), ticket.get("status", ""))
        prio = ticket.get("priority_score", 0.0) or 0.0
        sent = ticket.get("sentiment_score", 0.0) or 0.0

        details = [
            f"### 🎫 Ticket Details: #{ticket['ticket_id']} — {ticket['subject']}",
            f"- **Status**: {status_badge}",
            f"- **Urgency**: {urg_badge}",
            f"- **Category**: `{ticket.get('category_name') or 'Uncategorized'}`",
            f"- **Priority Score**: `{prio:.2f}`",
            f"- **Sentiment Score**: `{sent:+.4f}`",
            f"- **Customer Email**: `{ticket.get('customer_email') or 'N/A'}`",
            f"- **Order Reference**: `{ticket.get('order_id') or 'N/A'}`",
            f"- **Assigned Agent**: `{ticket.get('agent_name') or 'Unassigned'}`",
            f"- **Created At**: `{ticket.get('created_at')}`",
            f"\n**Message Body:**\n> {ticket.get('body')}",
        ]

        if ticket.get("duplicate_of"):
            details.append(f"\n⚠️ **Note**: Marked as duplicate of Ticket **#{ticket['duplicate_of']}**")

        if ticket.get("resolution_note"):
            details.append(f"\n✅ **Resolution ({ticket.get('resolved_at')}):**\n> {ticket['resolution_note']}")

        return {
            "intent": "TICKET_DETAILS",
            "response_text": "\n".join(details),
            "tickets": [ticket],
            "count": 1,
            "parsed": parsed,
        }

    def _handle_statistics(self, parsed: ParsedQuery) -> dict[str, Any]:
        """Handle statistical queries regarding sentiment and category distributions."""
        conn = get_connection(self.db_path)
        try:
            stats = conn.execute("""
                SELECT
                    COUNT(*) AS total,
                    AVG(sentiment_score) AS avg_sentiment,
                    AVG(priority_score) AS avg_priority,
                    SUM(CASE WHEN urgency = 'critical' THEN 1 ELSE 0 END) AS critical_count,
                    SUM(CASE WHEN duplicate_of IS NOT NULL THEN 1 ELSE 0 END) AS duplicate_count
                FROM tickets
            """).fetchone()

            cat_stats = conn.execute("""
                SELECT c.name, COUNT(*) as cnt, AVG(t.sentiment_score) as avg_sent
                FROM tickets t
                LEFT JOIN categories c ON t.category_id = c.category_id
                GROUP BY c.name
                ORDER BY cnt DESC
            """).fetchall()
        finally:
            conn.close()

        total = stats["total"] or 0
        avg_sent = stats["avg_sentiment"] or 0.0
        avg_prio = stats["avg_priority"] or 0.0
        crit = stats["critical_count"] or 0
        dups = stats["duplicate_count"] or 0

        lines = [
            "### 📈 Support Ticket System Statistics",
            f"- **Total Tickets Ingested**: **{total:,}**",
            f"- **Average Sentiment Polarity**: **`{avg_sent:+.4f}`** ({'Negative' if avg_sent < -0.05 else 'Neutral' if avg_sent <= 0.05 else 'Positive'})",
            f"- **Average Priority Score**: **`{avg_prio:.2f}`**",
            f"- **Critical Tickets**: **{crit}**",
            f"- **Identified Duplicates**: **{dups}**\n",
            "**Category Breakdown & Average Sentiment:**",
        ]

        for r in cat_stats:
            name = r["name"] or "General"
            sent_val = r["avg_sent"] or 0.0
            lines.append(f"- **{name}**: {r['cnt']} tickets (avg sentiment: `{sent_val:+.2f}`)")

        return {
            "intent": "STATISTICS",
            "response_text": "\n".join(lines),
            "tickets": [],
            "count": total,
            "parsed": parsed,
        }

    def _handle_agent_workload(self, parsed: ParsedQuery) -> dict[str, Any]:
        """Handle agent workload and distribution queries."""
        conn = get_connection(self.db_path)
        try:
            agent_rows = conn.execute("""
                SELECT
                    a.agent_id,
                    a.name,
                    a.department,
                    COUNT(t.ticket_id) AS total_assigned,
                    SUM(CASE WHEN t.status IN ('open', 'in_progress') THEN 1 ELSE 0 END) AS active_tickets
                FROM agents a
                LEFT JOIN tickets t ON a.agent_id = t.assigned_agent
                GROUP BY a.agent_id
                ORDER BY active_tickets DESC
            """).fetchall()
        finally:
            conn.close()

        lines = ["### 👥 Agent Workload Overview:"]
        for a in agent_rows:
            active = a["active_tickets"] or 0
            total = a["total_assigned"] or 0
            dept = f" ({a['department']})" if a["department"] else ""
            lines.append(f"- **{a['name']}**{dept}: **{active}** active tickets ({total} total assigned)")

        return {
            "intent": "AGENT_WORKLOAD",
            "response_text": "\n".join(lines),
            "tickets": [],
            "count": len(agent_rows),
            "parsed": parsed,
        }

    def _handle_help(self, parsed: ParsedQuery) -> dict[str, Any]:
        """Provide usage tips and example queries."""
        help_text = (
            "### 🤖 Smart Ticket Triage Chatbot Help\n"
            "I can analyze, query, and filter customer support tickets using natural language. Try queries like:\n\n"
            "- **Filter by Urgency & Category**: `Show urgent billing tickets this week`\n"
            "- **Volume Inquiries**: `How many open technical tickets?`\n"
            "- **Priority Queue**: `Show top priority tickets` or `Highest priority queue`\n"
            "- **Order Lookup**: `List tickets for order #93841`\n"
            "- **Ticket Inspection**: `Show details of ticket #22`\n"
            "- **Duplicate Detection**: `Find duplicate tickets`\n"
            "- **Agent Workload**: `Show agent workload`\n"
            "- **Metrics & Sentiment**: `What is the average sentiment?` or `Show system stats`\n"
        )
        return {
            "intent": "HELP",
            "response_text": help_text,
            "tickets": [],
            "count": 0,
            "parsed": parsed,
        }

    def _describe_filters(self, parsed: ParsedQuery) -> str:
        """Create a human-readable summary of active query filters."""
        parts = []
        if parsed.urgencies:
            parts.append(f"urgency in ({', '.join(parsed.urgencies)})")
        if parsed.categories:
            parts.append(f"category in ({', '.join(parsed.categories)})")
        if parsed.statuses:
            parts.append(f"status in ({', '.join(parsed.statuses)})")
        if parsed.time_label:
            parts.append(f"created {parsed.time_label}")
        if parsed.order_id:
            parts.append(f"order {parsed.order_id}")
        if parsed.agent_name:
            parts.append(f"agent '{parsed.agent_name}'")
        if parsed.is_duplicate:
            parts.append("duplicates only")

        return ", ".join(parts) if parts else "all tickets"
