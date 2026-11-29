"""Query parser module for natural language support ticket triage chatbot.

Extracts structured intent, categories, urgencies, statuses, timeframes, order IDs,
and agent names from natural language user prompts using rule-based pattern matching.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Known categories and common synonyms
CATEGORY_SYNONYMS: dict[str, list[str]] = {
    "Billing": ["billing", "bill", "invoice", "payment", "charge", "refund", "receipt", "charged", "pricing"],
    "Technical": ["technical", "tech", "bug", "crash", "error", "broken", "login", "outage", "slow", "system"],
    "Shipping": ["shipping", "shipment", "delivery", "tracking", "courier", "package", "transit", "delivered"],
    "Account": ["account", "password", "profile", "auth", "login", "signup", "username", "mfa"],
    "Product": ["product", "item", "defect", "damaged", "warranty", "feature", "specs"],
    "Returns": ["return", "returns", "exchange", "replacement", "rma"],
    "General Inquiry": ["general", "inquiry", "info", "question", "help", "inquiries"],
}

# Urgency keywords
URGENCY_SYNONYMS: dict[str, list[str]] = {
    "critical": ["critical", "emergency", "blocker", "p0", "severe", "down"],
    "high": ["high", "urgent", "p1", "priority", "asap", "immediate"],
    "medium": ["medium", "normal", "moderate", "standard", "p2"],
    "low": ["low", "minor", "trivial", "p3", "cosmetic"],
}

# Status keywords
STATUS_SYNONYMS: dict[str, list[str]] = {
    "open": ["open", "new", "unresolved", "pending"],
    "in_progress": ["in progress", "in-progress", "working", "assigned", "active"],
    "resolved": ["resolved", "fixed", "done"],
    "closed": ["closed", "archived", "completed"],
}


@dataclass
class ParsedQuery:
    """Structured representation of a parsed natural language query."""
    intent: str
    original_query: str
    categories: list[str] = field(default_factory=list)
    urgencies: list[str] = field(default_factory=list)
    statuses: list[str] = field(default_factory=list)
    time_start: Optional[str] = None
    time_end: Optional[str] = None
    time_label: Optional[str] = None
    order_id: Optional[str] = None
    ticket_id: Optional[int] = None
    agent_name: Optional[str] = None
    is_duplicate: Optional[bool] = None
    limit: int = 10


def extract_categories(text: str) -> list[str]:
    """Identify customer support category mentions in query text.

    Args:
        text: Input query string.

    Returns:
        List of matched canonical category names.
    """
    lower = text.lower()
    matched = []
    for canon, syns in CATEGORY_SYNONYMS.items():
        for syn in syns:
            if re.search(r"\b" + re.escape(syn) + r"\b", lower):
                matched.append(canon)
                break
    return matched


def extract_urgencies(text: str) -> list[str]:
    """Identify urgency constraints in query text.

    Args:
        text: Input query string.

    Returns:
        List of matched canonical urgency levels ('low', 'medium', 'high', 'critical').
    """
    lower = text.lower()
    matched = []
    # If "urgent" is mentioned alone without critical/high, match both high and critical
    if "urgent" in lower and "critical" not in lower and "high" not in lower:
        return ["critical", "high"]

    for canon, syns in URGENCY_SYNONYMS.items():
        for syn in syns:
            if re.search(r"\b" + re.escape(syn) + r"\b", lower):
                matched.append(canon)
                break
    return matched


def extract_statuses(text: str) -> list[str]:
    """Identify ticket status constraints in query text.

    Args:
        text: Input query string.

    Returns:
        List of matched canonical statuses ('open', 'in_progress', 'resolved', 'closed').
    """
    lower = text.lower()
    matched = []
    for canon, syns in STATUS_SYNONYMS.items():
        for syn in syns:
            if re.search(r"\b" + re.escape(syn) + r"\b", lower):
                matched.append(canon)
                break
    return matched


def extract_time_filter(
    text: str,
    reference_dt: Optional[datetime] = None,
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Parse relative time phrases like 'this week', 'today', 'yesterday', 'past 30 days'.

    Args:
        text: Input query string.
        reference_dt: Datetime anchor (defaults to current UTC/local time).

    Returns:
        Tuple of (start_iso_str, end_iso_str, human_label).
    """
    lower = text.lower()
    ref = reference_dt or datetime(2026, 11, 29, 23, 59, 59)

    if "today" in lower:
        start = ref.replace(hour=0, minute=0, second=0, microsecond=0)
        end = ref.replace(hour=23, minute=59, second=59, microsecond=0)
        return start.strftime("%Y-%m-%d %H:%M:%S"), end.strftime("%Y-%m-%d %H:%M:%S"), "today"

    if "yesterday" in lower:
        start = (ref - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        end = (ref - timedelta(days=1)).replace(hour=23, minute=59, second=59, microsecond=0)
        return start.strftime("%Y-%m-%d %H:%M:%S"), end.strftime("%Y-%m-%d %H:%M:%S"), "yesterday"

    if "this week" in lower or "past week" in lower or "last 7 days" in lower or "past 7 days" in lower:
        start = ref - timedelta(days=7)
        return start.strftime("%Y-%m-%d %H:%M:%S"), ref.strftime("%Y-%m-%d %H:%M:%S"), "this week"

    if "this month" in lower or "past month" in lower or "past 30 days" in lower or "last 30 days" in lower:
        start = ref - timedelta(days=30)
        return start.strftime("%Y-%m-%d %H:%M:%S"), ref.strftime("%Y-%m-%d %H:%M:%S"), "this month"

    if "this year" in lower or "past year" in lower:
        start = ref - timedelta(days=365)
        return start.strftime("%Y-%m-%d %H:%M:%S"), ref.strftime("%Y-%m-%d %H:%M:%S"), "this year"

    return None, None, None


def extract_identifiers(text: str) -> tuple[Optional[str], Optional[int]]:
    """Extract order ID or primary ticket ID from prompt text.

    Args:
        text: Input query string.

    Returns:
        Tuple of (order_id, ticket_id).
    """
    order_id = None
    ticket_id = None

    # Order ID patterns: order #12345 or #12345 or ORD-12345
    order_match = re.search(r"(?:order\s*(?:id|num|number)?\s*#?\s*([A-Za-z0-9_-]+))", text, re.IGNORECASE)
    if order_match:
        val = order_match.group(1).strip()
        order_id = val if val.startswith("#") else f"#{val}"
    else:
        hash_match = re.search(r"(?<!\w)(#[0-9]{4,8})\b", text)
        if hash_match:
            order_id = hash_match.group(1)

    # Ticket ID patterns: ticket #123 or ticket 123
    ticket_match = re.search(r"\bticket\s*#?\s*(\d{1,6})\b", text, re.IGNORECASE)
    if ticket_match:
        ticket_id = int(ticket_match.group(1))

    return order_id, ticket_id


def extract_agent_name(text: str) -> Optional[str]:
    """Extract agent name target from query text like 'assigned to Bob' or 'agent Alice'.

    Args:
        text: Input query string.

    Returns:
        Extracted agent name or None.
    """
    match = re.search(r"(?:assigned to|agent|handler|by)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", text)
    if match:
        name = match.group(1).strip()
        # Exclude common non-name words
        if name.lower() not in ("urgent", "today", "high", "billing", "me", "support"):
            return name
    return None


def extract_limit(text: str, default: int = 10) -> int:
    """Extract requested result limit like 'top 5' or 'first 20'.

    Args:
        text: Input query string.
        default: Default limit if unspecified.

    Returns:
        Extracted integer limit capped between 1 and 100.
    """
    match = re.search(r"\b(?:top|first|show|limit)\s*(\d{1,3})\b", text, re.IGNORECASE)
    if match:
        return max(1, min(100, int(match.group(1))))
    return default


def detect_intent(text: str) -> str:
    """Classify the primary intent of the user prompt.

    Args:
        text: Input query string.

    Returns:
        Intent label: 'HELP', 'COUNT_TICKETS', 'PRIORITY_QUEUE', 'TICKET_DETAILS',
        'STATISTICS', 'AGENT_WORKLOAD', or 'LIST_TICKETS'.
    """
    lower = text.lower().strip()

    if not lower or lower in ("help", "commands", "what can you do", "info", "?"):
        return "HELP"

    if re.search(r"\b(how many|count|total number of|number of)\b", lower):
        return "COUNT_TICKETS"

    if re.search(r"\b(priority queue|highest priority|top priority|urgent queue|next tickets|priority ranking)\b", lower):
        return "PRIORITY_QUEUE"

    if re.search(r"\b(ticket\s*#?\s*\d+|details of ticket|lookup ticket)\b", lower):
        return "TICKET_DETAILS"

    if re.search(r"\b(sentiment|stats|statistics|average sentiment|summary of|overview|eda)\b", lower):
        return "STATISTICS"

    if re.search(r"\b(agent workload|agent load|agents load|who is working on|tickets per agent)\b", lower):
        return "AGENT_WORKLOAD"

    return "LIST_TICKETS"


def parse_query(
    query: str,
    reference_dt: Optional[datetime] = None,
) -> ParsedQuery:
    """Parse a natural language query into a structured ParsedQuery object.

    Args:
        query: User input query string.
        reference_dt: Optional datetime anchor for relative dates.

    Returns:
        Configured :class:`ParsedQuery` instance.
    """
    intent = detect_intent(query)
    categories = extract_categories(query)
    urgencies = extract_urgencies(query)
    statuses = extract_statuses(query)
    t_start, t_end, t_label = extract_time_filter(query, reference_dt=reference_dt)
    order_id, ticket_id = extract_identifiers(query)
    agent_name = extract_agent_name(query)
    limit = extract_limit(query, default=10)

    # Check duplicate filter
    is_duplicate: Optional[bool] = None
    if "duplicate" in query.lower():
        is_duplicate = True

    return ParsedQuery(
        intent=intent,
        original_query=query,
        categories=categories,
        urgencies=urgencies,
        statuses=statuses,
        time_start=t_start,
        time_end=t_end,
        time_label=t_label,
        order_id=order_id,
        ticket_id=ticket_id,
        agent_name=agent_name,
        is_duplicate=is_duplicate,
        limit=limit,
    )
