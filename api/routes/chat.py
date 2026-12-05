"""Rule-based conversational triage assistant routes."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from api import deps

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["Chatbot"])


class ChatRequest(BaseModel):
    """Payload for rule-based chatbot natural language query."""

    query: str = Field(..., min_length=1, max_length=500)


@router.post("")
def query_chatbot(payload: ChatRequest) -> dict[str, Any]:
    """Execute a natural language triage query through the rule-based ChatbotEngine."""
    try:
        bot = deps.get_runtime_chatbot()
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
