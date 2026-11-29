# db/__init__.py
"""Database package — exposes the connection factory, initialiser, and CRUD helpers."""

from .database import get_connection, initialise_database
from .crud import (
    create_agent, get_agent, list_agents, update_agent, delete_agent,
    create_category, get_category, get_category_by_name, list_categories, delete_category,
    create_ticket, get_ticket, list_tickets, update_ticket, delete_ticket,
    create_resolution, get_resolution, list_resolutions, delete_resolution,
)

__all__ = [
    "get_connection",
    "initialise_database",
    # agents
    "create_agent", "get_agent", "list_agents", "update_agent", "delete_agent",
    # categories
    "create_category", "get_category", "get_category_by_name", "list_categories", "delete_category",
    # tickets
    "create_ticket", "get_ticket", "list_tickets", "update_ticket", "delete_ticket",
    # resolutions
    "create_resolution", "get_resolution", "list_resolutions", "delete_resolution",
]
