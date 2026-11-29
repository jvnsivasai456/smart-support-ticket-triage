"""
main.py
=======
Entry-point for the Smart Customer Support Ticket Triage System pipeline.
Steps are added here progressively as the project grows.
"""
from __future__ import annotations

import logging
from pathlib import Path

from db.database import initialise_database, DEFAULT_DB_PATH

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Run the full triage pipeline (grows with each step)."""
    logger.info("=== Smart Customer Support Ticket Triage System ===")

    # Step 1 — initialise database
    db_path = DEFAULT_DB_PATH
    logger.info("Initialising database at %s", db_path)
    initialise_database(db_path)
    logger.info("Database ready.")

    # Subsequent steps will be added here.


if __name__ == "__main__":
    main()
