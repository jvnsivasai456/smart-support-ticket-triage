"""
conftest.py
===========
Shared pytest configuration for the Smart Customer Support Ticket Triage System.
Adds the project root to sys.path so all packages resolve correctly.
"""
import sys
from pathlib import Path

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).parent))
