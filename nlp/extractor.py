"""
nlp/extractor.py
================
Regex-based entity extraction from support ticket text.

Extracted entities
------------------
* **order_ids**   – patterns like ``ORD-XXXXX`` or ``#12345``
* **emails**      – RFC-5322-lite e-mail addresses
* **dates**       – common date formats (YYYY-MM-DD, DD/MM/YYYY, Month DD YYYY, etc.)
* **amounts**     – dollar/currency amounts (``$12.99``, ``USD 50``)

All extractors return plain Python lists so results are JSON-serialisable.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Compiled patterns (compiled once at import time for performance)
# ---------------------------------------------------------------------------

_ORDER_ID_RE = re.compile(
    r"""
    (?:
        \b(ORD-[A-Z0-9]{3,10})               # ORD-ABC12
      | \b(ORDER[-_#]?\d{4,10})               # ORDER-12345 / ORDER_12345
      | (?<!\w)(\#\d{4,10})                   # #12345  (# is non-word, need lookbehind)
      | \b([A-Z]{2,4}-\d{4,10})               # TKT-00001 / REF-9999
    )
    """,
    re.VERBOSE | re.IGNORECASE,
)

_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)

_DATE_RE = re.compile(
    r"""
    \b(
        \d{4}-\d{2}-\d{2}                              # 2025-01-15
      | \d{1,2}/\d{1,2}/\d{2,4}                        # 15/01/2025 or 1/5/25
      | \d{1,2}-\d{1,2}-\d{2,4}                        # 15-01-2025
      | (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}
                                                        # January 15, 2025
      | \d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}
                                                        # 15 Jan 2025
    )\b
    """,
    re.VERBOSE | re.IGNORECASE,
)

_AMOUNT_RE = re.compile(
    r"""
    (?<!\w)(
        \$\s?\d{1,6}(?:\.\d{2})?          # $12.99 / $ 1000  ($ is non-word)
      | USD\s?\d{1,6}(?:\.\d{2})?         # USD 50
      | \d{1,6}(?:\.\d{2})?\s?(?:USD|GBP|EUR)  # 50 USD
    )
    """,
    re.VERBOSE | re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Public extractors
# ---------------------------------------------------------------------------

def extract_order_ids(text: str) -> list[str]:
    """Extract all order-ID-like tokens from *text*.

    Args:
        text: Raw or cleaned ticket text.

    Returns:
        Deduplicated list of matched order-ID strings (uppercase).
    """
    # findall returns tuples of groups when there are multiple groups
    raw_matches = _ORDER_ID_RE.findall(text)
    seen: dict[str, None] = {}
    for match in raw_matches:
        # match is a tuple of groups; pick the first non-empty group
        token = next((g for g in match if g), None) if isinstance(match, tuple) else match
        if token:
            seen[token.upper()] = None
    return list(seen.keys())


def extract_emails(text: str) -> list[str]:
    """Extract all e-mail addresses from *text*.

    Args:
        text: Raw ticket text.

    Returns:
        Deduplicated list of matched e-mail addresses (lowercase).
    """
    matches = _EMAIL_RE.findall(text)
    return list(dict.fromkeys(m.lower() for m in matches))


def extract_dates(text: str) -> list[str]:
    """Extract date-like strings from *text*.

    Args:
        text: Raw ticket text.

    Returns:
        List of matched date strings (preserving original formatting).
    """
    return _DATE_RE.findall(text)


def extract_amounts(text: str) -> list[str]:
    """Extract currency/amount strings from *text*.

    Args:
        text: Raw ticket text.

    Returns:
        List of matched amount strings.
    """
    raw = _AMOUNT_RE.findall(text)
    # findall returns tuples when groups are used; flatten
    result = []
    for m in raw:
        token = next((g for g in m if g), None) if isinstance(m, tuple) else m
        if token:
            result.append(token.strip())
    return result


def extract_all(text: str) -> dict[str, list[str]]:
    """Run all extractors and return a consolidated results dict.

    Args:
        text: Raw ticket subject + body (or either alone).

    Returns:
        Dict with keys ``order_ids``, ``emails``, ``dates``, ``amounts``,
        each mapping to a list of matched strings.
    """
    result = {
        "order_ids": extract_order_ids(text),
        "emails":    extract_emails(text),
        "dates":     extract_dates(text),
        "amounts":   extract_amounts(text),
    }
    logger.debug(
        "extract_all found order_ids=%d emails=%d dates=%d amounts=%d",
        len(result["order_ids"]), len(result["emails"]),
        len(result["dates"]), len(result["amounts"]),
    )
    return result
