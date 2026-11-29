"""
nlp/sentiment.py
================
Sentiment analysis for support tickets using NLTK VADER.

VADER (Valence Aware Dictionary and sEntiment Reasoner) is rule-based and
requires no training data, making it ideal for short, informal support text.

Sentiment score conventions
----------------------------
* ``compound`` in ``[-1.0, 1.0]``:  < -0.05 → negative,  > 0.05 → positive
* ``pos``, ``neg``, ``neu`` in ``[0.0, 1.0]``: proportional scores
* ``label``: human-readable ``"positive"``, ``"neutral"``, or ``"negative"``
"""

from __future__ import annotations

import logging
from typing import TypedDict

from nltk.sentiment.vader import SentimentIntensityAnalyzer

logger = logging.getLogger(__name__)

# Singleton analyser — VADER lexicon load is expensive; share one instance.
_ANALYSER: SentimentIntensityAnalyzer | None = None


def _get_analyser() -> SentimentIntensityAnalyzer:
    """Return (and cache) the VADER SentimentIntensityAnalyzer."""
    global _ANALYSER
    if _ANALYSER is None:
        _ANALYSER = SentimentIntensityAnalyzer()
        logger.debug("VADER analyser initialised.")
    return _ANALYSER


class SentimentResult(TypedDict):
    """Typed dict returned by :func:`analyse_sentiment`."""
    compound: float
    pos: float
    neu: float
    neg: float
    label: str


def analyse_sentiment(text: str) -> SentimentResult:
    """Score the sentiment of *text* using VADER.

    Args:
        text: Raw or lightly cleaned ticket text (subject + body recommended).

    Returns:
        A :class:`SentimentResult` dict with ``compound``, ``pos``, ``neu``,
        ``neg`` floats and a ``label`` string.
    """
    if not text or not text.strip():
        return SentimentResult(compound=0.0, pos=0.0, neu=1.0, neg=0.0, label="neutral")

    analyser = _get_analyser()
    scores: dict[str, float] = analyser.polarity_scores(text)

    compound = scores["compound"]
    if compound >= 0.05:
        label = "positive"
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"

    result = SentimentResult(
        compound=round(compound, 4),
        pos=round(scores["pos"], 4),
        neu=round(scores["neu"], 4),
        neg=round(scores["neg"], 4),
        label=label,
    )
    logger.debug("sentiment label=%s compound=%.4f", label, compound)
    return result


def score_compound(text: str) -> float:
    """Return only the VADER compound score for *text*.

    Convenience wrapper used by the pipeline to store a single float
    in the ``tickets.sentiment_score`` column.

    Args:
        text: Ticket text to score.

    Returns:
        Compound score in ``[-1.0, 1.0]``.
    """
    return analyse_sentiment(text)["compound"]
