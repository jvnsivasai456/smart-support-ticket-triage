"""
nlp/cleaner.py
==============
Text normalisation pipeline using NLTK.

Functions
---------
tokenise          – sentence-aware word tokenisation
remove_stopwords  – filter out English stop-words
lemmatise         – WordNet lemmatisation
clean_text        – full pipeline: lowercase → tokenise → remove stopwords → lemmatise → rejoin
"""

from __future__ import annotations

import logging
import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

logger = logging.getLogger(__name__)

# Lazily initialised singletons (avoid re-loading on every call)
_STOP_WORDS: frozenset[str] | None = None
_LEMMATIZER: WordNetLemmatizer | None = None


def _get_stopwords() -> frozenset[str]:
    """Return the cached English stop-word set, loading it on first call."""
    global _STOP_WORDS
    if _STOP_WORDS is None:
        _STOP_WORDS = frozenset(stopwords.words("english"))
    return _STOP_WORDS


def _get_lemmatizer() -> WordNetLemmatizer:
    """Return the cached WordNet lemmatizer, creating it on first call."""
    global _LEMMATIZER
    if _LEMMATIZER is None:
        _LEMMATIZER = WordNetLemmatizer()
    return _LEMMATIZER


def tokenise(text: str) -> list[str]:
    """Word-tokenise *text* using NLTK's punkt tokeniser.

    Args:
        text: Raw input string.

    Returns:
        List of lowercase word tokens (punctuation included at this stage).
    """
    return word_tokenize(text.lower())


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Remove English stop-words and pure-punctuation tokens.

    Args:
        tokens: List of word tokens (lowercase).

    Returns:
        Filtered list of tokens.
    """
    stop = _get_stopwords()
    punct = set(string.punctuation)
    return [t for t in tokens if t not in stop and t not in punct and t.isalpha()]


def lemmatise(tokens: list[str]) -> list[str]:
    """Lemmatise every token using WordNet.

    Args:
        tokens: List of lowercase, cleaned tokens.

    Returns:
        Lemmatised token list.
    """
    lemmatizer = _get_lemmatizer()
    return [lemmatizer.lemmatize(t) for t in tokens]


def clean_text(text: str) -> str:
    """Full cleaning pipeline: lowercase → tokenise → remove stop-words → lemmatise → join.

    Leading/trailing whitespace and extra internal spaces are also collapsed.

    Args:
        text: Raw ticket subject or body text.

    Returns:
        A single cleaned string ready for downstream NLP/ML steps.
    """
    if not text or not text.strip():
        return ""
    tokens = tokenise(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatise(tokens)
    result = " ".join(tokens)
    logger.debug("clean_text: %d chars → %d tokens", len(text), len(tokens))
    return result
