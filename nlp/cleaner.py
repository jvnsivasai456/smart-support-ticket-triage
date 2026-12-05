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
import os
from pathlib import Path
import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

logger = logging.getLogger(__name__)

_NLTK_TMP_DIR = "/tmp/nltk_data"
if os.path.isdir("/tmp") and _NLTK_TMP_DIR not in nltk.data.path:
    nltk.data.path.append(_NLTK_TMP_DIR)

# Fallback stopwords if NLTK data cannot be downloaded in offline environments
_FALLBACK_STOPWORDS: frozenset[str] = frozenset({
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "he", "him", "his", "she", "her", "hers", "it", "its", "they",
    "them", "their", "theirs", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "s", "t", "can",
    "will", "just", "don", "should", "now",
})

# Lazily initialised singletons (avoid re-loading on every call)
_STOP_WORDS: frozenset[str] | None = None
_LEMMATIZER: WordNetLemmatizer | None = None


def _ensure_nltk_resource(resource_name: str) -> None:
    """Download an NLTK resource into /tmp/nltk_data if missing."""
    try:
        target_dir = _NLTK_TMP_DIR if os.path.isdir("/tmp") else None
        if target_dir:
            Path(target_dir).mkdir(parents=True, exist_ok=True)
            nltk.download(resource_name, download_dir=target_dir, quiet=True)
        else:
            nltk.download(resource_name, quiet=True)
    except Exception as exc:
        logger.warning("Could not download NLTK resource %r: %s", resource_name, exc)


def _get_stopwords() -> frozenset[str]:
    """Return the cached English stop-word set, loading it on first call."""
    global _STOP_WORDS
    if _STOP_WORDS is None:
        try:
            _STOP_WORDS = frozenset(stopwords.words("english"))
        except LookupError:
            _ensure_nltk_resource("stopwords")
            try:
                _STOP_WORDS = frozenset(stopwords.words("english"))
            except LookupError:
                _STOP_WORDS = _FALLBACK_STOPWORDS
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
    lowered = text.lower()
    try:
        return word_tokenize(lowered)
    except LookupError:
        _ensure_nltk_resource("punkt_tab")
        try:
            return word_tokenize(lowered)
        except LookupError:
            return re.findall(r"[a-z0-9]+|[^\w\s]", lowered)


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
    try:
        return [lemmatizer.lemmatize(t) for t in tokens]
    except LookupError:
        _ensure_nltk_resource("wordnet")
        _ensure_nltk_resource("omw-1.4")
        try:
            return [lemmatizer.lemmatize(t) for t in tokens]
        except LookupError:
            return list(tokens)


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
