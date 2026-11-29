"""
algo/duplicate_detector.py
==========================
Duplicate Ticket Detection module using TF-IDF representation and Cosine Similarity.

Identifies semantically similar or repetitive support tickets, allowing the triage
system to group tickets, link them via the ``duplicate_of`` database column,
and prevent redundant agent effort.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from db.crud import update_ticket
from db.database import DEFAULT_DB_PATH, get_connection
from nlp.cleaner import clean_text

logger = logging.getLogger(__name__)

DEFAULT_SIMILARITY_THRESHOLD: float = 0.80


# ---------------------------------------------------------------------------
# Vectorization & Similarity Computations
# ---------------------------------------------------------------------------

def compute_text_similarity(text1: str, text2: str) -> float:
    """Compute cosine similarity between two text strings using character/word n-grams.

    Args:
        text1: First text input.
        text2: Second text input.

    Returns:
        Cosine similarity score between 0.0 and 1.0.
    """
    clean1 = clean_text(text1) or text1.strip()
    clean2 = clean_text(text2) or text2.strip()

    if not clean1 or not clean2:
        return 0.0

    vectorizer = TfidfVectorizer(ngram_range=(1, 1))
    try:
        tfidf = vectorizer.fit_transform([clean1, clean2])
        sim: float = float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0])
        return round(sim, 4)
    except ValueError:
        return 0.0


def build_tfidf_index(
    texts: list[str],
    ngram_range: tuple[int, int] = (1, 1),
    min_df: int = 1,
) -> tuple[TfidfVectorizer, csr_matrix]:
    """Fit a TF-IDF vectorizer and return the fitted model and document matrix.

    Args:
        texts: List of ticket text strings.
        ngram_range: Lower and upper boundary of n-values.
        min_df: Minimum document frequency threshold.

    Returns:
        Tuple of (fitted TfidfVectorizer, sparse CSR document-term matrix).
    """
    cleaned_texts = [clean_text(t) or t.strip() for t in texts]
    # Replace any empty strings with a placeholder token to keep index dimensions intact
    cleaned_texts = [t if t else "<empty>" for t in cleaned_texts]

    vectorizer = TfidfVectorizer(ngram_range=ngram_range, min_df=min_df, sublinear_tf=True)
    matrix: csr_matrix = vectorizer.fit_transform(cleaned_texts)
    logger.debug("Built TF-IDF index for %d documents with %d features", len(texts), matrix.shape[1])
    return vectorizer, matrix


# ---------------------------------------------------------------------------
# Batch Duplicate Identification
# ---------------------------------------------------------------------------

def find_duplicate_pairs(
    ticket_ids: list[int],
    texts: list[str],
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[dict[str, Any]]:
    """Identify all duplicate ticket pairs in a corpus where similarity >= threshold.

    For each duplicate pair (i, j) with i < j, the later ticket j is marked
    as a duplicate of earlier ticket i.

    Args:
        ticket_ids: Ordered list of primary key IDs matching `texts`.
        texts: Corresponding ticket text contents.
        threshold: Cosine similarity threshold (0.0 to 1.0).

    Returns:
        List of dicts with keys 'ticket_id', 'duplicate_of', and 'similarity'.
    """
    if len(texts) < 2:
        return []

    _, matrix = build_tfidf_index(texts)
    sim_matrix = cosine_similarity(matrix, matrix)

    duplicates: list[dict[str, Any]] = []
    already_flagged: set[int] = set()

    n = len(ticket_ids)
    for i in range(n):
        for j in range(i + 1, n):
            sim = float(sim_matrix[i, j])
            if sim >= threshold:
                dup_id = ticket_ids[j]
                parent_id = ticket_ids[i]

                # Avoid chaining: if earlier ticket is already a duplicate, link to its root
                if dup_id not in already_flagged:
                    duplicates.append({
                        "ticket_id": dup_id,
                        "duplicate_of": parent_id,
                        "similarity": round(sim, 4),
                    })
                    already_flagged.add(dup_id)
                    logger.debug("Found duplicate: ticket %d is duplicate of %d (sim=%.4f)", dup_id, parent_id, sim)

    logger.info("Identified %d duplicate tickets out of %d total (threshold=%.2f)", len(duplicates), n, threshold)
    return duplicates


# ---------------------------------------------------------------------------
# Stateful Detector Class (Online / Streaming Check)
# ---------------------------------------------------------------------------

class DuplicateDetector:
    """Stateful index for finding duplicate tickets against an existing database or corpus."""

    def __init__(self, threshold: float = DEFAULT_SIMILARITY_THRESHOLD) -> None:
        """Initialize the DuplicateDetector.

        Args:
            threshold: Minimum cosine similarity to declare a ticket a duplicate.
        """
        self.threshold: float = threshold
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.matrix: Optional[csr_matrix] = None
        self.ticket_ids: list[int] = []
        self.corpus_texts: list[str] = []

    def fit(self, ticket_ids: list[int], texts: list[str]) -> DuplicateDetector:
        """Fit the index on existing tickets.

        Args:
            ticket_ids: List of database ticket IDs.
            texts: Corresponding subject + body texts.

        Returns:
            Self instance.
        """
        if not texts:
            logger.warning("Fitting DuplicateDetector on empty corpus.")
            self.ticket_ids = []
            self.corpus_texts = []
            self.vectorizer = None
            self.matrix = None
            return self

        self.ticket_ids = list(ticket_ids)
        self.corpus_texts = list(texts)
        self.vectorizer, self.matrix = build_tfidf_index(self.corpus_texts)
        logger.info("DuplicateDetector fitted with %d tickets", len(self.ticket_ids))
        return self

    def find_duplicate(self, text: str) -> Optional[tuple[int, float]]:
        """Check if incoming text is a duplicate of any ticket in the index.

        Args:
            text: Query ticket text.

        Returns:
            Tuple of (matched_ticket_id, similarity_score) if above threshold, else None.
        """
        if self.vectorizer is None or self.matrix is None or not self.ticket_ids:
            return None

        clean_query = clean_text(text) or text.strip()
        if not clean_query:
            return None

        query_vec = self.vectorizer.transform([clean_query])
        sims = cosine_similarity(query_vec, self.matrix)[0]

        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])

        if best_sim >= self.threshold:
            matched_id = self.ticket_ids[best_idx]
            logger.debug("Query matched ticket %d with similarity %.4f", matched_id, best_sim)
            return matched_id, round(best_sim, 4)

        return None

    def add_ticket(self, ticket_id: int, text: str) -> None:
        """Add a single ticket to the active index incrementally.

        Args:
            ticket_id: Database ID of the ticket.
            text: Ticket raw or combined text.
        """
        if self.vectorizer is None or self.matrix is None:
            self.fit([ticket_id], [text])
            return

        clean = clean_text(text) or text.strip()
        from scipy.sparse import vstack
        new_vec = self.vectorizer.transform([clean if clean else "<empty>"])
        self.matrix = vstack([self.matrix, new_vec])
        self.ticket_ids.append(ticket_id)
        self.corpus_texts.append(text)
        logger.debug("Added ticket %d to duplicate detector index (total=%d)", ticket_id, len(self.ticket_ids))


# ---------------------------------------------------------------------------
# Database Sync
# ---------------------------------------------------------------------------

def flag_duplicates_in_db(
    db_path: Path | str = DEFAULT_DB_PATH,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> dict[str, Any]:
    """Query tickets from SQLite, detect duplicates, and update ``duplicate_of`` in the DB.

    Args:
        db_path: Path to the SQLite database.
        threshold: Cosine similarity cutoff.

    Returns:
        Summary dict containing total tickets checked, duplicates found, and list of pairs.
    """
    conn = get_connection(db_path)
    try:
        sql = "SELECT ticket_id, subject, body FROM tickets ORDER BY ticket_id ASC"
        rows = conn.execute(sql).fetchall()

        if not rows:
            logger.warning("No tickets found in database to detect duplicates.")
            return {"total_tickets": 0, "duplicates_found": 0, "duplicates": []}

        ticket_ids = [r["ticket_id"] for r in rows]
        texts = [f"{r['subject']} {r['body']}" for r in rows]

        duplicate_pairs = find_duplicate_pairs(ticket_ids, texts, threshold=threshold)

        # Update duplicate_of column in DB
        for item in duplicate_pairs:
            update_ticket(
                conn,
                ticket_id=item["ticket_id"],
                duplicate_of=item["duplicate_of"],
            )

        logger.info(
            "flag_duplicates_in_db completed: %d / %d tickets marked as duplicates",
            len(duplicate_pairs),
            len(ticket_ids),
        )
        return {
            "total_tickets": len(ticket_ids),
            "duplicates_found": len(duplicate_pairs),
            "duplicates": duplicate_pairs,
        }
    finally:
        conn.close()
