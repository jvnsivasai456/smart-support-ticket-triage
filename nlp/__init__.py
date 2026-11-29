# nlp/__init__.py
"""NLP package — text cleaning, entity extraction, sentiment analysis."""

from .cleaner import tokenise, remove_stopwords, lemmatise, clean_text
from .extractor import extract_order_ids, extract_emails, extract_dates, extract_amounts, extract_all
from .sentiment import analyse_sentiment, score_compound, SentimentResult
from .pipeline import process_ticket, run_nlp_pipeline

__all__ = [
    # cleaner
    "tokenise", "remove_stopwords", "lemmatise", "clean_text",
    # extractor
    "extract_order_ids", "extract_emails", "extract_dates", "extract_amounts", "extract_all",
    # sentiment
    "analyse_sentiment", "score_compound", "SentimentResult",
    # pipeline
    "process_ticket", "run_nlp_pipeline",
]
