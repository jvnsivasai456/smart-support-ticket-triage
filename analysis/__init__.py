# analysis/__init__.py
"""Analysis package — Exploratory Data Analysis (EDA) and visualization charts."""

from .eda import (
    load_tickets_dataframe,
    compute_category_distribution,
    compute_urgency_distribution,
    compute_status_distribution,
    compute_sentiment_summary,
    compute_top_keywords_per_category,
    compute_temporal_trends,
    plot_category_distribution,
    plot_urgency_distribution,
    plot_sentiment_by_category,
    plot_tickets_over_time,
    generate_all_eda_charts,
    run_eda,
)

__all__ = [
    "load_tickets_dataframe",
    "compute_category_distribution",
    "compute_urgency_distribution",
    "compute_status_distribution",
    "compute_sentiment_summary",
    "compute_top_keywords_per_category",
    "compute_temporal_trends",
    "plot_category_distribution",
    "plot_urgency_distribution",
    "plot_sentiment_by_category",
    "plot_tickets_over_time",
    "generate_all_eda_charts",
    "run_eda",
]
