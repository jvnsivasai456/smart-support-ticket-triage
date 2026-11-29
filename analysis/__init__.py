# analysis/__init__.py
"""Analysis package — Exploratory Data Analysis (EDA), visualization charts, and SciPy statistics."""

from .eda import (
    compute_category_distribution,
    compute_sentiment_summary,
    compute_status_distribution,
    compute_temporal_trends,
    compute_top_keywords_per_category,
    compute_urgency_distribution,
    generate_all_eda_charts,
    load_tickets_dataframe,
    plot_category_distribution,
    plot_sentiment_by_category,
    plot_tickets_over_time,
    plot_urgency_distribution,
    run_eda,
)
from .statistics import (
    chi_square_test,
    compute_contingency_table,
    compute_cramers_v,
    detect_outliers_iqr,
    detect_outliers_zscore,
    detect_ticket_outliers,
    run_statistical_analysis,
)

__all__ = [
    # EDA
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
    # Statistics
    "compute_contingency_table",
    "compute_cramers_v",
    "chi_square_test",
    "detect_outliers_zscore",
    "detect_outliers_iqr",
    "detect_ticket_outliers",
    "run_statistical_analysis",
]
