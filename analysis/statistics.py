"""
analysis/statistics.py
======================
Statistical Analysis module using SciPy for the Smart Customer Support Ticket Triage System.

Features
--------
1. Chi-Square Test of Independence (scipy.stats.chi2_contingency):
   Evaluates statistical independence between categorical variables
   (e.g., ticket category vs. urgency level, category vs. status).
   Computes chi2 statistic, p-value, degrees of freedom, expected frequencies,
   and Cramér's V effect size.

2. Outlier Detection (Z-score & IQR via scipy.stats):
   Identifies anomalies and extreme values in ticket metrics:
   - Extreme sentiment anomalies (critically dissatisfied tickets)
   - Resolution duration outliers
   - Text length / verbosity outliers
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats

from db.database import DEFAULT_DB_PATH, get_connection

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Chi-Square Test of Independence
# ---------------------------------------------------------------------------

def compute_contingency_table(
    df: pd.DataFrame,
    col1: str = "category_name",
    col2: str = "urgency",
) -> pd.DataFrame:
    """Construct a contingency frequency table between two categorical columns.

    Args:
        df: DataFrame containing the categorical columns.
        col1: Name of the first column (e.g. 'category_name').
        col2: Name of the second column (e.g. 'urgency').

    Returns:
        Cross-tabulation DataFrame of observed frequencies.
    """
    if df.empty or col1 not in df.columns or col2 not in df.columns:
        return pd.DataFrame()
    return pd.crosstab(df[col1], df[col2])


def compute_cramers_v(contingency_matrix: np.ndarray) -> float:
    """Calculate Cramér's V measure of association for a contingency table.

    Formula:
        V = sqrt(chi2 / (n * min(r - 1, k - 1)))

    Args:
        contingency_matrix: 2D numpy array of observed frequencies.

    Returns:
        Cramér's V float between 0.0 (no association) and 1.0 (complete association).
    """
    n = contingency_matrix.sum()
    if n == 0:
        return 0.0

    r, k = contingency_matrix.shape
    min_dim = min(r - 1, k - 1)
    if min_dim == 0:
        return 0.0

    chi2 = float(stats.chi2_contingency(contingency_matrix, correction=False)[0])
    v = np.sqrt(chi2 / (n * min_dim))
    return round(float(v), 4)


def chi_square_test(
    df: pd.DataFrame,
    col1: str = "category_name",
    col2: str = "urgency",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Perform Pearson's Chi-Square test of independence between two categorical columns.

    Args:
        df: DataFrame with ticket data.
        col1: First categorical variable name.
        col2: Second categorical variable name.
        alpha: Significance level threshold (default 0.05).

    Returns:
        Dictionary with keys:
            - chi2_statistic (float)
            - p_value (float)
            - degrees_of_freedom (int)
            - is_significant (bool)
            - cramers_v (float)
            - sample_size (int)
            - contingency_table (dict)
    """
    crosstab = compute_contingency_table(df, col1, col2)
    if crosstab.empty or crosstab.shape[0] < 2 or crosstab.shape[1] < 2:
        logger.warning("Insufficient categories for Chi-Square test between %s and %s", col1, col2)
        return {
            "chi2_statistic": 0.0,
            "p_value": 1.0,
            "degrees_of_freedom": 0,
            "is_significant": False,
            "cramers_v": 0.0,
            "sample_size": len(df),
            "contingency_table": {},
        }

    res = stats.chi2_contingency(crosstab.values)
    chi2_stat = float(res.statistic)
    p_val = float(res.pvalue)
    dof = int(res.dof)
    v = compute_cramers_v(crosstab.values)

    result = {
        "col1": col1,
        "col2": col2,
        "chi2_statistic": round(chi2_stat, 4),
        "p_value": round(p_val, 6),
        "degrees_of_freedom": dof,
        "is_significant": bool(p_val < alpha),
        "cramers_v": v,
        "sample_size": int(crosstab.values.sum()),
        "contingency_table": crosstab.to_dict(),
    }

    logger.info(
        "Chi-Square (%s vs %s): chi2=%.4f, p=%.6f, dof=%d, significant=%s, Cramér's V=%.4f",
        col1,
        col2,
        result["chi2_statistic"],
        result["p_value"],
        result["degrees_of_freedom"],
        result["is_significant"],
        result["cramers_v"],
    )
    return result


# ---------------------------------------------------------------------------
# Outlier Detection
# ---------------------------------------------------------------------------

def detect_outliers_zscore(
    series: pd.Series,
    threshold: float = 3.0,
) -> pd.Series:
    """Identify outliers using standard score (Z-score) via scipy.stats.zscore.

    Args:
        series: Numeric series to inspect.
        threshold: Absolute Z-score cutoff (default 3.0 standard deviations).

    Returns:
        Boolean Series of identical index, True where values are outliers.
    """
    clean = series.dropna()
    if len(clean) < 3 or clean.std() == 0:
        return pd.Series(False, index=series.index)

    z_scores = stats.zscore(clean, nan_policy="omit")
    mask = pd.Series(np.abs(z_scores) > threshold, index=clean.index)
    return mask.reindex(series.index, fill_value=False)


def detect_outliers_iqr(
    series: pd.Series,
    factor: float = 1.5,
) -> pd.Series:
    """Identify outliers using the Interquartile Range (IQR) method.

    Args:
        series: Numeric series to inspect.
        factor: Multiplier for IQR (default 1.5 for standard Tukey outliers).

    Returns:
        Boolean Series of identical index, True where values are outliers.
    """
    clean = series.dropna()
    if len(clean) < 4:
        return pd.Series(False, index=series.index)

    q25 = float(np.percentile(clean, 25))
    q75 = float(np.percentile(clean, 75))
    iqr = q75 - q25

    if iqr == 0:
        return pd.Series(False, index=series.index)

    lower_bound = q25 - factor * iqr
    upper_bound = q75 + factor * iqr

    mask = (series < lower_bound) | (series > upper_bound)
    return mask.fillna(False)


def detect_ticket_outliers(
    df: pd.DataFrame,
    z_threshold: float = 3.0,
    iqr_factor: float = 1.5,
) -> dict[str, Any]:
    """Identify ticket metric outliers across sentiment scores, priority scores, and text length.

    Args:
        df: DataFrame containing ticket records.
        z_threshold: Z-score cutoff for outlier detection.
        iqr_factor: IQR multiplier for outlier detection.

    Returns:
        Dictionary detailing outlier counts, thresholds, and outlier ticket IDs.
    """
    if df.empty:
        return {
            "sentiment_outliers": {"count": 0, "ticket_ids": []},
            "priority_outliers": {"count": 0, "ticket_ids": []},
            "length_outliers": {"count": 0, "ticket_ids": []},
        }

    # 1. Text length (characters of subject + body)
    text_lens = (df["subject"].fillna("") + " " + df["body"].fillna("")).str.len()
    len_z_mask = detect_outliers_zscore(text_lens, threshold=z_threshold)
    len_iqr_mask = detect_outliers_iqr(text_lens, factor=iqr_factor)
    length_outlier_mask = len_z_mask | len_iqr_mask
    len_outlier_ids = df.loc[length_outlier_mask, "ticket_id"].tolist() if "ticket_id" in df.columns else []

    # 2. Sentiment score outliers
    sent_outlier_ids: list[Any] = []
    if "sentiment_score" in df.columns:
        sent_series = pd.to_numeric(df["sentiment_score"], errors="coerce")
        sent_mask = detect_outliers_zscore(sent_series, threshold=z_threshold) | detect_outliers_iqr(sent_series, factor=iqr_factor)
        if "ticket_id" in df.columns:
            sent_outlier_ids = df.loc[sent_mask, "ticket_id"].tolist()

    # 3. Priority score outliers
    prio_outlier_ids: list[Any] = []
    if "priority_score" in df.columns:
        prio_series = pd.to_numeric(df["priority_score"], errors="coerce")
        prio_mask = detect_outliers_zscore(prio_series, threshold=z_threshold) | detect_outliers_iqr(prio_series, factor=iqr_factor)
        if "ticket_id" in df.columns:
            prio_outlier_ids = df.loc[prio_mask, "ticket_id"].tolist()

    outliers_report = {
        "sentiment_outliers": {
            "count": len(sent_outlier_ids),
            "ticket_ids": sent_outlier_ids[:20],  # sample first 20
        },
        "priority_outliers": {
            "count": len(prio_outlier_ids),
            "ticket_ids": prio_outlier_ids[:20],
        },
        "length_outliers": {
            "count": len(len_outlier_ids),
            "ticket_ids": len_outlier_ids[:20],
        },
    }

    logger.info(
        "Detected outliers: sentiment=%d, priority=%d, text_length=%d",
        outliers_report["sentiment_outliers"]["count"],
        outliers_report["priority_outliers"]["count"],
        outliers_report["length_outliers"]["count"],
    )
    return outliers_report


# ---------------------------------------------------------------------------
# Runner Function
# ---------------------------------------------------------------------------

def run_statistical_analysis(
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Execute full SciPy statistical analysis on SQLite support ticket data.

    Performs:
    - Chi-Square test between category and urgency
    - Chi-Square test between category and status
    - Outlier detection on sentiment, priority, and text length

    Args:
        db_path: Path to the SQLite database.

    Returns:
        Consolidated dictionary of measured statistical metrics.
    """
    sql = """
        SELECT
            t.ticket_id,
            t.subject,
            t.body,
            t.urgency,
            t.status,
            t.sentiment_score,
            t.priority_score,
            c.name AS category_name
        FROM tickets t
        LEFT JOIN categories c ON t.category_id = c.category_id
    """
    conn = get_connection(db_path)
    try:
        df = pd.read_sql_query(sql, conn)
    finally:
        conn.close()

    if df.empty:
        logger.warning("No tickets found in database at %s for statistical analysis", db_path)
        return {"total_tickets": 0}

    # Chi-square tests
    chi_urgency = chi_square_test(df, col1="category_name", col2="urgency")
    chi_status = chi_square_test(df, col1="category_name", col2="status")

    # Outliers
    outliers = detect_ticket_outliers(df)

    report = {
        "total_tickets": len(df),
        "chi_square_category_vs_urgency": chi_urgency,
        "chi_square_category_vs_status": chi_status,
        "outliers": outliers,
    }

    logger.info(
        "Statistical analysis complete for %d tickets. Chi2(Category vs Urgency)=%.2f (p=%.4f)",
        len(df),
        chi_urgency["chi2_statistic"],
        chi_urgency["p_value"],
    )
    return report
