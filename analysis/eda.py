"""
analysis/eda.py
===============
Exploratory Data Analysis (EDA) module for the Smart Customer Support Ticket Triage System.

Computes statistical distributions and generates publication-ready visualization charts:
1. Category distribution
2. Urgency distribution
3. Status distribution
4. Sentiment summary across categories and urgencies
5. Top keywords per category
6. Temporal trends (monthly volume & average sentiment)
7. Chart generation for dashboard and reporting
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend safe for servers and headless runners
    import matplotlib.pyplot as plt
except ImportError:
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
import pandas as pd

from db.database import get_connection, DEFAULT_DB_PATH
from nlp.cleaner import clean_text

logger = logging.getLogger(__name__)

# Default directory where charts will be saved
DEFAULT_CHARTS_DIR = Path(__file__).parent / "charts"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_tickets_dataframe(
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Load tickets joined with categories and agents from SQLite.

    Args:
        db_path: Path to the SQLite database file.

    Returns:
        DataFrame containing ticket records with category and agent metadata.
    """
    sql = """
        SELECT
            t.ticket_id,
            t.subject,
            t.body,
            t.customer_email,
            t.order_id,
            t.urgency,
            t.status,
            t.sentiment_score,
            t.priority_score,
            t.created_at,
            c.name AS category_name,
            a.name AS agent_name,
            r.resolution_note,
            r.resolved_at
        FROM tickets t
        LEFT JOIN categories c ON t.category_id = c.category_id
        LEFT JOIN agents a ON t.assigned_agent = a.agent_id
        LEFT JOIN resolutions r ON t.ticket_id = r.ticket_id
    """
    conn = get_connection(db_path)
    try:
        df = pd.read_sql_query(sql, conn)
    finally:
        conn.close()

    if "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    if "resolved_at" in df.columns:
        df["resolved_at"] = pd.to_datetime(df["resolved_at"], errors="coerce")

    # Fill any null category names with 'Uncategorized'
    if "category_name" in df.columns:
        df["category_name"] = df["category_name"].fillna("Uncategorized")

    logger.info("Loaded %d tickets for EDA from %s", len(df), db_path)
    return df


# ---------------------------------------------------------------------------
# Statistical & Distribution Summaries
# ---------------------------------------------------------------------------

def compute_category_distribution(df: pd.DataFrame) -> pd.Series:
    """Compute frequency count of tickets per category.

    Args:
        df: DataFrame containing ticket records.

    Returns:
        Series indexed by category name with counts in descending order.
    """
    if "category_name" not in df.columns or df.empty:
        return pd.Series(dtype=int)
    counts = df["category_name"].value_counts()
    logger.debug("Category distribution computed for %d records", len(df))
    return counts


def compute_urgency_distribution(df: pd.DataFrame) -> pd.Series:
    """Compute frequency count of tickets per urgency level.

    Args:
        df: DataFrame containing ticket records.

    Returns:
        Series indexed by urgency level.
    """
    if "urgency" not in df.columns or df.empty:
        return pd.Series(dtype=int)
    order = ["low", "medium", "high", "critical"]
    counts = df["urgency"].value_counts()
    # Reindex to maintain logical hierarchy when available
    valid_order = [o for o in order if o in counts.index]
    return counts.reindex(valid_order) if valid_order else counts


def compute_status_distribution(df: pd.DataFrame) -> pd.Series:
    """Compute frequency count of tickets per status.

    Args:
        df: DataFrame containing ticket records.

    Returns:
        Series indexed by status.
    """
    if "status" not in df.columns or df.empty:
        return pd.Series(dtype=int)
    return df["status"].value_counts()


def compute_sentiment_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Calculate descriptive statistics for sentiment scores overall and by category.

    Args:
        df: DataFrame containing tickets with 'sentiment_score'.

    Returns:
        Dictionary with overall metrics (mean, median, min, max, std)
        and breakdown Series by category and urgency.
    """
    if "sentiment_score" not in df.columns or df.empty:
        return {
            "overall_mean": 0.0,
            "overall_median": 0.0,
            "overall_min": 0.0,
            "overall_max": 0.0,
            "overall_std": 0.0,
            "by_category": {},
            "by_urgency": {},
        }

    scores = df["sentiment_score"].dropna()
    if scores.empty:
        return {
            "overall_mean": 0.0,
            "overall_median": 0.0,
            "overall_min": 0.0,
            "overall_max": 0.0,
            "overall_std": 0.0,
            "by_category": {},
            "by_urgency": {},
        }

    by_cat = (
        df.groupby("category_name")["sentiment_score"]
        .mean()
        .round(4)
        .to_dict()
        if "category_name" in df.columns
        else {}
    )

    by_urg = (
        df.groupby("urgency")["sentiment_score"]
        .mean()
        .round(4)
        .to_dict()
        if "urgency" in df.columns
        else {}
    )

    summary = {
        "overall_mean": round(float(scores.mean()), 4),
        "overall_median": round(float(scores.median()), 4),
        "overall_min": round(float(scores.min()), 4),
        "overall_max": round(float(scores.max()), 4),
        "overall_std": round(float(scores.std()), 4) if len(scores) > 1 else 0.0,
        "by_category": by_cat,
        "by_urgency": by_urg,
    }
    logger.debug("Sentiment summary: overall_mean=%.4f", summary["overall_mean"])
    return summary


def compute_top_keywords_per_category(
    df: pd.DataFrame,
    top_n: int = 5,
) -> dict[str, list[tuple[str, int]]]:
    """Extract top N most frequent lemmatized keywords per category.

    Args:
        df: DataFrame with 'subject', 'body', and 'category_name' columns.
        top_n: Number of frequent terms to return per category.

    Returns:
        Mapping of category name to list of (word, count) tuples.
    """
    if df.empty or "category_name" not in df.columns:
        return {}

    keywords_by_cat: dict[str, list[tuple[str, int]]] = {}

    for cat_name, group in df.groupby("category_name"):
        all_words: list[str] = []
        for _, row in group.iterrows():
            text = f"{row.get('subject', '')} {row.get('body', '')}"
            cleaned = clean_text(text)
            words = [w for w in cleaned.split() if len(w) > 2]
            all_words.extend(words)

        counts = Counter(all_words)
        keywords_by_cat[str(cat_name)] = counts.most_common(top_n)

    logger.debug("Top keywords computed for %d categories", len(keywords_by_cat))
    return keywords_by_cat


def compute_temporal_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate ticket volume and mean sentiment by month.

    Args:
        df: DataFrame containing 'created_at' and 'sentiment_score'.

    Returns:
        DataFrame with monthly period, ticket count, and average sentiment.
    """
    if df.empty or "created_at" not in df.columns:
        return pd.DataFrame(columns=["year_month", "ticket_count", "mean_sentiment"])

    valid = df.dropna(subset=["created_at"]).copy()
    if valid.empty:
        return pd.DataFrame(columns=["year_month", "ticket_count", "mean_sentiment"])

    valid["year_month"] = valid["created_at"].dt.to_period("M").astype(str)

    grouped = (
        valid.groupby("year_month")
        .agg(
            ticket_count=("ticket_id", "count"),
            mean_sentiment=("sentiment_score", "mean"),
        )
        .reset_index()
    )
    grouped["mean_sentiment"] = grouped["mean_sentiment"].round(4)
    logger.debug("Temporal trends computed for %d periods", len(grouped))
    return grouped


# ---------------------------------------------------------------------------
# Chart Generation
# ---------------------------------------------------------------------------

def plot_category_distribution(
    df: pd.DataFrame,
    output_path: Path | str,
) -> Path:
    """Generate and save a bar chart showing tickets per category.

    Args:
        df: DataFrame of ticket data.
        output_path: Destination path for the PNG chart.

    Returns:
        Path to the saved chart image.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    counts = compute_category_distribution(df)
    fig, ax = plt.subplots(figsize=(8, 4.5))

    if not counts.empty:
        bars = ax.bar(counts.index, counts.values, color="#2b5c8f", edgecolor="#1a3654")
        ax.set_ylabel("Ticket Count", fontsize=11)
        ax.set_title("Ticket Distribution by Category", fontsize=13, fontweight="bold", pad=12)
        ax.set_xticks(range(len(counts)))
        ax.set_xticklabels(counts.index, rotation=30, ha="right", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        # Value labels on top of bars
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    else:
        ax.text(0.5, 0.5, "No data available", ha="center", va="center")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved category distribution chart to %s", output_path)
    return output_path


def plot_urgency_distribution(
    df: pd.DataFrame,
    output_path: Path | str,
) -> Path:
    """Generate and save a bar chart showing tickets per urgency level.

    Args:
        df: DataFrame of ticket data.
        output_path: Destination path for the PNG chart.

    Returns:
        Path to the saved chart image.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    counts = compute_urgency_distribution(df)
    palette = {
        "low": "#388e3c",
        "medium": "#fbc02d",
        "high": "#f57c00",
        "critical": "#d32f2f",
    }
    colors = [palette.get(str(u).lower(), "#5c6bc0") for u in counts.index]

    fig, ax = plt.subplots(figsize=(7, 4))
    if not counts.empty:
        bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="#212121")
        ax.set_ylabel("Ticket Count", fontsize=11)
        ax.set_title("Ticket Distribution by Urgency", fontsize=13, fontweight="bold", pad=12)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    else:
        ax.text(0.5, 0.5, "No data available", ha="center", va="center")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved urgency distribution chart to %s", output_path)
    return output_path


def plot_sentiment_by_category(
    df: pd.DataFrame,
    output_path: Path | str,
) -> Path:
    """Generate and save a chart of mean sentiment score by category.

    Args:
        df: DataFrame containing ticket records.
        output_path: Destination path for the PNG chart.

    Returns:
        Path to the saved chart image.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    summary = compute_sentiment_summary(df)
    by_cat = summary["by_category"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    if by_cat:
        categories = list(by_cat.keys())
        values = list(by_cat.values())
        colors = ["#2e7d32" if v >= 0 else "#c62828" for v in values]

        bars = ax.bar(categories, values, color=colors, edgecolor="#333333")
        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        ax.set_ylabel("Mean Sentiment Compound Score", fontsize=11)
        ax.set_title("Average Sentiment by Ticket Category", fontsize=13, fontweight="bold", pad=12)
        ax.set_xticks(range(len(categories)))
        ax.set_xticklabels(categories, rotation=30, ha="right", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        for bar in bars:
            height = bar.get_height()
            offset = 3 if height >= 0 else -10
            ax.annotate(
                f"{height:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                va="bottom" if height >= 0 else "top",
                fontsize=9,
            )
    else:
        ax.text(0.5, 0.5, "No data available", ha="center", va="center")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved sentiment by category chart to %s", output_path)
    return output_path


def plot_tickets_over_time(
    df: pd.DataFrame,
    output_path: Path | str,
) -> Path:
    """Generate and save a monthly volume and sentiment trend line chart.

    Args:
        df: DataFrame containing ticket records.
        output_path: Destination path for the PNG chart.

    Returns:
        Path to the saved chart image.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    trend = compute_temporal_trends(df)

    fig, ax1 = plt.subplots(figsize=(9, 4.5))

    if not trend.empty and len(trend) > 1:
        x = range(len(trend))
        # Bar for volume
        ax1.bar(x, trend["ticket_count"], color="#90caf9", alpha=0.7, label="Volume")
        ax1.set_ylabel("Monthly Ticket Volume", color="#1565c0", fontsize=11)
        ax1.set_xticks(list(x))
        ax1.set_xticklabels(trend["year_month"], rotation=45, ha="right", fontsize=9)
        ax1.grid(axis="y", linestyle=":", alpha=0.5)

        # Line for sentiment
        ax2 = ax1.twinx()
        ax2.plot(x, trend["mean_sentiment"], color="#c62828", marker="o", linewidth=2, label="Avg Sentiment")
        ax2.set_ylabel("Mean Sentiment", color="#c62828", fontsize=11)

        ax1.set_title("Ticket Volume and Sentiment Trend Over Time", fontsize=13, fontweight="bold", pad=12)
    else:
        ax1.text(0.5, 0.5, "Insufficient date range for time series", ha="center", va="center")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved tickets over time chart to %s", output_path)
    return output_path


def generate_all_eda_charts(
    df: pd.DataFrame,
    output_dir: Path | str = DEFAULT_CHARTS_DIR,
) -> dict[str, Path]:
    """Generate all standard EDA charts and save them to output_dir.

    Args:
        df: DataFrame with ticket records.
        output_dir: Folder where charts should be stored.

    Returns:
        Dict mapping chart name to its output file Path.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    charts = {
        "category_distribution": plot_category_distribution(
            df, output_dir / "category_distribution.png"
        ),
        "urgency_distribution": plot_urgency_distribution(
            df, output_dir / "urgency_distribution.png"
        ),
        "sentiment_by_category": plot_sentiment_by_category(
            df, output_dir / "sentiment_by_category.png"
        ),
        "tickets_over_time": plot_tickets_over_time(
            df, output_dir / "tickets_over_time.png"
        ),
    }
    logger.info("Generated %d EDA charts in %s", len(charts), output_dir)
    return charts


# ---------------------------------------------------------------------------
# Runner function
# ---------------------------------------------------------------------------

def run_eda(
    db_path: Path | str = DEFAULT_DB_PATH,
    charts_dir: Path | str = DEFAULT_CHARTS_DIR,
) -> dict[str, Any]:
    """Run full EDA pipeline: load DB data, calculate distributions, generate charts.

    Args:
        db_path: Path to SQLite DB.
        charts_dir: Destination directory for generated charts.

    Returns:
        Dictionary containing measured metrics and paths to generated charts.
    """
    df = load_tickets_dataframe(db_path)
    if df.empty:
        logger.warning("No tickets found in database at %s", db_path)
        return {"total_tickets": 0, "charts": {}}

    cat_dist = compute_category_distribution(df)
    urg_dist = compute_urgency_distribution(df)
    status_dist = compute_status_distribution(df)
    sentiment = compute_sentiment_summary(df)
    keywords = compute_top_keywords_per_category(df, top_n=3)
    charts = generate_all_eda_charts(df, charts_dir)

    metrics = {
        "total_tickets": len(df),
        "category_distribution": cat_dist.to_dict(),
        "urgency_distribution": urg_dist.to_dict(),
        "status_distribution": status_dist.to_dict(),
        "sentiment_summary": sentiment,
        "top_keywords": keywords,
        "charts": {k: str(v) for k, v in charts.items()},
    }

    logger.info(
        "EDA completed for %d tickets across %d categories. Sentiment mean=%.4f",
        metrics["total_tickets"],
        len(metrics["category_distribution"]),
        metrics["sentiment_summary"]["overall_mean"],
    )
    return metrics
