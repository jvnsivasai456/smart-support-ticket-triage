"""
main.py
=======
Entry-point for the Smart Customer Support Ticket Triage System pipeline.
Steps are added here progressively as the project grows.
"""
from __future__ import annotations

import logging
from pathlib import Path


from db.database import initialise_database, DEFAULT_DB_PATH

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Run the full triage pipeline (grows with each step)."""
    logger.info("=== Smart Customer Support Ticket Triage System ===")

    # Step 1 — initialise database
    db_path = DEFAULT_DB_PATH
    logger.info("Initialising database at %s", db_path)
    initialise_database(db_path)
    logger.info("Database ready.")

    # Step 2 — generate dataset (if needed) and load into DB if empty
    from db.database import get_connection
    with get_connection(db_path) as conn:
        ticket_count = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]

    if ticket_count == 0:
        raw_csv = Path("data/support_tickets_raw.csv")
        if not raw_csv.exists():
            logger.info("Generating synthetic dataset …")
            from data.generate_sample_data import generate_tickets, OUT_PATH
            df = generate_tickets()
            df.to_csv(OUT_PATH, index=False)
            logger.info("Dataset saved to %s", OUT_PATH)

        logger.info("Loading and cleaning dataset into database …")
        from data.loader import load_and_insert
        summary = load_and_insert(csv_path=raw_csv, db_path=db_path)
        logger.info("Load summary: %s", summary)

        # Step 3 — NLP pipeline (clean, extract entities, sentiment)
        logger.info("Running NLP pipeline …")
        from nlp.pipeline import run_nlp_pipeline
        nlp_summary = run_nlp_pipeline(db_path=db_path)
        logger.info("NLP summary: %s", nlp_summary)
    else:
        logger.info("Database already contains %d tickets; skipping raw load and NLP.", ticket_count)

    # Step 4 — Exploratory Data Analysis (EDA) with charts
    logger.info("Running EDA and generating charts …")
    from analysis.eda import run_eda
    eda_summary = run_eda(db_path=db_path)
    logger.info(
        "EDA complete: %d tickets analyzed across %d categories, charts generated: %s",
        eda_summary["total_tickets"],
        len(eda_summary["category_distribution"]),
        list(eda_summary["charts"].keys()),
    )

    # Step 5 — Category and Urgency Classifiers
    logger.info("Training Category and Urgency classifiers …")
    from ml.classifier import train_both_classifiers
    ml_summary = train_both_classifiers(db_path=db_path)
    logger.info(
        "ML Training complete: Category Model Test Acc=%.4f (CV=%.4f), Urgency Model Test Acc=%.4f (CV=%.4f)",
        ml_summary["category_model"]["metrics"]["test_accuracy"],
        ml_summary["category_model"]["metrics"]["cv_mean_accuracy"],
        ml_summary["urgency_model"]["metrics"]["test_accuracy"],
        ml_summary["urgency_model"]["metrics"]["cv_mean_accuracy"],
    )

    # Step 6 — Duplicate Ticket Detection (Cosine Similarity)
    logger.info("Detecting duplicate tickets using cosine similarity …")
    from algo.duplicate_detector import flag_duplicates_in_db
    dup_summary = flag_duplicates_in_db(db_path=db_path, threshold=0.85)
    logger.info(
        "Duplicate detection complete: %d / %d tickets flagged as duplicates (threshold=0.85)",
        dup_summary["duplicates_found"],
        dup_summary["total_tickets"],
    )

    # Step 7 — Priority Queue using Heap (heapq)
    logger.info("Computing ticket priority scores and populating heap queue …")
    from algo.priority_queue import update_db_priorities
    priority_summary = update_db_priorities(db_path=db_path)
    logger.info(
        "Priority Queue ready: %d tickets ranked. Mean=%.2f, Max=%.2f, Top Ticket ID=%s",
        priority_summary["total_tickets"],
        priority_summary["mean_priority"],
        priority_summary["max_priority"],
        priority_summary["top_ticket"].get("ticket_id") if priority_summary.get("top_ticket") else None,
    )

    # Step 8 — SciPy Statistics (Chi-Square & Outliers)
    logger.info("Executing Step 8: SciPy Statistical Analysis …")
    from analysis.statistics import run_statistical_analysis
    stats_results = run_statistical_analysis(db_path=db_path)
    cat_urg = stats_results.get("chi_square_category_vs_urgency", {})
    cat_stat = stats_results.get("chi_square_category_vs_status", {})
    outliers = stats_results.get("outliers", {})
    logger.info(
        "Chi-Square (Category vs Urgency): chi2=%.4f, p-value=%.4f, dof=%d, Cramér's V=%.4f, significant=%s",
        cat_urg.get("chi2_statistic", 0.0),
        cat_urg.get("p_value", 1.0),
        cat_urg.get("degrees_of_freedom", 0),
        cat_urg.get("cramers_v", 0.0),
        cat_urg.get("is_significant", False),
    )
    logger.info(
        "Chi-Square (Category vs Status): chi2=%.4f, p-value=%.4f, dof=%d, Cramér's V=%.4f, significant=%s",
        cat_stat.get("chi2_statistic", 0.0),
        cat_stat.get("p_value", 1.0),
        cat_stat.get("degrees_of_freedom", 0),
        cat_stat.get("cramers_v", 0.0),
        cat_stat.get("is_significant", False),
    )
    logger.info(
        "Outliers Detected: Sentiment=%d, Priority=%d, Text Length=%d",
        outliers.get("sentiment_outliers", {}).get("count", 0),
        outliers.get("priority_outliers", {}).get("count", 0),
        outliers.get("length_outliers", {}).get("count", 0),
    )

    # Step 9 — Screenshot Preprocessing with OpenCV + OCR
    logger.info("Executing Step 9: Vision & OCR Screenshot Preprocessing …")
    from vision.ocr import (
        create_sample_screenshot,
        extract_data_from_screenshot,
        is_ocr_available,
    )
    screenshot_dir = Path("data/screenshots")
    screenshot_dir.mkdir(parents=True, exist_ok=True)
    sample_img_path = screenshot_dir / "sample_billing_error.png"

    sample_lines = [
        "CRITICAL ERROR: Transaction Failed",
        "Order Reference: #93841",
        "Billing Account: billing-support@globex.org",
        "Failed Amount: $289.99 on 2026-05-18",
        "Gateway Timeout 504 - Please retry or contact support.",
    ]
    create_sample_screenshot(
        text_lines=sample_lines,
        output_path=sample_img_path,
        width=750,
        height=320,
        title="BILLING GATEWAY FAILURE ALERT",
    )
    ocr_result = extract_data_from_screenshot(sample_img_path, preprocess=True)
    logger.info(
        "Vision OCR ready (available=%s). Characters extracted=%d, Orders=%s, Emails=%s, Amounts=%s, Dates=%s, Sentiment=%.4f",
        ocr_result["ocr_available"],
        ocr_result["char_count"],
        ocr_result["order_ids"],
        ocr_result["emails"],
        ocr_result["amounts"],
        ocr_result["dates"],
        ocr_result["sentiment_score"],
    )

    # Step 10 — Pipeline that connects all steps
    logger.info("Executing Step 10: Central Unified Triage Pipeline …")
    from pipeline import TriagePipeline
    pipeline = TriagePipeline(db_path=db_path)
    pipeline.initialize()

    # Demonstrate live end-to-end triage of an incoming ticket with screenshot attachment
    incoming_ticket = {
        "subject": "Urgent Billing Error on Order #88412",
        "body": "I was charged twice and the transaction timed out! Please refund $289.99 immediately to my card. See attached screenshot.",
        "customer_email": "sarah.connor@cyberdyne.com",
        "attachment_path": sample_img_path,
        "auto_save": True,
    }
    triage_output = pipeline.triage_ticket(**incoming_ticket)
    logger.info(
        "Live Triage Result: Ticket ID=%d | Category='%s' (conf=%.2f) | Urgency='%s' | Priority=%.2f | Duplicate=%s | Agent=%s | Orders=%s, Emails=%s, Amounts=%s",
        triage_output["ticket_id"],
        triage_output["category"],
        triage_output["category_confidence"],
        triage_output["urgency"],
        triage_output["priority_score"],
        triage_output["is_duplicate"],
        triage_output["assigned_agent_name"],
        triage_output["entities"]["order_ids"],
        triage_output["entities"]["emails"],
        triage_output["entities"]["amounts"],
    )

    top_queue = pipeline.get_priority_queue(limit=3)
    logger.info("Top 3 Tickets in Priority Queue:")
    for idx, t in enumerate(top_queue, 1):
        logger.info(
            "  #%d Ticket %s: Urgency=%s, Priority=%.2f, Subject='%s'",
            idx,
            t.get("ticket_id"),
            t.get("urgency"),
            t.get("priority_score", 0.0),
            t.get("subject"),
        )

    # Step 11 — Rule-based Chatbot for natural language triage queries
    logger.info("Executing Step 11: Rule-Based Chatbot Engine …")
    from chatbot.bot import ChatbotEngine
    bot = ChatbotEngine(db_path=db_path)

    sample_queries = [
        "Show urgent billing tickets this week",
        "How many open technical tickets?",
        "Show top priority tickets",
        "Show details of ticket #22",
    ]
    for q in sample_queries:
        answer = bot.ask(q)
        first_line = answer["response_text"].split("\n")[0]
        logger.info("Chatbot Query: '%s' -> %s (matches=%d)", q, first_line, answer["count"])

    # Subsequent steps will be added here.


if __name__ == "__main__":
    main()
