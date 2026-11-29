"""Smart Customer Support Ticket Triage System — Streamlit Web Dashboard.

Provides an interactive user interface for:
- Live Heap-Based Priority Triage Queue with status actions
- Real-Time Ticket Ingestion & Multi-Modal Triage (Vision OCR, NLP, ML classification, Deduplication)
- Conversational Rule-Based Chatbot Assistant
- Analytics, EDA Visualizations, Outlier Detection, and SciPy Statistical Analysis
"""

from __future__ import annotations

from datetime import datetime
import io
import logging
from pathlib import Path
import tempfile
from typing import Any, Optional

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from chatbot.bot import ChatbotEngine
from db.crud import (
    create_resolution,
    get_ticket,
    list_agents,
    list_categories,
    list_tickets,
    update_ticket,
)
from db.database import DEFAULT_DB_PATH, get_connection, initialise_database
from pipeline import TriagePipeline, get_triage_pipeline
from vision.ocr import is_ocr_available

logger = logging.getLogger(__name__)

CHARTS_DIR = Path("analysis/charts")

# UI Badge Mappings
URGENCY_ICONS: dict[str, str] = {
    "critical": "🔴 Critical",
    "high": "🟠 High",
    "medium": "🟡 Medium",
    "low": "🟢 Low",
}

STATUS_ICONS: dict[str, str] = {
    "open": "📬 Open",
    "in_progress": "⚙️ In Progress",
    "resolved": "✅ Resolved",
    "closed": "📁 Closed",
}


# ---------------------------------------------------------------------------
# Data Loading & Helpers
# ---------------------------------------------------------------------------

@st.cache_resource
def get_cached_pipeline(db_path: str = str(DEFAULT_DB_PATH)) -> TriagePipeline:
    """Retrieve and cache the singleton TriagePipeline.

    Args:
        db_path: Filepath string of SQLite database.

    Returns:
        Initialized :class:`TriagePipeline` instance.
    """
    pipeline = get_triage_pipeline(db_path=db_path)
    return pipeline


@st.cache_resource
def get_cached_chatbot(db_path: str = str(DEFAULT_DB_PATH)) -> ChatbotEngine:
    """Retrieve and cache the ChatbotEngine.

    Args:
        db_path: Filepath string of SQLite database.

    Returns:
        Configured :class:`ChatbotEngine` instance.
    """
    return ChatbotEngine(db_path=db_path)


def load_tickets_dataframe(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load tickets table enriched with category and agent names into a Pandas DataFrame.

    Args:
        db_path: Filepath of the SQLite database.

    Returns:
        DataFrame containing ticket records.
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
            t.duplicate_of,
            t.created_at,
            t.updated_at,
            c.name AS category_name,
            a.name AS agent_name
        FROM tickets t
        LEFT JOIN categories c ON t.category_id = c.category_id
        LEFT JOIN agents a ON t.assigned_agent = a.agent_id
        ORDER BY t.priority_score DESC, t.ticket_id DESC
    """
    conn = get_connection(db_path)
    try:
        df = pd.read_sql_query(sql, conn)
        return df
    finally:
        conn.close()


def format_sentiment(score: Optional[float]) -> str:
    """Format numerical sentiment polarity into a badge string.

    Args:
        score: VADER compound score in [-1.0, 1.0].

    Returns:
        Descriptive string with color indicator.
    """
    if score is None:
        return "⚪ Neutral (0.00)"
    if score >= 0.05:
        return f"🟢 Positive ({score:+.2f})"
    if score <= -0.05:
        return f"🔴 Negative ({score:+.2f})"
    return f"⚪ Neutral ({score:+.2f})"


# ---------------------------------------------------------------------------
# Tab Views
# ---------------------------------------------------------------------------

def render_queue_tab(pipeline: TriagePipeline, db_path: Path) -> None:
    """Render the Live Priority Triage Queue tab.

    Args:
        pipeline: Central triage pipeline instance.
        db_path: Path to the SQLite database.
    """
    st.subheader("⚡ Live Priority Triage Queue (Heap Ranked)")
    st.caption("Tickets are dynamically prioritized using base urgency, negative customer sentiment, and waiting time age bonus.")

    df = load_tickets_dataframe(db_path)
    if df.empty:
        st.info("The database has no tickets yet. Ingest tickets via the Ingest tab or run `python main.py`.")
        return

    # Filter controls
    col_f1, col_f2, col_f3, col_f4 = st.columns([2, 2, 2, 3])
    with col_f1:
        categories = ["All"] + sorted([c for c in df["category_name"].dropna().unique()])
        selected_cat = st.selectbox("Filter Category:", categories)
    with col_f2:
        urgencies = ["All", "critical", "high", "medium", "low"]
        selected_urg = st.selectbox("Filter Urgency:", urgencies)
    with col_f3:
        statuses = ["Active (Open & In Progress)", "All", "open", "in_progress", "resolved", "closed"]
        selected_status = st.selectbox("Filter Status:", statuses)
    with col_f4:
        search_query = st.text_input("🔍 Search Subject / Body / Order:", placeholder="e.g. #93841, refund, error")

    # Apply filters
    filtered = df.copy()
    if selected_cat != "All":
        filtered = filtered[filtered["category_name"] == selected_cat]
    if selected_urg != "All":
        filtered = filtered[filtered["urgency"] == selected_urg]

    if selected_status == "Active (Open & In Progress)":
        filtered = filtered[filtered["status"].isin(["open", "in_progress"])]
    elif selected_status != "All":
        filtered = filtered[filtered["status"] == selected_status]

    if search_query:
        q = search_query.lower()
        filtered = filtered[
            filtered["subject"].str.lower().str.contains(q, na=False)
            | filtered["body"].str.lower().str.contains(q, na=False)
            | filtered["order_id"].str.lower().str.contains(q, na=False)
        ]

    # Metrics row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matching Tickets", len(filtered))
    mean_prio = filtered["priority_score"].mean() if not filtered.empty else 0.0
    m2.metric("Mean Priority Score", f"{mean_prio:.2f}")
    crit_count = (filtered["urgency"] == "critical").sum()
    m3.metric("Critical Urgency", int(crit_count))
    dup_count = filtered["duplicate_of"].notna().sum()
    m4.metric("Subordinate Duplicates", int(dup_count))

    st.markdown("---")

    # Display items
    page_size = 15
    paginated = filtered.iloc[:page_size]

    for _, row in paginated.iterrows():
        tid = int(row["ticket_id"])
        urg_badge = URGENCY_ICONS.get(row["urgency"], row["urgency"])
        status_badge = STATUS_ICONS.get(row["status"], row["status"])
        sent_badge = format_sentiment(row["sentiment_score"])
        dup_tag = f"⚠️ [Duplicate of #{int(row['duplicate_of'])}]" if pd.notna(row["duplicate_of"]) else ""
        prio_val = float(row["priority_score"]) if pd.notna(row["priority_score"]) else 0.0

        title_header = f"**#{tid}** — {row['subject']}  |  {urg_badge}  |  Priority: `{prio_val:.2f}`  |  {status_badge} {dup_tag}"

        with st.expander(title_header, expanded=False):
            c_left, c_right = st.columns([3, 2])
            with c_left:
                st.markdown(f"**Customer Email:** `{row['customer_email'] or 'N/A'}`  |  **Order ID:** `{row['order_id'] or 'N/A'}`")
                st.markdown(f"**Category:** `{row['category_name'] or 'General'}`  |  **Assigned Agent:** **{row['agent_name'] or 'Unassigned'}**")
                st.markdown(f"**Customer Sentiment:** {sent_badge}")
                st.markdown(f"**Created:** `{row['created_at']}`")
                st.info(f"**Message Body:**\n\n{row['body']}")

            with c_right:
                st.markdown("#### 🛠️ Ticket Actions")
                new_status = st.selectbox(
                    "Update Status:",
                    ["open", "in_progress", "resolved", "closed"],
                    index=["open", "in_progress", "resolved", "closed"].index(row["status"]),
                    key=f"status_select_{tid}",
                )
                res_note = st.text_area("Resolution Note (if resolving):", key=f"res_note_{tid}", height=68)

                if st.button("Apply Update", key=f"btn_apply_{tid}"):
                    conn = get_connection(db_path)
                    try:
                        update_ticket(conn, ticket_id=tid, status=new_status)
                        if new_status in ("resolved", "closed") and res_note.strip():
                            create_resolution(conn, ticket_id=tid, resolution_note=res_note.strip())
                        st.success(f"Ticket #{tid} updated to {new_status}!")
                        st.rerun()
                    finally:
                        conn.close()


def render_ingest_tab(pipeline: TriagePipeline, db_path: Path) -> None:
    """Render the Submit & Triage New Ticket tab.

    Args:
        pipeline: Central triage pipeline instance.
        db_path: Path to the SQLite database.
    """
    st.subheader("⚡ Ingest & Triage Incoming Support Ticket")
    st.caption("Submitting a ticket runs end-to-end multi-modal triage: Vision OCR $\\to$ NLTK Entity/Sentiment $\\to$ ML Classification $\\to$ Cosine Deduplication $\\to$ Priority Heap Ranking.")

    with st.form("ticket_submission_form"):
        col_s1, col_s2 = st.columns([2, 1])
        with col_s1:
            subject = st.text_input("Subject Line *", placeholder="e.g. Urgent: Gateway timeout when charging order #99441")
            customer_email = st.text_input("Customer Email", placeholder="e.g. customer@example.com")
        with col_s2:
            urgency_override = st.selectbox("Urgency (or Auto-Detect):", ["Auto-Detect (ML)", "low", "medium", "high", "critical"])
            category_override = st.selectbox("Category (or Auto-Detect):", ["Auto-Detect (ML)", "Billing", "Technical", "Shipping", "Account", "Product", "Returns", "General Inquiry"])

        body = st.text_area("Ticket Body Message *", placeholder="Describe the customer's issue in detail...", height=120)

        uploaded_file = st.file_uploader(
            "📷 Screenshot Attachment (Optional — Preprocessed with OpenCV & OCR):",
            type=["png", "jpg", "jpeg"],
        )

        submitted = st.form_submit_button("⚡ Run Live Triage Pipeline", use_container_width=True)

    if submitted:
        if not subject.strip() or not body.strip():
            st.error("Please provide both a Subject Line and a Message Body.")
            return

        attachment_path: Optional[str] = None
        temp_img_file: Optional[Path] = None

        if uploaded_file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                tmp.write(uploaded_file.getvalue())
                attachment_path = tmp.name
                temp_img_file = Path(tmp.name)

        final_urg = None if urgency_override == "Auto-Detect (ML)" else urgency_override
        final_cat = None if category_override == "Auto-Detect (ML)" else category_override

        with st.spinner("Executing end-to-end triage pipeline …"):
            result = pipeline.triage_ticket(
                subject=subject.strip(),
                body=body.strip(),
                customer_email=customer_email.strip() if customer_email else None,
                urgency=final_urg,
                category_name=final_cat,
                attachment_path=attachment_path,
                auto_save=True,
            )

        # Cleanup temp file
        if temp_img_file and temp_img_file.exists():
            try:
                temp_img_file.unlink()
            except Exception:
                pass

        st.success(f"🎉 Ticket successfully triaged and stored in database as **Ticket #{result['ticket_id']}**!")

        # Results dossier
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Predicted Category", f"{result['category']}", f"{result['category_confidence']*100:.1f}% conf")
        urg_label = result['urgency'].upper()
        r2.metric("Urgency Level", urg_label, f"{result['urgency_confidence']*100:.1f}% conf")
        r3.metric("Customer Sentiment", f"{result['sentiment_score']:+.2f}", result["sentiment_label"])
        prio_score = result['priority_score']
        r4.metric("Assigned Priority Score", f"{prio_score:.2f}")

        # Entities & OCR Dossier
        st.markdown("#### 📋 Extracted Business Entities & Deduplication Analysis")
        col_ent, col_dup = st.columns(2)

        with col_ent:
            st.markdown("**Entities Detected via NLP & OCR:**")
            st.write({
                "Order IDs": result["entities"].get("order_ids", []),
                "Customer Emails": result["entities"].get("emails", []),
                "Currency Amounts": result["entities"].get("amounts", []),
                "Dates": result["entities"].get("dates", []),
            })
            if result.get("assigned_agent_name"):
                st.info(f"👤 Auto-assigned to agent: **{result['assigned_agent_name']}**")

        with col_dup:
            st.markdown("**Duplicate Detection (Cosine Similarity):**")
            if result["is_duplicate"]:
                st.warning(
                    f"⚠️ Duplicate Detected! Matches Ticket **#{result['duplicate_of']}** "
                    f"with **{result['duplicate_similarity']*100:.1f}%** cosine similarity."
                )
            else:
                st.success(f"✅ Unique Ticket. Scanned against all existing knowledge base tickets.")

            if result.get("ocr_processed"):
                st.info(f"📷 Vision OCR successfully extracted **{result.get('ocr_char_count', 0)}** characters from attached screenshot.")


def render_chatbot_tab(chatbot: ChatbotEngine) -> None:
    """Render the Conversational Rule-Based Chatbot tab.

    Args:
        chatbot: ChatbotEngine instance.
    """
    st.subheader("💬 Support Triage Chatbot Assistant")
    st.caption("Ask natural language queries like *'Show urgent billing tickets this week'*, *'How many open technical tickets?'*, or *'Show top priority tickets'*.")

    # Starter chips
    st.markdown("**💡 Quick Query Starters:**")
    starters = [
        "Show urgent billing tickets this week",
        "How many open technical tickets?",
        "Show top priority tickets",
        "Show details of ticket #22",
        "Show agent workload",
        "What is the average sentiment?",
    ]
    cols = st.columns(3)
    for idx, prompt in enumerate(starters):
        col = cols[idx % 3]
        if col.button(prompt, key=f"chip_{idx}", use_container_width=True):
            st.session_state["chat_input_val"] = prompt

    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {
                "role": "assistant",
                "content": (
                    "👋 Hello! I am your AI Support Ticket Triage Assistant.\n\n"
                    "You can ask me to search tickets by urgency, category, status, date, or order ID, "
                    "inspect high-priority queues, and review system statistics."
                ),
            }
        ]

    # Display chat history
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Handle input
    user_query = st.chat_input("Ask a question about support tickets…")
    if "chat_input_val" in st.session_state and st.session_state["chat_input_val"]:
        user_query = st.session_state.pop("chat_input_val")

    if user_query:
        # Display user query
        st.session_state["messages"].append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Generate bot response
        with st.spinner("Querying triage database …"):
            response = chatbot.ask(user_query)
            bot_reply = response["response_text"]

        st.session_state["messages"].append({"role": "assistant", "content": bot_reply})
        with st.chat_message("assistant"):
            st.markdown(bot_reply)


def render_analytics_tab(db_path: Path) -> None:
    """Render Analytics, Charts, Outlier, and SciPy Statistical Analysis.

    Args:
        db_path: Path to the SQLite database.
    """
    st.subheader("📈 Statistical Analysis & EDA Dashboard")
    st.caption("Comprehensive data distributions, publication-ready charts, outlier detection, and SciPy Chi-Square hypothesis testing.")

    # Charts section
    st.markdown("### 📊 Publication-Grade EDA Charts")
    chart_files = [
        ("Category Distribution", CHARTS_DIR / "category_distribution.png"),
        ("Urgency Breakdown", CHARTS_DIR / "urgency_distribution.png"),
        ("Sentiment by Category", CHARTS_DIR / "sentiment_by_category.png"),
        ("Ticket Volume Over Time", CHARTS_DIR / "tickets_over_time.png"),
    ]

    c1, c2 = st.columns(2)
    for i, (title, path) in enumerate(chart_files):
        target_col = c1 if i % 2 == 0 else c2
        with target_col:
            st.markdown(f"**{title}**")
            if path.exists():
                st.image(str(path), use_container_width=True)
            else:
                st.info(f"Chart `{path.name}` not found. Run `python main.py` to generate charts.")

    st.markdown("---")

    # SciPy Statistics Section
    st.markdown("### 🔬 SciPy Statistical Hypothesis Testing & Outliers")
    from analysis.statistics import run_statistical_analysis

    with st.spinner("Computing statistical metrics on current database …"):
        stats = run_statistical_analysis(db_path=db_path)

    cat_urg = stats.get("chi_square_category_vs_urgency", {})
    cat_stat = stats.get("chi_square_category_vs_status", {})
    outliers = stats.get("outliers", {})

    col_stat1, col_stat2 = st.columns(2)
    with col_stat1:
        st.markdown("#### Chi-Square Test: Category vs. Urgency")
        st.write({
            "Chi-Square Statistic (χ²)": f"{cat_urg.get('chi2_statistic', 0.0):.4f}",
            "p-value": f"{cat_urg.get('p_value', 1.0):.6f}",
            "Degrees of Freedom": cat_urg.get("degrees_of_freedom", 0),
            "Cramér's V (Effect Size)": f"{cat_urg.get('cramers_v', 0.0):.4f}",
            "Statistically Significant (α=0.05)": cat_urg.get("is_significant", False),
        })

    with col_stat2:
        st.markdown("#### Chi-Square Test: Category vs. Status")
        st.write({
            "Chi-Square Statistic (χ²)": f"{cat_stat.get('chi2_statistic', 0.0):.4f}",
            "p-value": f"{cat_stat.get('p_value', 1.0):.6f}",
            "Degrees of Freedom": cat_stat.get("degrees_of_freedom", 0),
            "Cramér's V (Effect Size)": f"{cat_stat.get('cramers_v', 0.0):.4f}",
            "Statistically Significant (α=0.05)": cat_stat.get("is_significant", False),
        })

    st.markdown("#### 🎯 Outlier Detection Summary (Z-Score & Tukey IQR)")
    o1, o2, o3 = st.columns(3)
    o1.metric("Sentiment Score Outliers", outliers.get("sentiment_outliers", {}).get("count", 0))
    o2.metric("Priority Score Outliers", outliers.get("priority_outliers", {}).get("count", 0))
    o3.metric("Text Length Outliers", outliers.get("length_outliers", {}).get("count", 0))


# ---------------------------------------------------------------------------
# Main Streamlit App Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    """Main Streamlit execution entrypoint."""
    st.set_page_config(
        page_title="Smart Customer Support Ticket Triage",
        page_icon="🎫",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    db_path = DEFAULT_DB_PATH
    initialise_database(db_path)
    pipeline = get_cached_pipeline(str(db_path))
    chatbot = get_cached_chatbot(str(db_path))

    # Sidebar
    with st.sidebar:
        st.title("🎫 Smart Triage")
        st.caption("AI-Powered Customer Support Ticket Routing & Prioritization")

        st.markdown("---")
        st.markdown("### 🖥️ System Health")
        ocr_status = "🟢 Active" if is_ocr_available() else "🟡 Degraded (Tesseract Missing)"
        st.write(f"**OCR Engine:** {ocr_status}")
        st.write(f"**Database:** `SQLite ({db_path.name})`")
        st.write(f"**ML Engine:** `TF-IDF + LogisticRegression`")

        conn = get_connection(db_path)
        try:
            total_t = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
            open_t = conn.execute("SELECT COUNT(*) FROM tickets WHERE status = 'open'").fetchone()[0]
            agents_count = conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0]
        finally:
            conn.close()

        st.write(f"**Total Ingested:** `{total_t:,}`")
        st.write(f"**Open Queue:** `{open_t:,}`")
        st.write(f"**Active Agents:** `{agents_count}`")

        st.markdown("---")
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.rerun()

    # Main Tabs
    tab_queue, tab_ingest, tab_chat, tab_analytics = st.tabs([
        "📋 Priority Queue",
        "⚡ Submit & Triage",
        "💬 Chatbot Assistant",
        "📈 Analytics & Stats",
    ])

    with tab_queue:
        render_queue_tab(pipeline, db_path)

    with tab_ingest:
        render_ingest_tab(pipeline, db_path)

    with tab_chat:
        render_chatbot_tab(chatbot)

    with tab_analytics:
        render_analytics_tab(db_path)


if __name__ == "__main__":
    main()
