"""
data/generate_sample_data.py
=============================
Generates a realistic synthetic customer-support ticket CSV
(``data/support_tickets_raw.csv``) that mirrors the schema of the
popular Kaggle "Customer Support Ticket Dataset".

Columns produced
----------------
ticket_id        – unique identifier
date_created     – ISO-8601 timestamp
customer_email   – anonymised e-mail
subject          – short subject line
body             – ticket body text
category         – one of 7 support categories
urgency          – low / medium / high / critical
status           – open / in_progress / resolved / closed
order_id         – alphanumeric order reference (some intentionally blank)
agent_name       – handling agent name
agent_email      – handling agent e-mail
resolution_note  – free-text resolution (blank when not yet resolved)

Run directly:  python data/generate_sample_data.py
"""

from __future__ import annotations

import logging
import random
import string
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
NUM_TICKETS: int = 1_000
OUT_PATH: Path = Path(__file__).parent / "support_tickets_raw.csv"

# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------
CATEGORIES: list[str] = [
    "Billing", "Technical", "Shipping", "Returns",
    "Account", "Product", "General Inquiry",
]

URGENCIES: list[str] = ["low", "medium", "high", "critical"]
URGENCY_WEIGHTS: list[float] = [0.30, 0.40, 0.20, 0.10]

STATUSES: list[str] = ["open", "in_progress", "resolved", "closed"]
STATUS_WEIGHTS: list[float] = [0.25, 0.20, 0.35, 0.20]

AGENTS: list[tuple[str, str]] = [
    ("Alice Johnson",  "alice.johnson@support.example.com"),
    ("Bob Martinez",   "bob.martinez@support.example.com"),
    ("Carol White",    "carol.white@support.example.com"),
    ("David Lee",      "david.lee@support.example.com"),
    ("Eva Brown",      "eva.brown@support.example.com"),
]

# Subject / body templates per category
TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "Billing": [
        ("Incorrect charge on my account",
         "I was charged {amount} but the agreed price was {amount2}. "
         "Please refund the difference immediately."),
        ("Double billing issue",
         "I see two identical charges of {amount} dated {date} on my statement. "
         "Order {order_id} should only appear once."),
        ("Invoice not received",
         "I completed purchase {order_id} on {date} but have not received an invoice. "
         "Could you send it to my email?"),
    ],
    "Technical": [
        ("App crashes on login",
         "Every time I try to sign in the app closes unexpectedly. "
         "Device: {device}. App version: {version}."),
        ("API returning 500 errors",
         "Since {date} your API endpoint /v2/orders returns HTTP 500 for order {order_id}. "
         "This is blocking our integration."),
        ("Cannot upload files",
         "File upload fails with 'unsupported format' even for {ext} files that worked before. "),
    ],
    "Shipping": [
        ("Order not arrived",
         "My order {order_id} placed on {date} has not arrived. "
         "Tracking shows it left the warehouse but nothing since."),
        ("Wrong item delivered",
         "I received the wrong product for order {order_id}. "
         "I ordered a {product} but got something else entirely."),
        ("Damaged package",
         "The package for order {order_id} arrived visibly damaged. "
         "Several items inside were broken. Please arrange a replacement."),
    ],
    "Returns": [
        ("Return label not working",
         "The return label for order {order_id} keeps showing 'invalid barcode' at the post office."),
        ("Refund not processed",
         "I returned items from order {order_id} on {date} and still have not received my refund of {amount}."),
        ("Return window inquiry",
         "I need to know if I can still return order {order_id} placed on {date}. "
         "It is slightly outside the standard window."),
    ],
    "Account": [
        ("Cannot reset password",
         "The password reset link expired before I could click it. "
         "I have tried three times. Please assist."),
        ("Account locked out",
         "My account was locked after too many failed login attempts. "
         "Please unlock it for email {email}."),
        ("Subscription cancellation",
         "I would like to cancel my subscription effective {date}. "
         "Please confirm and stop future billing."),
    ],
    "Product": [
        ("Product quality complaint",
         "The {product} I received from order {order_id} stopped working after {days} days. "
         "This is below expected quality."),
        ("Missing parts",
         "My order {order_id} was missing the {product} accessory listed on the product page."),
        ("Product compatibility question",
         "I need to know if the {product} is compatible with model {version} before I purchase."),
    ],
    "General Inquiry": [
        ("Question about loyalty points",
         "How do I redeem the {amount2} loyalty points on my account? "
         "I cannot find the option in settings."),
        ("Operating hours inquiry",
         "What are your customer support hours? I need to speak to someone about order {order_id}."),
        ("Bulk order discount",
         "We are looking to place a bulk order of around {amount2} units. "
         "Do you offer volume discounts?"),
    ],
}

RESOLUTION_NOTES: dict[str, list[str]] = {
    "Billing": [
        "Refund of {amount} processed. Customer notified by email.",
        "Duplicate charge reversed. Settlement within 3-5 business days.",
        "Invoice resent to customer email.",
    ],
    "Technical": [
        "Issue reproduced and escalated to engineering team. Fix deployed in v{version}.",
        "Workaround provided. Permanent fix scheduled for next release.",
        "Cache cleared on server side. Customer confirmed issue resolved.",
    ],
    "Shipping": [
        "Replacement dispatched via express courier. Tracking shared.",
        "Carrier investigated. Package located and re-routed.",
        "Full refund issued as package was lost in transit.",
    ],
    "Returns": [
        "New return label emailed to customer.",
        "Refund of {amount} issued to original payment method.",
        "Return window extended as a one-time courtesy.",
    ],
    "Account": [
        "Password reset link reissued with extended expiry.",
        "Account unlocked. Customer advised to enable 2FA.",
        "Subscription cancelled. Confirmation email sent.",
    ],
    "Product": [
        "Replacement unit dispatched. Return label attached.",
        "Missing part shipped separately. ETA 2-3 days.",
        "Compatibility confirmed. Customer proceeded with purchase.",
    ],
    "General Inquiry": [
        "Points redemption explained and link shared.",
        "Support hours communicated. Callback scheduled.",
        "Volume discount quote emailed to customer.",
    ],
}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _rand_order_id(rng: random.Random) -> str:
    """Generate a realistic order ID like ``ORD-A3X9K``."""
    return "ORD-" + "".join(rng.choices(string.ascii_uppercase + string.digits, k=5))


def _rand_email(rng: random.Random, idx: int) -> str:
    """Generate an anonymised customer e-mail."""
    domains = ["gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "example.com"]
    return f"customer{idx:04d}@{rng.choice(domains)}"


def _rand_amount(rng: random.Random) -> str:
    """Generate a dollar amount string."""
    return f"${rng.randint(10, 500)}.{rng.randint(0, 99):02d}"


def _rand_date(rng: random.Random, base: datetime) -> str:
    """Generate a past date string relative to *base*."""
    delta = timedelta(days=rng.randint(1, 365))
    return (base - delta).strftime("%Y-%m-%d")


def _fill_template(template: str, rng: random.Random, base: datetime, order_id: str, email: str) -> str:
    """Fill placeholders in a text template."""
    return template.format(
        amount=_rand_amount(rng),
        amount2=str(rng.randint(5, 300)),
        date=_rand_date(rng, base),
        order_id=order_id,
        email=email,
        device=rng.choice(["iPhone 14", "Samsung S22", "Pixel 7", "MacBook Pro"]),
        version=f"{rng.randint(1,5)}.{rng.randint(0,9)}.{rng.randint(0,9)}",
        ext=rng.choice(["PNG", "PDF", "XLSX", "CSV"]),
        product=rng.choice(["wireless charger", "smartwatch", "headphones", "laptop stand"]),
        days=rng.randint(2, 30),
    )


def generate_tickets(n: int = NUM_TICKETS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate *n* synthetic support ticket rows as a DataFrame.

    Args:
        n: Number of tickets to generate.
        seed: Random seed for reproducibility.

    Returns:
        A :class:`pandas.DataFrame` with all ticket columns.
    """
    rng = random.Random(seed)
    base = datetime(2025, 11, 29)
    rows: list[dict] = []

    for i in range(1, n + 1):
        category = rng.choice(CATEGORIES)
        urgency = rng.choices(URGENCIES, weights=URGENCY_WEIGHTS)[0]
        status = rng.choices(STATUSES, weights=STATUS_WEIGHTS)[0]
        agent = rng.choice(AGENTS)
        order_id = _rand_order_id(rng) if rng.random() > 0.15 else ""
        email = _rand_email(rng, i)
        created_at = base - timedelta(
            days=rng.randint(0, 364),
            hours=rng.randint(0, 23),
            minutes=rng.randint(0, 59),
        )

        subj_tmpl, body_tmpl = rng.choice(TEMPLATES[category])
        subject = _fill_template(subj_tmpl, rng, base, order_id or "N/A", email)
        body = _fill_template(body_tmpl, rng, base, order_id or "N/A", email)

        # Resolution note only for resolved/closed tickets
        if status in ("resolved", "closed"):
            note_tmpl = rng.choice(RESOLUTION_NOTES[category])
            resolution_note = _fill_template(note_tmpl, rng, base, order_id or "N/A", email)
        else:
            resolution_note = ""

        rows.append({
            "ticket_id":       f"TKT-{i:05d}",
            "date_created":    created_at.strftime("%Y-%m-%d %H:%M:%S"),
            "customer_email":  email,
            "subject":         subject,
            "body":            body,
            "category":        category,
            "urgency":         urgency,
            "status":          status,
            "order_id":        order_id,
            "agent_name":      agent[0],
            "agent_email":     agent[1],
            "resolution_note": resolution_note,
        })

    # Inject ~3 % intentional duplicates (same subject + body, different ticket_id)
    num_dupes = max(1, n // 33)
    dupe_sources = rng.sample(rows, num_dupes)
    for src in dupe_sources:
        i += 1
        dupe = src.copy()
        dupe["ticket_id"] = f"TKT-{i:05d}"
        dupe["customer_email"] = _rand_email(rng, i)
        dupe["date_created"] = (
            datetime.strptime(src["date_created"], "%Y-%m-%d %H:%M:%S")
            + timedelta(hours=rng.randint(1, 48))
        ).strftime("%Y-%m-%d %H:%M:%S")
        rows.append(dupe)

    df = pd.DataFrame(rows)
    logger.info("Generated %d ticket rows (%d intentional duplicates)", len(df), num_dupes)
    return df


if __name__ == "__main__":
    df = generate_tickets()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    logger.info("Saved to %s", OUT_PATH)
