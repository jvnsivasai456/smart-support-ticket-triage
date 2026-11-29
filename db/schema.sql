-- ============================================================
-- Smart Customer Support Ticket Triage System
-- Database schema (SQLite)
-- ============================================================

PRAGMA foreign_keys = ON;

-- Agents who handle tickets
CREATE TABLE IF NOT EXISTS agents (
    agent_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL,
    email       TEXT    NOT NULL UNIQUE,
    department  TEXT,
    created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- Top-level ticket categories
CREATE TABLE IF NOT EXISTS categories (
    category_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT    NOT NULL UNIQUE,
    description  TEXT
);

-- Core tickets table
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    subject         TEXT    NOT NULL,
    body            TEXT    NOT NULL,
    customer_email  TEXT,
    order_id        TEXT,
    category_id     INTEGER REFERENCES categories(category_id) ON DELETE SET NULL,
    urgency         TEXT    CHECK(urgency IN ('low','medium','high','critical')) DEFAULT 'medium',
    status          TEXT    CHECK(status IN ('open','in_progress','resolved','closed')) DEFAULT 'open',
    sentiment_score REAL,
    priority_score  REAL,
    duplicate_of    INTEGER REFERENCES tickets(ticket_id) ON DELETE SET NULL,
    assigned_agent  INTEGER REFERENCES agents(agent_id) ON DELETE SET NULL,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    updated_at      TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- Resolution records (one-to-one with a resolved/closed ticket)
CREATE TABLE IF NOT EXISTS resolutions (
    resolution_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id       INTEGER NOT NULL UNIQUE REFERENCES tickets(ticket_id) ON DELETE CASCADE,
    agent_id        INTEGER REFERENCES agents(agent_id) ON DELETE SET NULL,
    resolution_note TEXT,
    resolved_at     TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- Trigger: keep updated_at current on tickets
CREATE TRIGGER IF NOT EXISTS trg_tickets_updated
AFTER UPDATE ON tickets
FOR EACH ROW
BEGIN
    UPDATE tickets SET updated_at = datetime('now') WHERE ticket_id = OLD.ticket_id;
END;
