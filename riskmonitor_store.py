"""Run history and human-reviewed issue tracking using local SQLite."""
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import pandas as pd

TABLES = {
    "monitoring": "monitoring_history",
    "performance": "performance_history",
    "calibration": "calibration_history",
    "data_quality": "data_quality_history",
    "model_registry": "registry_history",
    "concept_review": "concept_review_history",
}
STATUSES = ("Open", "Investigating", "Resolved")
DECISIONS = ("Not reviewed", "Continue monitoring", "Investigate further",
             "Recommend retraining for approval", "No retraining recommended")

def connect(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(root / "monitoring.sqlite", timeout=20)
    con.execute("""CREATE TABLE IF NOT EXISTS runs
        (run_id TEXT PRIMARY KEY, dataset TEXT, created_utc TEXT, note TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS issues
        (issue_id TEXT PRIMARY KEY, run_id TEXT, model TEXT, month INTEGER,
        metric TEXT, value REAL, severity TEXT, owner TEXT, due_date TEXT,
        status TEXT, decision TEXT, notes TEXT, updated_utc TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS issue_audit
        (audit_id INTEGER PRIMARY KEY AUTOINCREMENT, issue_id TEXT,
        changed_utc TEXT, owner TEXT, due_date TEXT, status TEXT,
        decision TEXT, notes TEXT)""")
    return con

def persist(root, run_id, dataset, frames, issues):
    now = datetime.now(timezone.utc).isoformat()
    with connect(root) as con:
        con.execute("INSERT INTO runs VALUES (?, ?, ?, ?)",
                    (run_id, dataset, now, "Simulated monitoring cycles"))
        for key, table in TABLES.items():
            frame = frames[key].copy()
            frame.insert(0, "run_id", run_id)
            frame.to_sql(table, con, if_exists="append", index=False)
        columns = ["issue_id", "run_id", "model", "month", "metric", "value",
                   "severity", "owner", "due_date", "status", "decision",
                   "notes", "updated_utc"]
        issues = issues.copy()
        issues["updated_utc"] = now
        issues = issues.reindex(columns=columns)
        issues.to_sql("issues", con, if_exists="append", index=False)

def read_issues(root, run_id=None):
    with connect(root) as con:
        if run_id is None:
            return pd.read_sql_query("SELECT * FROM issues ORDER BY updated_utc DESC", con)
        return pd.read_sql_query(
            "SELECT * FROM issues WHERE run_id=? ORDER BY month, severity, model",
            con, params=(run_id,))

def read_runs(root):
    with connect(root) as con:
        return pd.read_sql_query(
            "SELECT * FROM runs ORDER BY created_utc DESC", con)

def update_issue(root, issue_id, owner, due_date, status, decision, notes):
    if status not in STATUSES or decision not in DECISIONS:
        raise ValueError("Invalid status or review decision.")
    if not owner.strip() or not notes.strip():
        raise ValueError("An owner and review note are required.")
    if status == "Resolved" and decision == "Not reviewed":
        raise ValueError("Record a human review decision before resolving.")
    now = datetime.now(timezone.utc).isoformat()
    with connect(root) as con:
        row = con.execute("SELECT issue_id FROM issues WHERE issue_id=?",
                          (issue_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown issue.")
        con.execute("""UPDATE issues SET owner=?, due_date=?, status=?, decision=?,
                    notes=?, updated_utc=? WHERE issue_id=?""",
                    (owner, due_date, status, decision, notes, now, issue_id))
        con.execute("""INSERT INTO issue_audit
                    (issue_id, changed_utc, owner, due_date, status, decision, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (issue_id, now, owner, due_date, status, decision, notes))

def read_audit(root):
    with connect(root) as con:
        return pd.read_sql_query("SELECT * FROM issue_audit ORDER BY audit_id DESC", con)
