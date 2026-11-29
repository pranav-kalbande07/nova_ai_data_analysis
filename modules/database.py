"""SQLite storage for analysis history."""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

DB_PATH = Path(os.environ.get("NOVA_DB_PATH", Path(__file__).resolve().parent.parent / "data" / "nova_history.db"))


def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(
        """CREATE TABLE IF NOT EXISTS analyses (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               created_at TEXT, dataset TEXT, n_rows INTEGER, n_cols INTEGER,
               target TEXT, task TEXT, best_model TEXT, metric TEXT, score REAL, summary TEXT)"""
    )
    return conn


def save_analysis(dataset, n_rows, n_cols, target=None, task=None, best_model=None, metric=None, score=None,
                  summary=None) -> None:
    try:
        with _conn() as conn:
            conn.execute(
                "INSERT INTO analyses (created_at, dataset, n_rows, n_cols, target, task, best_model, metric, score, summary) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), str(dataset), int(n_rows), int(n_cols), target, task,
                 best_model, metric, None if score is None else float(score), summary),
            )
    except Exception:
        pass  # history is a convenience - never break the app


def load_history() -> pd.DataFrame:
    try:
        with _conn() as conn:
            return pd.read_sql_query(
                "SELECT id, created_at AS 'When', dataset AS Dataset, n_rows AS Rows, n_cols AS Columns, target AS Target, "
                "task AS Task, best_model AS 'Best model', metric AS Metric, ROUND(score, 4) AS Score, summary AS Summary "
                "FROM analyses ORDER BY id DESC", conn)
    except Exception:
        return pd.DataFrame()


def clear_history() -> None:
    try:
        with _conn() as conn:
            conn.execute("DELETE FROM analyses")
    except Exception:
        pass
