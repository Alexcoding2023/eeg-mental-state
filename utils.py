"""
utils.py — Shared helpers used across the EEG pipeline.
"""

import logging
import os
import sqlite3
from datetime import datetime
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT_DIR   = Path(__file__).parent
DATA_DIR   = ROOT_DIR / "data"
MODEL_PATH = ROOT_DIR / "models" / "classifier.pkl"
DB_PATH    = ROOT_DIR / "sessions.db"
CSV_PATH   = ROOT_DIR / "sessions.csv"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

# ── EEG frequency bands ────────────────────────────────────────────────────────
# Each band is associated with a distinct mental/physiological state.
BANDS = {
    "delta": (0.5, 4.0),   # Deep sleep, unconscious processing, healing
    "theta": (4.0, 8.0),   # Drowsiness, daydreaming, light meditation
    "alpha": (8.0, 13.0),  # Relaxed wakefulness, eyes-closed rest, calm focus
    "beta":  (13.0, 30.0), # Active thinking, alertness, concentration, anxiety
    "gamma": (30.0, 45.0), # High-level cognition, perception binding, flow states
}

# Label mapping used throughout the project
LABEL_MAP = {
    "eyes_open":   1,   # Alert / focused baseline
    "eyes_closed": 0,   # Relaxed / resting baseline
}
LABEL_NAMES = {v: k for k, v in LABEL_MAP.items()}

# Window length used in all stages
WINDOW_SEC   = 2.0   # seconds
OVERLAP_FRAC = 0.5   # 50 % overlap between consecutive windows

# ── Logger ─────────────────────────────────────────────────────────────────────
def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                              datefmt="%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

# ── SQLite session log ─────────────────────────────────────────────────────────
def init_db() -> sqlite3.Connection:
    """Create (or open) the sessions SQLite database and ensure schema exists."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT    NOT NULL,
            subject     TEXT,
            n_windows   INTEGER,
            avg_conf    REAL,
            pct_alert   REAL,
            pct_relaxed REAL,
            states_json TEXT
        )
    """)
    conn.commit()
    return conn


def log_session(subject: str, states: list[int], confidences: list[float]) -> None:
    """Append a replay session summary to SQLite and CSV."""
    import json, csv

    n        = len(states)
    avg_conf = float(sum(confidences) / n) if n else 0.0
    pct_a    = states.count(1) / n * 100 if n else 0.0
    pct_r    = states.count(0) / n * 100 if n else 0.0
    ts       = datetime.now().isoformat(timespec="seconds")

    # SQLite
    conn = init_db()
    conn.execute(
        "INSERT INTO sessions (timestamp,subject,n_windows,avg_conf,pct_alert,pct_relaxed,states_json) "
        "VALUES (?,?,?,?,?,?,?)",
        (ts, subject, n, avg_conf, pct_a, pct_r, json.dumps(states))
    )
    conn.commit()
    conn.close()

    # CSV (append)
    write_header = not CSV_PATH.exists()
    with open(CSV_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["timestamp", "subject", "n_windows",
                        "avg_conf", "pct_alert", "pct_relaxed"])
        w.writerow([ts, subject, n, f"{avg_conf:.3f}",
                    f"{pct_a:.1f}", f"{pct_r:.1f}"])
