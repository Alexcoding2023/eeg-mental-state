"""
dashboard.py — Session logging and matplotlib analytics dashboard.

Each replay session is stored in:
  • sessions.db   (SQLite — via utils.log_session)
  • sessions.csv  (flat CSV  — via utils.log_session)

The dashboard reads all logged sessions and renders:
  1. State distribution pie chart (% relaxed vs alert across all sessions)
  2. Average confidence per session  (bar chart)
  3. State timeline for the most recent session (step-wise line plot)
  4. Alpha vs Beta band power scatter (if feature data is supplied)
"""

from __future__ import annotations

import sqlite3
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator

from utils import DB_PATH, CSV_PATH, LABEL_NAMES, get_logger, init_db

log = get_logger(__name__)


# ── Data loading ───────────────────────────────────────────────────────────────

def load_sessions() -> list[dict]:
    """Return all session rows from the SQLite database as a list of dicts."""
    if not DB_PATH.exists():
        return []
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM sessions ORDER BY id ASC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── Individual plots ───────────────────────────────────────────────────────────

def _plot_state_distribution(ax: plt.Axes, sessions: list[dict]) -> None:
    """Pie chart of global relaxed vs alert window counts."""
    total_alert   = sum(s["pct_alert"]   / 100 * s["n_windows"] for s in sessions)
    total_relaxed = sum(s["pct_relaxed"] / 100 * s["n_windows"] for s in sessions)
    sizes  = [total_relaxed, total_alert]
    labels = ["Relaxed (eyes-closed)", "Alert (eyes-open)"]
    colors = ["#4CAF50", "#FF9800"]
    ax.pie(sizes, labels=labels, colors=colors,
           autopct="%1.1f%%", startangle=90,
           wedgeprops=dict(edgecolor="white"))
    ax.set_title("Global State Distribution", fontsize=12)


def _plot_confidence_per_session(ax: plt.Axes, sessions: list[dict]) -> None:
    """Bar chart of average confidence for each session."""
    ids   = [str(s["id"]) for s in sessions]
    confs = [s["avg_conf"] for s in sessions]
    x     = np.arange(len(ids))
    bars  = ax.bar(x, confs, color="#2196F3", edgecolor="white", width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(ids, fontsize=8)
    ax.set_xlabel("Session ID", fontsize=9)
    ax.set_ylabel("Avg Confidence", fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title("Avg Confidence per Session", fontsize=12)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    for bar, conf in zip(bars, confs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{conf:.2f}", ha="center", va="bottom", fontsize=7)


def _plot_state_timeline(ax: plt.Axes, session: dict) -> None:
    """Step-wise state label over time for a single session."""
    states = json.loads(session["states_json"])
    steps  = np.arange(len(states))
    colors = ["#4CAF50" if s == 0 else "#FF9800" for s in states]
    ax.scatter(steps, states, c=colors, s=18, zorder=3)
    ax.step(steps, states, where="post", color="#888", linewidth=0.8, alpha=0.5)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([LABEL_NAMES[0].replace("_", " "),
                        LABEL_NAMES[1].replace("_", " ")], fontsize=9)
    ax.set_xlabel("Window step", fontsize=9)
    ax.set_title(
        f"State Timeline — Session {session['id']}  "
        f"({session['timestamp']})",
        fontsize=11
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)


def _plot_pct_over_sessions(ax: plt.Axes, sessions: list[dict]) -> None:
    """Stacked area: % relaxed vs % alert across sessions."""
    ids     = [s["id"]         for s in sessions]
    relaxed = [s["pct_relaxed"] for s in sessions]
    alert   = [s["pct_alert"]   for s in sessions]
    ax.stackplot(ids, relaxed, alert,
                 labels=["% Relaxed", "% Alert"],
                 colors=["#4CAF50", "#FF9800"], alpha=0.75)
    ax.set_xlabel("Session ID", fontsize=9)
    ax.set_ylabel("% windows", fontsize=9)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("State % Over Sessions", fontsize=12)


# ── Main dashboard ─────────────────────────────────────────────────────────────

def show_dashboard() -> None:
    """Render the full analytics dashboard from logged session data."""
    sessions = load_sessions()
    if not sessions:
        log.warning("No sessions logged yet. Run a replay first.")
        print("No sessions found in database. Run main.py first.")
        return

    fig = plt.figure(figsize=(14, 9))
    fig.suptitle("EEG Mental State — Session Dashboard", fontsize=15, y=0.98)
    gs  = gridspec.GridSpec(2, 3, figure=fig,
                            hspace=0.45, wspace=0.4)

    ax_pie    = fig.add_subplot(gs[0, 0])
    ax_conf   = fig.add_subplot(gs[0, 1])
    ax_stack  = fig.add_subplot(gs[0, 2])
    ax_time   = fig.add_subplot(gs[1, :])

    _plot_state_distribution(ax_pie, sessions)
    _plot_confidence_per_session(ax_conf, sessions)
    _plot_pct_over_sessions(ax_stack, sessions)
    _plot_state_timeline(ax_time, sessions[-1])   # most recent session

    plt.savefig(DB_PATH.parent / "dashboard.png", dpi=150, bbox_inches="tight")
    log.info("Dashboard saved → %s", DB_PATH.parent / "dashboard.png")
    plt.show(block=False)
    plt.pause(1)
