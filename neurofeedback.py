"""
neurofeedback.py — Simulated real-time inference + live visual neurofeedback.

Simulated streaming:
  A held-out recording is replayed window-by-window (at real-time pacing or
  as fast as possible) with predicted state + confidence printed at each step.

Visual feedback (matplotlib):
  A circle whose properties encode the current mental state:
    • Color : green  = relaxed (eyes-closed, alpha-dominant)
              orange = alert   (eyes-open, beta-dominant)
    • Size  : grows the longer the same state holds (streak × scale factor)
    • Title : state label + confidence percentage
"""

from __future__ import annotations

import time
import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation

from utils import LABEL_NAMES, get_logger
from pipeline.features import extract_features
from pipeline.classifier import predict_window, load_model

log = get_logger(__name__)

# ── State → visual mapping ────────────────────────────────────────────────────
STATE_COLOR = {
    0: "#4CAF50",   # relaxed → green
    1: "#FF9800",   # alert   → orange
}
BASE_RADIUS  = 0.25
RADIUS_SCALE = 0.02   # added per-window streak


# ── Text display (no GUI) ─────────────────────────────────────────────────────

def print_prediction(step: int, label: int, confidence: float) -> None:
    state = LABEL_NAMES[label]
    bar   = "█" * int(confidence * 20)
    print(f"  [{step:>4d}]  {state:<12s}  conf={confidence:.2f}  |{bar:<20s}|")


# ── Simulated real-time replay ────────────────────────────────────────────────

def simulate_stream(windows: list[np.ndarray],
                    labels: list[int],
                    sfreq: float,
                    model=None,
                    realtime: bool = False,
                    window_sec: float = 2.0,
                    show_gui: bool = True,
                    ) -> tuple[list[int], list[float]]:
    """
    Replay windows one at a time, predicting mental state for each.

    Parameters
    ----------
    windows   : held-out EEG windows  (preprocessed)
    labels    : ground-truth labels (used only for accuracy logging at end)
    sfreq     : sampling frequency
    model     : trained sklearn Pipeline; loaded from disk if None
    realtime  : if True, sleep window_sec seconds between steps to match
                real-world timing
    show_gui  : open the matplotlib neurofeedback circle window

    Returns
    -------
    predicted  : list of predicted integer labels
    confidences: list of confidence floats
    """
    if model is None:
        model = load_model()

    predicted, confidences = [], []
    streak = 0          # consecutive windows with same state
    last_label = -1

    # ── GUI setup ─────────────────────────────────────────────────────────────
    if show_gui:
        matplotlib.use("TkAgg") if "tkinter" in sys.modules else None
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
        ax.set_aspect("equal"); ax.axis("off")
        circle = plt.Circle((0, 0), BASE_RADIUS, color=STATE_COLOR[0])
        ax.add_patch(circle)
        title_txt = ax.set_title("Initialising …", fontsize=14, pad=12)

        legend_patches = [
            mpatches.Patch(color=STATE_COLOR[0], label="Relaxed (eyes-closed)"),
            mpatches.Patch(color=STATE_COLOR[1], label="Alert (eyes-open)"),
        ]
        ax.legend(handles=legend_patches, loc="lower center", fontsize=9)
        plt.tight_layout()
        plt.ion()
        plt.show()

    print("\n── Simulated real-time replay ──────────────────────────────")
    print(f"   Windows : {len(windows)}   |   realtime : {realtime}\n")

    for step, (window, true_label) in enumerate(zip(windows, labels)):
        fv          = extract_features(window, sfreq)
        label, conf = predict_window(model, fv)
        predicted.append(label)
        confidences.append(conf)

        # Update streak counter
        if label == last_label:
            streak += 1
        else:
            streak = 1
            last_label = label

        print_prediction(step, label, conf)

        # ── Update GUI ────────────────────────────────────────────────────────
        if show_gui:
            radius = BASE_RADIUS + streak * RADIUS_SCALE
            radius = min(radius, 0.75)   # cap so it stays on screen
            circle.set_radius(radius)
            circle.set_color(STATE_COLOR[label])
            title_txt.set_text(
                f"{LABEL_NAMES[label].replace('_', ' ').title()}  "
                f"({conf*100:.0f}% conf)  streak={streak}"
            )
            fig.canvas.draw_idle()
            fig.canvas.flush_events()

        if realtime:
            time.sleep(window_sec)

    # ── Summary ───────────────────────────────────────────────────────────────
    acc = sum(p == t for p, t in zip(predicted, labels)) / len(labels)
    print(f"\n── Replay complete  |  stream accuracy = {acc:.3f} ──\n")

    if show_gui:
        plt.ioff()
        plt.show(block=False)

    return predicted, confidences
