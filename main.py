"""
main.py — EEG Mental State Classifier — full pipeline entry point.

Usage
-----
  python main.py                          # full run: train + replay + dashboard
  python main.py --stage train            # only download, preprocess, train
  python main.py --stage replay           # only replay (model must exist)
  python main.py --stage dashboard        # only show dashboard
  python main.py --subjects 1 2 3         # pick specific subjects (default: 1 2 3)
  python main.py --model svm              # use SVM instead of RandomForest
  python main.py --realtime               # pace replay at 1 window / 2 s
  python main.py --no-gui                 # skip matplotlib neurofeedback circle

Pipeline order
--------------
  1. Download data    (mne.datasets.eegbci)
  2. Preprocess       (bandpass + notch filter, 2-s windows)
  3. Feature extract  (band powers, ratios)
  4. Train classifier (RandomForest / SVM, cross-validate, save)
  5. Replay stream    (simulated real-time inference on held-out subject)
  6. Log session      (SQLite + CSV)
  7. Dashboard        (matplotlib analytics)
"""

import argparse
import sys
import numpy as np
from sklearn.model_selection import train_test_split

from utils import get_logger, log_session
from pipeline.preprocess import load_dataset, load_subject_windows, download_subjects
from pipeline.features import extract_feature_matrix
from pipeline.classifier import (
    cross_validate_model, train_and_evaluate, load_model
)
from neurofeedback import simulate_stream
from dashboard import show_dashboard

log = get_logger("main")


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="EEG Mental State Classifier — Phase 1 (software pipeline)"
    )
    p.add_argument("--stage",    default="all",
                   choices=["all", "train", "replay", "dashboard"],
                   help="Pipeline stage to run (default: all)")
    p.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3],
                   help="PhysioNet subject IDs to use for training (default: 1 2 3)")
    p.add_argument("--replay-subject", type=int, default=None,
                   help="Subject to replay for inference (default: last in --subjects)")
    p.add_argument("--model",    default="rf", choices=["rf", "svm"],
                   help="Classifier type: rf=RandomForest, svm=SVM (default: rf)")
    p.add_argument("--realtime", action="store_true",
                   help="Pace the replay to real time (2 s per window)")
    p.add_argument("--no-gui",   action="store_true",
                   help="Disable the matplotlib neurofeedback circle")
    p.add_argument("--cv-only",  action="store_true",
                   help="Run cross-validation only, skip final train+save")
    return p.parse_args()


# ── Stage: Train ──────────────────────────────────────────────────────────────

def stage_train(args: argparse.Namespace):
    log.info("═══ STAGE: Data loading + preprocessing ═══")
    train_subjects = args.subjects
    windows, labels, sfreq = load_dataset(train_subjects)

    log.info("═══ STAGE: Feature extraction ═══")
    X = extract_feature_matrix(windows, sfreq)
    y = np.array(labels, dtype=np.int32)

    log.info("Class balance — relaxed: %d  alert: %d",
             (y == 0).sum(), (y == 1).sum())

    log.info("═══ STAGE: Cross-validation ═══")
    cross_validate_model(X, y, kind=args.model)

    if not args.cv_only:
        log.info("═══ STAGE: Final training + evaluation ═══")
        train_and_evaluate(X, y, kind=args.model, save=True)

    return sfreq


# ── Stage: Replay ─────────────────────────────────────────────────────────────

def stage_replay(args: argparse.Namespace, sfreq: float | None = None):
    log.info("═══ STAGE: Simulated real-time replay ═══")

    replay_subject = args.replay_subject or args.subjects[-1]

    # Download if necessary and load the replay subject's windows
    download_subjects([replay_subject])
    wins, lbls, sf = load_subject_windows(replay_subject)
    sfreq = sfreq or sf

    # Use the last 20 % of windows as the "held-out" stream
    _, replay_wins, _, replay_lbls = train_test_split(
        wins, lbls, test_size=0.2, stratify=lbls, random_state=99
    )

    model = load_model()
    predicted, confidences = simulate_stream(
        replay_wins, replay_lbls, sfreq,
        model=model,
        realtime=args.realtime,
        show_gui=not args.no_gui,
    )

    log.info("═══ STAGE: Logging session ═══")
    log_session(f"S{replay_subject:03d}", predicted, confidences)
    log.info("Session logged.")

    return predicted, confidences


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args  = parse_args()
    sfreq = None

    print("\n" + "╔" + "═"*56 + "╗")
    print("║  EEG Mental State Classifier — Phase 1 (Python)       ║")
    print("╚" + "═"*56 + "╝\n")

    if args.stage in ("all", "train"):
        sfreq = stage_train(args)

    if args.stage in ("all", "replay"):
        stage_replay(args, sfreq=sfreq)

    if args.stage in ("all", "dashboard"):
        log.info("═══ STAGE: Dashboard ═══")
        show_dashboard()

    print("\nDone. ✓\n")


if __name__ == "__main__":
    main()
