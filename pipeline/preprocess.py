"""
pipeline/preprocess.py — Data loading and signal preprocessing.

PhysioNet EEG Motor Movement/Imagery Dataset (eegmmidb):
  - Run 1 : eyes open  (baseline, alert)
  - Run 2 : eyes closed (baseline, relaxed)
  Subjects are numbered 1–109.  We download a small subset via mne.datasets.

Preprocessing steps applied to every 2-second window:
  1. Bandpass filter  0.5–45 Hz  (removes DC drift + high-freq noise)
  2. Notch filter     50 / 60 Hz (removes power-line interference)
"""

from __future__ import annotations

import numpy as np
import mne
from mne.datasets import eegbci
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt

from utils import (
    DATA_DIR, BANDS, LABEL_MAP, WINDOW_SEC, OVERLAP_FRAC, get_logger
)

log = get_logger(__name__)

# Runs that contain the resting baselines we need
EYES_OPEN_RUNS   = [1]   # run 1 → eyes-open baseline
EYES_CLOSED_RUNS = [2]   # run 2 → eyes-closed baseline


# ── Download helpers ───────────────────────────────────────────────────────────

def download_subjects(subject_ids: list[int]) -> None:
    """
    Download EDF files for the given subject list into DATA_DIR.
    Safe to call repeatedly — MNE skips already-downloaded files.
    """
    all_runs = EYES_OPEN_RUNS + EYES_CLOSED_RUNS
    for sid in subject_ids:
        log.info("Downloading subject %03d …", sid)
        eegbci.load_data(sid, all_runs, path=str(DATA_DIR), update_path=False,
                         verbose=False)
    log.info("Download complete.")


# ── Raw loading ────────────────────────────────────────────────────────────────

def load_raw(subject_id: int, runs: list[int]) -> mne.io.Raw:
    """Load and concatenate EDF runs for one subject into a single Raw object."""
    files = eegbci.load_data(subject_id, runs, path=str(DATA_DIR),
                             update_path=False, verbose=False)
    raws = [mne.io.read_raw_edf(f, preload=True, verbose=False) for f in files]
    # Standardise channel names to 10-20 system labels
    mne.datasets.eegbci.standardize(raws[0])
    if len(raws) > 1:
        for r in raws[1:]:
            mne.datasets.eegbci.standardize(r)
        raw = mne.concatenate_raws(raws, verbose=False)
    else:
        raw = raws[0]
    raw.set_montage("standard_1020", on_missing="ignore", verbose=False)
    return raw


# ── Filtering ─────────────────────────────────────────────────────────────────

def bandpass_filter(data: np.ndarray, sfreq: float,
                    low: float = 0.5, high: float = 45.0,
                    order: int = 4) -> np.ndarray:
    """
    Zero-phase Butterworth bandpass filter.

    data  : shape (n_channels, n_samples)
    sfreq : sampling frequency in Hz
    """
    sos = butter(order, [low, high], btype="bandpass",
                 fs=sfreq, output="sos")
    return sosfiltfilt(sos, data, axis=-1)


def notch_filter(data: np.ndarray, sfreq: float,
                 freqs: tuple[float, ...] = (50.0, 60.0),
                 quality: float = 30.0) -> np.ndarray:
    """
    Apply IIR notch filters at the given frequencies (typically 50 & 60 Hz).
    quality factor Q = f0 / bandwidth — higher Q ⟹ narrower notch.
    """
    out = data.copy()
    for f0 in freqs:
        if f0 < sfreq / 2:          # only if below Nyquist
            b, a = iirnotch(f0, quality, fs=sfreq)
            out = filtfilt(b, a, out, axis=-1)
    return out


def preprocess_raw(data: np.ndarray, sfreq: float) -> np.ndarray:
    """Run the full preprocessing chain on a raw array (channels × samples)."""
    data = bandpass_filter(data, sfreq)
    data = notch_filter(data, sfreq)
    return data


# ── Windowing ─────────────────────────────────────────────────────────────────

def extract_windows(data: np.ndarray, sfreq: float,
                    label: int,
                    window_sec: float = WINDOW_SEC,
                    overlap_frac: float = OVERLAP_FRAC
                    ) -> tuple[list[np.ndarray], list[int]]:
    """
    Slice a preprocessed array into overlapping windows.

    Returns
    -------
    windows : list of (n_channels, n_samples_per_window) arrays
    labels  : matching list of integer labels
    """
    n_samples    = data.shape[1]
    win_len      = int(window_sec * sfreq)
    step         = int(win_len * (1 - overlap_frac))
    windows, labels = [], []

    for start in range(0, n_samples - win_len + 1, step):
        windows.append(data[:, start : start + win_len].astype(np.float32))
        labels.append(label)

    return windows, labels


# ── Top-level subject pipeline ─────────────────────────────────────────────────

def load_subject_windows(subject_id: int
                         ) -> tuple[list[np.ndarray], list[int], float]:
    """
    Full pipeline for one subject:
      1. Load eyes-open and eyes-closed runs
      2. Preprocess each
      3. Segment into 2-s windows with labels
      4. Return (windows, labels, sfreq)
    """
    all_windows, all_labels = [], []

    for runs, label_name in [
        (EYES_OPEN_RUNS,   "eyes_open"),
        (EYES_CLOSED_RUNS, "eyes_closed"),
    ]:
        label = LABEL_MAP[label_name]
        log.info("  Subject %03d — loading '%s' …", subject_id, label_name)
        raw   = load_raw(subject_id, runs)
        sfreq = raw.info["sfreq"]
        data  = raw.get_data()          # (n_channels, n_samples)
        data  = preprocess_raw(data, sfreq)
        wins, lbls = extract_windows(data, sfreq, label)
        all_windows.extend(wins)
        all_labels.extend(lbls)
        log.info("    → %d windows (label=%d)", len(wins), label)

    return all_windows, all_labels, sfreq


def load_dataset(subject_ids: list[int]
                 ) -> tuple[list[np.ndarray], list[int], float]:
    """Load and window multiple subjects; return combined (windows, labels, sfreq)."""
    download_subjects(subject_ids)
    all_windows, all_labels, sfreq = [], [], None
    for sid in subject_ids:
        wins, lbls, sf = load_subject_windows(sid)
        all_windows.extend(wins)
        all_labels.extend(lbls)
        sfreq = sf
    log.info("Dataset: %d total windows, %d subjects", len(all_windows), len(subject_ids))
    return all_windows, all_labels, sfreq
