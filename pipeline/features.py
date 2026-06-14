"""
pipeline/features.py — Feature extraction from preprocessed EEG windows.

For each 2-second window we compute:
  • Power Spectral Density (Welch method) per channel
  • Band power for delta / theta / alpha / beta / gamma — averaged across channels
  • Beta/Alpha ratio   → proxy for alertness / focused attention
  • Alpha power        → proxy for relaxation (prominent when eyes are closed)
  • Theta/Alpha ratio  → proxy for drowsiness

Why these bands matter:
  delta  (0.5–4 Hz)  — slow-wave sleep, deep unconscious processes
  theta  (4–8 Hz)    — drowsiness, light meditation, memory encoding
  alpha  (8–13 Hz)   — idle / relaxed wakefulness; strongest with eyes closed
  beta   (13–30 Hz)  — active cognition, alertness, stress; prominent eyes-open
  gamma  (30–45 Hz)  — high-level binding, working memory, perceptual awareness
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

from utils import BANDS, get_logger

log = get_logger(__name__)


# ── PSD helpers ────────────────────────────────────────────────────────────────

def compute_psd(window: np.ndarray, sfreq: float,
                nperseg: int | None = None
                ) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Welch PSD for a single window.

    Parameters
    ----------
    window  : (n_channels, n_samples)
    sfreq   : sampling frequency in Hz
    nperseg : Welch segment length; defaults to min(256, n_samples)

    Returns
    -------
    freqs : 1-D frequency array
    psd   : (n_channels, n_freqs) power array  [V²/Hz]
    """
    n_samples = window.shape[1]
    if nperseg is None:
        nperseg = min(256, n_samples)

    freqs, psd = welch(window, fs=sfreq, nperseg=nperseg, axis=-1)
    return freqs, psd   # psd: (n_channels, n_freqs)


def band_power(freqs: np.ndarray, psd: np.ndarray,
               low: float, high: float) -> np.ndarray:
    """
    Integrate PSD within [low, high] Hz using the trapezoidal rule.

    Returns
    -------
    power : (n_channels,) mean power in the band
    """
    idx = np.logical_and(freqs >= low, freqs <= high)
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return trap(psd[:, idx], freqs[idx], axis=-1)  # (n_channels,)


# ── Per-window feature vector ──────────────────────────────────────────────────

def extract_features(window: np.ndarray, sfreq: float) -> np.ndarray:
    """
    Compute a 1-D feature vector from one (n_channels, n_samples) window.

    Feature layout (per band: mean + std across channels, then ratio features):
      [delta_mean, delta_std,
       theta_mean, theta_std,
       alpha_mean, alpha_std,
       beta_mean,  beta_std,
       gamma_mean, gamma_std,
       beta_alpha_ratio,
       theta_alpha_ratio,
       alpha_mean_global]          ← 13 features total
    """
    freqs, psd = compute_psd(window, sfreq)

    feature_parts = []
    band_powers: dict[str, np.ndarray] = {}

    for band_name, (low, high) in BANDS.items():
        bp = band_power(freqs, psd, low, high)   # (n_channels,)
        band_powers[band_name] = bp
        feature_parts.append(bp.mean())           # mean across channels
        feature_parts.append(bp.std())            # std across channels

    # Ratio features
    alpha_mean = band_powers["alpha"].mean()
    beta_mean  = band_powers["beta"].mean()
    theta_mean = band_powers["theta"].mean()

    eps = 1e-10   # prevent division by zero
    feature_parts.append(beta_mean  / (alpha_mean + eps))   # focus indicator
    feature_parts.append(theta_mean / (alpha_mean + eps))   # drowsiness indicator
    feature_parts.append(alpha_mean)                        # raw relaxation indicator

    return np.array(feature_parts, dtype=np.float32)


# ── Batch extraction ───────────────────────────────────────────────────────────

def extract_feature_matrix(windows: list[np.ndarray],
                            sfreq: float,
                            verbose: bool = True
                            ) -> np.ndarray:
    """
    Extract features from a list of windows.

    Returns
    -------
    X : (n_windows, n_features) float32 array
    """
    X = np.stack([extract_features(w, sfreq) for w in windows])
    if verbose:
        log.info("Feature matrix: %s  (%.1f MB)",
                 X.shape, X.nbytes / 1e6)
    return X


def feature_names() -> list[str]:
    """Return the ordered list of feature names matching extract_features()."""
    names = []
    for band in BANDS:
        names += [f"{band}_mean", f"{band}_std"]
    names += ["beta_alpha_ratio", "theta_alpha_ratio", "alpha_global"]
    return names
