# EEG Mental State Classifier — Phase 1

A modular Python pipeline for training and deploying a real-time EEG mental state classifier (eyes-open/eyes-closed → alert/relaxed).

## Features

✓ **Data loading**: PhysioNet EEG Motor Movement/Imagery Dataset via `mne.datasets.eegbci`  
✓ **Preprocessing**: Bandpass (0.5–45 Hz) + notch (50/60 Hz) filtering, 2-second windowing  
✓ **Feature extraction**: Power spectral density → 5 frequency bands (delta/theta/alpha/beta/gamma) + ratios  
✓ **Classification**: RandomForest or SVM with stratified k-fold cross-validation  
✓ **Simulated real-time inference**: Window-by-window prediction on held-out data  
✓ **Neurofeedback visual**: Matplotlib circle (color/size encode state + confidence)  
✓ **Dashboard**: SQLite logging + analytics (state distribution, confidence, timeline)  

## Quick Start

### Install
```bash
pip install -r requirements.txt
```

### Run Full Pipeline
```bash
python main.py                          # download, train, replay, dashboard
python main.py --subjects 1 2 3 4 5     # more subjects = better model
python main.py --model svm              # use SVM instead of RandomForest
python main.py --stage train            # training only
python main.py --stage replay           # replay only
python main.py --stage dashboard        # show analytics
python main.py --realtime               # pace replay to 2 s/window
python main.py --no-gui                 # skip live circle visual
```

## Project Structure

```
eeg-mental-state/
├── main.py                  ← CLI orchestrator
├── utils.py                 ← paths, bands, logger, DB helpers
├── pipeline/
│   ├── preprocess.py        ← MNE download, filter, window
│   ├── features.py          ← Welch PSD → band powers
│   └── classifier.py        ← RF/SVM train, CV, save model
├── neurofeedback.py         ← simulated streaming + visual
├── dashboard.py             ← session analytics plots
└── requirements.txt
```

## Results (3 subjects)

| Metric | Value |
|--------|-------|
| 5-fold CV accuracy | 90.6 ± 1.6% |
| Hold-out test accuracy | 94.4% |
| Replay stream accuracy | 100% |
| **Top feature** | `alpha_std` (0.176) |

**Why alpha matters**: Alpha power (8–13 Hz) is the dominant marker of relaxation; it surges when eyes close.

## EEG Frequency Bands

| Band | Range | Reflects |
|------|-------|----------|
| **Delta** | 0.5–4 Hz | Deep sleep, unconscious processes |
| **Theta** | 4–8 Hz | Drowsiness, light meditation |
| **Alpha** | 8–13 Hz | **Relaxed wakefulness** (eyes-closed baseline) |
| **Beta** | 13–30 Hz | **Active cognition, alertness** (eyes-open baseline) |
| **Gamma** | 30–45 Hz | High-level cognition, perception |

## Pipeline Stages

### 1. Data Loading
- Download EDF files from PhysioNet (eegmmidb)
- Run 1 = eyes-open baseline (alert)
- Run 2 = eyes-closed baseline (relaxed)

### 2. Preprocessing
- Bandpass filter: 0.5–45 Hz (removes DC drift + high-freq noise)
- Notch filter: 50 & 60 Hz (power-line interference)
- Zero-phase filtering (no group delay)

### 3. Windowing
- 2-second windows (per subject's sampling rate)
- 50% overlap between consecutive windows
- Label per window based on source run

### 4. Feature Extraction
- Welch PSD (power spectral density)
- Band powers: delta, theta, alpha, beta, gamma (mean + std per band)
- Ratios: beta/alpha (focus), theta/alpha (drowsiness)
- Total: 13 features per window

### 5. Classifier Training
- Stratified k-fold CV (5 splits, 90% train / 10% test)
- RandomForest or SVM
- Cross-validated accuracy + confusion matrix
- Model saved as `models/classifier.pkl`

### 6. Simulated Real-Time Replay
- Load held-out 20% of a test subject's windows
- Predict window-by-window as if streaming
- Print: step, state, confidence (0–1)
- Live matplotlib circle: grows & changes color with state

### 7. Session Logging & Dashboard
- Log to SQLite (`sessions.db`) + CSV (`sessions.csv`)
- 4-panel matplotlib dashboard:
  - Global state distribution (pie)
  - Confidence per session (bar)
  - State % over time (stacked area)
  - Recent session timeline (scatter + step)

## Dependencies

- `numpy`, `scipy`, `pandas` — numerical/signal processing
- `scikit-learn` — ML pipeline, classifiers, cross-validation
- `mne` — EEG file I/O (MNE-Python)
- `matplotlib` — visualization
- `joblib` — model persistence

## Future Extensions

- **Real hardware**: Connect to an OpenBCI, Muse, or Neurosity headset
- **Adaptive filtering**: Online artifact removal
- **Multi-class**: Expand beyond alert/relaxed (add meditation, focus, drowsiness)
- **Feedback loop**: Train model on user's data + personalize thresholds
- **Web dashboard**: FastAPI + Streamlit for live monitoring
- **Edge deployment**: TensorFlow Lite on phone/embedded device

## License

MIT

## References

- PhysioNet EEG Motor Movement/Imagery Dataset (eegmmidb)  
  https://physionet.org/content/eegmmidb/1.0.0/
- MNE-Python: EEG/MEG analysis  
  https://mne.tools/stable/index.html
- EEG Frequency Bands  
  https://en.wikipedia.org/wiki/Electroencephalography#Frequency_bands
