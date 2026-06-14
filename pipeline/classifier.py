"""
pipeline/classifier.py — Train, evaluate, and persist the mental-state classifier.

We support two estimators:
  • RandomForestClassifier  — robust, little tuning needed, feature importances
  • SVC (RBF kernel)        — often sharper boundary, slightly slower to train

The chosen model is saved to models/classifier.pkl via joblib.
"""

from __future__ import annotations

import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay,
    classification_report
)

from utils import MODEL_PATH, LABEL_NAMES, get_logger
from pipeline.features import feature_names

log = get_logger(__name__)


# ── Build model pipeline ───────────────────────────────────────────────────────

def build_model(kind: str = "rf") -> Pipeline:
    """
    Return a sklearn Pipeline with StandardScaler + chosen estimator.

    kind : "rf"  → RandomForestClassifier
           "svm" → SVC with probability estimates
    """
    if kind == "rf":
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42,
        )
    elif kind == "svm":
        clf = SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            probability=True,
            random_state=42,
        )
    else:
        raise ValueError(f"Unknown model kind '{kind}'. Choose 'rf' or 'svm'.")

    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    clf),
    ])


# ── Cross-validation ───────────────────────────────────────────────────────────

def cross_validate_model(X: np.ndarray, y: np.ndarray,
                          kind: str = "rf",
                          n_splits: int = 5) -> dict:
    """
    Stratified k-fold cross-validation.
    Returns a dict with mean/std accuracy, fit_time, score_time.
    """
    model = build_model(kind)
    cv    = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    res   = cross_validate(model, X, y, cv=cv,
                           scoring="accuracy",
                           return_train_score=True,
                           n_jobs=-1)
    mean_test = res["test_score"].mean()
    std_test  = res["test_score"].std()
    log.info("CV (%d-fold) accuracy: %.3f ± %.3f", n_splits, mean_test, std_test)
    return res


# ── Train & evaluate ───────────────────────────────────────────────────────────

def train_and_evaluate(X: np.ndarray, y: np.ndarray,
                        kind: str = "rf",
                        test_split: float = 0.2,
                        save: bool = True) -> Pipeline:
    """
    Train on (1-test_split) of the data, evaluate on the held-out portion,
    print classification report + confusion matrix, and save model if requested.

    Returns the fully trained Pipeline.
    """
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_split, stratify=y, random_state=42
    )
    log.info("Train: %d  Test: %d", len(y_train), len(y_test))

    model = build_model(kind)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print("\n" + "="*60)
    print(f"  Classifier : {kind.upper()}")
    print(f"  Test accuracy : {acc:.3f}  ({int(acc*len(y_test))}/{len(y_test)})")
    print("="*60)
    print(classification_report(y_test, y_pred,
                                 target_names=[LABEL_NAMES[0], LABEL_NAMES[1]]))

    # Confusion matrix plot
    cm  = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm,
                                  display_labels=[LABEL_NAMES[0], LABEL_NAMES[1]])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, colorbar=False)
    ax.set_title(f"Confusion Matrix — {kind.upper()}")
    plt.tight_layout()
    plt.savefig(MODEL_PATH.parent / "confusion_matrix.png", dpi=150)
    plt.show(block=False)
    plt.pause(0.5)

    # Feature importances (RF only)
    if kind == "rf":
        clf    = model.named_steps["clf"]
        imp    = clf.feature_importances_
        fnames = feature_names()
        pairs  = sorted(zip(fnames, imp), key=lambda x: x[1], reverse=True)
        print("\nTop-5 feature importances:")
        for name, score in pairs[:5]:
            print(f"  {name:<25s}  {score:.4f}")

    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        log.info("Model saved → %s", MODEL_PATH)

    return model


# ── Load saved model ───────────────────────────────────────────────────────────

def load_model() -> Pipeline:
    """Load the previously trained and saved classifier."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No saved model found at {MODEL_PATH}. Run training first."
        )
    model = joblib.load(MODEL_PATH)
    log.info("Model loaded ← %s", MODEL_PATH)
    return model


# ── Single-window inference ────────────────────────────────────────────────────

def predict_window(model: Pipeline,
                   feature_vec: np.ndarray
                   ) -> tuple[int, float]:
    """
    Predict the mental state for a single feature vector.

    Returns
    -------
    label      : integer label (0 = relaxed, 1 = alert)
    confidence : probability of the predicted class  [0–1]
    """
    fv   = feature_vec.reshape(1, -1)
    pred = int(model.predict(fv)[0])
    prob = model.predict_proba(fv)[0]
    conf = float(prob[pred])
    return pred, conf
