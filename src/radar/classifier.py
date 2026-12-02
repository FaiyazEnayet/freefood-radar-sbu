"""Free-food text classifier.

Pipeline: TF-IDF (word 1-2 grams) -> LogisticRegression -> Platt
scaling (CalibratedClassifierCV, sigmoid). The scaling step fits
probabilities on the labeled-text training split, so the classifier
is a calibrated algorithm in that narrow sense: on held-out labeled
text the predicted probabilities track the observed rate (see the
calibration curve in docs/EVIDENCE.md). That does not establish
calibration on live feed text. Live-feed calibration is unmeasured:
no live food outcomes have been recorded yet, so a score of 0.8 is a
model estimate, not a measured four-in-five rate.

Trained on data/labeled.csv (hand-labeled SBU-style event blurbs).

The probabilities are one candidate signal. Digest scoring combines
them with the deterministic text evidence in radar.features
(analyze_evidence); the classifier output alone is never treated as
proof that food is complimentary.
"""

from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")
MODEL_DIR = os.path.join(HERE, "..", "..", "models")


def load_labeled(path: str | None = None) -> pd.DataFrame:
    path = path or os.path.join(DATA, "labeled.csv")
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    return df


def build_pipeline() -> CalibratedClassifierCV:
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
        stop_words="english",
    )
    base = LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced")
    # Wrap vectorizer+model manually: calibrate on top of the full pipeline.
    from sklearn.pipeline import Pipeline

    pipe = Pipeline([("tfidf", vectorizer), ("lr", base)])
    calibrated = CalibratedClassifierCV(pipe, method="sigmoid", cv=3)
    return calibrated


def train(path: str | None = None, test_size: float = 0.25, seed: int = 7) -> dict:
    """Train on labeled data; return metrics + the fitted model."""
    df = load_labeled(path)
    X = df["text"].tolist()
    y = df["label"].tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    model = build_pipeline()
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    # Cross-validated probabilities on the full set for the calibration curve.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_proba = cross_val_predict(build_pipeline(), X, y, cv=cv, method="predict_proba")[:, 1]

    metrics = {
        "n_total": len(df),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "confusion": confusion_matrix(y_test, pred).tolist(),
        "seed": seed,
    }
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODEL_DIR, "classifier.joblib"))
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    # Save calibration inputs for the dashboard.
    np.savez(
        os.path.join(MODEL_DIR, "calibration.npz"),
        y_true=np.array(y),
        y_prob=cv_proba,
    )
    return {"metrics": metrics, "model": model}


def load_model(path: str | None = None, expected_sha256: str | None = None):
    """Load a fitted classifier artifact.

    Pass the artifact hash from the provenance manifest when loading a
    model fitted elsewhere: the file hash is checked before anything
    is unpickled, so a mismatched or tampered artifact is rejected
    instead of loaded. A bare joblib load of an untrusted artifact is
    unsafe by construction, so never load one without its recorded hash.
    """
    import hashlib
    path = path or os.path.join(MODEL_DIR, "classifier.joblib")
    if expected_sha256 is not None:
        actual = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if actual != expected_sha256:
            raise ValueError(
                "Refusing to load model artifact: SHA-256 does not match "
                "the recorded hash")
    return joblib.load(path)


def predict_proba(model, texts: list[str]) -> np.ndarray:
    return model.predict_proba(texts)[:, 1]
