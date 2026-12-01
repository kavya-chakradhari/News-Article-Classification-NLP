"""Training script that builds and serializes the NLP classification models."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from backend.ml.preprocess import TextPreprocessor, ensure_nltk_data, preprocess_text

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_PATH = ROOT_DIR / "News-Article-Classification-NLP" / "data_news.csv"
ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "news_classifier.joblib"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"


def train_and_save(data_path: Path = DATA_PATH, output_path: Path = MODEL_PATH) -> Dict[str, Any]:
    """Train TF-IDF + classifiers on the news dataset and persist the bundle."""
    ensure_nltk_data()

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["keywords"]).copy()
    df["combined_text"] = (
        df["headline"].fillna("").astype(str) + " " + df["short_description"].fillna("").astype(str)
    )

    X_raw = df["combined_text"]
    y = df["category"].astype(str)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Preprocessing {len(X_train_raw)} training and {len(X_test_raw)} test articles...")
    t0 = time.perf_counter()
    X_train_clean = [preprocess_text(text) for text in X_train_raw]
    X_test_clean = [preprocess_text(text) for text in X_test_raw]
    print(f"Preprocessing completed in {time.perf_counter() - t0:.2f}s.")

    vectorizer = TfidfVectorizer(max_features=10000)
    X_train_tfidf = vectorizer.fit_transform(X_train_clean)
    X_test_tfidf = vectorizer.transform(X_test_clean)

    candidates = {
        "linear_svm": {
            "label": "Linear SVM (Calibrated)",
            "estimator": CalibratedClassifierCV(
                LinearSVC(C=1.0, random_state=42), cv=3, method="sigmoid"
            ),
        },
        "logistic_regression": {
            "label": "Logistic Regression",
            "estimator": LogisticRegression(max_iter=700, random_state=42),
        },
        "naive_bayes": {
            "label": "Multinomial Naive Bayes",
            "estimator": MultinomialNB(),
        },
    }

    trained_models: Dict[str, Any] = {}
    metrics_summary: Dict[str, Any] = {}

    for key, spec in candidates.items():
        print(f"Training {spec['label']}...")
        start = time.perf_counter()
        clf = spec["estimator"]
        clf.fit(X_train_tfidf, y_train)
        preds = clf.predict(X_test_tfidf)
        acc = float(accuracy_score(y_test, preds))
        report = classification_report(y_test, preds, output_dict=True)
        elapsed = time.perf_counter() - start
        print(f"  -> Accuracy: {acc * 100:.2f}% ({elapsed:.2f}s)")

        trained_models[key] = {
            "label": spec["label"],
            "estimator": clf,
            "accuracy": acc,
        }
        metrics_summary[key] = {
            "label": spec["label"],
            "accuracy": round(acc, 4),
            "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
            "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
            "train_time_seconds": round(elapsed, 2),
        }

    best_model_key = max(trained_models, key=lambda k: trained_models[k]["accuracy"])
    categories = sorted(y.unique().tolist())

    bundle = {
        "preprocessor": TextPreprocessor(),
        "vectorizer": vectorizer,
        "models": trained_models,
        "default_model": best_model_key,
        "categories": categories,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train_raw)),
        "test_rows": int(len(X_test_raw)),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)

    metrics_payload = {
        "default_model": best_model_key,
        "categories": categories,
        "dataset_rows": bundle["dataset_rows"],
        "train_rows": bundle["train_rows"],
        "test_rows": bundle["test_rows"],
        "trained_at": bundle["trained_at"],
        "models": metrics_summary,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"Saved model bundle to {output_path} (default={best_model_key}).")
    return metrics_payload


if __name__ == "__main__":
    train_and_save()
