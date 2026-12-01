"""Inference wrapper around the serialized news classification bundle."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

from backend.ml.headline import generate_headline
from backend.ml.preprocess import ensure_nltk_data, preprocess_text

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "news_classifier.joblib"
CONFIDENCE_THRESHOLD = 0.80


class NewsClassifierService:
    """Loads the trained vectorizer + models and serves category & headline predictions."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = model_path
        self._bundle: Optional[Dict[str, Any]] = None

    def load(self) -> None:
        ensure_nltk_data()
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {self.model_path}. Run 'python -m backend.ml.train' first."
            )
        self._bundle = joblib.load(self.model_path)
        # Warm up NLTK stopwords and WordNet lemmatizer at startup so first request is instant.
        preprocess_text("warmup news article")

    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    def get_metadata(self) -> Dict[str, Any]:
        bundle = self._require_bundle()
        return {
            "default_model": bundle["default_model"],
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "categories": bundle["categories"],
            "dataset_rows": bundle.get("dataset_rows"),
            "trained_at": bundle.get("trained_at"),
            "models": [
                {
                    "id": key,
                    "label": info["label"],
                    "accuracy": round(float(info["accuracy"]), 4),
                }
                for key, info in bundle["models"].items()
            ],
        }

    def predict(
        self,
        text: str,
        model_id: Optional[str] = None,
        top_k_keywords: int = 8,
    ) -> Dict[str, Any]:
        bundle = self._require_bundle()
        if model_id is not None and model_id not in bundle["models"]:
            available = ", ".join(bundle["models"].keys())
            raise ValueError(f"Unknown model '{model_id}'. Available models: {available}")

        cleaned_text = preprocess_text(text)
        if not cleaned_text.strip():
            raise ValueError(
                "No meaningful English tokens remained after preprocessing. Please provide more descriptive text."
            )

        vectorizer = bundle["vectorizer"]
        features = vectorizer.transform([cleaned_text])

        # Always run the input through all models in the pipeline for transparent comparison.
        evaluations: List[Dict[str, Any]] = []
        for key, model_info in bundle["models"].items():
            estimator = model_info["estimator"]
            probabilities = estimator.predict_proba(features)[0]
            classes = list(estimator.classes_)

            ranked_indices = np.argsort(probabilities)[::-1]
            predicted_idx = int(ranked_indices[0])
            confidence = float(probabilities[predicted_idx])

            evaluations.append(
                {
                    "model_id": key,
                    "model_label": model_info["label"],
                    "model_accuracy": float(model_info.get("accuracy", 0.0)),
                    "estimator": estimator,
                    "classes": classes,
                    "probabilities": probabilities,
                    "ranked_indices": ranked_indices,
                    "predicted_idx": predicted_idx,
                    "predicted_category": str(classes[predicted_idx]),
                    "confidence": confidence,
                }
            )

        if model_id is not None:
            best = next(ev for ev in evaluations if ev["model_id"] == model_id)
        else:
            # Choose the model with highest prediction confidence on this input (benchmark accuracy breaks ties).
            best = max(evaluations, key=lambda ev: (ev["confidence"], ev["model_accuracy"]))

        ranked_evaluations = sorted(
            evaluations,
            key=lambda ev: (ev["model_id"] == best["model_id"], ev["confidence"], ev["model_accuracy"]),
            reverse=True,
        )

        model_evaluations = [
            {
                "model_id": ev["model_id"],
                "model_label": ev["model_label"],
                "benchmark_accuracy": round(ev["model_accuracy"], 4),
                "predicted_category": ev["predicted_category"],
                "confidence": round(ev["confidence"], 4),
                "selected": ev["model_id"] == best["model_id"],
            }
            for ev in ranked_evaluations
        ]

        agree_count = sum(
            1 for ev in evaluations if ev["predicted_category"] == best["predicted_category"]
        )
        runner_up_text = ", ".join(
            f"{ev['model_label']} ({ev['confidence'] * 100:.1f}% on {ev['predicted_category']}, "
            f"{ev['model_accuracy'] * 100:.2f}% test acc)"
            for ev in ranked_evaluations
            if ev["model_id"] != best["model_id"]
        )
        selection_reason = (
            f"All {len(evaluations)} trained classifiers evaluated the same 10,000-feature TF-IDF vector. "
            f"{best['model_label']} (test accuracy {best['model_accuracy'] * 100:.2f}%) was selected because it "
            f"achieved the highest prediction confidence on your input ({best['confidence'] * 100:.1f}% for "
            f"{best['predicted_category']}), outperforming {runner_up_text}. "
            f"Consensus: {agree_count} of {len(evaluations)} models agreed on {best['predicted_category']} "
            f"(benchmark test accuracy acts as the tie-breaker)."
        )

        best_confidence = round(best["confidence"], 4)
        low_confidence = best["confidence"] < CONFIDENCE_THRESHOLD
        confidence_message = (
            f"Confidence is {best['confidence'] * 100:.1f}%, which is below the "
            f"{int(CONFIDENCE_THRESHOLD * 100)}% accuracy threshold. Please provide more descriptive "
            f"news context (fuller story details, key entities, or topic-specific facts) for a more reliable prediction."
            if low_confidence
            else None
        )

        scores = [
            {
                "category": str(best["classes"][idx]),
                "confidence": round(float(best["probabilities"][idx]), 4),
            }
            for idx in best["ranked_indices"]
        ]

        top_keywords = self._extract_top_keywords(
            vectorizer=vectorizer,
            estimator=best["estimator"],
            features=features,
            class_index=best["predicted_idx"],
            limit=top_k_keywords,
        )
        predicted_headline = generate_headline(
            raw_text=text,
            vectorizer=vectorizer,
            top_keywords=top_keywords,
        )

        return {
            "predicted_category": best["predicted_category"],
            "predicted_headline": predicted_headline,
            "confidence": best_confidence,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "low_confidence": low_confidence,
            "confidence_message": confidence_message,
            "model_used": best["model_id"],
            "model_label": best["model_label"],
            "model_evaluations": model_evaluations,
            "selection_reason": selection_reason,
            "scores": scores,
            "top_keywords": top_keywords,
            "token_count": len(cleaned_text.split()),
        }

    def _require_bundle(self) -> Dict[str, Any]:
        if self._bundle is None:
            raise RuntimeError("Classifier model is not loaded yet.")
        return self._bundle

    @staticmethod
    def _extract_top_keywords(
        vectorizer: Any,
        estimator: Any,
        features: Any,
        class_index: int,
        limit: int,
    ) -> List[Dict[str, Any]]:
        nonzero_cols = features.nonzero()[1]
        if len(nonzero_cols) == 0:
            return []

        feature_names = vectorizer.get_feature_names_out()
        tfidf_values = features.toarray()[0]
        weights = NewsClassifierService._get_class_weights(estimator, class_index)

        scored_terms = []
        for col in nonzero_cols:
            tfidf_val = float(tfidf_values[col])
            if weights is not None:
                score = tfidf_val * float(weights[col])
            else:
                score = tfidf_val
            scored_terms.append((str(feature_names[col]), score, tfidf_val))

        positive_terms = [item for item in scored_terms if item[1] > 0]
        pool = positive_terms if positive_terms else scored_terms
        pool.sort(key=lambda item: item[1], reverse=True)

        return [
            {
                "term": term,
                "weight": round(tfidf_val, 4),
            }
            for term, _, tfidf_val in pool[:limit]
        ]

    @staticmethod
    def _get_class_weights(estimator: Any, class_index: int) -> Optional[np.ndarray]:
        if hasattr(estimator, "coef_"):
            coef = estimator.coef_
            if coef.ndim == 2 and class_index < coef.shape[0]:
                return coef[class_index]
        if hasattr(estimator, "calibrated_classifiers_"):
            coefs = []
            for cal_clf in estimator.calibrated_classifiers_:
                inner = getattr(cal_clf, "estimator", None) or getattr(cal_clf, "base_estimator", None)
                if inner is not None and hasattr(inner, "coef_"):
                    coefs.append(inner.coef_[class_index])
            if coefs:
                return np.mean(coefs, axis=0)
        return None
