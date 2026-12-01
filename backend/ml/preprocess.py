"""Text preprocessing utilities aligned with the training notebook."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.base import BaseEstimator, TransformerMixin

NLTK_DATA_DIR = Path(__file__).resolve().parent.parent / "nltk_data"
REQUIRED_NLTK_CORPORA = ("stopwords", "wordnet", "omw-1.4")


def _configure_nltk_path() -> None:
    """Ensure local project nltk_data directory is searched first."""
    os.makedirs(NLTK_DATA_DIR, exist_ok=True)
    nltk_dir_str = str(NLTK_DATA_DIR)
    if nltk_dir_str not in nltk.data.path:
        nltk.data.path.insert(0, nltk_dir_str)


def ensure_nltk_data() -> None:
    """Download required NLTK corpora into the local nltk_data directory if missing."""
    _configure_nltk_path()
    checks = {
        "stopwords": ("corpora/stopwords", "corpora/stopwords.zip"),
        "wordnet": ("corpora/wordnet", "corpora/wordnet.zip"),
        "omw-1.4": ("corpora/omw-1.4", "corpora/omw-1.4.zip"),
    }
    for package, candidates in checks.items():
        found = False
        for resource_path in candidates:
            try:
                nltk.data.find(resource_path)
                found = True
                break
            except LookupError:
                continue
        if not found:
            nltk.download(package, download_dir=str(NLTK_DATA_DIR), quiet=True)


@lru_cache(maxsize=1)
def _get_stop_words() -> frozenset[str]:
    _configure_nltk_path()
    try:
        return frozenset(stopwords.words("english"))
    except LookupError:
        ensure_nltk_data()
        return frozenset(stopwords.words("english"))


@lru_cache(maxsize=1)
def _get_lemmatizer() -> WordNetLemmatizer:
    _configure_nltk_path()
    lemmatizer = WordNetLemmatizer()
    # Warm up wordnet corpus once so lookup errors surface immediately.
    try:
        lemmatizer.lemmatize("articles")
    except LookupError:
        ensure_nltk_data()
        lemmatizer.lemmatize("articles")
    return lemmatizer


def preprocess_text(text: str) -> str:
    """Clean, stopword-filter, and lemmatize raw article text."""
    if not text:
        return ""
    stop_words = _get_stop_words()
    lemmatizer = _get_lemmatizer()

    normalized = str(text).lower()
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    tokens = normalized.split()
    filtered = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(filtered)


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer applying notebook-equivalent NLP preprocessing."""

    def fit(self, X: Iterable[str], y=None):
        return self

    def transform(self, X: Iterable[str]) -> List[str]:
        return [preprocess_text(item) for item in X]
