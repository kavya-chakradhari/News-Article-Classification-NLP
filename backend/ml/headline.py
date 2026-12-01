"""Extractive headline generation from article context using TF-IDF salience."""

from __future__ import annotations

import re
from typing import Any, Dict, List

import numpy as np

from backend.ml.preprocess import preprocess_text

_SMALL_WORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "but",
    "by",
    "for",
    "from",
    "in",
    "into",
    "nor",
    "of",
    "on",
    "or",
    "over",
    "per",
    "the",
    "to",
    "up",
    "via",
    "vs",
    "with",
}

_DANGLING_END_WORDS = _SMALL_WORDS | {
    "about",
    "after",
    "before",
    "between",
    "during",
    "through",
    "under",
    "while",
    "where",
    "which",
    "that",
    "who",
    "whose",
}

_BOILERPLATE_PATTERNS = (
    "download the",
    "get breaking news",
    "sponsored",
    "current time",
    "duration",
    "stay updated",
    "subscribe now",
    "sign up",
    "click here",
    "all rights reserved",
    "trending city news",
    "your future starts here",
    "turn miles into journeys",
    "sign in share",
)

_EXACT_NAV_LINES = {"sign in", "share", "more", "advertisement", "read more"}

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\s*[;—–]\s*|\s*,\s+(?:forcing|leaving|meaning|which|while|making|allowing|resulting|including|where|after|before)\b)",
    flags=re.IGNORECASE,
)


def _is_boilerplate(line: str) -> bool:
    lower = line.strip().lower()
    if not lower:
        return True
    if lower in _EXACT_NAV_LINES:
        return True
    if any(pattern in lower for pattern in _BOILERPLATE_PATTERNS):
        return True
    if re.fullmatch(r"[\d:/.\-\s·|]+", lower):
        return True
    return False


def _split_candidate_sentences(raw_text: str) -> List[str]:
    """Extract clean candidate sentences without breaking on decimals or initials."""
    lines = [line.strip() for line in raw_text.splitlines() if not _is_boilerplate(line)]
    cleaned_body = " ".join(lines)
    if not cleaned_body:
        cleaned_body = raw_text.strip()

    raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“‘(])", cleaned_body)
    sentences: List[str] = []
    for sent in raw_sentences:
        sent = re.sub(r"\s+", " ", sent).strip(" \t\r\n\"'“”")
        if len(sent.split()) >= 5:
            sentences.append(sent)

    if not sentences:
        for sent in raw_sentences:
            sent = re.sub(r"\s+", " ", sent).strip(" \t\r\n\"'“”")
            if sent:
                sentences.append(sent)

    if not sentences and cleaned_body:
        sentences.append(re.sub(r"\s+", " ", cleaned_body).strip())
    return sentences


def _condense_to_headline_clause(sentence: str, max_words: int = 24) -> str:
    """Trim trailing explanatory clauses while keeping grammatically complete phrases."""
    cleaned = sentence.rstrip(".!?").strip()
    parts = _CLAUSE_SPLIT_RE.split(cleaned, maxsplit=1)
    candidate = parts[0].strip(" ,;:-") if parts and len(parts[0].split()) >= 6 else cleaned

    # Trim trailing weekday / time phrase if the candidate is still long (e.g. "... on Tuesday")
    if len(candidate.split()) > 16:
        trimmed_day = re.sub(
            r"\s+on\s+(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b.*$",
            "",
            candidate,
            flags=re.IGNORECASE,
        ).strip()
        if len(trimmed_day.split()) >= 8:
            candidate = trimmed_day

    words = candidate.split()
    if len(words) > max_words:
        comma_match = re.match(r"^([^,]{25,130}),\s+", candidate)
        if comma_match and 6 <= len(comma_match.group(1).split()) <= max_words:
            words = comma_match.group(1).strip().split()
        else:
            words = words[:max_words]

    # Never leave a dangling preposition, article, or conjunction at the end.
    while len(words) > 4 and words[-1].lower().strip(",;:-") in _DANGLING_END_WORDS:
        words.pop()

    return " ".join(words).rstrip(",;:-")


def _format_headline_case(text: str) -> str:
    """Apply clean AP-style title case while preserving uppercase acronyms and scores."""
    words = text.split()
    if not words:
        return ""

    formatted: List[str] = []
    last_idx = len(words) - 1
    for idx, word in enumerate(words):
        bare = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", word)
        if bare.isupper() and len(bare) >= 2:
            formatted.append(word)
            continue
        if any(ch.isdigit() for ch in word):
            formatted.append(word)
            continue

        lower_word = word.lower()
        if 0 < idx < last_idx and lower_word in _SMALL_WORDS:
            formatted.append(lower_word)
        else:
            subparts = word.split("-")
            cased_parts = [
                part[:1].upper() + part[1:].lower() if part else part
                for part in subparts
            ]
            formatted.append("-".join(cased_parts))

    return " ".join(formatted)


def generate_headline(
    raw_text: str,
    vectorizer: Any,
    top_keywords: List[Dict[str, Any]],
) -> str:
    """Select the most salient news sentence/clause and format it as a headline."""
    sentences = _split_candidate_sentences(raw_text)
    if not sentences:
        return "News Article Summary"

    top_term_weights = {kw["term"]: float(kw["weight"]) for kw in top_keywords}
    cleaned_sentences = [preprocess_text(s) for s in sentences]
    sent_matrix = vectorizer.transform(cleaned_sentences)
    feature_names = vectorizer.get_feature_names_out()

    best_idx = 0
    best_score = -1.0

    for idx, sent in enumerate(sentences):
        row = sent_matrix[idx].toarray()[0]
        nonzero = sent_matrix[idx].nonzero()[1]
        word_count = len(sent.split())

        if len(nonzero) == 0:
            tfidf_score = 0.0
            keyword_overlap = 0.0
        else:
            tfidf_vals = row[nonzero]
            tfidf_score = float(np.sum(tfidf_vals)) / (np.sqrt(max(word_count, 1)))
            keyword_overlap = sum(
                top_term_weights.get(str(feature_names[col]), 0.0)
                for col in nonzero
            )

        lead_bonus = 1.0 / (1.0 + 0.35 * idx)
        length_factor = 1.0 if 7 <= word_count <= 38 else 0.72

        total_score = ((tfidf_score * 0.65) + (keyword_overlap * 1.35) + 0.25) * lead_bonus * length_factor
        if total_score > best_score:
            best_score = total_score
            best_idx = idx

    condensed = _condense_to_headline_clause(sentences[best_idx])
    return _format_headline_case(condensed)
