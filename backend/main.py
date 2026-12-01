"""FastAPI server exposing the news article classification pipeline."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.extractors import (
    MAX_FILE_SIZE_BYTES,
    SUPPORTED_EXTENSIONS,
    ExtractedDocument,
    ExtractionError,
    extract_from_file,
    extract_from_text_fields,
)
from backend.ml.predictor import NewsClassifierService

classifier_service = NewsClassifierService()


@asynccontextmanager
async def lifespan(_: FastAPI):
    classifier_service.load()
    yield


app = FastAPI(
    title="News Article Classification API",
    description="Classify news text, DOCX documents, and PDFs into 10 news categories.",
    version="1.0.0",
    lifespan=lifespan,
)

DEFAULT_CORS_ORIGINS = (
    "https://news-article-classification-nlp.vercel.app,"
    "http://localhost:5173,"
    "http://127.0.0.1:5173,"
    "http://localhost:3000"
)
raw_origins = os.getenv("CORS_ORIGINS", DEFAULT_CORS_ORIGINS)
allowed_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextPredictRequest(BaseModel):
    headline: str = Field(default="", description="Optional article headline.")
    text: str = Field(default="", description="Article body or short description.")
    model_id: Optional[str] = Field(
        default=None,
        description="Optional model identifier (e.g., linear_svm, logistic_regression, naive_bayes).",
    )


class CategoryScore(BaseModel):
    category: str
    confidence: float


class KeywordWeight(BaseModel):
    term: str
    weight: float


class ModelEvaluation(BaseModel):
    model_id: str
    model_label: str
    benchmark_accuracy: float
    predicted_category: str
    confidence: float
    selected: bool


class DocumentSummary(BaseModel):
    source_type: str
    filename: Optional[str] = None
    char_count: int
    word_count: int
    page_count: Optional[int] = None
    preview: str


class PredictionResponse(BaseModel):
    predicted_category: str
    predicted_headline: str
    confidence: float
    confidence_threshold: float
    low_confidence: bool
    confidence_message: Optional[str] = None
    model_used: str
    model_label: str
    model_evaluations: List[ModelEvaluation]
    selection_reason: str
    scores: List[CategoryScore]
    top_keywords: List[KeywordWeight]
    token_count: int
    document: DocumentSummary


def _build_response(doc: ExtractedDocument, model_id: Optional[str]) -> Dict[str, Any]:
    try:
        prediction = classifier_service.predict(doc.text, model_id=model_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        **prediction,
        "document": {
            "source_type": doc.source_type,
            "filename": doc.filename,
            "char_count": doc.char_count,
            "word_count": doc.word_count,
            "page_count": doc.page_count,
            "preview": doc.preview,
        },
    }


@app.get("/")
def root() -> Dict[str, str]:
    """Friendly root endpoint for cloud platform probes and browser visits."""
    return {
        "service": "NewsScope AI Classifier API",
        "health": "/api/health",
        "docs": "/docs",
    }


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    """Return service readiness, supported input formats, and model metadata."""
    metadata = classifier_service.get_metadata() if classifier_service.is_loaded else {}
    return {
        "status": "ok" if classifier_service.is_loaded else "model_not_loaded",
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "max_file_size_mb": MAX_FILE_SIZE_BYTES // (1024 * 1024),
        **metadata,
    }


@app.post("/api/predict/text", response_model=PredictionResponse)
def predict_from_text(payload: TextPredictRequest) -> Dict[str, Any]:
    """Classify news content submitted as headline and/or text."""
    try:
        doc = extract_from_text_fields(headline=payload.headline, body=payload.text)
    except ExtractionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return _build_response(doc, payload.model_id)


@app.post("/api/predict/file", response_model=PredictionResponse)
async def predict_from_file(
    file: UploadFile = File(...),
    model_id: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    """Extract text from an uploaded PDF, DOCX, or TXT file and classify it."""
    content = await file.read()
    try:
        doc = extract_from_file(filename=file.filename or "", content=content)
    except ExtractionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return _build_response(doc, model_id)
