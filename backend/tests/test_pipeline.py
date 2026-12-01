"""Tests for preprocessing, document extraction, and FastAPI endpoints."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from docx import Document
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from backend.extractors import ExtractionError, extract_from_file, extract_from_text_fields
from backend.main import app
from backend.ml.preprocess import preprocess_text


def test_preprocess_text_matches_notebook_behavior():
    sample = "Talking to Yourself: Crazy or Crazy Helpful? Running in 35 Days!"
    processed = preprocess_text(sample)
    assert "talking" in processed
    assert "helpful" in processed
    assert "day" in processed
    assert "to" not in processed.split()
    assert "or" not in processed.split()


def test_extract_from_text_fields_combines_headline_and_body():
    doc = extract_from_text_fields(
        headline="Championship Finals Tonight",
        body="The basketball team secured a dramatic overtime victory.",
    )
    assert doc.source_type == "text"
    assert "Championship Finals Tonight" in doc.text
    assert doc.word_count >= 9


def test_extract_from_text_fields_rejects_blank():
    with pytest.raises(ExtractionError) as exc:
        extract_from_text_fields(headline="   ", body="\n\t ")
    assert exc.value.status_code == 422


def test_extract_from_docx_reads_paragraphs_and_tables():
    document = Document()
    document.add_paragraph("Global Markets Rally After Central Bank Decision")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Quarterly Earnings"
    table.cell(0, 1).text = "Tech sector surged 4 percent."

    buffer = io.BytesIO()
    document.save(buffer)

    extracted = extract_from_file("market_report.docx", buffer.getvalue())
    assert extracted.source_type == "docx"
    assert "Global Markets Rally" in extracted.text
    assert "Tech sector surged" in extracted.text


def test_extract_from_txt_and_unsupported_doc():
    txt = extract_from_file("story.txt", b"Chef shares an easy homemade pasta recipe.")
    assert txt.source_type == "txt"
    assert "pasta recipe" in txt.text

    with pytest.raises(ExtractionError) as exc:
        extract_from_file("legacy.doc", b"dummy binary")
    assert exc.value.status_code == 415


def test_extract_from_pdf_handles_blank_pdf_gracefully():
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)

    with pytest.raises(ExtractionError) as exc:
        extract_from_file("scanned.pdf", buffer.getvalue())
    assert exc.value.status_code == 422
    assert "No readable text" in exc.value.message


def test_extract_from_pdf_with_text():
    # Minimal valid PDF containing extractable text stream
    pdf_bytes = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"4 0 obj << /Length 82 >> stream\n"
        b"BT /F1 12 Tf 20 80 Td (Football team wins national league championship trophy) Tj ET\n"
        b"endstream endobj\n"
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"xref\n0 6\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000241 00000 n \n"
        b"0000000373 00000 n \n"
        b"trailer << /Size 6 /Root 1 0 R >>\n"
        b"startxref\n441\n%%EOF\n"
    )
    extracted = extract_from_file("sports_news.pdf", pdf_bytes)
    assert extracted.source_type == "pdf"
    assert extracted.page_count == 1
    assert "championship trophy" in extracted.text.lower()


@pytest.fixture(scope="module")
def api_client():
    with TestClient(app) as client:
        yield client


def test_health_endpoint(api_client: TestClient):
    resp = api_client.get(
        "/api/health",
        headers={"Origin": "https://news-article-classification-nlp.vercel.app"},
    )
    assert resp.status_code == 200
    assert (
        resp.headers.get("access-control-allow-origin")
        == "https://news-article-classification-nlp.vercel.app"
    )
    data = resp.json()
    assert data["status"] == "ok"
    assert len(data["categories"]) == 10
    assert len(data["models"]) == 3


def test_predict_text_endpoint(api_client: TestClient):
    resp = api_client.post(
        "/api/predict/text",
        json={
            "text": (
                "The basketball team won the national championship after a thrilling fourth "
                "quarter comeback in the NBA finals on Sunday night."
            ),
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["predicted_category"] == "SPORTS"
    assert isinstance(data["predicted_headline"], str)
    assert len(data["predicted_headline"].split()) >= 5
    assert 0.0 < data["confidence"] <= 1.0
    assert data["confidence_threshold"] == 0.8
    assert isinstance(data["low_confidence"], bool)
    assert len(data["model_evaluations"]) == 3
    assert sum(1 for m in data["model_evaluations"] if m["selected"]) == 1
    assert "selected" in data["selection_reason"].lower()
    assert len(data["scores"]) == 10
    assert len(data["top_keywords"]) > 0


def test_low_confidence_threshold_advisory(api_client: TestClient):
    resp = api_client.post(
        "/api/predict/text",
        json={"text": "Short ambiguous update about a new evening event."},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["confidence"] < 0.8
    assert data["low_confidence"] is True
    assert data["confidence_message"]
    assert "80%" in data["confidence_message"]


def test_predict_text_filters_boilerplate_for_headline(api_client: TestClient):
    resp = api_client.post(
        "/api/predict/text",
        json={
            "text": (
                "Get breaking news anytime, anywhere. Download the TOI app now!\n"
                "Rain brought an early end to the fifth and final day of the second Test "
                "between New Zealand and India at Hagley Oval on Tuesday, forcing the contest "
                "to finish in a draw."
            ),
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    headline = data["predicted_headline"]
    assert "Download" not in headline
    assert "Hagley Oval" in headline


def test_predict_file_endpoint_docx(api_client: TestClient):
    document = Document()
    document.add_paragraph("10 Easy Summer Salad Recipes With Fresh Avocado and Lemon")
    document.add_paragraph("These healthy dinner recipes are quick to cook and delicious.")
    buffer = io.BytesIO()
    document.save(buffer)

    resp = api_client.post(
        "/api/predict/file",
        files={
            "file": (
                "recipes.docx",
                buffer.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["predicted_category"] == "FOOD & DRINK"
    assert isinstance(data["predicted_headline"], str)
    assert len(data["predicted_headline"].split()) >= 4
    assert data["document"]["source_type"] == "docx"
    assert data["document"]["filename"] == "recipes.docx"
