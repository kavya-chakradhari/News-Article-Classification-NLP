"""Document text extraction utilities for PDF, DOCX, and plain-text inputs."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from docx import Document
from pypdf import PdfReader

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


class ExtractionError(Exception):
    """Raised when an uploaded file cannot be parsed or validated."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class ExtractedDocument:
    """Normalized text and metadata extracted from a user input."""

    text: str
    preview: str
    char_count: int
    word_count: int
    source_type: str
    filename: Optional[str] = None
    page_count: Optional[int] = None


def normalize_whitespace(text: str) -> str:
    """Collapse excessive whitespace while preserving readable line breaks."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    non_empty = [line for line in lines if line]
    return "\n".join(non_empty)


def build_preview(text: str, max_chars: int = 600) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def extract_from_text_fields(headline: str = "", body: str = "") -> ExtractedDocument:
    """Combine optional headline and body text into a normalized document."""
    parts = [part.strip() for part in (headline, body) if part and part.strip()]
    combined = normalize_whitespace(" ".join(parts))
    if not combined:
        raise ExtractionError("Please enter a headline or article text to classify.", status_code=422)

    return ExtractedDocument(
        text=combined,
        preview=build_preview(combined),
        char_count=len(combined),
        word_count=len(combined.split()),
        source_type="text",
    )


def extract_from_file(filename: str, content: bytes) -> ExtractedDocument:
    """Extract readable text from an uploaded PDF, DOCX, or TXT file."""
    if not filename:
        raise ExtractionError("Uploaded file must have a valid filename.", status_code=400)

    if not content:
        raise ExtractionError("The uploaded file is empty.", status_code=400)

    if len(content) > MAX_FILE_SIZE_BYTES:
        raise ExtractionError(
            f"File exceeds the {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB size limit.",
            status_code=413,
        )

    ext = Path(filename).suffix.lower()
    if ext == ".doc":
        raise ExtractionError(
            "Legacy binary '.doc' files are not directly supported. Please save the document as '.docx' or '.pdf' and upload again.",
            status_code=415,
        )
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ExtractionError(
            f"Unsupported file type '{ext or 'unknown'}'. Supported types: {supported}.",
            status_code=415,
        )

    page_count: Optional[int] = None
    if ext == ".pdf":
        raw_text, page_count = _extract_pdf(content)
        source_type = "pdf"
    elif ext == ".docx":
        raw_text = _extract_docx(content)
        source_type = "docx"
    else:
        raw_text = _extract_plain_text(content)
        source_type = "txt"

    normalized = normalize_whitespace(raw_text)
    if not normalized:
        hint = (
            " If this is a scanned/image-only PDF, please run OCR or copy-paste the text."
            if ext == ".pdf"
            else ""
        )
        raise ExtractionError(
            f"No readable text could be extracted from '{filename}'.{hint}",
            status_code=422,
        )

    return ExtractedDocument(
        text=normalized,
        preview=build_preview(normalized),
        char_count=len(normalized),
        word_count=len(normalized.split()),
        source_type=source_type,
        filename=filename,
        page_count=page_count,
    )


def _extract_pdf(content: bytes) -> tuple[str, int]:
    try:
        reader = PdfReader(io.BytesIO(content))
    except Exception as exc:
        raise ExtractionError(f"Could not open PDF file: {exc}", status_code=400) from exc

    if reader.is_encrypted:
        raise ExtractionError(
            "This PDF is password-protected. Please upload an unlocked PDF.",
            status_code=422,
        )

    pages_text = []
    for page in reader.pages:
        extracted = page.extract_text() or ""
        if extracted.strip():
            pages_text.append(extracted)

    return "\n".join(pages_text), len(reader.pages)


def _extract_docx(content: bytes) -> str:
    try:
        document = Document(io.BytesIO(content))
    except Exception as exc:
        raise ExtractionError(f"Could not open DOCX file: {exc}", status_code=400) from exc

    chunks = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                chunks.append(" ".join(row_cells))

    return "\n".join(chunks)


def _extract_plain_text(content: bytes) -> str:
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("latin-1", errors="replace")
