"""Document text extraction for PDF, DOCX, and TXT resumes."""

from __future__ import annotations

import io
import os
import re
from typing import BinaryIO

ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def clean_extracted_text(text: str) -> str:
    """Normalize whitespace, bullets, and line breaks while preserving structure."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\ufeff", "")
    # Collapse excessive blank lines while keeping paragraph boundaries
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def _extract_pdf_bytes(raw_bytes: bytes) -> str:
    """Extract PDF text using pdfplumber first, falling back to PyPDF2."""
    text_chunks: list[str] = []

    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    text_chunks.append(page_text)
    except Exception:
        text_chunks = []

    combined = "\n\n".join(text_chunks).strip()
    if len(combined) >= 40:
        return combined

    # Fallback to PyPDF2
    fallback_chunks: list[str] = []
    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                fallback_chunks.append(page_text)
    except Exception:
        pass

    fallback_text = "\n\n".join(fallback_chunks).strip()
    return fallback_text if len(fallback_text) >= len(combined) else combined


def _extract_docx_bytes(raw_bytes: bytes) -> str:
    """Extract text from DOCX paragraphs and tables."""
    from docx import Document

    doc = Document(io.BytesIO(raw_bytes))
    parts: list[str] = []

    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())

    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                # Deduplicate adjacent merged cells
                deduped: list[str] = []
                for cell in row_cells:
                    if not deduped or deduped[-1] != cell:
                        deduped.append(cell)
                parts.append(" | ".join(deduped))

    return "\n".join(parts)


def parse_text_bytes(raw_bytes: bytes, filename: str) -> str:
    """Extract normalized plain text from raw uploaded bytes based on file extension."""
    ext = os.path.splitext(filename)[1].lower().lstrip(".")
    if ext == "pdf":
        text = _extract_pdf_bytes(raw_bytes)
    elif ext == "docx":
        text = _extract_docx_bytes(raw_bytes)
    elif ext == "txt":
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = raw_bytes.decode("latin-1", errors="ignore")
    else:
        raise ValueError(f"Unsupported file type: .{ext}. Please upload PDF, DOCX, or TXT.")

    cleaned = clean_extracted_text(text)
    if not cleaned:
        raise ValueError(
            "Could not extract readable text from this file. If it is a scanned image PDF, "
            "please upload a text-based PDF, DOCX, TXT, or paste the resume text."
        )
    return cleaned


def extract_text_from_file(file_storage: BinaryIO, filename: str) -> str:
    """Read a Flask FileStorage or binary file-like object and extract clean text."""
    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    return parse_text_bytes(raw_bytes, filename)
