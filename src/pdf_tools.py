from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import requests
from pypdf import PdfReader

from .config import settings
from .utils import clean_text, make_id, slugify

EMAIL_RE = re.compile(r"\b[\w.%-]+@[\w.-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(r"https?://\S+")


def _normalize_pdf_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r", "\n")
    text = re.sub(r"([A-Za-z])\-\n([A-Za-z])", r"\1\2", text)
    text = re.sub(r"([A-Za-z])\-\s+([A-Za-z])", r"\1\2", text)
    text = EMAIL_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    return clean_text(text)


def extract_text_from_pdf_bytes(data: bytes) -> str:
    reader = PdfReader(BytesIO(data))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            continue
    return _normalize_pdf_text("\n\n".join(pages))


def extract_text_from_pdf_file(path: str | Path) -> str:
    pdf_path = Path(path)
    with pdf_path.open("rb") as handle:
        return extract_text_from_pdf_bytes(handle.read())


def save_uploaded_pdf(file_name: str, file_bytes: bytes) -> tuple[str, str]:
    safe_name = f"{slugify(Path(file_name).stem)}-{make_id('pdf')}.pdf"
    output_path = settings.uploads_dir / safe_name
    output_path.write_bytes(file_bytes)
    text = extract_text_from_pdf_bytes(file_bytes)
    return str(output_path), text


def download_pdf(pdf_url: str, suggested_name: str) -> tuple[str, str]:
    response = requests.get(pdf_url, timeout=settings.request_timeout)
    response.raise_for_status()
    safe_name = f"{slugify(suggested_name)}.pdf"
    output_path = settings.downloads_dir / safe_name
    output_path.write_bytes(response.content)
    text = extract_text_from_pdf_bytes(response.content)
    return str(output_path), text
