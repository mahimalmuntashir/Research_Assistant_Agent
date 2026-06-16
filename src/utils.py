from __future__ import annotations

import re
import uuid
from typing import Iterable, List, Sequence


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WHITESPACE_RE = re.compile(r"\s+")
PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r", "\n")
    text = text.replace("\x00", " ")
    return WHITESPACE_RE.sub(" ", text).strip()


def split_sentences(text: str) -> List[str]:
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return [s.strip() for s in SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]


def split_paragraphs(text: str) -> List[str]:
    if not text:
        return []
    rough = PARAGRAPH_SPLIT_RE.split(text.replace("\r", "\n"))
    cleaned = [clean_text(p) for p in rough]
    return [p for p in cleaned if len(p) > 20]


def truncate_words(text: str, max_words: int = 80) -> str:
    words = clean_text(text).split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]).rstrip(" ,.;:") + "..."


def dedupe_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for item in items:
        if item not in seen:
            ordered.append(item)
            seen.add(item)
    return ordered


def safe_join(items: Iterable[str], sep: str = ", ") -> str:
    return sep.join([item for item in items if item])


def slugify(value: str) -> str:
    lowered = clean_text(value).lower()
    lowered = re.sub(r"[^a-z0-9]+", "-", lowered)
    return lowered.strip("-") or "item"


def make_id(prefix: str = "doc") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 120) -> List[str]:
    cleaned = clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]
    chunks: List[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def first_non_empty(values: Sequence[str]) -> str:
    for value in values:
        if clean_text(value):
            return clean_text(value)
    return ""
