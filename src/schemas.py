from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class Paper:
    paper_id: str
    title: str
    authors: List[str]
    abstract: str
    published: str
    updated: str
    pdf_url: str
    entry_url: str
    primary_category: str
    categories: List[str] = field(default_factory=list)
    query: str = ""
    full_text: str = ""
    local_pdf_path: str = ""
    source_type: str = "arxiv"
    folders: List[str] = field(default_factory=list)


@dataclass
class FolderInfo:
    name: str
    paper_count: int = 0


@dataclass
class CitationLibrary:
    name: str
    citation_count: int = 0


@dataclass
class CitationEntry:
    id: int = 0
    library_name: str = ""
    source_key: str = ""
    entry_type: str = "journal-article"
    title: str = ""
    authors: List[str] = field(default_factory=list)
    year: str = ""
    doi: str = ""
    url: str = ""
    journal: str = ""
    publisher: str = ""
    volume: str = ""
    issue: str = ""
    pages: str = ""
    citation_apa: str = ""
    citation_mla: str = ""
    citation_chicago: str = ""


@dataclass
class AnswerResult:
    answer: str
    evidence_titles: List[str]
    confidence_label: str = "Unknown"
    confidence_score: float = 0.0
    confidence_reason: str = ""
    backend_used: str = ""


@dataclass
class ReviewResult:
    review_text: str
    references: List[str]


@dataclass
class UploadedDocument:
    doc_id: str
    name: str
    text: str
    chunks: List[str] = field(default_factory=list)
