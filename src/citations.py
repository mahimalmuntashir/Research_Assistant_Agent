from __future__ import annotations

import re
from typing import Iterable, List

import requests

from .config import settings
from .schemas import CitationEntry, Paper
from .utils import clean_text, first_non_empty, slugify, truncate_words

DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE)

STYLE_OPTIONS = ["APA 7th edition", "MLA 9th edition", "Chicago author-date"]
STYLE_TO_ATTR = {
    "APA 7th edition": "citation_apa",
    "MLA 9th edition": "citation_mla",
    "Chicago author-date": "citation_chicago",
}


def extract_doi(text: str) -> str:
    if not text:
        return ""
    match = DOI_RE.search(text)
    if not match:
        return ""
    return match.group(0).rstrip(".,);]")


def _initials(given: str) -> str:
    bits = [bit for bit in re.split(r"\s+", clean_text(given)) if bit]
    return " ".join(f"{bit[0].upper()}." for bit in bits if bit)


def _split_person(name: str) -> tuple[str, str]:
    cleaned = clean_text(name)
    if not cleaned:
        return "", ""
    if "," in cleaned:
        last, first = cleaned.split(",", 1)
        return first.strip(), last.strip()
    parts = cleaned.split()
    if len(parts) == 1:
        return "", parts[0]
    return " ".join(parts[:-1]), parts[-1]


def _authors_from_crossref(items: list[dict]) -> List[str]:
    authors: List[str] = []
    for item in items or []:
        given = clean_text(item.get("given", ""))
        family = clean_text(item.get("family", ""))
        full = clean_text(f"{given} {family}")
        if full:
            authors.append(full)
    return authors


def _format_authors_apa(authors: List[str]) -> str:
    if not authors:
        return ""
    formatted: List[str] = []
    for author in authors[:20]:
        given, family = _split_person(author)
        if family:
            text = family
            initials = _initials(given)
            if initials:
                text += f", {initials}"
            formatted.append(text)
        else:
            formatted.append(author)
    if len(formatted) == 1:
        return formatted[0]
    if len(formatted) == 2:
        return f"{formatted[0]}, & {formatted[1]}"
    return ", ".join(formatted[:-1]) + f", & {formatted[-1]}"


def _format_authors_mla(authors: List[str]) -> str:
    if not authors:
        return ""
    if len(authors) == 1:
        given, family = _split_person(authors[0])
        return f"{family}, {given}".strip(", ")
    if len(authors) == 2:
        g1, f1 = _split_person(authors[0])
        return f"{f1}, {g1}, and {authors[1]}".strip(", ")
    g1, f1 = _split_person(authors[0])
    return f"{f1}, {g1}, et al.".strip(", ")


def _format_authors_chicago(authors: List[str]) -> str:
    if not authors:
        return ""
    if len(authors) == 1:
        g1, f1 = _split_person(authors[0])
        return f"{f1}, {g1}".strip(", ")
    g1, f1 = _split_person(authors[0])
    rest = authors[1:]
    if not rest:
        return f"{f1}, {g1}".strip(", ")
    return f"{f1}, {g1}, and {', '.join(rest)}".strip(", ")


def _title_case_like(text: str) -> str:
    cleaned = clean_text(text)
    return cleaned[:1].upper() + cleaned[1:] if cleaned else ""


def _meta_from_crossref(doi: str) -> dict:
    url = f"https://api.crossref.org/works/{doi}"
    resp = requests.get(url, timeout=settings.request_timeout, headers={"User-Agent": "RPAA/1.0"})
    resp.raise_for_status()
    msg = resp.json().get("message", {})
    title = first_non_empty(msg.get("title", []))
    container = first_non_empty(msg.get("container-title", []))
    year = ""
    date_parts = ((msg.get("issued") or {}).get("date-parts") or [[]])
    if date_parts and date_parts[0]:
        year = str(date_parts[0][0])
    pages = clean_text(msg.get("page", ""))
    volume = clean_text(str(msg.get("volume", "")))
    issue = clean_text(str(msg.get("issue", "")))
    publisher = clean_text(msg.get("publisher", ""))
    url_value = clean_text(msg.get("URL", ""))
    authors = _authors_from_crossref(msg.get("author", []))
    return {
        "source_key": doi.lower(),
        "entry_type": clean_text(msg.get("type", "journal-article")) or "journal-article",
        "title": title,
        "authors": authors,
        "year": year,
        "doi": doi,
        "url": url_value,
        "journal": container,
        "publisher": publisher,
        "volume": volume,
        "issue": issue,
        "pages": pages,
    }


def _paper_meta(paper: Paper) -> dict:
    doi = extract_doi(" ".join([paper.entry_url, paper.pdf_url, paper.abstract, paper.full_text[:2500]]))
    year = (paper.published or "")[:4]
    journal = "arXiv" if paper.source_type == "arxiv" else (paper.primary_category or paper.source_type)
    return {
        "source_key": first_non_empty([doi.lower(), paper.paper_id, slugify(paper.title)]),
        "entry_type": "preprint" if paper.source_type == "arxiv" else "document",
        "title": paper.title,
        "authors": paper.authors,
        "year": year,
        "doi": doi,
        "url": first_non_empty([paper.entry_url, paper.pdf_url]),
        "journal": journal,
        "publisher": "",
        "volume": "",
        "issue": "",
        "pages": "",
    }


def _format_apa(meta: dict) -> str:
    authors = _format_authors_apa(meta.get("authors", []))
    year = meta.get("year") or "n.d."
    title = _title_case_like(meta.get("title", ""))
    journal = meta.get("journal", "")
    volume = meta.get("volume", "")
    issue = meta.get("issue", "")
    pages = meta.get("pages", "")
    parts = []
    if authors:
        parts.append(f"{authors} ({year}).")
    else:
        parts.append(f"({year}).")
    parts.append(f"{title}.")
    journal_part = clean_text(journal)
    vol_issue = ""
    if volume:
        vol_issue = volume
        if issue:
            vol_issue += f"({issue})"
    if journal_part and vol_issue and pages:
        parts.append(f"{journal_part}, {vol_issue}, {pages}.")
    elif journal_part and vol_issue:
        parts.append(f"{journal_part}, {vol_issue}.")
    elif journal_part and pages:
        parts.append(f"{journal_part}, {pages}.")
    elif journal_part:
        parts.append(f"{journal_part}.")
    if meta.get("doi"):
        parts.append(f"https://doi.org/{meta['doi']}")
    elif meta.get("url"):
        parts.append(meta["url"])
    return " ".join(clean_text(p) for p in parts if clean_text(p))


def _format_mla(meta: dict) -> str:
    authors = _format_authors_mla(meta.get("authors", []))
    title = meta.get("title", "")
    journal = meta.get("journal", "")
    year = meta.get("year", "")
    volume = meta.get("volume", "")
    issue = meta.get("issue", "")
    pages = meta.get("pages", "")
    parts = []
    if authors:
        parts.append(f"{authors}.")
    if title:
        parts.append(f'"{title}."')
    if journal:
        parts.append(f"{journal},")
    if volume:
        parts.append(f"vol. {volume},")
    if issue:
        parts.append(f"no. {issue},")
    if year:
        parts.append(f"{year},")
    if pages:
        parts.append(f"pp. {pages},")
    if meta.get("doi"):
        parts.append(f"https://doi.org/{meta['doi']}")
    elif meta.get("url"):
        parts.append(meta["url"])
    result = " ".join(clean_text(p) for p in parts if clean_text(p)).rstrip(",")
    return result


def _format_chicago(meta: dict) -> str:
    authors = _format_authors_chicago(meta.get("authors", []))
    year = meta.get("year") or "n.d."
    title = meta.get("title", "")
    journal = meta.get("journal", "")
    volume = meta.get("volume", "")
    issue = meta.get("issue", "")
    pages = meta.get("pages", "")
    parts = []
    if authors:
        parts.append(f"{authors}. {year}.")
    else:
        parts.append(f"{year}.")
    if title:
        parts.append(f'"{title}."')
    j = clean_text(journal)
    vol = volume
    if j and vol and issue:
        parts.append(f"{j} {vol}, no. {issue}")
    elif j and vol:
        parts.append(f"{j} {vol}")
    elif j:
        parts.append(j)
    if pages:
        parts.append(f": {pages}.")
    elif j or vol:
        parts[-1] = parts[-1] + "."
    if meta.get("doi"):
        parts.append(f"https://doi.org/{meta['doi']}")
    elif meta.get("url"):
        parts.append(meta["url"])
    return " ".join(clean_text(p) for p in parts if clean_text(p))


def citation_entry_from_doi(doi_or_text: str) -> CitationEntry:
    doi = extract_doi(doi_or_text) or clean_text(doi_or_text)
    if not doi:
        raise ValueError("Please enter a DOI.")
    meta = _meta_from_crossref(doi)
    return CitationEntry(
        source_key=meta["source_key"],
        entry_type=meta["entry_type"],
        title=meta["title"],
        authors=meta["authors"],
        year=meta["year"],
        doi=meta["doi"],
        url=meta["url"],
        journal=meta["journal"],
        publisher=meta["publisher"],
        volume=meta["volume"],
        issue=meta["issue"],
        pages=meta["pages"],
        citation_apa=_format_apa(meta),
        citation_mla=_format_mla(meta),
        citation_chicago=_format_chicago(meta),
    )


def citation_entry_from_paper(paper: Paper) -> CitationEntry:
    meta = _paper_meta(paper)
    return CitationEntry(
        source_key=meta["source_key"],
        entry_type=meta["entry_type"],
        title=meta["title"],
        authors=meta["authors"],
        year=meta["year"],
        doi=meta["doi"],
        url=meta["url"],
        journal=meta["journal"],
        publisher=meta["publisher"],
        volume=meta["volume"],
        issue=meta["issue"],
        pages=meta["pages"],
        citation_apa=_format_apa(meta),
        citation_mla=_format_mla(meta),
        citation_chicago=_format_chicago(meta),
    )


def citations_from_papers(papers: Iterable[Paper]) -> List[CitationEntry]:
    return [citation_entry_from_paper(paper) for paper in papers]


def render_bibliography(entries: Iterable[CitationEntry], style: str) -> str:
    attr = STYLE_TO_ATTR.get(style, "citation_apa")
    lines = []
    for entry in entries:
        text = clean_text(getattr(entry, attr, ""))
        if text:
            lines.append(text)
    return "\n\n".join(lines)


def entry_preview(entry: CitationEntry, style: str) -> str:
    attr = STYLE_TO_ATTR.get(style, "citation_apa")
    text = clean_text(getattr(entry, attr, ""))
    return truncate_words(text, 48)
