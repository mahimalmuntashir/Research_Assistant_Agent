from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import List
from urllib.parse import quote_plus

import requests

from .config import settings
from .schemas import Paper
from .utils import clean_text


class ArxivClient:
    BASE_URL = "http://export.arxiv.org/api/query"

    def search(
        self,
        query: str,
        max_results: int | None = None,
        *,
        sort_by: str = "relevance",
    ) -> List[Paper]:
        limit = max_results or settings.default_max_results
        search_query = quote_plus(query)
        sort_api = "submittedDate" if sort_by == "latest" else "relevance"
        url = (
            f"{self.BASE_URL}?search_query=all:{search_query}"
            f"&start=0&max_results={limit}&sortBy={sort_api}&sortOrder=descending"
        )
        response = requests.get(url, timeout=settings.request_timeout)
        response.raise_for_status()
        return self._parse_response(response.text, original_query=query)

    def _parse_response(self, xml_text: str, original_query: str) -> List[Paper]:
        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "arxiv": "http://arxiv.org/schemas/atom",
        }
        root = ET.fromstring(xml_text)
        papers: List[Paper] = []

        for entry in root.findall("atom:entry", ns):
            paper_id = self._text(entry, "atom:id", ns).split("/")[-1]
            title = clean_text(self._text(entry, "atom:title", ns))
            abstract = clean_text(self._text(entry, "atom:summary", ns))
            published = self._text(entry, "atom:published", ns)
            updated = self._text(entry, "atom:updated", ns)
            entry_url = self._text(entry, "atom:id", ns)
            authors = [
                clean_text(author.findtext("atom:name", default="", namespaces=ns))
                for author in entry.findall("atom:author", ns)
            ]
            categories = [
                category.attrib.get("term", "")
                for category in entry.findall("atom:category", ns)
                if category.attrib.get("term")
            ]
            primary_category = (
                entry.find("arxiv:primary_category", ns).attrib.get("term", "")
                if entry.find("arxiv:primary_category", ns) is not None
                else (categories[0] if categories else "")
            )

            pdf_url = ""
            for link in entry.findall("atom:link", ns):
                title_attr = link.attrib.get("title", "")
                type_attr = link.attrib.get("type", "")
                if title_attr == "pdf" or type_attr == "application/pdf":
                    pdf_url = link.attrib.get("href", "")
                    break

            papers.append(
                Paper(
                    paper_id=paper_id,
                    title=title,
                    authors=authors,
                    abstract=abstract,
                    published=published,
                    updated=updated,
                    pdf_url=pdf_url,
                    entry_url=entry_url,
                    primary_category=primary_category,
                    categories=categories,
                    query=original_query,
                )
            )
        return papers

    @staticmethod
    def _text(entry: ET.Element, path: str, namespaces: dict[str, str]) -> str:
        value = entry.findtext(path, default="", namespaces=namespaces)
        return value.strip() if value else ""
