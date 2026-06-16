from pathlib import Path

from src.citations import citation_entry_from_doi, citation_entry_from_paper, render_bibliography
from src.db import PaperRepository
from src.schemas import Paper


class DummyResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {
            "message": {
                "title": ["Opinion Paper: So what if ChatGPT wrote it?"],
                "container-title": ["International Journal of Information Management"],
                "issued": {"date-parts": [[2023, 1, 1]]},
                "page": "102642",
                "volume": "71",
                "issue": "",
                "publisher": "Elsevier",
                "URL": "https://doi.org/10.1016/j.ijinfomgt.2023.102642",
                "author": [
                    {"given": "Y. K.", "family": "Dwivedi"},
                    {"given": "N.", "family": "Kshetri"},
                ],
                "type": "journal-article",
            }
        }


def test_citation_entry_from_doi(monkeypatch):
    monkeypatch.setattr("src.citations.requests.get", lambda *args, **kwargs: DummyResponse())
    entry = citation_entry_from_doi("10.1016/j.ijinfomgt.2023.102642")
    assert entry.title.startswith("Opinion Paper")
    assert "Dwivedi" in entry.citation_apa
    assert entry.doi == "10.1016/j.ijinfomgt.2023.102642"


def test_citation_repo_roundtrip(tmp_path: Path):
    repo = PaperRepository(db_path=tmp_path / "test.db")
    paper = Paper(
        paper_id="p1",
        title="Bias in LLMs",
        authors=["Alice Smith", "Bob Jones"],
        abstract="Abstract text",
        published="2024-02-01",
        updated="",
        pdf_url="",
        entry_url="https://arxiv.org/abs/1234.5678",
        primary_category="cs.CL",
    )
    entry = citation_entry_from_paper(paper)
    repo.create_citation_library("Thesis")
    repo.upsert_citations("Thesis", [entry])
    items = repo.list_citations("Thesis")
    assert len(items) == 1
    bib = render_bibliography(items, "APA 7th edition")
    assert "Bias in LLMs" in bib
