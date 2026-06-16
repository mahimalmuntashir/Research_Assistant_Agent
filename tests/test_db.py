from pathlib import Path

from src.db import PaperRepository
from src.schemas import Paper


def test_folder_assignment_and_listing(tmp_path: Path):
    repo = PaperRepository(db_path=tmp_path / "test.db")
    repo.create_folder("NLP")
    paper = Paper(
        paper_id="p1",
        title="Foldered Paper",
        authors=["Author"],
        abstract="Abstract text",
        published="",
        updated="",
        pdf_url="",
        entry_url="",
        primary_category="cs.AI",
    )
    repo.upsert_papers([paper], folder_names=["NLP"])
    papers = repo.list_papers(folder_name="NLP")
    assert len(papers) == 1
    assert papers[0].folders == ["NLP"]
