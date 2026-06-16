from src.agent import ResearchPaperAssistantAgent
from src.schemas import Paper, UploadedDocument
from src.summarizer import build_uploaded_doc_comparison_rows, answer_question


def test_uploaded_doc_comparison_rows_include_requested_fields():
    docs = [
        UploadedDocument(
            doc_id="d1",
            name="paper_a.pdf",
            text="This paper aims to evaluate a transformer method. The main contribution is a new benchmark. Future work should study larger datasets.",
        ),
        UploadedDocument(
            doc_id="d2",
            name="paper_b.pdf",
            text="A limitation is the small sample size. We find improved accuracy. The method uses retrieval and ranking.",
        ),
    ]
    rows = build_uploaded_doc_comparison_rows(docs, ["Objectives", "Contributions", "Limitations"])
    assert len(rows) == 2
    assert "Objectives" in rows[0]
    assert "Contributions" in rows[0]
    assert "Limitations" in rows[1]


def test_fallback_answer_is_structured_and_longer():
    paper = Paper(
        paper_id="p1",
        title="Example Paper",
        authors=["A"],
        abstract="This paper aims to study retrieval. We propose a retrieval pipeline. We find better accuracy. A limitation is the small dataset. Future work explores scaling.",
        published="2024-01-01",
        updated="2024-01-01",
        pdf_url="",
        entry_url="",
        primary_category="cs.CL",
    )
    answer = answer_question("research gap and future research", [(paper, 0.9)], llm=None)
    assert "## Direct Answer" in answer
    assert "Future Research" in answer or "Evidence Papers" in answer


def test_agent_year_filter_helper():
    agent = ResearchPaperAssistantAgent()
    old_paper = Paper(
        paper_id="p_old",
        title="Old",
        authors=["A"],
        abstract="text",
        published="2019-01-01",
        updated="2019-01-01",
        pdf_url="",
        entry_url="",
        primary_category="cs.CL",
    )
    assert agent._paper_in_year_range(old_paper, 2018, 2020) is True
    assert agent._paper_in_year_range(old_paper, 2020, 2024) is False
