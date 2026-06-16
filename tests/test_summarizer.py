from src.schemas import Paper, UploadedDocument
from src.summarizer import build_comparison_rows, extract_dimension_text, summarize_abstract, answer_uploaded_docs


def test_summarize_abstract_returns_sentences():
    abstract = (
        "We propose a novel transformer model for paper analysis. "
        "The method improves retrieval quality on benchmark datasets. "
        "However, the study is limited by a small evaluation set."
    )
    summary = summarize_abstract(abstract)
    assert len(summary) >= 2
    assert "transformer" in " ".join(summary).lower()


def test_extract_dimension_text_finds_limitations_and_future_work():
    text = (
        "Our method improves performance on three datasets. "
        "A key limitation is the small sample size and compute cost. "
        "Future work should investigate larger multilingual corpora."
    )
    limitation = extract_dimension_text(text, "Limitations")
    future = extract_dimension_text(text, "Future Research")
    assert "small sample size" in limitation.lower() or "compute" in limitation.lower()
    assert "future work" in future.lower() or "multilingual" in future.lower()


def test_build_comparison_rows_includes_requested_fields():
    paper = Paper(
        paper_id="p1",
        title="Test Paper",
        authors=["A"],
        abstract="We propose a benchmark. Results show improvement.",
        published="2024-01-01",
        updated="2024-01-01",
        pdf_url="",
        entry_url="",
        primary_category="cs.AI",
        full_text="We propose a benchmark. Results show improvement. A limitation is the small dataset.",
        folders=["Folder A"],
    )
    rows = build_comparison_rows([paper], ["Methods Used", "Findings", "Limitations"])
    assert rows[0]["Title"] == "Test Paper"
    assert "benchmark" in rows[0]["Methods Used"].lower()
    assert "improvement" in rows[0]["Findings"].lower() or "result" in rows[0]["Findings"].lower()
    assert "limitation" in rows[0]["Limitations"].lower() or "small dataset" in rows[0]["Limitations"].lower()


def test_answer_uploaded_docs_returns_sources():
    doc = UploadedDocument(doc_id="d1", name="paper.pdf", text="The dataset contains 10,000 samples. The model uses BERT.")
    answer, sources, confidence = answer_uploaded_docs("What model is used?", [doc])
    assert "paper.pdf" in answer
    assert sources == ["paper.pdf"]
    assert confidence.score > 0


def test_answer_uploaded_docs_handles_short_summary_query():
    doc = UploadedDocument(
        doc_id="d1",
        name="paper.pdf",
        text=(
            "This paper proposes a retrieval-augmented transformer for medical question answering. "
            "The method improves exact match and F1 on two benchmarks. "
            "A limitation is the small clinical dataset."
        ),
    )
    answer, sources, confidence = answer_uploaded_docs("summarise", [doc])
    assert "Direct Answer" in answer
    assert "paper.pdf" in answer
    assert sources == ["paper.pdf"]
    assert confidence.score > 0


def test_answer_uploaded_docs_rejects_out_of_context_question():
    doc = UploadedDocument(
        doc_id="d1",
        name="paper.pdf",
        text="This paper studies retrieval augmented generation for education. The model uses BERT and FAISS.",
    )
    answer, sources, confidence = answer_uploaded_docs("What is the capital of France?", [doc])
    assert "Out of Scope" in answer
    assert sources == []
    assert confidence.label == "Out of context"
