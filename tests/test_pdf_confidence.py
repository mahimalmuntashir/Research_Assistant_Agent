from src.summarizer import answer_uploaded_docs
from src.schemas import UploadedDocument


def test_pdf_dimension_confidence_for_summary_is_present():
    docs = [UploadedDocument(doc_id="d1", name="a.pdf", text="This paper aims to summarize retrieval systems. It proposes a benchmark and reports improved accuracy across two datasets.")]
    answer, sources, confidence = answer_uploaded_docs("summarise", docs, llm=None)
    assert "Direct Answer" in answer
    assert sources == ["a.pdf"]
    assert confidence.label in {"Strongly supported", "Moderately supported", "Weakly supported"}
    assert confidence.score > 0


def test_pdf_out_of_context_confidence_is_zero():
    docs = [UploadedDocument(doc_id="d1", name="a.pdf", text="This paper studies retrieval over scientific documents.")]
    answer, sources, confidence = answer_uploaded_docs("What is the capital of France?", docs, llm=None)
    assert "Out of Scope" in answer
    assert sources == []
    assert confidence.label == "Out of context"
    assert confidence.score == 0.0
