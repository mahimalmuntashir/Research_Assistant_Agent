from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence

from .arxiv_client import ArxivClient
from .citations import citation_entry_from_doi, citations_from_papers
from .db import PaperRepository
from .llm import LLMConfig, ResearchAgentLLM
from .pdf_tools import download_pdf, save_uploaded_pdf
from .retrieval import PaperRetriever
from .schemas import AnswerResult, FolderInfo, Paper, ReviewResult, UploadedDocument
from .summarizer import (
    answer_question,
    answer_uploaded_docs,
    build_comparison_rows,
    build_uploaded_doc_comparison_rows,
    generate_literature_review,
    summarize_abstract,
)
from .utils import make_id, split_sentences, truncate_words


class ResearchPaperAssistantAgent:
    def __init__(self, llm_config: LLMConfig | None = None) -> None:
        self.arxiv = ArxivClient()
        self.repo = PaperRepository()
        self.retriever = PaperRetriever()
        self.retriever.load()
        self.llm = ResearchAgentLLM(llm_config or LLMConfig())

    def search_papers(
        self,
        query: str,
        max_results: int = 10,
        *,
        sort_by: str = "relevance",
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> List[Paper]:
        fetch_limit = max(max_results, 10)
        if year_from or year_to:
            fetch_limit = min(max_results * 6, 100)
        results = self.arxiv.search(query=query, max_results=fetch_limit, sort_by=sort_by)
        filtered = [paper for paper in results if self._paper_in_year_range(paper, year_from, year_to)]
        if sort_by == "latest":
            filtered.sort(key=lambda p: p.published or "", reverse=True)
        return filtered[:max_results]

    def create_folder(self, folder_name: str) -> str:
        folder = self.repo.create_folder(folder_name)
        return folder

    def list_folders(self) -> List[FolderInfo]:
        return self.repo.list_folders()

    def resolve_folder_name(self, folder_name: str | None) -> str:
        cleaned = (folder_name or "").strip()
        if not cleaned:
            return ""
        folders = [folder.name for folder in self.list_folders()]
        if cleaned in folders:
            return cleaned
        lower_map = {name.lower(): name for name in folders}
        if cleaned.lower() in lower_map:
            return lower_map[cleaned.lower()]
        collapsed = cleaned.replace(" ", "").lower()
        for name in folders:
            if name.replace(" ", "").lower() == collapsed:
                return name
        for name in folders:
            lname = name.lower()
            if cleaned.lower() in lname or lname in cleaned.lower():
                return name
        return cleaned

    def save_papers(
        self,
        papers: List[Paper],
        folder_names: List[str] | None = None,
        download_full_text: bool = False,
    ) -> int:
        prepared: List[Paper] = []
        for paper in papers:
            if download_full_text and paper.pdf_url:
                try:
                    local_pdf_path, full_text = download_pdf(paper.pdf_url, paper.paper_id)
                    if full_text:
                        paper.local_pdf_path = local_pdf_path
                        paper.full_text = full_text
                except Exception:
                    pass
            prepared.append(paper)
        count = self.repo.upsert_papers(prepared, folder_names=folder_names)
        self.refresh_index()
        return count

    def import_uploaded_pdfs(self, uploads: Iterable[tuple[str, bytes]], folder_names: List[str] | None = None) -> int:
        papers: List[Paper] = []
        for file_name, file_bytes in uploads:
            local_pdf_path, full_text = save_uploaded_pdf(file_name, file_bytes)
            sentences = split_sentences(full_text)
            abstract = " ".join(sentences[:4]) if sentences else "Uploaded PDF without extractable text."
            papers.append(
                Paper(
                    paper_id=make_id("local"),
                    title=Path(file_name).stem,
                    authors=["Local Upload"],
                    abstract=truncate_words(abstract, 120),
                    published="",
                    updated="",
                    pdf_url="",
                    entry_url="",
                    primary_category="uploaded-pdf",
                    categories=["uploaded-pdf"],
                    query="local-upload",
                    full_text=full_text,
                    local_pdf_path=local_pdf_path,
                    source_type="uploaded-pdf",
                )
            )
        count = self.repo.upsert_papers(papers, folder_names=folder_names)
        self.refresh_index()
        return count

    def get_library(self, folder_name: str | None = None) -> List[Paper]:
        resolved = self.resolve_folder_name(folder_name) if folder_name else folder_name
        return self.repo.list_papers(folder_name=resolved)

    def get_scope_papers(
        self,
        scope: str,
        folder_name: str | None = None,
        paper_ids: Sequence[str] | None = None,
    ) -> List[Paper]:
        if scope == "Folder" and folder_name:
            return self.repo.list_papers(folder_name=self.resolve_folder_name(folder_name))
        papers = self.repo.list_papers()
        if scope == "Selected Papers" and paper_ids:
            selected = set(paper_ids)
            return [paper for paper in papers if paper.paper_id in selected]
        return papers

    def update_paper_folders(self, paper_id: str, folder_names: List[str]) -> None:
        self.repo.update_paper_folders(paper_id, folder_names)

    def delete_paper(self, paper_id: str) -> bool:
        deleted = self.repo.delete_paper(paper_id)
        self.refresh_index()
        return deleted

    def refresh_index(self) -> None:
        papers = self.repo.list_papers()
        self.retriever.build(papers)

    def summarize_paper(self, paper: Paper) -> List[str]:
        return summarize_abstract(paper.abstract)

    def ask_library(
        self,
        question: str,
        scope: str = "Entire Library",
        folder_name: str | None = None,
        paper_ids: Sequence[str] | None = None,
        top_k: int = 6,
    ) -> AnswerResult:
        papers = self.get_scope_papers(scope=scope, folder_name=folder_name, paper_ids=paper_ids)
        ranked = self.retriever.search(question, papers, top_k=top_k)
        answer = answer_question(question, ranked, llm=self.llm)
        evidence_titles = [paper.title for paper, _ in ranked]
        return AnswerResult(answer=answer, evidence_titles=evidence_titles, backend_used=self.llm.backend_name())

    def create_comparison_matrix(
        self,
        fields: Sequence[str],
        scope: str = "Entire Library",
        folder_name: str | None = None,
        paper_ids: Sequence[str] | None = None,
    ) -> List[dict[str, str]]:
        papers = self.get_scope_papers(scope=scope, folder_name=folder_name, paper_ids=paper_ids)
        return build_comparison_rows(papers, fields)

    def create_pdf_comparison_matrix(
        self,
        fields: Sequence[str],
        documents: Sequence[UploadedDocument],
    ) -> List[dict[str, str]]:
        return build_uploaded_doc_comparison_rows(documents, fields)

    def create_literature_review(
        self,
        topic: str,
        scope: str = "Entire Library",
        folder_name: str | None = None,
        paper_ids: Sequence[str] | None = None,
    ) -> ReviewResult:
        papers = self.get_scope_papers(scope=scope, folder_name=folder_name, paper_ids=paper_ids)
        review_text, references = generate_literature_review(topic, papers, llm=self.llm)
        return ReviewResult(review_text=review_text, references=references)

    def answer_pdf_chat(self, question: str, documents: Sequence[UploadedDocument]) -> AnswerResult:
        answer, sources, confidence = answer_uploaded_docs(question, documents, llm=self.llm)
        return AnswerResult(
            answer=answer,
            evidence_titles=sources,
            confidence_label=confidence.label,
            confidence_score=confidence.score,
            confidence_reason=confidence.reason,
            backend_used=self.llm.backend_name(),
        )

    def export_library_csv(self) -> str:
        return str(self.repo.export_csv())

    def create_citation_library(self, library_name: str) -> str:
        return self.repo.create_citation_library(library_name)

    def list_citation_libraries(self):
        return self.repo.list_citation_libraries()

    def import_citations_from_doi(self, library_name: str, doi_inputs: Sequence[str]) -> int:
        entries = [citation_entry_from_doi(value) for value in doi_inputs if str(value).strip()]
        return self.repo.upsert_citations(library_name, entries)

    def import_citations_from_scope(
        self,
        library_name: str,
        scope: str = "Entire Library",
        folder_name: str | None = None,
        paper_ids: Sequence[str] | None = None,
    ) -> int:
        papers = self.get_scope_papers(scope=scope, folder_name=folder_name, paper_ids=paper_ids)
        entries = citations_from_papers(papers)
        return self.repo.upsert_citations(library_name, entries)

    def get_citations(self, library_name: str):
        return self.repo.list_citations(library_name)

    def delete_citation(self, citation_id: int) -> bool:
        return self.repo.delete_citation(citation_id)

    @staticmethod
    def _paper_in_year_range(paper: Paper, year_from: int | None, year_to: int | None) -> bool:
        if not year_from and not year_to:
            return True
        try:
            year = int((paper.published or "")[:4])
        except Exception:
            return True
        if year_from and year < year_from:
            return False
        if year_to and year > year_to:
            return False
        return True
