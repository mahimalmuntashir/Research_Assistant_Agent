from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .llm import ResearchAgentLLM
from .schemas import Paper, UploadedDocument
from .utils import chunk_text, clean_text, dedupe_keep_order, split_paragraphs, split_sentences, truncate_words


COMPARE_FIELDS: Dict[str, List[str]] = {
    "Research Gap": [
        "gap", "underexplored", "few studies", "little attention", "lack of", "limited research",
        "scarce", "unresolved", "open question", "challenge remains", "not yet explored", "missing",
    ],
    "Future Research": [
        "future work", "future research", "further work", "further research", "next step", "extend",
        "should investigate", "could explore", "in future", "follow-up", "remain to be studied",
    ],
    "Limitations": [
        "limitation", "limited", "however", "challenge", "drawback", "constraint", "trade-off",
        "difficult", "cannot", "small sample", "generalization", "restricted", "costly",
    ],
    "Findings": [
        "result", "finding", "we find", "show", "demonstrate", "improve", "outperform", "achieve",
        "evidence", "significant", "observed", "indicate",
    ],
    "Methods Used": [
        "method", "approach", "framework", "model", "architecture", "pipeline", "dataset",
        "experiment", "evaluate", "propose", "use", "benchmark", "training", "retrieval",
    ],
    "Contributions": [
        "contribution", "we propose", "we present", "introduce", "novel", "our work", "main contribution",
        "this paper presents", "we develop",
    ],
    "Objectives": [
        "objective", "aim", "goal", "this paper aims", "we study", "we investigate", "purpose",
        "this work examines",
    ],
    "TL;DR": ["summary"],
}

SIGNAL_METHOD_WORDS = {
    "model", "framework", "approach", "method", "algorithm", "architecture",
    "system", "pipeline", "benchmark", "dataset", "evaluation", "training", "retrieval",
}

SIGNAL_LIMITATION_WORDS = {
    "limitation", "challenge", "future", "however", "although", "cost", "bias",
    "small", "limited", "generalization", "efficiency", "compute", "constraint",
}

PDF_QUERY_ALIASES = {
    "summary": ["summary", "summarize", "summarise", "overview", "brief", "explain", "tldr", "tl;dr"],
    "Research Gap": ["research gap", "gap", "gaps", "underexplored", "missing area"],
    "Future Research": ["future research", "future work", "next work", "next step", "further work"],
    "Limitations": ["limitation", "limitations", "weakness", "weaknesses", "drawback", "drawbacks"],
    "Findings": ["finding", "findings", "result", "results", "outcome", "outcomes"],
    "Methods Used": ["method", "methods", "methodology", "approach", "approaches", "model used", "used method"],
    "Contributions": ["contribution", "contributions", "novelty", "novelties"],
    "Objectives": ["objective", "objectives", "aim", "aims", "goal", "goals", "purpose"],
    "TL;DR": ["tldr", "tl;dr", "short summary", "one line summary"],
}

OUT_OF_CONTEXT_MESSAGE = (
    "## Out of Scope\n"
    "I could not answer that from the uploaded PDF content. Please ask about the loaded document(s) only, "
    "for example: summary, research gap, methods used, findings, limitations, objectives, contributions, or a question that is directly supported by the PDF text."
)

EMAIL_RE = re.compile(r"\b[\w.%-]+@[\w.-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(r"https?://\S+")
DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b")
REPEATED_SPACE_RE = re.compile(r"\s+")


@dataclass
class PDFConfidence:
    label: str
    score: float
    reason: str


@dataclass
class DocumentEvidence:
    doc_name: str
    snippets: List[str]
    best_score: float


def _pdf_confidence_badge(label: str, score: float, reason: str) -> PDFConfidence:
    return PDFConfidence(label=label, score=max(0.0, min(1.0, score)), reason=reason)


def _estimate_dimension_confidence(evidence: Sequence[DocumentEvidence], requested_docs: int) -> PDFConfidence:
    supported_docs = sum(1 for item in evidence if item.snippets)
    best_score = max((item.best_score for item in evidence), default=0.0)
    ratio = supported_docs / max(requested_docs, 1)
    if ratio >= 0.75 and best_score >= 0.12:
        return _pdf_confidence_badge("Strongly supported", 0.9, "Most selected PDFs contain clear supporting passages for this request.")
    if ratio >= 0.35 or best_score >= 0.08:
        return _pdf_confidence_badge("Moderately supported", 0.66, "Some selected PDFs contain relevant evidence, but coverage is incomplete.")
    if supported_docs > 0:
        return _pdf_confidence_badge("Weakly supported", 0.38, "Only limited or low-signal evidence was found in the selected PDFs.")
    return _pdf_confidence_badge("Out of context", 0.0, "The uploaded PDFs do not provide enough relevant evidence for this request.")


def _estimate_qa_confidence(top_score: float, source_count: int) -> PDFConfidence:
    if top_score >= 0.18 and source_count >= 2:
        return _pdf_confidence_badge("Strongly supported", 0.88, "Multiple retrieved PDF passages strongly matched the question.")
    if top_score >= 0.10:
        return _pdf_confidence_badge("Moderately supported", 0.64, "The answer is grounded in relevant PDF passages, but evidence depth is limited.")
    if top_score >= 0.05:
        return _pdf_confidence_badge("Weakly supported", 0.38, "Only a small amount of relevant PDF evidence was retrieved.")
    return _pdf_confidence_badge("Out of context", 0.0, "The retrieved PDF evidence was too weak to support a grounded answer.")


def normalize_source_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r", "\n")
    text = re.sub(r"([A-Za-z])\-\s+([A-Za-z])", r"\1\2", text)
    text = EMAIL_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = DOI_RE.sub(" ", text)
    text = text.replace("\x00", " ")
    text = REPEATED_SPACE_RE.sub(" ", text)
    return clean_text(text)


def summarize_abstract(abstract: str, max_sentences: int = 4) -> List[str]:
    sentences = split_sentences(normalize_source_text(abstract))
    if not sentences:
        return ["No abstract available."]
    selected = [sentence for sentence in sentences if not _is_metadata_sentence(sentence)][:max_sentences]
    if not selected:
        selected = sentences[:max_sentences]
    return [truncate_words(sentence, 40) for sentence in selected]


def paper_text(paper: Paper) -> str:
    return normalize_source_text(f"{paper.title}. {paper.abstract} {paper.full_text}")


def document_text(document: UploadedDocument) -> str:
    return normalize_source_text(f"{document.name}. {document.text}")


def extract_method_keywords(texts: Iterable[str], top_n: int = 12) -> List[str]:
    counter: Counter[str] = Counter()
    for text in texts:
        for token in _tokenize(text):
            if token in SIGNAL_METHOD_WORDS or token.endswith("ing") or token.endswith("tion"):
                counter[token] += 1
    return [word for word, _ in counter.most_common(top_n)]


def extract_limitation_cues(texts: Iterable[str], top_n: int = 8) -> List[str]:
    counter: Counter[str] = Counter()
    for text in texts:
        for token in _tokenize(text):
            if token in SIGNAL_LIMITATION_WORDS:
                counter[token] += 1
    return [word for word, _ in counter.most_common(top_n)]


def extract_dimension_text(text: str, dimension: str, max_items: int = 4, max_words_per_item: int = 42) -> str:
    clean = normalize_source_text(text)
    if not clean:
        return "No text available."
    if dimension == "TL;DR":
        return " • ".join(summarize_abstract(clean, max_sentences=2))

    keywords = [kw.lower() for kw in COMPARE_FIELDS.get(dimension, [])]
    candidates: List[Tuple[int, str]] = []

    for sentence in split_sentences(clean):
        if _is_metadata_sentence(sentence):
            continue
        lowered = sentence.lower()
        score = 0
        for keyword in keywords:
            if keyword in lowered:
                score += 3
        if len(sentence.split()) >= 8:
            score += 1
        if score > 0:
            candidates.append((score, sentence))

    if not candidates:
        for paragraph in split_paragraphs(clean):
            if _is_metadata_sentence(paragraph):
                continue
            lowered = paragraph.lower()
            score = sum(2 for keyword in keywords if keyword in lowered)
            if len(paragraph.split()) >= 10:
                score += 1
            if score > 0:
                candidates.append((score, paragraph))

    if not candidates and dimension == "Methods Used":
        sentences = [s for s in split_sentences(clean) if not _is_metadata_sentence(s)]
        top_sentences = [truncate_words(sentence, max_words_per_item) for sentence in sentences[:3]]
        return " • ".join(top_sentences) if top_sentences else "Not clearly stated."
    if not candidates:
        return "Not clearly stated in the available text."

    selected: List[str] = []
    for _, sentence in sorted(candidates, key=lambda item: item[0], reverse=True):
        snippet = truncate_words(sentence, max_words=max_words_per_item)
        if snippet not in selected:
            selected.append(snippet)
        if len(selected) >= max_items:
            break
    return " • ".join(selected)


def build_comparison_rows(papers: Sequence[Paper], fields: Sequence[str]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for paper in papers:
        row: Dict[str, str] = {
            "Title": paper.title,
            "Folders": ", ".join(paper.folders),
            "Published": paper.published[:10] if paper.published else "",
        }
        source_text = paper.full_text or paper.abstract
        for field in fields:
            row[field] = extract_dimension_text(source_text, field)
        rows.append(row)
    return rows


def build_uploaded_doc_comparison_rows(documents: Sequence[UploadedDocument], fields: Sequence[str]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for doc in documents:
        row: Dict[str, str] = {
            "Document": doc.name,
            "Pages/Text": f"{len(normalize_source_text(doc.text).split())} words",
        }
        for field in fields:
            row[field] = extract_dimension_text(doc.text, field)
        rows.append(row)
    return rows


def answer_question(
    question: str,
    ranked_papers: Sequence[Tuple[Paper, float]],
    llm: ResearchAgentLLM | None = None,
) -> str:
    if not ranked_papers:
        return (
            "I could not find strong evidence in the selected library scope for that question. "
            "Try saving more relevant papers, selecting a different folder, or ask a narrower question."
        )

    if llm and llm.is_available():
        prompt = _build_library_llm_prompt(question, ranked_papers)
        answer = llm.complete(
            _library_system_prompt(),
            prompt,
            temperature=0.15,
            max_tokens=1800,
        )
        if answer:
            return answer

    return _fallback_library_answer(question, ranked_papers)


def generate_literature_review(
    topic: str,
    papers: Sequence[Paper],
    llm: ResearchAgentLLM | None = None,
) -> tuple[str, List[str]]:
    if not papers:
        return (
            "No papers are saved in the local library yet. Save papers first to generate a literature review.",
            [],
        )

    selected = list(papers[:10])
    representative_titles = dedupe_keep_order(p.title for p in selected[:8])

    if llm and llm.is_available():
        evidence_blocks = []
        for paper in selected:
            evidence_blocks.append(
                f"Title: {paper.title}\n"
                f"Abstract: {truncate_words(normalize_source_text(paper.abstract), 180)}\n"
                f"Methods: {extract_dimension_text(paper.full_text or paper.abstract, 'Methods Used', max_items=2)}\n"
                f"Findings: {extract_dimension_text(paper.full_text or paper.abstract, 'Findings', max_items=2)}\n"
                f"Research Gap: {extract_dimension_text(paper.full_text or paper.abstract, 'Research Gap', max_items=2)}\n"
                f"Limitations: {extract_dimension_text(paper.full_text or paper.abstract, 'Limitations', max_items=2)}"
            )
        answer = llm.complete(
            "You are an academic writing assistant. Write a compact but complete literature review with markdown headings.",
            (
                f"Topic: {topic}\n\n"
                "Write sections: Overview, Common Methods, Main Findings, Gaps and Limitations, Future Research, References. "
                "Base the review only on the evidence below and do not invent details. Write complete sentences.\n\n" + "\n\n---\n\n".join(evidence_blocks)
            ),
            temperature=0.2,
            max_tokens=1800,
        )
        if answer:
            return answer, representative_titles

    method_keywords = extract_method_keywords(paper_text(p) for p in selected)
    limitation_keywords = extract_limitation_cues(paper_text(p) for p in selected)

    overview = (
        f"This mini literature review examines the topic '{clean_text(topic)}' using {len(selected)} saved papers. "
        "Across the selected studies, researchers commonly focus on model design, evaluation strategy, dataset usage, and system-level performance trade-offs."
    )
    method_section = "Methods and technical directions: " + (
        ", ".join(method_keywords[:10]) + "." if method_keywords else "The saved abstracts emphasize varied methods without a single dominant pattern."
    )
    evidence_section = "Representative papers include: " + "; ".join(representative_titles) + "."
    gap_section = "Observed gaps and limitations: " + (
        ", ".join(limitation_keywords[:8]) + "." if limitation_keywords else "Many papers do not state limitations explicitly, so manual reading of the full text is recommended."
    )
    next_steps = (
        "Recommended next step: extend this review by comparing datasets, metrics, findings, future work directions, and filling a structured comparison matrix."
    )

    references = [f"- {paper.title}" for paper in selected]
    review = "\n\n".join([
        "## Overview\n" + overview,
        "## Common Methods\n" + method_section,
        "## Representative Evidence\n" + evidence_section,
        "## Gaps and Limitations\n" + gap_section,
        "## Suggested Next Step\n" + next_steps,
        "## References\n" + "\n".join(references),
    ])
    return review, representative_titles


def answer_uploaded_docs(
    question: str,
    documents: Sequence[UploadedDocument],
    llm: ResearchAgentLLM | None = None,
) -> tuple[str, List[str], PDFConfidence]:
    if not documents:
        return "Please upload at least one PDF first.", [], _pdf_confidence_badge("Unknown", 0.0, "No PDFs are loaded.")

    normalized_question = clean_text(question)
    if not normalized_question:
        return "Please type a PDF-related question or request, such as 'summarize', 'research gap', or 'methods used'.", [], _pdf_confidence_badge("Unknown", 0.0, "No question was provided.")

    intent = _detect_pdf_intent(normalized_question)
    if intent:
        evidence = _collect_pdf_evidence(documents, _intent_query(intent), per_doc=3, top_k=12, intent=intent)
        confidence = _estimate_dimension_confidence(evidence, len(documents))
        if confidence.label == "Out of context":
            return OUT_OF_CONTEXT_MESSAGE, [], confidence
        if llm and llm.is_available():
            answer = llm.complete(
                _pdf_system_prompt(),
                _build_pdf_dimension_prompt(normalized_question, evidence, intent),
                temperature=0.15,
                max_tokens=1800,
            )
            if answer:
                return answer, [item.doc_name for item in evidence], confidence
        return _fallback_pdf_dimension_answer(normalized_question, evidence, intent), [item.doc_name for item in evidence], confidence

    evidence = _collect_pdf_evidence(documents, normalized_question, per_doc=4, top_k=14)
    if not evidence:
        return OUT_OF_CONTEXT_MESSAGE, [], _pdf_confidence_badge("Out of context", 0.0, "No relevant passages were retrieved from the selected PDFs.")

    top_score = max((item.best_score for item in evidence), default=0.0)
    confidence = _estimate_qa_confidence(top_score, len(evidence))
    if confidence.label == "Out of context":
        return OUT_OF_CONTEXT_MESSAGE, [], confidence

    if llm and llm.is_available():
        answer = llm.complete(
            _pdf_system_prompt(),
            _build_pdf_qa_prompt(normalized_question, evidence),
            temperature=0.15,
            max_tokens=1800,
        )
        if answer:
            return answer, [item.doc_name for item in evidence], confidence

    source_to_chunks = {item.doc_name: item.snippets for item in evidence}
    ordered_sources = [item.doc_name for item in evidence]
    return _fallback_pdf_qa_answer(normalized_question, ordered_sources, source_to_chunks), ordered_sources, confidence


def _detect_pdf_intent(question: str) -> str | None:
    lowered = question.lower().strip()
    for alias in PDF_QUERY_ALIASES["summary"]:
        if lowered == alias or lowered.startswith(alias + " "):
            return "summary"
    for field, aliases in PDF_QUERY_ALIASES.items():
        if field == "summary":
            continue
        if lowered == field.lower() or any(alias in lowered for alias in aliases):
            return field
    if len(lowered.split()) <= 4:
        compact = lowered.replace("-", " ")
        for field in ("Research Gap", "Future Research", "Limitations", "Findings", "Methods Used", "Contributions", "Objectives", "TL;DR"):
            if field.lower() in compact:
                return field
    return None


def _intent_query(intent: str) -> str:
    if intent == "summary":
        return "abstract introduction purpose method result conclusion contribution summary"
    return " ".join(COMPARE_FIELDS.get(intent, [])) + f" {intent}"


def _collect_pdf_evidence(
    documents: Sequence[UploadedDocument],
    query: str,
    *,
    per_doc: int = 3,
    top_k: int = 10,
    intent: str | None = None,
) -> List[DocumentEvidence]:
    from .retrieval import PaperRetriever  # local import to avoid cycles

    evidence: List[DocumentEvidence] = []
    for doc in documents:
        cleaned_doc_text = normalize_source_text(doc.text)
        chunks = [normalize_source_text(chunk) for chunk in (doc.chunks or chunk_text(cleaned_doc_text))]
        chunks = [chunk for chunk in chunks if chunk and len(chunk.split()) >= 12]
        if not chunks and cleaned_doc_text:
            chunks = [cleaned_doc_text]
        if not chunks:
            continue
        if intent == "summary":
            selected_snippets = chunks[: min(per_doc, len(chunks))]
            evidence.append(DocumentEvidence(doc_name=doc.name, snippets=[truncate_words(s, 120) for s in selected_snippets], best_score=0.12 if selected_snippets else 0.0))
            continue
        ranked = PaperRetriever.search_texts(query, chunks, top_k=min(top_k, len(chunks)))
        snippets: List[str] = []
        best_score = 0.0
        for chunk, score in ranked:
            if score > best_score:
                best_score = score
            if score < 0.04:
                continue
            snippet = truncate_words(chunk, 120)
            if snippet not in snippets:
                snippets.append(snippet)
            if len(snippets) >= per_doc:
                break
        if snippets:
            evidence.append(DocumentEvidence(doc_name=doc.name, snippets=snippets, best_score=best_score))
    evidence.sort(key=lambda item: item.best_score, reverse=True)
    return evidence


def _build_pdf_dimension_prompt(question: str, evidence: Sequence[DocumentEvidence], intent: str) -> str:
    requested = "summary" if intent == "summary" else intent
    blocks = []
    for item in evidence[:6]:
        blocks.append(
            f"Document: {item.doc_name}\n"
            f"Evidence snippets:\n- " + "\n- ".join(item.snippets)
        )
    return (
        f"User request: {question}\n"
        f"Requested output: {requested}.\n\n"
        "Read the PDF-grounded evidence carefully before answering. Use only the evidence below. "
        "If the evidence does not support the request, say it is out of context. "
        "Write a complete markdown answer with these sections: Direct Answer, Evidence by Document, Cross-Document Synthesis, Caveats.\n\n"
        + "\n\n---\n\n".join(blocks)
    )


def _build_pdf_qa_prompt(question: str, evidence: Sequence[DocumentEvidence]) -> str:
    blocks = []
    for item in evidence[:6]:
        blocks.append(
            f"Document: {item.doc_name}\n"
            f"Evidence snippets:\n- " + "\n- ".join(item.snippets)
        )
    return (
        f"Question: {question}\n\n"
        "Answer using only the retrieved PDF evidence below. First read the evidence, then write a grounded answer. "
        "If the question cannot be answered from this evidence, say that it is out of context. "
        "Write a complete markdown answer with these sections: Direct Answer, Evidence by Document, Cross-Document Synthesis, Caveats. "
        "Prefer full paragraphs instead of a few incomplete bullets.\n\n"
        + "\n\n---\n\n".join(blocks)
    )


def _fallback_pdf_dimension_answer(question: str, evidence: Sequence[DocumentEvidence], intent: str) -> str:
    heading = "Summary" if intent == "summary" else intent
    lines = [f"## Direct Answer\nBelow is a PDF-grounded answer for: '{clean_text(question)}'."]
    bullets: List[str] = []
    for item in evidence[:6]:
        joined = " ".join(item.snippets[:2])
        bullets.append(f"- **{item.doc_name}**: {joined}")
    lines.append(f"## {heading}\n" + "\n".join(bullets))
    if len(evidence) > 1:
        lines.append("## Cross-Document Synthesis\n" + _build_pdf_cross_doc_synthesis_from_evidence(evidence, intent))
    lines.append("## Caveats\nThis answer uses only the uploaded PDF evidence. If a requested detail is not clearly stated in the document, the agent should treat it as unavailable rather than inventing it.")
    return "\n\n".join(lines)


def _build_pdf_cross_doc_synthesis_from_evidence(evidence: Sequence[DocumentEvidence], intent: str) -> str:
    snippets = []
    for item in evidence[:6]:
        snippets.extend(item.snippets[:1])
    snippets = [snippet for snippet in snippets if snippet and snippet != "Not clearly stated in the available text."]
    if not snippets:
        return f"The selected PDFs do not state {intent.lower()} clearly enough for a reliable cross-document synthesis."
    if intent == "summary":
        return "Across the selected PDFs, the main recurring themes involve the following evidence: " + " | ".join(snippets[:5])
    return "Across the selected PDFs, the most consistent signals are: " + " | ".join(snippets[:5])


def _fallback_pdf_qa_answer(question: str, ordered_sources: Sequence[str], source_to_chunks: Dict[str, List[str]]) -> str:
    lines: List[str] = [f"## Direct Answer\nBelow is a PDF-grounded answer for: '{clean_text(question)}'."]
    evidence_blocks = []
    for source in ordered_sources[:5]:
        joined = " ".join(source_to_chunks.get(source, [])[:3])
        evidence_blocks.append(f"### {source}\n{truncate_words(joined, 220)}")
    lines.append("## Evidence by Document\n" + "\n\n".join(evidence_blocks))
    lines.append("## Cross-Document Synthesis\nThe answer above is based only on the most relevant retrieved passages from the loaded PDFs. It should be treated as grounded in those passages, not as general outside knowledge.")
    lines.append("## Caveats\nIf you ask about a topic that is not discussed in the PDFs, the correct behavior is to say that it is out of context.")
    return "\n\n".join(lines)


def _fallback_library_answer(question: str, ranked_papers: Sequence[Tuple[Paper, float]]) -> str:
    normalized_question = clean_text(question).lower()
    preferred_field = _question_to_field(normalized_question)

    lines: List[str] = [
        f"## Direct Answer\nBelow is a fuller answer to: '{clean_text(question)}' based on the most relevant papers in your selected scope."
    ]

    if preferred_field:
        synth_items = []
        for paper, _ in ranked_papers[:5]:
            synth_items.append(
                f"- **{paper.title}**: {extract_dimension_text(paper.full_text or paper.abstract, preferred_field, max_items=2)}"
            )
        lines.append(f"## {preferred_field}\n" + "\n".join(synth_items))
    else:
        summary_items = []
        for paper, score in ranked_papers[:5]:
            methods = extract_dimension_text(paper.full_text or paper.abstract, "Methods Used", max_items=1)
            findings = extract_dimension_text(paper.full_text or paper.abstract, "Findings", max_items=1)
            limitations = extract_dimension_text(paper.full_text or paper.abstract, "Limitations", max_items=1)
            summary_items.append(
                f"- **{paper.title}** (relevance {score:.2f})\n"
                f"  - Methods: {methods}\n"
                f"  - Findings: {findings}\n"
                f"  - Limitations: {limitations}"
            )
        lines.append("## Evidence by Paper\n" + "\n".join(summary_items))

    methods = extract_method_keywords(paper_text(paper) for paper, _ in ranked_papers[:6])
    gaps = extract_limitation_cues(paper_text(paper) for paper, _ in ranked_papers[:6])
    if methods:
        lines.append("## Common Method Signals\n" + ", ".join(methods[:10]) + ".")
    if gaps:
        lines.append("## Common Limitation Signals\n" + ", ".join(gaps[:8]) + ".")

    evidence_titles = [f"- {paper.title}" for paper, _ in ranked_papers[:8]]
    lines.append("## Evidence Papers\n" + "\n".join(evidence_titles))
    lines.append(
        "## Note\nThis is the extractive fallback mode. If the NVIDIA model or fallback local model is available, the app can produce much more complete synthesized answers automatically."
    )
    return "\n\n".join(lines)


def _question_to_field(question: str) -> str | None:
    for field, keywords in COMPARE_FIELDS.items():
        if field == "TL;DR":
            continue
        if any(keyword in question for keyword in keywords):
            return field
    return None


def _library_system_prompt() -> str:
    return (
        "You are a careful academic synthesis assistant. "
        "Use only the evidence given to you. Do not invent facts. "
        "Write complete answers in markdown with these sections when relevant: Direct Answer, Evidence by Paper, Cross-Paper Synthesis, Caveats. "
        "Be explicit when evidence is weak or missing."
    )


def _pdf_system_prompt() -> str:
    return (
        "You answer questions over uploaded PDFs. "
        "Use only the supplied evidence snippets and never rely on outside knowledge. "
        "Read the snippets first, then answer. "
        "If the question is not answerable from the PDF evidence, you must clearly say that it is out of scope or out of context. "
        "Write complete answers in markdown and mention the source document names."
    )


def _build_library_llm_prompt(question: str, ranked_papers: Sequence[Tuple[Paper, float]]) -> str:
    blocks = []
    for paper, score in ranked_papers[:6]:
        blocks.append(
            f"Title: {paper.title}\n"
            f"Relevance: {score:.3f}\n"
            f"Published: {paper.published[:10] if paper.published else 'unknown'}\n"
            f"Methods Used: {extract_dimension_text(paper.full_text or paper.abstract, 'Methods Used', max_items=2)}\n"
            f"Findings: {extract_dimension_text(paper.full_text or paper.abstract, 'Findings', max_items=2)}\n"
            f"Research Gap: {extract_dimension_text(paper.full_text or paper.abstract, 'Research Gap', max_items=2)}\n"
            f"Future Research: {extract_dimension_text(paper.full_text or paper.abstract, 'Future Research', max_items=2)}\n"
            f"Limitations: {extract_dimension_text(paper.full_text or paper.abstract, 'Limitations', max_items=2)}\n"
            f"Abstract Snippet: {truncate_words(normalize_source_text(paper.abstract), 160)}"
        )
    return (
        f"Question: {question}\n\n"
        "Answer the question using only the evidence below. The answer must be complete, not a few short bullets. "
        "Prefer 250 to 500 words when the evidence supports it. "
        "If the user asks about research gap, limitations, findings, methods, or future research, compare across papers explicitly.\n\n"
        + "\n\n---\n\n".join(blocks)
    )


def _is_metadata_sentence(sentence: str) -> bool:
    lowered = sentence.lower().strip()
    if not lowered:
        return True
    if "@" in lowered:
        return True
    if lowered.startswith("keywords") or lowered.startswith("authors") or lowered.startswith("affiliation"):
        return True
    if sum(ch.isdigit() for ch in lowered) > 16 and len(lowered.split()) < 18:
        return True
    if lowered.count(";") >= 3 and len(lowered.split()) < 20:
        return True
    return False


def _tokenize(text: str) -> List[str]:
    lowered = normalize_source_text(text).lower()
    tokens = []
    for raw in lowered.split():
        token = "".join(ch for ch in raw if ch.isalpha())
        if len(token) < 3:
            continue
        if token in ENGLISH_STOP_WORDS:
            continue
        tokens.append(token)
    return tokens
