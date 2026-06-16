from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Any, List, Sequence

import pandas as pd

FIELD_SYNONYMS = {
    "research gap": "Research Gap",
    "gap": "Research Gap",
    "future research": "Future Research",
    "future work": "Future Research",
    "limitations": "Limitations",
    "limitation": "Limitations",
    "findings": "Findings",
    "finding": "Findings",
    "methods used": "Methods Used",
    "used method": "Methods Used",
    "used methods": "Methods Used",
    "method used": "Methods Used",
    "methods": "Methods Used",
    "method": "Methods Used",
    "contributions": "Contributions",
    "contribution": "Contributions",
    "objectives": "Objectives",
    "objective": "Objectives",
    "tldr": "TL;DR",
    "tl;dr": "TL;DR",
    "summary": "TL;DR",
}

DEFAULT_COMPARISON_FIELDS = ["Research Gap", "Limitations", "Findings", "Methods Used"]
ILLEGAL_XLSX_CHARS_RE = re.compile(r"[\x00-\x08\x0B-\x0C\x0E-\x1F]")
MAX_XLSX_CELL_CHARS = 30000


class AgentTaskError(ValueError):
    pass


@dataclass
class ParsedTask:
    task_type: str
    query: str = ""
    folder_name: str = ""
    max_results: int = 10
    sort_by: str = "relevance"
    year_from: int | None = None
    year_to: int | None = None
    fields: List[str] = field(default_factory=list)
    output_format: str = "csv"
    topic: str = ""


@dataclass
class AgentTaskResult:
    task_type: str
    summary: str
    details: List[str] = field(default_factory=list)
    rows: List[dict[str, str]] = field(default_factory=list)
    csv_bytes: bytes | None = None
    xlsx_bytes: bytes | None = None
    markdown_bytes: bytes | None = None
    filename_stem: str = "agent_task_output"


def normalize_fields(fields: Sequence[str]) -> List[str]:
    cleaned: List[str] = []
    for field in fields:
        key = field.strip().lower()
        if key in FIELD_SYNONYMS:
            canonical = FIELD_SYNONYMS[key]
            if canonical not in cleaned:
                cleaned.append(canonical)
        else:
            for synonym, canonical in FIELD_SYNONYMS.items():
                if synonym in key and canonical not in cleaned:
                    cleaned.append(canonical)
    return cleaned


def clean_export_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = ILLEGAL_XLSX_CHARS_RE.sub(" ", text)
    if len(text) > MAX_XLSX_CELL_CHARS:
        text = text[:MAX_XLSX_CELL_CHARS].rstrip() + "..."
    return text


def sanitize_rows(rows: Sequence[dict[str, Any]]) -> List[dict[str, str]]:
    cleaned_rows: List[dict[str, str]] = []
    for row in rows:
        cleaned_rows.append({str(key): clean_export_text(value) for key, value in row.items()})
    return cleaned_rows


def _extract_folder_name(text: str) -> str:
    patterns = [
        r"(?:save(?: it| them)? to(?: the)? library in|from(?: the)? library|from)\s+([A-Za-z0-9_\- ]+?)\s+folder\b",
        r"folder\s+named\s+([A-Za-z0-9_\- ]+?)\b",
        r"in\s+([A-Za-z0-9_\- ]+?)\s+folder\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(" .,:;")
    return ""


def _extract_year_range(text: str) -> tuple[int | None, int | None]:
    between_match = re.search(r"between\s+(20\d{2})\s+(?:and|to)\s+(20\d{2})", text, flags=re.IGNORECASE)
    if between_match:
        return int(between_match.group(1)), int(between_match.group(2))
    from_to_match = re.search(r"from\s+(20\d{2})\s+to\s+(20\d{2})", text, flags=re.IGNORECASE)
    if from_to_match:
        return int(from_to_match.group(1)), int(from_to_match.group(2))
    return None, None


def _extract_count(text: str) -> int:
    match = re.search(r"search for\s+(\d+)", text, flags=re.IGNORECASE)
    if match:
        return max(1, min(int(match.group(1)), 50))
    return 10


def _extract_query(text: str) -> str:
    match = re.search(r"search for\s+(?:\d+\s+)?(.+?)\s+papers?\b", text, flags=re.IGNORECASE)
    if not match:
        return ""
    query = match.group(1)
    query = re.sub(r"\b(recent|latest)\b", "", query, flags=re.IGNORECASE)
    query = re.sub(r"\bfrom\s+20\d{2}\s+to\s+20\d{2}\b", "", query, flags=re.IGNORECASE)
    query = re.sub(r"\bbetween\s+20\d{2}\s+(?:and|to)\s+20\d{2}\b", "", query, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", query).strip(" .,")


def _extract_field_block(text: str) -> List[str]:
    fields: List[str] = []
    paren = re.search(r"comparison\s*\((.*?)\)", text, flags=re.IGNORECASE)
    if paren:
        fields.extend([part.strip() for part in re.split(r",|/", paren.group(1)) if part.strip()])
    for synonym, canonical in FIELD_SYNONYMS.items():
        if re.search(rf"\b{re.escape(synonym)}\b", text, flags=re.IGNORECASE):
            fields.append(canonical)
    normalized = normalize_fields(fields)
    return normalized or list(DEFAULT_COMPARISON_FIELDS)


def parse_task_prompt(prompt: str) -> ParsedTask:
    text = (prompt or "").strip()
    if not text:
        raise AgentTaskError("Please enter a task prompt.")

    lower = text.lower()
    folder_name = _extract_folder_name(text)
    year_from, year_to = _extract_year_range(text)

    if "search for" in lower and "save" in lower:
        query = _extract_query(text)
        if not query:
            raise AgentTaskError("I could not detect the search topic in your prompt.")
        if not folder_name:
            raise AgentTaskError("Please mention which folder to save the papers into.")
        return ParsedTask(
            task_type="search_save",
            query=query,
            folder_name=folder_name,
            max_results=_extract_count(text),
            sort_by="latest" if any(token in lower for token in ["recent", "latest"]) else "relevance",
            year_from=year_from,
            year_to=year_to,
        )

    if "comparison" in lower and any(token in lower for token in ["csv", "excel", "xlsx"]):
        if not folder_name:
            raise AgentTaskError("Please mention which folder should be compared.")
        output_format = "both" if ("csv" in lower and any(token in lower for token in ["excel", "xlsx"])) else ("excel" if any(token in lower for token in ["excel", "xlsx"]) else "csv")
        return ParsedTask(
            task_type="comparison_export",
            folder_name=folder_name,
            fields=_extract_field_block(text),
            output_format=output_format,
        )

    if any(token in lower for token in ["literature review", "review report", "review"]) and any(token in lower for token in ["download", "save"]):
        topic_match = re.search(r"(?:on|about)\s+(.+?)\s+from\s+(?:the\s+library\s+)?[A-Za-z0-9_\- ]+\s+folder", text, flags=re.IGNORECASE)
        topic = topic_match.group(1).strip(" ,.") if topic_match else ""
        if not folder_name:
            raise AgentTaskError("Please mention which folder should be used for the review.")
        return ParsedTask(
            task_type="literature_review_export",
            folder_name=folder_name,
            topic=topic or folder_name,
        )

    raise AgentTaskError(
        "I understood the app as an agent task runner, but this prompt does not match the supported task patterns yet. "
        "Try one of the example prompts shown in the Agent Tasks tab."
    )


def dataframe_to_csv_bytes(rows: Sequence[dict[str, Any]]) -> bytes:
    return pd.DataFrame(sanitize_rows(rows)).to_csv(index=False).encode("utf-8")


def dataframe_to_excel_bytes(rows: Sequence[dict[str, Any]], sheet_name: str = "Comparison") -> bytes:
    buffer = io.BytesIO()
    safe_rows = sanitize_rows(rows)
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame(safe_rows).to_excel(writer, index=False, sheet_name=sheet_name[:31])
    buffer.seek(0)
    return buffer.read()


def markdown_bytes(text: str) -> bytes:
    return clean_export_text(text).encode("utf-8")


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", name.strip())
    return cleaned.strip("_") or "agent_task_output"


def run_agent_task(agent, prompt: str) -> AgentTaskResult:
    task = parse_task_prompt(prompt)

    if task.task_type == "search_save":
        folder_name = agent.create_folder(task.folder_name)
        papers = agent.search_papers(
            query=task.query,
            max_results=task.max_results,
            sort_by=task.sort_by,
            year_from=task.year_from,
            year_to=task.year_to,
        )
        saved_count = agent.save_papers(papers, folder_names=[folder_name], download_full_text=True)
        details = [clean_export_text(getattr(paper, "title", "Untitled paper")) for paper in papers[: min(10, len(papers))]]
        sort_label = "latest-first" if task.sort_by == "latest" else "relevance"
        summary = f"Saved {saved_count} paper(s) for '{task.query}' into the '{folder_name}' folder using {sort_label} search."
        return AgentTaskResult(
            task_type=task.task_type,
            summary=summary,
            details=details,
            filename_stem=f"saved_{_safe_filename(folder_name)}_{_safe_filename(task.query)}",
        )

    if task.task_type == "comparison_export":
        resolved_folder = agent.resolve_folder_name(task.folder_name) if hasattr(agent, 'resolve_folder_name') else task.folder_name
        raw_rows = agent.create_comparison_matrix(task.fields, scope="Folder", folder_name=resolved_folder)
        rows = sanitize_rows(raw_rows)
        if not rows:
            raise AgentTaskError(f"No papers were found in the '{resolved_folder}' folder.")
        csv_bytes = dataframe_to_csv_bytes(rows) if task.output_format in {"csv", "both"} else None
        xlsx_bytes = dataframe_to_excel_bytes(rows) if task.output_format in {"excel", "both"} else None
        summary = f"Built a comparison matrix for {len(rows)} paper(s) in the '{resolved_folder}' folder using: " + ", ".join(task.fields) + "."
        return AgentTaskResult(
            task_type=task.task_type,
            summary=summary,
            rows=rows,
            csv_bytes=csv_bytes,
            xlsx_bytes=xlsx_bytes,
            filename_stem=f"comparison_{_safe_filename(resolved_folder)}",
        )

    if task.task_type == "literature_review_export":
        resolved_folder = agent.resolve_folder_name(task.folder_name) if hasattr(agent, 'resolve_folder_name') else task.folder_name
        review = agent.create_literature_review(task.topic, scope="Folder", folder_name=resolved_folder)
        summary = f"Generated a literature review for the '{resolved_folder}' folder on the topic '{task.topic}'."
        return AgentTaskResult(
            task_type=task.task_type,
            summary=summary,
            details=[clean_export_text(item) for item in review.references],
            markdown_bytes=markdown_bytes(review.review_text),
            filename_stem=f"literature_review_{_safe_filename(resolved_folder)}",
        )

    raise AgentTaskError("Unsupported task type.")
