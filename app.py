from __future__ import annotations

from datetime import datetime
from html import escape
from typing import List

import streamlit as st

from src.agent import ResearchPaperAssistantAgent
from src.citations import STYLE_OPTIONS, STYLE_TO_ATTR, render_bibliography
from src.config import settings
from src.llm import LLMConfig
from src.schemas import Paper, UploadedDocument
from src.summarizer import COMPARE_FIELDS, extract_dimension_text
from src.task_runner import (
    AgentTaskError,
    AgentTaskResult,
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    run_agent_task,
    sanitize_rows,
)
from src.utils import chunk_text, make_id, safe_join, truncate_words

st.set_page_config(page_title="Research Paper Assistant Agent", page_icon="📚", layout="wide")

APP_CSS = """
<style>
.block-container {padding-top: 1rem; max-width: 1450px;}
section[data-testid="stSidebar"] {display: none;}

/* Stronger navigation tabs */
div[data-baseweb="tab-list"] {
  gap: 0.55rem;
  background: linear-gradient(135deg, rgba(12, 20, 41, 0.95), rgba(23, 35, 67, 0.92));
  border: 1px solid rgba(135, 180, 255, 0.28);
  border-radius: 18px;
  padding: 0.55rem 0.7rem;
  margin: 0.2rem 0 1.1rem 0;
  box-shadow: 0 14px 36px rgba(0, 0, 0, 0.28);
}
button[data-baseweb="tab"] {
  height: auto !important;
  min-height: 48px;
  padding: 0.8rem 1rem !important;
  border-radius: 14px !important;
  background: rgba(255, 255, 255, 0.04) !important;
  border: 1px solid rgba(255, 255, 255, 0.08) !important;
  font-size: 1rem !important;
  font-weight: 700 !important;
  color: #dfe8ff !important;
}
button[data-baseweb="tab"]:hover {
  background: rgba(255, 255, 255, 0.10) !important;
  color: white !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  background: linear-gradient(135deg, rgba(255, 92, 104, 0.95), rgba(255, 119, 126, 0.92)) !important;
  color: white !important;
  border-color: rgba(255,255,255,0.18) !important;
  box-shadow: 0 10px 24px rgba(255, 82, 82, 0.25);
}
.nav-label {
  font-size: 0.95rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #a8c7ff;
  margin-top: 0.4rem;
}

/* Text wrapping */
div[data-testid="stMarkdownContainer"] p,
div[data-testid="stMarkdownContainer"] li,
div[data-testid="stMarkdownContainer"] span,
div[data-testid="stMarkdownContainer"] code,
div[data-testid="stMarkdownContainer"] h1,
div[data-testid="stMarkdownContainer"] h2,
div[data-testid="stMarkdownContainer"] h3,
div[data-testid="stMarkdownContainer"] h4,
div[data-testid="stText"],
div[data-testid="stDataFrame"] div,
[data-testid="stTable"] {
  overflow-wrap: anywhere !important;
  word-break: break-word !important;
}

.matrix-wrap {overflow-x: auto; width: 100%; margin-top: .55rem;}
.matrix-table {width: 100%; border-collapse: collapse; table-layout: fixed;}
.matrix-table th, .matrix-table td {
  border: 1px solid rgba(250,250,250,.12);
  padding: 10px;
  text-align: left;
  vertical-align: top;
}
.matrix-table th {
  background: rgba(255,255,255,.06);
  position: sticky;
  top: 0;
  z-index: 1;
}
.matrix-cell {
  white-space: normal !important;
  word-break: break-word !important;
  overflow-wrap: anywhere !important;
  line-height: 1.48;
  min-width: 0;
}
.answer-box {
  border: 1px solid rgba(250,250,250,.12);
  border-radius: 12px;
  padding: 14px 16px;
  background: rgba(255,255,255,.02);
}
.helper-note {font-size: .92rem; opacity: .95;}
.task-card {
  border: 1px solid rgba(135, 180, 255, 0.18);
  border-radius: 16px;
  padding: 0.9rem;
  background: rgba(255, 255, 255, 0.03);
  min-height: 180px;
}
.task-card h4 {margin: 0 0 .55rem 0;}
.small-muted {font-size: .9rem; opacity: .85;}
.confidence-row {display:flex; align-items:center; gap:.6rem; margin:.35rem 0 .55rem 0;}
.confidence-badge {display:inline-flex; align-items:center; padding:.28rem .7rem; border-radius:999px; font-size:.82rem; font-weight:800; letter-spacing:.01em; border:1px solid transparent;}
.confidence-strong {background: rgba(40, 200, 120, 0.16); color: #b6ffd6; border-color: rgba(40, 200, 120, 0.35);}
.confidence-medium {background: rgba(255, 196, 0, 0.14); color: #ffe9a6; border-color: rgba(255, 196, 0, 0.30);}
.confidence-weak {background: rgba(255, 125, 69, 0.15); color: #ffd0b8; border-color: rgba(255, 125, 69, 0.28);}
.confidence-none {background: rgba(255, 82, 82, 0.16); color: #ffc4c4; border-color: rgba(255, 82, 82, 0.32);}
.confidence-note {font-size:.88rem; opacity:.9;}
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)


AVAILABLE_MODELS = [
    "z-ai/glm-5.1",
    "z-ai/glm-4.7",
    "google/gemma-4-31b-it",
    "deepseek-ai/deepseek-v4-pro",
]

MODEL_HELP = {
    "z-ai/glm-5.1": "Best default balance for research-agent quality, longer reasoning, and dependable synthesis.",
    "z-ai/glm-4.7": "Usually a bit lighter and faster than GLM-5.1, with slightly lower synthesis depth.",
    "google/gemma-4-31b-it": "Strong instruction-following and quality, but can be slower and more expensive depending on availability.",
    "deepseek-ai/deepseek-v4-pro": "Good for deeper reasoning and technical answers, but often slower than the fastest options.",
}


def init_state() -> None:
    defaults = {
        "search_results": [],
        "selected_to_save": {},
        "matrix_fields": [],
        "pdf_matrix_fields": [],
        "pdf_chat_docs": [],
        "pdf_chat_history": [],
        "last_library_answer": None,
        "last_library_sources": [],
        "last_library_backend": "",
        "last_review": None,
        "last_review_refs": [],
        "agent_task_prompt": "",
        "last_task_result": None,
        "last_task_error": None,
        "selected_model": settings.nvidia_model if settings.nvidia_model in AVAILABLE_MODELS else "z-ai/glm-5.1",
        "citation_style": "APA 7th edition",
        "last_citation_message": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def build_agent(selected_model: str) -> ResearchPaperAssistantAgent:
    return ResearchPaperAssistantAgent(
        LLMConfig(
            nvidia_enabled=settings.nvidia_llm_enabled,
            nvidia_api_key=settings.nvidia_api_key,
            nvidia_base_url=settings.nvidia_base_url,
            nvidia_model=selected_model,
            nvidia_timeout=settings.nvidia_timeout,
            nvidia_max_tokens=settings.nvidia_max_tokens,
            nvidia_temperature=settings.nvidia_temperature,
            local_enabled=settings.local_llm_enabled,
            local_model=settings.local_llm_model,
            local_timeout=settings.local_llm_timeout,
            local_max_new_tokens=settings.local_llm_max_new_tokens,
            local_temperature=settings.local_llm_temperature,
            hf_token=settings.hf_token,
        )
    )


init_state()

st.title("📚 Research Assistant Agent")
st.caption(
    "Core workflow: collect papers, organize them into a library, compare them through structured evidence extraction, and synthesize research insights."
)
model_col1, model_col2 = st.columns([2.2, 3.8])
with model_col1:
    selected_model = st.selectbox(
        "Answer model",
        options=AVAILABLE_MODELS,
        index=AVAILABLE_MODELS.index(st.session_state.selected_model) if st.session_state.selected_model in AVAILABLE_MODELS else 0,
        help="Choose the first-priority NVIDIA model for synthesis and agent tasks. If the API fails, the app still falls back to the local model and then extractive mode.",
    )
    st.session_state.selected_model = selected_model

agent = build_agent(st.session_state.selected_model)

with model_col2:
    st.info(
        f"Active answer model: {st.session_state.selected_model}\n\nSynthesis engine priority: {agent.llm.backend_name()}",
        icon="🤖",
    )

# st.markdown(
#     "<div class='helper-note'>Tip: the navigation bar is now highlighted, the top model selector lets you switch the first-priority NVIDIA model, forms support Enter-to-submit for single-line inputs, and the Agent Tasks tab can execute multi-step actions for you.</div>",
#     unsafe_allow_html=True,
# )
# st.markdown("<div class='nav-label'>Main navigation</div>", unsafe_allow_html=True)

search_tab, library_tab, ask_tab, tasks_tab, review_tab, pdf_tab, cite_tab = st.tabs(
    ["Search Papers", "My Library", "Ask Library", "Agent Tasks", "Literature Review", "Chat PDF", "Citations"]
)


def _render_html_table(rows: list[dict[str, str]]) -> str:
    if not rows:
        return ""
    columns = list(rows[0].keys())
    parts = ["<div class='matrix-wrap'><table class='matrix-table'><thead><tr>"]
    for column in columns:
        parts.append(f"<th><div class='matrix-cell'>{escape(str(column))}</div></th>")
    parts.append("</tr></thead><tbody>")
    for row in rows:
        parts.append("<tr>")
        for column in columns:
            value = str(row.get(column, "") or "")
            value = escape(value).replace("\n", "<br>")
            parts.append(f"<td><div class='matrix-cell'>{value}</div></td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)



def render_matrix(rows: list[dict[str, str]], filename_stem: str, download_key: str) -> None:
    if not rows:
        st.info("No rows available for the current selection.")
        return
    safe_rows = sanitize_rows(rows)
    st.markdown(_render_html_table(safe_rows), unsafe_allow_html=True)
    csv_bytes = dataframe_to_csv_bytes(safe_rows)
    xlsx_bytes = dataframe_to_excel_bytes(safe_rows)
    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            "Download comparison CSV",
            data=csv_bytes,
            file_name=f"{filename_stem}.csv",
            mime="text/csv",
            key=f"{download_key}_csv",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            "Download comparison Excel",
            data=xlsx_bytes,
            file_name=f"{filename_stem}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"{download_key}_xlsx",
            use_container_width=True,
        )



def render_answer(answer: str) -> None:
    with st.container(border=True):
        st.markdown(answer)


def render_confidence_badge(label: str, score: float, reason: str = "") -> None:
    lowered = (label or "").lower()
    css_class = "confidence-medium"
    if "strong" in lowered:
        css_class = "confidence-strong"
    elif "weak" in lowered:
        css_class = "confidence-weak"
    elif "out of context" in lowered or "unknown" in lowered:
        css_class = "confidence-none"
    pct = int(max(0.0, min(1.0, score)) * 100)
    reason_html = f"<span class='confidence-note'>{escape(reason)}</span>" if reason else ""
    st.markdown(
        f"<div class='confidence-row'><span class='confidence-badge {css_class}'>Confidence: {escape(label)} · {pct}%</span>{reason_html}</div>",
        unsafe_allow_html=True,
    )


def render_task_result(task_result: AgentTaskResult) -> None:
    st.success(task_result.summary)
    if task_result.details:
        st.write("**Task details:**")
        for item in task_result.details:
            st.markdown(f"- {item}")
    if task_result.rows:
        st.markdown("#### Generated output")
        render_matrix(task_result.rows, task_result.filename_stem, f"task_{task_result.filename_stem}")
    if task_result.markdown_bytes:
        st.download_button(
            "Download literature review (Markdown)",
            data=task_result.markdown_bytes,
            file_name=f"{task_result.filename_stem}.md",
            mime="text/markdown",
            key=f"dl_md_{task_result.filename_stem}",
            use_container_width=True,
        )
    if task_result.csv_bytes and not task_result.rows:
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                "Download CSV",
                data=task_result.csv_bytes,
                file_name=f"{task_result.filename_stem}.csv",
                mime="text/csv",
                key=f"dl_csv_{task_result.filename_stem}",
                use_container_width=True,
            )
        with dl_col2:
            if task_result.xlsx_bytes:
                st.download_button(
                    "Download Excel",
                    data=task_result.xlsx_bytes,
                    file_name=f"{task_result.filename_stem}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"dl_xlsx_{task_result.filename_stem}",
                    use_container_width=True,
                )


with search_tab:
    st.subheader("Search papers from arXiv")
    with st.form("search_form"):
        row1 = st.columns([3, 1, 1])
        with row1[0]:
            query = st.text_input("Topic or keyword", placeholder="e.g. bias detection in large language models")
        with row1[1]:
            max_results = st.number_input("Results", min_value=1, max_value=30, value=8, step=1)
        with row1[2]:
            sort_choice = st.selectbox("Sort by", options=["Relevance", "Latest"], index=0)

        current_year = datetime.now().year
        filter_enabled = st.checkbox("Filter by year range", value=False)
        if filter_enabled:
            row2 = st.columns(2)
            with row2[0]:
                year_from = st.number_input(
                    "From year",
                    min_value=1990,
                    max_value=current_year,
                    value=max(1990, current_year - 5),
                    step=1,
                )
            with row2[1]:
                year_to = st.number_input(
                    "To year",
                    min_value=1990,
                    max_value=current_year,
                    value=current_year,
                    step=1,
                )
        else:
            year_from = None
            year_to = None

        search_submitted = st.form_submit_button("Search", type="primary", use_container_width=True)

    if search_submitted:
        if not query.strip():
            st.warning("Please enter a search query.")
        else:
            with st.spinner("Searching arXiv..."):
                try:
                    results = agent.search_papers(
                        query=query.strip(),
                        max_results=int(max_results),
                        sort_by="latest" if sort_choice == "Latest" else "relevance",
                        year_from=int(year_from) if year_from else None,
                        year_to=int(year_to) if year_to else None,
                    )
                    st.session_state.search_results = results
                    st.session_state.selected_to_save = {paper.paper_id: False for paper in results}
                except Exception as exc:
                    st.error(f"Search failed: {exc}")

    results: List[Paper] = st.session_state.search_results
    folders = [folder.name for folder in agent.list_folders()]

    st.markdown("#### Save destination")
    save_col1, save_col2, save_col3 = st.columns([2, 2, 2])
    with save_col1:
        selected_folder = st.selectbox("Existing folder", options=["(Select a folder)"] + folders, key="search_save_existing_folder")
    with save_col2:
        new_folder = st.text_input("Or create folder", key="search_new_folder")
    with save_col3:
        download_full_text = st.checkbox("Download & index full PDFs when saving", value=True)

    if results:
        st.success(f"Found {len(results)} paper(s) after the current filters.")
        for idx, paper in enumerate(results, start=1):
            with st.container(border=True):
                st.markdown(f"### {idx}. {paper.title}")
                st.write(f"**Authors:** {safe_join(paper.authors)}")
                st.write(f"**Published:** {paper.published[:10]} | **Primary category:** {paper.primary_category}")
                if paper.pdf_url:
                    st.markdown(f"[Open PDF]({paper.pdf_url})")
                st.write(truncate_words(paper.abstract, max_words=90))
                st.session_state.selected_to_save[paper.paper_id] = st.checkbox(
                    f"Save paper {idx}",
                    value=st.session_state.selected_to_save.get(paper.paper_id, False),
                    key=f"save_checkbox_{paper.paper_id}",
                )

        if st.button("Save selected papers", use_container_width=True):
            selected_papers = [paper for paper in results if st.session_state.selected_to_save.get(paper.paper_id, False)]
            folder_names = []
            try:
                if new_folder.strip():
                    folder_names.append(agent.create_folder(new_folder.strip()))
                elif selected_folder != "(Select a folder)":
                    folder_names.append(selected_folder)
            except Exception as exc:
                st.error(str(exc))
                folder_names = []

            if not selected_papers:
                st.warning("Please select at least one paper.")
            else:
                count = agent.save_papers(selected_papers, folder_names=folder_names, download_full_text=download_full_text)
                if folder_names:
                    st.success(f"Saved {count} paper(s) to folder: {', '.join(folder_names)}.")
                else:
                    st.success(f"Saved {count} paper(s) to the local library.")

with library_tab:
    st.subheader("Saved paper library")
    folder_infos = agent.list_folders()
    folder_names = [folder.name for folder in folder_infos]

    with st.form("create_folder_form"):
        manager_col1, manager_col2 = st.columns([3, 1])
        with manager_col1:
            folder_to_create = st.text_input("Create a new folder")
        with manager_col2:
            create_folder_submitted = st.form_submit_button("Create folder", use_container_width=True)
    if create_folder_submitted:
        try:
            agent.create_folder(folder_to_create)
            st.success(f"Folder created: {folder_to_create}")
        except Exception as exc:
            st.error(str(exc))

    st.markdown("#### Upload local PDFs into My Library")
    import_col1, import_col2 = st.columns([2, 2])
    with import_col1:
        import_existing_folder = st.selectbox("Save uploaded PDFs to folder", options=["(Select a folder)"] + folder_names, key="import_existing_folder")
    with import_col2:
        import_new_folder = st.text_input("Or create upload folder", key="import_new_folder")
    uploaded_library_files = st.file_uploader(
        "Upload PDFs to save into library",
        type=["pdf"],
        accept_multiple_files=True,
        key="library_pdf_uploader",
    )
    if st.button("Import PDFs", use_container_width=True):
        if not uploaded_library_files:
            st.warning("Please upload one or more PDFs first.")
        else:
            folder_names_to_use = []
            if import_new_folder.strip():
                folder_names_to_use.append(agent.create_folder(import_new_folder.strip()))
            elif import_existing_folder != "(Select a folder)":
                folder_names_to_use.append(import_existing_folder)
            uploads = [(file.name, file.getvalue()) for file in uploaded_library_files]
            count = agent.import_uploaded_pdfs(uploads, folder_names=folder_names_to_use)
            st.success(f"Imported {count} uploaded PDF(s) into the library.")

    filter_col1, filter_col2, filter_col3 = st.columns([2, 1, 1])
    with filter_col1:
        selected_library_folder = st.selectbox("Filter library by folder", options=["All folders"] + folder_names, key="library_folder_filter")
    with filter_col2:
        if st.button("Refresh retrieval index", use_container_width=True):
            agent.refresh_index()
            st.success("Retrieval index refreshed.")
    with filter_col3:
        if st.button("Export library as CSV", use_container_width=True):
            csv_path = agent.export_library_csv()
            st.success(f"Library exported to {csv_path}")

    papers = agent.get_library(None if selected_library_folder == "All folders" else selected_library_folder)
    if folder_infos:
        st.write("**Folders:**")
        st.write(" | ".join([f"{folder.name} ({folder.paper_count})" for folder in folder_infos]))

    if not papers:
        st.info("No papers saved yet. Search/save or upload PDFs first.")
    else:
        for paper in papers:
            with st.expander(paper.title, expanded=False):
                st.write(f"**Authors:** {safe_join(paper.authors)}")
                if paper.published:
                    st.write(f"**Published:** {paper.published[:10]}")
                st.write(f"**Source type:** {paper.source_type}")
                st.write(f"**Folders:** {safe_join(paper.folders) or '-'}")
                if paper.query:
                    st.write(f"**Query source:** {paper.query}")
                if paper.pdf_url:
                    st.markdown(f"[Open original PDF]({paper.pdf_url})")
                st.write("**Abstract / overview:**")
                st.write(paper.abstract)
                st.write("**Quick summary:**")
                for bullet in agent.summarize_paper(paper):
                    st.markdown(f"- {bullet}")
                dim_cols = st.columns(3)
                with dim_cols[0]:
                    st.caption("Methods Used")
                    st.write(extract_dimension_text(paper.full_text or paper.abstract, "Methods Used", max_items=2))
                with dim_cols[1]:
                    st.caption("Findings")
                    st.write(extract_dimension_text(paper.full_text or paper.abstract, "Findings", max_items=2))
                with dim_cols[2]:
                    st.caption("Limitations")
                    st.write(extract_dimension_text(paper.full_text or paper.abstract, "Limitations", max_items=2))

                edit_folders = st.multiselect(
                    f"Edit folders for {paper.paper_id}",
                    options=folder_names,
                    default=paper.folders,
                    key=f"folders_{paper.paper_id}",
                )
                action_col1, action_col2 = st.columns(2)
                with action_col1:
                    if st.button(f"Update folders for {paper.paper_id}", key=f"update_{paper.paper_id}"):
                        agent.update_paper_folders(paper.paper_id, edit_folders)
                        st.success("Folders updated.")
                with action_col2:
                    if st.button(f"Delete {paper.paper_id}", key=f"delete_{paper.paper_id}"):
                        if agent.delete_paper(paper.paper_id):
                            st.success("Paper deleted. Reload if needed.")

with ask_tab:
    st.subheader("Ask questions over your library")

    all_papers = agent.get_library()
    all_folders = [folder.name for folder in agent.list_folders()]
    scope = st.radio("Question scope", options=["Entire Library", "Folder", "Selected Papers"], horizontal=True)
    selected_scope_folder = None
    selected_scope_papers: List[str] = []

    if scope == "Folder":
        selected_scope_folder = st.selectbox("Choose folder", options=all_folders or ["No folders available"])
        if not all_folders:
            st.info("Create a folder first in My Library.")
    elif scope == "Selected Papers":
        paper_option_map = {f"{paper.title} [{paper.paper_id}]": paper.paper_id for paper in all_papers}
        selected_labels = st.multiselect("Choose paper(s)", options=list(paper_option_map.keys()))
        selected_scope_papers = [paper_option_map[label] for label in selected_labels]

    st.markdown("#### Quick comparison matrix")
    field_buttons = st.columns(4)
    compare_field_names = list(COMPARE_FIELDS.keys())
    for idx, field_name in enumerate(compare_field_names):
        with field_buttons[idx % 4]:
            if st.button(f"Add {field_name}", key=f"add_field_{field_name}"):
                current = st.session_state.matrix_fields
                if field_name not in current:
                    st.session_state.matrix_fields = current + [field_name]
    chosen_fields = st.multiselect(
        "Selected matrix columns",
        options=compare_field_names,
        default=st.session_state.matrix_fields,
        key="chosen_matrix_fields",
    )
    st.session_state.matrix_fields = chosen_fields
    if st.session_state.matrix_fields:
        matrix_rows = agent.create_comparison_matrix(
            st.session_state.matrix_fields,
            scope=scope,
            folder_name=selected_scope_folder,
            paper_ids=selected_scope_papers,
        )
        render_matrix(matrix_rows, "paper_comparison_matrix", "download_library_matrix")

    with st.form("ask_library_form"):
        question = st.text_input(
            "Question",
            placeholder="e.g. What are the main research gaps across these papers?",
        )
        ask_submitted = st.form_submit_button("Answer question", type="primary", use_container_width=True)
    if ask_submitted:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Retrieving and synthesizing answer..."):
                result = agent.ask_library(
                    question.strip(),
                    scope=scope,
                    folder_name=selected_scope_folder,
                    paper_ids=selected_scope_papers,
                    top_k=6,
                )
                st.session_state.last_library_answer = result.answer
                st.session_state.last_library_sources = result.evidence_titles
                st.session_state.last_library_backend = result.backend_used

    if st.session_state.last_library_answer:
        if st.session_state.last_library_backend:
            st.caption(f"Answer engine: {st.session_state.last_library_backend}")
        render_answer(st.session_state.last_library_answer)
        if st.session_state.last_library_sources:
            st.write("**Evidence papers:**")
            for title in st.session_state.last_library_sources:
                st.markdown(f"- {title}")

with tasks_tab:
    st.subheader("Run multi-step agent tasks")
    st.write(
        "This tab lets the agent execute practical research actions from one prompt: search and save papers, build comparison files, and generate downloadable literature reviews."
    )

    example_a = 'search for 15 bias detection recent papers, save it to the library in BiasDetect Folder.'
    example_b = 'make a csv/excel file of comparison(research gap, limitation, used method, findings) of all the papers from the Library BiasDetect Folder, and download it.'
    example_c = 'generate a literature review about bias detection from the Library BiasDetect Folder and download it.'

    ex_col1, ex_col2, ex_col3 = st.columns(3)
    with ex_col1:
        st.markdown("<div class='task-card'><h4>Task A · Search and save</h4><div class='small-muted'>Recent/relevance paper search with automatic saving into a library folder.</div></div>", unsafe_allow_html=True)
        st.code(example_a, language="text")
        if st.button("Use Task A example", use_container_width=True):
            st.session_state.agent_task_prompt = example_a
            st.rerun()
    with ex_col2:
        st.markdown("<div class='task-card'><h4>Task B · Compare and export</h4><div class='small-muted'>Build a comparison matrix from a folder and download it as CSV and Excel.</div></div>", unsafe_allow_html=True)
        st.code(example_b, language="text")
        if st.button("Use Task B example", use_container_width=True):
            st.session_state.agent_task_prompt = example_b
            st.rerun()
    with ex_col3:
        st.markdown("<div class='task-card'><h4>Task C · Literature review</h4><div class='small-muted'>Generate a folder-level literature review and download it as a markdown report.</div></div>", unsafe_allow_html=True)
        st.code(example_c, language="text")
        if st.button("Use Task C example", use_container_width=True):
            st.session_state.agent_task_prompt = example_c
            st.rerun()

    with st.form("agent_task_form"):
        task_prompt = st.text_input(
            "Agent task prompt",
            value=st.session_state.agent_task_prompt,
            placeholder="Type a task like: search for 15 recent bias detection papers and save them to BiasDetect Folder",
        )
        task_submitted = st.form_submit_button("Run agent task", type="primary", use_container_width=True)

    if task_submitted:
        st.session_state.agent_task_prompt = task_prompt
        st.session_state.last_task_error = None
        st.session_state.last_task_result = None
        try:
            with st.spinner("Agent is executing your task..."):
                task_result = run_agent_task(agent, task_prompt)
            st.session_state.last_task_result = task_result
        except AgentTaskError as exc:
            st.session_state.last_task_error = str(exc)
        except Exception as exc:
            st.session_state.last_task_error = f"Task failed: {exc}"

    if st.session_state.last_task_error:
        st.error(st.session_state.last_task_error)
    if st.session_state.last_task_result:
        render_task_result(st.session_state.last_task_result)

with review_tab:
    st.subheader("Generate a mini literature review")
    review_scope = st.radio("Review scope", options=["Entire Library", "Folder", "Selected Papers"], horizontal=True, key="review_scope")
    review_folder = None
    review_paper_ids: List[str] = []
    library_papers = agent.get_library()
    folder_options = [folder.name for folder in agent.list_folders()]

    if review_scope == "Folder":
        review_folder = st.selectbox("Choose folder for review", options=folder_options or ["No folders available"], key="review_folder")
    elif review_scope == "Selected Papers":
        paper_option_map = {f"{paper.title} [{paper.paper_id}]": paper.paper_id for paper in library_papers}
        selected_labels = st.multiselect("Choose papers for review", options=list(paper_option_map.keys()), key="review_paper_picker")
        review_paper_ids = [paper_option_map[label] for label in selected_labels]

    with st.form("review_form"):
        topic = st.text_input("Review topic", placeholder="Large language models for education")
        review_submitted = st.form_submit_button("Generate review", type="primary", use_container_width=True)

    if review_submitted:
        if not topic.strip():
            st.warning("Please enter a topic.")
        else:
            with st.spinner("Generating literature review..."):
                review = agent.create_literature_review(
                    topic.strip(),
                    scope=review_scope,
                    folder_name=review_folder,
                    paper_ids=review_paper_ids,
                )
                st.session_state.last_review = review.review_text
                st.session_state.last_review_refs = review.references

    if st.session_state.last_review:
        render_answer(st.session_state.last_review)
        if st.session_state.last_review_refs:
            st.write("**Representative references:**")
            for ref in st.session_state.last_review_refs:
                st.markdown(f"- {ref}")

with pdf_tab:
    st.subheader("Chat with uploaded PDFs")
    uploaded_chat_files = st.file_uploader("Upload PDF(s)", type=["pdf"], accept_multiple_files=True, key="chat_pdf_uploader")
    if st.button("Load PDFs for chat", use_container_width=True):
        if not uploaded_chat_files:
            st.warning("Please upload PDF files first.")
        else:
            docs: List[UploadedDocument] = []
            from src.pdf_tools import extract_text_from_pdf_bytes

            for file in uploaded_chat_files:
                text = extract_text_from_pdf_bytes(file.getvalue())
                docs.append(UploadedDocument(doc_id=make_id("chat"), name=file.name, text=text, chunks=chunk_text(text)))
            st.session_state.pdf_chat_docs = docs
            st.session_state.pdf_chat_history = []
            st.success(f"Loaded {len(docs)} PDF(s) for chat.")

    docs: List[UploadedDocument] = st.session_state.pdf_chat_docs
    if docs:
        st.write("**Loaded PDFs:**")
        st.write(" | ".join([doc.name for doc in docs]))
        selected_doc_names = st.multiselect(
            "Choose which uploaded PDFs to use",
            options=[doc.name for doc in docs],
            default=[doc.name for doc in docs],
        )
        active_docs = [doc for doc in docs if doc.name in selected_doc_names]

        st.markdown("#### Quick comparison matrix for uploaded PDFs")
        pdf_field_buttons = st.columns(4)
        compare_field_names = list(COMPARE_FIELDS.keys())
        for idx, field_name in enumerate(compare_field_names):
            with pdf_field_buttons[idx % 4]:
                if st.button(f"Add {field_name}", key=f"pdf_add_field_{field_name}"):
                    current = st.session_state.pdf_matrix_fields
                    if field_name not in current:
                        st.session_state.pdf_matrix_fields = current + [field_name]

        pdf_chosen_fields = st.multiselect(
            "Selected PDF matrix columns",
            options=compare_field_names,
            default=st.session_state.pdf_matrix_fields,
            key="pdf_chosen_matrix_fields",
        )
        st.session_state.pdf_matrix_fields = pdf_chosen_fields
        if st.session_state.pdf_matrix_fields and active_docs:
            pdf_matrix_rows = agent.create_pdf_comparison_matrix(st.session_state.pdf_matrix_fields, active_docs)
            render_matrix(pdf_matrix_rows, "uploaded_pdf_comparison_matrix", "download_pdf_matrix")

        with st.form("pdf_chat_form"):
            chat_question = st.text_input(
                "Ask your PDF question",
                placeholder="e.g. What datasets, findings, and limitations are reported across these PDFs?",
            )
            send_submitted = st.form_submit_button("Send question", type="primary", use_container_width=True)
        if send_submitted:
            if not chat_question.strip():
                st.warning("Please ask a question first.")
            else:
                result = agent.answer_pdf_chat(chat_question.strip(), active_docs)
                st.session_state.pdf_chat_history.append(
                    {
                        "question": chat_question.strip(),
                        "answer": result.answer,
                        "sources": result.evidence_titles,
                        "confidence_label": result.confidence_label,
                        "confidence_score": result.confidence_score,
                        "confidence_reason": result.confidence_reason,
                        "backend_used": result.backend_used,
                    }
                )
        if st.button("Clear chat", use_container_width=True):
            st.session_state.pdf_chat_history = []

        if st.session_state.pdf_chat_history:
            st.markdown("#### Chat history")
            for turn in reversed(st.session_state.pdf_chat_history):
                with st.container(border=True):
                    st.markdown(f"**You:** {turn['question']}")
                    render_confidence_badge(
                        turn.get("confidence_label", "Unknown"),
                        float(turn.get("confidence_score", 0.0) or 0.0),
                        turn.get("confidence_reason", ""),
                    )
                    if turn.get("backend_used"):
                        st.caption(f"Answer engine: {turn['backend_used']}")
                    render_answer(turn["answer"])
                    if turn["sources"]:
                        st.caption("Sources: " + ", ".join(turn["sources"]))
    else:
        st.info("Upload PDFs and click 'Load PDFs for chat' to start chatting.")


with cite_tab:
    st.subheader("Citation generator and citation libraries")
    st.write("Create citations from DOI input or from papers already stored in your library, then save them into separate citation libraries for different research projects.")

    top_col1, top_col2 = st.columns([1.4, 2.6])
    with top_col1:
        citation_style = st.selectbox(
            "Citation style",
            options=STYLE_OPTIONS,
            index=STYLE_OPTIONS.index(st.session_state.citation_style) if st.session_state.citation_style in STYLE_OPTIONS else 0,
            key="citation_style_picker",
        )
        st.session_state.citation_style = citation_style
    with top_col2:
        st.info(
            "Generate citations from DOI input or library papers. Save them into named citation libraries such as Thesis, Journal Paper, or Survey Draft, then export a ready-to-use bibliography.",
            icon="📑",
        )

    citation_libraries = agent.list_citation_libraries()
    citation_library_names = [item.name for item in citation_libraries]

    with st.form("create_citation_library_form"):
        ccol1, ccol2 = st.columns([3, 1])
        with ccol1:
            new_citation_library = st.text_input("Create a citation library", placeholder="e.g. Bias Detection Review")
        with ccol2:
            create_citation_library_submitted = st.form_submit_button("Create", use_container_width=True)
    if create_citation_library_submitted:
        try:
            created = agent.create_citation_library(new_citation_library)
            st.session_state.last_citation_message = ("success", f"Citation library created: {created}")
        except Exception as exc:
            st.session_state.last_citation_message = ("error", str(exc))
        st.rerun()

    citation_libraries = agent.list_citation_libraries()
    citation_library_names = [item.name for item in citation_libraries]

    selected_citation_library = st.selectbox(
        "Active citation library",
        options=citation_library_names or ["(create a citation library first)"],
        key="selected_citation_library",
    )

    if st.session_state.last_citation_message:
        level, msg = st.session_state.last_citation_message
        getattr(st, level)(msg)
        st.session_state.last_citation_message = None

    source_col1, source_col2 = st.columns(2)

    with source_col1:
        st.markdown("#### Add citation from DOI")
        with st.form("doi_citation_form"):
            doi_input = st.text_area(
                "DOI or DOI list",
                placeholder="Enter one DOI per line or paste raw text containing DOI values",
                height=120,
            )
            doi_submit = st.form_submit_button("Generate and save citation", type="primary", use_container_width=True)
        if doi_submit:
            if not citation_library_names:
                st.error("Create a citation library first.")
            elif not doi_input.strip():
                st.warning("Please enter at least one DOI.")
            else:
                values = [line.strip() for line in doi_input.splitlines() if line.strip()]
                try:
                    count = agent.import_citations_from_doi(selected_citation_library, values)
                    st.success(f"Saved {count} citation(s) into '{selected_citation_library}'.")
                except Exception as exc:
                    st.error(f"DOI citation import failed: {exc}")

    with source_col2:
        st.markdown("#### Add citations from library papers")
        library_scope = st.radio(
            "Source scope",
            options=["Entire Library", "Folder", "Selected Papers"],
            horizontal=True,
            key="citation_source_scope",
        )
        citation_folder = None
        citation_paper_ids: List[str] = []
        all_papers_for_citations = agent.get_library()
        all_folder_names = [folder.name for folder in agent.list_folders()]
        if library_scope == "Folder":
            citation_folder = st.selectbox(
                "Choose library folder",
                options=all_folder_names or ["No folders available"],
                key="citation_source_folder",
            )
        elif library_scope == "Selected Papers":
            citation_paper_map = {f"{paper.title} [{paper.paper_id}]": paper.paper_id for paper in all_papers_for_citations}
            selected_citation_labels = st.multiselect(
                "Choose papers",
                options=list(citation_paper_map.keys()),
                key="citation_selected_papers",
            )
            citation_paper_ids = [citation_paper_map[label] for label in selected_citation_labels]
        if st.button("Generate citations from selected library papers", use_container_width=True):
            if not citation_library_names:
                st.error("Create a citation library first.")
            else:
                try:
                    count = agent.import_citations_from_scope(
                        selected_citation_library,
                        scope=library_scope,
                        folder_name=citation_folder,
                        paper_ids=citation_paper_ids,
                    )
                    st.success(f"Saved {count} citation(s) into '{selected_citation_library}'.")
                except Exception as exc:
                    st.error(f"Library citation import failed: {exc}")

    if citation_library_names:
        current_entries = agent.get_citations(selected_citation_library)
        bibliography_text = render_bibliography(current_entries, citation_style)

        st.markdown("#### Saved citations")
        count_col1, count_col2, count_col3 = st.columns([1.2, 1.2, 2.6])
        with count_col1:
            st.metric("Citation libraries", len(citation_library_names))
        with count_col2:
            st.metric("Entries in active library", len(current_entries))
        with count_col3:
            st.caption("Your active library can be used as a separate reference collection for each thesis chapter, article draft, or review project.")

        bib_col1, bib_col2 = st.columns([1.35, 1.65])
        with bib_col1:
            st.markdown("##### Bibliography preview")
            if bibliography_text:
                st.text_area("Formatted bibliography", bibliography_text, height=320, key="citation_bibliography_preview")
                st.download_button(
                    "Download bibliography (.txt)",
                    data=bibliography_text.encode("utf-8"),
                    file_name=f"{selected_citation_library.replace(' ', '_').lower()}_{citation_style.split()[0].lower()}_bibliography.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            else:
                st.info("This citation library is empty. Add citations from DOI input or library papers.")

        with bib_col2:
            st.markdown("##### Citation library entries")
            if current_entries:
                attr = STYLE_TO_ATTR.get(citation_style, "citation_apa")
                citation_rows = []
                for entry in current_entries:
                    citation_rows.append({
                        "Title": entry.title,
                        "Year": entry.year,
                        "DOI": entry.doi,
                        "Style citation": getattr(entry, attr, ""),
                    })
                render_matrix(citation_rows, f"{selected_citation_library.replace(' ', '_').lower()}_citations", "citation_library_export")
                for entry in current_entries:
                    with st.expander(entry.title or entry.doi or entry.source_key, expanded=False):
                        st.caption(f"Type: {entry.entry_type} | Year: {entry.year or '-'} | DOI: {entry.doi or '-'}")
                        st.write(getattr(entry, attr, ""))
                        meta_cols = st.columns(3)
                        with meta_cols[0]:
                            st.caption("Authors")
                            st.write(safe_join(entry.authors) or "-")
                        with meta_cols[1]:
                            st.caption("Journal / venue")
                            st.write(entry.journal or entry.publisher or "-")
                        with meta_cols[2]:
                            if st.button(f"Delete citation {entry.id}", key=f"delete_citation_{entry.id}"):
                                if agent.delete_citation(entry.id):
                                    st.success("Citation deleted.")
                                    st.rerun()
            else:
                st.info("No citations saved yet in this citation library.")
    else:
        st.info("Create a citation library first to start saving citations.")
