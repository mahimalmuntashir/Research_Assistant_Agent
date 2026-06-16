# Research Paper Assistant Agent

A Python + Streamlit research workflow agent for collecting papers, organizing them into folders, comparing evidence across multiple papers, and synthesizing literature insights.

## Main AI-agent use cases

1. **Paper ingestion and library organization**
   - Search arXiv and save papers into folders
   - Import local PDFs into the library
   - Extract metadata and build a searchable paper collection

2. **Literature comparison and evidence extraction**
   - Generate comparison matrices across selected papers or folders
   - Compare Research Gap, Future Research, Limitations, Findings, Methods Used, Contributions, Objectives, and TL;DR
   - Export the matrix as CSV or Excel

3. **Research synthesis and question answering**
   - Ask questions over the entire library, a folder, selected papers, or uploaded PDFs
   - Generate literature reviews from the saved library
   - Use NVIDIA NIM `z-ai/glm-5.1` as the first-priority synthesis model, with a local Gemma fallback and extractive fallback mode

## Additional features

- Agent Tasks tab for multi-step prompt execution (search-and-save, compare-and-export, literature-review export)
- Year-range filtering and latest-first sorting for arXiv search
- PDF chat for one or more uploaded documents
- Folder-based paper management in the local library
- Long-text wrapping in comparison tables and answers
- Enter-to-submit forms for search and question inputs

## LLM priority order

1. **NVIDIA NIM API** using `z-ai/glm-5.1`
2. **Local Google Gemma** fallback
3. **Extractive mode** if both model paths are unavailable

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Linux / macOS
# .venv\Scripts\activate   # Windows
pip install -r requirements.txt
copy .env.example .env
```

Add your NVIDIA API key to `.env`:

```env
NVIDIA_API_KEY=your_nvidia_api_key_here
```

## Run

```bash
streamlit run app.py
```

## Notes

- NVIDIA's chat-completions endpoint is OpenAI-compatible, so the app sends standard chat messages to the hosted model.
- If the NVIDIA key is missing or the request fails, the app falls back to local Gemma when enabled.
- If neither model path works, the core comparison and extractive answering features still work.
