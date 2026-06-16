# Architecture Overview

## Core pipeline

1. **Collect**
   - arXiv search client retrieves candidate papers
   - Local PDF upload imports user documents

2. **Organize**
   - SQLite-backed repository stores papers and folder assignments
   - Retrieval index is rebuilt from saved paper text

3. **Compare**
   - Comparison engine extracts structured dimensions such as gaps, methods, findings, and limitations
   - Results are shown in wrapped matrix tables and can be exported as CSV

4. **Synthesize**
   - First-priority synthesis uses NVIDIA NIM `z-ai/glm-5.1`
   - Second-priority synthesis uses a local Gemma model
   - Final fallback is extractive synthesis from retrieved evidence

## Main modules

- `app.py` – Streamlit UI and workflow forms
- `src/agent.py` – high-level agent orchestration
- `src/arxiv_client.py` – arXiv search and metadata parsing
- `src/db.py` – local paper and folder repository
- `src/retrieval.py` – retrieval and ranking over saved papers and PDF chunks
- `src/summarizer.py` – comparison extraction, answers, and literature review generation
- `src/llm.py` – NVIDIA NIM client, local Gemma fallback, and synthesis priority logic
- `src/pdf_tools.py` – PDF saving, extraction, and download support

## Agent use cases supported

- Paper ingestion and folder organization
- Multi-paper comparison matrix generation
- Research synthesis over library scope or uploaded PDFs
