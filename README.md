# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief: open job volume, compensation benchmarks, in-demand skills, and hiring outlook.

## Architecture

The agent is implemented as an explicit LangGraph `StateGraph` (`src/scout_agent/graph.py`) with:
- **Typed State (`ScoutState`)**: Tracks raw request, structured `HiringRequest`, clarification state, `SearchPlan`, deduplicated `JobPosting` list, retry count, parallel `batch_analyses` (reduced via `operator.add`), and final `MarketBrief`.
- **Human-in-the-Loop (`interrupt()` / `Command(resume=...)`)**: If `intake` detects an ambiguous request (e.g. `"Engineer, Texas"`), `clarify` pauses execution using `interrupt()` and resumes on the same thread via `MemorySaver`.
- **Tool Calling (`@tool`)**: `search_jobs_adzuna` is bound to the LLM via `bind_tools()` so the model decides how to query the Adzuna Jobs API.
- **Retry Loop**: If fewer than `min_postings_threshold` (default 10) unique postings are returned, `broaden_search` expands the `SearchPlan` up to 2 times before proceeding.
- **Parallel Batch Analysis (`Send` API)**: Postings are split into batches of 50 and analysed in parallel via `Send("analyse_batch", ...)`, then merged into a Pydantic-validated `MarketBrief`.
- **Long-Term Memory (`InMemoryStore`)**: Remembers user currency preferences across runs.

## Setup

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Fill in your LLM key (`OPENAI_API_KEY`, `GOOGLE_API_KEY`, or `ANTHROPIC_API_KEY`) and Adzuna API credentials (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`).

## How to Run

### CLI
```bash
PYTHONPATH=src python -m scout_agent.cli "Data Analyst, Bangalore" --out-dir samples/clear_data_analyst_bangalore
```

### Streamlit Web UI
```bash
PYTHONPATH=src streamlit run app.py
```

### Tests
```bash
PYTHONPATH=src pytest
```

## Known Limitations
- **Adzuna coverage**: Salary disclosure rates vary by region; when few postings disclose pay, compensation insights are tagged `Low` confidence.
- **Heuristic salary normalization**: Salaries `< 200` are treated as hourly (`× 2,080`) and `200–1,499` as daily (`× 260`), which may misclassify unusual part-time or stipend formats.
- **In-memory persistence**: `MemorySaver` and `InMemoryStore` are used by default; swap in `SqliteSaver` / `PostgresStore` for production persistence across restarts.
