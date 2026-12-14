# Talent Market Scout Agent — 1-Page Write-Up

## 1. Architecture
The agent is structured as an explicit LangGraph `StateGraph` with seven nodes (`intake`, `clarify`, `plan_search`, `fetch_postings`, `broaden_search`, `analyse_batch`, `merge_and_write_brief`) and two conditional routing functions (`route_after_intake`, `route_after_fetch`).

`ScoutState` is a `TypedDict` separating raw inputs, structured `HiringRequest`, clarification metadata, `SearchPlan`, deduplicated `JobPosting` objects, `retry_count`, and `batch_analyses` (annotated with `operator.add` so parallel `Send` workers merge cleanly). Using Pydantic models (`with_structured_output` with retry) for every LLM boundary eliminates brittle free-text parsing.

## 2. Human-in-the-Loop
When `intake` determines a request is ambiguous (e.g., broad role like `"Engineer"` or broad geography like `"Texas"`), `route_after_intake` routes to `clarify`. `clarify` calls LangGraph's `interrupt({"type": "clarification_needed", "questions": ...})`,checkpointing the exact graph state to `MemorySaver` under the active `thread_id`. When the user submits answers (via CLI or Streamlit), the caller invokes `graph.invoke(Command(resume=answers), config=config)`, which resumes `clarify` from the exact interruption point, updates `HiringRequest`, and persists any stated currency preference to `InMemoryStore`.

## 3. Failure Modes
- **Sparse salary disclosure**: Many job boards omit pay. The agent tracks `disclosed_pay_count` explicitly and assigns `Low` confidence rather than fabricating a band.
- **Hourly vs. annual ambiguity**: Adzuna sometimes returns hourly rates without a period flag. Our heuristic (`< 200` → hourly × 2,080; `200–1,499` → daily × 260) handles standard cases but can misclassify monthly stipends in some regions.
- **API rate limits / timeouts**: `search_jobs_adzuna` catches `429`, timeouts, and HTTP errors, recording them in `fetch_errors` so the graph degrades gracefully instead of crashing.

## 4. What's Next
With more time, I would add:
1. A second `interrupt()` gate before `fetch_postings` so the user can approve or tweak the `SearchPlan` title variants.
2. Persistent `SqliteSaver` / `PostgresStore` backing for multi-session durability.
3. Multi-source job aggregation (e.g., Greenhouse/Lever public boards) to reduce single-API bias.
