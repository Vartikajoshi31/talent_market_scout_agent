"""LangGraph node implementations for the Talent Market Scout Agent."""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from scout_agent.llm import get_llm, invoke_structured
from scout_agent.schemas import (
    BatchAnalysis,
    ClarificationAssessment,
    HiringRequest,
    JobPosting,
    MarketBrief,
    SearchPlan,
)
from scout_agent.state import ScoutState
from scout_agent.tools.jobs_api import deduplicate_postings, search_jobs_adzuna


def intake_node(state: ScoutState, store: BaseStore | None = None) -> dict[str, Any]:
    """Parse raw hiring request and decide whether clarifying questions are needed."""
    llm = get_llm(temperature=0.0)
    raw = state["raw_request"]

    # Check long-term memory (LangGraph Store) for saved user preferences (e.g. currency)
    saved_currency = None
    if store is not None:
        item = store.get(("user_prefs", state.get("user_id", "default")), "preferences")
        if item and isinstance(item.value, dict):
            saved_currency = item.value.get("currency")

    hiring_req = invoke_structured(
        llm,
        HiringRequest,
        [
            SystemMessage(
                content=(
                    "Extract a structured HiringRequest from the user's text. "
                    "If currency is not mentioned, leave it as null."
                )
            ),
            HumanMessage(content=raw),
        ],
    )
    if not hiring_req.currency and saved_currency:
        hiring_req.currency = saved_currency

    assessment = invoke_structured(
        llm,
        ClarificationAssessment,
        [
            SystemMessage(
                content=(
                    "Evaluate if this hiring request is specific enough to run a targeted job search. "
                    "A request is AMBIGUOUS (is_clear=False) if the role is too broad (e.g. 'Engineer', 'Manager', 'Analyst' "
                    "without domain/specialty) OR the location is a huge region/state without a city/remote preference "
                    "(e.g. 'Texas', 'USA', 'Europe'). "
                    "A request like 'Data Analyst, Bangalore' or 'Senior Backend Python Engineer, Austin TX' IS clear (is_clear=True). "
                    "If ambiguous, ask 1-3 concise, targeted clarifying questions."
                )
            ),
            HumanMessage(
                content=f"Raw request: {raw}\nParsed: {hiring_req.model_dump_json()}"
            ),
        ],
    )

    return {
        "hiring_request": hiring_req,
        "is_clear": assessment.is_clear,
        "clarifying_questions": assessment.questions[:3],
        "retry_count": 0,
        "postings": [],
        "fetch_errors": [],
        "min_postings_threshold": state.get("min_postings_threshold", 10),
    }


def clarify_node(state: ScoutState, store: BaseStore | None = None) -> dict[str, Any]:
    """Pause execution with interrupt() to ask the user clarifying questions."""
    questions = state.get("clarifying_questions") or [
        "Could you clarify the specific role specialty and target city/remote preference?"
    ]
    user_answers = interrupt(
        {
            "type": "clarification_needed",
            "questions": questions,
        }
    )
    answers_str = str(user_answers).strip()

    llm = get_llm(temperature=0.0)
    prev_req = state["hiring_request"]
    updated_req = invoke_structured(
        llm,
        HiringRequest,
        [
            SystemMessage(
                content="Update the HiringRequest using the user's clarifying answers."
            ),
            HumanMessage(
                content=(
                    f"Original request: {state['raw_request']}\n"
                    f"Previous parsed: {prev_req.model_dump_json() if prev_req else '{}'}\n"
                    f"Questions asked: {questions}\n"
                    f"User answers: {answers_str}"
                )
            ),
        ],
    )

    # Persist currency preference to LangGraph Store if provided
    if store is not None and updated_req.currency:
        store.put(
            ("user_prefs", state.get("user_id", "default")),
            "preferences",
            {"currency": updated_req.currency},
        )

    return {
        "hiring_request": updated_req,
        "clarifying_answers": answers_str,
        "is_clear": True,
    }


def plan_search_node(state: ScoutState) -> dict[str, Any]:
    """Draft a SearchPlan (title variants, location, country_code, date range)."""
    llm = get_llm(temperature=0.0)
    req = state["hiring_request"]
    plan = invoke_structured(
        llm,
        SearchPlan,
        [
            SystemMessage(
                content=(
                    "Create a SearchPlan for the Adzuna Jobs API. "
                    "Choose 2-4 realistic job title variants, the target location, "
                    "and the 2-letter Adzuna country_code ('in' for India/Bangalore, 'us' for US, "
                    "'gb' for UK, 'ca' for Canada, 'au' for Australia)."
                )
            ),
            HumanMessage(
                content=(
                    f"HiringRequest: {req.model_dump_json() if req else state['raw_request']}\n"
                    f"Clarifying answers: {state.get('clarifying_answers') or 'None'}"
                )
            ),
        ],
    )
    return {"search_plan": plan}


def fetch_postings_node(state: ScoutState) -> dict[str, Any]:
    """Use LLM tool-calling (@tool search_jobs_adzuna) to fetch and deduplicate postings."""
    llm = get_llm(temperature=0.0).bind_tools([search_jobs_adzuna])
    plan = state["search_plan"]
    assert plan is not None

    ai_msg = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a job-market data collector. Call `search_jobs_adzuna` for the title variants "
                    "in the search plan to gather real job postings. Make 1 to 3 tool calls."
                )
            ),
            HumanMessage(content=f"SearchPlan: {plan.model_dump_json()}"),
        ]
    )

    collected: list[JobPosting] = list(state.get("postings") or [])
    errors: list[str] = list(state.get("fetch_errors") or [])

    tool_calls = getattr(ai_msg, "tool_calls", None) or []
    if not tool_calls:
        # Fallback direct call if model didn't emit tool_calls
        res = search_jobs_adzuna.invoke(
            {
                "query": plan.title_variants[0],
                "location": plan.location,
                "country_code": plan.country_code,
                "max_days_old": plan.date_range_days,
                "results_per_page": 50,
                "page": 1,
            }
        )
        if res.get("error"):
            errors.append(res["error"])
        for item in res.get("postings", []):
            collected.append(JobPosting.model_validate(item))
    else:
        for tc in tool_calls:
            res = search_jobs_adzuna.invoke(tc["args"])
            if res.get("error"):
                errors.append(res["error"])
            for item in res.get("postings", []):
                collected.append(JobPosting.model_validate(item))

    deduped = deduplicate_postings(collected)
    return {
        "postings": deduped,
        "fetch_errors": errors,
    }


def broaden_search_node(state: ScoutState) -> dict[str, Any]:
    """Broaden the SearchPlan when too few postings were found (max 2 retries)."""
    llm = get_llm(temperature=0.0)
    plan = state["search_plan"]
    retry_num = state.get("retry_count", 0) + 1

    broader_plan = invoke_structured(
        llm,
        SearchPlan,
        [
            SystemMessage(
                content=(
                    "The previous search returned too few postings. Broaden the SearchPlan: "
                    "use more general/synonymous title variants, expand date_range_days (up to 60-90), "
                    "or broaden the location (e.g. city -> state/country)."
                )
            ),
            HumanMessage(
                content=(
                    f"Previous plan: {plan.model_dump_json() if plan else '{}'}\n"
                    f"Postings found so far: {len(state.get('postings') or [])}\n"
                    f"Retry number: {retry_num}"
                )
            ),
        ],
    )
    return {
        "search_plan": broader_plan,
        "retry_count": retry_num,
    }


def analyse_batch_node(state: dict[str, Any]) -> dict[str, Any]:
    """Analyse a single batch of postings (invoked in parallel via LangGraph Send)."""
    batch_index: int = state["batch_index"]
    batch: list[JobPosting] = [
        p if isinstance(p, JobPosting) else JobPosting.model_validate(p)
        for p in state["batch"]
    ]
    llm = get_llm(temperature=0.0)

    compact_rows = [
        {
            "title": p.title,
            "company": p.company,
            "created": p.created,
            "annual_min": p.annual_salary_min,
            "annual_max": p.annual_salary_max,
            "currency": p.currency,
            "desc": p.description[:400],
        }
        for p in batch
    ]

    analysis = invoke_structured(
        llm,
        BatchAnalysis,
        [
            SystemMessage(
                content=(
                    "Analyse this batch of job postings across three dimensions:\n"
                    "1. Demand & volume: posting_count, recent_14d_count, top_employers (counts).\n"
                    "2. Compensation: disclosed_pay_count, annual_salaries_mid (midpoint of annual_min & annual_max "
                    "for postings that have salary), currency.\n"
                    "3. Skills: skills_counts — count each skill AT MOST ONCE per posting, and merge spelling "
                    "variants (e.g. 'Postgres' & 'PostgreSQL' -> 'PostgreSQL', 'JS' & 'JavaScript' -> 'JavaScript')."
                )
            ),
            HumanMessage(content=f"Batch {batch_index} ({len(batch)} postings):\n{compact_rows}"),
        ],
    )
    analysis.batch_index = batch_index
    analysis.posting_count = len(batch)
    return {"batch_analyses": [analysis]}


def _render_markdown(brief: MarketBrief) -> str:
    """Render a MarketBrief Pydantic model into clean, client-ready Markdown."""
    lines = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        "## Summary",
        brief.summary,
        "",
        f"## Hiring Outlook: **{brief.hiring_outlook}**",
        f"> {brief.hiring_outlook_reason}",
        "",
        "## Key Insights",
    ]
    for ins in brief.insights:
        lines.append(
            f"- **[{ins.dimension}]** ({ins.confidence} confidence · {ins.evidence_count} postings): {ins.finding}"
        )
    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_title}",
            f"- **Target Salary Band:** {brief.recommendations.salary_band}",
            f"- **Top Skills to Lead With:** {', '.join(brief.recommendations.top_skills)}",
            "",
            "## Run Notes",
            f"- **Postings Analysed:** {brief.run_notes.postings_analysed}",
            f"- **Search Retries Used:** {brief.run_notes.retries_used}",
        ]
    )
    if brief.run_notes.questions_asked:
        lines.append(f"- **Clarifying Questions Asked:** {'; '.join(brief.run_notes.questions_asked)}")
        lines.append(f"- **User Answers:** {brief.run_notes.answers_given or 'N/A'}")
    if brief.run_notes.assumptions:
        lines.append(f"- **Assumptions:** {'; '.join(brief.run_notes.assumptions)}")
    return "\n".join(lines)


def merge_and_write_brief_node(state: ScoutState) -> dict[str, Any]:
    """Merge parallel batch analyses and generate the structured MarketBrief."""
    analyses = state.get("batch_analyses") or []
    total_postings = len(state.get("postings") or [])

    employer_counts: Counter[str] = Counter()
    skill_counts: Counter[str] = Counter()
    all_salaries: list[float] = []
    disclosed_pay = 0
    recent_14d = 0
    currency = (state["hiring_request"].currency if state.get("hiring_request") else None) or "USD"

    for b in analyses:
        employer_counts.update(b.top_employers)
        skill_counts.update(b.skills_counts)
        all_salaries.extend(b.annual_salaries_mid)
        disclosed_pay += b.disclosed_pay_count
        recent_14d += b.recent_14d_count
        if b.currency:
            currency = b.currency

    salary_stats: dict[str, Any] = {"disclosed_pay_count": disclosed_pay, "currency": currency}
    if all_salaries:
        sorted_sal = sorted(all_salaries)
        n = len(sorted_sal)
        salary_stats["median"] = round(statistics.median(sorted_sal), 2)
        salary_stats["p25"] = round(sorted_sal[max(0, int(0.25 * (n - 1)))], 2)
        salary_stats["p75"] = round(sorted_sal[min(n - 1, int(0.75 * (n - 1)))], 2)

    aggregated = {
        "total_postings": total_postings,
        "recent_14d_count": recent_14d,
        "top_employers": employer_counts.most_common(5),
        "top_skills": skill_counts.most_common(12),
        "salary_stats": salary_stats,
        "retries_used": state.get("retry_count", 0),
        "fetch_errors": state.get("fetch_errors", []),
    }

    llm = get_llm(temperature=0.0)
    req = state["hiring_request"]
    brief = invoke_structured(
        llm,
        MarketBrief,
        [
            SystemMessage(
                content=(
                    "Write a concise, evidence-backed MarketBrief for a Customer Success Manager to hand to a client. "
                    "Every number must trace back to the aggregated metrics. "
                    "Set confidence tags using: High (>=25 postings, consistent), Medium (10-24 or mixed), Low (<10). "
                    "If retries_used == 2 and postings are still low, note that in run_notes.assumptions."
                )
            ),
            HumanMessage(
                content=(
                    f"Role: {req.role if req else state['raw_request']}\n"
                    f"Location: {req.location if req else 'Unknown'}\n"
                    f"Questions asked: {state.get('clarifying_questions', [])}\n"
                    f"Answers given: {state.get('clarifying_answers')}\n"
                    f"Aggregated metrics: {aggregated}"
                )
            ),
        ],
    )

    return {
        "aggregated_metrics": aggregated,
        "market_brief": brief,
        "brief_markdown": _render_markdown(brief),
    }
