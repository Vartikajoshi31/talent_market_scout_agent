"""Typed LangGraph state schema for the Talent Market Scout Agent."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from scout_agent.schemas import (
    BatchAnalysis,
    HiringRequest,
    JobPosting,
    MarketBrief,
    SearchPlan,
)


class ScoutState(TypedDict):
    """Graph state passed between nodes in the Talent Market Scout workflow."""

    # Raw user input
    raw_request: str
    user_id: str

    # Step 1: Structured intake
    hiring_request: HiringRequest | None

    # Step 2: Human-in-the-loop clarification
    is_clear: bool
    clarifying_questions: list[str]
    clarifying_answers: str | None

    # Step 3: Search planning & fetching
    search_plan: SearchPlan | None
    postings: list[JobPosting]
    retry_count: int
    fetch_errors: list[str]
    min_postings_threshold: int

    # Step 4: Parallel batch analysis (reduced via operator.add)
    batch_analyses: Annotated[list[BatchAnalysis], operator.add]
    aggregated_metrics: dict

    # Step 5: Final structured output
    market_brief: MarketBrief | None
    brief_markdown: str
