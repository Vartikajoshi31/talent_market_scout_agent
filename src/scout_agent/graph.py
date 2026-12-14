"""LangGraph StateGraph definition for the Talent Market Scout Agent."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send

from scout_agent.nodes import (
    analyse_batch_node,
    broaden_search_node,
    clarify_node,
    fetch_postings_node,
    intake_node,
    merge_and_write_brief_node,
    plan_search_node,
)
from scout_agent.state import ScoutState

BATCH_SIZE = 50


def route_after_intake(state: ScoutState) -> str:
    """Route to clarify_node if request is ambiguous, else skip to plan_search_node."""
    if state.get("is_clear", False):
        return "plan_search"
    return "clarify"


def route_after_fetch(state: ScoutState) -> str | list[Send]:
    """Route to broaden_search if too few postings (< threshold) and retries < 2; else fan out batches."""
    postings = state.get("postings") or []
    threshold = state.get("min_postings_threshold", 10)
    retries = state.get("retry_count", 0)

    if len(postings) < threshold and retries < 2:
        return "broaden_search"

    if not postings:
        return "merge_and_write_brief"

    sends: list[Send] = []
    for idx, i in enumerate(range(0, len(postings), BATCH_SIZE)):
        batch = postings[i : i + BATCH_SIZE]
        sends.append(
            Send(
                "analyse_batch",
                {
                    "batch_index": idx,
                    "batch": batch,
                },
            )
        )
    return sends


def build_graph(checkpointer=None, store=None):
    """Compile and return the Talent Market Scout StateGraph."""
    builder = StateGraph(ScoutState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("analyse_batch", analyse_batch_node)
    builder.add_node("merge_and_write_brief", merge_and_write_brief_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "plan_search")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        ["broaden_search", "analyse_batch", "merge_and_write_brief"],
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyse_batch", "merge_and_write_brief")
    builder.add_edge("merge_and_write_brief", END)

    return builder.compile(
        checkpointer=checkpointer or MemorySaver(),
        store=store or InMemoryStore(),
    )
