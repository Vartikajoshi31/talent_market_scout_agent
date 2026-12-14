"""Minimal Streamlit UI for the Talent Market Scout Agent with HITL pause/resume."""

from __future__ import annotations

import json
import uuid

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

from scout_agent.graph import build_graph

load_dotenv()

st.set_page_config(page_title="Talent Market Scout Agent", layout="centered")
st.title("Talent Market Scout Agent")
st.caption("Evidence-backed talent market briefs powered by LangGraph & Adzuna")

if "graph" not in st.session_state:
    st.session_state.graph = build_graph()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "run_state" not in st.session_state:
    st.session_state.run_state = None

with st.form("request_form"):
    raw_request = st.text_input(
        "Hiring Request",
        placeholder="e.g. Data Analyst, Bangalore or Engineer, Texas",
    )
    user_id = st.text_input("User ID (for currency memory)", value="default")
    submitted = st.form_submit_button("Run Scout")

if submitted and raw_request.strip():
    st.session_state.thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    st.session_state.run_state = st.session_state.graph.invoke(
        {"raw_request": raw_request.strip(), "user_id": user_id.strip(), "batch_analyses": []},
        config=config,
    )

state = st.session_state.run_state
if state and "__interrupt__" in state:
    payload = state["__interrupt__"][0].value
    st.warning("The agent needs clarification before searching:")
    for i, q in enumerate(payload.get("questions", []), 1):
        st.write(f"**{i}. {q}**")
    with st.form("clarify_form"):
        answer = st.text_area("Your answers")
        resumed = st.form_submit_button("Resume")
    if resumed and answer.strip():
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        st.session_state.run_state = st.session_state.graph.invoke(
            Command(resume=answer.strip()),
            config=config,
        )
        st.rerun()

elif state and state.get("market_brief"):
    st.markdown(state["brief_markdown"])
    with st.expander("View Raw JSON"):
        st.code(json.dumps(state["market_brief"].model_dump(), indent=2), language="json")
