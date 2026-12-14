"""CLI entrypoint for running the Talent Market Scout Agent."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from scout_agent.graph import build_graph


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("request", help="Hiring request, e.g. 'Data Analyst, Bangalore'")
    parser.add_argument("--user-id", default="default", help="User ID for long-term memory")
    parser.add_argument("--out-dir", default="", help="Optional directory to save brief.json and brief.md")
    args = parser.parse_args()

    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "raw_request": args.request,
        "user_id": args.user_id,
        "batch_analyses": [],
    }

    result = graph.invoke(initial_state, config=config)

    # Handle HITL interrupt() loop
    while "__interrupt__" in result:
        interrupts = result["__interrupt__"]
        payload = interrupts[0].value if interrupts else {}
        questions = payload.get("questions", [])
        print("\n--- Clarifying Questions ---")
        for idx, q in enumerate(questions, 1):
            print(f"{idx}. {q}")
        answer = input("\nYour answer: ").strip()
        result = graph.invoke(Command(resume=answer), config=config)

    brief = result.get("market_brief")
    md = result.get("brief_markdown", "")
    print("\n" + md)

    if args.out_dir and brief is not None:
        out_path = Path(args.out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "brief.json").write_text(
            json.dumps(brief.model_dump(), indent=2), encoding="utf-8"
        )
        (out_path / "brief.md").write_text(md, encoding="utf-8")
        print(f"\nSaved outputs to {out_path}")


if __name__ == "__main__":
    main()
