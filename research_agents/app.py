"""CLI and FastAPI (with Server-Sent Events streaming) for the research agents."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator
from functools import lru_cache

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from research_agents.graph import build_graph
from research_agents.search import build_search


def make_llm():
    from langchain.chat_models import init_chat_model

    return init_chat_model(os.getenv("LLM_MODEL", "groq:llama-3.3-70b-versatile"), temperature=0.2)


@lru_cache
def default_graph():
    return build_graph(make_llm(), build_search())


def run_events(graph, topic: str, max_revisions: int = 2) -> Iterator[dict]:
    """Yield one event per finished node, then a final event with the report."""
    final: dict = {}
    for update in graph.stream({"topic": topic, "max_revisions": max_revisions}, stream_mode="updates"):
        for node, data in update.items():
            data = data or {}
            event: dict = {"node": node}
            if node == "planner":
                event["sub_questions"] = data["sub_questions"]
            elif node == "researcher":
                f = data["findings"][0]
                event.update(question=f["question"], sources=len(f["sources"]))
            elif node == "writer":
                event.update(revision=data["revisions"], chars=len(data["draft"]))
            elif node == "critic":
                event.update(**data["review"])
            elif node == "finalize":
                final = data
            yield event
    yield {"node": "done", "report": final.get("report", "")}


# ------------------------------------------------------------------ API
api = FastAPI(title="LangGraph Research Agents", version="1.0.0")


class ResearchIn(BaseModel):
    topic: str = Field(min_length=3, max_length=300)
    max_revisions: int = Field(default=2, ge=0, le=4)


def _graph():
    return getattr(api.state, "graph", None) or default_graph()


@api.get("/health")
def health() -> dict:
    return {"status": "ok"}


@api.post("/research")
def research(body: ResearchIn) -> dict:
    events = list(run_events(_graph(), body.topic, body.max_revisions))
    return {"report": events[-1]["report"], "trace": events[:-1]}


@api.post("/research/stream")
def research_stream(body: ResearchIn) -> StreamingResponse:
    def sse() -> Iterator[str]:
        for event in run_events(_graph(), body.topic, body.max_revisions):
            yield f"event: {event['node']}\ndata: {json.dumps(event)}\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


# ------------------------------------------------------------------ CLI
def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-agent research with LangGraph")
    parser.add_argument("topic")
    parser.add_argument("--max-revisions", type=int, default=2)
    parser.add_argument("--out", help="Write the final report to this markdown file")
    args = parser.parse_args()

    for event in run_events(default_graph(), args.topic, args.max_revisions):
        node = event.pop("node")
        if node == "done":
            report = event["report"]
            print("\n" + report)
            if args.out:
                with open(args.out, "w", encoding="utf-8") as fh:
                    fh.write(report)
                print(f"\nSaved to {args.out}")
        else:
            print(f"[{node}] {json.dumps(event)[:160]}")


if __name__ == "__main__":
    main()
