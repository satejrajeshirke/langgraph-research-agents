"""Multi-agent research pipeline built with LangGraph.

    planner ──► (Send × N) researcher ──► writer ──► critic ──┐
                     parallel map-reduce            ▲         │ not approved and
                                                    └─────────┘ revisions left
                                                              │
                                                              ▼ approved / budget spent
                                                             END
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from research_agents.search import SearchProvider


# ------------------------------------------------------------------ structured outputs
class Plan(BaseModel):
    sub_questions: list[str] = Field(
        description="2-5 focused, non-overlapping questions that together cover the topic",
        min_length=1,
        max_length=5,
    )


class Notes(BaseModel):
    summary: str = Field(description="3-5 sentence answer to the sub-question, using only the sources")
    key_facts: list[str] = Field(description="Specific facts, numbers or names from the sources")


class Review(BaseModel):
    score: int = Field(ge=1, le=10, description="Overall quality, 10 = publishable")
    approved: bool = Field(description="True if the report needs no further revision")
    issues: list[str] = Field(default_factory=list, description="Concrete problems to fix")


# ------------------------------------------------------------------ state
class Finding(TypedDict):
    question: str
    summary: str
    key_facts: list[str]
    sources: list[dict]  # [{"title", "url"}]


class ResearchState(TypedDict, total=False):
    topic: str
    max_revisions: int
    sub_questions: list[str]
    findings: Annotated[list[Finding], operator.add]  # reducer: parallel workers append
    draft: str
    review: dict
    revisions: int
    report: str


class WorkerState(TypedDict):
    topic: str
    question: str


# ------------------------------------------------------------------ prompts
PLANNER_PROMPT = (
    "You are a research lead. Break the topic into 2-5 focused sub-questions that can each be "
    "answered with a web or encyclopedia search. Avoid overlap."
)
RESEARCHER_PROMPT = (
    "You are a meticulous researcher. Answer the sub-question using ONLY the search results "
    "provided. If they do not answer it, say so. Never invent facts."
)
WRITER_PROMPT = (
    "You are a technical writer. Write a well-structured markdown report (title, short intro, "
    "one section per theme, conclusion). Cite sources inline as [n] using the numbered source "
    "list. Use only information from the research notes. Do not write a sources section; it "
    "is appended automatically."
)
CRITIC_PROMPT = (
    "You are a demanding editor. Check the report for unsupported claims, missing citations, "
    "gaps against the sub-questions, and poor structure. Approve only if it is ready to publish."
)


def number_sources(findings: list[Finding]) -> list[dict]:
    """Deduplicate sources across findings by URL, preserving first-seen order."""
    seen: dict[str, dict] = {}
    for f in findings:
        for s in f["sources"]:
            seen.setdefault(s["url"], {"n": len(seen) + 1, **s})
    return list(seen.values())


def render_sources(sources: list[dict]) -> str:
    if not sources:
        return ""
    lines = "\n".join(f"{s['n']}. [{s['title']}]({s['url']})" for s in sources)
    return f"\n\n## Sources\n\n{lines}\n"


# ------------------------------------------------------------------ graph
def build_graph(llm: Any, search: SearchProvider, results_per_query: int = 3):
    """Compile the research graph. `llm` is any LangChain chat model with structured output."""
    planner_llm = llm.with_structured_output(Plan)
    notes_llm = llm.with_structured_output(Notes)
    critic_llm = llm.with_structured_output(Review)

    def planner(state: ResearchState) -> dict:
        plan: Plan = planner_llm.invoke(
            [SystemMessage(PLANNER_PROMPT), HumanMessage(f"Topic: {state['topic']}")]
        )
        return {"sub_questions": plan.sub_questions[:5], "revisions": 0}

    def fan_out(state: ResearchState) -> list[Send]:
        return [Send("researcher", {"topic": state["topic"], "question": q}) for q in state["sub_questions"]]

    def researcher(state: WorkerState) -> dict:
        try:
            results = search.search(state["question"], k=results_per_query)
        except Exception as exc:  # one failed search must not kill the whole run
            results, error = [], str(exc)
        else:
            error = ""
        if not results:
            finding: Finding = {
                "question": state["question"],
                "summary": f"No sources found{f' (search error: {error})' if error else ''}.",
                "key_facts": [],
                "sources": [],
            }
            return {"findings": [finding]}
        context = "\n\n".join(f"### {r.title} ({r.url})\n{r.content}" for r in results)
        notes: Notes = notes_llm.invoke(
            [
                SystemMessage(RESEARCHER_PROMPT),
                HumanMessage(f"Overall topic: {state['topic']}\nSub-question: {state['question']}\n\nSearch results:\n{context}"),
            ]
        )
        finding = {
            "question": state["question"],
            "summary": notes.summary,
            "key_facts": notes.key_facts,
            "sources": [{"title": r.title, "url": r.url} for r in results],
        }
        return {"findings": [finding]}

    def writer(state: ResearchState) -> dict:
        sources = number_sources(state["findings"])
        index = {s["url"]: s["n"] for s in sources}
        blocks = []
        for f in state["findings"]:
            refs = ", ".join("[%d]" % index[s["url"]] for s in f["sources"]) or "none"
            facts = "; ".join(f["key_facts"])
            blocks.append(
                f"Sub-question: {f['question']}\nSummary: {f['summary']}\nFacts: {facts}\nSources: {refs}"
            )
        notes = "\n\n".join(blocks)
        request = f"Topic: {state['topic']}\n\nResearch notes:\n{notes}"
        review = state.get("review")
        if review and state.get("draft"):
            request += (
                f"\n\nPrevious draft:\n{state['draft']}\n\nEditor feedback to address:\n- "
                + "\n- ".join(review["issues"] or ["Improve overall quality."])
            )
        draft = str(llm.invoke([SystemMessage(WRITER_PROMPT), HumanMessage(request)]).content).strip()
        return {"draft": draft, "revisions": state.get("revisions", 0) + (1 if review else 0)}

    def critic(state: ResearchState) -> dict:
        review: Review = critic_llm.invoke(
            [
                SystemMessage(CRITIC_PROMPT),
                HumanMessage(
                    f"Topic: {state['topic']}\nSub-questions: {state['sub_questions']}\n\nReport:\n{state['draft']}"
                ),
            ]
        )
        return {"review": review.model_dump()}

    def route_after_critic(state: ResearchState) -> str:
        if state["review"]["approved"] or state.get("revisions", 0) >= state.get("max_revisions", 2):
            return "finalize"
        return "writer"

    def finalize(state: ResearchState) -> dict:
        return {"report": state["draft"] + render_sources(number_sources(state["findings"]))}

    g = StateGraph(ResearchState)
    g.add_node("planner", planner)
    g.add_node("researcher", researcher)
    g.add_node("writer", writer)
    g.add_node("critic", critic)
    g.add_node("finalize", finalize)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", fan_out, ["researcher"])
    g.add_edge("researcher", "writer")
    g.add_edge("writer", "critic")
    g.add_conditional_edges("critic", route_after_critic, ["writer", "finalize"])
    g.add_edge("finalize", END)
    return g.compile()
