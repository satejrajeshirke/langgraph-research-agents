import json
import re
import threading

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from research_agents.app import api, run_events
from research_agents.graph import Notes, Plan, Review, build_graph, number_sources
from research_agents.search import SearchResult


class FakeLLM:
    """Stands in for a chat model. Structured outputs are produced by per-schema functions of the
    prompt, so parallel researcher calls get deterministic answers regardless of thread order."""

    def __init__(self, reviews: list[Review], sub_questions=("What is A?", "What is B?")):
        self._reviews = list(reviews)
        self._lock = threading.Lock()
        self.sub_questions = list(sub_questions)
        self.writer_prompts: list[str] = []

    def with_structured_output(self, schema):
        def respond(messages):
            prompt = messages[-1].content
            if schema is Plan:
                return Plan(sub_questions=self.sub_questions)
            if schema is Notes:
                q = re.search(r"Sub-question: (.*)", prompt).group(1)
                return Notes(summary=f"Answer to {q}", key_facts=[f"fact about {q}"])
            if schema is Review:
                with self._lock:
                    return self._reviews.pop(0)
            raise AssertionError(schema)

        return RunnableLambda(respond)

    def invoke(self, messages):
        self.writer_prompts.append(messages[-1].content)
        return AIMessage(content=f"# Report v{len(self.writer_prompts)}\nA is a thing [1]. B too [2].")


class FakeSearch:
    def __init__(self, fail_on: str | None = None):
        self.fail_on = fail_on

    def search(self, query, k=3):
        if self.fail_on and self.fail_on in query:
            raise RuntimeError("search API down")
        slug = query.split()[-1].strip("?")
        return [SearchResult(f"Page {slug}", f"https://example.org/{slug}", f"{slug} content")]


APPROVE = Review(score=9, approved=True, issues=[])
REJECT = Review(score=5, approved=False, issues=["Add numbers"])


def run(llm, search=None, max_revisions=2):
    graph = build_graph(llm, search or FakeSearch())
    return graph.invoke({"topic": "A and B", "max_revisions": max_revisions})


def test_happy_path_one_draft():
    llm = FakeLLM([APPROVE])
    state = run(llm)
    assert state["sub_questions"] == ["What is A?", "What is B?"]
    assert len(state["findings"]) == 2  # parallel workers merged by the reducer
    assert state["revisions"] == 0
    assert state["report"].startswith("# Report v1")
    assert "## Sources" in state["report"] and "https://example.org/A" in state["report"]


def test_critic_loop_revises_with_feedback():
    llm = FakeLLM([REJECT, APPROVE])
    state = run(llm)
    assert state["revisions"] == 1
    assert state["report"].startswith("# Report v2")
    assert "Editor feedback" in llm.writer_prompts[1] and "Add numbers" in llm.writer_prompts[1]


def test_revision_budget_stops_the_loop():
    llm = FakeLLM([REJECT, REJECT, REJECT, REJECT])
    state = run(llm, max_revisions=2)
    assert state["revisions"] == 2 and len(llm.writer_prompts) == 3
    assert state["review"]["approved"] is False


def test_failed_search_does_not_crash_run():
    state = run(FakeLLM([APPROVE]), FakeSearch(fail_on="B"))
    failed = next(f for f in state["findings"] if "B" in f["question"])
    assert "search API down" in failed["summary"] and failed["sources"] == []


def test_sources_are_deduplicated_and_numbered():
    findings = [
        {"question": "q1", "summary": "", "key_facts": [], "sources": [{"title": "X", "url": "u1"}, {"title": "Y", "url": "u2"}]},
        {"question": "q2", "summary": "", "key_facts": [], "sources": [{"title": "Y", "url": "u2"}, {"title": "Z", "url": "u3"}]},
    ]
    assert [(s["n"], s["url"]) for s in number_sources(findings)] == [(1, "u1"), (2, "u2"), (3, "u3")]


def test_event_stream_order():
    graph = build_graph(FakeLLM([REJECT, APPROVE]), FakeSearch())
    nodes = [e["node"] for e in run_events(graph, "A and B")]
    assert nodes == ["planner", "researcher", "researcher", "writer", "critic", "writer", "critic", "finalize", "done"]


@pytest.fixture
def client():
    api.state.graph = build_graph(FakeLLM([APPROVE, APPROVE]), FakeSearch())
    with TestClient(api) as c:
        yield c
    del api.state.graph


def test_api_research(client):
    body = client.post("/research", json={"topic": "A and B"}).json()
    assert "## Sources" in body["report"]
    assert body["trace"][0]["node"] == "planner"


def test_api_stream_is_sse(client):
    resp = client.post("/research/stream", json={"topic": "A and B"})
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]
    assert events[-1]["node"] == "done" and events[-1]["report"]


def test_api_validates_input(client):
    assert client.post("/research", json={"topic": "x"}).status_code == 422


def test_wikipedia_403_gives_actionable_error(monkeypatch):
    import httpx

    from research_agents.search import WikipediaSearch

    ws = WikipediaSearch()
    ws._client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(403, text="robot policy")))
    with pytest.raises(RuntimeError, match="WIKIPEDIA_USER_AGENT"):
        ws.search("anything")


def test_wikipedia_parses_search_and_extracts():
    import httpx

    from research_agents.search import WikipediaSearch

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.params.get("list") == "search":
            return httpx.Response(200, json={"query": {"search": [{"title": "Retrieval augmented generation", "snippet": "x"}]}})
        return httpx.Response(200, json={"query": {"pages": {"1": {"title": "Retrieval augmented generation", "extract": "RAG combines retrieval with generation."}}}})

    ws = WikipediaSearch()
    ws._client = httpx.Client(transport=httpx.MockTransport(handler))
    [r] = ws.search("rag")
    assert r.url == "https://en.wikipedia.org/wiki/Retrieval_augmented_generation"
    assert r.content.startswith("RAG combines")
