# LangGraph Multi-Agent Researcher

![CI](https://github.com/satejrajeshirke/langgraph-research-agents/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agent-1C3C3C)

A team of AI agents built with **LangGraph** that turns a topic into a **cited research report**. A planner splits the topic into sub-questions, **parallel researcher agents** search and take notes, a writer drafts the report, and a **critic agent sends it back for revision** until it is good enough or the revision budget runs out.

```
                    ┌──────────────┐
   topic ─────────► │   planner    │  structured output: 2-5 sub-questions
                    └──────┬───────┘
              Send API     │  fan-out (map)
        ┌──────────────────┼──────────────────┐
        ▼                  ▼                  ▼
  ┌────────────┐     ┌────────────┐     ┌────────────┐
  │ researcher │     │ researcher │     │ researcher │   run in parallel; search + notes
  └─────┬──────┘     └─────┬──────┘     └─────┬──────┘
        └──────────────────┼──────────────────┘
                           ▼  reduce (operator.add)
                    ┌──────────────┐
             ┌────► │    writer    │  markdown report with [n] citations
             │      └──────┬───────┘
  feedback   │             ▼
  (issues)   │      ┌──────────────┐
             └───── │    critic    │  structured review: score, approved, issues
   not approved     └──────┬───────┘
   & budget left           ▼ approved or budget spent
                    ┌──────────────┐
                    │   finalize   │  append verified source list ──► report
                    └──────────────┘
```

## LangGraph patterns used

- **Map-reduce with the `Send` API.** One researcher runs per sub-question, in parallel, and their findings merge through an `Annotated[list, operator.add]` reducer.
- **Cyclic graph with a conditional edge.** The writer and critic loop is a real cycle, capped by `max_revisions`.
- **Structured outputs.** Pydantic models (`Plan`, `Notes`, `Review`) through `with_structured_output`, so agents exchange typed data instead of parsing free text.
- **Grounded citations.** The source list is built **in code** from real search results and deduplicated by URL, never written by the LLM, so links cannot be invented.
- **Fault isolation.** If one sub-question's search fails, the error is recorded as a finding and the run continues.
- **Streaming.** `graph.stream(stream_mode="updates")` is exposed as **Server-Sent Events**, so a UI can show each agent's progress live.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env        # set GROQ_API_KEY (free tier) or another provider; set WIKIPEDIA_USER_AGENT

python -m research_agents.app "How do vector databases index embeddings?" --out report.md
```

Each agent prints as it finishes:

```
[planner]    {"sub_questions": ["What is an embedding?", "How does HNSW work?", ...]}
[researcher] {"question": "How does HNSW work?", "sources": 3}
[writer]     {"revision": 0, "chars": 2841}
[critic]     {"score": 6, "approved": false, "issues": ["Section 2 lacks citations"]}
[writer]     {"revision": 1, "chars": 3120}
[critic]     {"score": 8, "approved": true, "issues": []}
```
*(Illustrative output. The content depends on the model and search results.)*

### API

```bash
uvicorn research_agents.app:api --reload
curl -X POST localhost:8000/research -H "Content-Type: application/json" -d '{"topic": "History of the transformer architecture"}'
curl -N -X POST localhost:8000/research/stream -H "Content-Type: application/json" -d '{"topic": "Agentic RAG"}'
```

| Method | Path | Returns |
|---|---|---|
| `POST` | `/research` | `{report, trace}` |
| `POST` | `/research/stream` | `text/event-stream`, one event per agent step, then `done` with the report |

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `LLM_MODEL` | `groq:llama-3.3-70b-versatile` | Any LangChain model with structured output, e.g. `google_genai:gemini-2.5-flash`, `anthropic:claude-sonnet-5-5` |
| `SEARCH_PROVIDER` | `wikipedia` | `wikipedia` (free, no key) or `tavily` (`TAVILY_API_KEY`) |
| `WIKIPEDIA_USER_AGENT` | project URL | Wikimedia [requires contact details](https://meta.wikimedia.org/wiki/User-Agent_policy) in the User-Agent. Set your own. |

## Tests

```bash
pytest -q
```

The graph runs end to end with a fake LLM and fake search. The tests cover parallel fan-out and merge, the critic revision loop, the revision budget, a failing search, source deduplication, streaming event order, the SSE endpoint and the Wikipedia client (mocked HTTP).

## License

MIT
