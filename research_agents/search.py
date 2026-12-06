"""Search providers used by the researcher agent.

* WikipediaSearch: free, no API key (MediaWiki REST API).
* TavilySearch:    web search built for LLM agents (TAVILY_API_KEY).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Protocol

import httpx

_TAG_RE = re.compile(r"<[^>]+>")
# Wikimedia rejects (HTTP 403) clients whose User-Agent has no contact details:
# https://meta.wikimedia.org/wiki/User-Agent_policy . Set your own contact in production.
DEFAULT_USER_AGENT = (
    "langgraph-research-agents/1.0 (https://github.com/satejrajeshirke/langgraph-research-agents)"
)


@dataclass
class SearchResult:
    title: str
    url: str
    content: str


class SearchProvider(Protocol):
    def search(self, query: str, k: int = 3) -> list[SearchResult]: ...


class WikipediaSearch:
    API = "https://en.wikipedia.org/w/api.php"

    def __init__(self, timeout: float = 15.0) -> None:
        user_agent = os.getenv("WIKIPEDIA_USER_AGENT", DEFAULT_USER_AGENT)
        self._client = httpx.Client(timeout=timeout, headers={"User-Agent": user_agent})

    def _get(self, params: dict) -> dict:
        resp = self._client.get(self.API, params={**params, "format": "json"})
        if resp.status_code == 403:
            raise RuntimeError(
                "Wikipedia refused the request (403). Set WIKIPEDIA_USER_AGENT to "
                "'app-name/1.0 (your-email-or-url)' per the Wikimedia User-Agent policy."
            )
        resp.raise_for_status()
        return resp.json()

    def search(self, query: str, k: int = 3) -> list[SearchResult]:
        hits = self._get({"action": "query", "list": "search", "srsearch": query, "srlimit": k})["query"]["search"]
        if not hits:
            return []
        titles = [h["title"] for h in hits]
        pages = self._get(
            {"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1, "titles": "|".join(titles)}
        )["query"]["pages"]
        extracts = {p["title"]: p.get("extract", "") for p in pages.values()}
        return [
            SearchResult(
                title=t,
                url="https://en.wikipedia.org/wiki/" + t.replace(" ", "_"),
                content=(extracts.get(t) or _TAG_RE.sub("", h.get("snippet", "")))[:1500],
            )
            for t, h in zip(titles, hits)
        ]


class TavilySearch:
    def __init__(self, api_key: str | None = None, timeout: float = 20.0) -> None:
        self.api_key = api_key or os.environ["TAVILY_API_KEY"]
        self._client = httpx.Client(timeout=timeout)

    def search(self, query: str, k: int = 3) -> list[SearchResult]:
        resp = self._client.post(
            "https://api.tavily.com/search",
            json={"api_key": self.api_key, "query": query, "max_results": k},
        )
        resp.raise_for_status()
        return [
            SearchResult(r["title"], r["url"], r["content"][:1500]) for r in resp.json().get("results", [])
        ]


def build_search(name: str | None = None) -> SearchProvider:
    name = name or os.getenv("SEARCH_PROVIDER", "wikipedia")
    if name == "tavily":
        return TavilySearch()
    if name == "wikipedia":
        return WikipediaSearch()
    raise ValueError(f"Unknown search provider {name!r}")
