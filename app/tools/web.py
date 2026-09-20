"""Web tools: search, fetch, and targeted extraction.

Search has three interchangeable backends (Tavily, Serper, DuckDuckGo) selected
by configuration. DuckDuckGo needs no API key, so a fresh clone can run the
research demos immediately; the paid backends return better results and are a
one-line config change.

If the configured provider fails, we fall back to DuckDuckGo before giving up -
a search outage should degrade the agent's results, not end its task.
"""

from __future__ import annotations

import html
import re
from typing import Any
from urllib.parse import parse_qs, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from app.services.net_guard import UrlNotAllowed, assert_url_allowed
from app.tools.base import (
    Permission,
    RiskLevel,
    Tool,
    ToolContext,
    ToolError,
    ToolErrorCode,
    ToolFailure,
    ToolResult,
)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 AgentOS/0.1"
)


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str = ""
    rank: int = 0


# ------------------------------------------------------------- web_search


class WebSearchTool(Tool):
    name = "web_search"
    category = "web"
    description = (
        "Search the public web and return ranked results (title, URL, snippet). "
        "Use this to discover sources for a research question. It returns "
        "snippets only - follow up with browse_webpage on the promising URLs to "
        "read the actual content before drawing conclusions."
    )
    permission = Permission.AUTO
    risk = RiskLevel.LOW
    side_effect = False
    timeout_s = 45.0
    max_attempts = 3

    class Input(BaseModel):
        query: str = Field(description="The search query. Be specific.")
        max_results: int = Field(
            default=8, ge=1, le=25, description="How many results to return."
        )

    class Output(BaseModel):
        query: str
        provider: str
        results: list[SearchResult]

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        settings = ctx.settings
        provider = settings.web_search_provider
        attempted: list[str] = []
        results: list[SearchResult] = []

        for candidate in _provider_order(provider):
            attempted.append(candidate)
            try:
                results = await _search_with(candidate, args.query, args.max_results, settings)
            except ToolFailure:
                raise
            except Exception:
                results = []
            if results:
                provider = candidate
                break

        if not results:
            raise ToolFailure(
                f"no search results for {args.query!r} (tried: {', '.join(attempted)})",
                code=ToolErrorCode.UPSTREAM_ERROR,
                retryable=True,
                recovery_hint=(
                    "Try a shorter or differently-worded query, or use "
                    "search_knowledge_base if the answer may be in uploaded documents."
                ),
            )

        return ToolResult(
            status="ok",
            summary=f"Found {len(results)} results for '{args.query}' via {provider}",
            output=self.Output(
                query=args.query, provider=provider, results=results
            ).model_dump(),
            metadata={"provider": provider, "attempted": attempted},
        )


def _provider_order(configured: str) -> list[str]:
    """Configured provider first, then the keyless fallback."""
    order = [configured]
    if configured != "duckduckgo":
        order.append("duckduckgo")
    return order


async def _search_with(
    provider: str, query: str, limit: int, settings: Any
) -> list[SearchResult]:
    if provider == "tavily":
        if not settings.tavily_api_key:
            return []
        return await _search_tavily(query, limit, settings.tavily_api_key)
    if provider == "serper":
        if not settings.serper_api_key:
            return []
        return await _search_serper(query, limit, settings.serper_api_key)
    return await _search_duckduckgo(query, limit)


async def _search_tavily(query: str, limit: int, api_key: str) -> list[SearchResult]:
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            "https://api.tavily.com/search",
            json={
                "api_key": api_key,
                "query": query,
                "max_results": limit,
                "search_depth": "advanced",
            },
        )
        response.raise_for_status()
        payload = response.json()
    return [
        SearchResult(
            title=item.get("title", ""),
            url=item.get("url", ""),
            snippet=item.get("content", "")[:600],
            rank=index + 1,
        )
        for index, item in enumerate(payload.get("results", [])[:limit])
    ]


async def _search_serper(query: str, limit: int, api_key: str) -> list[SearchResult]:
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            json={"q": query, "num": limit},
        )
        response.raise_for_status()
        payload = response.json()
    return [
        SearchResult(
            title=item.get("title", ""),
            url=item.get("link", ""),
            snippet=item.get("snippet", "")[:600],
            rank=index + 1,
        )
        for index, item in enumerate(payload.get("organic", [])[:limit])
    ]


async def _search_duckduckgo(query: str, limit: int) -> list[SearchResult]:
    async with httpx.AsyncClient(
        timeout=30.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}
    ) as client:
        response = await client.post(
            "https://html.duckduckgo.com/html/", data={"q": query, "kl": "wt-wt"}
        )
        response.raise_for_status()
        markup = response.text

    soup = BeautifulSoup(markup, "lxml")
    results: list[SearchResult] = []
    for index, node in enumerate(soup.select(".result")):
        if len(results) >= limit:
            break
        anchor = node.select_one("a.result__a")
        if anchor is None:
            continue
        url = _unwrap_ddg_url(anchor.get("href", ""))
        if not url:
            continue
        snippet_node = node.select_one(".result__snippet")
        results.append(
            SearchResult(
                title=anchor.get_text(strip=True),
                url=url,
                snippet=snippet_node.get_text(" ", strip=True)[:600] if snippet_node else "",
                rank=index + 1,
            )
        )
    return results


def _unwrap_ddg_url(href: str) -> str:
    """DuckDuckGo wraps results in a redirect; recover the real target."""
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg", [])
        return target[0] if target else ""
    return href if parsed.scheme in ("http", "https") else ""


# ---------------------------------------------------------- browse_webpage


class BrowseWebpageTool(Tool):
    name = "browse_webpage"
    category = "web"
    description = (
        "Fetch a URL and return its readable text content, title, and outbound "
        "links. This is a plain HTTP fetch - fast and cheap, but it cannot run "
        "JavaScript or interact with a page. For sites that need rendering or "
        "clicking, use the browser_* tools instead."
    )
    permission = Permission.AUTO
    risk = RiskLevel.LOW
    side_effect = False
    timeout_s = 60.0
    max_attempts = 3
    observation_limit = 12_000

    class Input(BaseModel):
        url: str = Field(description="Absolute URL to fetch.")
        max_chars: int = Field(
            default=15_000, ge=500, le=100_000,
            description="Maximum characters of page text to return.",
        )
        include_links: bool = Field(
            default=True, description="Include outbound links found on the page."
        )

    class Output(BaseModel):
        url: str
        title: str
        text: str
        links: list[dict[str, str]] = Field(default_factory=list)
        truncated: bool = False

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        page = await _fetch_page(ctx, args.url)
        text = page["text"]
        truncated = len(text) > args.max_chars
        if truncated:
            text = text[: args.max_chars] + "\n... [content truncated]"

        links = page["links"][:60] if args.include_links else []

        return ToolResult(
            status="ok",
            summary=f"Fetched '{page['title'] or args.url}' ({len(page['text'])} chars)",
            output=self.Output(
                url=page["url"],
                title=page["title"],
                text=text,
                links=links,
                truncated=truncated,
            ).model_dump(),
            metadata={"status_code": page["status_code"], "content_type": page["content_type"]},
        )


# -------------------------------------------------- extract_webpage_content


class ExtractWebpageContentTool(Tool):
    name = "extract_webpage_content"
    category = "web"
    description = (
        "Fetch a URL and return only the passages relevant to a focus query, "
        "plus any structured metadata the page exposes (JSON-LD, meta tags). "
        "Prefer this over browse_webpage when you need one specific fact from a "
        "long page - it returns far less text for the same answer."
    )
    permission = Permission.AUTO
    risk = RiskLevel.LOW
    side_effect = False
    timeout_s = 60.0
    max_attempts = 3

    class Input(BaseModel):
        url: str = Field(description="Absolute URL to fetch.")
        focus: str = Field(
            description="What to extract, e.g. 'funding raised and investors'."
        )
        max_passages: int = Field(default=12, ge=1, le=40)

    class Output(BaseModel):
        url: str
        title: str
        focus: str
        passages: list[str]
        metadata: dict[str, Any] = Field(default_factory=dict)

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        page = await _fetch_page(ctx, args.url)
        passages = _rank_passages(page["text"], args.focus, args.max_passages)

        return ToolResult(
            status="ok",
            summary=(
                f"Extracted {len(passages)} passages about '{args.focus}' "
                f"from {page['title'] or args.url}"
            ),
            output=self.Output(
                url=page["url"],
                title=page["title"],
                focus=args.focus,
                passages=passages,
                metadata=page["metadata"],
            ).model_dump(),
        )


# ---------------------------------------------------------------- helpers

_WORD_RE = re.compile(r"[a-z0-9']+")


async def _fetch_page(ctx: ToolContext, url: str) -> dict[str, Any]:
    try:
        safe_url = await assert_url_allowed(url, ctx.settings, allowed_domains=[])
    except UrlNotAllowed as exc:
        raise ToolFailure(
            str(exc), code=ToolErrorCode.UNSAFE_INPUT, retryable=False,
            recovery_hint="Use a public http(s) URL.",
        ) from exc

    try:
        async with httpx.AsyncClient(
            timeout=ctx.settings.web_fetch_timeout_s,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
        ) as client:
            response = await client.get(safe_url)
    except httpx.TimeoutException as exc:
        raise ToolFailure(
            f"timed out fetching {safe_url}", code=ToolErrorCode.TIMEOUT, retryable=True
        ) from exc
    except httpx.HTTPError as exc:
        raise ToolFailure(
            f"could not fetch {safe_url}: {exc}",
            code=ToolErrorCode.UPSTREAM_ERROR,
            retryable=True,
        ) from exc

    if response.status_code == 429:
        raise ToolFailure(
            f"rate limited by {urlparse(safe_url).netloc}",
            code=ToolErrorCode.RATE_LIMIT,
            retryable=True,
        )
    if response.status_code >= 400:
        raise ToolFailure(
            f"{safe_url} returned HTTP {response.status_code}",
            code=ToolErrorCode.UPSTREAM_ERROR,
            retryable=response.status_code >= 500,
            recovery_hint="Try a different source for this information.",
        )

    content_type = response.headers.get("content-type", "")
    raw = response.text

    if "html" not in content_type and "xml" not in content_type:
        # Plain text, JSON, CSV: return as-is.
        return {
            "url": str(response.url),
            "title": urlparse(safe_url).path.rsplit("/", 1)[-1] or safe_url,
            "text": raw[: ctx.settings.web_max_content_chars],
            "links": [],
            "metadata": {},
            "status_code": response.status_code,
            "content_type": content_type,
        }

    return _parse_html(raw, str(response.url), response.status_code, content_type, ctx)


def _parse_html(
    markup: str, url: str, status_code: int, content_type: str, ctx: ToolContext
) -> dict[str, Any]:
    soup = BeautifulSoup(markup, "lxml")

    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "form"]):
        tag.decompose()

    title = soup.title.get_text(strip=True) if soup.title else ""

    metadata: dict[str, Any] = {}
    for meta in soup.find_all("meta"):
        key = meta.get("property") or meta.get("name")
        value = meta.get("content")
        if key and value and key.lower() in {
            "description", "og:title", "og:description", "og:site_name", "author",
        }:
            metadata[key.lower()] = value[:500]

    main = soup.find("main") or soup.find("article") or soup.body or soup
    text = re.sub(r"\n{3,}", "\n\n", main.get_text("\n", strip=True))
    text = html.unescape(text)[: ctx.settings.web_max_content_chars]

    links: list[dict[str, str]] = []
    seen: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        href = urljoin(url, anchor["href"])
        if not href.startswith(("http://", "https://")) or href in seen:
            continue
        seen.add(href)
        label = anchor.get_text(" ", strip=True)[:120]
        if label:
            links.append({"text": label, "url": href})

    return {
        "url": url,
        "title": title,
        "text": text,
        "links": links,
        "metadata": metadata,
        "status_code": status_code,
        "content_type": content_type,
    }


def _rank_passages(text: str, focus: str, limit: int) -> list[str]:
    """Cheap lexical relevance ranking over paragraphs.

    Deliberately not an LLM call: this runs on every extraction and a keyword
    overlap score is enough to cut a 40k-character page down to the paragraphs
    worth reading. The model does the actual comprehension.
    """
    focus_terms = set(_WORD_RE.findall(focus.lower()))
    if not focus_terms:
        return [p for p in _paragraphs(text)][:limit]

    scored: list[tuple[float, int, str]] = []
    for index, paragraph in enumerate(_paragraphs(text)):
        terms = _WORD_RE.findall(paragraph.lower())
        if not terms:
            continue
        overlap = sum(1 for term in terms if term in focus_terms)
        if overlap == 0:
            continue
        # Normalise by length so a huge paragraph does not win on volume alone.
        score = overlap / (1 + len(terms) ** 0.5)
        scored.append((score, index, paragraph))

    scored.sort(key=lambda item: item[0], reverse=True)
    top = sorted(scored[:limit], key=lambda item: item[1])
    if top:
        return [paragraph for _, _, paragraph in top]
    return _paragraphs(text)[:limit]


def _paragraphs(text: str) -> list[str]:
    chunks = [c.strip() for c in re.split(r"\n\s*\n", text) if c.strip()]
    return [c for c in chunks if len(c) > 40]


WEB_TOOLS: list[Tool] = [
    WebSearchTool(),
    BrowseWebpageTool(),
    ExtractWebpageContentTool(),
]

__all__ = [
    "BrowseWebpageTool",
    "ExtractWebpageContentTool",
    "ToolError",
    "WEB_TOOLS",
    "WebSearchTool",
]
