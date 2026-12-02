"""Web tools for Cazmo.

``open_url`` launches a browser, and ``search_web`` uses free HTML search
pages so the local Ollama model can search without an API key.  DuckDuckGo is
tried first, then Bing and Mwmbl if a provider blocks or returns nothing.  The
result is a compact text block that can be placed directly in a model prompt.
No shell commands are used here.
"""

from __future__ import annotations

import html
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser

log = logging.getLogger(__name__)

SEARCH_URL = "https://html.duckduckgo.com/html/"
BING_URL = "https://www.bing.com/search"
MWMBL_URL = "https://mwmbl.org/"
GOOGLE_URL = "https://www.google.com/search"
SEARCH_TIMEOUT_S = 10.0
SEARCH_RESULT_LIMIT = 5
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 Cazmo/1.0"
)

_WS = re.compile(r"\s+")
_SNIPPET_LIMIT = 320


class WebToolError(RuntimeError):
    """A web action could not be completed."""


@dataclass(frozen=True, slots=True)
class SearchResult:
    """One DuckDuckGo result."""

    title: str
    url: str
    snippet: str = ""


def normalize_url(url: str) -> str:
    """Return a validated http(s) URL, adding ``https://`` when needed."""
    target = (url or "").strip().strip("<>\"'")
    if not target:
        raise WebToolError("empty URL")

    # Reject explicit non-web schemes before adding https://.  Without this,
    # ``file:///etc/passwd`` would become ``https://file:///etc/passwd``.
    if "://" in target:
        parsed = urllib.parse.urlparse(target)
        if parsed.scheme.lower() not in {"http", "https"}:
            raise WebToolError("only http and https URLs are allowed")
    elif re.match(r"^(?:javascript|data|file|ftp|mailto|tel):", target, re.IGNORECASE):
        raise WebToolError("only http and https URLs are allowed")

    if not target.startswith(("http://", "https://")):
        target = f"https://{target.lstrip('/')}"

    parsed = urllib.parse.urlparse(target)
    if parsed.scheme not in {"http", "https"}:
        raise WebToolError("only http and https URLs are allowed")
    if not parsed.netloc or " " in parsed.netloc:
        raise WebToolError("that does not look like a web address")
    return target


def open_url(
    url: str,
    *,
    opener: Callable[[str], bool] | None = None,
) -> str:
    """Open ``url`` in the default browser and return a short status line."""
    target = normalize_url(url)
    try:
        opened = (opener or _default_opener)(target)
    except Exception as exc:
        raise WebToolError(f"could not open {target}: {exc}") from exc
    if opened is False:
        raise WebToolError(f"the browser did not open {target}")
    return f"Opened {target}."


def search_web(
    query: str,
    *,
    limit: int = SEARCH_RESULT_LIMIT,
    fetch: Callable[[str, float], str] | None = None,
    timeout: float = SEARCH_TIMEOUT_S,
) -> str:
    """Search DuckDuckGo and return a prompt-ready result block."""
    results = search_web_results(
        query,
        limit=limit,
        fetch=fetch,
        timeout=timeout,
    )
    return format_search_results(query, results)


def search_web_results(
    query: str,
    *,
    limit: int = SEARCH_RESULT_LIMIT,
    fetch: Callable[[str, float], str] | None = None,
    timeout: float = SEARCH_TIMEOUT_S,
) -> list[SearchResult]:
    """Return structured web results, trying several free providers."""
    clean_query = _clean_text(query)
    if not clean_query:
        raise WebToolError("empty search query")

    limit = max(1, min(int(limit), 10))
    encoded = urllib.parse.quote_plus(clean_query)
    providers = (
        (
            "DuckDuckGo",
            f"{SEARCH_URL}?q={encoded}",
            parse_search_html,
        ),
        (
            "Bing",
            f"{BING_URL}?q={encoded}&setlang=en&cc=us",
            parse_bing_html,
        ),
        (
            "Mwmbl",
            f"{MWMBL_URL}?q={encoded}",
            parse_mwmbl_html,
        ),
    )

    failures: list[str] = []
    fetcher = fetch or _fetch_text
    for name, url, parser in providers:
        try:
            raw = fetcher(url, timeout)
            results = parser(raw)
        except Exception as exc:
            failures.append(f"{name}: {exc}")
            log.debug("%s search failed: %s", name, exc)
            continue
        if results:
            return results[:limit]

    if failures and len(failures) == len(providers):
        raise WebToolError("; ".join(failures))
    return []


def parse_search_html(raw: str) -> list[SearchResult]:
    """Parse DuckDuckGo's HTML result page without third-party packages."""
    parser = _DuckDuckGoParser()
    try:
        parser.feed(raw or "")
        parser.close()
    except Exception as exc:
        raise WebToolError(f"could not parse the search page: {exc}") from exc
    return parser.results


def parse_bing_html(raw: str) -> list[SearchResult]:
    """Parse Bing's organic result blocks."""
    body = raw or ""
    starts = [match.start() for match in re.finditer(r'<li[^>]+class="[^"]*b_algo', body)]
    results: list[SearchResult] = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(body)
        block = body[start:end]
        title_match = re.search(
            r"<h2[^>]*>.*?<a[^>]+href=\"([^\"]+)\"[^>]*>(.*?)</a>",
            block,
            re.IGNORECASE | re.DOTALL,
        )
        if title_match is None:
            continue

        url = _unwrap_bing_url(title_match.group(1))
        title = _strip_tags(title_match.group(2))
        snippet_match = re.search(
            r"<p[^>]*>(.*?)</p>",
            block,
            re.IGNORECASE | re.DOTALL,
        )
        snippet = _strip_tags(snippet_match.group(1)) if snippet_match else ""
        if title and url:
            results.append(SearchResult(title, url, snippet))
    return results


def parse_mwmbl_html(raw: str) -> list[SearchResult]:
    """Parse Mwmbl's rendered result cards."""
    body = raw or ""
    results: list[SearchResult] = []
    blocks = re.finditer(
        r'<a[^>]+href="([^"]+)"[^>]*class="[^"]*group max-w-full[^"]*"[^>]*>(.*?)</a>',
        body,
        re.IGNORECASE | re.DOTALL,
    )
    for match in blocks:
        url = html.unescape(match.group(1)).strip()
        if not url.startswith(("http://", "https://")):
            continue
        block = match.group(2)
        title_match = re.search(
            r'<div[^>]+data-slot="card-title"[^>]*>(.*?)</div>',
            block,
            re.IGNORECASE | re.DOTALL,
        )
        if title_match is None:
            continue
        snippet_match = re.search(
            r'<p[^>]+data-slot="card-description"[^>]*>(.*?)</p>',
            block,
            re.IGNORECASE | re.DOTALL,
        )
        title = _strip_tags(title_match.group(1))
        snippet = _strip_tags(snippet_match.group(1)) if snippet_match else ""
        if title:
            results.append(SearchResult(title, url, snippet))
    return results


def format_search_results(query: str, results: list[SearchResult]) -> str:
    """Turn search results into a small block for Gemini or Ollama."""
    clean_query = _clean_text(query)
    if not results:
        return f'No web results found for "{clean_query}".'

    lines = [f'Web results for "{clean_query}":']
    for index, result in enumerate(results, 1):
        snippet = result.snippet[:_SNIPPET_LIMIT].strip()
        lines.append(f"{index}. {result.title}")
        if snippet:
            lines.append(f"   {snippet}")
        lines.append(f"   {result.url}")
    return "\n".join(lines)


def _default_opener(url: str) -> bool:
    return bool(webbrowser.open(url, new=2))


def _fetch_text(url: str, timeout: float) -> str:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.9",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        raise WebToolError(f"search provider returned HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise WebToolError(f"could not reach the search provider: {exc.reason}") from exc
    except (TimeoutError, OSError) as exc:
        raise WebToolError(f"web search timed out or failed: {exc}") from exc


class _DuckDuckGoParser(HTMLParser):
    """Collect ``result__a`` titles and ``result__snippet`` text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[SearchResult] = []
        self._current: dict[str, str] | None = None
        self._mode: str | None = None
        self._buffer: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())

        if tag == "a" and "result__a" in classes:
            self._finish_current()
            self._current = {
                "title": "",
                "url": _unwrap_duckduckgo_url(attributes.get("href") or ""),
                "snippet": "",
            }
            self._mode = "title"
            self._buffer = []
        elif self._current is not None and "result__snippet" in classes:
            self._mode = "snippet"
            self._buffer = []

    def handle_data(self, data: str) -> None:
        if self._mode is not None:
            self._buffer.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._mode == "title" and tag == "a":
            assert self._current is not None
            self._current["title"] = _clean_text("".join(self._buffer))
            self._mode = None
            self._buffer = []
        elif self._mode == "snippet" and tag in {"a", "div", "span"}:
            assert self._current is not None
            self._current["snippet"] = _clean_text("".join(self._buffer))
            self._mode = None
            self._buffer = []

    def close(self) -> None:
        super().close()
        self._finish_current()

    def _finish_current(self) -> None:
        if self._current is None:
            return
        title = _clean_text(self._current.get("title", ""))
        url = self._current.get("url", "")
        snippet = _clean_text(self._current.get("snippet", ""))
        if title and url:
            self.results.append(SearchResult(title, url, snippet))
        self._current = None
        self._mode = None
        self._buffer = []


def _unwrap_duckduckgo_url(href: str) -> str:
    target = html.unescape((href or "").strip())
    if target.startswith("//"):
        target = f"https:{target}"

    parsed = urllib.parse.urlparse(target)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        query = urllib.parse.parse_qs(parsed.query)
        redirect = query.get("uddg", [""])[0]
        if redirect:
            return urllib.parse.unquote(redirect)
    return target


def _clean_text(text: str) -> str:
    return _WS.sub(" ", html.unescape(text or "")).strip()
