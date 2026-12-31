"""Internet access for FRIDAY — DuckDuckGo search + lightweight page fetch.

No API key needed. Returns short, speakable summaries.
"""
from __future__ import annotations

import re

import requests

# the package was renamed ddgs -> support both old and new
try:
    from ddgs import DDGS
except ImportError:  # pragma: no cover
    from duckduckgo_search import DDGS  # type: ignore


def search(query: str, max_results: int = 5) -> list[dict]:
    """Return a list of {title, url, body} dicts from DuckDuckGo."""
    with DDGS() as ddgs:
        return list(ddgs.text(query, max_results=max_results))


def search_text(query: str, max_results: int = 5) -> str:
    """Compact, readable digest of web results for the LLM / speech."""
    results = search(query, max_results=max_results)
    if not results:
        return f"no web results for: {query}"
    lines = []
    for i, r in enumerate(results, 1):
        title = r.get("title", "").strip()
        body = re.sub(r"\s+", " ", r.get("body", "")).strip()
        url = r.get("href") or r.get("url", "")
        lines.append(f"{i}. {title} — {body} ({url})")
    return "\n".join(lines)


def fetch_url(url: str, max_chars: int = 3000) -> str:
    """Fetch a page and return its visible text (rough strip of tags)."""
    try:
        html = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"}).text
    except Exception as e:  # noqa: BLE001
        return f"could not fetch {url}: {e}"
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]
