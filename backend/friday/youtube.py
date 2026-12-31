"""YouTube power for FRIDAY (yt-dlp — no API key).

Search videos, play one in the browser, and pull a transcript so the brain can
summarize it. gpt-oss calls these as tools.
"""
from __future__ import annotations

from friday.launch import open_in_browser


def search(query: str, n: int = 5) -> list[dict]:
    """Return [{title, url, channel, duration}] for the top results."""
    import yt_dlp

    opts = {"quiet": True, "skip_download": True, "extract_flat": True, "noprogress": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"ytsearch{n}:{query}", download=False)
    out = []
    for e in (info or {}).get("entries", []) or []:
        out.append({
            "title": e.get("title", ""),
            "url": e.get("url") or f"https://www.youtube.com/watch?v={e.get('id', '')}",
            "channel": e.get("channel") or e.get("uploader", ""),
            "duration": e.get("duration"),
        })
    return out


def search_text(query: str, n: int = 5) -> str:
    res = search(query, n)
    if not res:
        return f"no youtube results for: {query}"
    lines = []
    for i, r in enumerate(res, 1):
        dur = f" [{int(r['duration']) // 60}:{int(r['duration']) % 60:02d}]" if r.get("duration") else ""
        lines.append(f"{i}. {r['title']} — {r['channel']}{dur}  ({r['url']})")
    return "\n".join(lines)


def play(query: str) -> str:
    """Open the top result for `query` (or a direct url) in the browser."""
    if query.strip().startswith("http"):
        url, title = query.strip(), query.strip()
    else:
        res = search(query, 1)
        if not res:
            return f"couldn't find anything on youtube for: {query}"
        url, title = res[0]["url"], res[0]["title"]
    # Report honestly: webbrowser.open()'s bool return was discarded here, so
    # "playing X on youtube" was said whether or not a browser ever opened.
    ok, detail = open_in_browser(url)
    if not ok:
        return f"could not open youtube: {detail}"
    return f"playing \"{title}\" on youtube"


def transcript(url_or_query: str, max_chars: int = 6000) -> str:
    """Fetch a video's transcript/subtitles for the brain to summarize."""
    import yt_dlp

    url = url_or_query
    if not url.strip().startswith("http"):
        res = search(url_or_query, 1)
        if not res:
            return f"couldn't find a video for: {url_or_query}"
        url = res[0]["url"]
    opts = {"quiet": True, "skip_download": True, "writesubtitles": True,
            "writeautomaticsub": True, "subtitleslangs": ["en"], "noprogress": True}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
        subs = (info.get("subtitles") or {}) or (info.get("automatic_captions") or {})
        track = subs.get("en") or next(iter(subs.values()), None)
        if not track:
            return f"no transcript available for \"{info.get('title', url)}\""
        import re

        import requests

        data = requests.get(track[-1]["url"], timeout=20).text
        text = re.sub(r"<[^>]+>", " ", data)
        text = re.sub(r"\d\d:\d\d:\d\d[.,]\d+ --> .*", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        title = info.get("title", "")
        return f"transcript of \"{title}\":\n{text[:max_chars]}"
    except Exception as e:  # noqa: BLE001
        return f"couldn't get the transcript: {e}"
