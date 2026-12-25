from __future__ import annotations

import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import httpx


def _format_duration(seconds: float) -> str:
    secs = max(0, int(seconds))
    if secs < 60:
        return f"{secs}s"
    mins = secs // 60
    if mins < 60:
        return f"{mins}m"
    hours = mins // 60
    rem_mins = mins % 60
    return f"{hours}h {rem_mins}m"


def _time_of_day(hour: int) -> str:
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 22:
        return "evening"
    return "late night"


def append_journal(data_dir: Path, tag: str, text: str) -> Path:
    path = data_dir / "journal.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    entry = f"- [{stamp}] ({tag}) {text.strip()}\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(entry)
    return path


def read_recent_journal(data_dir: Path, limit: int = 4) -> list[str]:
    path = data_dir / "journal.md"
    if not path.exists():
        return []
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return lines[-limit:]


WIKI_USER_AGENT = "RealPersonLocalAgent/0.2 (https://github.com/Raimbek-pro/realperson)"


async def fetch_real_curiosity_item() -> Optional[dict[str, str]]:
    """Fetch a real random Wikipedia summary ($0, no API key) so Nora reads real things when curious/bored."""
    url = "https://en.wikipedia.org/api/rest_v1/page/random/summary"
    headers = {"User-Agent": WIKI_USER_AGENT}
    try:
        async with httpx.AsyncClient(timeout=6.0, follow_redirects=True) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            title = str(data.get("title", "")).strip()
            extract = str(data.get("extract", "")).strip()
            if not title or not extract:
                return None
            return {
                "title": title,
                "extract": extract[:450],
                "url": str(data.get("content_urls", {}).get("desktop", {}).get("page", "")),
            }
    except Exception:
        return None


_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "of", "to", "in", "on", "for", "with", "is", "are",
    "was", "were", "be", "been", "do", "does", "did", "why", "what", "how", "when", "where", "which",
    "who", "whom", "that", "this", "these", "those", "it", "its", "so", "as", "at", "by", "from", "about",
    "into", "than", "then", "can", "could", "would", "should", "will", "i", "me", "my", "we", "you",
    "your", "they", "them", "their", "actually", "really", "just", "once", "feel", "feels", "there",
    "something", "things", "thing", "even", "still", "more", "most", "much", "many", "some", "any",
}


def _search_keywords(question: str, k: int = 5) -> str:
    words = [w for w in re.findall(r"[a-zA-Z][a-zA-Z\-']{2,}", question.lower()) if w not in _STOPWORDS]
    seen: list[str] = []
    for w in words:
        if w not in seen:
            seen.append(w)
    return " ".join(seen[:k])


async def fetch_targeted_item(question: str) -> Optional[dict[str, str]]:
    """Targeted research for an active Thought Thread: search Wikipedia with progressive 3->2->1 keyword fallback ($0)."""
    words = _search_keywords(question, k=4).split()
    if not words:
        return None
    headers = {"User-Agent": WIKI_USER_AGENT}
    # Try narrower -> broader queries so abstract philosophical questions still find real Wikipedia pages
    candidates = []
    for n in (3, 2, 1):
        if len(words) >= n:
            q = " ".join(words[:n])
            if q not in candidates:
                candidates.append(q)
    try:
        async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
            for query in candidates:
                resp = await client.get(
                    "https://en.wikipedia.org/w/rest.php/v1/search/page",
                    params={"q": query, "limit": 1},
                    headers=headers,
                )
                resp.raise_for_status()
                pages = resp.json().get("pages", [])
                if not pages:
                    continue
                key = pages[0].get("key")
                if not key:
                    continue
                summary = await client.get(
                    f"https://en.wikipedia.org/api/rest_v1/page/summary/{key}", headers=headers
                )
                summary.raise_for_status()
                data = summary.json()
                title = str(data.get("title", "")).strip()
                extract = str(data.get("extract", "")).strip()
                if title and extract:
                    return {
                        "title": title,
                        "extract": extract[:600],
                        "query": query,
                        "url": str(data.get("content_urls", {}).get("desktop", {}).get("page", "")),
                    }
    except Exception:
        return None
    return None


def build_environment_block(
    started_at: float,
    last_user_ts: Optional[float],
    recent_ticks: list[dict[str, Any]],
    recent_journal: list[str],
) -> str:
    now_dt = datetime.now()
    now_ts = time.time()
    uptime = _format_duration(now_ts - started_at)
    since_user = _format_duration(now_ts - last_user_ts) if last_user_ts else "no user messages yet"

    ticks_lines = (
        "\n".join(f"  - [{t['action']}] {t['thought']}" for t in recent_ticks[:3])
        if recent_ticks
        else "  - (none yet — just woke up)"
    )
    journal_lines = (
        "\n".join(f"  {ln}" for ln in recent_journal[-3:])
        if recent_journal
        else "  - (journal is empty so far)"
    )

    return (
        f"Real environment (GROUND TRUTH — never contradict or invent physical surroundings):\n"
        f"- Local time: {now_dt.strftime('%A, %b %d, %Y %H:%M')} ({_time_of_day(now_dt.hour)})\n"
        f"- Existence: running persistently on the user's Mac (awake for {uptime}; last user message: {since_user})\n"
        f"- What you ACTUALLY did on your last autonomous ticks:\n{ticks_lines}\n"
        f"- Your recent real journal / reading notes:\n{journal_lines}\n"
    )
