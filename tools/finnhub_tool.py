"""
Finnhub tools — wraps finnhub-python for use inside CrewAI agents.

Free tier: 60 API calls/minute.
A 0.5-second sleep is inserted after every call to stay well under the limit.
"""

import os
import time
from datetime import datetime, timedelta

import finnhub
from crewai.tools import tool
from dotenv import load_dotenv

load_dotenv()

_client: finnhub.Client | None = None


def _get_client() -> finnhub.Client:
    global _client
    if _client is None:
        api_key = os.getenv("FINNHUB_API_KEY")
        if not api_key:
            raise ValueError("FINNHUB_API_KEY not set in environment / .env")
        _client = finnhub.Client(api_key=api_key)
    return _client


def _ts(days_ago: int = 0) -> int:
    """Unix timestamp for N days ago (midnight UTC)."""
    dt = datetime.utcnow() - timedelta(days=days_ago)
    return int(dt.timestamp())


# ── public API ────────────────────────────────────────────────────────────────

def get_company_news(ticker: str, days: int = 7) -> list[dict]:
    """
    Fetch recent company news headlines and summaries from Finnhub.
    Returns list of dicts: {datetime, headline, summary, source, url}.
    """
    client = _get_client()
    from_dt = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")
    to_dt   = (datetime.utcnow() - timedelta(days=1)).strftime("%Y-%m-%d")   # T-1
    try:
        raw = client.company_news(ticker, _from=from_dt, to=to_dt)
        time.sleep(0.5)
        results = []
        for item in (raw or [])[:20]:   # cap at 20 items per ticker
            results.append({
                "datetime": datetime.utcfromtimestamp(item.get("datetime", 0)).strftime("%Y-%m-%d %H:%M"),
                "headline": item.get("headline", ""),
                "summary":  item.get("summary", "")[:300],
                "source":   item.get("source", ""),
                "url":      item.get("url", ""),
            })
        return results
    except Exception as exc:
        time.sleep(0.5)
        return [{"error": str(exc)}]


def get_market_news(category: str = "general", count: int = 20) -> list[dict]:
    """
    Fetch general / sector market news from Finnhub.
    category: 'general' | 'forex' | 'crypto' | 'merger'
    Returns list of dicts: {datetime, headline, summary, source}.
    """
    client = _get_client()
    try:
        raw = client.general_news(category, min_id=0)
        time.sleep(0.5)
        results = []
        for item in (raw or [])[:count]:
            results.append({
                "datetime": datetime.utcfromtimestamp(item.get("datetime", 0)).strftime("%Y-%m-%d %H:%M"),
                "headline": item.get("headline", ""),
                "summary":  item.get("summary", "")[:300],
                "source":   item.get("source", ""),
            })
        return results
    except Exception as exc:
        time.sleep(0.5)
        return [{"error": str(exc)}]


# ── CrewAI tool wrappers ───────────────────────────────────────────────────────

@tool("Finnhub Company News")
def finnhub_news_tool(ticker: str) -> str:
    """
    Retrieve the latest 7-day news headlines and summaries for a given stock
    ticker from Finnhub.  Returns a formatted Markdown list.
    Input: ticker symbol string, e.g. 'AAPL'.
    Uses T-1 as end date to prevent future data leakage.
    """
    items = get_company_news(ticker, days=7)
    if not items:
        return f"No recent news found for {ticker}."
    if "error" in items[0]:
        return f"Finnhub error for {ticker}: {items[0]['error']}"
    lines = [f"### {ticker} — Recent News\n"]
    for it in items:
        lines.append(f"- **[{it['datetime']}]** {it['headline']}  \n  _{it['summary']}_  \n  Source: {it['source']}\n")
    return "\n".join(lines)


@tool("Finnhub Market News")
def finnhub_market_news_tool(category: str = "general") -> str:
    """
    Retrieve top 20 general market / macro news headlines from Finnhub.
    Input: category string — 'general' (default), 'forex', 'crypto', or 'merger'.
    Useful for macro context in timing and portfolio stages.
    """
    items = get_market_news(category=category, count=20)
    if not items:
        return "No market news available."
    if "error" in items[0]:
        return f"Finnhub error: {items[0]['error']}"
    lines = [f"### Market News ({category})\n"]
    for it in items:
        lines.append(f"- **[{it['datetime']}]** {it['headline']}  \n  _{it['summary']}_\n")
    return "\n".join(lines)
