"""
Stage 2 — Screening Crew
Scans the S&P 500 universe and narrows it to 50-100 bias-aware candidate stocks.

Agents:
  1. News Sentiment Screener  — scores each candidate on Finnhub sentiment
  2. Market Trend Analyst     — identifies thematic / sector momentum with yfinance
  3. Summary Agent            — merges both views; outputs annotated candidate list
"""

import json

from crewai import Agent, Crew, Process, Task

from config import deepseek_llm, SCREENING_TARGET_MIN, SCREENING_TARGET_MAX
from tools.finnhub_tool import finnhub_news_tool, finnhub_market_news_tool
from tools.yahoo_finance_tool import yahoo_price_tool, get_sp500_tickers


# ── Agents ────────────────────────────────────────────────────────────────────

news_sentiment_screener = Agent(
    role="News Sentiment Screener",
    goal=(
        "Score a subset of S&P 500 stocks on recent Finnhub news sentiment. "
        "Exclude any stock showing risk signals identified in the Postmortem report. "
        "Return sentiment-positive candidates with brief justifications."
    ),
    backstory=(
        "You are a quantitative news analyst who has built NLP pipelines for hedge funds. "
        "You know that news sentiment leads price action by 2-5 days on average, and you "
        "ruthlessly filter out stocks with even one severe negative signal from the "
        "Postmortem risk flags."
    ),
    tools=[finnhub_news_tool, finnhub_market_news_tool],
    llm=deepseek_llm,
    verbose=True,
    allow_delegation=False,
)

market_trend_analyst = Agent(
    role="Market Trend Analyst",
    goal=(
        "Identify 3-5 thematic opportunities in the current market (e.g. AI infrastructure, "
        "energy transition, consumer re-opening) using recent price action data. "
        "For each theme, list representative S&P 500 tickers with strong momentum."
    ),
    backstory=(
        "You are a top-down macro-thematic analyst who has consistently identified "
        "sector rotations before the crowd. You use price momentum and volume data "
        "to confirm that a theme has institutional backing, not just retail hype."
    ),
    tools=[yahoo_price_tool, finnhub_market_news_tool],
    llm=deepseek_llm,
    verbose=True,
    allow_delegation=False,
)

screening_summary_agent = Agent(
    role="Screening Report Synthesiser",
    goal=(
        f"Merge the sentiment-screened list and the thematic list into a single, "
        f"deduplicated candidate stock list of {SCREENING_TARGET_MIN}-{SCREENING_TARGET_MAX} tickers. "
        f"Each entry must include: ticker, sector, screening_score (1-10), "
        f"inclusion_reason, and any risk_flags inherited from the Postmortem report."
    ),
    backstory=(
        "You are a portfolio research manager responsible for handing off a clean, "
        "well-documented candidate list to the quantitative analysis team. "
        "You ensure no survivorship bias, no obvious data-snooping, and full traceability."
    ),
    tools=[],
    llm=deepseek_llm,
    verbose=True,
    allow_delegation=False,
)


# ── Crew factory ─────────────────────────────────────────────────────────────

def build_screening_crew(postmortem_report: str) -> Crew:
    # Pre-fetch S&P 500 tickers and split into batches for the sentiment agent
    try:
        sp500 = get_sp500_tickers()
        # Pass a representative 80-stock sample to keep API calls manageable;
        # bias-aware: take every 6th ticker to span all sectors uniformly
        sample = sp500[::6][:80]
        tickers_str = ", ".join(sample)
    except Exception:
        tickers_str = (
            "AAPL, MSFT, NVDA, GOOGL, META, AMZN, TSLA, JPM, V, MA, "
            "UNH, LLY, JNJ, PG, HD, MRK, ABBV, CVX, BAC, COST, "
            "WMT, XOM, CRM, NFLX, AMD, INTC, QCOM, TXN, AVGO, MU, "
            "GS, MS, BLK, SCHW, AXP, C, WFC, USB, PNC, TFC, "
            "BA, CAT, GE, HON, MMM, RTX, LMT, NOC, DE, EMR, "
            "PFE, AMGN, GILD, BMY, BIIB, REGN, VRTX, MRNA, ZTS, DXCM, "
            "NEE, DUK, SO, D, AEP, EXC, SRE, PEG, ES, FE, "
            "AMT, PLD, EQIX, CCI, SPG, PSA, O, WELL, DLR, VTR"
        )

    task_sentiment = Task(
        description=(
            f"You have the following Postmortem risk report from Stage 1:\n\n"
            f"{postmortem_report[:3000]}\n\n"
            f"---\n"
            f"Now score the following S&P 500 tickers on recent news sentiment. "
            f"For each ticker:\n"
            f"  1. Call Finnhub Company News tool to retrieve headlines.\n"
            f"  2. Assign a sentiment score: STRONG_BUY / BUY / NEUTRAL / AVOID / STRONG_AVOID.\n"
            f"  3. Flag any ticker that matches the Postmortem risk signals.\n\n"
            f"Tickers to screen: {tickers_str}\n\n"
            f"Process tickers in batches; focus on those with STRONG_BUY or BUY sentiment. "
            f"Return a list of 30-50 sentiment-positive tickers with scores and one-line rationale."
        ),
        expected_output=(
            "A list of dicts: ticker, sentiment_score, rationale, risk_flag (bool). "
            "Include only STRONG_BUY and BUY candidates."
        ),
        agent=news_sentiment_screener,
    )

    task_trends = Task(
        description=(
            f"Analyse current market news and price data to identify 3-5 dominant themes.\n"
            f"For each theme:\n"
            f"  1. Name the theme and explain the macro driver.\n"
            f"  2. List 8-12 representative S&P 500 tickers that are benefiting.\n"
            f"  3. For the top 3 tickers per theme, call the Yahoo Finance Price History tool "
            f"     to confirm recent upward price momentum.\n"
            f"  4. Avoid tickers flagged by the Postmortem report.\n\n"
            f"Postmortem risk flags (summary):\n{postmortem_report[:1500]}"
        ),
        expected_output=(
            "A dict: themes (list of theme objects, each with: theme_name, macro_driver, "
            "tickers (list), momentum_confirmed (bool for top 3))."
        ),
        agent=market_trend_analyst,
    )

    task_summary = Task(
        description=(
            f"Merge the sentiment-screened list and the thematic list into a final "
            f"candidate list of {SCREENING_TARGET_MIN}-{SCREENING_TARGET_MAX} stocks.\n\n"
            f"Rules:\n"
            f"  - Deduplicate: a ticker present in both lists gets a bonus +1 to its score.\n"
            f"  - Exclude any ticker with risk_flag=True from the sentiment scan.\n"
            f"  - Aim for sector diversity: no single sector > 30% of the list.\n"
            f"  - Assign each entry a composite screening_score (1-10).\n\n"
            f"Output format (JSON array):\n"
            f'[{{"ticker": "NVDA", "sector": "Technology", "screening_score": 9.2, '
            f'"inclusion_reason": "AI infra theme + strong positive sentiment", '
            f'"risk_flags": []}}, ...]\n\n'
            f"Return ONLY the JSON array."
        ),
        expected_output=(
            f"A JSON array of {SCREENING_TARGET_MIN}-{SCREENING_TARGET_MAX} stock objects "
            f"each with: ticker, sector, screening_score, inclusion_reason, risk_flags."
        ),
        agent=screening_summary_agent,
        context=[task_sentiment, task_trends],
    )

    return Crew(
        agents=[news_sentiment_screener, market_trend_analyst, screening_summary_agent],
        tasks=[task_sentiment, task_trends, task_summary],
        process=Process.sequential,
        verbose=True,
    )
