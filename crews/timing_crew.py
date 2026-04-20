"""
Stage 4 — Timing Crew
Evaluates entry timing for each candidate stock, issuing BUY / HOLD / AVOID
decisions.  Produces 20-30 stocks with the best near-term entry windows.

Key signals: Sortino ratio, 5-day Z-score, 21-day momentum, volume trend,
linear regression slope of price (7-day).

Agents:
  1. Entry Timing Analyst     — per-stock timing signal analysis
  2. Macro Context Analyst    — macro/sector backdrop from Finnhub
  3. Decision Consolidator    — resolves conflicts, outputs final BUY list
"""

import json

from crewai import Agent, Crew, Process, Task

from config import deepseek_llm, TIMING_TARGET_MIN, TIMING_TARGET_MAX
from tools.finnhub_tool import finnhub_news_tool, finnhub_market_news_tool
from tools.yahoo_finance_tool import yahoo_metrics_tool


# ── Agents ────────────────────────────────────────────────────────────────────

entry_timing_analyst = Agent(
    role="Entry Timing Analyst",
    goal=(
        "For each candidate stock, determine whether NOW (this week) is a good "
        "entry point based strictly on historical metrics: "
        "Sortino ratio, 5-day Z-score momentum, 21-day momentum, volume trend "
        "(5d avg / 20d avg), and linear trend direction inferred from recent returns. "
        "Issue one of: BUY / HOLD / AVOID with confidence level (High/Medium/Low)."
    ),
    backstory=(
        "You are a systematic trader who runs a weekly momentum strategy. "
        "You have backtested hundreds of entry rules and know that the best entries "
        "combine: (1) positive momentum that is not yet overbought, (2) increasing volume "
        "confirming institutional accumulation, and (3) Sortino > 1.5 indicating "
        "asymmetric risk/reward. You never use today's intraday data."
    ),
    tools=[yahoo_metrics_tool],
    llm=deepseek_llm,
    verbose=True,
    allow_delegation=False,
)

macro_context_analyst = Agent(
    role="Macro Context Analyst",
    goal=(
        "Retrieve and summarise the current macro environment from Finnhub general news. "
        "Identify: interest rate direction, inflation signals, geopolitical risks, "
        "and any sector-specific catalysts. "
        "Flag sectors that face near-term headwinds (avoid) vs tailwinds (favour). "
        "This context will be used to veto or confirm timing decisions."
    ),
    backstory=(
        "You are a macro strategist who has navigated 3 rate cycles and 2 recessions. "
        "You know that even perfect stock-level timing can fail if sector macro headwinds "
        "are strong. You provide the essential top-down filter that prevents tactical "
        "managers from walking into a buzz-saw."
    ),
    tools=[finnhub_market_news_tool, finnhub_news_tool],
    llm=deepseek_llm,
    verbose=True,
    allow_delegation=False,
)

decision_consolidator = Agent(
    role="Decision Consolidator",
    goal=(
        f"Merge the per-stock timing decisions with the macro context to produce a "
        f"final list of {TIMING_TARGET_MIN}-{TIMING_TARGET_MAX} BUY candidates. "
        f"Resolve conflicts: if macro says AVOID for a sector, downgrade all BUY "
        f"decisions in that sector to HOLD. Remove any stock with conflicting signals "
        f"where confidence cannot be resolved above Medium. "
        f"Output structured JSON per stock."
    ),
    backstory=(
        "You are the trading desk head who makes final go/no-go decisions. "
        "You synthesise bottom-up stock signals with top-down macro. You are "
        "decisive but conservative — you would rather miss a trade than take a "
        "poorly-timed one. Your final list is handed to the portfolio allocation team."
    ),
    tools=[],
    llm=deepseek_llm,
    verbose=True,
    allow_delegation=False,
)


# ── Crew factory ─────────────────────────────────────────────────────────────

def build_timing_crew(analysis_report: str) -> Crew:
    try:
        candidates = json.loads(analysis_report)
        if isinstance(candidates, list):
            tickers = [c["ticker"] for c in candidates if "ticker" in c]
        else:
            tickers = []
    except Exception:
        import re
        tickers = list(dict.fromkeys(re.findall(r'\b[A-Z]{1,5}\b', analysis_report)))[:50]

    tickers_csv = ", ".join(tickers[:50])

    task_timing = Task(
        description=(
            f"Evaluate entry timing for the following candidate stocks:\n"
            f"{tickers_csv}\n\n"
            f"For each stock:\n"
            f"  1. Call Yahoo Finance Metrics tool (process in batches of 20).\n"
            f"  2. Apply the entry scoring rubric:\n"
            f"     STRONG BUY:  sortino > 2.0 AND z_score_5d > 0.5 AND volume_trend > 1.1\n"
            f"     BUY:         sortino > 1.5 AND z_score_5d > 0.0 AND volume_trend > 0.9\n"
            f"     HOLD:        sortino 0.5-1.5 OR z_score_5d negative but improving\n"
            f"     AVOID:       sortino < 0.5 OR z_score_5d < -1.0 OR volume_trend < 0.7\n"
            f"  3. Note any stock where metrics improved significantly week-over-week "
            f"     (potential early entry opportunity — mark as EMERGING_BUY).\n"
            f"  4. Flag HIGH_RISK: rsi_14 > 75 (overbought) or max_drawdown < -20%.\n\n"
            f"Return a JSON object: {{ticker: {{decision, confidence, sortino, z_score_5d, "
            f"volume_trend, rsi_14, risk_flag, rationale}}}}"
        ),
        expected_output=(
            "A JSON object mapping each ticker to its timing decision dict with all "
            "specified fields.  Include ALL tickers (even AVOID) so the consolidator "
            "has full visibility."
        ),
        agent=entry_timing_analyst,
    )

    task_macro = Task(
        description=(
            f"Fetch current macro and market news from Finnhub and produce a "
            f"macro context summary for sector-level timing.\n\n"
            f"Steps:\n"
            f"  1. Call Finnhub Market News tool (category='general') for top headlines.\n"
            f"  2. Call Finnhub Market News tool (category='merger') for M&A activity.\n"
            f"  3. Summarise:\n"
            f"     a. Interest rate direction and Fed signals.\n"
            f"     b. Inflation / CPI indicators.\n"
            f"     c. Geopolitical risks and their sector impacts.\n"
            f"     d. Earnings season themes (beats / misses by sector).\n"
            f"  4. For each GICS sector (Technology, Healthcare, Financials, Consumer, "
            f"     Energy, Industrials, Real Estate, Utilities, Materials, Communication), "
            f"     assign: TAILWIND / NEUTRAL / HEADWIND.\n\n"
            f"Return a JSON object: {{macro_summary: str, sector_outlook: {{sector: stance}}}}"
        ),
        expected_output=(
            "A JSON object with macro_summary (string, max 300 words) and "
            "sector_outlook dict mapping each sector to TAILWIND / NEUTRAL / HEADWIND."
        ),
        agent=macro_context_analyst,
    )

    task_consolidate = Task(
        description=(
            f"Consolidate timing decisions and macro context into a final BUY list "
            f"of {TIMING_TARGET_MIN}-{TIMING_TARGET_MAX} stocks.\n\n"
            f"Conflict resolution rules (apply in order):\n"
            f"  1. If a stock's sector has HEADWIND macro outlook → downgrade BUY → HOLD.\n"
            f"  2. If risk_flag=True → remove regardless of decision.\n"
            f"  3. If decision=HOLD and sector=TAILWIND → upgrade to BUY (borderline case).\n"
            f"  4. If EMERGING_BUY with TAILWIND sector → include with confidence=Medium.\n"
            f"  5. Remove all AVOID decisions.\n\n"
            f"After filtering, select the top {TIMING_TARGET_MIN}-{TIMING_TARGET_MAX} by "
            f"(sortino × confidence_weight) where confidence_weight: High=1.0, Medium=0.7, Low=0.4.\n\n"
            f"Output format (JSON array):\n"
            f'[{{"ticker": "NVDA", "sector": "Technology", "decision": "BUY", '
            f'"confidence": "High", "sortino": 2.34, "z_score_5d": 0.82, '
            f'"volume_trend": 1.25, "macro_context": "Tailwind — AI infrastructure demand", '
            f'"risk_flags": [], '
            f'"rationale": "Strong momentum + volume confirmation + AI tailwind"}}, ...]\n\n'
            f"Return ONLY the JSON array."
        ),
        expected_output=(
            f"A JSON array of {TIMING_TARGET_MIN}-{TIMING_TARGET_MAX} BUY-decision stocks "
            f"with all specified fields, sorted by (sortino × confidence_weight) descending."
        ),
        agent=decision_consolidator,
        context=[task_timing, task_macro],
    )

    return Crew(
        agents=[entry_timing_analyst, macro_context_analyst, decision_consolidator],
        tasks=[task_timing, task_macro, task_consolidate],
        process=Process.sequential,
        verbose=True,
    )
