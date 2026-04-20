"""
Stage 3 — Analysis Crew
Computes all MASFIN Table-2 quantitative metrics and ranks candidates,
outputting 35-50 stocks with full metric tables.

Bias controls enforced here:
  - All metrics use T-1 (yesterday) as cutoff — enforced in yahoo_finance_tool.
  - Maximum 15 features per stock (paper §3.3 overfitting constraint).
  - A dedicated Bias Auditor agent verifies no future data was used.

Agents:
  1. Quant Metrics Analyst    — computes all 15 metrics via yahoo_metrics_tool
  2. News Context Analyst     — adds qualitative Finnhub context (no price data)
  3. Bias Auditor             — verifies time-window alignment
  4. Summary Agent            — produces ranked, sector-annotated candidate list
"""

import json

from crewai import Agent, Crew, Process, Task

from config import deepseek_llm, ANALYSIS_TARGET_MIN, ANALYSIS_TARGET_MAX
from tools.finnhub_tool import finnhub_news_tool
from tools.yahoo_finance_tool import yahoo_metrics_tool


# ── Agents ────────────────────────────────────────────────────────────────────

quant_metrics_analyst = Agent(
    role="Quantitative Metrics Analyst",
    goal=(
        "Compute all 15 MASFIN Table-2 metrics for every candidate stock. "
        "Use the Yahoo Finance Metrics tool. "
        "Rank stocks by composite score (weighted: 30% Sharpe, 25% Sortino, "
        "20% momentum_21d, 15% alpha, 10% volume_trend). "
        "Flag any stock where max_drawdown < -15% or volatility > 60%."
    ),
    backstory=(
        "You are a quant researcher with a decade of experience building "
        "factor models for long/short equity funds. You are obsessive about "
        "using only point-in-time data and never peeking at future prices. "
        "You process large ticker batches efficiently and flag data quality issues."
    ),
    tools=[yahoo_metrics_tool],
    llm=deepseek_llm,
    verbose=True,
    allow_delegation=False,
)

news_context_analyst = Agent(
    role="News Context Analyst",
    goal=(
        "For each candidate stock, retrieve Finnhub news headlines to add "
        "qualitative context to the quantitative metrics. "
        "Identify stocks where the news narrative CONTRADICTS the metrics "
        "(e.g. strong momentum but negative news → potential reversal risk). "
        "Do NOT reference today's price — only use textual news content."
    ),
    backstory=(
        "You bridge quantitative signals and qualitative narrative. "
        "You have caught several stocks with 'zombie momentum' — rising prices "
        "driven by short squeezes while fundamentals deteriorated. "
        "You flag these contradictions so the Bias Auditor can review them."
    ),
    tools=[finnhub_news_tool],
    llm=deepseek_llm,
    verbose=True,
    allow_delegation=False,
)

bias_auditor = Agent(
    role="Bias Auditor",
    goal=(
        "Verify that the quantitative analysis is free from:\n"
        "  1. Look-ahead bias: no metric uses data after T-1.\n"
        "  2. Survivorship bias: no implicit filtering that excludes failed stocks.\n"
        "  3. Overfitting: each stock uses ≤15 features.\n"
        "  4. Data snooping: feature selection was not driven by in-sample performance.\n"
        "Produce a pass/fail audit report for each criterion."
    ),
    backstory=(
        "You are an independent risk-model validator at a tier-1 asset manager. "
        "Your sole job is to find bias. You are sceptical by nature and push back "
        "on any claim that cannot be traced to a specific, verifiable data source."
    ),
    tools=[],
    llm=deepseek_llm,
    verbose=True,
    allow_delegation=False,
)

analysis_summary_agent = Agent(
    role="Analysis Report Synthesiser",
    goal=(
        f"Combine the quantitative scores, news context flags, and bias audit results "
        f"into a final ranked list of {ANALYSIS_TARGET_MIN}-{ANALYSIS_TARGET_MAX} stocks. "
        f"Annotate each stock with: composite_score, sector, thematic_tags, "
        f"news_context_flag (if applicable), and bias_audit_passed."
    ),
    backstory=(
        "You are the quantitative research team lead. You translate raw factor outputs "
        "into a clean, audited candidate list that traders and portfolio managers can act on. "
        "You are known for clear, concise summaries that highlight both opportunity and risk."
    ),
    tools=[],
    llm=deepseek_llm,
    verbose=True,
    allow_delegation=False,
)


# ── Crew factory ─────────────────────────────────────────────────────────────

def build_analysis_crew(screening_report: str) -> Crew:
    # Parse candidate tickers from the screening report
    try:
        candidates = json.loads(screening_report)
        if isinstance(candidates, list):
            tickers = [c["ticker"] for c in candidates if "ticker" in c]
        else:
            tickers = []
    except Exception:
        tickers = []

    # Fallback: extract tickers by heuristic if JSON parse failed
    if not tickers:
        import re
        tickers = list(dict.fromkeys(re.findall(r'\b[A-Z]{1,5}\b', screening_report)))[:80]

    # Batch tickers for the metrics tool (process up to 80 at a time)
    batch_size = 40
    batches = [tickers[i:i+batch_size] for i in range(0, len(tickers), batch_size)]
    batch_descriptions = "\n".join(
        [f"Batch {i+1}: {', '.join(b)}" for i, b in enumerate(batches)]
    )

    task_metrics = Task(
        description=(
            f"Compute all MASFIN Table-2 metrics for the following candidate tickers.\n\n"
            f"Processing batches:\n{batch_descriptions}\n\n"
            f"For each batch, call the Yahoo Finance Metrics tool with a comma-separated "
            f"list of tickers.  Collect all results.\n\n"
            f"After computing metrics, rank the full universe by composite score:\n"
            f"  composite = 0.30×sharpe + 0.25×sortino + 0.20×momentum_21d_norm "
            f"+ 0.15×alpha_norm + 0.10×volume_trend\n"
            f"  (normalise each component to [0,1] range across all tickers)\n\n"
            f"Flag for removal:\n"
            f"  - max_drawdown < -15% (excessive drawdown)\n"
            f"  - volatility > 60% annualised (excessive risk)\n"
            f"  - rsi_14 > 80 (overbought, avoid chasing)\n\n"
            f"Return the top {ANALYSIS_TARGET_MAX + 10} stocks by composite score."
        ),
        expected_output=(
            f"A JSON array of up to {ANALYSIS_TARGET_MAX + 10} stock metric objects, "
            f"sorted by composite_score descending.  Each object must include all 15 metrics "
            f"plus composite_score and removal_flag (bool)."
        ),
        agent=quant_metrics_analyst,
    )

    task_news_context = Task(
        description=(
            f"For the top-ranked stocks from the metrics analysis, retrieve Finnhub news "
            f"to identify narrative-momentum contradictions.\n\n"
            f"Process the top 30 stocks by composite_score.\n"
            f"For each, call Finnhub Company News tool and classify:\n"
            f"  - CONFIRMED: news supports the positive momentum\n"
            f"  - NEUTRAL: news is mixed or irrelevant\n"
            f"  - CONTRADICTED: negative/warning news despite strong metrics\n"
            f"  - HIGH_RISK: news matches Postmortem failure patterns\n\n"
            f"Return a dict mapping ticker → news_context_classification with one-line evidence."
        ),
        expected_output=(
            "A JSON object: {ticker: {classification, evidence_headline, risk_level}} "
            "for the top 30 stocks."
        ),
        agent=news_context_analyst,
        context=[task_metrics],
    )

    task_audit = Task(
        description=(
            f"Conduct a bias audit of the quantitative analysis.\n\n"
            f"Check each of the following criteria and return PASS or FAIL with evidence:\n\n"
            f"1. LOOK_AHEAD_BIAS: Were any metrics computed using data after yesterday's close?\n"
            f"   - All yahoo_metrics_tool calls use T-1 cutoff by design.\n"
            f"   - Verify the metrics report confirms this.\n\n"
            f"2. SURVIVORSHIP_BIAS: Were any known-failed companies included in the analysis?\n"
            f"   - Cross-check against the delisted tickers list.\n\n"
            f"3. OVERFITTING: Does any stock have more than 15 features used for scoring?\n"
            f"   - The metrics tool returns exactly 15 features — confirm this.\n\n"
            f"4. FEATURE_COUNT: Confirm the 15 features are within MASFIN Table-2 specification.\n\n"
            f"Output a structured audit report."
        ),
        expected_output=(
            "A JSON object: {criterion: {status: 'PASS'|'FAIL', evidence: str}} "
            "for all 4 criteria, plus overall audit_passed (bool)."
        ),
        agent=bias_auditor,
        context=[task_metrics],
    )

    task_summary = Task(
        description=(
            f"Produce the final ranked analysis list of {ANALYSIS_TARGET_MIN}-{ANALYSIS_TARGET_MAX} stocks.\n\n"
            f"Rules:\n"
            f"  1. Start with the composite-score-ranked metrics list.\n"
            f"  2. Downgrade (reduce score by 1.5 points) stocks classified as CONTRADICTED.\n"
            f"  3. Remove stocks classified as HIGH_RISK.\n"
            f"  4. Remove stocks with removal_flag=True.\n"
            f"  5. If audit_passed=False for any criterion, add a global warning.\n"
            f"  6. Ensure sector diversity: no more than 30% from any single sector.\n"
            f"  7. Select the top {ANALYSIS_TARGET_MIN}-{ANALYSIS_TARGET_MAX} after all adjustments.\n\n"
            f"Output format (JSON array):\n"
            f'[{{"ticker": "NVDA", "sector": "Technology", "composite_score": 8.7, '
            f'"thematic_tags": ["AI", "Semiconductors"], '
            f'"news_context": "CONFIRMED", '
            f'"bias_audit_passed": true, '
            f'"key_metrics": {{"sharpe": 1.82, "sortino": 2.14, "ret_21d": 12.3, "volatility": 28.5}}'
            f'}}, ...]\n\n'
            f"Return ONLY the JSON array."
        ),
        expected_output=(
            f"A JSON array of {ANALYSIS_TARGET_MIN}-{ANALYSIS_TARGET_MAX} stock objects "
            f"with all required fields."
        ),
        agent=analysis_summary_agent,
        context=[task_metrics, task_news_context, task_audit],
    )

    return Crew(
        agents=[quant_metrics_analyst, news_context_analyst, bias_auditor, analysis_summary_agent],
        tasks=[task_metrics, task_news_context, task_audit, task_summary],
        process=Process.sequential,
        verbose=True,
    )
