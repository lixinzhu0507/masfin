"""
Stage 1 — Postmortem Crew
Analyses delisted / failed companies to extract structural risk signals.
Outputs a JSON risk report that is injected into Stage 2 to combat
survivorship bias throughout the pipeline.

Agents:
  1. Risk Factor Analyst        — extracts structural failure factors from news
  2. Sentiment Dynamics Analyst — traces sentiment trajectory before delisting
  3. Summary Agent              — consolidates into structured JSON report
"""

import json
from crewai import Agent, Crew, Process, Task

from config import deepseek_llm
from data.delisted_firms import DELISTED_FIRMS
from tools.finnhub_tool import finnhub_news_tool


# ── Agents ────────────────────────────────────────────────────────────────────

risk_factor_analyst = Agent(
    role="Risk Factor Analyst",
    goal=(
        "From news headlines and summaries of delisted companies, identify the "
        "structural risk factors (governance failures, cash-burn, regulatory "
        "violations, product failures, accounting fraud, macro shocks) that "
        "led to each company's removal from public markets."
    ),
    backstory=(
        "You are a forensic equity analyst specialising in post-mortem research. "
        "You have studied over 200 corporate failures and can read early warning "
        "signals hidden in routine press releases and earnings commentary. "
        "Your analysis forms the anti-bias foundation of the entire investment pipeline."
    ),
    tools=[finnhub_news_tool],
    llm=deepseek_llm,
    verbose=True,
    allow_delegation=False,
)

sentiment_dynamics_analyst = Agent(
    role="Sentiment Dynamics Analyst",
    goal=(
        "Map the sentiment trajectory for each delisted company in the 90 days "
        "before delisting: characterise the arc from initial optimism → growing "
        "concern → collapse, and identify which sentiment signals appeared first."
    ),
    backstory=(
        "You specialise in NLP-based sentiment analysis applied to financial news. "
        "You have documented how sentiment collapses follow predictable patterns "
        "and you know which leading indicators precede price crashes by weeks. "
        "Your findings will later be used to screen out stocks showing similar "
        "early-warning patterns."
    ),
    tools=[finnhub_news_tool],
    llm=deepseek_llm,
    verbose=True,
    allow_delegation=False,
)

postmortem_summary_agent = Agent(
    role="Postmortem Report Synthesiser",
    goal=(
        "Integrate the risk-factor analysis and sentiment-trajectory findings into "
        "a single structured JSON risk report.  The report must enumerate: "
        "(1) sector-level failure patterns, "
        "(2) top-10 early-warning signals ranked by frequency, "
        "(3) sentiment collapse signatures, "
        "(4) a bias-audit checklist confirming survivorship-bias mitigation."
    ),
    backstory=(
        "You are a senior research director who transforms raw analyst findings into "
        "actionable, machine-readable intelligence. You are meticulous about structure "
        "and ensure every claim is traceable to evidence."
    ),
    tools=[],
    llm=deepseek_llm,
    verbose=True,
    allow_delegation=False,
)


# ── Tasks ─────────────────────────────────────────────────────────────────────

def build_postmortem_crew() -> Crew:
    firms_json = json.dumps(DELISTED_FIRMS, ensure_ascii=False, indent=2)

    task_risk = Task(
        description=(
            f"Analyse the following delisted companies and fetch their recent news "
            f"via Finnhub to identify structural failure factors.\n\n"
            f"Delisted firms:\n{firms_json}\n\n"
            f"For each company:\n"
            f"  a) Call the Finnhub Company News tool with the ticker symbol.\n"
            f"  b) Identify 3-5 structural risk factors from the news.\n"
            f"  c) Classify each factor: governance / financial / product / regulatory / macro.\n"
            f"Output a Python-dict-style list of findings."
        ),
        expected_output=(
            "A list of dicts, one per company, each containing: ticker, sector, "
            "delisting_reason, risk_factors (list of classified factors), "
            "evidence_headlines (list of up to 3 supporting headlines)."
        ),
        agent=risk_factor_analyst,
    )

    task_sentiment = Task(
        description=(
            f"For each company in the delisted list below, use the Finnhub Company News "
            f"tool to reconstruct the sentiment arc before delisting.\n\n"
            f"Delisted firms:\n{firms_json}\n\n"
            f"Classify each news item as: POSITIVE / NEUTRAL / NEGATIVE / WARNING.\n"
            f"Then summarise the trajectory as one of:\n"
            f"  - 'Gradual Decline'  (negative news accumulates slowly)\n"
            f"  - 'Sudden Collapse'  (abrupt negative shock)\n"
            f"  - 'False Recovery'   (brief positive then crash)\n"
            f"Note the earliest warning signal observed for each company."
        ),
        expected_output=(
            "A list of dicts: ticker, sentiment_trajectory_type, "
            "earliest_warning_signal, key_sentiment_events (list of 3 events "
            "with date, sentiment, headline)."
        ),
        agent=sentiment_dynamics_analyst,
        context=[task_risk],
    )

    task_summary = Task(
        description=(
            "Using the outputs from the Risk Factor Analyst and the Sentiment Dynamics "
            "Analyst, produce a single consolidated JSON risk report.\n\n"
            "The report must follow this exact schema:\n"
            "{\n"
            '  "report_type": "postmortem_risk_report",\n'
            '  "companies_analysed": <int>,\n'
            '  "sector_failure_patterns": [\n'
            '    {"sector": <str>, "common_failures": [<str>], "frequency": <int>}\n'
            '  ],\n'
            '  "top_warning_signals": [\n'
            '    {"rank": <int>, "signal": <str>, "frequency": <int>, "lead_time_days": <int>}\n'
            '  ],\n'
            '  "sentiment_collapse_signatures": [\n'
            '    {"type": <str>, "description": <str>, "example_ticker": <str>}\n'
            '  ],\n'
            '  "risk_flags_for_screening": [<str>],\n'
            '  "bias_audit": {\n'
            '    "survivorship_bias_mitigated": true,\n'
            '    "future_data_used": false,\n'
            '    "notes": <str>\n'
            '  }\n'
            "}\n\n"
            "Return ONLY the JSON object, no surrounding text."
        ),
        expected_output=(
            "A valid JSON string matching the schema above, with all fields populated."
        ),
        agent=postmortem_summary_agent,
        context=[task_risk, task_sentiment],
    )

    return Crew(
        agents=[risk_factor_analyst, sentiment_dynamics_analyst, postmortem_summary_agent],
        tasks=[task_risk, task_sentiment, task_summary],
        process=Process.sequential,
        verbose=True,
    )
