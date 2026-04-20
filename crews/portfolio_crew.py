"""
Stage 5 — Portfolio Crew
Resolves conflicts, enforces diversification constraints, and allocates position
weights to produce the final 15-30 stock portfolio with weights summing to 100%.

Position sizing rules (MASFIN §4.2):
  - Single stock max weight: 10%
  - Single sector max weight: 30%
  - Weight proportional to risk-adjusted return (Sharpe × Sortino proxy)
  - Minimum weight: ~1.5% (to avoid negligible positions)

Note: This is the ONLY stage without a Summary Agent — the Weight Allocator
produces the final output directly.

Agents:
  1. Conflict Resolver        — challenges weak picks, removes bias suspects
  2. Diversification Auditor  — enforces sector/concentration limits
  3. Weight Allocator         — computes and normalises final weights
"""

import json

from crewai import Agent, Crew, Process, Task

from config import (
    deepseek_llm,
    PORTFOLIO_TARGET_MIN,
    PORTFOLIO_TARGET_MAX,
    MAX_SINGLE_WEIGHT,
    MAX_SECTOR_WEIGHT,
)
from tools.yahoo_finance_tool import yahoo_metrics_tool


# ── Agents ────────────────────────────────────────────────────────────────────

conflict_resolver = Agent(
    role="Conflict Resolver",
    goal=(
        "Challenge every stock in the timing-approved list. For each stock, ask: "
        "(1) Is the buy rationale robust or could it be explained by recency bias? "
        "(2) Is there a simpler explanation for the momentum (short squeeze, one-time event)? "
        "(3) Does the stock meet a minimum quality bar: sortino > 1.2, sharpe > 0.8? "
        "Remove any stock that fails scrutiny. Flag borderline cases for the Diversification Auditor."
    ),
    backstory=(
        "You are the devil's advocate on the investment committee. You have saved "
        "the fund from several blow-ups by refusing to accept momentum without "
        "fundamental support. You apply a strict quality screen and reject any stock "
        "where the bullish case rests on narrative rather than numbers."
    ),
    tools=[yahoo_metrics_tool],
    llm=deepseek_llm,
    verbose=True,
    allow_delegation=False,
)

diversification_auditor = Agent(
    role="Diversification Auditor",
    goal=(
        f"Ensure the final portfolio meets diversification requirements:\n"
        f"  - No single sector exceeds {MAX_SECTOR_WEIGHT}% of portfolio weight.\n"
        f"  - At least 5 different GICS sectors represented.\n"
        f"  - No single stock exceeds {MAX_SINGLE_WEIGHT}% weight.\n"
        f"  - Total number of stocks: {PORTFOLIO_TARGET_MIN}-{PORTFOLIO_TARGET_MAX}.\n"
        f"If any constraint is violated, recommend which stocks to add or remove "
        f"to restore balance, while minimising score degradation."
    ),
    backstory=(
        "You are the risk management officer responsible for portfolio construction. "
        "You have seen how concentrated bets, even in correct sectors, can destroy "
        "risk-adjusted returns during rotations. You enforce diversification with "
        "mathematical precision and document every decision."
    ),
    tools=[],
    llm=deepseek_llm,
    verbose=True,
    allow_delegation=False,
)

weight_allocator = Agent(
    role="Weight Allocator",
    goal=(
        f"Compute the final position weights for the approved stock list using a "
        f"risk-adjusted allocation method.\n\n"
        f"Algorithm:\n"
        f"  1. Base score = Sharpe × max(Sortino, 0.1)\n"
        f"  2. Raw weight_i = base_score_i / Σ base_score_j\n"
        f"  3. Cap each weight at {MAX_SINGLE_WEIGHT}%. Redistribute excess pro-rata.\n"
        f"  4. Cap each sector at {MAX_SECTOR_WEIGHT}%. Redistribute excess to other sectors.\n"
        f"  5. Repeat steps 3-4 until stable (max 10 iterations).\n"
        f"  6. Normalise so Σ weights = 100%.\n"
        f"  7. Round to 1 decimal place.\n\n"
        f"Output the final portfolio as a structured JSON object."
    ),
    backstory=(
        "You are a quantitative portfolio optimizer with expertise in risk-parity "
        "and factor-based allocation. You implement allocation algorithms precisely "
        "and always verify that weights sum to exactly 100% before submitting."
    ),
    tools=[],
    llm=deepseek_llm,
    verbose=True,
    allow_delegation=False,
)


# ── Crew factory ─────────────────────────────────────────────────────────────

def build_portfolio_crew(timing_report: str) -> Crew:
    try:
        candidates = json.loads(timing_report)
        n_candidates = len(candidates) if isinstance(candidates, list) else "unknown"
    except Exception:
        n_candidates = "unknown"

    task_conflict = Task(
        description=(
            f"Review the following timing-approved stock list and challenge each pick:\n\n"
            f"{timing_report[:4000]}\n\n"
            f"For each stock, call Yahoo Finance Metrics tool to verify the quality bar:\n"
            f"  PASS criteria: sortino > 1.2 AND sharpe > 0.8 AND max_drawdown > -15%\n"
            f"  BORDERLINE:    sortino 0.8-1.2 OR sharpe 0.5-0.8\n"
            f"  REJECT:        any criterion below minimums OR clear recency-bias indicators\n\n"
            f"Process in batches of 15. Return:\n"
            f"  - approved_list: tickers that PASS quality bar\n"
            f"  - borderline_list: tickers that might be rescued by diversification needs\n"
            f"  - rejected_list: tickers removed with rejection reason\n\n"
            f"Output as JSON with three lists."
        ),
        expected_output=(
            "JSON object: {approved_list: [{ticker, sharpe, sortino, max_drawdown, status}], "
            "borderline_list: [{ticker, issue, salvageable}], "
            "rejected_list: [{ticker, rejection_reason}]}"
        ),
        agent=conflict_resolver,
    )

    task_diversify = Task(
        description=(
            f"Review the approved (and potentially borderline) stocks from the Conflict "
            f"Resolver and enforce portfolio diversification.\n\n"
            f"Target: {PORTFOLIO_TARGET_MIN}-{PORTFOLIO_TARGET_MAX} stocks.\n\n"
            f"Constraints to enforce:\n"
            f"  A. Sector limit: no sector > {MAX_SECTOR_WEIGHT}% (by estimated equal weight first).\n"
            f"  B. Minimum sectors: at least 5 GICS sectors must be represented.\n"
            f"  C. If approved_list is too small for diversity: include borderline picks "
            f"     from under-represented sectors only.\n"
            f"  D. If approved_list is too large (> {PORTFOLIO_TARGET_MAX}): "
            f"     remove the lowest-scoring stocks from over-represented sectors first.\n\n"
            f"Return the final stock list (pre-weighting) as a JSON array with: "
            f"ticker, sector, sharpe, sortino, status (approved/borderline_included)."
        ),
        expected_output=(
            f"A JSON array of {PORTFOLIO_TARGET_MIN}-{PORTFOLIO_TARGET_MAX} stocks "
            f"satisfying all diversification constraints, each with: "
            f"ticker, sector, sharpe, sortino, composite_score, status."
        ),
        agent=diversification_auditor,
        context=[task_conflict],
    )

    task_weights = Task(
        description=(
            f"Allocate position weights to the final stock list from the Diversification Auditor.\n\n"
            f"Weight allocation algorithm:\n"
            f"  1. Compute base_score_i = sharpe_i × max(sortino_i, 0.1) for each stock.\n"
            f"  2. Compute raw_weight_i = base_score_i / Σ base_score_j × 100.\n"
            f"  3. Apply {MAX_SINGLE_WEIGHT}% single-stock cap: any weight > {MAX_SINGLE_WEIGHT}% "
            f"     is capped; excess is redistributed proportionally to other stocks.\n"
            f"  4. Apply {MAX_SECTOR_WEIGHT}% sector cap: sum sector weights; if > {MAX_SECTOR_WEIGHT}%, "
            f"     scale down all stocks in that sector and redistribute to other sectors.\n"
            f"  5. Iterate steps 3-4 until no caps are violated (max 10 iterations).\n"
            f"  6. Normalise: divide each weight by Σ weights × 100.\n"
            f"  7. Round weights to 1 decimal. Adjust the largest weight to ensure sum = 100.0%.\n\n"
            f"Produce the final portfolio JSON:\n"
            f"{{\n"
            f'  "date": "<today>",\n'
            f'  "portfolio": [\n'
            f'    {{"ticker": "NVDA", "weight": 8.5, "sector": "Technology", '
            f'"sharpe": 1.82, "sortino": 2.14, "rationale": "..."}},\n'
            f"    ...\n"
            f"  ],\n"
            f'  "total_stocks": <int>,\n'
            f'  "sector_weights": {{"Technology": 28.3, ...}},\n'
            f'  "expected_weekly_return": "历史分布区间（基于21日收益率均值±1σ）",\n'
            f'  "risk_level": "中" | "中高" | "高",\n'
            f'  "bias_audit_passed": true,\n'
            f'  "portfolio_metrics": {{"avg_sharpe": <float>, "avg_sortino": <float>, '
            f'"weighted_volatility": <float>}}\n'
            f"}}\n\n"
            f"IMPORTANT: Verify Σ weights = 100.0% before returning. "
            f"Return ONLY the JSON object."
        ),
        expected_output=(
            "A valid JSON object matching the final portfolio schema above. "
            f"Total stocks: {PORTFOLIO_TARGET_MIN}-{PORTFOLIO_TARGET_MAX}. "
            "Sum of weights: exactly 100.0%. All fields populated."
        ),
        agent=weight_allocator,
        context=[task_conflict, task_diversify],
    )

    return Crew(
        agents=[conflict_resolver, diversification_auditor, weight_allocator],
        tasks=[task_conflict, task_diversify, task_weights],
        process=Process.sequential,
        verbose=True,
    )
