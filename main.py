"""
MASFIN — Multi-Agent Stock Finance Pipeline
Entry point for the full 5-stage weekly portfolio generation pipeline.

Usage:
    python main.py                  # full interactive run (with HITL checkpoints)
    python main.py --auto           # fully automated (skip HITL prompts)
    python main.py --stage 3        # resume from a specific stage
    python main.py --report <file>  # load a prior stage's JSON and continue

Each stage saves its output to reports/{stage}_{date}.json.
"""

import argparse
import json
import os
import sys
from datetime import datetime

from config import REPORTS_DIR
from crews.postmortem_crew import build_postmortem_crew
from crews.screening_crew import build_screening_crew
from crews.analysis_crew import build_analysis_crew
from crews.timing_crew import build_timing_crew
from crews.portfolio_crew import build_portfolio_crew

TODAY = datetime.today().strftime("%Y-%m-%d")


# ── Utilities ────────────────────────────────────────────────────────────────

def save_report(stage: str, content: str) -> str:
    """Persist stage output as JSON+Markdown.  Returns the file path."""
    fname = os.path.join(REPORTS_DIR, f"{stage}_{TODAY}.json")

    # Try to parse as JSON for pretty-printing; fall back to raw string
    try:
        data = json.loads(content)
        payload = {
            "stage":     stage,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "date":      TODAY,
            "result":    data,
        }
    except (json.JSONDecodeError, TypeError):
        payload = {
            "stage":     stage,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "date":      TODAY,
            "result":    content,
        }

    with open(fname, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"  [saved] {fname}")
    return fname


def load_report(stage: str) -> str | None:
    """Load the most recent saved report for a stage."""
    fname = os.path.join(REPORTS_DIR, f"{stage}_{TODAY}.json")
    if os.path.exists(fname):
        with open(fname, "r", encoding="utf-8") as f:
            data = json.load(f)
        result = data.get("result", "")
        return json.dumps(result) if not isinstance(result, str) else result
    return None


def hitl_checkpoint(stage_name: str, report: str, auto: bool = False) -> bool:
    """
    Human-in-the-Loop checkpoint.
    Prints a summary and asks the user whether to continue.
    Returns True to proceed, False to stop.
    """
    divider = "=" * 60
    print(f"\n{divider}")
    print(f"  [{stage_name}] 阶段完成")
    print(divider)

    # Print a meaningful preview
    preview = report[:2000]
    try:
        parsed = json.loads(report)
        if isinstance(parsed, list):
            print(f"  输出：{len(parsed)} 只股票候选")
            preview = json.dumps(parsed[:5], ensure_ascii=False, indent=2)
        elif isinstance(parsed, dict):
            # Show top-level keys and portfolio summary if available
            if "portfolio" in parsed:
                stocks = parsed["portfolio"]
                print(f"  最终组合：{len(stocks)} 只股票")
                preview = json.dumps(stocks[:5], ensure_ascii=False, indent=2)
    except Exception:
        pass

    print(f"\n--- 报告摘要（前 2000 字符）---\n{preview}\n")
    print(divider)

    if auto:
        print("  [自动模式] 继续下一阶段...")
        return True

    while True:
        answer = input("是否继续下一阶段？(y=继续 / n=停止 / v=查看完整报告): ").strip().lower()
        if answer == "y":
            return True
        elif answer == "n":
            print("流程已停止。完整报告已保存至 reports/ 目录。")
            return False
        elif answer == "v":
            print(report)
        else:
            print("请输入 y / n / v")


def extract_result(crew_output) -> str:
    """Extract string from CrewAI output (handles different return types)."""
    if hasattr(crew_output, "raw"):
        return crew_output.raw
    if hasattr(crew_output, "result"):
        return crew_output.result
    return str(crew_output)


# ── Pipeline stages ──────────────────────────────────────────────────────────

def run_stage1(auto: bool = False) -> str | None:
    """Stage 1: Postmortem — delisted company analysis."""
    print("\n" + "─" * 60)
    print("  阶段 1/5 — 退市公司分析（Postmortem Crew）")
    print("─" * 60)

    cached = load_report("stage1_postmortem")
    if cached:
        print("  [cache] 发现今日已有 Stage 1 报告，直接加载。")
        if hitl_checkpoint("退市分析（缓存）", cached, auto):
            return cached
        return None

    crew = build_postmortem_crew()
    result = crew.kickoff()
    report = extract_result(result)
    save_report("stage1_postmortem", report)

    if hitl_checkpoint("退市分析", report, auto):
        return report
    return None


def run_stage2(postmortem_report: str, auto: bool = False) -> str | None:
    """Stage 2: Screening — 50-100 candidates from S&P 500."""
    print("\n" + "─" * 60)
    print("  阶段 2/5 — 全市场筛选（Screening Crew）")
    print("─" * 60)

    cached = load_report("stage2_screening")
    if cached:
        print("  [cache] 发现今日已有 Stage 2 报告，直接加载。")
        if hitl_checkpoint("股票筛选（缓存）", cached, auto):
            return cached
        return None

    crew = build_screening_crew(postmortem_report)
    result = crew.kickoff(inputs={"postmortem_report": postmortem_report})
    report = extract_result(result)
    save_report("stage2_screening", report)

    if hitl_checkpoint("股票筛选", report, auto):
        return report
    return None


def run_stage3(screening_report: str, auto: bool = False) -> str | None:
    """Stage 3: Analysis — quantitative metrics, 35-50 stocks."""
    print("\n" + "─" * 60)
    print("  阶段 3/5 — 量化分析（Analysis Crew）")
    print("─" * 60)

    cached = load_report("stage3_analysis")
    if cached:
        print("  [cache] 发现今日已有 Stage 3 报告，直接加载。")
        if hitl_checkpoint("量化分析（缓存）", cached, auto):
            return cached
        return None

    crew = build_analysis_crew(screening_report)
    result = crew.kickoff(inputs={"screening_report": screening_report})
    report = extract_result(result)
    save_report("stage3_analysis", report)

    if hitl_checkpoint("量化分析", report, auto):
        return report
    return None


def run_stage4(analysis_report: str, auto: bool = False) -> str | None:
    """Stage 4: Timing — entry signal decisions, 20-30 stocks."""
    print("\n" + "─" * 60)
    print("  阶段 4/5 — 入场时机判断（Timing Crew）")
    print("─" * 60)

    cached = load_report("stage4_timing")
    if cached:
        print("  [cache] 发现今日已有 Stage 4 报告，直接加载。")
        if hitl_checkpoint("时机判断（缓存）", cached, auto):
            return cached
        return None

    crew = build_timing_crew(analysis_report)
    result = crew.kickoff(inputs={"analysis_report": analysis_report})
    report = extract_result(result)
    save_report("stage4_timing", report)

    if hitl_checkpoint("时机判断", report, auto):
        return report
    return None


def run_stage5(timing_report: str, auto: bool = False) -> str | None:
    """Stage 5: Portfolio — final 15-30 stock portfolio with weights."""
    print("\n" + "─" * 60)
    print("  阶段 5/5 — 仓位分配（Portfolio Crew）")
    print("─" * 60)

    crew = build_portfolio_crew(timing_report)
    result = crew.kickoff(inputs={"timing_report": timing_report})
    report = extract_result(result)
    save_report("stage5_portfolio", report)

    # Final output — always show even in auto mode
    print("\n" + "=" * 60)
    print("  最终投资组合已生成")
    print("=" * 60)
    try:
        portfolio = json.loads(report)
        if isinstance(portfolio, dict) and "portfolio" in portfolio:
            stocks = portfolio["portfolio"]
            print(f"\n  总持仓数量：{portfolio.get('total_stocks', len(stocks))}")
            print(f"  风险等级：{portfolio.get('risk_level', 'N/A')}")
            print(f"  偏差审查：{'通过' if portfolio.get('bias_audit_passed') else '警告'}\n")
            print(f"  {'代码':<8} {'权重(%)':>8}  {'行业':<20}  {'理由'}")
            print(f"  {'─'*8} {'─'*8}  {'─'*20}  {'─'*30}")
            for s in sorted(stocks, key=lambda x: x.get("weight", 0), reverse=True):
                print(f"  {s.get('ticker',''):<8} {s.get('weight',0):>7.1f}%  "
                      f"{s.get('sector',''):<20}  {s.get('rationale','')[:40]}")
        else:
            print(report[:2000])
    except Exception:
        print(report[:2000])

    return report


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="MASFIN — Multi-Agent Stock Finance Pipeline"
    )
    parser.add_argument("--auto",  action="store_true",
                        help="跳过 HITL 确认，全自动运行")
    parser.add_argument("--stage", type=int, default=1, choices=range(1, 6),
                        help="从指定阶段开始运行（1-5）")
    parser.add_argument("--report", type=str, default=None,
                        help="上一阶段报告文件路径（JSON），用于断点续跑")
    args = parser.parse_args()

    auto = args.auto
    start_stage = args.stage
    prior_report = None

    if args.report:
        with open(args.report, "r", encoding="utf-8") as f:
            data = json.load(f)
        prior_report = data.get("result", "")
        if not isinstance(prior_report, str):
            prior_report = json.dumps(prior_report)
        print(f"  [加载] 从文件加载报告：{args.report}")

    print("\n" + "=" * 60)
    print("  MASFIN — 多Agent股票投资组合生成系统")
    print(f"  运行日期：{TODAY}")
    print(f"  起始阶段：Stage {start_stage}")
    print(f"  模式：{'自动' if auto else 'HITL 交互'}")
    print("=" * 60)

    # ── Stage 1 ──
    if start_stage <= 1:
        r1 = run_stage1(auto)
        if r1 is None:
            sys.exit(0)
    else:
        r1 = prior_report or load_report("stage1_postmortem")
        if not r1:
            print("错误：未找到 Stage 1 报告，请先运行 Stage 1 或提供 --report 参数。")
            sys.exit(1)

    # ── Stage 2 ──
    if start_stage <= 2:
        r2 = run_stage2(r1, auto)
        if r2 is None:
            sys.exit(0)
    else:
        r2 = prior_report or load_report("stage2_screening")
        if not r2:
            print("错误：未找到 Stage 2 报告。")
            sys.exit(1)

    # ── Stage 3 ──
    if start_stage <= 3:
        r3 = run_stage3(r2, auto)
        if r3 is None:
            sys.exit(0)
    else:
        r3 = prior_report or load_report("stage3_analysis")
        if not r3:
            print("错误：未找到 Stage 3 报告。")
            sys.exit(1)

    # ── Stage 4 ──
    if start_stage <= 4:
        r4 = run_stage4(r3, auto)
        if r4 is None:
            sys.exit(0)
    else:
        r4 = prior_report or load_report("stage4_timing")
        if not r4:
            print("错误：未找到 Stage 4 报告。")
            sys.exit(1)

    # ── Stage 5 ──
    run_stage5(r4, auto)

    print(f"\n  [完成] 完整报告已保存至：{REPORTS_DIR}")
    print("  [免责声明] 本系统输出仅供学术研究复现，不构成投资建议。\n")


if __name__ == "__main__":
    main()
