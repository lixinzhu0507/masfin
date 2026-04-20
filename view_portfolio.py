"""
查看最新投资组合报告，格式化输出。
用法：python view_portfolio.py
"""

import glob
import json
import os
import re

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "reports")


def load_latest(stage="stage5_portfolio"):
    files = sorted(glob.glob(os.path.join(REPORTS_DIR, f"{stage}_*.json")))
    if not files:
        print(f"未找到 {stage} 报告。")
        return None
    path = files[-1]
    print(f"读取：{path}\n")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    result = data.get("result", "")
    # result 可能是字符串（内嵌了 JSON），需要二次解析
    if isinstance(result, str):
        # 去掉 markdown code block 标记
        result = re.sub(r"^```json\s*|```$", "", result.strip(), flags=re.MULTILINE)
        try:
            result = json.loads(result)
        except Exception:
            # 尝试提取第一个 { ... } 块
            m = re.search(r'\{.*\}', result, re.DOTALL)
            if m:
                try:
                    result = json.loads(m.group())
                except Exception:
                    pass
    return result, data.get("date", "")


def print_portfolio(result, date):
    if not isinstance(result, dict):
        print("无法解析投资组合数据，原始内容：")
        print(str(result)[:2000])
        return

    portfolio = result.get("portfolio", [])
    total = result.get("total_stocks", len(portfolio))
    metrics = result.get("portfolio_metrics", {})
    sector_w = result.get("sector_weights", {})
    weekly_r = result.get("expected_weekly_return", "N/A")
    risk = result.get("risk_level", "N/A")
    audit = "✅ 通过" if result.get("bias_audit_passed") else "⚠️  未通过"

    print("=" * 65)
    print(f"  MASFIN 投资组合报告  |  日期：{date}")
    print("=" * 65)
    print(f"  持仓数量：{total}只    风险等级：{risk}    偏差审查：{audit}")
    print(f"  预期周收益：{weekly_r}")
    print(f"  组合均值 — Sharpe：{metrics.get('avg_sharpe','N/A')}  "
          f"Sortino：{metrics.get('avg_sortino','N/A')}  "
          f"波动率：{metrics.get('weighted_volatility','N/A')}%")
    print("-" * 65)
    print(f"  {'代码':<6} {'权重':>6}  {'行业':<22}  {'Sharpe':>7}  {'Sortino':>8}")
    print(f"  {'─'*6} {'─'*6}  {'─'*22}  {'─'*7}  {'─'*8}")

    for s in sorted(portfolio, key=lambda x: x.get("weight", 0), reverse=True):
        print(f"  {s.get('ticker',''):<6} "
              f"{s.get('weight',0):>5.1f}%  "
              f"{s.get('sector',''):<22}  "
              f"{s.get('sharpe', s.get('key_metrics',{}).get('sharpe','N/A')):>7}  "
              f"{s.get('sortino', s.get('key_metrics',{}).get('sortino','N/A')):>8}")

    print("-" * 65)
    print("  行业分布：")
    for sec, w in sorted(sector_w.items(), key=lambda x: -x[1]):
        bar = "█" * int(w / 2)
        print(f"    {sec:<24} {w:>5.1f}%  {bar}")
    print("=" * 65)

    if portfolio:
        print("\n  持仓理由：")
        for s in sorted(portfolio, key=lambda x: x.get("weight", 0), reverse=True):
            r = s.get("rationale", s.get("inclusion_reason", ""))
            if r:
                print(f"  {s.get('ticker',''):<6}  {r}")


if __name__ == "__main__":
    out = load_latest("stage5_portfolio")
    if out:
        result, date = out
        print_portfolio(result, date)
