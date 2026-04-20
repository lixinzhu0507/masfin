# MASFIN — Multi-Agent Stock Finance Pipeline

基于论文 [MASFIN (arxiv 2512.21878)](https://arxiv.org/abs/2512.21878) 的复现实现。

使用 **CrewAI** 框架 + **DeepSeek API** 构建五阶段多Agent流水线，每周自动生成 15-30 只股票的投资组合及仓位权重。

> **免责声明**：本系统输出仅供学术研究和论文复现，不构成任何投资建议。

---

## 系统架构

```
Stage 1: Postmortem Crew  ──→  退市公司失败模式分析（对抗幸存者偏差）
Stage 2: Screening Crew   ──→  S&P500 全市场筛选（50-100 候选股）
Stage 3: Analysis Crew    ──→  量化指标计算与排名（35-50 只）
Stage 4: Timing Crew      ──→  入场时机判断（20-30 只 BUY 决策）
Stage 5: Portfolio Crew   ──→  仓位权重分配（最终 15-30 只）
```

每阶段结束后支持 **Human-in-the-Loop（HITL）** 交互确认。

---

## 安装

### 1. 克隆/进入项目目录

```bash
cd masfin
```

### 2. 创建虚拟环境（推荐 Python 3.11+）

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置 API 密钥

```bash
cp .env.example .env
```

编辑 `.env`，填入：

```
DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxxxxxx
FINNHUB_API_KEY=xxxxxxxxxxxxxxxxxxxx
```

- **DeepSeek API**：在 [platform.deepseek.com](https://platform.deepseek.com) 注册获取
- **Finnhub API**：在 [finnhub.io](https://finnhub.io) 免费注册获取（免费 tier 每分钟 60 次请求）

---

## 使用方法

### 完整运行（HITL 交互模式）

```bash
python main.py
```

每个阶段完成后会暂停，显示报告摘要，并询问：
- `y` — 继续下一阶段
- `n` — 停止，保存已有报告
- `v` — 查看完整报告后再决定

### 全自动模式

```bash
python main.py --auto
```

跳过所有 HITL 确认，适合定时任务（每周自动运行）。

### 从指定阶段续跑

```bash
# 从第3阶段开始（使用今天已保存的 Stage 1/2 报告）
python main.py --stage 3

# 指定某个报告文件作为上一阶段输入
python main.py --stage 4 --report reports/stage3_analysis_2025-01-20.json
```

---

## 输出格式

所有报告保存至 `reports/` 目录：

```
reports/
├── stage1_postmortem_2025-01-20.json
├── stage2_screening_2025-01-20.json
├── stage3_analysis_2025-01-20.json
├── stage4_timing_2025-01-20.json
└── stage5_portfolio_2025-01-20.json
```

最终组合示例：

```json
{
  "date": "2025-01-20",
  "portfolio": [
    {"ticker": "NVDA", "weight": 8.5, "sector": "Technology",
     "sharpe": 1.82, "sortino": 2.14, "rationale": "AI基础设施主题+强动量"},
    {"ticker": "META", "weight": 7.2, "sector": "Communication",
     "sharpe": 1.65, "sortino": 1.88, "rationale": "广告复苏+情绪积极"}
  ],
  "total_stocks": 18,
  "sector_weights": {"Technology": 27.3, "Communication": 14.5},
  "risk_level": "中高",
  "bias_audit_passed": true,
  "portfolio_metrics": {"avg_sharpe": 1.42, "avg_sortino": 1.67, "weighted_volatility": 24.8}
}
```

---

## 偏差防控机制（MASFIN 核心贡献）

| 偏差类型 | 防控措施 |
|---------|---------|
| 幸存者偏差 | Stage 1 强制分析退市公司，将失败信号注入后续流水线 |
| 事后偏差 | 所有指标使用 T-1（昨日）截止数据，`yahoo_finance_tool.py` 强制执行 |
| 过拟合偏差 | Analysis 阶段限制每股票最多 15 个特征（MASFIN §3.3） |
| 数据泄漏 | News Context Analyst 只使用文本新闻，不引入实时价格 |

---

## 每周使用流程

1. 每周一上午运行：`python main.py --auto`
2. 检查 `reports/stage5_portfolio_<date>.json`
3. 与上周组合对比，手动调整高换手率持仓
4. 全部操作在模拟账户验证后再考虑实盘

---

## 项目结构

```
masfin/
├── main.py                   # 入口，五阶段流水线
├── config.py                 # API 配置、DeepSeek LLM 实例
├── requirements.txt
├── .env.example
├── data/
│   └── delisted_firms.py     # 退市公司硬编码列表（MASFIN Table 1）
├── crews/
│   ├── postmortem_crew.py    # Stage 1：3个Agent
│   ├── screening_crew.py     # Stage 2：3个Agent
│   ├── analysis_crew.py      # Stage 3：4个Agent
│   ├── timing_crew.py        # Stage 4：3个Agent
│   └── portfolio_crew.py     # Stage 5：3个Agent（无Summary Agent）
├── tools/
│   ├── yahoo_finance_tool.py # yfinance封装 + CrewAI @tool装饰器
│   └── finnhub_tool.py       # Finnhub封装 + CrewAI @tool装饰器
└── reports/                  # 自动生成，每阶段JSON报告
```

---

## 常见问题

**Q: CrewAI 连接 DeepSeek 报错 `model not found`？**
A: 确认 `config.py` 中 model 名为 `"openai/deepseek-chat"`（必须加 `openai/` 前缀）。

**Q: Finnhub 429 限流错误？**
A: 工具函数已内置 `time.sleep(0.5)`，如仍报错说明并发太高，可在 `finnhub_tool.py` 中将 sleep 改为 `1.0`。

**Q: 某只股票 yfinance 返回空数据？**
A: 部分代码含特殊字符（如 `BRK.B`），工具已将 `.` 替换为 `-`（`BRK-B`），如仍失败该股票会被自动跳过。

**Q: 能在 GitHub Actions 定时运行吗？**
A: 可以。在 `.github/workflows/weekly.yml` 中设置 `schedule: cron: '0 1 * * 1'`（每周一 UTC 01:00），并将 API 密钥存入 Secrets。
