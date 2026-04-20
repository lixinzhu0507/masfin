"""
Delisted / failed companies used in Stage 1 (Postmortem Crew).
Source: MASFIN paper Table 1 — hardcoded to prevent survivorship bias.
These firms were removed from major indices due to bankruptcy, non-compliance,
merger, or acquisition.  Analysing their failure patterns seeds the downstream
pipeline with risk signals that pure market-data screens would never surface.
"""

DELISTED_FIRMS = [
    # EV / Automotive
    {"ticker": "NKLA", "name": "Nikola Corporation",      "sector": "EV",       "reason": "破产",       "year": 2023},
    {"ticker": "RIDE", "name": "Lordstown Motors",        "sector": "EV",       "reason": "破产",       "year": 2023},
    {"ticker": "ZEV",  "name": "Lightning eMotors",       "sector": "EV",       "reason": "上市失败",   "year": 2023},

    # Biotech / Pharma
    {"ticker": "ADMP", "name": "Adamis Pharmaceuticals",  "sector": "Biotech",  "reason": "被收购",     "year": 2023},
    {"ticker": "SBBP", "name": "Strongbridge Biopharma",  "sector": "Biotech",  "reason": "合并",       "year": 2023},
    {"ticker": "BLUE", "name": "bluebird bio",            "sector": "Biotech",  "reason": "违规",       "year": 2024},

    # Consumer / Retail
    {"ticker": "BBBYQ","name": "Bed Bath & Beyond",       "sector": "Retail",   "reason": "破产",       "year": 2023},
    {"ticker": "REV",  "name": "Revlon",                  "sector": "Retail",   "reason": "破产",       "year": 2022},

    # Cannabis
    {"ticker": "HEXO", "name": "HEXO Corp",               "sector": "Cannabis", "reason": "股价不合规", "year": 2023},

    # Technology
    {"ticker": "GPRO", "name": "GoPro",                   "sector": "Tech",     "reason": "股价不合规", "year": 2024},
]

# Convenience: set of tickers only
DELISTED_TICKERS = {f["ticker"] for f in DELISTED_FIRMS}
