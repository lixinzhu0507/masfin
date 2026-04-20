import os
from crewai import LLM
from dotenv import load_dotenv

load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")

if not DEEPSEEK_API_KEY:
    raise ValueError("DEEPSEEK_API_KEY not set in environment / .env")
if not FINNHUB_API_KEY:
    raise ValueError("FINNHUB_API_KEY not set in environment / .env")

# CrewAI LLM instance — model prefix "openai/" is required for non-OpenAI endpoints
deepseek_llm = LLM(
    model="openai/deepseek-chat",
    base_url="https://api.deepseek.com",
    api_key=DEEPSEEK_API_KEY,
    temperature=0.3,
)

# Pipeline tuning constants
SCREENING_TARGET_MIN = 50
SCREENING_TARGET_MAX = 100
ANALYSIS_TARGET_MIN = 35
ANALYSIS_TARGET_MAX = 50
TIMING_TARGET_MIN = 20
TIMING_TARGET_MAX = 30
PORTFOLIO_TARGET_MIN = 15
PORTFOLIO_TARGET_MAX = 30

# Risk constraints
MAX_SINGLE_WEIGHT = 10.0   # %
MAX_SECTOR_WEIGHT = 30.0   # %

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)
