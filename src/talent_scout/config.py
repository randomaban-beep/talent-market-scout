"""Central configuration. Everything tunable lives here (or in .env)."""
import os

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


# --- LLM -------------------------------------------------------------------
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
# Used only when the primary model fails to produce valid structured output twice.
OPENAI_FALLBACK_MODEL = os.getenv("OPENAI_FALLBACK_MODEL", "gpt-4o")

# --- Agent behaviour ---------------------------------------------------------
MIN_POSTINGS = _int("MIN_POSTINGS", 30)          # "enough postings" threshold
TARGET_POSTINGS = _int("TARGET_POSTINGS", 150)   # default search target
MAX_BROADEN_RETRIES = 2                          # spec: at most twice
MAX_CLARIFY_ROUNDS = 2                           # never interrogate the user forever
BATCH_SIZE = _int("BATCH_SIZE", 25)              # postings per LLM extraction call
MAX_ANALYSED = _int("MAX_ANALYSED", 400)         # cost guard
MAX_TOOL_CALLS = 12                              # per fetch attempt
MAX_TOOL_ROUNDS = 6                              # model <-> tool loop bound per attempt

# --- Confidence thresholds (justified in README) ------------------------------
CONF_HIGH_MIN = 30      # >= 30 postings behind an insight -> High
CONF_MEDIUM_MIN = 10    # 10-29 -> Medium, < 10 -> Low
CONF_DISPERSION_LIMIT = 2.0  # p75/p25 pay ratio above this downgrades pay confidence one level

# --- Adzuna ------------------------------------------------------------------
ADZUNA_BASE = "https://api.adzuna.com/v1/api/jobs"
COUNTRY_CURRENCY = {
    "gb": "GBP", "us": "USD", "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL",
    "ca": "CAD", "ch": "CHF", "de": "EUR", "es": "EUR", "fr": "EUR", "in": "INR",
    "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD",
    "za": "ZAR",
}


def adzuna_credentials() -> tuple[str, str]:
    return os.getenv("ADZUNA_APP_ID", ""), os.getenv("ADZUNA_APP_KEY", "")
