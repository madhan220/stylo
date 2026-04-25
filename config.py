"""
config.py — Centralised configuration loader.

All secrets are read exclusively from environment variables (via .env file
in development).  Nothing sensitive is ever hardcoded here or anywhere else
in the codebase.
"""

import os
from dotenv import load_dotenv

# Load .env file if present (development convenience).
# In production, set env vars directly in the host / container.
load_dotenv()


def _require(var: str) -> str:
    """Return the value of an env var or raise a clear error."""
    value = os.getenv(var)
    if not value:
        raise EnvironmentError(
            f"Required environment variable '{var}' is not set. "
            "See .env.example for setup instructions."
        )
    return value


# --- API keys (never logged, never returned in responses) ---
# Single key for both LLM reasoning and weather estimation
STYLING_API_KEY: str = _require("STYLING_API_KEY")

# --- Pixabay image search — optional, get free key at pixabay.com/api/docs ---
PIXABAY_API_KEY: str = os.getenv("PIXABAY_API_KEY", "")

# --- Groq endpoint ---
GROK_BASE_URL: str = os.getenv("GROK_BASE_URL", "https://api.groq.com/openai/v1")
GROK_MODEL: str = os.getenv("GROK_MODEL", "llama-3.3-70b-versatile")
