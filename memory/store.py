"""
memory/store.py — Lightweight user preference memory.

Persists preferences to a local JSON file so future recommendations
can be personalised.  In production, replace with a proper DB.
"""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

MEMORY_FILE = Path(__file__).parent / "user_prefs.json"


def load_preferences(user_id: str) -> dict:
    """Return stored preferences for a user, or empty dict if none."""
    if not MEMORY_FILE.exists():
        return {}
    try:
        data = json.loads(MEMORY_FILE.read_text())
        return data.get(user_id, {})
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Could not read memory file: %s", e)
        return {}


def save_preferences(user_id: str, prefs: dict) -> None:
    """Merge and persist updated preferences for a user."""
    existing: dict = {}
    if MEMORY_FILE.exists():
        try:
            existing = json.loads(MEMORY_FILE.read_text())
        except (json.JSONDecodeError, OSError):
            pass

    existing.setdefault(user_id, {}).update(prefs)

    try:
        MEMORY_FILE.write_text(json.dumps(existing, indent=2))
        logger.info("Preferences saved for user: %s", user_id)
    except OSError as e:
        logger.warning("Could not write memory file: %s", e)
