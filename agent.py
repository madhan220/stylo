"""
agent.py — Styling Agent controller.

Orchestrates the full pipeline:
  1. Fetch live weather via tool
  2. Apply rule-based logic to build context
  3. Enrich with user memory (if available)
  4. Build LLM prompt and call Grok
  5. Parse and validate structured JSON output
  6. Persist updated preferences to memory

The agent is intentionally stateless per request; memory is the only
cross-request state.
"""

import json
import logging
from tools.weather import build_weather, WeatherData
from logic.rules import build_style_context
from llm.grok_client import GrokClient, LLMClient
from memory.store import load_preferences, save_preferences

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt — instructs the LLM on its role and output contract
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a friendly personal stylist AI.
You receive context about a user and must return EXACTLY 3 outfit recommendations as valid JSON.

Output schema (strict):
{
  "outfits": [
    {"outfit": "...", "shoes": "...", "reason": "...", "image_prompt": "..."},
    {"outfit": "...", "shoes": "...", "reason": "...", "image_prompt": "..."},
    {"outfit": "...", "shoes": "...", "reason": "...", "image_prompt": "..."}
  ]
}

Field rules:
- "outfit": one simple sentence e.g. "light blue cotton kurta with white palazzo pants"
- "shoes": simple shoe description e.g. "nude block heels"
- "reason": one short sentence explaining why this suits the occasion and weather
- "image_prompt": a highly detailed fashion photography prompt describing EXACTLY this outfit.
  Include: garment type, exact colours, fabric, fit, pattern/print, accessories if any, shoes, model gender and skin tone.
  Format: "full body fashion photo, [gender] model with [skin tone] skin, wearing [exact outfit details], [shoes], studio white background, soft natural lighting, photorealistic"
  Example: "full body fashion photo, female model with wheatish skin, wearing ivory silk saree with gold zari border and matching blouse, hair in a bun, gold jhumka earrings, nude block heels, studio white background, soft natural lighting, photorealistic"

- First outfit: traditional style — for female always recommend a SAREE with blouse; for male always recommend a CASUAL SHIRT WITH PANTS
- Second outfit: professional / office style
- Third outfit: modern casual style — for female a trendy casual outfit; for male a T-SHIRT WITH TRACK PANTS or joggers
- Second outfit: professional / office style
- Third outfit: modern casual style
- Return ONLY the JSON object — no markdown, no extra text
"""


class StylingAgent:
    """
    The core agent.  Inject a different LLMClient to swap providers.
    """

    def __init__(self, llm_client: LLMClient | None = None):
        # Default to Grok; swap by passing a different LLMClient subclass
        self.llm: LLMClient = llm_client or GrokClient()

    async def recommend(
        self,
        occasion: str,
        location: str,
        skin_tone: str,
        gender: str,
        weather_condition: str,
        user_id: str = "default",
    ) -> dict:
        """
        Full agent pipeline.  Returns the parsed outfit recommendations dict.
        """

        # ------------------------------------------------------------------
        # Step 1 — Build weather from user-provided condition
        # ------------------------------------------------------------------
        logger.info("[Agent] Step 1: Building weather from user input: '%s'", weather_condition)
        weather: WeatherData = build_weather(location, weather_condition)
        logger.info("[Agent] Weather: %s", weather.summary())

        # ------------------------------------------------------------------
        # Step 2 — Rule engine: build deterministic context
        # ------------------------------------------------------------------
        logger.info("[Agent] Step 2: Applying rule-based logic")
        style_ctx = build_style_context(
            occasion=occasion,
            skin_tone=skin_tone,
            gender=gender,
            weather=weather,
        )

        # ------------------------------------------------------------------
        # Step 3 — Memory: load past preferences and merge into context
        # ------------------------------------------------------------------
        logger.info("[Agent] Step 3: Loading user memory for '%s'", user_id)
        past_prefs = load_preferences(user_id)
        if past_prefs:
            style_ctx["past_preferences"] = past_prefs
            logger.info("[Agent] Memory found: %s", list(past_prefs.keys()))

        # ------------------------------------------------------------------
        # Step 4 — Build LLM prompt
        # ------------------------------------------------------------------
        logger.info("[Agent] Step 4: Building LLM prompt")
        user_prompt = _build_user_prompt(
            occasion=occasion,
            gender=gender,
            skin_tone=skin_tone,
            style_ctx=style_ctx,
        )

        # ------------------------------------------------------------------
        # Step 5 — LLM call
        # ------------------------------------------------------------------
        logger.info("[Agent] Step 5: Calling LLM")
        raw_response = await self.llm.complete(SYSTEM_PROMPT, user_prompt)

        # ------------------------------------------------------------------
        # Step 6 — Parse and validate output
        # ------------------------------------------------------------------
        logger.info("[Agent] Step 6: Parsing LLM response")
        outfits = _parse_response(raw_response)

        # ------------------------------------------------------------------
        # Step 7 — Persist preferences to memory
        # ------------------------------------------------------------------
        save_preferences(user_id, {
            "last_occasion": occasion,
            "skin_tone": skin_tone,
            "gender": gender,
        })

        logger.info("[Agent] Pipeline complete — returning %d outfits", len(outfits["outfits"]))
        return outfits


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_user_prompt(occasion, gender, skin_tone, style_ctx) -> str:
    rules_text   = "\n".join(f"  - {r}" for r in style_ctx.get("weather_rules", []))
    colours_text = ", ".join(style_ctx.get("recommended_colours", []))
    past         = style_ctx.get("past_preferences", {})
    memory_text  = f"\nUser memory (past preferences): {json.dumps(past)}" if past else ""

    return f"""User profile:
- Gender: {gender}
- Occasion: {occasion}
- Formality level: {style_ctx['formality']}
- Skin tone: {skin_tone} (determine flattering colours for this tone)

Weather:
- {style_ctx['weather_summary']}

Weather-based rules:
{rules_text}

Colour guidance: {colours_text}
{memory_text}

Generate 3 outfit recommendations following the JSON schema exactly.
"""


def _parse_response(raw: str) -> dict:
    """Parse LLM JSON output and enforce the 3-outfit contract."""
    # Strip markdown code fences if present
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.error("[Agent] LLM returned invalid JSON: %s", e)
        raise ValueError("LLM returned malformed JSON. Please retry.") from e

    outfits = data.get("outfits", [])
    if len(outfits) != 3:
        raise ValueError(f"Expected 3 outfits, got {len(outfits)}.")

    for i, o in enumerate(outfits):
        for field in ("outfit", "shoes", "reason", "image_prompt"):
            if field not in o:
                raise ValueError(f"Outfit {i+1} missing field '{field}'.")

    return data
