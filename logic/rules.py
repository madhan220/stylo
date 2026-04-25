"""
logic/rules.py — Rule-based decision engine.

Produces a structured context dict that is fed into the LLM prompt.
Rules are deterministic and auditable — the AI layer adds nuance on top.
"""

from tools.weather import WeatherData


# ---------------------------------------------------------------------------
# Colour palettes per skin tone
# ---------------------------------------------------------------------------
SKIN_TONE_COLOURS = {
    "fair":   ["pastels", "soft blues", "lavender", "ivory", "blush pink", "light grey"],
    "medium": ["earthy tones", "olive green", "terracotta", "warm beige", "mustard", "coral"],
    "dark":   ["bold jewel tones", "deep burgundy", "cobalt blue", "emerald green", "bright white", "gold"],
}

# ---------------------------------------------------------------------------
# Occasion → formality level
# ---------------------------------------------------------------------------
OCCASION_FORMALITY = {
    "casual":           "casual",
    "office":           "smart-casual",
    "party":            "semi-formal",
    "business meeting": "formal",
}


def build_style_context(
    occasion: str,
    skin_tone: str,
    gender: str,
    weather: WeatherData,
) -> dict:
    ctx: dict = {}
    ctx["weather_summary"] = weather.summary()
    ctx["weather_rules"]   = _weather_rules(weather)
    ctx["formality"]       = OCCASION_FORMALITY.get(occasion.lower(), "smart-casual")
    ctx["skin_tone"]       = skin_tone
    tone_key = skin_tone.lower()
    ctx["recommended_colours"] = SKIN_TONE_COLOURS.get(
        tone_key, [f"colours that complement {skin_tone} skin tone"]
    )
    ctx["gender"] = gender.lower()
    return ctx


def _weather_rules(w: WeatherData) -> list[str]:
    """Return a list of plain-English rules derived from live weather."""
    rules = []

    # Temperature
    if w.temp_c >= 30:
        rules.append("Very hot — choose breathable, light fabrics (linen, cotton, chambray).")
    elif w.temp_c >= 22:
        rules.append("Warm — light to medium-weight fabrics are ideal.")
    elif w.temp_c >= 12:
        rules.append("Mild — layering recommended; a light jacket or cardigan works well.")
    else:
        rules.append("Cold — opt for warm layers, wool, or heavier fabrics.")

    # Rain / wet conditions
    cond = w.condition
    if any(word in cond for word in ["rain", "drizzle", "thunderstorm"]):
        rules.append("Rainy — avoid suede or canvas sneakers; prefer waterproof footwear or closed shoes.")
        rules.append("Carry or wear a water-resistant outer layer.")

    # High humidity
    if w.humidity > 75:
        rules.append("High humidity — avoid synthetic fabrics that trap heat; go for moisture-wicking materials.")

    # Wind
    if w.wind_kph > 30:
        rules.append("Windy — avoid loose, flowing garments that may be uncomfortable outdoors.")

    # Snow / extreme cold
    if "snow" in cond:
        rules.append("Snowy — waterproof boots essential; layer up with thermal inner wear.")

    return rules
