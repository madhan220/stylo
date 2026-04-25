"""
main.py — FastAPI entry point.

Exposes:
  POST /recommend  — get 3 outfit recommendations
  GET  /           — serve the HTML frontend
  GET  /health     — liveness check

SECURITY: API keys are never returned in any response.
"""

import logging
import sys
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator

from agent import StylingAgent
from tools.weather import WEATHER_OPTIONS
from routers.image_proxy import router as image_router

# ---------------------------------------------------------------------------
# Logging — structured, no secrets
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Context-Aware Personal Styling Agent",
    version="1.0.0",
    description="AI-powered outfit recommendations using live weather + Grok LLM.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(image_router)

# Single shared agent instance (stateless per request)
agent = StylingAgent()


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------
VALID_OCCASIONS      = {"casual", "office", "party", "business meeting"}
VALID_GENDERS        = {"male", "female"}


class RecommendRequest(BaseModel):
    occasion:          str
    location:          str
    skin_tone:         str
    gender:            str
    weather_condition: str
    user_id:           str = "default"

    @field_validator("occasion")
    @classmethod
    def validate_occasion(cls, v):
        if v.lower() not in VALID_OCCASIONS:
            raise ValueError(f"occasion must be one of {VALID_OCCASIONS}")
        return v.lower()

    @field_validator("skin_tone")
    @classmethod
    def validate_skin_tone(cls, v):
        # No fixed list — the LLM interprets any skin tone description
        # (e.g. "wheatish", "olive", "caramel", "fair", "dark", etc.)
        return v.strip()

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, v):
        if v.lower() not in VALID_GENDERS:
            raise ValueError(f"gender must be one of {VALID_GENDERS}")
        return v.lower()

    @field_validator("weather_condition")
    @classmethod
    def validate_weather(cls, v):
        if v.lower().strip() not in WEATHER_OPTIONS:
            raise ValueError(f"weather_condition must be one of {WEATHER_OPTIONS}")
        return v.lower().strip()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/recommend")
async def recommend(req: RecommendRequest):
    """
    Main endpoint — runs the full agent pipeline and returns 3 outfits.
    """
    logger.info(
        "New request | occasion=%s | location=%s | gender=%s",
        req.occasion, req.location, req.gender,
    )
    try:
        result = await agent.recommend(
            occasion=req.occasion,
            location=req.location,
            skin_tone=req.skin_tone,
            gender=req.gender,
            weather_condition=req.weather_condition,
            user_id=req.user_id,
        )
        return JSONResponse(content=result)

    except RuntimeError as e:
        # Tool / API failures (weather, LLM) — safe to surface message
        logger.error("Runtime error: %s", e)
        raise HTTPException(status_code=502, detail=str(e))

    except ValueError as e:
        # Validation / parsing errors
        logger.error("Validation error: %s", e)
        raise HTTPException(status_code=422, detail=str(e))

    except Exception as e:
        # Catch-all — never leak internals
        logger.exception("Unexpected error")
        raise HTTPException(status_code=500, detail="Internal server error.")


@app.get("/", response_class=HTMLResponse)
async def frontend():
    """Serve the HTML frontend."""
    html_path = Path(__file__).parent / "frontend" / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>Styling Agent API</h1><p>POST /recommend</p>")
