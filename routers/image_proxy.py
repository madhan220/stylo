"""
routers/image_proxy.py — SVG outfit illustration via Groq LLM.

Asks Groq to generate an SVG fashion illustration based on the outfit
description. Returns raw SVG markup rendered directly in the browser.
No external image service needed.
"""

import re
import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from config import STYLING_API_KEY, GROK_BASE_URL, GROK_MODEL

router = APIRouter()

SVG_SYSTEM = """You are a fashion SVG illustrator. 
Given an outfit description, generate a clean SVG illustration of a fashion figure wearing that outfit.

Rules:
- Output ONLY raw SVG code, starting with <svg and ending with </svg>
- No markdown, no explanation, no code fences
- SVG must be 300x420 viewBox, use viewBox="0 0 300 420"
- Draw a stylized full-body fashion figure (simple elegant silhouette)
- Use the exact colors mentioned in the outfit
- Include the clothing items described (saree, kurta, dress, shirt, pants etc.)
- Add simple background matching the outfit mood
- Keep it clean, modern, fashion-illustration style
- Use gradients and shapes to make it visually appealing
"""


@router.get("/image")
async def generate_svg(prompt: str):
    """Generate an SVG fashion illustration using Groq LLM."""
    headers = {
        "Authorization": f"Bearer {STYLING_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": GROK_MODEL,
        "messages": [
            {"role": "system", "content": SVG_SYSTEM},
            {"role": "user", "content": f"Create an SVG fashion illustration for: {prompt}"},
        ],
        "temperature": 0.7,
        "max_tokens": 3000,
    }

    async with httpx.AsyncClient(timeout=30) as client:
        try:
            resp = await client.post(
                f"{GROK_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise HTTPException(status_code=502, detail=f"LLM error: {e.response.status_code}")
        except httpx.RequestError as e:
            raise HTTPException(status_code=502, detail=str(e))

    raw = resp.json()["choices"][0]["message"]["content"].strip()

    # Strip markdown fences if present
    raw = re.sub(r"```[a-z]*\n?", "", raw).strip()
    if not raw.startswith("<svg"):
        # Extract SVG block if wrapped in text
        match = re.search(r"<svg[\s\S]*</svg>", raw)
        if match:
            raw = match.group(0)
        else:
            raise HTTPException(status_code=502, detail="LLM did not return valid SVG")

    return Response(content=raw, media_type="image/svg+xml")
