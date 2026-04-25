"""
llm/grok_client.py — Grok (xAI) LLM client.

Designed behind the LLMClient interface so the provider can be swapped
(OpenAI, Claude, etc.) without touching agent.py.

SECURITY: The API key is read from config (env var).
It is NEVER logged, printed, or included in any response payload.
"""

import json
import logging
import httpx
from config import STYLING_API_KEY, GROK_BASE_URL, GROK_MODEL

logger = logging.getLogger(__name__)


class LLMClient:
    """Abstract-style base — swap this out to change providers."""

    async def complete(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError


class GrokClient(LLMClient):
    """
    Calls the xAI Grok chat-completions endpoint.
    Compatible with the OpenAI chat-completions schema.
    """

    def __init__(self):
        # Key sourced from env via config — never hardcoded
        self._headers = {
            "Authorization": f"Bearer {STYLING_API_KEY}",
            "Content-Type": "application/json",
        }
        self._url = f"{GROK_BASE_URL}/chat/completions"
        self._model = GROK_MODEL

    async def complete(self, system_prompt: str, user_prompt: str) -> str:
        """
        Send a chat completion request and return the assistant message text.
        Raises RuntimeError on API failure.
        """
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            "temperature": 0.7,
            # response_format not used — grok-3-mini doesn't support it;
            # JSON output is enforced via the system prompt
        }

        logger.info("Sending request to Grok model: %s", self._model)
        # NOTE: API key is in headers — never log self._headers

        async with httpx.AsyncClient(timeout=30) as client:
            try:
                resp = await client.post(self._url, headers=self._headers, json=payload)
                resp.raise_for_status()
            except httpx.HTTPStatusError as e:
                # Log response body to diagnose the exact Grok error
                logger.error("LLM API %s: %s", e.response.status_code, e.response.text)
                raise RuntimeError(f"LLM API error: HTTP {e.response.status_code}") from e
            except httpx.RequestError as e:
                raise RuntimeError(f"LLM API unreachable: {e}") from e

        result = resp.json()
        return result["choices"][0]["message"]["content"]
